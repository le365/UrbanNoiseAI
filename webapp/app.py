from __future__ import annotations

import math
import os
import tempfile
import time
from pathlib import Path

import librosa
import numpy as np
import onnxruntime as ort
import scipy.fft
import scipy.signal
import soundfile as sf
import torch
import torch.nn.functional as F
from flask import Flask, jsonify, render_template, request


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "models" / "model_config_v2.json"
MODEL_PATH = ROOT / "models" / "best_model_v2.onnx"

import json

with CONFIG_PATH.open("r", encoding="utf-8") as f:
    CONFIG = json.load(f)

CLASS_NAMES = CONFIG["class_names"]
PRE = CONFIG["preprocess_config"]
SR = int(PRE["sample_rate"])
N_SAMPLES = int(PRE["n_samples"])
N_FFTS = tuple(int(v) for v in PRE["n_ffts"])
HOP = int(PRE["hop_length"])
N_MELS = int(PRE["n_mels"])
N_MFCC = int(PRE["n_mfcc"])
TOP_DB = float(PRE["top_db"])

LABEL_VI = {
    "air_conditioner": "Điều hòa",
    "car_horn": "Còi xe",
    "children_playing": "Trẻ em chơi",
    "dog_bark": "Tiếng chó sủa",
    "drilling": "Khoan",
    "engine_idling": "Máy nổ không tải",
    "gun_shot": "Tiếng súng",
    "jackhammer": "Máy phá bê tông",
    "siren": "Còi báo động",
    "street_music": "Nhạc đường phố",
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024


def load_checkpoint_scalers():
    import torch

    ckpt = torch.load(ROOT / "models" / "best_model_v2.pth", map_location="cpu", weights_only=False)
    return (
        np.asarray(ckpt["ac_scaler_mean"], dtype=np.float32),
        np.asarray(ckpt["ac_scaler_scale"], dtype=np.float32),
    )


AC_MEAN, AC_SCALE = load_checkpoint_scalers()
session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])


class V2Extractor:
    def __init__(self):
        self.mel_bases = []
        self.windows = []
        for n_fft in N_FFTS:
            mel = librosa.filters.mel(
                sr=SR,
                n_fft=n_fft,
                n_mels=N_MELS,
                fmin=float(PRE["fmin"]),
                fmax=float(PRE["fmax"]),
                htk=False,
                norm="slaney",
            ).astype(np.float32)
            self.mel_bases.append(torch.from_numpy(mel))
            self.windows.append(torch.hann_window(n_fft))
        freqs = np.linspace(0.0, SR / 2.0, N_FFTS[-1] // 2 + 1, dtype=np.float32)
        self.freqs = torch.from_numpy(freqs).view(1, -1, 1)
        self.low_mask = torch.from_numpy((freqs < 250.0).astype(np.float32)).view(1, -1, 1)
        self.mid_mask = torch.from_numpy(((freqs >= 250.0) & (freqs < 2000.0)).astype(np.float32)).view(1, -1, 1)
        self.high_mask = torch.from_numpy((freqs >= 2000.0).astype(np.float32)).view(1, -1, 1)
        dct_mat = scipy.fft.dct(np.eye(N_MELS, dtype=np.float32), type=2, norm="ortho", axis=0)[:N_MFCC]
        self.dct_mat = torch.from_numpy(dct_mat.astype(np.float32))

    def __call__(self, waveform: np.ndarray):
        wave = torch.from_numpy(waveform.astype(np.float32)).unsqueeze(0)
        mels = []
        main_power = None
        main_mag = None
        main_lm = None
        for i, n_fft in enumerate(N_FFTS):
            stft = torch.stft(
                wave,
                n_fft=n_fft,
                hop_length=HOP,
                win_length=n_fft,
                window=self.windows[i],
                center=True,
                pad_mode="reflect",
                return_complex=True,
            )
            power = stft.real.pow(2) + stft.imag.pow(2)
            mel = torch.matmul(self.mel_bases[i], power)
            lm = 10.0 * torch.log10(mel.clamp(min=1e-10))
            lm_rel = torch.clamp(lm - lm.amax(dim=(1, 2), keepdim=True), min=-TOP_DB, max=0.0)
            mels.append(lm_rel)
            if i == len(N_FFTS) - 1:
                main_power = power
                main_mag = torch.sqrt(power.clamp(min=1e-12))
                main_lm = lm_rel

        mel_3ch = torch.stack(mels, dim=1)

        mfcc = torch.matmul(self.dct_mat, main_lm)
        mfcc_mean, mfcc_std = mfcc.mean(dim=-1), mfcc.std(dim=-1)

        mag_sum = main_mag.sum(dim=1, keepdim=True).clamp(min=1e-8)
        cent = (self.freqs * main_mag).sum(dim=1, keepdim=True) / mag_sum
        cent_mean = cent.squeeze(1).mean(dim=-1, keepdim=True)
        cent_std = cent.squeeze(1).std(dim=-1, keepdim=True)

        bw = torch.sqrt(
            (((self.freqs - cent).pow(2) * main_mag).sum(dim=1) / mag_sum.squeeze(1)).clamp(min=1e-10)
        )
        bw_mean, bw_std = bw.mean(dim=-1, keepdim=True), bw.std(dim=-1, keepdim=True)

        cumsum_mag = torch.cumsum(main_mag, dim=1)
        roll_thresh = 0.85 * mag_sum
        roll_idx = (cumsum_mag >= roll_thresh).float().argmax(dim=1)
        roll_freq = self.freqs.view(-1)[roll_idx]
        roll_mean, roll_std = roll_freq.mean(dim=-1, keepdim=True), roll_freq.std(dim=-1, keepdim=True)

        log_pow_mean = torch.log(main_power.clamp(min=1e-12)).mean(dim=1)
        arith_pow_mean = main_power.mean(dim=1).clamp(min=1e-12)
        flatness = torch.exp(log_pow_mean) / arith_pow_mean
        flat_mean, flat_std = flatness.mean(dim=-1, keepdim=True), flatness.std(dim=-1, keepdim=True)

        main_nf = N_FFTS[-1]
        padded = F.pad(wave, (main_nf // 2, main_nf // 2), mode="reflect")
        frames = padded.unfold(dimension=-1, size=main_nf, step=HOP)
        zcr = (torch.signbit(frames[:, :, 1:]) != torch.signbit(frames[:, :, :-1])).float().mean(dim=-1)
        zcr_mean, zcr_std = zcr.mean(dim=-1, keepdim=True), zcr.std(dim=-1, keepdim=True)

        rms = torch.sqrt(frames.pow(2).mean(dim=-1).clamp(min=1e-12))
        rms_mean = rms.mean(dim=-1, keepdim=True)
        rms_std = rms.std(dim=-1, keepdim=True)
        rms_max = rms.amax(dim=-1, keepdim=True)
        rms_p90 = torch.quantile(rms, 0.90, dim=-1, keepdim=True)

        low_e = torch.log10((main_power * self.low_mask).sum(dim=1).clamp(min=1e-10))
        mid_e = torch.log10((main_power * self.mid_mask).sum(dim=1).clamp(min=1e-10))
        high_e = torch.log10((main_power * self.high_mask).sum(dim=1).clamp(min=1e-10))
        band_feats = torch.cat([
            low_e.mean(dim=-1, keepdim=True), low_e.std(dim=-1, keepdim=True),
            mid_e.mean(dim=-1, keepdim=True), mid_e.std(dim=-1, keepdim=True),
            high_e.mean(dim=-1, keepdim=True), high_e.std(dim=-1, keepdim=True),
        ], dim=-1)

        ac = torch.cat([
            mfcc_mean, mfcc_std,
            cent_mean, cent_std,
            bw_mean, bw_std,
            roll_mean, roll_std,
            flat_mean, flat_std,
            zcr_mean, zcr_std,
            rms_mean, rms_std, rms_max, rms_p90,
            band_feats,
        ], dim=-1)
        return mel_3ch, ac


EXTRACTOR = V2Extractor()


def load_audio_segment(filepath: str) -> np.ndarray:
    try:
        y, orig_sr = sf.read(filepath, dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        if orig_sr != SR and len(y) > 0:
            g = math.gcd(SR, int(orig_sr))
            up, down = SR // g, int(orig_sr) // g
            if up <= 1000 and down <= 1000:
                y = scipy.signal.resample_poly(y, up, down).astype(np.float32)
            else:
                y = librosa.resample(y, orig_sr=orig_sr, target_sr=SR).astype(np.float32)
    except Exception:
        y, _ = librosa.load(filepath, sr=SR, mono=True)
        y = y.astype(np.float32)

    y = np.clip(np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)
    out = np.zeros(N_SAMPLES, dtype=np.float32)
    n_copy = min(len(y), N_SAMPLES)
    if n_copy > 0:
        out[:n_copy] = y[:n_copy]
    return out


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/predict")
def predict():
    started = time.perf_counter()
    upload = request.files.get("file")
    if upload is None or upload.filename == "":
        return jsonify({"error": "Thiếu file audio. Hãy gửi multipart field 'file'.", "code": "missing_file"}), 400

    suffix = Path(upload.filename).suffix.lower()
    if suffix not in {".wav", ".wave", ".mp3", ".flac", ".ogg", ".m4a", ".aiff", ".aif"}:
        return jsonify({"error": "Định dạng audio không được hỗ trợ.", "code": "unsupported_format"}), 400

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            upload.save(tmp)
            tmp_path = tmp.name

        waveform = load_audio_segment(tmp_path)
        with torch.no_grad():
            mel, acoustic = EXTRACTOR(waveform)
        mel_np = mel.numpy().astype(np.float32)
        mel_mean = np.asarray(CONFIG["mel_mean"], dtype=np.float32).reshape(1, 3, 1, 1)
        mel_std = np.asarray(CONFIG["mel_std"], dtype=np.float32).reshape(1, 3, 1, 1)
        mel_np = (mel_np - mel_mean) / mel_std

        acoustic_np = acoustic.numpy().astype(np.float32).reshape(1, -1)
        if acoustic_np.shape[1] != int(PRE["acoustic_dim"]):
            raise RuntimeError(f"Acoustic vector có {acoustic_np.shape[1]} chiều, cần {PRE['acoustic_dim']}")
        acoustic_np = (acoustic_np - AC_MEAN.reshape(1, -1)) / AC_SCALE.reshape(1, -1)
        acoustic_np = np.clip(acoustic_np, -10.0, 10.0)

        feeds = {}
        for model_input in session.get_inputs():
            if model_input.name == "mel_3ch":
                feeds[model_input.name] = mel_np
            elif model_input.name == "acoustic":
                feeds[model_input.name] = acoustic_np
            else:
                raise RuntimeError(f"Input ONNX không nhận diện: {model_input.name}")
        logits = session.run(None, feeds)[0]
        probs = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()[0]

        top_index = int(np.argmax(probs))
        probabilities = [
            {"label": name, "label_vi": LABEL_VI[name], "probability": float(prob)}
            for name, prob in zip(CLASS_NAMES, probs)
        ]
        probabilities.sort(key=lambda item: item["probability"], reverse=True)
        latency_ms = (time.perf_counter() - started) * 1000.0
        return jsonify({
            "label": CLASS_NAMES[top_index],
            "label_vi": LABEL_VI[CLASS_NAMES[top_index]],
            "confidence": float(probs[top_index]),
            "latency_ms": round(latency_ms, 2),
            "probabilities": probabilities,
        })
    except Exception as exc:
        app.logger.exception("Prediction failed")
        return jsonify({"error": f"Lỗi xử lý/predict: {exc}", "code": "prediction_failed"}), 500
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
