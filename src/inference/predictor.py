"""Standalone inference predictor for UrbanNoise AI (.pth and .onnx checkpoints)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from src.models.architectures import build_model
from src.preprocessing.audio_features import extract_log_mel, load_audio_segment


class UrbanNoisePredictor:
    """Loads a trained UrbanNoise AI checkpoint and predicts urban noise classes with unknown rejection."""

    def __init__(self, checkpoint_path: str | Path, device: Optional[str] = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.model_name: str = ckpt["model_name"]
        self.class_names: list[str] = ckpt["class_names"]
        self.preprocess_cfg: dict = ckpt["preprocess_config"]
        self.norm_mean: float = float(ckpt["norm_mean"])
        self.norm_std: float = float(ckpt["norm_std"])
        self.unknown_threshold: float = float(ckpt.get("recommended_unknown_threshold", 0.55))

        self.model = build_model(self.model_name, num_classes=len(self.class_names), pretrained=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()

    @torch.no_grad()
    def predict_waveform(self, waveform: np.ndarray, unknown_threshold: Optional[float] = None) -> Dict:
        t0 = time.perf_counter()
        cfg = self.preprocess_cfg
        log_mel = extract_log_mel(
            waveform,
            sr=int(cfg["sample_rate"]),
            n_fft=int(cfg["n_fft"]),
            hop_length=int(cfg["hop_length"]),
            n_mels=int(cfg["n_mels"]),
            fmin=float(cfg.get("fmin", 0.0)),
            fmax=float(cfg.get("fmax", 11025.0)),
            top_db=float(cfg.get("top_db", 80.0)),
        )
        x = ((log_mel - self.norm_mean) / self.norm_std)[None, None, :, :]
        logits = self.model(torch.from_numpy(x).to(self.device))
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        top_idx = int(np.argmax(probs))
        confidence = float(probs[top_idx])
        thr = self.unknown_threshold if unknown_threshold is None else float(unknown_threshold)
        predicted_label = self.class_names[top_idx] if confidence >= thr else "unknown"
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "predicted_class": predicted_label,
            "raw_top_class": self.class_names[top_idx],
            "confidence": round(confidence, 4),
            "is_unknown": confidence < thr,
            "unknown_threshold": thr,
            "probabilities": {c: round(float(p), 4) for c, p in zip(self.class_names, probs)},
            "latency_ms": round(latency_ms, 2),
            "model_name": self.model_name,
        }

    def predict_file(self, filepath: str | Path, unknown_threshold: Optional[float] = None) -> Dict:
        cfg = self.preprocess_cfg
        wav = load_audio_segment(
            str(filepath),
            sr=int(cfg["sample_rate"]),
            duration=float(cfg["duration"]),
        )
        return self.predict_waveform(wav, unknown_threshold=unknown_threshold)
