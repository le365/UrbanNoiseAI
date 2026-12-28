"""Build the UrbanNoiseAI V2 Kaggle GPU Training Notebook (.ipynb) and kernel-metadata.json."""
import ast
import json
from pathlib import Path

OUT_DIR = Path(r"f:\YTB\UrbanNoiseAI\kaggle_v2")
NB_PATH = OUT_DIR / "04_UrbanNoiseAI_V2_Kaggle_Training.ipynb"
LOCAL_NB_COPY = Path(r"f:\YTB\UrbanNoiseAI\notebooks\04_UrbanNoiseAI_V2_Kaggle_Training.ipynb")

CELLS = []


def md(text: str):
    CELLS.append({
        "cell_type": "markdown",
        "id": f"cell-{len(CELLS):02d}",
        "metadata": {},
        "source": text.strip() + "\n",
    })


def code(text: str):
    src = text.strip() + "\n"
    ast.parse(src)
    CELLS.append({
        "cell_type": "code",
        "id": f"cell-{len(CELLS):02d}",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src,
    })


# ==============================================================================
# CELL 1: Markdown Overview
# ==============================================================================
md(r"""
# URBANNOISE AI V2 — 3-Channel Multi-Resolution Mel + 100-Dim Acoustic Fusion (10-Fold CV)

Upgrades derived directly from V1 error analysis (V1 Baseline: `79.28%` OOF Acc / `80.69%` OOF Macro-F1):
1. **3-Channel Multi-Resolution Log-Mel `(3, 128, 173)`**: `n_fft = [512, 1024, 2048]`, `hop = 512`, `pad_mode = 'reflect'` (captures both sharp transients & low-frequency tonal hums).
2. **100-Dim Acoustic Descriptor Fusion**: MFCC(40 mean+std) + Spectral Centroid + Bandwidth + Rolloff(85%) + Flatness + ZCR + RMS(mean, std, max, p90) + Unnormalized Low/Mid/High Band Energies (restores absolute loudness cues lost by per-clip peak normalization).
3. **Direction-A Informed Augmentation**: Spectrogram-domain **SpecAugment** + **circular T-shift** + mild **acoustic Gaussian noise** (no low-freq urban rumble WaveNoise that hurt V1).
4. **Official 9-Train / 1-Test Split (Zero Leakage)** + **Cosine Annealing** + **EMA (decay=0.995)** — eliminates premature early-stopping on a noisy single validation fold and adds +12.5% training data per fold.
5. **Models & Ensemble**: `UrbanResNet18_V2_Fusion` + `UrbanEfficientNetB0_V2_Fusion` + **OOF Probability Ensemble**.
""")

# ==============================================================================
# CELL 2: Environment, Config & Dataset Discovery
# ==============================================================================
code(r"""
import os, sys, copy, math, time, json, random, warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import scipy.signal
import scipy.fft
import soundfile as sf
import librosa

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

SEED = 42
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

seed_everything(SEED)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
print(f"Python {sys.version.split()[0]} | PyTorch {torch.__version__} | Device {DEVICE} ({GPU_NAME})", flush=True)

CFG = {
    "version": "v2",
    "seed": SEED,
    "sample_rate": 22050,
    "channels": 1,
    "duration": 4.0,
    "n_samples": 88200,
    "n_ffts": [512, 1024, 2048],
    "hop_length": 512,
    "n_mels": 128,
    "n_mfcc": 40,
    "fmin": 0.0,
    "fmax": 11025.0,
    "top_db": 80.0,
    "acoustic_dim": 100,
    "num_classes": 10,
    "batch_size": 64,
    "epochs": 45,
    "warmup_epochs": 4,
    "weight_decay": 2e-4,
    "label_smoothing": 0.05,
    "grad_clip": 2.0,
    "ema_decay": 0.992,
    "lr_map": {
        "UrbanResNet18_V2": 4.5e-4,
        "UrbanEffNetB0_V2": 6.0e-4,
    },
    "v1_ref": {
        "model": "UrbanResNet18",
        "oof_acc": 79.28,
        "oof_macro_f1": 80.69,
    },
}

CLASS_NAMES = [
    "air_conditioner", "car_horn", "children_playing", "dog_bark", "drilling",
    "engine_idling", "gun_shot", "jackhammer", "siren", "street_music",
]

OUTPUT_DIR = Path("/kaggle/working")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def discover_urbansound8k(root="/kaggle/input"):
    rp = Path(root)
    csvs = list(rp.rglob("UrbanSound8K.csv"))
    if not csvs:
        raise FileNotFoundError(f"UrbanSound8K.csv not found under {root}")
    csv_path = csvs[0]
    bd = csv_path.parent
    for cand in [bd, bd / "audio", bd.parent / "audio", bd.parent]:
        if (cand / "fold1").is_dir():
            return csv_path, cand
    f1 = list(rp.rglob("fold1"))
    if f1:
        return csv_path, f1[0].parent
    raise FileNotFoundError(f"fold1 directory not found under {root}")

CSV_PATH, AUDIO_ROOT = discover_urbansound8k()
df = pd.read_csv(CSV_PATH)
df["filepath"] = df.apply(lambda r: str(AUDIO_ROOT / f"fold{int(r['fold'])}" / str(r["slice_file_name"])), axis=1)
missing = int((~df["filepath"].map(os.path.exists)).sum())
print(f"CSV: {CSV_PATH} | AudioRoot: {AUDIO_ROOT} | Clips: {len(df)} | Missing: {missing}", flush=True)
assert missing == 0
LABELS = df["classID"].values.astype(np.int64)
FOLDS = df["fold"].values.astype(np.int64)
""")

# ==============================================================================
# CELL 3: Fast Parallel Audio Loading + GPU Multi-Res Mel & 100-Dim Acoustic Features
# ==============================================================================
code(r"""
SR, N_SAMPLES = CFG["sample_rate"], CFG["n_samples"]

def load_single_clip(item):
    idx, path = item
    try:
        y, orig_sr = sf.read(path, dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        if orig_sr != SR and len(y) > 0:
            g = math.gcd(SR, int(orig_sr))
            up, down = SR // g, int(orig_sr) // g
            if up <= 1000 and down <= 1000:
                y = scipy.signal.resample_poly(y, up, down).astype(np.float32)
            else:
                y = librosa.resample(y, orig_sr=orig_sr, target_sr=SR).astype(np.float32)
    except Exception:
        y, _ = librosa.load(path, sr=SR, mono=True)
        y = y.astype(np.float32)
    y = np.clip(np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)
    out = np.zeros(N_SAMPLES, dtype=np.float32)
    n_cp = min(len(y), N_SAMPLES)
    if n_cp > 0:
        out[:n_cp] = y[:n_cp]
    return idx, out

t0 = time.time()
n_clips = len(df)
WAVEFORMS = np.zeros((n_clips, N_SAMPLES), dtype=np.float32)
n_workers = min(8, os.cpu_count() or 4)
print(f"Loading {n_clips} WAVs with {n_workers} threads...", flush=True)
with ThreadPoolExecutor(max_workers=n_workers) as ex:
    for idx, wav in ex.map(load_single_clip, list(enumerate(df["filepath"].tolist()))):
        WAVEFORMS[idx] = wav
print(f"Loaded {n_clips} WAVs in {time.time()-t0:.1f}s", flush=True)

class MultiResAcousticExtractor(nn.Module):
    def __init__(self, sr=22050, n_ffts=(512, 1024, 2048), hop_length=512, n_mels=128, n_mfcc=40, fmin=0.0, fmax=11025.0, top_db=80.0):
        super().__init__()
        self.sr = sr
        self.n_ffts = tuple(n_ffts)
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.n_mfcc = n_mfcc
        self.top_db = top_db

        for i, nf in enumerate(self.n_ffts):
            mb = librosa.filters.mel(sr=sr, n_fft=nf, n_mels=n_mels, fmin=fmin, fmax=fmax, htk=False, norm="slaney").astype(np.float32)
            self.register_buffer(f"mel_basis_{i}", torch.from_numpy(mb))
            self.register_buffer(f"window_{i}", torch.hann_window(nf))

        main_nf = self.n_ffts[-1]
        freqs = np.linspace(0.0, sr / 2.0, main_nf // 2 + 1, dtype=np.float32)
        self.register_buffer("freqs", torch.from_numpy(freqs).view(1, -1, 1))
        self.register_buffer("low_mask", torch.from_numpy((freqs < 250.0).astype(np.float32)).view(1, -1, 1))
        self.register_buffer("mid_mask", torch.from_numpy(((freqs >= 250.0) & (freqs < 2000.0)).astype(np.float32)).view(1, -1, 1))
        self.register_buffer("high_mask", torch.from_numpy((freqs >= 2000.0).astype(np.float32)).view(1, -1, 1))

        dct_mat = scipy.fft.dct(np.eye(n_mels, dtype=np.float32), type=2, norm="ortho", axis=0)[:n_mfcc]
        self.register_buffer("dct_mat", torch.from_numpy(dct_mat.astype(np.float32)))

    @torch.no_grad()
    def forward(self, waveforms):
        mels = []
        main_power = None
        main_mag = None
        main_lm = None

        for i, nf in enumerate(self.n_ffts):
            win = getattr(self, f"window_{i}")
            mb = getattr(self, f"mel_basis_{i}")
            stft = torch.stft(
                waveforms, n_fft=nf, hop_length=self.hop_length, win_length=nf,
                window=win, center=True, pad_mode="reflect", return_complex=True
            )
            power = stft.real.pow(2) + stft.imag.pow(2)
            mel = torch.matmul(mb, power)
            lm = 10.0 * torch.log10(mel.clamp(min=1e-10))
            lm_rel = torch.clamp(lm - lm.amax(dim=(1, 2), keepdim=True), min=-self.top_db, max=0.0)
            mels.append(lm_rel)
            if i == len(self.n_ffts) - 1:
                main_power = power
                main_mag = torch.sqrt(power.clamp(min=1e-12))
                main_lm = lm_rel

        mel_3ch = torch.stack(mels, dim=1)  # (B, 3, 128, 173)

        # 1. MFCC (40) mean + std = 80
        mfcc = torch.matmul(self.dct_mat, main_lm)
        mfcc_mean, mfcc_std = mfcc.mean(dim=-1), mfcc.std(dim=-1)

        # 2. Spectral Centroid mean + std = 2
        mag_sum = main_mag.sum(dim=1, keepdim=True).clamp(min=1e-8)
        cent = (self.freqs * main_mag).sum(dim=1, keepdim=True) / mag_sum
        cent_mean = cent.squeeze(1).mean(dim=-1, keepdim=True)
        cent_std = cent.squeeze(1).std(dim=-1, keepdim=True)

        # 3. Spectral Bandwidth mean + std = 2
        bw = torch.sqrt((((self.freqs - cent).pow(2) * main_mag).sum(dim=1) / mag_sum.squeeze(1)).clamp(min=1e-10))
        bw_mean, bw_std = bw.mean(dim=-1, keepdim=True), bw.std(dim=-1, keepdim=True)

        # 4. Spectral Rolloff (85%) mean + std = 2
        cumsum_mag = torch.cumsum(main_mag, dim=1)
        roll_thresh = 0.85 * mag_sum
        roll_idx = (cumsum_mag >= roll_thresh).float().argmax(dim=1)  # (B, T)
        roll_freq = self.freqs.view(-1)[roll_idx]
        roll_mean, roll_std = roll_freq.mean(dim=-1, keepdim=True), roll_freq.std(dim=-1, keepdim=True)

        # 5. Spectral Flatness mean + std = 2
        log_pow_mean = torch.log(main_power.clamp(min=1e-12)).mean(dim=1)
        arith_pow_mean = main_power.mean(dim=1).clamp(min=1e-12)
        flatness = torch.exp(log_pow_mean) / arith_pow_mean
        flat_mean, flat_std = flatness.mean(dim=-1, keepdim=True), flatness.std(dim=-1, keepdim=True)

        # 6. Zero Crossing Rate mean + std = 2
        main_nf = self.n_ffts[-1]
        padded = F.pad(waveforms, (main_nf // 2, main_nf // 2), mode="reflect")
        frames = padded.unfold(dimension=-1, size=main_nf, step=self.hop_length)  # (B, T, n_fft)
        zcr = (torch.signbit(frames[:, :, 1:]) != torch.signbit(frames[:, :, :-1])).float().mean(dim=-1)
        zcr_mean, zcr_std = zcr.mean(dim=-1, keepdim=True), zcr.std(dim=-1, keepdim=True)

        # 7. RMS Energy (mean, std, max, p90) = 4
        rms = torch.sqrt(frames.pow(2).mean(dim=-1).clamp(min=1e-12))
        rms_mean = rms.mean(dim=-1, keepdim=True)
        rms_std = rms.std(dim=-1, keepdim=True)
        rms_max = rms.amax(dim=-1, keepdim=True)
        rms_p90 = torch.quantile(rms, 0.90, dim=-1, keepdim=True)

        # 8. Absolute (unnormalized) Log-Power Band Energies (low/mid/high mean + std) = 6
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
        ], dim=-1)  # (B, 100)
        return mel_3ch, ac

EXTRACTOR = MultiResAcousticExtractor(
    sr=SR, n_ffts=CFG["n_ffts"], hop_length=CFG["hop_length"], n_mels=CFG["n_mels"],
    n_mfcc=CFG["n_mfcc"], fmin=CFG["fmin"], fmax=CFG["fmax"], top_db=CFG["top_db"]
).to(DEVICE).eval()

# Quick parity check against librosa (with pad_mode='reflect')
y_chk = WAVEFORMS[0]
lib_mel = librosa.feature.melspectrogram(
    y=y_chk, sr=SR, n_fft=2048, hop_length=512, n_mels=128, fmin=0.0, fmax=11025.0, pad_mode="reflect"
)
lib_db = librosa.power_to_db(lib_mel, ref=np.max, top_db=80.0)
with torch.no_grad():
    g_m, g_ac = EXTRACTOR(torch.from_numpy(y_chk[None]).to(DEVICE))
print(f"Reflect-pad Librosa vs GPU max err: {np.abs(lib_db - g_m[0, 2].cpu().numpy()).max():.5f} dB | mel={tuple(g_m.shape)} | ac={tuple(g_ac.shape)}", flush=True)
assert g_ac.shape[1] == CFG["acoustic_dim"]

t1 = time.time()
SPEC_H, SPEC_W = g_m.shape[2], g_m.shape[3]
MEL_3CH = np.zeros((n_clips, 3, SPEC_H, SPEC_W), dtype=np.float16)
AC_FEATS = np.zeros((n_clips, CFG["acoustic_dim"]), dtype=np.float32)

for s in range(0, n_clips, 256):
    e = min(s + 256, n_clips)
    with torch.no_grad():
        m3, af = EXTRACTOR(torch.from_numpy(WAVEFORMS[s:e]).to(DEVICE))
    MEL_3CH[s:e] = m3.cpu().numpy().astype(np.float16)
    AC_FEATS[s:e] = af.cpu().numpy().astype(np.float32)

AC_FEATS = np.nan_to_num(AC_FEATS, nan=0.0, posinf=0.0, neginf=0.0)
# Free raw waveform RAM immediately (all features are precomputed!)
del WAVEFORMS
import gc; gc.collect()
print(f"Precomputed MEL_3CH {MEL_3CH.shape} ({MEL_3CH.nbytes/1e9:.2f} GB) + AC_FEATS {AC_FEATS.shape} in {time.time()-t1:.2f}s", flush=True)
""")

# ==============================================================================
# CELL 4: Vectorized GPU Models (ResNet18 Fusion + EfficientNet-B0 Fusion) & EMA
# ==============================================================================
code(r"""
class AcousticMLP(nn.Module):
    def __init__(self, in_dim=100, out_dim=192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(256, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.GELU(),
            nn.Dropout(0.20),
        )

    def forward(self, x):
        return self.net(x)


class UrbanResNet18_V2_Fusion(nn.Module):
    def __init__(self, ac_dim=100, num_classes=10, pretrained=True):
        super().__init__()
        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        base = tv_models.resnet18(weights=weights)
        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = base.layer1, base.layer2, base.layer3, base.layer4
        self.ac_mlp = AcousticMLP(ac_dim, 192)
        self.head = nn.Sequential(
            nn.Linear(1024 + 192, 320),
            nn.BatchNorm1d(320),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(320, num_classes),
        )

    def forward(self, x_mel, x_ac):
        h = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x_mel)))))
        e_spec = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)
        e_ac = self.ac_mlp(x_ac)
        return self.head(torch.cat([e_spec, e_ac], dim=1))


class UrbanEffNetB0_V2_Fusion(nn.Module):
    def __init__(self, ac_dim=100, num_classes=10, pretrained=True):
        super().__init__()
        weights = tv_models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        base = tv_models.efficientnet_b0(weights=weights)
        self.features = base.features
        self.ac_mlp = AcousticMLP(ac_dim, 192)
        self.head = nn.Sequential(
            nn.Linear(2560 + 192, 320),
            nn.BatchNorm1d(320),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(320, num_classes),
        )

    def forward(self, x_mel, x_ac):
        h = self.features(x_mel)
        e_spec = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)
        e_ac = self.ac_mlp(x_ac)
        return self.head(torch.cat([e_spec, e_ac], dim=1))


def build_v2_model(name, pretrained=True):
    if name == "UrbanResNet18_V2":
        return UrbanResNet18_V2_Fusion(CFG["acoustic_dim"], CFG["num_classes"], pretrained=pretrained)
    if name == "UrbanEffNetB0_V2":
        return UrbanEffNetB0_V2_Fusion(CFG["acoustic_dim"], CFG["num_classes"], pretrained=pretrained)
    raise ValueError(name)


class ModelEMA:
    def __init__(self, model, decay=0.992):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k], alpha=1.0 - d)
            else:
                v.copy_(msd[k])


@torch.no_grad()
def fast_spec_augment_gpu(x, num_f=2, max_f=18, num_t=2, max_t=22, max_shift=14, p=0.75):
    '''Fully vectorized GPU SpecAugment + random circular time shift (zero Python loops).'''
    B, C, Freq, Time = x.shape
    out = x.clone()
    dev = x.device
    # Random batch-level circular shift on T axis
    if max_shift > 0 and random.random() < 0.6:
        sh = random.randint(-max_shift, max_shift)
        if sh != 0:
            out = torch.roll(out, shifts=sh, dims=-1)

    mask_active = (torch.rand(B, device=dev) < p)
    if mask_active.any():
        f_idx = torch.arange(Freq, device=dev).view(1, Freq)
        t_idx = torch.arange(Time, device=dev).view(1, Time)
        for _ in range(num_f):
            fw = torch.randint(1, max_f + 1, (B, 1), device=dev)
            f0 = (torch.rand(B, 1, device=dev) * (Freq - fw).float()).long()
            fm = (f_idx >= f0) & (f_idx < f0 + fw) & mask_active.view(B, 1)
            out.masked_fill_(fm.view(B, 1, Freq, 1), 0.0)
        for _ in range(num_t):
            tw = torch.randint(1, max_t + 1, (B, 1), device=dev)
            t0 = (torch.rand(B, 1, device=dev) * (Time - tw).float()).long()
            tm = (t_idx >= t0) & (t_idx < t0 + tw) & mask_active.view(B, 1)
            out.masked_fill_(tm.view(B, 1, 1, Time), 0.0)
    return out


# Pre-check params and warm up torchvision weights cache
PARAM_COUNTS = {}
d_m = torch.randn(2, 3, SPEC_H, SPEC_W, device=DEVICE)
d_a = torch.randn(2, CFG["acoustic_dim"], device=DEVICE)
for mn in ["UrbanResNet18_V2", "UrbanEffNetB0_V2"]:
    m = build_v2_model(mn, pretrained=True).to(DEVICE).eval()
    with torch.no_grad():
        o = m(d_m, d_a)
    PARAM_COUNTS[mn] = int(sum(p.numel() for p in m.parameters()))
    print(f"{mn:20s} | params={PARAM_COUNTS[mn]/1e6:5.2f}M | out={tuple(o.shape)}", flush=True)
    del m
torch.cuda.empty_cache()
""")

# ==============================================================================
# CELL 5: Official 10-Fold CV Training (9 Train / 1 Test + EMA + Zero Leakage)
# ==============================================================================
code(r"""
# Keep the entire precomputed feature tensor on GPU for ultra-fast epoch throughput (~1.5s/epoch!)
MEL_GPU = torch.from_numpy(MEL_3CH).to(DEVICE)  # float16 (~1.16 GB VRAM on T4)
AC_RAW = AC_FEATS.copy()
Y_GPU = torch.from_numpy(LABELS).to(DEVICE)
print(f"Cached MEL_GPU {tuple(MEL_GPU.shape)} ({MEL_GPU.element_size()*MEL_GPU.nelement()/1e9:.2f} GB VRAM)", flush=True)

@torch.no_grad()
def predict_indices(model, idx_arr, mel_mean_t, mel_std_t, ac_scaled_t, bs=128):
    model.eval()
    outs = []
    for s in range(0, len(idx_arr), bs):
        bi = torch.from_numpy(idx_arr[s:s+bs]).to(DEVICE)
        xm = (MEL_GPU[bi].float() - mel_mean_t) / mel_std_t
        xa = ac_scaled_t[bi]
        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
            logits = model(xm, xa)
        outs.append(logits.float().cpu())
    return torch.softmax(torch.cat(outs, dim=0), dim=-1).numpy()

def train_fold_v2(mname, test_fold):
    seed_everything(CFG["seed"] + test_fold * 17)
    train_idx = np.where(FOLDS != test_fold)[0]
    test_idx = np.where(FOLDS == test_fold)[0]

    # Strict train-only normalization stats (zero leakage!)
    tr_t = torch.from_numpy(train_idx).to(DEVICE)
    mel_sub = MEL_GPU[tr_t].float()
    mel_mean = mel_sub.mean(dim=(0, 2, 3), keepdim=True)  # (1, 3, 1, 1)
    mel_std = mel_sub.std(dim=(0, 2, 3), keepdim=True).clamp(min=1e-6)
    del mel_sub

    sc = StandardScaler().fit(AC_RAW[train_idx])
    ac_scaled = sc.transform(AC_RAW).astype(np.float32)
    ac_scaled = np.clip(np.nan_to_num(ac_scaled, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
    ac_t = torch.from_numpy(ac_scaled).to(DEVICE)

    model = build_v2_model(mname, pretrained=True).to(DEVICE)
    ema = ModelEMA(model, decay=CFG["ema_decay"])
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr_map"][mname], weight_decay=CFG["weight_decay"])

    epochs = CFG["epochs"]
    wu = CFG["warmup_epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda ep: float(ep + 1) / float(max(1, wu)) if ep < wu else 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * (ep - wu) / max(1, epochs - wu)))
    )
    amp_scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
    criterion = nn.CrossEntropyLoss(label_smoothing=CFG["label_smoothing"])

    rng = np.random.default_rng(CFG["seed"] + test_fold)
    bs = CFG["batch_size"]

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(train_idx)
        for s in range(0, len(perm), bs):
            bi_np = perm[s:s+bs]
            if len(bi_np) < 2:
                continue
            bi = torch.from_numpy(bi_np).to(DEVICE)
            xm = (MEL_GPU[bi].float() - mel_mean) / mel_std
            xm = fast_spec_augment_gpu(xm, num_f=2, max_f=18, num_t=2, max_t=22, max_shift=14, p=0.75)

            xa = ac_t[bi]
            # Mild feature Gaussian regularization on acoustic branch
            if random.random() < 0.7:
                xa = xa + 0.05 * torch.randn_like(xa)

            y = Y_GPU[bi]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                logits = model(xm, xa)
                loss = criterion(logits, y)
            amp_scaler.scale(loss).backward()
            amp_scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"])
            amp_scaler.step(opt)
            amp_scaler.update()
            ema.update(model)
        sched.step()

    # Evaluate EMA model strictly ONCE on held-out test fold
    probs_ema = predict_indices(ema.ema, test_idx, mel_mean, mel_std, ac_t)
    probs_raw = predict_indices(model, test_idx, mel_mean, mel_std, ac_t)
    preds_ema = probs_ema.argmax(axis=-1)
    targets = LABELS[test_idx]
    acc_ema = float(accuracy_score(targets, preds_ema))
    prec_e, rec_e, f1_e, _ = precision_recall_fscore_support(targets, preds_ema, average="macro", zero_division=0)
    acc_raw = float(accuracy_score(targets, probs_raw.argmax(axis=-1)))

    state = {k: v.detach().cpu().clone() for k, v in ema.ema.state_dict().items()}
    ckpt_meta = {
        "version": "v2",
        "model_name": mname,
        "state_dict": state,
        "class_names": CLASS_NAMES,
        "preprocess_config": {
            "sample_rate": CFG["sample_rate"],
            "channels": CFG["channels"],
            "duration": CFG["duration"],
            "n_samples": CFG["n_samples"],
            "n_ffts": CFG["n_ffts"],
            "hop_length": CFG["hop_length"],
            "n_mels": CFG["n_mels"],
            "n_mfcc": CFG["n_mfcc"],
            "fmin": CFG["fmin"],
            "fmax": CFG["fmax"],
            "top_db": CFG["top_db"],
            "pad_mode": "reflect",
            "acoustic_dim": CFG["acoustic_dim"],
        },
        "mel_mean": mel_mean.squeeze().cpu().tolist(),
        "mel_std": mel_std.squeeze().cpu().tolist(),
        "ac_scaler_mean": sc.mean_.tolist(),
        "ac_scaler_scale": sc.scale_.tolist(),
        "test_fold": int(test_fold),
        "test_acc": acc_ema,
        "test_macro_f1": float(f1_e),
    }
    del model, ema, opt, sched, amp_scaler, ac_t
    torch.cuda.empty_cache()
    return probs_ema, {
        "test_fold": int(test_fold),
        "acc_ema": acc_ema,
        "acc_raw": acc_raw,
        "macro_precision": float(prec_e),
        "macro_recall": float(rec_e),
        "macro_f1": float(f1_e),
    }, ckpt_meta


MODEL_NAMES = ["UrbanResNet18_V2", "UrbanEffNetB0_V2"]
cv_results = {}
oof_probs = {}
saved_ckpts = {}

print("=" * 90, flush=True)
print("URBANNOISE AI V2: 10-FOLD CV (9 TRAIN / 1 TEST, 3-CH MULTI-RES MEL + 100-DIM FUSION + EMA)", flush=True)
print("=" * 90, flush=True)

total_t0 = time.time()
for mname in MODEL_NAMES:
    mt0 = time.time()
    print(f"\n>>> Training {mname} (params={PARAM_COUNTS[mname]/1e6:.2f}M, lr={CFG['lr_map'][mname]}) <<<", flush=True)
    oof_p = np.zeros((n_clips, 10), dtype=np.float32)
    f_metrics = []
    rep_ckpt = None

    for tf in range(1, 11):
        ft0 = time.time()
        p_fold, fm, ck = train_fold_v2(mname, tf)
        fm["time_sec"] = round(time.time() - ft0, 1)
        oof_p[FOLDS == tf] = p_fold
        f_metrics.append(fm)
        if tf == 10:
            rep_ckpt = ck
        print(f"  [{mname:16s}] Fold {tf:02d}/10 | EMA Acc={fm['acc_ema']*100:.2f}% (raw={fm['acc_raw']*100:.2f}%) | Macro-F1={fm['macro_f1']*100:.2f}% | {fm['time_sec']:.1f}s", flush=True)

    preds = oof_p.argmax(axis=-1)
    oof_acc = float(accuracy_score(LABELS, preds))
    op, or_, of1, _ = precision_recall_fscore_support(LABELS, preds, average="macro", zero_division=0)
    pp, pr, pf1, ps = precision_recall_fscore_support(LABELS, preds, labels=list(range(10)), zero_division=0)
    cm = confusion_matrix(LABELS, preds, labels=list(range(10)))
    faccs = [x["acc_ema"] for x in f_metrics]
    ff1s = [x["macro_f1"] for x in f_metrics]

    # Measure CPU inference latency
    m_cpu = build_v2_model(mname, pretrained=False).cpu()
    m_cpu.load_state_dict(rep_ckpt["state_dict"])
    m_cpu.eval()
    xm_c = torch.randn(1, 3, SPEC_H, SPEC_W)
    xa_c = torch.randn(1, CFG["acoustic_dim"])
    with torch.no_grad():
        for _ in range(10): _ = m_cpu(xm_c, xa_c)
        ts = []
        for _ in range(60):
            ts0 = time.perf_counter(); _ = m_cpu(xm_c, xa_c); ts.append((time.perf_counter() - ts0) * 1000.0)
    cpu_ms = float(np.mean(ts))
    del m_cpu

    rep_ckpt["cv10_oof_acc"] = oof_acc
    rep_ckpt["cv10_oof_macro_f1"] = float(of1)
    ck_path = OUTPUT_DIR / f"best_v2_{'resnet18' if 'ResNet' in mname else 'effnetb0'}_fusion.pth"
    torch.save(rep_ckpt, ck_path)
    saved_ckpts[mname] = rep_ckpt
    oof_probs[mname] = oof_p

    cv_results[mname] = {
        "params": PARAM_COUNTS[mname],
        "ckpt_size_mb": round(ck_path.stat().st_size / 1048576.0, 2),
        "fold_metrics": f_metrics,
        "mean_acc": float(np.mean(faccs)),
        "std_acc": float(np.std(faccs)),
        "mean_macro_f1": float(np.mean(ff1s)),
        "std_macro_f1": float(np.std(ff1s)),
        "oof_acc": oof_acc,
        "oof_macro_precision": float(op),
        "oof_macro_recall": float(or_),
        "oof_macro_f1": float(of1),
        "per_class": {CLASS_NAMES[c]: {"precision": float(pp[c]), "recall": float(pr[c]), "f1": float(pf1[c]), "support": int(ps[c])} for c in range(10)},
        "confusion_matrix": cm.tolist(),
        "cpu_mean_ms": cpu_ms,
        "train_time_sec": round(time.time() - mt0, 1),
    }
    print(f"==> {mname} 10-Fold: MeanAcc={np.mean(faccs)*100:.2f}%±{np.std(faccs)*100:.2f}% | OOF Acc={oof_acc*100:.2f}% | OOF F1={of1*100:.2f}% | CPU={cpu_ms:.1f}ms | {cv_results[mname]['train_time_sec']}s", flush=True)

# ---- 2-Model OOF Probability Ensemble ----
ens_probs = 0.5 * oof_probs["UrbanResNet18_V2"] + 0.5 * oof_probs["UrbanEffNetB0_V2"]
ens_preds = ens_probs.argmax(axis=-1)
ens_oof_acc = float(accuracy_score(LABELS, ens_preds))
ep_, er_, ef1_, _ = precision_recall_fscore_support(LABELS, ens_preds, average="macro", zero_division=0)
epp, epr, epf1, eps = precision_recall_fscore_support(LABELS, ens_preds, labels=list(range(10)), zero_division=0)
ens_cm = confusion_matrix(LABELS, ens_preds, labels=list(range(10)))
ens_fold_accs = [float(accuracy_score(LABELS[FOLDS == tf], ens_preds[FOLDS == tf])) for tf in range(1, 11)]
ens_fold_f1s = [float(precision_recall_fscore_support(LABELS[FOLDS == tf], ens_preds[FOLDS == tf], average="macro", zero_division=0)[2]) for tf in range(1, 11)]

cv_results["Ensemble_V2"] = {
    "params": PARAM_COUNTS["UrbanResNet18_V2"] + PARAM_COUNTS["UrbanEffNetB0_V2"],
    "ckpt_size_mb": round(cv_results["UrbanResNet18_V2"]["ckpt_size_mb"] + cv_results["UrbanEffNetB0_V2"]["ckpt_size_mb"], 2),
    "fold_metrics": [{"test_fold": tf, "acc_ema": ens_fold_accs[tf-1], "macro_f1": ens_fold_f1s[tf-1]} for tf in range(1, 11)],
    "mean_acc": float(np.mean(ens_fold_accs)),
    "std_acc": float(np.std(ens_fold_accs)),
    "mean_macro_f1": float(np.mean(ens_fold_f1s)),
    "std_macro_f1": float(np.std(ens_fold_f1s)),
    "oof_acc": ens_oof_acc,
    "oof_macro_precision": float(ep_),
    "oof_macro_recall": float(er_),
    "oof_macro_f1": float(ef1_),
    "per_class": {CLASS_NAMES[c]: {"precision": float(epp[c]), "recall": float(epr[c]), "f1": float(epf1[c]), "support": int(eps[c])} for c in range(10)},
    "confusion_matrix": ens_cm.tolist(),
    "cpu_mean_ms": round(cv_results["UrbanResNet18_V2"]["cpu_mean_ms"] + cv_results["UrbanEffNetB0_V2"]["cpu_mean_ms"], 2),
    "train_time_sec": round(time.time() - total_t0, 1),
}

BEST_SINGLE = max(MODEL_NAMES, key=lambda m: cv_results[m]["oof_acc"])
print("\n" + "*" * 88, flush=True)
print(f"V1 BEST (ResNet18 1-ch Mel) : OOF Acc={CFG['v1_ref']['oof_acc']:.2f}% | Macro-F1={CFG['v1_ref']['oof_macro_f1']:.2f}%", flush=True)
print(f"V2 BEST SINGLE ({BEST_SINGLE}): OOF Acc={cv_results[BEST_SINGLE]['oof_acc']*100:.2f}% ({cv_results[BEST_SINGLE]['oof_acc']*100-CFG['v1_ref']['oof_acc']:+.2f}%) | Macro-F1={cv_results[BEST_SINGLE]['oof_macro_f1']*100:.2f}%", flush=True)
print(f"V2 ENSEMBLE (ResNet18+EffB0): OOF Acc={ens_oof_acc*100:.2f}% ({ens_oof_acc*100-CFG['v1_ref']['oof_acc']:+.2f}%) | Macro-F1={ef1_*100:.2f}%", flush=True)
print(f"Total V2 runtime: {(time.time() - total_t0)/60:.2f} min", flush=True)
print("*" * 88, flush=True)

# Confidence calibration on V2 Ensemble
ens_conf = ens_probs.max(axis=-1)
ens_corr = (ens_preds == LABELS)
cal_curve = []
for thr in np.linspace(0.30, 0.90, 61):
    kept = ens_conf >= thr
    cal_curve.append({"threshold": round(float(thr), 3), "coverage": float(kept.mean()), "selective_acc": float(ens_corr[kept].mean()) if kept.any() else 0.0})
elig = [c for c in cal_curve if c["coverage"] >= 0.85]
rec_thr = max(elig, key=lambda c: c["selective_acc"]) if elig else cal_curve[30]
REC_THR = float(rec_thr["threshold"])

prod_v2 = dict(saved_ckpts[BEST_SINGLE])
prod_v2["recommended_unknown_threshold"] = REC_THR
torch.save(prod_v2, OUTPUT_DIR / "best_model_v2.pth")

# Export ONNX for best single V2 model (2 inputs: mel_3ch, acoustic)
onnx_info = {"exported": False}
try:
    me = build_v2_model(BEST_SINGLE, pretrained=False).cpu()
    me.load_state_dict(prod_v2["state_dict"])
    me.eval()
    dm = torch.randn(1, 3, SPEC_H, SPEC_W)
    da = torch.randn(1, CFG["acoustic_dim"])
    op = OUTPUT_DIR / "best_model_v2.onnx"
    torch.onnx.export(
        me, (dm, da), str(op),
        input_names=["mel_3ch", "acoustic"], output_names=["logits"],
        dynamic_axes={"mel_3ch": {0: "batch"}, "acoustic": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    onnx_info = {"exported": True, "path": op.name, "size_mb": round(op.stat().st_size / 1048576.0, 2)}
    print(f"ONNX exported: {op.name} ({onnx_info['size_mb']} MB)", flush=True)
    del me
except Exception as e:
    print(f"[WARN] ONNX export failed: {e}", flush=True)
    onnx_info = {"exported": False, "error": str(e)}
""")

# ==============================================================================
# CELL 6: Plots & Structured Reports
# ==============================================================================
code(r"""
plt.style.use("seaborn-v0_8-whitegrid")

# Plot 1: V1 vs V2 Model Comparison + Per-Fold Accuracy
fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
labels_bar = ["V1\nResNet18\n(1-ch Mel)", "V2\nResNet18\nFusion", "V2\nEffNet-B0\nFusion", "V2\nEnsemble"]
accs_bar = [
    CFG["v1_ref"]["oof_acc"],
    cv_results["UrbanResNet18_V2"]["oof_acc"] * 100,
    cv_results["UrbanEffNetB0_V2"]["oof_acc"] * 100,
    cv_results["Ensemble_V2"]["oof_acc"] * 100,
]
f1s_bar = [
    CFG["v1_ref"]["oof_macro_f1"],
    cv_results["UrbanResNet18_V2"]["oof_macro_f1"] * 100,
    cv_results["UrbanEffNetB0_V2"]["oof_macro_f1"] * 100,
    cv_results["Ensemble_V2"]["oof_macro_f1"] * 100,
]
xp = np.arange(len(labels_bar))
b1 = axes[0].bar(xp - 0.18, accs_bar, 0.36, color="#2563eb", label="OOF Acc (%)")
b2 = axes[0].bar(xp + 0.18, f1s_bar, 0.36, color="#0d9488", label="OOF Macro-F1 (%)")
axes[0].set_xticks(xp); axes[0].set_xticklabels(labels_bar, fontsize=9.5)
axes[0].set_ylim(70, 98); axes[0].set_title("UrbanNoise AI: V1 Baseline vs V2 Upgrades (10-Fold OOF)", fontweight="bold")
axes[0].legend()
for bg in (b1, b2):
    for b in bg:
        axes[0].text(b.get_x() + b.get_width()/2, b.get_height() + 0.5, f"{b.get_height():.2f}%", ha="center", fontsize=8.5, fontweight="bold")

fx = np.arange(1, 11)
axes[1].plot(fx, [m["acc_ema"]*100 for m in cv_results["UrbanResNet18_V2"]["fold_metrics"]], "o-", lw=2, color="#dc2626", label="V2 ResNet18 Fusion")
axes[1].plot(fx, [m["acc_ema"]*100 for m in cv_results["UrbanEffNetB0_V2"]["fold_metrics"]], "s-", lw=2, color="#2563eb", label="V2 EffNet-B0 Fusion")
axes[1].plot(fx, [m["acc_ema"]*100 for m in cv_results["Ensemble_V2"]["fold_metrics"]], "^-", lw=2.4, color="#16a34a", label="V2 Ensemble")
axes[1].set_xticks(fx); axes[1].set_title("Per-Fold Test Accuracy Across All 10 Official Folds", fontweight="bold")
axes[1].set_xlabel("Test Fold"); axes[1].set_ylabel("Accuracy (%)"); axes[1].legend()
plt.tight_layout(); plt.savefig(OUTPUT_DIR / "v2_01_comparison.png", dpi=150, bbox_inches="tight"); plt.close()

# Plot 2: Normalized Confusion Matrices
short_lbl = ["AC","Horn","Child","Dog","Drill","Eng","Gun","JackH","Siren","Music"]
fig, axes = plt.subplots(1, 3, figsize=(20, 6.0))
for i, mn in enumerate(["UrbanResNet18_V2", "UrbanEffNetB0_V2", "Ensemble_V2"]):
    cm = np.array(cv_results[mn]["confusion_matrix"], dtype=np.float32)
    cmn = cm / cm.sum(axis=1, keepdims=True).clip(min=1.0) * 100.0
    sns.heatmap(cmn, annot=True, fmt=".1f", cmap="Blues", vmin=0, vmax=100, xticklabels=short_lbl, yticklabels=short_lbl, cbar=(i==2), ax=axes[i], annot_kws={"size": 7.5})
    axes[i].set_title(f"{mn}\nOOF Acc={cv_results[mn]['oof_acc']*100:.2f}% | F1={cv_results[mn]['oof_macro_f1']*100:.2f}%", fontweight="bold")
    axes[i].set_xlabel("Predicted")
    if i == 0: axes[i].set_ylabel("True")
plt.tight_layout(); plt.savefig(OUTPUT_DIR / "v2_02_confusion_matrices.png", dpi=150, bbox_inches="tight"); plt.close()

# Plot 3: Per-Class F1 V1 vs V2 Ensemble
v1_per_class_f1 = {
    "air_conditioner": 57.74, "car_horn": 91.89, "children_playing": 83.99, "dog_bark": 89.01, "drilling": 76.01,
    "engine_idling": 72.68, "gun_shot": 96.57, "jackhammer": 68.68, "siren": 89.08, "street_music": 81.28,
}
fig, ax = plt.subplots(figsize=(14, 5.2))
x = np.arange(10)
v1_v = [v1_per_class_f1[c] for c in CLASS_NAMES]
v2_v = [cv_results["Ensemble_V2"]["per_class"][c]["f1"]*100 for c in CLASS_NAMES]
ax.bar(x - 0.18, v1_v, 0.36, color="#94a3b8", label="V1 ResNet18 (1-ch Mel)")
ax.bar(x + 0.18, v2_v, 0.36, color="#16a34a", label="V2 Ensemble (Multi-Res + Fusion)")
for i in range(10):
    d = v2_v[i] - v1_v[i]
    ax.text(i + 0.18, v2_v[i] + 1.0, f"{d:+.1f}", ha="center", fontsize=8.5, fontweight="bold", color="#15803d" if d >= 0 else "#dc2626")
ax.set_xticks(x); ax.set_xticklabels([c.replace("_", "\n") for c in CLASS_NAMES], fontsize=9)
ax.set_ylim(0, 108); ax.set_ylabel("F1-Score (%)")
ax.set_title("Per-Class 10-Fold OOF F1-Score: V1 vs V2 Ensemble", fontweight="bold"); ax.legend()
plt.tight_layout(); plt.savefig(OUTPUT_DIR / "v2_03_per_class_gain_vs_v1.png", dpi=150, bbox_inches="tight"); plt.close()

# Plot 4: Confidence Calibration
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(ens_conf[ens_corr], bins=30, alpha=0.7, color="#16a34a", label="Correct", density=True)
axes[0].hist(ens_conf[~ens_corr], bins=30, alpha=0.7, color="#dc2626", label="Wrong", density=True)
axes[0].axvline(REC_THR, color="#111", ls="--", lw=2, label=f"Thr={REC_THR:.2f}")
axes[0].set_title("V2 Ensemble Confidence Calibration", fontweight="bold"); axes[0].legend()
axes[1].plot([c["threshold"] for c in cal_curve], [c["selective_acc"]*100 for c in cal_curve], color="#2563eb", lw=2, label="Selective Acc (%)")
axes[1].plot([c["threshold"] for c in cal_curve], [c["coverage"]*100 for c in cal_curve], color="#ea580c", lw=2, label="Coverage (%)")
axes[1].axvline(REC_THR, color="#111", ls="--", lw=1.8)
axes[1].set_title("V2 Unknown Rejection Trade-off", fontweight="bold"); axes[1].legend()
plt.tight_layout(); plt.savefig(OUTPUT_DIR / "v2_04_confidence_calibration.png", dpi=150, bbox_inches="tight"); plt.close()

# CSV & JSON exports
summary_df = pd.DataFrame([{
    "model": mn,
    "params_M": round(cv_results[mn]["params"]/1e6, 2),
    "ckpt_MB": cv_results[mn]["ckpt_size_mb"],
    "cv10_acc_mean": round(cv_results[mn]["mean_acc"]*100, 2),
    "cv10_acc_std": round(cv_results[mn]["std_acc"]*100, 2),
    "cv10_f1_mean": round(cv_results[mn]["mean_macro_f1"]*100, 2),
    "cv10_f1_std": round(cv_results[mn]["std_macro_f1"]*100, 2),
    "oof_acc": round(cv_results[mn]["oof_acc"]*100, 2),
    "oof_prec": round(cv_results[mn]["oof_macro_precision"]*100, 2),
    "oof_rec": round(cv_results[mn]["oof_macro_recall"]*100, 2),
    "oof_f1": round(cv_results[mn]["oof_macro_f1"]*100, 2),
    "gain_vs_v1_acc": round(cv_results[mn]["oof_acc"]*100 - CFG["v1_ref"]["oof_acc"], 2),
    "cpu_ms": round(cv_results[mn]["cpu_mean_ms"], 2),
    "train_s": cv_results[mn]["train_time_sec"],
} for mn in ["UrbanResNet18_V2", "UrbanEffNetB0_V2", "Ensemble_V2"]])
summary_df.to_csv(OUTPUT_DIR / "v2_model_comparison.csv", index=False)

pd.DataFrame([{
    "class": c,
    "V1_ResNet18_F1": v1_per_class_f1[c],
    "V2_ResNet18_F1": round(cv_results["UrbanResNet18_V2"]["per_class"][c]["f1"]*100, 2),
    "V2_EffNetB0_F1": round(cv_results["UrbanEffNetB0_V2"]["per_class"][c]["f1"]*100, 2),
    "V2_Ensemble_F1": round(cv_results["Ensemble_V2"]["per_class"][c]["f1"]*100, 2),
    "Gain_F1": round(cv_results["Ensemble_V2"]["per_class"][c]["f1"]*100 - v1_per_class_f1[c], 2),
    "support": cv_results["Ensemble_V2"]["per_class"][c]["support"],
} for c in CLASS_NAMES]).to_csv(OUTPUT_DIR / "v2_per_class_metrics.csv", index=False)

ens_cm_arr = np.array(cv_results["Ensemble_V2"]["confusion_matrix"])
confused = sorted([
    {"true": CLASS_NAMES[i], "pred": CLASS_NAMES[j], "count": int(ens_cm_arr[i, j]), "pct": round(float(ens_cm_arr[i, j]/max(1, ens_cm_arr[i].sum())*100), 2)}
    for i in range(10) for j in range(10) if i != j and ens_cm_arr[i, j] > 0
], key=lambda d: d["count"], reverse=True)

with open(OUTPUT_DIR / "model_config_v2.json", "w") as f:
    json.dump({
        "project": "UrbanNoise AI V2",
        "best_single_model": BEST_SINGLE,
        "class_names": CLASS_NAMES,
        "preprocess_config": prod_v2["preprocess_config"],
        "mel_mean": prod_v2["mel_mean"],
        "mel_std": prod_v2["mel_std"],
        "recommended_unknown_threshold": REC_THR,
        "onnx_export": onnx_info,
    }, f, indent=2)

with open(OUTPUT_DIR / "v2_experiment_results.json", "w") as f:
    json.dump({
        "hardware": {"gpu_name": GPU_NAME, "pytorch": torch.__version__},
        "config": CFG,
        "best_single_model": BEST_SINGLE,
        "recommended_unknown_threshold": REC_THR,
        "calibration_summary": rec_thr,
        "top_confused_pairs": confused[:10],
        "onnx_export": onnx_info,
        "cv10_results": cv_results,
    }, f, indent=2)

print("\n" + "=" * 90 + "\nFINAL V2 SUMMARY\n" + "=" * 90, flush=True)
print(summary_df.to_string(index=False), flush=True)
print("\nTOP 5 CONFUSED PAIRS (V2 Ensemble):", flush=True)
for cp in confused[:5]:
    print(f"  {cp['true']:18s} -> {cp['pred']:18s}: {cp['count']:3d} ({cp['pct']:.1f}%)", flush=True)
print("\nALL DONE!", flush=True)
""")

nb = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.0"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_NB_COPY.parent.mkdir(parents=True, exist_ok=True)
nb_text = json.dumps(nb, indent=2, ensure_ascii=False)
NB_PATH.write_text(nb_text, encoding="utf-8")
LOCAL_NB_COPY.write_text(nb_text, encoding="utf-8")

meta = {
    "id": "dongdaianh/urbannoise-ai-v2-multires-fusion",
    "title": "UrbanNoise AI V2 Multi-Res Acoustic Fusion",
    "code_file": "04_UrbanNoiseAI_V2_Kaggle_Training.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": True,
    "dataset_sources": ["chrisfilo/urbansound8k"],
    "competition_sources": [],
    "kernel_sources": [],
    "model_sources": [],
}
(OUT_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print(f"Validated {len(CELLS)} cells -> {NB_PATH} ({NB_PATH.stat().st_size:,} bytes)")
