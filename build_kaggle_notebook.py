"""Build the UrbanNoiseAI Kaggle GPU Training Notebook (.ipynb) and validate all cells."""
import ast
import json
from pathlib import Path

NOTEBOOK_PATH = Path(r"f:\YTB\UrbanNoiseAI\notebooks\03_UrbanNoiseAI_Kaggle_Training.ipynb")

CELLS = []


def md(text: str):
    CELLS.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": text.strip() + "\n",
    })


def code(text: str):
    src = text.strip() + "\n"
    # Validate Python syntax immediately
    ast.parse(src)
    CELLS.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src,
    })


# ==============================================================================
# CELL 1: Markdown Title & Experiment Specification
# ==============================================================================
md(r"""
# URBANNOISE AI — Deep Learning Training, 10-Fold CV Benchmark & Research Ablations

**Project**: *Xây dựng hệ thống giám sát và phân loại tiếng ồn đô thị thời gian thực sử dụng học sâu kết hợp phân tích đặc trưng âm thanh* (UrbanNoise AI)

### Experimental Protocol (Aligned with Project Proposal)
1. **Dataset**: UrbanSound8K (`8,732` clips, `10` urban noise classes, `10` official non-overlapping folds).
2. **Preprocessing (Unified Train & Inference Pipeline)**:
   - Sample rate: `22,050 Hz` | Channels: `Mono` | Segment duration: `4.0 s` (`88,200` samples)
   - STFT: `n_fft = 2048`, `hop_length = 512`, Hann window | Mel bands: `128` (`0 - 11,025 Hz`)
   - Feature: Log-Mel Spectrogram `(1, 128, 173)` with per-clip peak dB reference (`top_db = 80`) & strict train-fold standardization.
   - GPU STFT/Mel filterbank uses `librosa.filters.mel` for bit-exact equivalence with `librosa.feature.melspectrogram`.
3. **Models Compared (Official 10-Fold CV: 8 train / 1 val / 1 test, Zero Leakage)**:
   - **UrbanCNN** (Custom 4-stage 2D CNN Baseline with Dual Avg+Max Pooling)
   - **UrbanResNet18** (ImageNet-pretrained ResNet18 adapted for 1-channel Log-Mel Spectrograms)
   - **UrbanCRNN** (CNN + 2-Layer Bidirectional GRU + Temporal Attention Pooling)
4. **Evaluation Metrics**:
   - Accuracy, Macro Precision, Macro Recall, Macro F1-score (Per-Fold Mean ± Std & Full 8,732 Out-Of-Fold)
   - Per-Class Precision / Recall / F1 & Normalized Confusion Matrices
   - Single-clip Inference Latency (GPU & CPU) and Confidence Calibration (`unknown` rejection threshold)
5. **Research Contributions (Ablation Studies — Section 5)**:
   - **Hướng A (Data Augmentation)**: NoAug vs SpecAugment vs Waveform Noise (SNR 10–25 dB) + Shift vs Full Augmentation (WaveAug + SpecAug + Mixup).
   - **Hướng B (Acoustic Feature Fusion)**: Mel-only vs Mel + MFCC(40) vs Mel + Spectral(Centroid, Bandwidth, RMS) vs Mel + Full Acoustic Fusion.
""")

# ==============================================================================
# CELL 2: Environment, Config & Dataset Discovery
# ==============================================================================
code(r"""
import os
import gc
import sys
import math
import time
import json
import random
import warnings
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

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ---- Reproducibility ----
SEED = 42
def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

seed_everything(SEED)

# ---- Hardware Check ----
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
N_GPUS = torch.cuda.device_count()
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
print(f"Python: {sys.version.split()[0]} | PyTorch: {torch.__version__} | Librosa: {librosa.__version__}", flush=True)
print(f"Device: {DEVICE} ({GPU_NAME}) | GPUs available: {N_GPUS} | CPU cores: {os.cpu_count()}", flush=True)

# ---- Global Configuration ----
CFG = {
    "seed": SEED,
    "sample_rate": 22050,
    "channels": 1,
    "duration": 4.0,
    "n_samples": 22050 * 4,
    "n_fft": 2048,
    "hop_length": 512,
    "n_mels": 128,
    "n_mfcc": 40,
    "fmin": 0.0,
    "fmax": 11025.0,
    "top_db": 80.0,
    "num_classes": 10,
    "batch_size": 64,
    "epochs": 40,
    "patience": 10,
    "warmup_epochs": 3,
    "weight_decay": 1e-4,
    "label_smoothing": 0.05,
    "grad_clip": 2.0,
    "lr_map": {
        "UrbanCNN": 1.0e-3,
        "UrbanResNet18": 5.0e-4,
        "UrbanCRNN": 8.0e-4,
        "UrbanFusionNet": 5.0e-4,
    },
    "mixup_alpha": 0.4,
    "mixup_prob": 0.5,
    "ablation_test_folds": [1, 5, 10],
}

CLASS_NAMES = [
    "air_conditioner",
    "car_horn",
    "children_playing",
    "dog_bark",
    "drilling",
    "engine_idling",
    "gun_shot",
    "jackhammer",
    "siren",
    "street_music",
]

OUTPUT_DIR = Path("/kaggle/working")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---- Auto-Discover UrbanSound8K Dataset ----
def discover_urbansound8k(root="/kaggle/input"):
    root_path = Path(root)
    csv_candidates = list(root_path.rglob("UrbanSound8K.csv"))
    if not csv_candidates:
        raise FileNotFoundError(f"Could not locate UrbanSound8K.csv under {root}")
    csv_path = csv_candidates[0]
    base_dir = csv_path.parent
    # Check if fold1 is directly under base_dir, base_dir/audio, or base_dir.parent/audio
    audio_candidates = [
        base_dir,
        base_dir / "audio",
        base_dir.parent / "audio",
        base_dir.parent,
    ]
    audio_root = None
    for cand in audio_candidates:
        if (cand / "fold1").is_dir():
            audio_root = cand
            break
    if audio_root is None:
        fold1_dirs = list(root_path.rglob("fold1"))
        if fold1_dirs:
            audio_root = fold1_dirs[0].parent
        else:
            raise FileNotFoundError(f"Could not locate fold1/ directory under {root}")
    return csv_path, audio_root

CSV_PATH, AUDIO_ROOT = discover_urbansound8k()
df = pd.read_csv(CSV_PATH)
df["duration"] = df["end"] - df["start"]
df["filepath"] = df.apply(
    lambda r: str(AUDIO_ROOT / f"fold{int(r['fold'])}" / str(r["slice_file_name"])),
    axis=1,
)

# Verify file integrity
exists_mask = df["filepath"].map(os.path.exists)
missing_count = int((~exists_mask).sum())
print(f"CSV found      : {CSV_PATH}", flush=True)
print(f"Audio root     : {AUDIO_ROOT}", flush=True)
print(f"Total clips    : {len(df)} | Missing files: {missing_count} | Classes: {df['classID'].nunique()} | Folds: {df['fold'].nunique()}", flush=True)
assert missing_count == 0, f"Missing {missing_count} audio files!"

# Verify class ID -> name mapping matches canonical order
csv_class_map = df.drop_duplicates("classID").set_index("classID")["class"].to_dict()
for cid, cname in enumerate(CLASS_NAMES):
    assert csv_class_map[cid] == cname, f"Mismatch at {cid}: {csv_class_map[cid]} vs {cname}"
print("Class mapping verified (0..9):", csv_class_map, flush=True)
""")

# ==============================================================================
# CELL 3: Fast Parallel Audio Loading & Bit-Exact GPU Feature Engine
# ==============================================================================
code(r"""
SR = CFG["sample_rate"]
N_SAMPLES = CFG["n_samples"]

def load_single_clip(idx_path):
    idx, path = idx_path
    try:
        y, orig_sr = sf.read(path, dtype="float32", always_2d=True)
        orig_ch = y.shape[1]
        y = y.mean(axis=1)
        orig_dur = len(y) / float(orig_sr) if orig_sr > 0 else 0.0
        if orig_sr != SR and len(y) > 0:
            g = math.gcd(SR, int(orig_sr))
            up = SR // g
            down = int(orig_sr) // g
            if up <= 1000 and down <= 1000:
                y = scipy.signal.resample_poly(y, up, down).astype(np.float32)
            else:
                y = librosa.resample(y, orig_sr=orig_sr, target_sr=SR).astype(np.float32)
    except Exception:
        y, orig_sr = librosa.load(path, sr=SR, mono=True)
        orig_ch = 1
        orig_dur = len(y) / float(SR)
        y = y.astype(np.float32)

    # Clean NaN/Inf and clip
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.clip(y, -1.0, 1.0)

    # Pad or crop to exact 4.0s (88,200 samples)
    out = np.zeros(N_SAMPLES, dtype=np.float32)
    n_copy = min(len(y), N_SAMPLES)
    if n_copy > 0:
        out[:n_copy] = y[:n_copy]
    return idx, out, int(orig_sr), int(orig_ch), float(orig_dur)


t0 = time.time()
n_clips = len(df)
WAVEFORMS = np.zeros((n_clips, N_SAMPLES), dtype=np.float32)
orig_srs = np.zeros(n_clips, dtype=np.int32)
orig_chs = np.zeros(n_clips, dtype=np.int32)
orig_durs = np.zeros(n_clips, dtype=np.float32)

items = list(enumerate(df["filepath"].tolist()))
n_workers = min(8, os.cpu_count() or 4)
print(f"Preloading {n_clips} audio clips into RAM ({n_clips * N_SAMPLES * 4 / 1e9:.2f} GB) using {n_workers} threads...", flush=True)

with ThreadPoolExecutor(max_workers=n_workers) as ex:
    for idx, wav, sr_i, ch_i, dur_i in ex.map(load_single_clip, items):
        WAVEFORMS[idx] = wav
        orig_srs[idx] = sr_i
        orig_chs[idx] = ch_i
        orig_durs[idx] = dur_i

df["orig_sr"] = orig_srs
df["orig_channels"] = orig_chs
df["actual_duration"] = orig_durs
load_sec = time.time() - t0
print(f"Loaded all {n_clips} clips in {load_sec:.1f}s | Shape={WAVEFORMS.shape} | NaNs={np.isnan(WAVEFORMS).sum()}", flush=True)
print("Top original sample rates:", df["orig_sr"].value_counts().head(6).to_dict(), flush=True)
print("Original channels:", df["orig_channels"].value_counts().to_dict(), flush=True)


# ---- Bit-Exact GPU Log-Mel + Acoustic Feature Extractor ----
class GPUMelAcousticExtractor(nn.Module):
    def __init__(self, sr=22050, n_fft=2048, hop_length=512, n_mels=128, n_mfcc=40, fmin=0.0, fmax=11025.0, top_db=80.0):
        super().__init__()
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.n_mfcc = n_mfcc
        self.top_db = top_db

        mel_basis = librosa.filters.mel(
            sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax, htk=False, norm="slaney"
        ).astype(np.float32)
        self.register_buffer("mel_basis", torch.from_numpy(mel_basis))
        self.register_buffer("window", torch.hann_window(n_fft))

        # Frequencies for Spectral Centroid & Bandwidth (matching librosa.fft_frequencies)
        freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1, dtype=np.float32)
        self.register_buffer("freqs", torch.from_numpy(freqs).view(1, -1, 1))

        # Orthonormal DCT-II matrix for MFCC (matching librosa.feature.mfcc / scipy.fft.dct(type=2, norm='ortho'))
        dct_mat = scipy.fft.dct(np.eye(n_mels, dtype=np.float32), type=2, norm="ortho", axis=0)[:n_mfcc]
        self.register_buffer("dct_mat", torch.from_numpy(dct_mat.astype(np.float32)))

    @torch.no_grad()
    def extract_logmel(self, waveforms: torch.Tensor) -> torch.Tensor:
        # waveforms: (B, N_SAMPLES) float32 on GPU
        stft = torch.stft(
            waveforms,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        power = stft.real.pow(2) + stft.imag.pow(2)  # (B, n_fft//2+1, T)
        mel = torch.matmul(self.mel_basis, power)     # (B, n_mels, T)
        log_mel = 10.0 * torch.log10(mel.clamp(min=1e-10))
        max_db = log_mel.amax(dim=(1, 2), keepdim=True)
        log_mel = torch.clamp(log_mel - max_db, min=-self.top_db, max=0.0)
        return log_mel  # (B, 128, 173) in [-80, 0]

    @torch.no_grad()
    def extract_logmel_and_acoustic(self, waveforms: torch.Tensor):
        stft = torch.stft(
            waveforms,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        power = stft.real.pow(2) + stft.imag.pow(2)
        mag = torch.sqrt(power.clamp(min=1e-12))

        # 1. Log-Mel Spectrogram
        mel = torch.matmul(self.mel_basis, power)
        log_mel = 10.0 * torch.log10(mel.clamp(min=1e-10))
        max_db = log_mel.amax(dim=(1, 2), keepdim=True)
        log_mel = torch.clamp(log_mel - max_db, min=-self.top_db, max=0.0)

        # 2. MFCC (40) -> mean + std = 80 dims
        mfcc = torch.matmul(self.dct_mat, log_mel)  # (B, 40, T)
        mfcc_mean = mfcc.mean(dim=-1)
        mfcc_std = mfcc.std(dim=-1)

        # 3. Spectral Centroid -> mean + std = 2 dims
        mag_sum = mag.sum(dim=1, keepdim=True).clamp(min=1e-8)
        centroid = (self.freqs * mag).sum(dim=1, keepdim=True) / mag_sum  # (B, 1, T)
        cent_mean = centroid.squeeze(1).mean(dim=-1, keepdim=True)
        cent_std = centroid.squeeze(1).std(dim=-1, keepdim=True)

        # 4. Spectral Bandwidth -> mean + std = 2 dims
        dev_sq = (self.freqs - centroid).pow(2)
        bandwidth = torch.sqrt(((dev_sq * mag).sum(dim=1) / mag_sum.squeeze(1)).clamp(min=1e-10))  # (B, T)
        bw_mean = bandwidth.mean(dim=-1, keepdim=True)
        bw_std = bandwidth.std(dim=-1, keepdim=True)

        # 5. Frame RMS Energy -> mean + std = 2 dims (exact framed RMS matching librosa.feature.rms)
        padded = F.pad(waveforms, (self.n_fft // 2, self.n_fft // 2), mode="reflect")
        frames = padded.unfold(dimension=-1, size=self.n_fft, step=self.hop_length)  # (B, T, n_fft)
        rms = torch.sqrt(frames.pow(2).mean(dim=-1).clamp(min=1e-12))
        rms_mean = rms.mean(dim=-1, keepdim=True)
        rms_std = rms.std(dim=-1, keepdim=True)

        acoustic_vec = torch.cat(
            [mfcc_mean, mfcc_std, cent_mean, cent_std, bw_mean, bw_std, rms_mean, rms_std],
            dim=-1,
        )  # (B, 86): [0:80]=MFCC, [80:82]=Centroid, [82:84]=Bandwidth, [84:86]=RMS
        return log_mel, acoustic_vec


EXTRACTOR = GPUMelAcousticExtractor(
    sr=CFG["sample_rate"],
    n_fft=CFG["n_fft"],
    hop_length=CFG["hop_length"],
    n_mels=CFG["n_mels"],
    n_mfcc=CFG["n_mfcc"],
    fmin=CFG["fmin"],
    fmax=CFG["fmax"],
    top_db=CFG["top_db"],
).to(DEVICE)
EXTRACTOR.eval()

# Sanity check GPU Log-Mel vs Librosa Log-Mel on 5 random clips
rng_check = np.random.default_rng(42)
check_ids = rng_check.choice(n_clips, size=5, replace=False)
diffs = []
for cid in check_ids:
    y = WAVEFORMS[cid]
    lib_mel = librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=CFG["n_fft"], hop_length=CFG["hop_length"], n_mels=CFG["n_mels"], fmin=0.0, fmax=CFG["fmax"]
    )
    lib_db = librosa.power_to_db(lib_mel, ref=np.max, top_db=CFG["top_db"])
    gpu_db = EXTRACTOR.extract_logmel(torch.from_numpy(y[None, :]).to(DEVICE)).cpu().numpy()[0]
    diffs.append(float(np.abs(lib_db - gpu_db).max()))
print(f"Librosa vs GPU Log-Mel max abs error (5 random clips): {max(diffs):.6f} dB (shape={gpu_db.shape})", flush=True)

# Precompute clean Log-Mel spectrograms (float16) & 86-dim Acoustic features (float32) in ~2s on GPU
t1 = time.time()
SPEC_SHAPE = gpu_db.shape  # (128, 173)
CLEAN_LOGMEL = np.zeros((n_clips, SPEC_SHAPE[0], SPEC_SHAPE[1]), dtype=np.float16)
ACOUSTIC_FEATS = np.zeros((n_clips, 86), dtype=np.float32)

bs_pre = 256
for start in range(0, n_clips, bs_pre):
    end = min(start + bs_pre, n_clips)
    wb = torch.from_numpy(WAVEFORMS[start:end]).to(DEVICE)
    lm, af = EXTRACTOR.extract_logmel_and_acoustic(wb)
    CLEAN_LOGMEL[start:end] = lm.cpu().numpy().astype(np.float16)
    ACOUSTIC_FEATS[start:end] = af.cpu().numpy().astype(np.float32)

ACOUSTIC_FEATS = np.nan_to_num(ACOUSTIC_FEATS, nan=0.0, posinf=0.0, neginf=0.0)
print(f"Precomputed CLEAN_LOGMEL {CLEAN_LOGMEL.shape} + ACOUSTIC_FEATS {ACOUSTIC_FEATS.shape} in {time.time()-t1:.2f}s", flush=True)

LABELS = df["classID"].values.astype(np.int64)
FOLDS = df["fold"].values.astype(np.int64)
""")

# ==============================================================================
# CELL 4: EDA Visualizations (Class/Fold Distribution + Waveform/FFT/Mel)
# ==============================================================================
code(r"""
plt.style.use("seaborn-v0_8-whitegrid")

# ---- Plot 1: EDA Class Distribution, Fold x Class Heatmap, Duration Distribution ----
fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))

class_counts = df["class"].value_counts().reindex(CLASS_NAMES)
colors = sns.color_palette("viridis", len(CLASS_NAMES))
bars = axes[0].barh(CLASS_NAMES, class_counts.values, color=colors)
axes[0].invert_yaxis()
axes[0].set_title("Class Distribution (8,732 Clips)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Number of Clips")
for b in bars:
    w = b.get_width()
    axes[0].text(w + 15, b.get_y() + b.get_height() / 2, f"{int(w)}", va="center", fontsize=9)

pivot = pd.crosstab(df["class"], df["fold"]).reindex(CLASS_NAMES)
sns.heatmap(pivot, annot=True, fmt="d", cmap="YlGnBu", cbar=False, ax=axes[1], annot_kws={"size": 8})
axes[1].set_title("Official 10-Fold Stratification Heatmap", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Fold")
axes[1].set_ylabel("")

axes[2].hist(df["actual_duration"].clip(upper=4.5), bins=30, color="#2563eb", edgecolor="white", alpha=0.85)
axes[2].axvline(4.0, color="#dc2626", linestyle="--", linewidth=1.8, label="Target Window (4.0s)")
axes[2].set_title("Clip Duration Distribution", fontsize=12, fontweight="bold")
axes[2].set_xlabel("Duration (seconds)")
axes[2].set_ylabel("Count")
axes[2].legend()

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "01_eda_distribution.png", dpi=150, bbox_inches="tight")
plt.close()

# ---- Plot 2: Acoustic Feature Gallery (Waveform, FFT Spectrum, Log-Mel) ----
sample_classes = ["siren", "dog_bark", "drilling", "street_music"]
fig, axes = plt.subplots(len(sample_classes), 3, figsize=(16, 11))
t_axis = np.linspace(0, CFG["duration"], N_SAMPLES)
fft_freqs = np.fft.rfftfreq(N_SAMPLES, d=1.0 / SR)

for row, cname in enumerate(sample_classes):
    sub = df[(df["class"] == cname) & (df["actual_duration"] >= 2.5)]
    clip_idx = int(sub.index[0]) if len(sub) > 0 else int(df[df["class"] == cname].index[0])
    y = WAVEFORMS[clip_idx]
    mel_db = CLEAN_LOGMEL[clip_idx].astype(np.float32)

    # Waveform
    axes[row, 0].plot(t_axis[::8], y[::8], color="#0f766e", linewidth=0.6)
    axes[row, 0].set_ylabel(cname.replace("_", " ").title(), fontsize=11, fontweight="bold")
    axes[row, 0].set_ylim(-1.05, 1.05)
    if row == 0:
        axes[row, 0].set_title("Waveform (Time Domain)", fontsize=12, fontweight="bold")
    if row == len(sample_classes) - 1:
        axes[row, 0].set_xlabel("Time (s)")

    # FFT Magnitude Spectrum
    fft_mag = np.abs(np.fft.rfft(y)) / N_SAMPLES
    fft_db = 20.0 * np.log10(fft_mag + 1e-8)
    axes[row, 1].plot(fft_freqs[::16] / 1000.0, fft_db[::16], color="#7c3aed", linewidth=0.7)
    axes[row, 1].set_xlim(0, SR / 2000.0)
    if row == 0:
        axes[row, 1].set_title("FFT Frequency Spectrum", fontsize=12, fontweight="bold")
    if row == len(sample_classes) - 1:
        axes[row, 1].set_xlabel("Frequency (kHz)")

    # Log-Mel Spectrogram
    im = axes[row, 2].imshow(
        mel_db, origin="lower", aspect="auto", cmap="magma", vmin=-80, vmax=0,
        extent=[0, CFG["duration"], 0, CFG["n_mels"]]
    )
    if row == 0:
        axes[row, 2].set_title("Log-Mel Spectrogram (128 Bands)", fontsize=12, fontweight="bold")
    if row == len(sample_classes) - 1:
        axes[row, 2].set_xlabel("Time (s)")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "02_eda_audio_features.png", dpi=150, bbox_inches="tight")
plt.close()

eda_summary = {
    "total_clips": int(len(df)),
    "class_counts": {k: int(v) for k, v in class_counts.items()},
    "fold_counts": {int(k): int(v) for k, v in df["fold"].value_counts().sort_index().items()},
    "duration_stats": {
        "min": float(df["actual_duration"].min()),
        "median": float(df["actual_duration"].median()),
        "mean": float(df["actual_duration"].mean()),
        "max": float(df["actual_duration"].max()),
        "pct_ge_3_5s": float((df["actual_duration"] >= 3.5).mean() * 100.0),
    },
    "sample_rate_distribution": {int(k): int(v) for k, v in df["orig_sr"].value_counts().head(10).items()},
    "salience_counts": {int(k): int(v) for k, v in df["salience"].value_counts().sort_index().items()},
}
print("Saved EDA figures: 01_eda_distribution.png, 02_eda_audio_features.png", flush=True)
""")

# ==============================================================================
# CELL 5: GPU Audio & Spectrogram Augmentation Pipeline (Hướng A)
# ==============================================================================
code(r"""
@torch.no_grad()
def augment_waveforms_gpu(
    wave: torch.Tensor,
    use_noise: bool = True,
    use_shift: bool = True,
    use_gain: bool = True,
    snr_min_db: float = 10.0,
    snr_max_db: float = 25.0,
) -> torch.Tensor:
    '''Apply controlled waveform augmentations directly on GPU.'''
    B, L = wave.shape
    out = wave.clone()

    # 1. Random circular time shift (+- 12% of 4s window)
    if use_shift:
        max_shift = int(0.12 * L)
        apply_mask = torch.rand(B, device=wave.device) < 0.5
        shifts = torch.randint(-max_shift, max_shift + 1, (B,), device=wave.device)
        for i in torch.nonzero(apply_mask, as_tuple=False).squeeze(-1).tolist():
            s = int(shifts[i].item())
            if s != 0:
                out[i] = torch.roll(out[i], shifts=s, dims=0)

    # 2. Random gain (+- 6 dB)
    if use_gain:
        gain_mask = (torch.rand(B, 1, device=wave.device) < 0.5).float()
        gain_db = torch.empty(B, 1, device=wave.device).uniform_(-6.0, 6.0)
        gain_lin = 10.0 ** (gain_db / 20.0)
        out = out * (1.0 - gain_mask + gain_mask * gain_lin)

    # 3. Controlled SNR additive noise (mix of white + low-pass urban rumble)
    if use_noise:
        noise_mask = (torch.rand(B, 1, device=wave.device) < 0.5).float()
        white = torch.randn_like(out)
        # Smooth white noise to emulate pink/urban ambient low-frequency background
        rumble = F.avg_pool1d(white.unsqueeze(1), kernel_size=9, stride=1, padding=4).squeeze(1)
        alpha = torch.rand(B, 1, device=wave.device)
        noise = alpha * white + (1.0 - alpha) * rumble

        sig_pow = out.pow(2).mean(dim=-1, keepdim=True).clamp(min=1e-7)
        noise_pow = noise.pow(2).mean(dim=-1, keepdim=True).clamp(min=1e-7)
        snr_db = torch.empty(B, 1, device=wave.device).uniform_(snr_min_db, snr_max_db)
        snr_lin = 10.0 ** (snr_db / 10.0)
        scale = torch.sqrt(sig_pow / (snr_lin * noise_pow))
        out = out + noise_mask * scale * noise

    return out.clamp(-1.0, 1.0)


@torch.no_grad()
def apply_spec_augment(
    spec: torch.Tensor,
    num_freq_masks: int = 2,
    max_freq_width: int = 16,
    num_time_masks: int = 2,
    max_time_width: int = 20,
    p: float = 0.7,
) -> torch.Tensor:
    '''SpecAugment (Frequency Masking + Time Masking) on standardized (B, 1, F, T) tensor.'''
    B, C, Freq, Time = spec.shape
    out = spec.clone()
    for i in range(B):
        if random.random() > p:
            continue
        for _ in range(num_freq_masks):
            f_w = random.randint(1, max_freq_width)
            f0 = random.randint(0, max(0, Freq - f_w))
            out[i, :, f0:f0 + f_w, :] = 0.0
        for _ in range(num_time_masks):
            t_w = random.randint(1, max_time_width)
            t0 = random.randint(0, max(0, Time - t_w))
            out[i, :, :, t0:t0 + t_w] = 0.0
    return out


def mixup_batch(x: torch.Tensor, y_onehot: torch.Tensor, alpha: float = 0.4, extra: torch.Tensor = None):
    lam = float(np.random.beta(alpha, alpha)) if alpha > 0 else 1.0
    perm = torch.randperm(x.size(0), device=x.device)
    x_mix = lam * x + (1.0 - lam) * x[perm]
    y_mix = lam * y_onehot + (1.0 - lam) * y_onehot[perm]
    if extra is not None:
        extra_mix = lam * extra + (1.0 - lam) * extra[perm]
        return x_mix, y_mix, extra_mix
    return x_mix, y_mix, None

print("Augmentation pipeline initialized.", flush=True)
""")

# ==============================================================================
# CELL 6: Deep Learning Model Architectures (CNN, ResNet18, CRNN, FeatureFusion)
# ==============================================================================
code(r"""
class ConvBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, pool=(2, 2), drop: float = 0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=pool),
            nn.Dropout2d(drop),
        )

    def forward(self, x):
        return self.block(x)


class UrbanCNN(nn.Module):
    '''Custom 4-Stage 2D CNN Baseline with Dual Avg+Max Global Pooling.'''
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock2D(1, 32, pool=(2, 2), drop=0.10),
            ConvBlock2D(32, 64, pool=(2, 2), drop=0.15),
            ConvBlock2D(64, 128, pool=(2, 2), drop=0.20),
            ConvBlock2D(128, 256, pool=(2, 2), drop=0.25),
        )
        self.embed_dim = 512
        self.head = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.40),
            nn.Linear(256, num_classes),
        )

    def forward_features(self, x):
        h = self.features(x)  # (B, 256, F', T')
        avg_p = h.mean(dim=(2, 3))
        max_p = h.amax(dim=(2, 3))
        return torch.cat([avg_p, max_p], dim=1)  # (B, 512)

    def forward(self, x):
        return self.head(self.forward_features(x))


class UrbanResNet18(nn.Module):
    '''Pretrained ResNet18 adapted cleanly for 1-channel Log-Mel Spectrograms.'''
    def __init__(self, num_classes: int = 10, pretrained: bool = True):
        super().__init__()
        self.used_pretrained = False
        if pretrained:
            try:
                base = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
                self.used_pretrained = True
            except Exception as exc:
                print(f"[WARN] Could not load ImageNet weights ({exc}); using random init.", flush=True)
                base = tv_models.resnet18(weights=None)
        else:
            base = tv_models.resnet18(weights=None)

        # Adapt 3-channel conv1 -> 1-channel preserving filter response magnitude
        old_w = base.conv1.weight.data
        new_conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            new_conv1.weight.copy_(old_w.sum(dim=1, keepdim=True))
        base.conv1 = new_conv1

        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4

        self.embed_dim = 1024
        self.head = nn.Sequential(
            nn.Linear(1024, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(256, num_classes),
        )

    def forward_features(self, x):
        h = self.stem(x)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)  # (B, 512, 4, 6)
        avg_p = h.mean(dim=(2, 3))
        max_p = h.amax(dim=(2, 3))
        return torch.cat([avg_p, max_p], dim=1)  # (B, 1024)

    def forward(self, x):
        return self.head(self.forward_features(x))


class UrbanCRNN(nn.Module):
    '''CNN + 2-Layer Bidirectional GRU + Learned Temporal Attention Pooling.'''
    def __init__(self, num_classes: int = 10):
        super().__init__()
        # Preserve temporal resolution (T: 173 -> 21) while compressing frequency (F: 128 -> 4)
        self.cnn = nn.Sequential(
            ConvBlock2D(1, 32, pool=(2, 2), drop=0.10),
            ConvBlock2D(32, 64, pool=(2, 2), drop=0.15),
            ConvBlock2D(64, 128, pool=(2, 2), drop=0.20),
            ConvBlock2D(128, 256, pool=(4, 1), drop=0.25),
        )
        self.gru = nn.GRU(
            input_size=512,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.30,
        )
        self.attn = nn.Sequential(
            nn.Linear(256, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.embed_dim = 512
        self.head = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(512, num_classes),
        )

    def forward_features(self, x):
        h = self.cnn(x)  # (B, 256, 4, 21)
        # Collapse frequency dimension with mean + max
        f_mean = h.mean(dim=2)  # (B, 256, 21)
        f_max = h.amax(dim=2)   # (B, 256, 21)
        seq = torch.cat([f_mean, f_max], dim=1).permute(0, 2, 1)  # (B, 21, 512)
        rnn_out, _ = self.gru(seq)  # (B, 21, 256)
        w = torch.softmax(self.attn(rnn_out), dim=1)  # (B, 21, 1)
        attn_pool = (rnn_out * w).sum(dim=1)  # (B, 256)
        max_pool = rnn_out.amax(dim=1)        # (B, 256)
        return torch.cat([attn_pool, max_pool], dim=1)  # (B, 512)

    def forward(self, x):
        return self.head(self.forward_features(x))


class UrbanFeatureFusionNet(nn.Module):
    '''Dual-branch model fusing Log-Mel Spectrogram encoder with Acoustic Descriptors (Hướng B).'''
    def __init__(self, backbone_name: str, extra_dim: int, num_classes: int = 10):
        super().__init__()
        if backbone_name == "UrbanResNet18":
            self.spec_encoder = UrbanResNet18(num_classes=num_classes, pretrained=True)
        elif backbone_name == "UrbanCRNN":
            self.spec_encoder = UrbanCRNN(num_classes=num_classes)
        else:
            self.spec_encoder = UrbanCNN(num_classes=num_classes)

        spec_dim = self.spec_encoder.embed_dim
        self.spec_encoder.head = nn.Identity()
        self.acoustic_mlp = nn.Sequential(
            nn.Linear(extra_dim, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(128, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
        )
        self.fusion_head = nn.Sequential(
            nn.Linear(spec_dim + 128, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(256, num_classes),
        )

    def forward(self, x_spec, x_acoustic):
        e_spec = self.spec_encoder.forward_features(x_spec)
        e_ac = self.acoustic_mlp(x_acoustic)
        return self.fusion_head(torch.cat([e_spec, e_ac], dim=1))


def build_model(name: str):
    if name == "UrbanCNN":
        return UrbanCNN(CFG["num_classes"])
    if name == "UrbanResNet18":
        return UrbanResNet18(CFG["num_classes"], pretrained=True)
    if name == "UrbanCRNN":
        return UrbanCRNN(CFG["num_classes"])
    raise ValueError(f"Unknown model: {name}")


# Verify architectures & parameter counts
dummy_x = torch.randn(2, 1, SPEC_SHAPE[0], SPEC_SHAPE[1], device=DEVICE)
MODEL_PARAM_COUNTS = {}
for mname in ["UrbanCNN", "UrbanResNet18", "UrbanCRNN"]:
    m = build_model(mname).to(DEVICE)
    m.eval()
    with torch.no_grad():
        out = m(dummy_x)
    n_params = sum(p.numel() for p in m.parameters())
    MODEL_PARAM_COUNTS[mname] = int(n_params)
    extra_info = f" | pretrained={m.used_pretrained}" if hasattr(m, "used_pretrained") else ""
    print(f"{mname:15s} | params={n_params/1e6:6.2f}M | out={tuple(out.shape)}{extra_info}", flush=True)
    del m
torch.cuda.empty_cache()
""")

# ==============================================================================
# CELL 7: Unified Training, Evaluation & Latency Benchmark Engine
# ==============================================================================
code(r"""
def soft_cross_entropy(logits: torch.Tensor, target_probs: torch.Tensor) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=-1)
    return -(target_probs * log_probs).sum(dim=-1).mean()


def make_smoothed_onehot(y: torch.Tensor, num_classes: int, smoothing: float) -> torch.Tensor:
    oh = torch.full((y.size(0), num_classes), smoothing / num_classes, device=y.device)
    oh.scatter_(1, y.unsqueeze(1), 1.0 - smoothing + smoothing / num_classes)
    return oh


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    indices: np.ndarray,
    norm_mean: float,
    norm_std: float,
    batch_size: int = 128,
    extra_feats: np.ndarray = None,
):
    model.eval()
    all_logits = []
    total_loss = 0.0
    total_n = 0

    for start in range(0, len(indices), batch_size):
        b_idx = indices[start:start + batch_size]
        x = torch.from_numpy(CLEAN_LOGMEL[b_idx].astype(np.float32)).unsqueeze(1).to(DEVICE)
        x = (x - norm_mean) / norm_std
        y = torch.from_numpy(LABELS[b_idx]).to(DEVICE)

        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
            if extra_feats is not None:
                xf = torch.from_numpy(extra_feats[b_idx]).to(DEVICE)
                logits = model(x, xf)
            else:
                logits = model(x)
            loss = F.cross_entropy(logits, y)

        total_loss += float(loss.item()) * len(b_idx)
        total_n += len(b_idx)
        all_logits.append(logits.float().cpu())

    logits_all = torch.cat(all_logits, dim=0)
    probs = torch.softmax(logits_all, dim=-1).numpy()
    preds = probs.argmax(axis=-1)
    targets = LABELS[indices]
    acc = float(accuracy_score(targets, preds))
    prec, rec, f1, _ = precision_recall_fscore_support(targets, preds, average="macro", zero_division=0)
    return {
        "loss": total_loss / max(1, total_n),
        "acc": acc,
        "macro_precision": float(prec),
        "macro_recall": float(rec),
        "macro_f1": float(f1),
        "probs": probs,
        "preds": preds,
        "targets": targets,
    }


def train_one_fold(
    model_factory,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    lr: float,
    aug_cfg: dict,
    epochs: int = 40,
    patience: int = 10,
    extra_feat_cols=None,
    seed: int = 42,
):
    seed_everything(seed)
    model = model_factory().to(DEVICE)

    # Strict train-fold normalization statistics (zero leakage)
    train_specs = CLEAN_LOGMEL[train_idx].astype(np.float32)
    norm_mean = float(train_specs.mean())
    norm_std = float(train_specs.std()) + 1e-6
    del train_specs

    # Optional acoustic feature scaling strictly on train_idx
    scaled_extra = None
    scaler_params = None
    cols_t = None
    scaler_mean_t = None
    scaler_scale_t = None
    if extra_feat_cols is not None:
        raw_sub = ACOUSTIC_FEATS[:, extra_feat_cols]
        scaler = StandardScaler()
        scaler.fit(raw_sub[train_idx])
        scaled_extra = scaler.transform(raw_sub).astype(np.float32)
        cols_t = torch.tensor(extra_feat_cols, dtype=torch.long, device=DEVICE)
        scaler_mean_t = torch.tensor(scaler.mean_, dtype=torch.float32, device=DEVICE).view(1, -1)
        scaler_scale_t = torch.tensor(scaler.scale_, dtype=torch.float32, device=DEVICE).clamp(min=1e-6).view(1, -1)
        scaler_params = {
            "cols": [int(c) for c in extra_feat_cols],
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
        }

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=CFG["weight_decay"])
    warmup = CFG["warmup_epochs"]

    def lr_lambda(ep):
        if ep < warmup:
            return float(ep + 1) / float(max(1, warmup))
        prog = float(ep - warmup) / float(max(1, epochs - warmup))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler_amp = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    use_wave_aug = aug_cfg.get("wave_aug", True)
    use_spec_aug = aug_cfg.get("spec_aug", True)
    use_mixup = aug_cfg.get("mixup", True)

    best_val_f1 = -1.0
    best_val_loss = 1e9
    best_epoch = 0
    best_state = None
    no_improve = 0
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_macro_f1": []}

    rng = np.random.default_rng(seed)
    bs = CFG["batch_size"]

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(train_idx)
        running_loss = 0.0
        n_seen = 0

        for start in range(0, len(perm), bs):
            b_idx = perm[start:start + bs]
            if len(b_idx) < 2:
                continue

            if use_wave_aug:
                wb = torch.from_numpy(WAVEFORMS[b_idx]).to(DEVICE, non_blocking=True)
                wb = augment_waveforms_gpu(wb, use_noise=True, use_shift=True, use_gain=True)
                if cols_t is not None:
                    mel_raw, ac_raw = EXTRACTOR.extract_logmel_and_acoustic(wb)
                    mel = mel_raw.unsqueeze(1)
                    xf = (ac_raw[:, cols_t] - scaler_mean_t) / scaler_scale_t
                    xf = torch.nan_to_num(xf, nan=0.0, posinf=0.0, neginf=0.0)
                else:
                    mel = EXTRACTOR.extract_logmel(wb).unsqueeze(1)
                    xf = None
            else:
                mel = torch.from_numpy(CLEAN_LOGMEL[b_idx].astype(np.float32)).unsqueeze(1).to(DEVICE, non_blocking=True)
                xf = torch.from_numpy(scaled_extra[b_idx]).to(DEVICE, non_blocking=True) if scaled_extra is not None else None

            x = (mel - norm_mean) / norm_std

            if use_spec_aug:
                x = apply_spec_augment(x, num_freq_masks=2, max_freq_width=16, num_time_masks=2, max_time_width=20, p=0.7)

            y_int = torch.from_numpy(LABELS[b_idx]).to(DEVICE, non_blocking=True)
            y_soft = make_smoothed_onehot(y_int, CFG["num_classes"], CFG["label_smoothing"])

            if use_mixup and random.random() < CFG["mixup_prob"]:
                x, y_soft, xf = mixup_batch(x, y_soft, alpha=CFG["mixup_alpha"], extra=xf)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                logits = model(x, xf) if xf is not None else model(x)
                loss = soft_cross_entropy(logits, y_soft)

            scaler_amp.scale(loss).backward()
            scaler_amp.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"])
            scaler_amp.step(optimizer)
            scaler_amp.update()

            running_loss += float(loss.item()) * len(b_idx)
            n_seen += len(b_idx)

        scheduler.step()
        tr_loss = running_loss / max(1, n_seen)
        val_res = evaluate_split(model, val_idx, norm_mean, norm_std, extra_feats=scaled_extra)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_res["loss"])
        history["val_acc"].append(val_res["acc"])
        history["val_macro_f1"].append(val_res["macro_f1"])

        improved = (val_res["macro_f1"] > best_val_f1 + 1e-4) or (
            abs(val_res["macro_f1"] - best_val_f1) <= 1e-4 and val_res["loss"] < best_val_loss
        )
        if improved:
            best_val_f1 = val_res["macro_f1"]
            best_val_loss = val_res["loss"]
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    # Load best validation checkpoint and evaluate strictly once on test_idx
    model.load_state_dict(best_state)
    test_res = evaluate_split(model, test_idx, norm_mean, norm_std, extra_feats=scaled_extra)

    del model, optimizer, scheduler, scaler_amp
    torch.cuda.empty_cache()

    return {
        "best_epoch": int(best_epoch),
        "epochs_run": int(len(history["train_loss"])),
        "best_val_f1": float(best_val_f1),
        "best_val_loss": float(best_val_loss),
        "test_res": test_res,
        "history": history,
        "best_state": best_state,
        "norm_mean": float(norm_mean),
        "norm_std": float(norm_std),
        "scaler_params": scaler_params,
    }


@torch.no_grad()
def benchmark_inference_latency(model_name: str, state_dict: dict, n_warmup: int = 15, n_runs: int = 100):
    results = {}
    for dev_name in (["cuda:0", "cpu"] if torch.cuda.is_available() else ["cpu"]):
        dev = torch.device(dev_name)
        m = build_model(model_name).to(dev)
        m.load_state_dict(state_dict)
        m.eval()
        x = torch.randn(1, 1, SPEC_SHAPE[0], SPEC_SHAPE[1], device=dev)
        for _ in range(n_warmup):
            _ = m(x)
        if dev_name.startswith("cuda"):
            torch.cuda.synchronize()
        times_ms = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = m(x)
            if dev_name.startswith("cuda"):
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        key = "gpu" if dev_name.startswith("cuda") else "cpu"
        results[f"{key}_mean_ms"] = float(np.mean(times_ms))
        results[f"{key}_p95_ms"] = float(np.percentile(times_ms, 95))
        del m
    torch.cuda.empty_cache()
    return results

print("Training & benchmarking engine ready.", flush=True)
""")

# ==============================================================================
# CELL 8: Experiment 1 — Official 10-Fold Cross-Validation (CNN vs ResNet18 vs CRNN)
# ==============================================================================
code(r"""
MAIN_AUG_CFG = {"wave_aug": True, "spec_aug": True, "mixup": True}
MODEL_NAMES = ["UrbanCNN", "UrbanResNet18", "UrbanCRNN"]

cv_results = {}
oof_probs_all = {}
best_checkpoints = {}
fold10_histories = {}

print("=" * 92, flush=True)
print("EXPERIMENT 1: OFFICIAL 10-FOLD CROSS-VALIDATION (8 Train / 1 Val / 1 Test, Zero Leakage)", flush=True)
print("=" * 92, flush=True)

exp1_start = time.time()

for mname in MODEL_NAMES:
    m_start = time.time()
    print(f"\n>>> Training {mname} (lr={CFG['lr_map'][mname]}, params={MODEL_PARAM_COUNTS[mname]/1e6:.2f}M) <<<", flush=True)

    oof_probs = np.zeros((n_clips, CFG["num_classes"]), dtype=np.float32)
    fold_metrics = []
    best_fold_ckpt = None
    best_fold_val_f1 = -1.0

    for test_fold in range(1, 11):
        val_fold = (test_fold % 10) + 1
        train_idx = np.where((FOLDS != test_fold) & (FOLDS != val_fold))[0]
        val_idx = np.where(FOLDS == val_fold)[0]
        test_idx = np.where(FOLDS == test_fold)[0]

        tf0 = time.time()
        res = train_one_fold(
            model_factory=lambda mn=mname: build_model(mn),
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            lr=CFG["lr_map"][mname],
            aug_cfg=MAIN_AUG_CFG,
            epochs=CFG["epochs"],
            patience=CFG["patience"],
            seed=CFG["seed"] + test_fold,
        )
        elapsed = time.time() - tf0

        te = res["test_res"]
        oof_probs[test_idx] = te["probs"]

        fm = {
            "test_fold": int(test_fold),
            "val_fold": int(val_fold),
            "best_epoch": res["best_epoch"],
            "epochs_run": res["epochs_run"],
            "val_macro_f1": res["best_val_f1"],
            "test_acc": te["acc"],
            "test_macro_precision": te["macro_precision"],
            "test_macro_recall": te["macro_recall"],
            "test_macro_f1": te["macro_f1"],
            "time_sec": round(elapsed, 2),
        }
        fold_metrics.append(fm)

        if test_fold == 10:
            fold10_histories[mname] = res["history"]

        # Track highest-val-F1 checkpoint for deployment export
        if res["best_val_f1"] > best_fold_val_f1:
            best_fold_val_f1 = res["best_val_f1"]
            best_fold_ckpt = {
                "model_name": mname,
                "state_dict": res["best_state"],
                "class_names": CLASS_NAMES,
                "preprocess_config": {
                    "sample_rate": CFG["sample_rate"],
                    "channels": CFG["channels"],
                    "duration": CFG["duration"],
                    "n_samples": CFG["n_samples"],
                    "n_fft": CFG["n_fft"],
                    "hop_length": CFG["hop_length"],
                    "n_mels": CFG["n_mels"],
                    "fmin": CFG["fmin"],
                    "fmax": CFG["fmax"],
                    "top_db": CFG["top_db"],
                },
                "norm_mean": res["norm_mean"],
                "norm_std": res["norm_std"],
                "selected_test_fold": int(test_fold),
                "selected_val_fold": int(val_fold),
                "selected_val_macro_f1": float(res["best_val_f1"]),
                "selected_test_acc": float(te["acc"]),
                "selected_test_macro_f1": float(te["macro_f1"]),
            }

        print(
            f"  [{mname:13s}] Fold {test_fold:02d}/10 (val={val_fold:02d}) | "
            f"Ep {res['best_epoch']:02d}/{res['epochs_run']:02d} | "
            f"Val F1={res['best_val_f1']:.4f} | "
            f"Test Acc={te['acc']:.4f} | Test F1={te['macro_f1']:.4f} | {elapsed:.1f}s",
            flush=True,
        )

    # Aggregate 10-Fold Out-Of-Fold Metrics across all 8,732 clips
    oof_preds = oof_probs.argmax(axis=-1)
    oof_acc = float(accuracy_score(LABELS, oof_preds))
    oof_prec, oof_rec, oof_f1, _ = precision_recall_fscore_support(
        LABELS, oof_preds, average="macro", zero_division=0
    )
    per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
        LABELS, oof_preds, labels=list(range(10)), zero_division=0
    )
    cm = confusion_matrix(LABELS, oof_preds, labels=list(range(10)))

    fold_accs = [f["test_acc"] for f in fold_metrics]
    fold_f1s = [f["test_macro_f1"] for f in fold_metrics]
    latency = benchmark_inference_latency(mname, best_fold_ckpt["state_dict"])

    best_fold_ckpt["cv10_mean_acc"] = float(np.mean(fold_accs))
    best_fold_ckpt["cv10_std_acc"] = float(np.std(fold_accs))
    best_fold_ckpt["cv10_oof_acc"] = oof_acc
    best_fold_ckpt["cv10_oof_macro_f1"] = float(oof_f1)

    ckpt_file = OUTPUT_DIR / f"best_{mname.lower().replace('urban', '')}.pth"
    torch.save(best_fold_ckpt, ckpt_file)
    best_checkpoints[mname] = best_fold_ckpt
    oof_probs_all[mname] = oof_probs

    cv_results[mname] = {
        "params": MODEL_PARAM_COUNTS[mname],
        "ckpt_size_mb": round(ckpt_file.stat().st_size / (1024 * 1024), 2),
        "fold_metrics": fold_metrics,
        "mean_acc": float(np.mean(fold_accs)),
        "std_acc": float(np.std(fold_accs)),
        "mean_macro_f1": float(np.mean(fold_f1s)),
        "std_macro_f1": float(np.std(fold_f1s)),
        "oof_acc": oof_acc,
        "oof_macro_precision": float(oof_prec),
        "oof_macro_recall": float(oof_rec),
        "oof_macro_f1": float(oof_f1),
        "per_class": {
            CLASS_NAMES[c]: {
                "precision": float(per_p[c]),
                "recall": float(per_r[c]),
                "f1": float(per_f1[c]),
                "support": int(per_sup[c]),
            }
            for c in range(10)
        },
        "confusion_matrix": cm.tolist(),
        "latency": latency,
        "total_train_time_sec": round(time.time() - m_start, 1),
    }

    print(
        f"==> {mname} 10-Fold Summary: "
        f"Mean Acc={np.mean(fold_accs)*100:.2f}% ± {np.std(fold_accs)*100:.2f}% | "
        f"OOF Acc={oof_acc*100:.2f}% | OOF Macro-F1={oof_f1*100:.2f}% | "
        f"CPU={latency['cpu_mean_ms']:.2f}ms | GPU={latency.get('gpu_mean_ms', 0):.2f}ms | "
        f"Total={cv_results[mname]['total_train_time_sec']:.1f}s",
        flush=True,
    )

# ---- Identify Winning Model & Save Production Checkpoint + ONNX ----
BEST_MODEL_NAME = max(MODEL_NAMES, key=lambda m: cv_results[m]["oof_macro_f1"])
print(f"\n{'*' * 80}", flush=True)
print(f"WINNING MODEL (by 10-Fold OOF Macro-F1): {BEST_MODEL_NAME} "
      f"(OOF Acc={cv_results[BEST_MODEL_NAME]['oof_acc']*100:.2f}%, "
      f"OOF Macro-F1={cv_results[BEST_MODEL_NAME]['oof_macro_f1']*100:.2f}%)", flush=True)
print(f"Experiment 1 total time: {(time.time() - exp1_start)/60:.2f} min", flush=True)
print(f"{'*' * 80}", flush=True)

# Compute recommended Unknown rejection threshold from OOF confidence calibration
best_oof_probs = oof_probs_all[BEST_MODEL_NAME]
best_oof_conf = best_oof_probs.max(axis=-1)
best_oof_correct = (best_oof_probs.argmax(axis=-1) == LABELS)

thresholds = np.linspace(0.30, 0.90, 61)
cal_curve = []
for thr in thresholds:
    kept = best_oof_conf >= thr
    cov = float(kept.mean())
    acc_kept = float(best_oof_correct[kept].mean()) if kept.any() else 0.0
    err_rej = float((~kept[~best_oof_correct]).mean()) if (~best_oof_correct).any() else 0.0
    cal_curve.append({"threshold": round(float(thr), 3), "coverage": cov, "selective_acc": acc_kept, "error_rejection_rate": err_rej})

# Recommend threshold maximizing harmonic balance of coverage >= 0.85 and selective accuracy
eligible = [c for c in cal_curve if c["coverage"] >= 0.85]
rec_thr_entry = max(eligible, key=lambda c: c["selective_acc"]) if eligible else cal_curve[len(cal_curve)//2]
RECOMMENDED_UNKNOWN_THRESHOLD = float(rec_thr_entry["threshold"])
print(
    f"Confidence Calibration ({BEST_MODEL_NAME}): "
    f"Correct mean conf={best_oof_conf[best_oof_correct].mean():.3f} | "
    f"Wrong mean conf={best_oof_conf[~best_oof_correct].mean():.3f} | "
    f"Recommended Unknown Threshold={RECOMMENDED_UNKNOWN_THRESHOLD:.2f} "
    f"(Coverage={rec_thr_entry['coverage']*100:.1f}%, Selective Acc={rec_thr_entry['selective_acc']*100:.2f}%)",
    flush=True,
)

# Save production best_model.pth with calibration metadata
prod_ckpt = dict(best_checkpoints[BEST_MODEL_NAME])
prod_ckpt["recommended_unknown_threshold"] = RECOMMENDED_UNKNOWN_THRESHOLD
torch.save(prod_ckpt, OUTPUT_DIR / "best_model.pth")

# Export ONNX FP32 model for fast CPU deployment
onnx_export_info = {"exported": False}
try:
    m_export = build_model(BEST_MODEL_NAME).cpu()
    m_export.load_state_dict(prod_ckpt["state_dict"])
    m_export.eval()
    dummy_cpu = torch.randn(1, 1, SPEC_SHAPE[0], SPEC_SHAPE[1])
    onnx_path = OUTPUT_DIR / "best_model.onnx"
    torch.onnx.export(
        m_export,
        dummy_cpu,
        str(onnx_path),
        input_names=["log_mel"],
        output_names=["logits"],
        dynamic_axes={"log_mel": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    onnx_mb = round(onnx_path.stat().st_size / (1024 * 1024), 2)
    onnx_export_info = {"exported": True, "path": onnx_path.name, "size_mb": onnx_mb}
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        with torch.no_grad():
            pt_out = m_export(dummy_cpu).numpy()
        ort_out = sess.run(None, {"log_mel": dummy_cpu.numpy()})[0]
        max_diff = float(np.abs(pt_out - ort_out).max())
        # Measure ONNX CPU latency
        for _ in range(15):
            sess.run(None, {"log_mel": dummy_cpu.numpy()})
        t_ort = []
        for _ in range(100):
            ts = time.perf_counter()
            sess.run(None, {"log_mel": dummy_cpu.numpy()})
            t_ort.append((time.perf_counter() - ts) * 1000.0)
        onnx_export_info["max_abs_diff"] = max_diff
        onnx_export_info["ort_cpu_mean_ms"] = float(np.mean(t_ort))
        print(f"ONNX exported & verified: {onnx_path.name} ({onnx_mb} MB) | max_diff={max_diff:.2e} | ORT CPU={np.mean(t_ort):.2f}ms", flush=True)
    except Exception as ort_e:
        print(f"ONNX exported: {onnx_path.name} ({onnx_mb} MB) (ORT check skipped: {ort_e})", flush=True)
    del m_export
except Exception as e:
    print(f"[WARN] ONNX export failed: {e}", flush=True)
    onnx_export_info = {"exported": False, "error": str(e)}
""")

# ==============================================================================
# CELL 9: Experiment 2 — Research Ablation Studies (Hướng A & Hướng B)
# ==============================================================================
code(r"""
print("\n" + "=" * 92, flush=True)
print(f"EXPERIMENT 2: RESEARCH ABLATION STUDIES ON {BEST_MODEL_NAME} (Folds {CFG['ablation_test_folds']})", flush=True)
print("=" * 92, flush=True)

ablation_folds = CFG["ablation_test_folds"]
ablation_results = {"backbone": BEST_MODEL_NAME, "test_folds": ablation_folds, "direction_a_aug": {}, "direction_b_fusion": {}}

# Extract baseline reference from Experiment 1 on the exact same ablation_folds (FullAug + MelOnly)
ref_fold_entries = [f for f in cv_results[BEST_MODEL_NAME]["fold_metrics"] if f["test_fold"] in ablation_folds]
ref_acc = float(np.mean([f["test_acc"] for f in ref_fold_entries]))
ref_f1 = float(np.mean([f["test_macro_f1"] for f in ref_fold_entries]))
ref_fold_detail = {int(f["test_fold"]): {"acc": f["test_acc"], "macro_f1": f["test_macro_f1"]} for f in ref_fold_entries}

# ---- HƯỚNG A: Data Augmentation Ablation ----
aug_configs = {
    "A0_NoAug": {"wave_aug": False, "spec_aug": False, "mixup": False},
    "A1_SpecAugOnly": {"wave_aug": False, "spec_aug": True, "mixup": False},
    "A2_WaveNoiseShiftOnly": {"wave_aug": True, "spec_aug": False, "mixup": False},
}

print("\n--- Hướng A: Data Augmentation Ablation ---", flush=True)
for cfg_name, acfg in aug_configs.items():
    f_accs, f_f1s = [], []
    f_detail = {}
    for tf in ablation_folds:
        vf = (tf % 10) + 1
        tr_i = np.where((FOLDS != tf) & (FOLDS != vf))[0]
        va_i = np.where(FOLDS == vf)[0]
        te_i = np.where(FOLDS == tf)[0]
        r = train_one_fold(
            model_factory=lambda: build_model(BEST_MODEL_NAME),
            train_idx=tr_i, val_idx=va_i, test_idx=te_i,
            lr=CFG["lr_map"][BEST_MODEL_NAME],
            aug_cfg=acfg,
            epochs=CFG["epochs"],
            patience=CFG["patience"],
            seed=CFG["seed"] + tf,
        )
        f_accs.append(r["test_res"]["acc"])
        f_f1s.append(r["test_res"]["macro_f1"])
        f_detail[int(tf)] = {"acc": r["test_res"]["acc"], "macro_f1": r["test_res"]["macro_f1"]}
    ablation_results["direction_a_aug"][cfg_name] = {
        "mean_acc": float(np.mean(f_accs)),
        "std_acc": float(np.std(f_accs)),
        "mean_macro_f1": float(np.mean(f_f1s)),
        "std_macro_f1": float(np.std(f_f1s)),
        "folds": f_detail,
    }
    print(f"  {cfg_name:24s} | Mean Acc={np.mean(f_accs)*100:.2f}% | Mean Macro-F1={np.mean(f_f1s)*100:.2f}%", flush=True)

ablation_results["direction_a_aug"]["A3_FullAug_WaveSpecMixup"] = {
    "mean_acc": ref_acc,
    "std_acc": float(np.std([f["test_acc"] for f in ref_fold_entries])),
    "mean_macro_f1": ref_f1,
    "std_macro_f1": float(np.std([f["test_macro_f1"] for f in ref_fold_entries])),
    "folds": ref_fold_detail,
}
print(f"  {'A3_FullAug_WaveSpecMixup':24s} | Mean Acc={ref_acc*100:.2f}% | Mean Macro-F1={ref_f1*100:.2f}% (Exp 1 ref)", flush=True)

# ---- HƯỚNG B: Feature Fusion Ablation (Mel vs Mel+MFCC vs Mel+SpectralRMS vs Full Fusion) ----
# ACOUSTIC_FEATS layout: [0:80]=MFCC(40 mean+std), [80:82]=Spectral Centroid, [82:84]=Spectral Bandwidth, [84:86]=RMS
fusion_configs = {
    "B1_Mel_Plus_MFCC": list(range(0, 80)),
    "B2_Mel_Plus_SpectralRMS": list(range(80, 86)),
    "B3_Mel_FullAcousticFusion": list(range(0, 86)),
}

print("\n--- Hướng B: Acoustic Feature Fusion Ablation ---", flush=True)
ablation_results["direction_b_fusion"]["B0_MelOnly"] = {
    "extra_dim": 0,
    "mean_acc": ref_acc,
    "std_acc": float(np.std([f["test_acc"] for f in ref_fold_entries])),
    "mean_macro_f1": ref_f1,
    "std_macro_f1": float(np.std([f["test_macro_f1"] for f in ref_fold_entries])),
    "folds": ref_fold_detail,
}
print(f"  {'B0_MelOnly':28s} (dim= 0) | Mean Acc={ref_acc*100:.2f}% | Mean Macro-F1={ref_f1*100:.2f}% (Exp 1 ref)", flush=True)

best_fusion_f1 = ref_f1
best_fusion_ckpt = None

for cfg_name, cols in fusion_configs.items():
    f_accs, f_f1s = [], []
    f_detail = {}
    best_cfg_val = -1.0
    best_cfg_ckpt = None
    for tf in ablation_folds:
        vf = (tf % 10) + 1
        tr_i = np.where((FOLDS != tf) & (FOLDS != vf))[0]
        va_i = np.where(FOLDS == vf)[0]
        te_i = np.where(FOLDS == tf)[0]
        r = train_one_fold(
            model_factory=lambda d=len(cols): UrbanFeatureFusionNet(BEST_MODEL_NAME, extra_dim=d, num_classes=CFG["num_classes"]),
            train_idx=tr_i, val_idx=va_i, test_idx=te_i,
            lr=CFG["lr_map"]["UrbanFusionNet"],
            aug_cfg=MAIN_AUG_CFG,
            epochs=CFG["epochs"],
            patience=CFG["patience"],
            extra_feat_cols=cols,
            seed=CFG["seed"] + tf,
        )
        f_accs.append(r["test_res"]["acc"])
        f_f1s.append(r["test_res"]["macro_f1"])
        f_detail[int(tf)] = {"acc": r["test_res"]["acc"], "macro_f1": r["test_res"]["macro_f1"]}
        if r["best_val_f1"] > best_cfg_val:
            best_cfg_val = r["best_val_f1"]
            best_cfg_ckpt = {
                "fusion_config": cfg_name,
                "backbone_name": BEST_MODEL_NAME,
                "extra_dim": len(cols),
                "state_dict": r["best_state"],
                "norm_mean": r["norm_mean"],
                "norm_std": r["norm_std"],
                "scaler_params": r["scaler_params"],
                "class_names": CLASS_NAMES,
                "preprocess_config": prod_ckpt["preprocess_config"],
                "selected_test_fold": int(tf),
                "selected_val_macro_f1": float(r["best_val_f1"]),
                "selected_test_acc": float(r["test_res"]["acc"]),
                "selected_test_macro_f1": float(r["test_res"]["macro_f1"]),
            }

    mean_a = float(np.mean(f_accs))
    mean_f = float(np.mean(f_f1s))
    ablation_results["direction_b_fusion"][cfg_name] = {
        "extra_dim": len(cols),
        "mean_acc": mean_a,
        "std_acc": float(np.std(f_accs)),
        "mean_macro_f1": mean_f,
        "std_macro_f1": float(np.std(f_f1s)),
        "delta_acc_vs_mel": mean_a - ref_acc,
        "delta_f1_vs_mel": mean_f - ref_f1,
        "folds": f_detail,
    }
    print(
        f"  {cfg_name:28s} (dim={len(cols):2d}) | Mean Acc={mean_a*100:.2f}% ({(mean_a-ref_acc)*100:+.2f}%) | "
        f"Mean Macro-F1={mean_f*100:.2f}% ({(mean_f-ref_f1)*100:+.2f}%)",
        flush=True,
    )
    if mean_f > best_fusion_f1:
        best_fusion_f1 = mean_f
        best_fusion_ckpt = best_cfg_ckpt

if best_fusion_ckpt is not None:
    torch.save(best_fusion_ckpt, OUTPUT_DIR / "best_fusion_model.pth")
    print(f"Saved improved Feature Fusion checkpoint: best_fusion_model.pth ({best_fusion_ckpt['fusion_config']})", flush=True)
""")

# ==============================================================================
# CELL 10: Publication-Grade Plots, Tables & Structured JSON/CSV Exports
# ==============================================================================
code(r"""
# ---- Plot 3: Training Curves (Representative Fold 10) ----
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
palette = {"UrbanCNN": "#0284c7", "UrbanResNet18": "#dc2626", "UrbanCRNN": "#16a34a"}

for mname in MODEL_NAMES:
    h = fold10_histories[mname]
    ep_x = np.arange(1, len(h["train_loss"]) + 1)
    axes[0].plot(ep_x, h["train_loss"], linestyle="--", alpha=0.55, color=palette[mname], label=f"{mname} Train")
    axes[0].plot(ep_x, h["val_loss"], linewidth=2.2, color=palette[mname], label=f"{mname} Val")
    axes[1].plot(ep_x, np.array(h["val_macro_f1"]) * 100, linewidth=2.2, color=palette[mname], label=mname)

axes[0].set_title("Fold 10 Train vs Validation Loss", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Cross-Entropy Loss")
axes[0].legend(fontsize=8, ncol=2)

axes[1].set_title("Fold 10 Validation Macro F1-Score (%)", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Macro F1 (%)")
axes[1].legend(fontsize=10)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "03_training_curves.png", dpi=150, bbox_inches="tight")
plt.close()

# ---- Plot 4: 10-Fold Model Comparison (Accuracy, Macro-F1, Fold Stability, CPU Latency) ----
fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

x_pos = np.arange(len(MODEL_NAMES))
w = 0.34
mean_accs = [cv_results[m]["mean_acc"] * 100 for m in MODEL_NAMES]
std_accs = [cv_results[m]["std_acc"] * 100 for m in MODEL_NAMES]
mean_f1s = [cv_results[m]["mean_macro_f1"] * 100 for m in MODEL_NAMES]
std_f1s = [cv_results[m]["std_macro_f1"] * 100 for m in MODEL_NAMES]

b1 = axes[0].bar(x_pos - w/2, mean_accs, w, yerr=std_accs, capsize=4, color="#2563eb", label="Mean Acc (%)")
b2 = axes[0].bar(x_pos + w/2, mean_f1s, w, yerr=std_f1s, capsize=4, color="#0d9488", label="Mean Macro-F1 (%)")
axes[0].set_xticks(x_pos)
axes[0].set_xticklabels(MODEL_NAMES)
axes[0].set_ylim(50, 100)
axes[0].set_title("10-Fold CV Performance (Mean ± Std)", fontsize=12, fontweight="bold")
axes[0].set_ylabel("Score (%)")
axes[0].legend()
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

# Per-fold test Macro-F1 trajectories
folds_x = np.arange(1, 11)
for mname in MODEL_NAMES:
    f1_seq = [f["test_macro_f1"] * 100 for f in cv_results[mname]["fold_metrics"]]
    axes[1].plot(folds_x, f1_seq, marker="o", linewidth=2.0, color=palette[mname], label=mname)
axes[1].set_xticks(folds_x)
axes[1].set_title("Per-Fold Test Macro-F1 Across 10 Folds", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Test Fold")
axes[1].set_ylabel("Macro F1 (%)")
axes[1].legend()

# CPU Latency vs OOF Macro-F1
cpu_ms = [cv_results[m]["latency"]["cpu_mean_ms"] for m in MODEL_NAMES]
oof_f1_vals = [cv_results[m]["oof_macro_f1"] * 100 for m in MODEL_NAMES]
bars_lat = axes[2].bar(MODEL_NAMES, cpu_ms, color=[palette[m] for m in MODEL_NAMES])
axes[2].set_title("Single-Clip (4s) CPU Inference Latency", fontsize=12, fontweight="bold")
axes[2].set_ylabel("Latency (ms / clip)")
for bar in bars_lat:
    h = bar.get_height()
    axes[2].text(bar.get_x() + bar.get_width()/2, h + 0.5, f"{h:.1f} ms", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "04_model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()

# ---- Plot 5: Normalized Confusion Matrices (All 3 Models Side-by-Side) ----
short_labels = ["AC", "Horn", "Child", "Dog", "Drill", "Engine", "Gun", "JackH", "Siren", "Music"]
fig, axes = plt.subplots(1, 3, figsize=(20, 6.2))
for idx, mname in enumerate(MODEL_NAMES):
    cm = np.array(cv_results[mname]["confusion_matrix"], dtype=np.float32)
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1.0) * 100.0
    sns.heatmap(
        cm_norm, annot=True, fmt=".1f", cmap="Blues", vmin=0, vmax=100,
        xticklabels=short_labels, yticklabels=short_labels,
        cbar=(idx == 2), ax=axes[idx], annot_kws={"size": 7.5}
    )
    axes[idx].set_title(
        f"{mname}\nOOF Acc={cv_results[mname]['oof_acc']*100:.2f}% | Macro-F1={cv_results[mname]['oof_macro_f1']*100:.2f}%",
        fontsize=11, fontweight="bold"
    )
    axes[idx].set_xlabel("Predicted Class")
    if idx == 0:
        axes[idx].set_ylabel("True Class")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "05_confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.close()

# ---- Plot 6: Per-Class F1-Score Across 10 UrbanSound8K Classes ----
fig, ax = plt.subplots(figsize=(14, 5.5))
x = np.arange(len(CLASS_NAMES))
w = 0.26
for idx, mname in enumerate(MODEL_NAMES):
    vals = [cv_results[mname]["per_class"][c]["f1"] * 100 for c in CLASS_NAMES]
    ax.bar(x + (idx - 1) * w, vals, w, color=palette[mname], label=mname)

ax.set_xticks(x)
ax.set_xticklabels([c.replace("_", "\n") for c in CLASS_NAMES], fontsize=9.5)
ax.set_ylim(0, 105)
ax.set_ylabel("F1-Score (%)")
ax.set_title("Per-Class 10-Fold Out-Of-Fold F1-Score Comparison", fontsize=13, fontweight="bold")
ax.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "06_per_class_f1.png", dpi=150, bbox_inches="tight")
plt.close()

# ---- Plot 7: Research Ablation Studies (Hướng A & Hướng B) ----
fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))

# Hướng A
a_keys = list(ablation_results["direction_a_aug"].keys())
a_labels = ["No Aug", "SpecAug\nOnly", "Wave Noise\n+ Shift", "Full Aug\n(Wave+Spec+Mix)"]
a_accs = [ablation_results["direction_a_aug"][k]["mean_acc"] * 100 for k in a_keys]
a_f1s = [ablation_results["direction_a_aug"][k]["mean_macro_f1"] * 100 for k in a_keys]
xa = np.arange(len(a_keys))
axes[0].bar(xa - 0.18, a_accs, 0.36, color="#2563eb", label="Accuracy (%)")
axes[0].bar(xa + 0.18, a_f1s, 0.36, color="#0d9488", label="Macro-F1 (%)")
axes[0].set_xticks(xa)
axes[0].set_xticklabels(a_labels)
axes[0].set_ylim(max(50, min(a_f1s) - 8), min(100, max(a_accs) + 6))
axes[0].set_title(f"Hướng A: Data Augmentation Ablation ({BEST_MODEL_NAME})", fontsize=11.5, fontweight="bold")
axes[0].set_ylabel("3-Fold Mean Score (%)")
axes[0].legend()
for i, (va, vf) in enumerate(zip(a_accs, a_f1s)):
    axes[0].text(i - 0.18, va + 0.4, f"{va:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[0].text(i + 0.18, vf + 0.4, f"{vf:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

# Hướng B
b_keys = list(ablation_results["direction_b_fusion"].keys())
b_labels = ["Mel Only\n(Baseline)", "Mel +\nMFCC (80)", "Mel +\nSpec+RMS (6)", "Mel + Full\nAcoustic (86)"]
b_accs = [ablation_results["direction_b_fusion"][k]["mean_acc"] * 100 for k in b_keys]
b_f1s = [ablation_results["direction_b_fusion"][k]["mean_macro_f1"] * 100 for k in b_keys]
xb = np.arange(len(b_keys))
axes[1].bar(xb - 0.18, b_accs, 0.36, color="#7c3aed", label="Accuracy (%)")
axes[1].bar(xb + 0.18, b_f1s, 0.36, color="#ea580c", label="Macro-F1 (%)")
axes[1].set_xticks(xb)
axes[1].set_xticklabels(b_labels)
axes[1].set_ylim(max(50, min(b_f1s) - 8), min(100, max(b_accs) + 6))
axes[1].set_title(f"Hướng B: Feature Fusion Ablation ({BEST_MODEL_NAME})", fontsize=11.5, fontweight="bold")
axes[1].set_ylabel("3-Fold Mean Score (%)")
axes[1].legend()
for i, (va, vf) in enumerate(zip(b_accs, b_f1s)):
    axes[1].text(i - 0.18, va + 0.4, f"{va:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[1].text(i + 0.18, vf + 0.4, f"{vf:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "07_ablation_studies.png", dpi=150, bbox_inches="tight")
plt.close()

# ---- Plot 8: Confidence Calibration & Unknown Rejection Curve ----
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(best_oof_conf[best_oof_correct], bins=30, alpha=0.70, color="#16a34a", label="Correct Predictions", density=True)
axes[0].hist(best_oof_conf[~best_oof_correct], bins=30, alpha=0.70, color="#dc2626", label="Misclassified Predictions", density=True)
axes[0].axvline(RECOMMENDED_UNKNOWN_THRESHOLD, color="#111827", linestyle="--", linewidth=2,
                label=f"Recommended Threshold ({RECOMMENDED_UNKNOWN_THRESHOLD:.2f})")
axes[0].set_title(f"Confidence Distribution ({BEST_MODEL_NAME} OOF)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Max Softmax Probability")
axes[0].set_ylabel("Density")
axes[0].legend()

thrs = [c["threshold"] for c in cal_curve]
covs = [c["coverage"] * 100 for c in cal_curve]
sacc = [c["selective_acc"] * 100 for c in cal_curve]
axes[1].plot(thrs, sacc, color="#2563eb", linewidth=2.2, label="Selective Accuracy (%)")
axes[1].plot(thrs, covs, color="#ea580c", linewidth=2.2, label="Coverage Retained (%)")
axes[1].axvline(RECOMMENDED_UNKNOWN_THRESHOLD, color="#111827", linestyle="--", linewidth=1.8)
axes[1].set_title("Unknown-Class Rejection Trade-off", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Confidence Threshold")
axes[1].set_ylabel("Percentage (%)")
axes[1].legend()

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "08_confidence_calibration.png", dpi=150, bbox_inches="tight")
plt.close()

# ---- Export Structured CSVs & JSON ----
summary_rows = []
for mname in MODEL_NAMES:
    r = cv_results[mname]
    summary_rows.append({
        "model": mname,
        "params_M": round(r["params"] / 1e6, 2),
        "ckpt_size_MB": r["ckpt_size_mb"],
        "cv10_acc_mean_pct": round(r["mean_acc"] * 100, 2),
        "cv10_acc_std_pct": round(r["std_acc"] * 100, 2),
        "cv10_f1_mean_pct": round(r["mean_macro_f1"] * 100, 2),
        "cv10_f1_std_pct": round(r["std_macro_f1"] * 100, 2),
        "oof_acc_pct": round(r["oof_acc"] * 100, 2),
        "oof_macro_precision_pct": round(r["oof_macro_precision"] * 100, 2),
        "oof_macro_recall_pct": round(r["oof_macro_recall"] * 100, 2),
        "oof_macro_f1_pct": round(r["oof_macro_f1"] * 100, 2),
        "gpu_latency_ms": round(r["latency"].get("gpu_mean_ms", 0.0), 2),
        "cpu_latency_ms": round(r["latency"]["cpu_mean_ms"], 2),
        "train_time_sec": r["total_train_time_sec"],
    })
summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(OUTPUT_DIR / "model_comparison_summary.csv", index=False)

per_class_rows = []
for c in CLASS_NAMES:
    row = {"class": c}
    for mname in MODEL_NAMES:
        pc = cv_results[mname]["per_class"][c]
        row[f"{mname}_P"] = round(pc["precision"] * 100, 2)
        row[f"{mname}_R"] = round(pc["recall"] * 100, 2)
        row[f"{mname}_F1"] = round(pc["f1"] * 100, 2)
    row["support"] = cv_results[MODEL_NAMES[0]]["per_class"][c]["support"]
    per_class_rows.append(row)
pd.DataFrame(per_class_rows).to_csv(OUTPUT_DIR / "per_class_metrics.csv", index=False)

ablation_rows = []
for k, v in ablation_results["direction_a_aug"].items():
    ablation_rows.append({
        "direction": "Direction_A_Augmentation",
        "experiment": k,
        "mean_acc_pct": round(v["mean_acc"] * 100, 2),
        "std_acc_pct": round(v["std_acc"] * 100, 2),
        "mean_macro_f1_pct": round(v["mean_macro_f1"] * 100, 2),
        "std_macro_f1_pct": round(v["std_macro_f1"] * 100, 2),
    })
for k, v in ablation_results["direction_b_fusion"].items():
    ablation_rows.append({
        "direction": "Direction_B_FeatureFusion",
        "experiment": k,
        "mean_acc_pct": round(v["mean_acc"] * 100, 2),
        "std_acc_pct": round(v["std_acc"] * 100, 2),
        "mean_macro_f1_pct": round(v["mean_macro_f1"] * 100, 2),
        "std_macro_f1_pct": round(v["std_macro_f1"] * 100, 2),
    })
pd.DataFrame(ablation_rows).to_csv(OUTPUT_DIR / "ablation_study_summary.csv", index=False)

# Top confused pairs for the winning model
best_cm = np.array(cv_results[BEST_MODEL_NAME]["confusion_matrix"])
confused_pairs = []
for i in range(10):
    for j in range(10):
        if i != j and best_cm[i, j] > 0:
            confused_pairs.append({
                "true": CLASS_NAMES[i],
                "predicted": CLASS_NAMES[j],
                "count": int(best_cm[i, j]),
                "pct_of_true": round(float(best_cm[i, j] / max(1, best_cm[i].sum()) * 100), 2),
            })
confused_pairs.sort(key=lambda d: d["count"], reverse=True)

model_config = {
    "project": "UrbanNoise AI",
    "best_model_name": BEST_MODEL_NAME,
    "class_names": CLASS_NAMES,
    "preprocess_config": prod_ckpt["preprocess_config"],
    "norm_mean": prod_ckpt["norm_mean"],
    "norm_std": prod_ckpt["norm_std"],
    "recommended_unknown_threshold": RECOMMENDED_UNKNOWN_THRESHOLD,
    "onnx_export": onnx_export_info,
}
with open(OUTPUT_DIR / "model_config.json", "w", encoding="utf-8") as f:
    json.dump(model_config, f, indent=2)

full_report = {
    "hardware": {"gpu_name": GPU_NAME, "n_gpus": N_GPUS, "pytorch": torch.__version__},
    "config": CFG,
    "eda_summary": eda_summary,
    "best_model_name": BEST_MODEL_NAME,
    "recommended_unknown_threshold": RECOMMENDED_UNKNOWN_THRESHOLD,
    "calibration_summary": rec_thr_entry,
    "top_confused_pairs": confused_pairs[:10],
    "onnx_export": onnx_export_info,
    "cv10_results": cv_results,
    "ablation_results": ablation_results,
}
with open(OUTPUT_DIR / "experiment_results.json", "w", encoding="utf-8") as f:
    json.dump(full_report, f, indent=2)

print("\n" + "=" * 92, flush=True)
print("FINAL MODEL COMPARISON TABLE (10-FOLD OFFICIAL URBANSOUND8K CV)", flush=True)
print("=" * 92, flush=True)
print(summary_df.to_string(index=False), flush=True)

print("\nTOP 5 CONFUSED CLASS PAIRS (" + BEST_MODEL_NAME + "):", flush=True)
for cp in confused_pairs[:5]:
    print(f"  {cp['true']:18s} -> {cp['predicted']:18s}: {cp['count']:3d} clips ({cp['pct_of_true']:.1f}%)", flush=True)

print("\nOUTPUT ARTIFACTS IN /kaggle/working:", flush=True)
for p in sorted(OUTPUT_DIR.iterdir()):
    if p.is_file():
        print(f"  {p.name:36s} {p.stat().st_size / (1024*1024):7.2f} MB", flush=True)

print("\nALL DONE!", flush=True)
""")

nb = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.11.0",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
NOTEBOOK_PATH.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Validated {len(CELLS)} cells and wrote {NOTEBOOK_PATH} ({NOTEBOOK_PATH.stat().st_size:,} bytes)")
