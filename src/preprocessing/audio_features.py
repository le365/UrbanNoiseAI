"""Unified audio loading and acoustic feature extraction for UrbanNoise AI.

Guarantees identical preprocessing between Kaggle GPU training and local real-time inference:
- 22,050 Hz, Mono, 4.0s window (88,200 samples)
- STFT: n_fft=2048, hop_length=512, Hann window
- Log-Mel Spectrogram: 128 Mel bands (0 - 11,025 Hz, slaney norm/scale, top_db=80)
- Optional 86-dim Acoustic Descriptor Vector: MFCC(40 mean+std) + Spectral Centroid + Bandwidth + RMS
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import librosa
import numpy as np
import scipy.signal
import soundfile as sf

DEFAULT_PREPROCESS_CONFIG: Dict = {
    "sample_rate": 22050,
    "channels": 1,
    "duration": 4.0,
    "n_samples": 88200,
    "n_fft": 2048,
    "hop_length": 512,
    "n_mels": 128,
    "n_mfcc": 40,
    "fmin": 0.0,
    "fmax": 11025.0,
    "top_db": 80.0,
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


def load_audio_segment(
    filepath: str,
    sr: int = 22050,
    duration: float = 4.0,
) -> np.ndarray:
    """Load an audio file into a mono float32 waveform of exact length sr * duration."""
    n_samples = int(round(sr * duration))
    try:
        y, orig_sr = sf.read(filepath, dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        if orig_sr != sr and len(y) > 0:
            g = math.gcd(sr, int(orig_sr))
            up, down = sr // g, int(orig_sr) // g
            if up <= 1000 and down <= 1000:
                y = scipy.signal.resample_poly(y, up, down).astype(np.float32)
            else:
                y = librosa.resample(y, orig_sr=orig_sr, target_sr=sr).astype(np.float32)
    except Exception:
        y, _ = librosa.load(filepath, sr=sr, mono=True)
        y = y.astype(np.float32)

    y = np.clip(np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)
    out = np.zeros(n_samples, dtype=np.float32)
    n_cp = min(len(y), n_samples)
    if n_cp > 0:
        out[:n_cp] = y[:n_cp]
    return out


def extract_log_mel(
    y: np.ndarray,
    sr: int = 22050,
    n_fft: int = 2048,
    hop_length: int = 512,
    n_mels: int = 128,
    fmin: float = 0.0,
    fmax: float = 11025.0,
    top_db: float = 80.0,
) -> np.ndarray:
    """Compute Log-Mel Spectrogram (128, 173) matching Kaggle GPU training bit-for-bit."""
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax,
        htk=False,
        norm="slaney",
        pad_mode="reflect",
    )
    log_mel = librosa.power_to_db(mel, ref=np.max, top_db=top_db).astype(np.float32)
    return log_mel


def extract_acoustic_descriptors(
    y: np.ndarray,
    sr: int = 22050,
    n_fft: int = 2048,
    hop_length: int = 512,
    n_mels: int = 128,
    n_mfcc: int = 40,
    fmin: float = 0.0,
    fmax: float = 11025.0,
    top_db: float = 80.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return both Log-Mel Spectrogram (128, 173) and 86-dim Acoustic Descriptor Vector."""
    log_mel = extract_log_mel(y, sr, n_fft, hop_length, n_mels, fmin, fmax, top_db)
    mfcc = librosa.feature.mfcc(S=log_mel, n_mfcc=n_mfcc, dct_type=2, norm="ortho")
    stft_mag = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    centroid = librosa.feature.spectral_centroid(S=stft_mag, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(S=stft_mag, sr=sr)
    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length)

    vec = np.concatenate([
        mfcc.mean(axis=1),
        mfcc.std(axis=1),
        [centroid.mean(), centroid.std(), bandwidth.mean(), bandwidth.std(), rms.mean(), rms.std()],
    ]).astype(np.float32)
    return log_mel, np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
