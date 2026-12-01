"""Deterministic waveform -> log-Mel spectrogram feature extraction.

The same functions are used by the dataset builder (training) and by the
predictor (serving), which guarantees zero train/serve skew.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional, Union

import librosa
import numpy as np
import soundfile as sf

from sound_engine.config import AudioConfig

AudioSource = Union[str, Path, np.ndarray]


def to_mono(audio: np.ndarray) -> np.ndarray:
    """Convert a 1D or 2D (samples x channels or channels x samples) array to mono float32."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 1:
        return audio
    if audio.ndim != 2:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {audio.shape}")
    # Treat the smaller dimension as the channel axis.
    channel_axis = 0 if audio.shape[0] < audio.shape[1] else 1
    return audio.mean(axis=channel_axis).astype(np.float32)


def fix_length(y: np.ndarray, target_samples: int) -> np.ndarray:
    """Zero-pad (at the end) or trim a 1D waveform to exactly target_samples."""
    n = y.shape[0]
    if n == target_samples:
        return y
    if n > target_samples:
        return y[:target_samples]
    return np.pad(y, (0, target_samples - n), mode="constant")


def read_audio_file(path: Union[str, Path]) -> tuple[np.ndarray, int]:
    """Read an audio file (wav, flac, ogg) and return (mono float32 waveform, sample rate)."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return to_mono(data.T if data.shape[1] > 1 else data[:, 0]), int(sr)


def load_waveform(
    source: AudioSource,
    config: AudioConfig,
    orig_sr: Optional[int] = None,
) -> np.ndarray:
    """Load a file path or raw array, resample to config.sample_rate, convert to mono,
    and pad or trim to config.target_samples.

    Args:
        source: Path to an audio file, or a raw waveform array.
        config: Audio configuration.
        orig_sr: Sample rate of a raw waveform. Required when source is an array.

    Returns:
        1D float32 array of length config.target_samples.
    """
    if isinstance(source, (str, Path)):
        y, sr = read_audio_file(source)
    else:
        if orig_sr is None:
            raise ValueError("orig_sr is required when passing a raw waveform array")
        y, sr = to_mono(source), int(orig_sr)

    y = np.nan_to_num(y.astype(np.float32, copy=False))
    if sr != config.sample_rate:
        y = librosa.resample(y=y, orig_sr=sr, target_sr=config.sample_rate).astype(np.float32)
    return fix_length(y, config.target_samples)


def waveform_to_logmel(y: np.ndarray, config: AudioConfig) -> np.ndarray:
    """Compute a (n_mels, target_frames) float32 log-Mel spectrogram from a fixed-length waveform."""
    if y.shape != (config.target_samples,):
        y = fix_length(to_mono(y), config.target_samples)
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=config.sample_rate,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        n_mels=config.n_mels,
        fmin=config.fmin,
        fmax=config.fmax,
        power=2.0,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max, top_db=config.top_db)
    log_mel = log_mel.astype(np.float32)
    expected = (config.n_mels, config.target_frames)
    if log_mel.shape != expected:
        raise RuntimeError(f"Spectrogram shape {log_mel.shape} != expected {expected}")
    return log_mel


def extract_features(
    source: AudioSource,
    config: AudioConfig,
    orig_sr: Optional[int] = None,
) -> np.ndarray:
    """Full deterministic pipeline: source -> (n_mels, target_frames, 1) float32 tensor."""
    y = load_waveform(source, config, orig_sr=orig_sr)
    return waveform_to_logmel(y, config)[..., np.newaxis]


def compute_norm_stats(features: np.ndarray) -> dict[str, float]:
    """Compute dataset-level scalar mean and std over a stack of spectrograms."""
    features = np.asarray(features, dtype=np.float64)
    mean = float(features.mean())
    std = float(features.std())
    return {"mean": mean, "std": max(std, 1e-6)}


def standardize(features: np.ndarray, norm_stats: Mapping[str, float]) -> np.ndarray:
    """Apply dataset-level standardization computed on the unaugmented training split."""
    return ((features - norm_stats["mean"]) / norm_stats["std"]).astype(np.float32)
