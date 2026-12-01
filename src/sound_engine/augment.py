"""Leakage-free waveform and spectrogram augmentations.

These functions are only ever applied to clips from the training split (see
dataset.py). Every function takes an explicit numpy Generator so results are
reproducible.
"""

from __future__ import annotations

from typing import Optional

import librosa
import numpy as np

from sound_engine.config import AudioConfig, AugmentConfig
from sound_engine.features import fix_length


def random_time_shift(y: np.ndarray, rng: np.random.Generator, max_frac: float = 0.15) -> np.ndarray:
    """Circularly shift the waveform by a random amount within +/- max_frac of its length."""
    max_shift = int(len(y) * max_frac)
    if max_shift <= 0:
        return y.copy()
    shift = int(rng.integers(-max_shift, max_shift + 1))
    return np.roll(y, shift)


def random_pitch_shift(
    y: np.ndarray, sr: int, rng: np.random.Generator, max_semitones: float = 2.0
) -> np.ndarray:
    """Shift the pitch by a random number of semitones in [-max_semitones, max_semitones]."""
    n_steps = float(rng.uniform(-max_semitones, max_semitones))
    shifted = librosa.effects.pitch_shift(y=y, sr=sr, n_steps=n_steps)
    return fix_length(shifted.astype(np.float32), len(y))


def random_time_stretch(
    y: np.ndarray, rng: np.random.Generator, min_rate: float = 0.9, max_rate: float = 1.1
) -> np.ndarray:
    """Time-stretch by a random rate and restore the original length."""
    rate = float(rng.uniform(min_rate, max_rate))
    stretched = librosa.effects.time_stretch(y=y, rate=rate)
    return fix_length(stretched.astype(np.float32), len(y))


def add_gaussian_noise(
    y: np.ndarray, rng: np.random.Generator, snr_db_min: float = 15.0, snr_db_max: float = 30.0
) -> np.ndarray:
    """Add white Gaussian noise at a random signal-to-noise ratio (in dB)."""
    snr_db = float(rng.uniform(snr_db_min, snr_db_max))
    signal_power = float(np.mean(y.astype(np.float64) ** 2))
    if signal_power <= 0.0:
        signal_power = 1e-8
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=y.shape)
    return (y + noise).astype(np.float32)


def spec_augment(
    spec: np.ndarray,
    rng: np.random.Generator,
    freq_mask_max_width: int = 15,
    time_mask_max_width: int = 8,
    num_freq_masks: int = 1,
    num_time_masks: int = 1,
    mask_value: Optional[float] = None,
) -> np.ndarray:
    """SpecAugment frequency and time masking.

    Accepts a (n_mels, frames) or (n_mels, frames, channels) spectrogram and returns
    a masked copy of the same shape. Masked regions are filled with mask_value, or
    with the spectrogram mean when mask_value is None.
    """
    out = np.array(spec, dtype=np.float32, copy=True)
    n_mels, n_frames = out.shape[0], out.shape[1]
    fill = float(out.mean()) if mask_value is None else float(mask_value)

    for _ in range(num_freq_masks):
        width = int(rng.integers(0, min(freq_mask_max_width, n_mels) + 1))
        if width == 0:
            continue
        start = int(rng.integers(0, n_mels - width + 1))
        out[start : start + width, ...] = fill

    for _ in range(num_time_masks):
        width = int(rng.integers(0, min(time_mask_max_width, n_frames) + 1))
        if width == 0:
            continue
        start = int(rng.integers(0, n_frames - width + 1))
        out[:, start : start + width, ...] = fill

    return out


class Augmenter:
    """Applies the configured random augmentation chain to waveforms and spectrograms."""

    def __init__(self, audio_config: AudioConfig, augment_config: AugmentConfig):
        self.audio_config = audio_config
        self.config = augment_config
        self.rng = np.random.default_rng(augment_config.seed)

    def _maybe(self, prob: float) -> bool:
        return prob > 0.0 and float(self.rng.random()) < prob

    def augment_waveform(self, y: np.ndarray) -> np.ndarray:
        cfg = self.config
        out = np.asarray(y, dtype=np.float32)
        if self._maybe(cfg.time_stretch_prob):
            out = random_time_stretch(out, self.rng, cfg.time_stretch_min_rate, cfg.time_stretch_max_rate)
        if self._maybe(cfg.pitch_shift_prob):
            out = random_pitch_shift(
                out, self.audio_config.sample_rate, self.rng, cfg.pitch_shift_max_semitones
            )
        if self._maybe(cfg.time_shift_prob):
            out = random_time_shift(out, self.rng, cfg.time_shift_max_frac)
        if self._maybe(cfg.noise_prob):
            out = add_gaussian_noise(out, self.rng, cfg.noise_snr_db_min, cfg.noise_snr_db_max)
        return fix_length(out, self.audio_config.target_samples)

    def augment_spectrogram(self, spec: np.ndarray) -> np.ndarray:
        cfg = self.config
        if not self._maybe(cfg.spec_augment_prob):
            return spec
        return spec_augment(
            spec,
            self.rng,
            freq_mask_max_width=cfg.freq_mask_max_width,
            time_mask_max_width=cfg.time_mask_max_width,
            num_freq_masks=cfg.num_freq_masks,
            num_time_masks=cfg.num_time_masks,
        )
