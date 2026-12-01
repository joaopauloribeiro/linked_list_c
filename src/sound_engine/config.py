"""Pydantic configuration schemas for the sound engine.

All shape-defining quantities (target_samples, target_frames, input_shape) are
derived deterministically from AudioConfig so that training and inference always
produce tensors of exactly the same dimensions.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class AudioConfig(BaseModel):
    """Waveform and log-Mel spectrogram parameters shared by training and serving."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_rate: int = Field(22050, gt=0)
    duration_sec: float = Field(1.5, gt=0.0)
    n_mels: int = Field(128, gt=0)
    n_fft: int = Field(2048, gt=0)
    hop_length: int = Field(512, gt=0)
    fmin: float = Field(50.0, ge=0.0)
    fmax: float = Field(10000.0, gt=0.0)
    top_db: float = Field(80.0, gt=0.0)

    @model_validator(mode="after")
    def _check_frequencies(self) -> "AudioConfig":
        nyquist = self.sample_rate / 2.0
        if self.fmax > nyquist:
            raise ValueError(f"fmax ({self.fmax}) must not exceed Nyquist ({nyquist})")
        if self.fmin >= self.fmax:
            raise ValueError(f"fmin ({self.fmin}) must be lower than fmax ({self.fmax})")
        return self

    @property
    def target_samples(self) -> int:
        """Exact number of waveform samples every clip is padded or trimmed to."""
        return int(round(self.sample_rate * self.duration_sec))

    @property
    def target_frames(self) -> int:
        """Exact number of spectrogram frames (librosa centered STFT convention)."""
        return 1 + self.target_samples // self.hop_length

    @property
    def input_shape(self) -> tuple[int, int, int]:
        """Model input shape: (n_mels, target_frames, 1)."""
        return (self.n_mels, self.target_frames, 1)


class AugmentConfig(BaseModel):
    """Augmentation parameters. Augmentation is applied to the training split only."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    copies_per_clip: int = Field(2, ge=0, description="Augmented copies per training clip")
    seed: int = 1234

    time_shift_prob: float = Field(0.5, ge=0.0, le=1.0)
    time_shift_max_frac: float = Field(0.15, ge=0.0, le=1.0)

    pitch_shift_prob: float = Field(0.5, ge=0.0, le=1.0)
    pitch_shift_max_semitones: float = Field(2.0, ge=0.0)

    time_stretch_prob: float = Field(0.0, ge=0.0, le=1.0)
    time_stretch_min_rate: float = Field(0.9, gt=0.0)
    time_stretch_max_rate: float = Field(1.1, gt=0.0)

    noise_prob: float = Field(0.5, ge=0.0, le=1.0)
    noise_snr_db_min: float = 15.0
    noise_snr_db_max: float = 30.0

    spec_augment_prob: float = Field(0.5, ge=0.0, le=1.0)
    freq_mask_max_width: int = Field(15, ge=0)
    time_mask_max_width: int = Field(8, ge=0)
    num_freq_masks: int = Field(1, ge=0)
    num_time_masks: int = Field(1, ge=0)

    @model_validator(mode="after")
    def _check_ranges(self) -> "AugmentConfig":
        if self.noise_snr_db_min > self.noise_snr_db_max:
            raise ValueError("noise_snr_db_min must be <= noise_snr_db_max")
        if self.time_stretch_min_rate > self.time_stretch_max_rate:
            raise ValueError("time_stretch_min_rate must be <= time_stretch_max_rate")
        return self


class TrainConfig(BaseModel):
    """Training loop, model architecture and artifact parameters."""

    model_config = ConfigDict(extra="forbid")

    run_name: str = "run"
    artifacts_dir: str = "artifacts"

    epochs: int = Field(60, gt=0)
    batch_size: int = Field(16, gt=0)
    learning_rate: float = Field(1e-3, gt=0.0)
    val_fraction: float = Field(0.2, gt=0.0, lt=1.0)
    seed: int = 42
    use_class_weights: bool = True

    early_stopping_patience: int = Field(10, ge=0)
    reduce_lr_patience: int = Field(4, ge=0)
    reduce_lr_factor: float = Field(0.5, gt=0.0, lt=1.0)
    min_lr: float = Field(1e-5, ge=0.0)

    conv_filters: tuple[int, ...] = (16, 32, 64)
    kernel_size: int = Field(3, gt=0)
    dropout: float = Field(0.25, ge=0.0, lt=1.0)
    dense_units: int = Field(64, gt=0)
    bn_momentum: float = Field(0.9, gt=0.0, lt=1.0)
    frequency_coordinates: bool = True

    verbose: int = Field(0, ge=0, le=2)
    max_files_per_class: Optional[int] = Field(None, gt=0)
