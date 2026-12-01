"""Dataset discovery, leakage-free splitting, feature building and class weighting.

Expected layout: <data_dir>/<class_name>/*.{wav,flac,ogg}
Class names are sorted alphabetically for deterministic label indexing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from sound_engine.augment import Augmenter
from sound_engine.config import AudioConfig, AugmentConfig
from sound_engine.features import compute_norm_stats, load_waveform, standardize, waveform_to_logmel

AUDIO_EXTENSIONS: tuple[str, ...] = (".wav", ".flac", ".ogg")


@dataclass
class DatasetIndex:
    """File-level index of a labeled audio dataset."""

    filepaths: list[Path]
    labels: list[int]
    class_names: list[str]

    @property
    def label_to_idx(self) -> dict[str, int]:
        return {name: i for i, name in enumerate(self.class_names)}

    @property
    def idx_to_label(self) -> dict[int, str]:
        return {i: name for i, name in enumerate(self.class_names)}

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    def counts(self) -> dict[str, int]:
        arr = np.asarray(self.labels)
        return {name: int((arr == i).sum()) for i, name in enumerate(self.class_names)}


@dataclass
class PreparedData:
    """Model-ready, standardized feature arrays plus the metadata needed to serve them."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    class_names: list[str]
    norm_stats: dict[str, float]
    class_weight: dict[int, float]
    train_files: list[Path] = field(default_factory=list)
    val_files: list[Path] = field(default_factory=list)


def scan_dataset(
    data_dir: Union[str, Path],
    extensions: Sequence[str] = AUDIO_EXTENSIONS,
    max_files_per_class: Optional[int] = None,
) -> DatasetIndex:
    """Discover classes (sub-directories) and their audio files."""
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Data directory not found: {root}")

    exts = {e.lower() for e in extensions}
    class_names: list[str] = []
    per_class: list[list[Path]] = []
    for sub in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        files = sorted(f for f in sub.iterdir() if f.is_file() and f.suffix.lower() in exts)
        if max_files_per_class is not None:
            files = files[:max_files_per_class]
        if files:
            class_names.append(sub.name)
            per_class.append(files)

    if len(class_names) < 2:
        raise ValueError(f"Need at least 2 classes with audio files under {root}, found {class_names}")

    filepaths: list[Path] = []
    labels: list[int] = []
    for idx, files in enumerate(per_class):
        filepaths.extend(files)
        labels.extend([idx] * len(files))
    return DatasetIndex(filepaths=filepaths, labels=labels, class_names=class_names)


def stratified_split(
    filepaths: Sequence[Path],
    labels: Sequence[int],
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[list[Path], list[int], list[Path], list[int]]:
    """Stratified train/validation split on raw file paths (before any augmentation)."""
    labels_arr = np.asarray(labels)
    classes, counts = np.unique(labels_arr, return_counts=True)
    if counts.min() < 2:
        raise ValueError("Every class needs at least 2 files for a stratified split")

    n_total = len(labels_arr)
    n_val = max(int(round(n_total * val_fraction)), len(classes))
    n_val = min(n_val, n_total - len(classes))

    tr_f, va_f, tr_y, va_y = train_test_split(
        list(filepaths),
        labels_arr.tolist(),
        test_size=n_val,
        stratify=labels_arr,
        random_state=seed,
        shuffle=True,
    )
    return list(tr_f), [int(v) for v in tr_y], list(va_f), [int(v) for v in va_y]


def compute_balanced_class_weights(labels: Sequence[int], num_classes: int) -> dict[int, float]:
    """Balanced class weights: n_samples / (n_classes * count_c). Missing classes get 1.0."""
    labels_arr = np.asarray(labels)
    present = np.unique(labels_arr)
    weights = compute_class_weight(class_weight="balanced", classes=present, y=labels_arr)
    result = {i: 1.0 for i in range(num_classes)}
    result.update({int(c): float(w) for c, w in zip(present, weights)})
    return result


def build_features(
    filepaths: Sequence[Path],
    labels: Sequence[int],
    audio_config: AudioConfig,
    augmenter: Optional[Augmenter] = None,
    copies_per_clip: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build raw (unstandardized) log-Mel features.

    Returns:
        (x_clean, y_clean, x_aug, y_aug), each x of shape (N, n_mels, frames, 1).
        The augmented arrays are empty when no augmenter is given.
    """
    clean_x: list[np.ndarray] = []
    aug_x: list[np.ndarray] = []
    aug_y: list[int] = []
    for path, label in zip(filepaths, labels):
        y = load_waveform(path, audio_config)
        clean_x.append(waveform_to_logmel(y, audio_config)[..., np.newaxis])
        if augmenter is not None:
            for _ in range(copies_per_clip):
                y_aug = augmenter.augment_waveform(y)
                spec = waveform_to_logmel(y_aug, audio_config)[..., np.newaxis]
                aug_x.append(augmenter.augment_spectrogram(spec))
                aug_y.append(int(label))

    shape = (0,) + audio_config.input_shape
    x_clean = np.stack(clean_x).astype(np.float32) if clean_x else np.zeros(shape, np.float32)
    x_aug = np.stack(aug_x).astype(np.float32) if aug_x else np.zeros(shape, np.float32)
    return x_clean, np.asarray(labels, dtype=np.int64), x_aug, np.asarray(aug_y, dtype=np.int64)


def prepare_datasets(
    data_dir: Union[str, Path],
    audio_config: AudioConfig,
    augment_config: AugmentConfig,
    val_fraction: float = 0.2,
    seed: int = 42,
    max_files_per_class: Optional[int] = None,
) -> PreparedData:
    """Scan, split, augment (train only), normalize (train stats only) and weight a dataset."""
    index = scan_dataset(data_dir, max_files_per_class=max_files_per_class)
    tr_f, tr_y, va_f, va_y = stratified_split(index.filepaths, index.labels, val_fraction, seed)

    augmenter = Augmenter(audio_config, augment_config) if augment_config.enabled else None
    copies = augment_config.copies_per_clip if augmenter is not None else 0
    x_tr_clean, y_tr_clean, x_tr_aug, y_tr_aug = build_features(
        tr_f, tr_y, audio_config, augmenter=augmenter, copies_per_clip=copies
    )
    x_val, y_val, _, _ = build_features(va_f, va_y, audio_config)

    # Normalization statistics come strictly from the unaugmented training split.
    norm_stats = compute_norm_stats(x_tr_clean)

    x_train = np.concatenate([x_tr_clean, x_tr_aug], axis=0)
    y_train = np.concatenate([y_tr_clean, y_tr_aug], axis=0)

    return PreparedData(
        x_train=standardize(x_train, norm_stats),
        y_train=y_train,
        x_val=standardize(x_val, norm_stats),
        y_val=y_val,
        class_names=index.class_names,
        norm_stats=norm_stats,
        class_weight=compute_balanced_class_weights(y_train, index.num_classes),
        train_files=tr_f,
        val_files=va_f,
    )
