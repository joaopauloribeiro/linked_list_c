"""Self-contained inference engine.

An artifact directory (model.keras + metadata.json) is all that is needed: the
audio configuration, label map and normalization statistics are restored from
metadata.json so serving uses exactly the training feature pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Union

import keras
import numpy as np

from sound_engine.config import AudioConfig
from sound_engine.features import extract_features, standardize
from sound_engine.model import FrequencyCoordinates  # noqa: F401  (registers custom layer)

Prediction = tuple[str, float, dict[str, float]]


class AudioPredictor:
    """Classifies waveforms or audio files with a trained spectrogram model."""

    def __init__(
        self,
        model: keras.Model,
        audio_config: AudioConfig,
        idx_to_label: Mapping[int, str],
        norm_stats: Mapping[str, float],
    ):
        self.model = model
        self.audio_config = audio_config
        self.idx_to_label = {int(k): str(v) for k, v in idx_to_label.items()}
        self.norm_stats = {k: float(v) for k, v in norm_stats.items()}
        self.class_names = [self.idx_to_label[i] for i in sorted(self.idx_to_label)]

        expected = tuple(audio_config.input_shape)
        actual = tuple(int(d) for d in model.input_shape[1:])
        if actual != expected:
            raise ValueError(f"Model input shape {actual} does not match AudioConfig {expected}")

    @classmethod
    def from_artifact(cls, artifact_dir: Union[str, Path]) -> "AudioPredictor":
        artifact_dir = Path(artifact_dir)
        metadata: dict[str, Any] = json.loads((artifact_dir / "metadata.json").read_text(encoding="ascii"))
        model = keras.saving.load_model(artifact_dir / "model.keras", compile=False)
        return cls(
            model=model,
            audio_config=AudioConfig(**metadata["audio_config"]),
            idx_to_label={int(k): v for k, v in metadata["idx_to_label"].items()},
            norm_stats=metadata["norm_stats"],
        )

    def _features(self, source, orig_sr=None) -> np.ndarray:
        spec = extract_features(source, self.audio_config, orig_sr=orig_sr)
        return standardize(spec, self.norm_stats)

    def _decode(self, probs: np.ndarray) -> Prediction:
        idx = int(np.argmax(probs))
        all_probs = {self.idx_to_label[i]: float(p) for i, p in enumerate(probs)}
        return self.idx_to_label[idx], float(probs[idx]), all_probs

    def predict_proba_batch(self, features: np.ndarray) -> np.ndarray:
        """Run the model on standardized features of shape (N, n_mels, frames, 1)."""
        return keras.ops.convert_to_numpy(self.model(features, training=False))

    def predict_waveform(self, audio: np.ndarray, orig_sr: int) -> Prediction:
        """Classify a raw waveform. Returns (label, confidence, {label: probability})."""
        x = self._features(np.asarray(audio), orig_sr=orig_sr)[np.newaxis, ...]
        return self._decode(self.predict_proba_batch(x)[0])

    def predict_file(self, path: Union[str, Path]) -> Prediction:
        """Classify an audio file. Returns (label, confidence, {label: probability})."""
        x = self._features(Path(path))[np.newaxis, ...]
        return self._decode(self.predict_proba_batch(x)[0])
