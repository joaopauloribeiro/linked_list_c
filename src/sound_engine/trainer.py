"""Training loop, evaluation report and artifact persistence.

Artifacts written to <artifacts_dir>/<run_name>/:
    model.keras      Trained model (best weights restored).
    checkpoint.keras Best checkpoint written during training.
    metadata.json    AudioConfig, label maps and normalization stats for serving.
    metrics.json     Classification report, confusion matrix and training history.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import keras
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from sound_engine.config import AudioConfig, AugmentConfig, TrainConfig
from sound_engine.dataset import PreparedData, prepare_datasets
from sound_engine.model import build_cnn

MODEL_FILENAME = "model.keras"
CHECKPOINT_FILENAME = "checkpoint.keras"
METADATA_FILENAME = "metadata.json"
METRICS_FILENAME = "metrics.json"


@dataclass
class TrainResult:
    artifact_dir: Path
    model: keras.Model
    history: dict[str, list[float]]
    metrics: dict[str, Any]


def format_confusion_matrix(matrix: np.ndarray, class_names: Sequence[str]) -> str:
    """Render a confusion matrix as a plain ASCII table (rows = true, cols = predicted)."""
    width = max(8, max(len(n) for n in class_names) + 2)
    header = "true\\pred".ljust(width) + "".join(n.rjust(width) for n in class_names)
    lines = [header, "-" * len(header)]
    for name, row in zip(class_names, matrix):
        lines.append(name.ljust(width) + "".join(str(int(v)).rjust(width) for v in row))
    return "\n".join(lines)


def evaluate(
    model: keras.Model, x: np.ndarray, y: np.ndarray, class_names: Sequence[str]
) -> dict[str, Any]:
    """Compute accuracy, precision/recall/F1 report and confusion matrix."""
    probs = model.predict(x, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    labels = list(range(len(class_names)))
    report_text = classification_report(
        y, y_pred, labels=labels, target_names=list(class_names), digits=3, zero_division=0
    )
    report_dict = classification_report(
        y, y_pred, labels=labels, target_names=list(class_names), output_dict=True, zero_division=0
    )
    matrix = confusion_matrix(y, y_pred, labels=labels)
    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "classification_report": report_dict,
        "classification_report_text": report_text,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_text": format_confusion_matrix(matrix, class_names),
        "class_names": list(class_names),
    }


def build_metadata(
    audio_config: AudioConfig,
    class_names: Sequence[str],
    norm_stats: dict[str, float],
    train_config: Optional[TrainConfig] = None,
    augment_config: Optional[AugmentConfig] = None,
) -> dict[str, Any]:
    """Assemble everything the predictor needs to reproduce the feature pipeline."""
    return {
        "format_version": 1,
        "audio_config": audio_config.model_dump(),
        "input_shape": list(audio_config.input_shape),
        "class_names": list(class_names),
        "label_to_idx": {name: i for i, name in enumerate(class_names)},
        "idx_to_label": {str(i): name for i, name in enumerate(class_names)},
        "norm_stats": {k: float(v) for k, v in norm_stats.items()},
        "train_config": train_config.model_dump(mode="json") if train_config else None,
        "augment_config": augment_config.model_dump(mode="json") if augment_config else None,
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="ascii")


def train_on_prepared(
    data: PreparedData,
    audio_config: AudioConfig,
    train_config: TrainConfig,
    augment_config: Optional[AugmentConfig] = None,
) -> TrainResult:
    """Train a CNN on already prepared arrays and save all artifacts."""
    keras.utils.set_random_seed(train_config.seed)

    artifact_dir = Path(train_config.artifacts_dir) / train_config.run_name
    artifact_dir.mkdir(parents=True, exist_ok=True)

    num_classes = len(data.class_names)
    model = build_cnn(
        input_shape=audio_config.input_shape,
        num_classes=num_classes,
        conv_filters=train_config.conv_filters,
        kernel_size=train_config.kernel_size,
        dropout=train_config.dropout,
        dense_units=train_config.dense_units,
        bn_momentum=train_config.bn_momentum,
        frequency_coordinates=train_config.frequency_coordinates,
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=train_config.learning_rate),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=train_config.early_stopping_patience,
            restore_best_weights=True,
            verbose=train_config.verbose,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=train_config.reduce_lr_factor,
            patience=train_config.reduce_lr_patience,
            min_lr=train_config.min_lr,
            verbose=train_config.verbose,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(artifact_dir / CHECKPOINT_FILENAME),
            monitor="val_loss",
            save_best_only=True,
            verbose=train_config.verbose,
        ),
    ]

    history = model.fit(
        data.x_train,
        data.y_train,
        validation_data=(data.x_val, data.y_val),
        epochs=train_config.epochs,
        batch_size=train_config.batch_size,
        class_weight=data.class_weight if train_config.use_class_weights else None,
        callbacks=callbacks,
        shuffle=True,
        verbose=train_config.verbose,
    )
    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}

    metrics = evaluate(model, data.x_val, data.y_val, data.class_names)
    print("Validation classification report:")
    print(metrics["classification_report_text"])
    print("Validation confusion matrix:")
    print(metrics["confusion_matrix_text"])

    model.save(artifact_dir / MODEL_FILENAME)
    _write_json(
        artifact_dir / METADATA_FILENAME,
        build_metadata(audio_config, data.class_names, data.norm_stats, train_config, augment_config),
    )
    metrics_payload = {
        **metrics,
        "history": history_dict,
        "epochs_run": len(history_dict.get("loss", [])),
        "num_train_samples": int(data.x_train.shape[0]),
        "num_val_samples": int(data.x_val.shape[0]),
        "class_weight": {str(k): v for k, v in data.class_weight.items()},
    }
    _write_json(artifact_dir / METRICS_FILENAME, metrics_payload)
    print(f"Artifacts saved to {artifact_dir}")

    return TrainResult(artifact_dir=artifact_dir, model=model, history=history_dict, metrics=metrics_payload)


def train(
    data_dir: Union[str, Path],
    audio_config: Optional[AudioConfig] = None,
    augment_config: Optional[AugmentConfig] = None,
    train_config: Optional[TrainConfig] = None,
) -> TrainResult:
    """End-to-end: scan -> split -> augment -> normalize -> train -> evaluate -> save."""
    audio_config = audio_config or AudioConfig()
    augment_config = augment_config or AugmentConfig()
    train_config = train_config or TrainConfig()

    data = prepare_datasets(
        data_dir,
        audio_config,
        augment_config,
        val_fraction=train_config.val_fraction,
        seed=train_config.seed,
        max_files_per_class=train_config.max_files_per_class,
    )
    print(
        f"Classes: {data.class_names} | train samples: {data.x_train.shape[0]} "
        f"| val samples: {data.x_val.shape[0]} | input shape: {data.x_train.shape[1:]}"
    )
    return train_on_prepared(data, audio_config, train_config, augment_config)
