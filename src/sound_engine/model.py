"""Compact, tunable Keras 3 2D CNN factory for spectrogram classification."""

from __future__ import annotations

from typing import Sequence

import keras
from keras import layers, ops


@keras.saving.register_keras_serializable(package="sound_engine")
class FrequencyCoordinates(layers.Layer):
    """Appends a fixed frequency-position channel (CoordConv) to a (freq, time, ch) input.

    Convolutions plus global average pooling are almost blind to where energy sits on
    the frequency axis. A linear ramp in [-1, 1] along the frequency dimension restores
    that information at zero parameter cost while keeping the network compact.
    """

    def call(self, inputs):
        shape = ops.shape(inputs)
        n_freq = shape[1]
        ramp = ops.linspace(-1.0, 1.0, n_freq)
        ramp = ops.cast(ops.reshape(ramp, (1, n_freq, 1, 1)), inputs.dtype)
        coords = ops.broadcast_to(ramp, (shape[0], n_freq, shape[2], 1))
        return ops.concatenate([inputs, coords], axis=-1)

    def compute_output_shape(self, input_shape):
        return tuple(input_shape[:-1]) + (input_shape[-1] + 1,)


def conv_block(
    x,
    filters: int,
    kernel_size: int = 3,
    dropout: float = 0.25,
    bn_momentum: float = 0.9,
    name: str = "block",
):
    """Conv2D -> BatchNormalization -> ReLU -> MaxPooling2D -> Dropout."""
    x = layers.Conv2D(filters, kernel_size, padding="same", use_bias=False, name=f"{name}_conv")(x)
    x = layers.BatchNormalization(momentum=bn_momentum, name=f"{name}_bn")(x)
    x = layers.Activation("relu", name=f"{name}_relu")(x)
    x = layers.MaxPooling2D(pool_size=2, padding="same", name=f"{name}_pool")(x)
    x = layers.Dropout(dropout, name=f"{name}_dropout")(x)
    return x


def build_cnn(
    input_shape: Sequence[int],
    num_classes: int,
    conv_filters: Sequence[int] = (16, 32, 64),
    kernel_size: int = 3,
    dropout: float = 0.25,
    dense_units: int = 64,
    bn_momentum: float = 0.9,
    frequency_coordinates: bool = True,
    name: str = "spectrogram_cnn",
) -> keras.Model:
    """Build an uncompiled CNN: N conv blocks -> GAP -> Dense(relu) -> Dense(softmax)."""
    if num_classes < 2:
        raise ValueError("num_classes must be >= 2")
    inputs = keras.Input(shape=tuple(input_shape), name="log_mel")
    x = FrequencyCoordinates(name="freq_coords")(inputs) if frequency_coordinates else inputs
    for i, filters in enumerate(conv_filters):
        x = conv_block(x, filters, kernel_size, dropout, bn_momentum, name=f"block{i + 1}")
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(dense_units, activation="relu", name="dense")(x)
    x = layers.Dropout(dropout, name="head_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="probs")(x)
    return keras.Model(inputs=inputs, outputs=outputs, name=name)
