"""End-to-end verification of the sound_engine pipeline and the acoustic_macro daemon logic.

All audio is synthesized at 16000 Hz so automatic resampling to 22050 Hz is exercised.
No microphone hardware is required.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pytest
import soundfile as sf

from sound_engine.augment import (
    Augmenter,
    add_gaussian_noise,
    random_pitch_shift,
    random_time_shift,
    random_time_stretch,
    spec_augment,
)
from sound_engine.config import AudioConfig, AugmentConfig, TrainConfig
from sound_engine.dataset import (
    compute_balanced_class_weights,
    prepare_datasets,
    scan_dataset,
    stratified_split,
)
from sound_engine.features import (
    compute_norm_stats,
    extract_features,
    load_waveform,
)
from sound_engine.model import build_cnn
from sound_engine.predictor import AudioPredictor
from sound_engine.trainer import train

from acoustic_macro.daemon import (
    DaemonConfig,
    MacroDaemon,
    RingBuffer,
    TriggerConfig,
    TriggerDefaults,
    TriggerStateMachine,
    execute_command,
)
from acoustic_macro.recorder import check_levels

SYNTH_SR = 16000
DURATION = 1.5
CLASSES = ("chirp", "noise", "tone")
SAMPLES_PER_CLASS = 12
REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Synthetic audio
# ---------------------------------------------------------------------------


def _envelope(n: int, rng: np.random.Generator) -> np.ndarray:
    """Random-onset burst envelope with short fades."""
    total = int(DURATION * SYNTH_SR)
    burst = int(rng.uniform(0.45, 0.9) * SYNTH_SR)
    start = int(rng.integers(0, total - burst))
    env = np.zeros(total, dtype=np.float64)
    fade = int(0.02 * SYNTH_SR)
    shape = np.ones(burst)
    shape[:fade] = np.linspace(0.0, 1.0, fade)
    shape[-fade:] = np.linspace(1.0, 0.0, fade)
    env[start : start + burst] = shape
    return env[:n]


def synthesize(kind: str, rng: np.random.Generator) -> np.ndarray:
    n = int(DURATION * SYNTH_SR)
    t = np.arange(n) / SYNTH_SR
    amp = rng.uniform(0.3, 0.8)
    if kind == "tone":
        freq = 440.0 * rng.uniform(0.97, 1.03)
        y = np.sin(2 * np.pi * freq * t + rng.uniform(0, 2 * np.pi)) * _envelope(n, rng)
    elif kind == "chirp":
        f0, f1 = 1800.0 * rng.uniform(0.97, 1.03), 2600.0 * rng.uniform(0.97, 1.03)
        rate = (f1 - f0) / DURATION
        phase = 2 * np.pi * (f0 * t + 0.5 * rate * t**2)
        y = np.sin(phase) * _envelope(n, rng)
    elif kind == "noise":
        y = rng.normal(0.0, 0.35, size=n) * _envelope(n, rng)
    else:
        raise ValueError(kind)
    y = amp * y / (np.max(np.abs(y)) + 1e-9)
    y = y + rng.normal(0.0, 0.002, size=n)  # faint floor so silence is never exactly zero
    return y.astype(np.float32)


def write_dataset(root: Path, per_class: int, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    for kind in CLASSES:
        class_dir = root / kind
        class_dir.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            sf.write(str(class_dir / f"{kind}_{i:03d}.wav"), synthesize(kind, rng), SYNTH_SR)
    return root


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory) -> Path:
    return write_dataset(tmp_path_factory.mktemp("data"), SAMPLES_PER_CLASS, seed=7)


@pytest.fixture(scope="module")
def audio_config() -> AudioConfig:
    return AudioConfig()


@pytest.fixture(scope="module")
def augment_config() -> AugmentConfig:
    return AugmentConfig(copies_per_clip=3, seed=11)


@pytest.fixture(scope="module")
def trained(tmp_path_factory, dataset_dir, audio_config, augment_config):
    train_cfg = TrainConfig(
        run_name="synthetic_run",
        artifacts_dir=str(tmp_path_factory.mktemp("artifacts")),
        epochs=8,
        batch_size=8,
        learning_rate=3e-3,
        val_fraction=0.25,
        seed=42,
        early_stopping_patience=8,
        reduce_lr_patience=3,
    )
    return train(dataset_dir, audio_config, augment_config, train_cfg)


# ---------------------------------------------------------------------------
# Config and features
# ---------------------------------------------------------------------------


def test_audio_config_derived_shapes(audio_config):
    assert audio_config.target_samples == 33075
    assert audio_config.target_frames == 1 + 33075 // 512
    assert audio_config.input_shape == (128, audio_config.target_frames, 1)


def test_audio_config_rejects_fmax_above_nyquist():
    with pytest.raises(ValueError):
        AudioConfig(sample_rate=16000, fmax=10000.0)


def test_features_from_file_and_array_match(dataset_dir, audio_config):
    path = sorted((dataset_dir / "tone").glob("*.wav"))[0]
    raw, sr = sf.read(str(path), dtype="float32")
    assert sr == SYNTH_SR

    from_file = extract_features(path, audio_config)
    from_array = extract_features(raw, audio_config, orig_sr=sr)
    assert from_file.shape == audio_config.input_shape
    assert from_file.dtype == np.float32
    np.testing.assert_allclose(from_file, from_array, rtol=1e-5, atol=1e-4)


def test_resampling_and_length_fixing(audio_config):
    rng = np.random.default_rng(0)
    short = rng.normal(size=SYNTH_SR // 2).astype(np.float32)  # 0.5 s at 16 kHz
    long = rng.normal(size=SYNTH_SR * 3).astype(np.float32)  # 3 s at 16 kHz
    assert load_waveform(short, audio_config, orig_sr=SYNTH_SR).shape == (audio_config.target_samples,)
    assert load_waveform(long, audio_config, orig_sr=SYNTH_SR).shape == (audio_config.target_samples,)


def test_stereo_input_is_downmixed(audio_config):
    rng = np.random.default_rng(1)
    stereo = rng.normal(size=(int(DURATION * SYNTH_SR), 2)).astype(np.float32)
    assert extract_features(stereo, audio_config, orig_sr=SYNTH_SR).shape == audio_config.input_shape


def test_array_without_sample_rate_is_rejected(audio_config):
    with pytest.raises(ValueError):
        extract_features(np.zeros(1000, dtype=np.float32), audio_config)


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------


def test_waveform_augmentations_preserve_length(audio_config):
    rng = np.random.default_rng(3)
    y = load_waveform(synthesize("tone", rng), audio_config, orig_sr=SYNTH_SR)
    n = audio_config.target_samples
    assert random_time_shift(y, rng, 0.15).shape == (n,)
    assert random_pitch_shift(y, audio_config.sample_rate, rng, 2.0).shape == (n,)
    assert random_time_stretch(y, rng, 0.9, 1.1).shape == (n,)
    noisy = add_gaussian_noise(y, rng, 15.0, 30.0)
    assert noisy.shape == (n,)
    snr = 10 * np.log10(np.mean(y**2) / np.mean((noisy - y) ** 2))
    assert 13.0 < snr < 32.0


def test_time_shift_is_circular_and_bounded():
    rng = np.random.default_rng(4)
    y = np.arange(1000, dtype=np.float32)
    shifted = random_time_shift(y, rng, 0.15)
    assert sorted(shifted.tolist()) == y.tolist()
    shift = int(np.argmax(shifted == 0.0))
    assert min(shift, 1000 - shift) <= 150


def test_spec_augment_masks_regions(audio_config):
    rng = np.random.default_rng(5)
    spec = rng.normal(size=audio_config.input_shape).astype(np.float32)
    masked = spec_augment(spec, rng, freq_mask_max_width=20, time_mask_max_width=10,
                          num_freq_masks=2, num_time_masks=2, mask_value=-99.0)
    assert masked.shape == spec.shape
    assert np.any(masked == -99.0)
    assert not np.any(spec == -99.0)


def test_augmenter_is_deterministic(audio_config):
    cfg = AugmentConfig(seed=9, pitch_shift_prob=1.0, noise_prob=1.0, time_shift_prob=1.0)
    y = load_waveform(synthesize("chirp", np.random.default_rng(2)), audio_config, orig_sr=SYNTH_SR)
    a = Augmenter(audio_config, cfg).augment_waveform(y)
    b = Augmenter(audio_config, cfg).augment_waveform(y)
    np.testing.assert_array_equal(a, b)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


def test_scan_dataset_sorted_classes(dataset_dir):
    index = scan_dataset(dataset_dir)
    assert index.class_names == sorted(CLASSES)
    assert index.label_to_idx == {name: i for i, name in enumerate(sorted(CLASSES))}
    assert index.counts() == {name: SAMPLES_PER_CLASS for name in CLASSES}


def test_stratified_split_has_no_overlap(dataset_dir):
    index = scan_dataset(dataset_dir)
    tr_f, tr_y, va_f, va_y = stratified_split(index.filepaths, index.labels, 0.25, seed=0)
    assert set(tr_f).isdisjoint(va_f)
    assert len(tr_f) + len(va_f) == len(index.filepaths)
    assert sorted(np.bincount(va_y).tolist()) == [3, 3, 3]


def test_prepare_datasets_is_leakage_free(dataset_dir, audio_config, augment_config):
    data = prepare_datasets(dataset_dir, audio_config, augment_config, val_fraction=0.25, seed=0)
    n_val = len(data.val_files)
    n_train = len(data.train_files)
    assert set(data.train_files).isdisjoint(data.val_files)
    assert data.x_val.shape == (n_val,) + audio_config.input_shape
    # Validation holds only original clips; augmented copies exist in train only.
    assert data.x_train.shape[0] == n_train * (1 + augment_config.copies_per_clip)

    # Norm stats must equal the stats of the unaugmented training clips alone.
    clean = np.stack([extract_features(p, audio_config) for p in data.train_files])
    expected = compute_norm_stats(clean)
    assert data.norm_stats["mean"] == pytest.approx(expected["mean"], rel=1e-5)
    assert data.norm_stats["std"] == pytest.approx(expected["std"], rel=1e-5)


def test_balanced_class_weights_for_imbalanced_labels():
    weights = compute_balanced_class_weights([0] * 30 + [1] * 10, num_classes=3)
    assert weights[0] == pytest.approx(40 / (2 * 30))
    assert weights[1] == pytest.approx(40 / (2 * 10))
    assert weights[2] == 1.0
    assert weights[1] > weights[0]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def test_model_is_compact_and_shaped(audio_config):
    model = build_cnn(audio_config.input_shape, num_classes=5)
    assert tuple(model.input_shape[1:]) == audio_config.input_shape
    assert tuple(model.output_shape[1:]) == (5,)
    assert model.count_params() < 100_000


def test_frequency_coordinates_option_round_trips(audio_config, tmp_path):
    import keras

    model = build_cnn(audio_config.input_shape, num_classes=3, frequency_coordinates=True)
    path = tmp_path / "coords.keras"
    model.save(path)
    reloaded = keras.saving.load_model(path, compile=False)
    x = np.random.default_rng(0).normal(size=(2,) + audio_config.input_shape).astype(np.float32)
    np.testing.assert_allclose(model(x, training=False), reloaded(x, training=False), atol=1e-5)


# ---------------------------------------------------------------------------
# End-to-end training and serving
# ---------------------------------------------------------------------------


def test_training_writes_artifacts(trained):
    art = trained.artifact_dir
    for name in ("model.keras", "metadata.json", "metrics.json"):
        assert (art / name).is_file(), name

    meta = json.loads((art / "metadata.json").read_text())
    assert meta["class_names"] == sorted(CLASSES)
    assert meta["label_to_idx"] == {n: i for i, n in enumerate(sorted(CLASSES))}
    assert meta["idx_to_label"] == {str(i): n for i, n in enumerate(sorted(CLASSES))}
    assert meta["audio_config"]["sample_rate"] == 22050
    assert set(meta["norm_stats"]) == {"mean", "std"}

    metrics = json.loads((art / "metrics.json").read_text())
    assert metrics["epochs_run"] <= 8
    assert np.asarray(metrics["confusion_matrix"]).shape == (3, 3)
    assert "macro avg" in metrics["classification_report"]


def test_predictor_generalizes_to_unseen_audio(trained, tmp_path):
    predictor = AudioPredictor.from_artifact(trained.artifact_dir)
    assert predictor.class_names == sorted(CLASSES)

    rng = np.random.default_rng(2024)  # different seed than training data
    correct, total = 0, 0
    for kind in CLASSES:
        for _ in range(6):
            label, conf, probs = predictor.predict_waveform(synthesize(kind, rng), SYNTH_SR)
            assert set(probs) == set(CLASSES)
            assert sum(probs.values()) == pytest.approx(1.0, abs=1e-4)
            assert conf == pytest.approx(max(probs.values()))
            correct += int(label == kind)
            total += 1

    # predict_file must agree with predict_waveform on the same audio.
    y = synthesize("tone", rng)
    path = tmp_path / "unseen_tone.wav"
    sf.write(str(path), y, SYNTH_SR)
    file_label, file_conf, _ = predictor.predict_file(path)
    wave_label, wave_conf, _ = predictor.predict_waveform(y, SYNTH_SR)
    assert file_label == wave_label
    assert file_conf == pytest.approx(wave_conf, abs=1e-3)
    correct += int(file_label == "tone")
    total += 1

    accuracy = correct / total
    print(f"Unseen synthetic accuracy: {accuracy:.3f} ({correct}/{total})")
    assert accuracy >= 0.85


# ---------------------------------------------------------------------------
# acoustic_macro daemon (no hardware)
# ---------------------------------------------------------------------------


def _daemon_config() -> DaemonConfig:
    return DaemonConfig(
        defaults=TriggerDefaults(confidence_threshold=0.8, min_consecutive_hits=2, cooldown_sec=3.0),
        ignore_labels=["background"],
        triggers={
            "tone": TriggerConfig(command=["echo", "tone"]),
            "chirp": TriggerConfig(command=["echo", "chirp"], min_consecutive_hits=3, cooldown_sec=1.0),
            "background": TriggerConfig(command=["echo", "bg"]),
            "noise": TriggerConfig(command=["echo", "noise"], enabled=False),
        },
    )


def test_state_machine_requires_consecutive_hits():
    sm = TriggerStateMachine(_daemon_config())
    assert sm.update("tone", 0.9, now=0.0) is None
    assert sm.update("tone", 0.9, now=0.5) == "tone"

    # Chirp needs 3 consecutive hits; an interruption resets the run.
    assert sm.update("chirp", 0.95, now=10.0) is None
    assert sm.update("chirp", 0.95, now=10.5) is None
    assert sm.update("tone", 0.95, now=11.0) is None
    assert sm.update("chirp", 0.95, now=11.5) is None
    assert sm.update("chirp", 0.95, now=12.0) is None
    assert sm.update("chirp", 0.95, now=12.5) == "chirp"


def test_state_machine_threshold_resets_run():
    sm = TriggerStateMachine(_daemon_config())
    assert sm.update("tone", 0.9, now=0.0) is None
    assert sm.update("tone", 0.5, now=0.5) is None  # below threshold breaks the run
    assert sm.update("tone", 0.9, now=1.0) is None
    assert sm.update("tone", 0.9, now=1.5) == "tone"


def test_state_machine_cooldown_suppression():
    sm = TriggerStateMachine(_daemon_config())
    fired = [sm.update("tone", 0.99, now=t * 0.5) for t in range(12)]  # 0.0 .. 5.5 s
    fire_times = [t * 0.5 for t, f in enumerate(fired) if f == "tone"]
    # Fires at 0.5 s, suppressed inside the 3 s cooldown, fires again once it expires.
    assert fire_times == [0.5, 3.5]
    assert sm.suppressed_count["tone"] >= 1
    for a, b in zip(fire_times, fire_times[1:]):
        assert b - a >= 3.0


def test_state_machine_ignores_unarmed_labels():
    sm = TriggerStateMachine(_daemon_config())
    for t in range(6):
        assert sm.update("background", 0.99, now=float(t)) is None  # ignored label
        assert sm.update("noise", 0.99, now=float(t)) is None  # disabled trigger
        assert sm.update("unknown", 0.99, now=float(t)) is None  # no trigger defined


def test_ring_buffer_returns_latest_in_order():
    buf = RingBuffer(10)
    buf.write(np.arange(4))
    np.testing.assert_array_equal(buf.latest(6), [0, 0, 0, 1, 2, 3])
    buf.write(np.arange(4, 13))
    np.testing.assert_array_equal(buf.latest(10), np.arange(3, 13))
    np.testing.assert_array_equal(buf.latest(3), [10, 11, 12])
    buf.write(np.arange(100, 125))
    np.testing.assert_array_equal(buf.latest(10), np.arange(115, 125))


class _FakePredictor:
    def __init__(self, script):
        self.audio_config = AudioConfig()
        self.class_names = sorted(CLASSES)
        self._script = iter(script)

    def predict_waveform(self, audio, orig_sr):
        label, conf = next(self._script)
        return label, conf, {label: conf}


def test_daemon_process_window_executes_mapped_command():
    executed: list[list[str]] = []
    script = [("tone", 0.95), ("tone", 0.95), ("tone", 0.95), ("background", 0.99)]
    daemon = MacroDaemon(_FakePredictor(script), _daemon_config(), executor=executed.append)
    assert daemon.window_samples == AudioConfig().target_samples
    assert daemon.hop_samples == int(0.5 * 22050)

    window = np.zeros(daemon.window_samples, dtype=np.float32)
    results = [daemon.process_window(window, now=t * 0.5) for t in range(4)]
    assert results == [None, "tone", None, None]
    assert executed == [["echo", "tone"]]


def test_execute_command_runs_without_shell():
    assert execute_command([sys.executable, "-c", "raise SystemExit(3)"]) == 3
    assert execute_command(["echo", "x"], dry_run=True) is None
    assert execute_command(["definitely-not-a-real-binary-xyz"]) is None


def test_default_yaml_config_loads():
    config = DaemonConfig.from_yaml(REPO_ROOT / "configs" / "macro_triggers.yaml")
    assert {"clap", "snap", "whistle", "knock", "background"} <= set(config.triggers)
    assert "background" in config.ignore_labels
    for trigger in config.triggers.values():
        assert isinstance(trigger.command, list) and trigger.command


def test_recorder_level_check():
    assert check_levels(np.zeros(100, dtype=np.float32)) == "silence"
    assert check_levels(np.full(100, 1.0, dtype=np.float32)) == "clipping"
    assert check_levels(np.full(100, 0.5, dtype=np.float32)) == "ok"


# ---------------------------------------------------------------------------
# Repository rules from CLAUDE.md
# ---------------------------------------------------------------------------


def _project_files():
    for pattern in ("src/**/*.py", "tests/**/*.py", "configs/**/*.yaml"):
        yield from REPO_ROOT.glob(pattern)


def test_sources_are_strict_ascii():
    offenders = [str(p) for p in _project_files() if not p.read_bytes().isascii()]
    assert offenders == []


def test_sound_engine_is_domain_agnostic():
    pattern = re.compile(r"macro|clap|trigger", re.IGNORECASE)
    offenders = [
        str(p) for p in (REPO_ROOT / "src" / "sound_engine").glob("*.py") if pattern.search(p.read_text())
    ]
    assert offenders == []
