"""Acoustic macro daemon.

Listens to the microphone through a rolling ring buffer, classifies overlapping
windows with a trained sound_engine artifact, and runs the command mapped to a
detected label once it passes the confidence threshold, the required number of
consecutive hits and its cooldown.

Usage:
    poetry run python -m acoustic_macro.daemon --artifact artifacts/macro_v1 \
        --config configs/macro_triggers.yaml
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional, Union

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger("acoustic_macro.daemon")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class TriggerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    command: list[str] = Field(..., min_length=1)
    enabled: bool = True
    confidence_threshold: Optional[float] = Field(None, ge=0.0, le=1.0)
    min_consecutive_hits: Optional[int] = Field(None, ge=1)
    cooldown_sec: Optional[float] = Field(None, ge=0.0)


class TriggerDefaults(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confidence_threshold: float = Field(0.85, ge=0.0, le=1.0)
    min_consecutive_hits: int = Field(2, ge=1)
    cooldown_sec: float = Field(2.0, ge=0.0)


class ListenerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    window_sec: Optional[float] = Field(None, gt=0.0, description="Defaults to the model clip duration")
    hop_sec: float = Field(0.5, gt=0.0)
    sample_rate: Optional[int] = Field(None, gt=0, description="Defaults to the model sample rate")
    device: Optional[Union[int, str]] = None
    buffer_sec: float = Field(5.0, gt=0.0)


class DaemonConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    listener: ListenerConfig = ListenerConfig()
    defaults: TriggerDefaults = TriggerDefaults()
    ignore_labels: list[str] = Field(default_factory=lambda: ["background"])
    command_timeout_sec: float = Field(10.0, gt=0.0)
    triggers: dict[str, TriggerConfig] = Field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "DaemonConfig":
        with open(path, "r", encoding="ascii") as fh:
            raw = yaml.safe_load(fh) or {}
        return cls(**raw)


# ---------------------------------------------------------------------------
# Trigger state machine (pure logic, hardware independent)
# ---------------------------------------------------------------------------


class TriggerStateMachine:
    """Decides when a label fires.

    For every window prediction:
      * If the label is not an enabled trigger, is ignored, or its confidence is
        below the label threshold, all consecutive-hit counters reset.
      * Otherwise the label counter increments and all other counters reset.
      * When the counter reaches min_consecutive_hits the label fires, unless it
        is still inside its cooldown period, in which case it is suppressed.
      * Firing (or suppression) resets the counter, so a new full run of hits is
        required before the next activation.
    """

    def __init__(self, config: DaemonConfig):
        self.config = config
        self.hits: dict[str, int] = {}
        self.last_fired: dict[str, float] = {}
        self.suppressed_count: dict[str, int] = {}

    def _param(self, label: str, name: str):
        value = getattr(self.config.triggers[label], name)
        return getattr(self.config.defaults, name) if value is None else value

    def threshold(self, label: str) -> float:
        return float(self._param(label, "confidence_threshold"))

    def min_hits(self, label: str) -> int:
        return int(self._param(label, "min_consecutive_hits"))

    def cooldown(self, label: str) -> float:
        return float(self._param(label, "cooldown_sec"))

    def is_armed(self, label: str) -> bool:
        trig = self.config.triggers.get(label)
        return trig is not None and trig.enabled and label not in self.config.ignore_labels

    def in_cooldown(self, label: str, now: float) -> bool:
        last = self.last_fired.get(label)
        return last is not None and (now - last) < self.cooldown(label)

    def reset(self) -> None:
        self.hits.clear()

    def update(self, label: str, confidence: float, now: float) -> Optional[str]:
        """Feed one window prediction. Returns the label to fire, or None."""
        if not self.is_armed(label) or confidence < self.threshold(label):
            self.reset()
            return None

        count = self.hits.get(label, 0) + 1
        self.hits = {label: count}
        if count < self.min_hits(label):
            return None

        self.hits[label] = 0
        if self.in_cooldown(label, now):
            self.suppressed_count[label] = self.suppressed_count.get(label, 0) + 1
            logger.debug("Suppressed %s (cooldown)", label)
            return None
        self.last_fired[label] = now
        return label


# ---------------------------------------------------------------------------
# Ring buffer
# ---------------------------------------------------------------------------


class RingBuffer:
    """Thread-safe fixed-size mono float32 ring buffer."""

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._data = np.zeros(capacity, dtype=np.float32)
        self._write_pos = 0
        self._filled = 0
        self._lock = threading.Lock()

    def write(self, chunk: np.ndarray) -> None:
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if chunk.size >= self.capacity:
            chunk = chunk[-self.capacity :]
        with self._lock:
            n = chunk.size
            end = self._write_pos + n
            if end <= self.capacity:
                self._data[self._write_pos : end] = chunk
            else:
                first = self.capacity - self._write_pos
                self._data[self._write_pos :] = chunk[:first]
                self._data[: n - first] = chunk[first:]
            self._write_pos = end % self.capacity
            self._filled = min(self.capacity, self._filled + n)

    @property
    def filled(self) -> int:
        return self._filled

    def latest(self, n: int) -> np.ndarray:
        """Return the most recent n samples in chronological order (zero padded if needed)."""
        if n > self.capacity:
            raise ValueError("Requested more samples than the buffer capacity")
        with self._lock:
            idx = (self._write_pos - n + np.arange(n)) % self.capacity
            out = self._data[idx].copy()
            if self._filled < n:
                out[: n - self._filled] = 0.0
        return out


# ---------------------------------------------------------------------------
# Command execution and the daemon itself
# ---------------------------------------------------------------------------


def execute_command(cmd: list[str], timeout: float = 10.0, dry_run: bool = False) -> Optional[int]:
    """Execute a command list without a shell. Returns the exit code (None on dry run/failure)."""
    if dry_run:
        logger.info("[dry-run] would execute: %s", cmd)
        return None
    try:
        result = subprocess.run(cmd, shell=False, check=False, timeout=timeout)
        logger.info("Executed %s -> exit code %s", cmd, result.returncode)
        return result.returncode
    except (OSError, subprocess.SubprocessError) as exc:
        logger.error("Command %s failed: %s", cmd, exc)
        return None


class MacroDaemon:
    """Glues a predictor, the trigger state machine and command execution together."""

    def __init__(
        self,
        predictor,
        config: DaemonConfig,
        executor: Callable[[list[str]], object] = None,
        dry_run: bool = False,
    ):
        self.predictor = predictor
        self.config = config
        self.state = TriggerStateMachine(config)
        self.dry_run = dry_run
        self.executor = executor or (
            lambda cmd: execute_command(cmd, timeout=config.command_timeout_sec, dry_run=dry_run)
        )
        audio_cfg = predictor.audio_config
        listener = config.listener
        self.sample_rate = int(listener.sample_rate or audio_cfg.sample_rate)
        self.window_samples = int(round((listener.window_sec or audio_cfg.duration_sec) * self.sample_rate))
        self.hop_samples = int(round(listener.hop_sec * self.sample_rate))
        capacity = max(self.window_samples, int(round(listener.buffer_sec * self.sample_rate)))
        self.buffer = RingBuffer(capacity)
        self._stop = threading.Event()

    def process_window(self, window: np.ndarray, now: Optional[float] = None) -> Optional[str]:
        """Classify one window, update the state machine and run a command if it fires."""
        now = time.monotonic() if now is None else now
        label, confidence, _ = self.predictor.predict_waveform(window, self.sample_rate)
        logger.debug("window -> %s (%.3f)", label, confidence)
        fired = self.state.update(label, confidence, now)
        if fired is not None:
            logger.info("Trigger fired: %s (confidence %.3f)", fired, confidence)
            self.executor(list(self.config.triggers[fired].command))
        return fired

    def _audio_callback(self, indata, frames, time_info, status) -> None:
        if status:
            logger.warning("Input stream status: %s", status)
        self.buffer.write(np.asarray(indata, dtype=np.float32).mean(axis=1))

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        """Open the microphone stream and evaluate a window every hop until stopped."""
        import sounddevice as sd  # Imported lazily so the module works without PortAudio.

        hop_sec = self.hop_samples / self.sample_rate
        logger.info(
            "Listening: sr=%d window=%d samples hop=%.2fs triggers=%s",
            self.sample_rate,
            self.window_samples,
            hop_sec,
            sorted(self.config.triggers),
        )
        with sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self.hop_samples,
            device=self.config.listener.device,
            callback=self._audio_callback,
        ):
            next_tick = time.monotonic() + hop_sec
            while not self._stop.is_set():
                delay = next_tick - time.monotonic()
                if delay > 0:
                    self._stop.wait(delay)
                next_tick += hop_sec
                if self.buffer.filled < self.window_samples:
                    continue
                self.process_window(self.buffer.latest(self.window_samples))


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run commands when trained sounds are detected.")
    parser.add_argument("--artifact", required=False, help="Artifact directory (model.keras + metadata.json)")
    parser.add_argument("--config", default="configs/macro_triggers.yaml", help="Trigger YAML config")
    parser.add_argument("--device", default=None, help="Input device index or name (overrides config)")
    parser.add_argument("--dry-run", action="store_true", help="Log commands instead of running them")
    parser.add_argument("--list-devices", action="store_true", help="List audio devices and exit")
    parser.add_argument("--verbose", action="store_true", help="Log every window prediction")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    if args.list_devices:
        import sounddevice as sd

        print(sd.query_devices())
        return 0
    if not args.artifact:
        print("error: --artifact is required", file=sys.stderr)
        return 2

    config = DaemonConfig.from_yaml(args.config)
    if args.device is not None:
        device = int(args.device) if args.device.isdigit() else args.device
        config = config.model_copy(update={"listener": config.listener.model_copy(update={"device": device})})

    from sound_engine.predictor import AudioPredictor

    predictor = AudioPredictor.from_artifact(args.artifact)
    unknown = sorted(set(config.triggers) - set(predictor.class_names))
    if unknown:
        logger.warning("Triggers not present in model classes (never fire): %s", unknown)

    daemon = MacroDaemon(predictor, config, dry_run=args.dry_run)
    try:
        daemon.run()
    except KeyboardInterrupt:
        logger.info("Stopped by user")
    return 0


if __name__ == "__main__":
    sys.exit(main())
