"""Record labeled training clips from the microphone.

Usage:
    poetry run python -m acoustic_macro.recorder --label clap --count 30 --out-dir data

Clips are written to <out-dir>/<label>/<label>_<timestamp>_<index>.wav.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

SILENCE_PEAK = 0.02
CLIPPING_PEAK = 0.99


def check_levels(audio: np.ndarray, silence_peak: float = SILENCE_PEAK, clip_peak: float = CLIPPING_PEAK) -> str:
    """Classify a recording's level as 'silence', 'clipping' or 'ok' from its peak amplitude."""
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak < silence_peak:
        return "silence"
    if peak >= clip_peak:
        return "clipping"
    return "ok"


def next_clip_path(out_dir: Path, label: str, index: int) -> Path:
    """Build a unique output path that never overwrites an existing clip."""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"{label}_{stamp}_{index:03d}.wav"
    suffix = 1
    while path.exists():
        path = out_dir / f"{label}_{stamp}_{index:03d}_{suffix}.wav"
        suffix += 1
    return path


def record_clips(
    label: str,
    count: int,
    out_dir: Path,
    duration: float = 1.5,
    sample_rate: int = 22050,
    device=None,
    pause: float = 1.0,
) -> list[Path]:
    import sounddevice as sd  # Imported lazily so the module works without PortAudio.

    if not label or any(c in label for c in "/\\") or not label.isascii():
        raise ValueError("label must be a plain ASCII name without path separators")
    target_dir = out_dir / label
    target_dir.mkdir(parents=True, exist_ok=True)
    frames = int(round(duration * sample_rate))
    written: list[Path] = []

    print(f"Recording {count} clips of '{label}' ({duration:.2f}s at {sample_rate} Hz) into {target_dir}")
    for i in range(count):
        print(f"[{i + 1}/{count}] Get ready...")
        time.sleep(pause)
        print("  Recording NOW")
        audio = sd.rec(frames, samplerate=sample_rate, channels=1, dtype="float32", device=device)
        sd.wait()
        audio = audio[:, 0]
        level = check_levels(audio)
        if level == "silence":
            print("  WARNING: clip is nearly silent; check your microphone or move closer.")
        elif level == "clipping":
            print("  WARNING: clip is clipping; move away from the microphone or lower input gain.")
        path = next_clip_path(target_dir, label, i)
        sf.write(str(path), audio, sample_rate, subtype="PCM_16")
        written.append(path)
        print(f"  Saved {path} (peak {float(np.max(np.abs(audio))):.3f}, level {level})")
    print(f"Done. Wrote {len(written)} clips.")
    return written


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record labeled audio clips for training.")
    parser.add_argument("--label", required=True, help="Class label (sub-directory name)")
    parser.add_argument("--count", type=int, default=30, help="Number of clips to record")
    parser.add_argument("--out-dir", default="data", help="Dataset root directory")
    parser.add_argument("--duration", type=float, default=1.5, help="Clip duration in seconds")
    parser.add_argument("--sample-rate", type=int, default=22050, help="Recording sample rate")
    parser.add_argument("--device", default=None, help="Input device index or name")
    parser.add_argument("--pause", type=float, default=1.0, help="Pause before each clip in seconds")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    if args.count <= 0:
        print("error: --count must be positive", file=sys.stderr)
        return 2
    device = int(args.device) if args.device is not None and args.device.isdigit() else args.device
    try:
        record_clips(
            args.label,
            args.count,
            Path(args.out_dir),
            duration=args.duration,
            sample_rate=args.sample_rate,
            device=device,
            pause=args.pause,
        )
    except KeyboardInterrupt:
        print("Interrupted.")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
