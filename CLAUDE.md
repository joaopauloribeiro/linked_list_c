# CLAUDE.md

Permanent rules for this repository. Follow them on every change.

## Package management
- Package manager: Python Poetry (`poetry init`, `poetry add`, `poetry run`).
- Never use global `pip`. Install and run everything through Poetry.

## Python version
- Target Python: `^3.12` (required for `librosa >= 1.0.0`).

## Core dependencies
- Audio/ML stack: `librosa` (`^1.0.1`), `tensorflow` (`^2.21.0`), `keras` (`^3.15.1`),
  `soundfile` (`^0.14.0`), `sounddevice` (`^0.5.6`), `numpy`, `scikit-learn`,
  `pydantic`, `pyyaml`.
- Dev dependency: `pytest`.

## Strict ASCII rule
- Never use emojis or non-ASCII characters in any Python code, strings, log messages,
  YAML files, or CLI outputs.

## Modularity rule
- Keep `src/sound_engine/` 100% domain-agnostic and reusable across any audio
  classification project.
- Zero references to macros, claps, or triggers inside `sound_engine`. Application
  specific logic lives in `src/acoustic_macro/`.

## Verification rule
- Always run `poetry run pytest` after changes and fix all errors or shape mismatches
  before concluding.

## Layout
- `src/sound_engine/`: reusable audio ML library (config, features, augment, dataset,
  model, trainer, predictor).
- `src/acoustic_macro/`: thin application layer (recorder CLI, trigger daemon).
- `configs/macro_triggers.yaml`: default trigger configuration for the daemon.
- `tests/`: end-to-end synthetic audio pipeline tests.
