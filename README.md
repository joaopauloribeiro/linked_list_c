# linked_list_like_u_dont_care
Playing around with linked lists in C

## acoustic-macro (Python)

Reusable audio classification engine (`src/sound_engine`) plus a thin
application layer (`src/acoustic_macro`) that runs commands when trained sounds
are detected. See `CLAUDE.md` for repository rules.

Requirements: Python 3.12+, Poetry, and the PortAudio system library for live
recording (for example `apt-get install libportaudio2`).

```bash
poetry install
poetry run pytest

# 1. Record labeled clips into data/<label>/
poetry run python -m acoustic_macro.recorder --label clap --count 30 --out-dir data
poetry run python -m acoustic_macro.recorder --label background --count 30 --out-dir data

# 2. Train (writes artifacts/macro_v1/{model.keras,metadata.json,metrics.json})
poetry run python -c "from sound_engine.config import TrainConfig; from sound_engine.trainer import train; train('data', train_config=TrainConfig(run_name='macro_v1'))"

# 3. Listen and trigger mapped commands
poetry run python -m acoustic_macro.daemon --artifact artifacts/macro_v1 --config configs/macro_triggers.yaml --dry-run
```
