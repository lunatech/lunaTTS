# To Do

## Foundation

- [ ] Create `pyproject.toml` for a `uv`-managed project
- [ ] Configure runtime dependencies for `mlx`, `mlx-audio`, `numpy`, and `soundfile`
- [ ] Configure dev dependencies for `pytest` and `ruff`
- [ ] Set `src` layout for a flat `lunatts` package

## Core code

- [ ] Add `src/lunatts/__init__.py`
- [ ] Add `src/lunatts/engine.py` as the only `mlx-audio` integration layer
- [ ] Add `src/lunatts/io.py` for output-path and audio-file writing helpers
- [ ] Add `src/lunatts/cli.py` for a minimal command-line interface
- [ ] Keep module count low and avoid nested subpackages unless forced by complexity

## Testing

- [ ] Add `tests/test_engine.py`
- [ ] Add `tests/test_cli.py`
- [ ] Add `tests/test_io.py`
- [ ] Mock `mlx-audio` interactions instead of downloading models in unit tests
- [ ] Make `uv run pytest` pass locally

## Quality gates

- [ ] Configure `ruff` in `pyproject.toml`
- [ ] Make `uv run ruff check .` pass
- [ ] Make `uv run ruff format --check .` pass
- [ ] Add simple error messages for invalid CLI input

## Manual verification

- [ ] Add an `artifacts/audio/` output convention
- [ ] Run a local Kokoro smoke test after the unit-tested path works
- [ ] Verify sample rate from the installed `mlx-audio` API instead of assuming it
- [ ] Capture a short benchmark on the M3 Air once synthesis works

## Deferred unless needed

- [ ] FastAPI wrapper
- [ ] OpenAI-compatible local server mode
- [ ] More advanced voice models beyond Kokoro
- [ ] Any Apple Foundation Models bridge for text preprocessing
