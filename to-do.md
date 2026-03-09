# To Do

## Foundation

- [x] Create `pyproject.toml` for a `uv`-managed project
- [x] Configure runtime dependencies for `mlx`, `mlx-audio`, `numpy`, and `soundfile`
- [x] Configure dev dependencies for `pytest` and `ruff`
- [x] Set `src` layout for a flat `lunatts` package

## Core code

- [x] Add `src/lunatts/__init__.py`
- [x] Add `src/lunatts/engine.py` as the only `mlx-audio` integration layer
- [x] Add `src/lunatts/io.py` for output-path and audio-file writing helpers
- [x] Add `src/lunatts/cli.py` for a minimal command-line interface
- [x] Keep module count low and avoid nested subpackages unless forced by complexity

## Testing

- [x] Add `tests/test_engine.py`
- [x] Add `tests/test_cli.py`
- [x] Add `tests/test_io.py`
- [x] Mock `mlx-audio` interactions instead of downloading models in unit tests
- [x] Make `uv run pytest` pass locally

## Quality gates

- [x] Configure `ruff` in `pyproject.toml`
- [x] Make `uv run ruff check .` pass
- [x] Make `uv run ruff format --check .` pass
- [x] Add simple error messages for invalid CLI input

## Publishing

- [x] Replace the internal README with a public-facing open source README
- [x] Add a GitHub Actions workflow to build a macOS arm64 release binary
- [x] Add a project license before publishing the repository publicly

## Manual verification

- [x] Add an `artifacts/audio/` output convention
- [ ] Confirm `mlx-community/Kokoro-82M-bf16` fits and runs on this M3 Air
- [x] Confirm `mlx-community/Kokoro-82M-bf16` fits and runs on this M3 Air
- [ ] Test whether `Qwen3-TTS-12Hz-0.6B-Base-bf16` is still practical on this machine
- [ ] Treat larger `1.7B`-class models as deferred unless proven workable
- [ ] Run a local Kokoro smoke test after the unit-tested path works
- [x] Run a local Kokoro smoke test after the unit-tested path works
- [ ] Verify sample rate from the installed `mlx-audio` API instead of assuming it
- [ ] Capture a short benchmark on the M3 Air once synthesis works

## Deferred unless needed

- [ ] FastAPI wrapper
- [ ] OpenAI-compatible local server mode
- [ ] More advanced voice models beyond Kokoro
- [ ] Any Apple Foundation Models bridge for text preprocessing
