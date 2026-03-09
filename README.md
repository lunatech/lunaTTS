# lunaTTS

Local text-to-speech for Apple Silicon, built around `mlx-audio` and a small Python CLI.

`lunaTTS` is aimed at one practical goal: turn local text or Markdown files into WAV audio on an
M-series Mac without adding a server stack or a large application framework.

License: GPL-3.0-or-later. See [LICENSE](/Users/lunatech/work/lunaTTS/LICENSE).

## Status

- Early but usable CLI baseline
- Primary target: `mlx-community/Kokoro-82M-bf16`
- Secondary comparison target: `Qwen3-TTS-12Hz-0.6B-Base-bf16`
- Optimized for Apple Silicon development, not cross-platform deployment

## What It Does

- Synthesizes speech from inline text or a local input file
- Cleans common Markdown before synthesis
- Chunks long inputs into smaller synthesis segments
- Writes WAV artifacts under `artifacts/audio/`
- Refuses to overwrite existing artifacts
- Rejects symlinked output paths and paths outside the artifact root
- Keeps the `mlx-audio` integration in one module

## Requirements

- macOS on Apple Silicon
- Python `>=3.11,<3.14`
- [`uv`](https://docs.astral.sh/uv/)

## Install

```bash
uv sync
```

## Quick Start

Inline text:

```bash
uv run python -m lunatts.cli \
  --text "hello from lunaTTS" \
  --output artifacts/audio/hello.wav
```

Markdown or text file:

```bash
uv run python -m lunatts.cli \
  --input-file notes.md \
  --output artifacts/audio/notes.wav
```

Debug logging:

```bash
uv run python -m lunatts.cli \
  --input-file notes.md \
  --output artifacts/audio/notes.wav \
  --log-level DEBUG
```

Installed CLI entry point:

```bash
uv run lunatts --text "hello" --output artifacts/audio/hello.wav
```

## CLI Options

```text
--text TEXT
--input-file PATH
--output PATH
--voice NAME
--instruct TEXT
--speed FLOAT
--lang-code CODE
--temperature FLOAT
--top-p FLOAT
--top-k INT
--max-tokens INT
--repetition-penalty FLOAT
--chunk-line-threshold INT
--model MODEL
--log-level {DEBUG,INFO,WARNING,ERROR}
```

## Models

Current default:

- `mlx-community/Kokoro-82M-bf16`

Planned comparison target:

- `Qwen3-TTS-12Hz-0.6B-Base-bf16`

Larger `1.7B`-class voice models are intentionally deferred until they are measured on this exact
machine class.

## Security and Artifact Rules

The CLI is local-first, but it still treats file and artifact handling conservatively:

- output must end in `.wav`
- output must stay under `artifacts/audio/`
- existing artifact files are not overwritten
- symlinked artifact paths are rejected
- oversized input files and oversized prompt text are rejected
- expanded segment count and generated audio size are bounded

This keeps the default workflow safer for local automation and for eventual GitHub release
artifacts.

## Development

Run the checks used in this repo:

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

Project layout:

```text
src/lunatts/__init__.py
src/lunatts/engine.py
src/lunatts/cli.py
src/lunatts/io.py
src/lunatts/types.py
tests/test_engine.py
tests/test_cli.py
tests/test_io.py
```

## Release Binary

This repo can publish an unsigned macOS arm64 CLI binary through GitHub Actions.

The included release workflow:

- runs on a GitHub-hosted Apple Silicon runner
- installs Python and `uv`
- builds a single-file `lunatts` executable with PyInstaller
- archives it as `lunatts-macos-arm64.tar.gz`
- uploads the archive to the GitHub release for a `v*` tag

Important limitations:

- the binary is not codesigned or notarized
- macOS Gatekeeper may warn on first launch
- the release workflow validates packaging, not end-to-end MLX synthesis quality on every runner

## Notes

- `mlx-audio` imports are intentionally isolated in `src/lunatts/engine.py`
- Markdown bold text is rewritten as quoted uppercase text as a lightweight emphasis hint
- When the runtime environment is missing `pip`, `lunatts` bootstraps it with `ensurepip` before
  first model load because the current `mlx-audio` dependency path may invoke `python -m pip`

## References

- [research.md](/Users/lunatech/work/lunaTTS/research.md)
- [to-do.md](/Users/lunatech/work/lunaTTS/to-do.md)
- [AGENTS.md](/Users/lunatech/work/lunaTTS/AGENTS.md)
