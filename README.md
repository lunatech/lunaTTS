# lunaTTS

Local text-to-speech on Apple Silicon, built in Python for this MacBook Air M3.

The current implementation target is `mlx-audio` on top of MLX. Apple Foundation Models are not the primary TTS path because Apple’s public Foundation Models API is currently a Swift-first language-model framework, not a Python speech-synthesis stack. See [research.md](/Users/lunatech/work/lunaTTS/research.md).

## Objective

Build a small, testable local TTS tool that:

- runs on this Apple M3 MacBook Air
- uses `uv` for package and environment management
- uses `mlx-audio` as the first implementation target
- exposes a minimal Python API and a small CLI
- writes audio output to local files
- has tests runnable through `uv`
- uses `ruff` to catch bad Python practices early
- avoids deep nested modules

## Non-goals

- no large framework scaffold
- no deep package hierarchy
- no premature web service unless the local CLI works first
- no dependency on Apple Foundation Models for speech generation

## Project shape

Keep the codebase shallow.

```text
lunaTTS/
├── AGENTS.md
├── README.md
├── research.md
├── to-do.md
├── pyproject.toml
├── src/
│   └── lunatts/
│       ├── __init__.py
│       ├── cli.py
│       ├── engine.py
│       ├── io.py
│       └── types.py
└── tests/
    ├── test_cli.py
    ├── test_engine.py
    └── test_io.py
```

This baseline now exists with the flat package layout above. The implementation keeps `mlx-audio`
imports isolated in `engine.py` and uses a small CLI entrypoint.

## Technical requirements

### Package management

Use `uv` for all package and environment work.

Expected commands:

```bash
uv sync
uv add mlx mlx-audio numpy soundfile
uv add --dev pytest ruff
```

Use Python 3.11 through 3.13 for this project. The current `mlx-audio` dependency stack is not
reliable on Python 3.14 in local smoke testing on March 7, 2026, and the resolved `onnxruntime`
wheel set does not support Python 3.10.

### Test execution

Tests must run through `uv`.

Expected command:

```bash
uv run pytest
```

The initial tests should focus on:

- argument validation
- output path handling
- behavior when generation returns no audio
- the interface boundary around `mlx-audio`

Do not make the first test suite depend on model downloads or slow end-to-end synthesis.

### Linting

Use `ruff` as the default linting gate.

Expected commands:

```bash
uv run ruff check .
uv run ruff format --check .
```

Ruff should be configured in `pyproject.toml`, not spread across extra files unless there is a clear need.

### Package layout

Avoid deep nesting.

Good:

- `src/lunatts/engine.py`
- `src/lunatts/cli.py`
- `src/lunatts/io.py`

Bad:

- `src/lunatts/services/tts/providers/mlx/runtime/generation.py`

If a concern can stay in one flat module, keep it there.

### Model fit requirement

The implementation must explicitly target models that fit this machine in practice:

- Apple M3
- 16 GB unified memory
- fanless MacBook Air thermal envelope

Initial model requirements:

- baseline support for `mlx-community/Kokoro-82M-bf16`
- design the code so `Qwen3-TTS-12Hz-0.6B-Base-bf16` can be tested next
- do not optimize first for larger `1.7B`-class voice models

This must be treated as a real acceptance requirement, not just a research note.

The project should prove model fit with lightweight local validation:

- successful synthesis on this laptop
- basic latency measurement
- basic memory-pressure observation during manual testing

## Implemented baseline

The repository now includes:

- `pyproject.toml` configured for `uv`, `pytest`, and `ruff`
- `src/lunatts/engine.py` as the only `mlx-audio` integration layer
- `src/lunatts/io.py` for text validation and WAV output-path handling
- `src/lunatts/cli.py` for a minimal local CLI
- `src/lunatts/types.py` for the small request/result data model
- mocked unit tests in `tests/test_engine.py`, `tests/test_cli.py`, and `tests/test_io.py`

The engine uses a metadata-first sample-rate strategy:

- use `result.sample_rate` when the model returns it
- otherwise use `model.sample_rate` when available
- otherwise fall back to `24000` as a safe baseline until runtime verification is done

## Acceptance criteria

The current baseline is intended to support:

- `uv sync`
- `uv run pytest`
- `uv run ruff check .`
- `uv run python -m lunatts.cli --text "hello" --output artifacts/audio/hello.wav`
- `uv run python -m lunatts.cli --input-file notes.md --output artifacts/audio/notes.wav`

And it should:

- create the output directory if needed
- fail clearly on invalid input
- accept direct text or file input
- clean common markdown formatting when reading `.md` or `.markdown` files
- keep model loading isolated behind one interface
- avoid importing `mlx-audio` from many places
- support a baseline model that fits this M3 Air in practice

## CLI usage

Short inline text:

```bash
uv run --python 3.13 python -m lunatts.cli --text "hello" --output artifacts/audio/hello.wav
```

Markdown file input:

```bash
uv run --python 3.13 python -m lunatts.cli --input-file notes.md --output artifacts/audio/notes.wav
```

Verbose progress logging:

```bash
uv run --python 3.13 python -m lunatts.cli --input-file notes.md --output artifacts/audio/notes.wav --log-level DEBUG
```

When `--input-file` points to `.md` or `.markdown`, the CLI strips common markdown constructs before
synthesis, including headings, list markers, emphasis markers, inline code fences, fenced code blocks,
blockquote prefixes, and inline links.

Long file input is chunked automatically once it exceeds the default threshold of `80` lines. The
chunker uses greedy paragraph packing and falls back to sentence-based splitting for oversized
paragraphs so large documents do not get pushed through one monolithic synthesis call.
When chunking is active, the engine logs chunk progress and writes intermediate WAV files under a
directory alongside the final output, for example `artifacts/audio/notes.chunks/`.

## Notes for implementation and next verification

- Keep the `mlx-audio` dependency behind one adapter layer in `engine.py`.
- Prefer WAV output first.
- Treat sample-rate handling explicitly; the current fallback is `24000` only when metadata is absent.
- Make tests mock the adapter boundary instead of exercising MLX internals.
- Keep CLI flags minimal until the core path is stable.

## Manual smoke test notes

Validated on March 7, 2026 with Python 3.13:

```bash
uv sync --python 3.13
.venv/bin/python -m ensurepip --upgrade
uv run --python 3.13 python -m lunatts.cli --text "hello from lunaTTS" --output artifacts/audio/hello.wav
```

Notes:

- `mlx-audio` succeeded end-to-end with `mlx-community/Kokoro-82M-bf16`.
- `lunatts` now bootstraps `pip` with `ensurepip` before first model load when the `uv` virtualenv
  does not include it, because the Kokoro dependency path invokes `python -m pip` at runtime to
  install the required spaCy language model if it is not already present.
- MLX Metal initialization failed inside the sandboxed runner but succeeded outside the sandbox on this
  machine, so real synthesis verification should be treated as a local machine smoke test.

## Current status

Current docs:

- [research.md](/Users/lunatech/work/lunaTTS/research.md): research findings and architecture recommendation
- [to-do.md](/Users/lunatech/work/lunaTTS/to-do.md): work queue
- [AGENTS.md](/Users/lunatech/work/lunaTTS/AGENTS.md): repo-specific working rules for future agent runs
