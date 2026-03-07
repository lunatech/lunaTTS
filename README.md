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

## Planned shape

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

If a file does not clearly earn its existence, keep the logic in fewer files.

## Technical requirements

### Package management

Use `uv` for all package and environment work.

Expected commands:

```bash
uv sync
uv add mlx mlx-audio numpy soundfile
uv add --dev pytest ruff
```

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

## Build order

1. Create `pyproject.toml` with `uv`, `pytest`, and `ruff` support.
2. Add a flat `src/lunatts` package.
3. Build a minimal `engine.py` wrapper around `mlx-audio`.
4. Add a small CLI in `cli.py`.
5. Add fast unit tests with mocked model generation.
6. Add one optional smoke-test path for local manual verification.
7. Benchmark only after the baseline works.

## Acceptance criteria

The first usable version should support:

- `uv sync`
- `uv run pytest`
- `uv run ruff check .`
- `uv run python -m lunatts.cli --text "hello" --output artifacts/audio/hello.wav`

And it should:

- create the output directory if needed
- fail clearly on invalid input
- keep model loading isolated behind one interface
- avoid importing `mlx-audio` from many places

## Notes for implementation

- Keep the `mlx-audio` dependency behind one adapter layer in `engine.py`.
- Prefer WAV output first.
- Treat sample-rate handling explicitly; do not hardcode it without verifying the installed API.
- Make tests mock the adapter boundary instead of exercising MLX internals.
- Keep CLI flags minimal until the core path is stable.

## Current status

Current docs:

- [research.md](/Users/lunatech/work/lunaTTS/research.md): research findings and architecture recommendation
- [to-do.md](/Users/lunatech/work/lunaTTS/to-do.md): work queue
- [AGENTS.md](/Users/lunatech/work/lunaTTS/AGENTS.md): repo-specific working rules for future agent runs
