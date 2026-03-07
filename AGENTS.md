# AGENTS.md

This file defines repo-specific working rules for future agent runs in this repository.

## Scope

The project goal is a local Python TTS tool for Apple Silicon, starting with `mlx-audio`.

Do not drift into unrelated experiments unless the user explicitly asks.

## Primary direction

- default to `mlx-audio` for speech generation
- treat Apple Foundation Models as optional text-preprocessing support, not the main TTS engine
- prioritize a small local CLI before any server mode

## Hard requirements

- use `uv` for dependency and environment management
- make tests runnable with `uv run pytest`
- use `ruff` as the first lint gate
- avoid deep nested modules and subpackages
- prioritize models that realistically fit this Apple M3 laptop with 16 GB unified memory

## Preferred project shape

Keep the package flat under `src/lunatts`.

Preferred files:

- `src/lunatts/__init__.py`
- `src/lunatts/engine.py`
- `src/lunatts/cli.py`
- `src/lunatts/io.py`
- `src/lunatts/types.py`

Avoid creating deep trees like:

- `src/lunatts/services/...`
- `src/lunatts/providers/...`
- `src/lunatts/domain/...`

If complexity grows, split only when the current file becomes hard to reason about.

## Dependency rules

- prefer the smallest dependency set that can ship a working CLI
- keep `mlx-audio` imports concentrated in one place
- avoid introducing web frameworks until the local CLI and tests are stable

## Model selection rules

- start with `mlx-community/Kokoro-82M-bf16`
- treat `Qwen3-TTS-12Hz-0.6B-Base-bf16` as the next comparison target
- do not assume larger `1.7B`-class models are acceptable on this machine without measurement
- prefer the model that gives a stable local baseline on this exact laptop, not the most capable model on paper

## Testing rules

- add tests with each meaningful behavior change
- prefer fast unit tests over slow integration tests
- mock model generation in unit tests
- only add synthesis smoke tests as optional manual verification

## Quality rules

- configure `ruff` in `pyproject.toml`
- keep code and tests simple enough that `ruff` warnings are actionable, not ignored
- add short comments only where behavior is non-obvious

## Workflow

When implementing:

1. update [to-do.md](/Users/lunatech/work/lunaTTS/to-do.md) if the work queue changed materially
2. keep [README.md](/Users/lunatech/work/lunaTTS/README.md) aligned with the actual project shape
3. avoid speculative abstractions
4. prefer one solid baseline path over multiple half-finished options

## Commands to prefer

```bash
uv sync
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

## Reference docs

- implementation brief: [README.md](/Users/lunatech/work/lunaTTS/README.md)
- research note: [research.md](/Users/lunatech/work/lunaTTS/research.md)
- work queue: [to-do.md](/Users/lunatech/work/lunaTTS/to-do.md)
