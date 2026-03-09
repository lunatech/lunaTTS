from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from lunatts.types import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_CHUNK_LINE_THRESHOLD,
    MAX_INPUT_BYTES,
    MAX_INPUT_CHARS,
)

PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n+")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])(?:\s+|\n+)(?=[A-Z0-9\"'(\[])")
logger = logging.getLogger(__name__)


def validate_text(text: str) -> str:
    cleaned = text.strip()
    if not cleaned:
        msg = "text must not be empty"
        raise ValueError(msg)
    if len(cleaned) > MAX_INPUT_CHARS:
        msg = f"text must not exceed {MAX_INPUT_CHARS} characters"
        raise ValueError(msg)
    return cleaned


def prepare_output_path(output_path: str | Path) -> Path:
    path = Path(output_path)
    if path.suffix.lower() != ".wav":
        msg = "output path must end with .wav"
        raise ValueError(msg)

    _validate_artifact_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def read_input_text(
    input_path: str | Path,
    *,
    chunk_line_threshold: int = DEFAULT_CHUNK_LINE_THRESHOLD,
) -> tuple[str, tuple[str, ...] | None]:
    path = Path(input_path)
    try:
        size_bytes = path.stat().st_size
    except FileNotFoundError:
        raise
    if size_bytes > MAX_INPUT_BYTES:
        msg = f"input file must not exceed {MAX_INPUT_BYTES} bytes"
        raise ValueError(msg)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".md", ".markdown"}:
        text = normalize_markdown(text)
    cleaned = validate_text(text)
    chunks = chunk_text(cleaned, max_lines=chunk_line_threshold)
    if len(chunks) > 1:
        logger.info(
            "Chunked %s into %d segments using a %d-line threshold",
            path,
            len(chunks),
            chunk_line_threshold,
        )
    return cleaned, chunks if len(chunks) > 1 else None


def normalize_markdown(text: str) -> str:
    normalized = text.replace("\r\n", "\n")
    normalized = re.sub(r"```.*?```", " ", normalized, flags=re.DOTALL)
    normalized = re.sub(r"`([^`]+)`", r"\1", normalized)
    normalized = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", normalized)
    normalized = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", normalized)
    normalized = re.sub(r"^[ \t]*#{1,6}[ \t]*", "", normalized, flags=re.MULTILINE)
    normalized = re.sub(r"^[ \t]*[-*+][ \t]+", "", normalized, flags=re.MULTILINE)
    normalized = re.sub(r"^[ \t]*\d+\.[ \t]+", "", normalized, flags=re.MULTILINE)
    normalized = re.sub(r"^[ \t]*>[ \t]?", "", normalized, flags=re.MULTILINE)
    normalized = re.sub(r"(\*\*|__)(.*?)\1", _render_strong_emphasis, normalized)
    normalized = re.sub(r"(\*|_)(.*?)\1", r"\2", normalized)
    normalized = re.sub(r"^[ \t]*[-*_]{3,}[ \t]*$", " ", normalized, flags=re.MULTILINE)
    normalized = re.sub(r"\n{2,}", "\n\n", normalized)
    normalized = re.sub(r"[ \t]+", " ", normalized)
    return normalized.strip()


def _render_strong_emphasis(match: re.Match[str]) -> str:
    emphasized = re.sub(r"\s+", " ", match.group(2)).strip()
    if not emphasized:
        return ""
    return f'"{emphasized.upper()}"'


def chunk_text(text: str, *, max_lines: int = DEFAULT_CHUNK_LINE_THRESHOLD) -> tuple[str, ...]:
    if max_lines < 1:
        msg = "chunk line threshold must be at least 1"
        raise ValueError(msg)

    cleaned = validate_text(text)
    if count_lines(cleaned) <= max_lines:
        return (cleaned,)

    paragraphs = [validate_text(part) for part in PARAGRAPH_SPLIT_RE.split(cleaned) if part.strip()]
    return tuple(_pack_blocks(paragraphs, max_lines=max_lines, joiner="\n\n", separator_lines=1))


def count_lines(text: str) -> int:
    return text.count("\n") + 1 if text else 0


def _pack_blocks(
    blocks: list[str],
    *,
    max_lines: int,
    joiner: str,
    separator_lines: int,
) -> list[str]:
    packed: list[str] = []
    current: list[str] = []
    current_lines = 0

    for block in blocks:
        units = _split_oversized_block(block, max_lines=max_lines)
        for unit in units:
            unit_lines = count_lines(unit)
            projected = current_lines + unit_lines
            if current:
                projected += separator_lines

            if current and projected > max_lines:
                packed.append(joiner.join(current))
                current = [unit]
                current_lines = unit_lines
                continue

            if not current:
                current = [unit]
                current_lines = unit_lines
                continue

            current.append(unit)
            current_lines = projected

    if current:
        packed.append(joiner.join(current))

    return packed


def _split_oversized_block(block: str, *, max_lines: int) -> list[str]:
    if count_lines(block) <= max_lines:
        return [block]

    sentences = [part.strip() for part in SENTENCE_SPLIT_RE.split(block) if part.strip()]
    if len(sentences) > 1:
        return _pack_blocks(sentences, max_lines=max_lines, joiner=" ", separator_lines=0)

    lines = [line.strip() for line in block.splitlines() if line.strip()]
    if len(lines) > 1:
        return _pack_blocks(lines, max_lines=max_lines, joiner="\n", separator_lines=0)

    return [block]


def write_wav(output_path: Path, audio: Any, sample_rate: int) -> None:
    import soundfile as sf

    sf.write(str(output_path), audio, sample_rate)


def _validate_artifact_path(path: Path) -> None:
    artifact_root = (Path.cwd() / DEFAULT_ARTIFACTS_DIR).resolve(strict=False)
    candidate = _resolve_from_cwd(path)

    for parent in [candidate.parent, *candidate.parent.parents]:
        if parent.exists() and parent.is_symlink():
            raise ValueError(f"output path must not traverse symlinked directories: {parent}")
        if parent == parent.parent:
            break

    resolved_candidate = candidate.resolve(strict=False)

    try:
        resolved_candidate.relative_to(artifact_root)
    except ValueError as exc:
        raise ValueError(f"output path must stay under {DEFAULT_ARTIFACTS_DIR}") from exc

    if candidate.exists() or candidate.is_symlink():
        raise FileExistsError(f"refusing to overwrite existing artifact: {path}")


def _resolve_from_cwd(path: Path) -> Path:
    if path.is_absolute():
        return path
    return Path.cwd() / path
