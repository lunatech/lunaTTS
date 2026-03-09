from pathlib import Path

import pytest

from lunatts.io import (
    chunk_text,
    normalize_markdown,
    prepare_output_path,
    read_input_text,
    validate_text,
)
from lunatts.types import MAX_INPUT_BYTES, MAX_INPUT_CHARS


def test_validate_text_rejects_blank_input() -> None:
    with pytest.raises(ValueError, match="text must not be empty"):
        validate_text("   ")


def test_prepare_output_path_creates_parent_directories(tmp_path: Path) -> None:
    output_path = Path("artifacts/audio/nested/audio.wav")

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.chdir(tmp_path)
        result = prepare_output_path(output_path)

    assert result == output_path
    assert (tmp_path / output_path.parent).exists()


def test_prepare_output_path_requires_wav_suffix(tmp_path: Path) -> None:
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.chdir(tmp_path)
        with pytest.raises(ValueError, match="must end with .wav"):
            prepare_output_path(Path("artifacts/audio/audio.mp3"))


def test_prepare_output_path_rejects_paths_outside_artifact_root(tmp_path: Path) -> None:
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.chdir(tmp_path)
        with pytest.raises(ValueError, match="must stay under"):
            prepare_output_path(Path("../escape.wav"))


def test_prepare_output_path_rejects_existing_files(tmp_path: Path) -> None:
    output_path = tmp_path / "artifacts/audio/existing.wav"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(b"already here")

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.chdir(tmp_path)
        with pytest.raises(FileExistsError, match="refusing to overwrite"):
            prepare_output_path(Path("artifacts/audio/existing.wav"))


def test_prepare_output_path_rejects_symlinked_parent(tmp_path: Path) -> None:
    safe_root = tmp_path / "artifacts/audio"
    safe_root.mkdir(parents=True, exist_ok=True)
    real_dir = tmp_path / "elsewhere"
    real_dir.mkdir()
    (safe_root / "link").symlink_to(real_dir, target_is_directory=True)

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.chdir(tmp_path)
        with pytest.raises(ValueError, match="must not traverse symlinked directories"):
            prepare_output_path(Path("artifacts/audio/link/output.wav"))


def test_validate_text_rejects_oversized_input() -> None:
    with pytest.raises(ValueError, match=str(MAX_INPUT_CHARS)):
        validate_text("a" * (MAX_INPUT_CHARS + 1))


def test_read_input_text_rejects_oversized_files(tmp_path: Path) -> None:
    input_path = tmp_path / "large.txt"
    input_path.write_text("a" * (MAX_INPUT_BYTES + 1), encoding="utf-8")

    with pytest.raises(ValueError, match=str(MAX_INPUT_BYTES)):
        read_input_text(input_path)


def test_normalize_markdown_strips_common_formatting() -> None:
    result = normalize_markdown(
        "# Title\n\n1. First item\n2. Second with **bold** and [link](https://example.com)\n\n`code`\n"
    )

    assert result == 'Title\n\nFirst item\nSecond with "BOLD" and link\n\ncode'


def test_read_input_text_normalizes_markdown_files(tmp_path: Path) -> None:
    input_path = tmp_path / "sample.md"
    input_path.write_text("> Quote\n\n- item\n\n![alt](img.png)", encoding="utf-8")

    assert read_input_text(input_path) == ("Quote\n\nitem\n\nalt", None)


def test_normalize_markdown_keeps_bold_as_best_effort_tts_hint() -> None:
    result = normalize_markdown("This is **very important** right now.")

    assert result == 'This is "VERY IMPORTANT" right now.'


def test_chunk_text_packs_paragraphs_greedily() -> None:
    chunks = chunk_text("one\n\ntwo\n\nthree\n\nfour", max_lines=3)

    assert chunks == ("one\n\ntwo", "three\n\nfour")


def test_chunk_text_splits_oversized_paragraph_by_sentences() -> None:
    text = "First sentence.\nSecond sentence.\nThird sentence.\nFourth sentence."

    chunks = chunk_text(text, max_lines=2)

    assert chunks == (
        "First sentence. Second sentence.",
        "Third sentence. Fourth sentence.",
    )
