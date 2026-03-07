from pathlib import Path

import pytest

from lunatts.io import (
    chunk_text,
    normalize_markdown,
    prepare_output_path,
    read_input_text,
    validate_text,
)


def test_validate_text_rejects_blank_input() -> None:
    with pytest.raises(ValueError, match="text must not be empty"):
        validate_text("   ")


def test_prepare_output_path_creates_parent_directories(tmp_path: Path) -> None:
    output_path = tmp_path / "nested" / "audio.wav"

    result = prepare_output_path(output_path)

    assert result == output_path
    assert output_path.parent.exists()


def test_prepare_output_path_requires_wav_suffix(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must end with .wav"):
        prepare_output_path(tmp_path / "audio.mp3")


def test_normalize_markdown_strips_common_formatting() -> None:
    result = normalize_markdown(
        "# Title\n\n1. First item\n2. Second with **bold** and [link](https://example.com)\n\n`code`\n"
    )

    assert result == "Title\n\nFirst item\nSecond with bold and link\n\ncode"


def test_read_input_text_normalizes_markdown_files(tmp_path: Path) -> None:
    input_path = tmp_path / "sample.md"
    input_path.write_text("> Quote\n\n- item\n\n![alt](img.png)", encoding="utf-8")

    assert read_input_text(input_path) == ("Quote\n\nitem\n\nalt", None)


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
