from pathlib import Path

from lunatts.cli import main
from lunatts.types import SynthesisResult


class FakeEngine:
    def __init__(self, output_path: Path) -> None:
        self.output_path = output_path
        self.request = None

    def synthesize(self, request):  # noqa: ANN001
        self.request = request
        return SynthesisResult(
            output_path=self.output_path,
            sample_rate=24_000,
            model_name=request.model_name,
        )


def test_main_passes_arguments_to_engine(tmp_path: Path, capsys) -> None:
    output_path = tmp_path / "cli.wav"
    engine = FakeEngine(output_path)

    exit_code = main(
        [
            "--text",
            "hello",
            "--output",
            str(output_path),
            "--voice",
            "af_voice",
            "--speed",
            "1.25",
            "--lang-code",
            "b",
            "--model",
            "custom-model",
        ],
        engine=engine,
    )

    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.out.strip() == str(output_path)
    assert engine.request.text == "hello"
    assert engine.request.output_path == output_path
    assert engine.request.voice == "af_voice"
    assert engine.request.speed == 1.25
    assert engine.request.lang_code == "b"
    assert engine.request.model_name == "custom-model"


def test_main_prints_errors_to_stderr(tmp_path: Path, capsys) -> None:
    class FailingEngine:
        def synthesize(self, _request):  # noqa: ANN001
            raise ValueError("bad input")

    output_path = tmp_path / "cli.wav"
    exit_code = main(["--text", "hello", "--output", str(output_path)], engine=FailingEngine())
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "Error: bad input" in captured.err


def test_main_reads_markdown_input_file(tmp_path: Path, capsys) -> None:
    input_path = tmp_path / "notes.md"
    input_path.write_text(
        "# Heading\n\n- **Bold** item with [link](https://example.com)\n\n```py\nprint('ignore')\n```\n",
        encoding="utf-8",
    )
    output_path = tmp_path / "cli.wav"
    engine = FakeEngine(output_path)

    exit_code = main(
        ["--input-file", str(input_path), "--output", str(output_path)],
        engine=engine,
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.out.strip() == str(output_path)
    assert engine.request.text == "Heading\n\nBold item with link"
    assert engine.request.text_chunks is None


def test_main_chunks_long_file_input(tmp_path: Path, capsys) -> None:
    input_path = tmp_path / "long.md"
    input_path.write_text("# A\n\none\n\ntwo\n\nthree\n\nfour", encoding="utf-8")
    output_path = tmp_path / "cli.wav"
    engine = FakeEngine(output_path)

    exit_code = main(
        [
            "--input-file",
            str(input_path),
            "--chunk-line-threshold",
            "3",
            "--output",
            str(output_path),
        ],
        engine=engine,
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.out.strip() == str(output_path)
    assert engine.request.text_chunks == ("A\n\none", "two\n\nthree", "four")


def test_main_accepts_log_level_argument(tmp_path: Path, capsys) -> None:
    output_path = tmp_path / "cli.wav"
    engine = FakeEngine(output_path)

    exit_code = main(
        ["--text", "hello", "--log-level", "DEBUG", "--output", str(output_path)],
        engine=engine,
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.out.strip() == str(output_path)
