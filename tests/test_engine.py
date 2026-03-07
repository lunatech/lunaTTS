import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from lunatts import engine
from lunatts.engine import TTSClient
from lunatts.types import DEFAULT_SAMPLE_RATE, SynthesisRequest


class FakeModel:
    def __init__(self, chunks: list[Any], sample_rate: int | None = None) -> None:
        self._chunks = chunks
        self.sample_rate = sample_rate
        self.calls: list[dict[str, Any]] = []

    def generate(self, **kwargs: Any) -> list[Any]:
        self.calls.append(kwargs)
        return self._chunks


def test_synthesize_writes_audio_with_chunk_sample_rate(tmp_path: Path) -> None:
    captured: dict[str, Any] = {}
    chunk = SimpleNamespace(audio=[0.1, 0.2], sample_rate=16_000)
    model = FakeModel([chunk], sample_rate=22_050)
    client = TTSClient(
        model_name="baseline",
        model_loader=lambda _: model,
        audio_writer=lambda path, audio, sample_rate: captured.update(
            path=path, audio=audio, sample_rate=sample_rate
        ),
    )

    result = client.synthesize(
        SynthesisRequest(text="hello", output_path=tmp_path / "hello.wav", model_name="baseline")
    )

    assert captured["path"] == tmp_path / "hello.wav"
    assert captured["audio"] == [0.1, 0.2]
    assert captured["sample_rate"] == 16_000
    assert model.calls == [
        {
            "text": "hello",
            "voice": "af_heart",
            "speed": 1.0,
            "lang_code": "a",
        }
    ]
    assert result.sample_rate == 16_000


def test_synthesize_falls_back_to_model_sample_rate(tmp_path: Path) -> None:
    captured: dict[str, Any] = {}
    chunk = SimpleNamespace(audio=[0.1, 0.2])
    model = FakeModel([chunk], sample_rate=22_050)
    client = TTSClient(
        model_name="baseline",
        model_loader=lambda _: model,
        audio_writer=lambda path, audio, sample_rate: captured.update(
            path=path, audio=audio, sample_rate=sample_rate
        ),
    )

    client.synthesize(
        SynthesisRequest(text="hello", output_path=tmp_path / "hello.wav", model_name="baseline")
    )

    assert captured["sample_rate"] == 22_050


def test_synthesize_uses_default_sample_rate_when_metadata_missing(tmp_path: Path) -> None:
    captured: dict[str, Any] = {}
    chunk = SimpleNamespace(audio=[0.1, 0.2], sample_rate=None)
    model = FakeModel([chunk], sample_rate=None)
    client = TTSClient(
        model_name="baseline",
        model_loader=lambda _: model,
        audio_writer=lambda path, audio, sample_rate: captured.update(
            path=path, audio=audio, sample_rate=sample_rate
        ),
    )

    client.synthesize(
        SynthesisRequest(text="hello", output_path=tmp_path / "hello.wav", model_name="baseline")
    )

    assert captured["sample_rate"] == DEFAULT_SAMPLE_RATE


def test_synthesize_raises_when_generation_returns_no_audio(tmp_path: Path) -> None:
    model = FakeModel([])
    client = TTSClient(
        model_name="baseline",
        model_loader=lambda _: model,
        audio_writer=lambda _path, _audio, _sample_rate: None,
    )

    with pytest.raises(RuntimeError, match="returned no audio"):
        client.synthesize(
            SynthesisRequest(
                text="hello",
                output_path=tmp_path / "hello.wav",
                model_name="baseline",
            )
        )


def test_synthesize_concatenates_chunked_audio(tmp_path: Path) -> None:
    captured: list[dict[str, Any]] = []
    model = FakeModel([SimpleNamespace(audio=[0.1, 0.2], sample_rate=24_000)])
    client = TTSClient(
        model_name="baseline",
        model_loader=lambda _: model,
        audio_writer=lambda path, audio, sample_rate: captured.append(
            {"path": path, "audio": list(audio), "sample_rate": sample_rate}
        ),
    )

    result = client.synthesize(
        SynthesisRequest(
            text="first\n\nsecond",
            text_chunks=("first", "second"),
            output_path=tmp_path / "chunked.wav",
            model_name="baseline",
        )
    )

    assert captured[0]["path"] == tmp_path / "chunked.chunks" / "chunk-001.wav"
    assert captured[0]["audio"] == [0.1, 0.2]
    assert captured[1]["path"] == tmp_path / "chunked.chunks" / "chunk-002.wav"
    assert captured[1]["audio"] == [0.1, 0.2]
    assert captured[2]["path"] == tmp_path / "chunked.wav"
    assert captured[2]["audio"] == [0.1, 0.2, 0.1, 0.2]
    assert captured[2]["sample_rate"] == 24_000
    assert [call["text"] for call in model.calls] == ["first", "second"]
    assert result.sample_rate == 24_000


def test_ensure_pip_available_skips_bootstrap_when_pip_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[Any, ...]] = []

    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: object() if name == "pip" else None,
    )
    monkeypatch.setattr(
        engine.subprocess,
        "run",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )

    engine._ensure_pip_available()

    assert calls == []


def test_ensure_pip_available_bootstraps_pip(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded: dict[str, Any] = {}

    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: None if name == "pip" else object(),
    )

    def fake_run(*args: Any, **kwargs: Any) -> Any:
        recorded["args"] = args
        recorded["kwargs"] = kwargs
        return SimpleNamespace(returncode=0, stderr="", stdout="")

    monkeypatch.setattr(engine.subprocess, "run", fake_run)

    engine._ensure_pip_available()

    assert recorded["args"] == ([engine.sys.executable, "-m", "ensurepip", "--upgrade"],)
    assert recorded["kwargs"] == {
        "capture_output": True,
        "text": True,
        "check": False,
    }


def test_ensure_pip_available_raises_when_bootstrap_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: None if name == "pip" else object(),
    )
    monkeypatch.setattr(
        engine.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=1, stderr="boom", stdout=""),
    )

    with pytest.raises(RuntimeError, match="Unable to bootstrap pip"):
        engine._ensure_pip_available()
