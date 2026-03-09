import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from lunatts import engine
from lunatts.engine import TTSClient
from lunatts.types import (
    DEFAULT_SAMPLE_RATE,
    MAX_AUDIO_SAMPLES,
    MAX_TEXT_SEGMENTS,
    SynthesisRequest,
)


@pytest.fixture(autouse=True)
def _artifact_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


def artifact_path(name: str) -> Path:
    return Path("artifacts/audio") / name


class FakeModel:
    def __init__(self, chunks: list[Any], sample_rate: int | None = None) -> None:
        self._chunks = chunks
        self.sample_rate = sample_rate
        self.calls: list[dict[str, Any]] = []

    def generate(self, **kwargs: Any) -> list[Any]:
        self.calls.append(kwargs)
        return self._chunks


class SignatureLimitedModel(FakeModel):
    def generate(
        self,
        *,
        text: str,
        voice: str,
        speed: float,
        lang_code: str,
    ) -> list[Any]:
        return super().generate(
            text=text,
            voice=voice,
            speed=speed,
            lang_code=lang_code,
        )


class TokenAwareModel(FakeModel):
    def generate(
        self,
        *,
        text: str,
        voice: str | None = None,
        instruct: str | None = None,
        speed: float = 1.0,
        lang_code: str = "a",
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        max_tokens: int = 4_096,
        repetition_penalty: float | None = None,
        **kwargs: Any,
    ) -> list[Any]:
        return super().generate(
            text=text,
            voice=voice,
            instruct=instruct,
            speed=speed,
            lang_code=lang_code,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
            repetition_penalty=repetition_penalty,
            **kwargs,
        )


def write_fake_wav(path: Path, audio: Any, sample_rate: int) -> None:
    del sample_rate
    path.parent.mkdir(parents=True, exist_ok=True)
    size = max(engine.MIN_WAV_SIZE_BYTES, len(np.asarray(audio).tobytes()))
    path.write_bytes(b"0" * size)


def test_synthesize_writes_audio_with_chunk_sample_rate(tmp_path: Path) -> None:
    captured: dict[str, Any] = {}
    chunk = SimpleNamespace(audio=[0.1, 0.2], sample_rate=16_000)
    model = FakeModel([chunk], sample_rate=22_050)
    client = TTSClient(
        model_name="baseline",
        model_loader=lambda _: model,
        audio_writer=lambda path, audio, sample_rate: (
            write_fake_wav(path, audio, sample_rate),
            captured.update(path=path, audio=audio, sample_rate=sample_rate),
        )[-1],
    )

    result = client.synthesize(
        SynthesisRequest(
            text="hello", output_path=artifact_path("hello.wav"), model_name="baseline"
        )
    )

    assert captured["path"] == artifact_path("hello.wav")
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
        audio_writer=lambda path, audio, sample_rate: (
            write_fake_wav(path, audio, sample_rate),
            captured.update(path=path, audio=audio, sample_rate=sample_rate),
        )[-1],
    )

    client.synthesize(
        SynthesisRequest(
            text="hello", output_path=artifact_path("hello.wav"), model_name="baseline"
        )
    )

    assert captured["sample_rate"] == 22_050


def test_synthesize_uses_default_sample_rate_when_metadata_missing(tmp_path: Path) -> None:
    captured: dict[str, Any] = {}
    chunk = SimpleNamespace(audio=[0.1, 0.2], sample_rate=None)
    model = FakeModel([chunk], sample_rate=None)
    client = TTSClient(
        model_name="baseline",
        model_loader=lambda _: model,
        audio_writer=lambda path, audio, sample_rate: (
            write_fake_wav(path, audio, sample_rate),
            captured.update(path=path, audio=audio, sample_rate=sample_rate),
        )[-1],
    )

    client.synthesize(
        SynthesisRequest(
            text="hello", output_path=artifact_path("hello.wav"), model_name="baseline"
        )
    )

    assert captured["sample_rate"] == DEFAULT_SAMPLE_RATE


def test_synthesize_raises_when_generation_returns_no_audio(tmp_path: Path) -> None:
    model = FakeModel([])
    client = TTSClient(
        model_name="baseline",
        model_loader=lambda _: model,
        audio_writer=write_fake_wav,
    )

    with pytest.raises(RuntimeError, match="returned no audio"):
        client.synthesize(
            SynthesisRequest(
                text="hello",
                output_path=artifact_path("hello.wav"),
                model_name="baseline",
            )
        )


def test_synthesize_concatenates_chunked_audio(tmp_path: Path) -> None:
    captured: list[dict[str, Any]] = []
    model = FakeModel([SimpleNamespace(audio=[0.1, 0.2], sample_rate=24_000)])
    client = TTSClient(
        model_name="baseline",
        model_loader=lambda _: model,
        audio_writer=lambda path, audio, sample_rate: (
            write_fake_wav(path, audio, sample_rate),
            captured.append({"path": path, "audio": list(audio), "sample_rate": sample_rate}),
        )[-1],
    )

    result = client.synthesize(
        SynthesisRequest(
            text="first\n\nsecond",
            text_chunks=("first", "second"),
            output_path=artifact_path("chunked.wav"),
            model_name="baseline",
        )
    )

    assert captured[0]["path"] == artifact_path("chunked.chunks/chunk-001.wav")
    assert captured[0]["audio"] == [0.1, 0.2]
    assert captured[1]["path"] == artifact_path("chunked.chunks/chunk-002.wav")
    assert captured[1]["audio"] == [0.1, 0.2]
    assert captured[2]["path"] == artifact_path("chunked.wav")
    assert captured[2]["audio"] == [0.1, 0.2, 0.1, 0.2]
    assert captured[2]["sample_rate"] == 24_000
    assert [call["text"] for call in model.calls] == ["first", "second"]
    assert result.sample_rate == 24_000


def test_synthesize_uses_last_audio_piece_within_one_chunk(tmp_path: Path) -> None:
    captured: dict[str, Any] = {}
    model = FakeModel(
        [
            SimpleNamespace(audio=[0.1, 0.2], sample_rate=24_000),
            SimpleNamespace(audio=[0.3, 0.4], sample_rate=24_000),
        ]
    )
    client = TTSClient(
        model_name="baseline",
        model_loader=lambda _: model,
        audio_writer=lambda path, audio, sample_rate: (
            write_fake_wav(path, audio, sample_rate),
            captured.update(path=path, audio=list(audio), sample_rate=sample_rate),
        )[-1],
    )

    result = client.synthesize(
        SynthesisRequest(
            text="hello", output_path=artifact_path("hello.wav"), model_name="baseline"
        )
    )

    assert captured["path"] == artifact_path("hello.wav")
    assert captured["audio"] == [0.3, 0.4]
    assert captured["sample_rate"] == 24_000
    assert result.sample_rate == 24_000


def test_synthesize_uses_final_streamed_audio_snapshot_within_one_chunk(tmp_path: Path) -> None:
    captured: dict[str, Any] = {}
    model = FakeModel(
        [
            SimpleNamespace(audio=[0.1, 0.2], sample_rate=24_000),
            SimpleNamespace(audio=[0.1, 0.2, 0.3, 0.4], sample_rate=24_000),
        ]
    )
    client = TTSClient(
        model_name="baseline",
        model_loader=lambda _: model,
        audio_writer=lambda path, audio, sample_rate: (
            write_fake_wav(path, audio, sample_rate),
            captured.update(path=path, audio=list(audio), sample_rate=sample_rate),
        )[-1],
    )

    result = client.synthesize(
        SynthesisRequest(
            text="hello", output_path=artifact_path("hello.wav"), model_name="baseline"
        )
    )

    assert captured["path"] == artifact_path("hello.wav")
    assert captured["audio"] == [0.1, 0.2, 0.3, 0.4]
    assert captured["sample_rate"] == 24_000
    assert result.sample_rate == 24_000


def test_synthesize_logs_chunk_text_at_debug_level(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = FakeModel([SimpleNamespace(audio=[0.1, 0.2], sample_rate=24_000)])
    client = TTSClient(
        model_name="baseline",
        model_loader=lambda _: model,
        audio_writer=write_fake_wav,
    )

    with caplog.at_level("INFO", logger="lunatts.engine"):
        client.synthesize(
            SynthesisRequest(
                text="first\n\nsecond",
                text_chunks=("first", "second"),
                output_path=artifact_path("chunked.wav"),
                model_name="baseline",
            )
        )

    assert "Synthesizing chunk 1/2" in caplog.text
    assert "Synthesizing chunk 2/2" in caplog.text
    assert "Chunk 1/2 text: 'first'" not in caplog.text
    assert "Chunk 2/2 text: 'second'" not in caplog.text


def test_synthesize_passes_qwen_generation_options_when_supported(tmp_path: Path) -> None:
    model = FakeModel([SimpleNamespace(audio=[0.1, 0.2], sample_rate=24_000)])
    client = TTSClient(
        model_name="qwen",
        model_loader=lambda _: model,
        audio_writer=write_fake_wav,
    )

    client.synthesize(
        SynthesisRequest(
            text="hello",
            output_path=artifact_path("hello.wav"),
            model_name="qwen",
            instruct="Warm, expressive female narrator.",
            temperature=0.6,
            top_p=0.8,
            top_k=50,
            max_tokens=900,
            repetition_penalty=1.2,
        )
    )

    assert model.calls == [
        {
            "text": "hello",
            "voice": "af_heart",
            "instruct": "Warm, expressive female narrator.",
            "speed": 1.0,
            "lang_code": "a",
            "temperature": 0.6,
            "top_p": 0.8,
            "top_k": 50,
            "max_tokens": 900,
            "repetition_penalty": 1.2,
        }
    ]


def test_synthesize_omits_unknown_generation_options_for_limited_models(tmp_path: Path) -> None:
    model = SignatureLimitedModel([SimpleNamespace(audio=[0.1, 0.2], sample_rate=24_000)])
    client = TTSClient(
        model_name="baseline",
        model_loader=lambda _: model,
        audio_writer=write_fake_wav,
    )

    client.synthesize(
        SynthesisRequest(
            text="hello",
            output_path=artifact_path("hello.wav"),
            model_name="baseline",
            temperature=0.6,
            top_p=0.8,
            top_k=50,
            max_tokens=900,
            repetition_penalty=1.2,
        )
    )

    assert model.calls == [
        {
            "text": "hello",
            "voice": "af_heart",
            "speed": 1.0,
            "lang_code": "a",
        }
    ]


def test_synthesize_omits_voice_for_voice_design_models(tmp_path: Path) -> None:
    model = TokenAwareModel([SimpleNamespace(audio=[0.1, 0.2], sample_rate=24_000)])
    model.config = SimpleNamespace(tts_model_type="voice_design")
    model.model_type = "qwen3_tts"
    model.tokenizer = SimpleNamespace(encode=lambda text: text.split())
    client = TTSClient(
        model_name="qwen-voice-design",
        model_loader=lambda _: model,
        audio_writer=write_fake_wav,
    )

    client.synthesize(
        SynthesisRequest(
            text="hello",
            output_path=artifact_path("hello.wav"),
            model_name="qwen-voice-design",
            voice="ignored voice",
            instruct="Warm, expressive female narrator.",
            temperature=0.6,
        )
    )

    assert model.calls == [
        {
            "text": "hello",
            "voice": None,
            "instruct": "Warm, expressive female narrator.",
            "speed": 1.0,
            "lang_code": "a",
            "temperature": 0.6,
            "top_p": None,
            "top_k": None,
            "max_tokens": 4_096,
            "repetition_penalty": None,
        }
    ]


def test_synthesize_rechunks_oversized_tokenized_segments_from_model_metadata(
    tmp_path: Path,
) -> None:
    model = TokenAwareModel([SimpleNamespace(audio=[0.1, 0.2], sample_rate=24_000)])
    model.config = SimpleNamespace(tts_model_type="voice_design")
    model.model_type = "qwen3_tts"
    model.tokenizer = SimpleNamespace(
        encode=lambda text: text.split(),
        model_max_length=1_600,
    )
    client = TTSClient(
        model_name="qwen-voice-design",
        model_loader=lambda _: model,
        audio_writer=write_fake_wav,
    )
    long_sentence = " ".join(f"word{i}" for i in range(270))

    client.synthesize(
        SynthesisRequest(
            text=long_sentence,
            output_path=artifact_path("hello.wav"),
            model_name="qwen-voice-design",
            instruct="Warm, expressive female narrator.",
        )
    )

    assert len(model.calls) == 3
    assert all(call["max_tokens"] == 4_096 for call in model.calls)
    assert all(len(call["text"].split()) <= 100 for call in model.calls)


def test_synthesize_preserves_instruct_across_chunked_segments(tmp_path: Path) -> None:
    model = TokenAwareModel([SimpleNamespace(audio=[0.1, 0.2], sample_rate=24_000)])
    model.config = SimpleNamespace(tts_model_type="voice_design")
    model.model_type = "qwen3_tts"
    model.tokenizer = SimpleNamespace(encode=lambda text: text.split(), model_max_length=1_600)
    client = TTSClient(
        model_name="qwen-voice-design",
        model_loader=lambda _: model,
        audio_writer=write_fake_wav,
    )

    client.synthesize(
        SynthesisRequest(
            text="first\n\nsecond",
            text_chunks=("first", "second"),
            output_path=artifact_path("chunked.wav"),
            model_name="qwen-voice-design",
            instruct="Warm, expressive female narrator.",
        )
    )

    assert len(model.calls) == 2
    assert all(call["instruct"] == "Warm, expressive female narrator." for call in model.calls)


def test_synthesize_logs_generation_kwargs_at_debug_level(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = TokenAwareModel([SimpleNamespace(audio=[0.1, 0.2], sample_rate=24_000)])
    model.config = SimpleNamespace(tts_model_type="voice_design")
    model.model_type = "qwen3_tts"
    model.tokenizer = SimpleNamespace(encode=lambda text: text.split(), model_max_length=1_600)
    client = TTSClient(
        model_name="qwen-voice-design",
        model_loader=lambda _: model,
        audio_writer=write_fake_wav,
    )

    with caplog.at_level("DEBUG", logger="lunatts.engine"):
        client.synthesize(
            SynthesisRequest(
                text="hello from file",
                output_path=artifact_path("hello.wav"),
                model_name="qwen-voice-design",
                instruct="Warm, expressive female narrator.",
                temperature=0.6,
            )
        )

    assert "generation kwargs=" in caplog.text
    assert "Warm, expressive female narrator." in caplog.text
    assert "prompt_tokens=3" in caplog.text


def test_synthesize_raises_when_written_chunk_wav_is_too_small(tmp_path: Path) -> None:
    model = FakeModel([SimpleNamespace(audio=[0.1, 0.2], sample_rate=24_000)])
    client = TTSClient(
        model_name="baseline",
        model_loader=lambda _: model,
        audio_writer=lambda path, _audio, _sample_rate: path.write_bytes(b"tiny"),
    )

    with pytest.raises(RuntimeError, match="suspiciously small"):
        client.synthesize(
            SynthesisRequest(
                text="first\n\nsecond",
                text_chunks=("first", "second"),
                output_path=artifact_path("chunked.wav"),
                model_name="baseline",
            )
        )


def test_synthesize_rejects_excessive_segment_counts(tmp_path: Path) -> None:
    model = FakeModel([SimpleNamespace(audio=[0.1, 0.2], sample_rate=24_000)])
    client = TTSClient(
        model_name="baseline",
        model_loader=lambda _: model,
        audio_writer=write_fake_wav,
    )
    segments = tuple(f"chunk {index}" for index in range(MAX_TEXT_SEGMENTS + 1))

    with pytest.raises(ValueError, match="too many segments"):
        client.synthesize(
            SynthesisRequest(
                text=segments[0],
                text_chunks=segments,
                output_path=artifact_path("too-many.wav"),
                model_name="baseline",
            )
        )


def test_synthesize_rejects_excessive_audio_size(tmp_path: Path) -> None:
    oversized_audio = np.zeros(MAX_AUDIO_SAMPLES + 1, dtype=np.float32)
    model = FakeModel([SimpleNamespace(audio=oversized_audio, sample_rate=24_000)])
    client = TTSClient(
        model_name="baseline",
        model_loader=lambda _: model,
        audio_writer=write_fake_wav,
    )

    with pytest.raises(RuntimeError, match="configured safety limit"):
        client.synthesize(
            SynthesisRequest(
                text="hello",
                output_path=artifact_path("too-large.wav"),
                model_name="baseline",
            )
        )


def test_synthesize_rejects_symlink_chunk_directory(tmp_path: Path) -> None:
    target = tmp_path / "elsewhere"
    target.mkdir()
    chunk_dir = Path("artifacts/audio/chunked.chunks")
    chunk_dir.parent.mkdir(parents=True, exist_ok=True)
    chunk_dir.symlink_to(target, target_is_directory=True)
    model = FakeModel([SimpleNamespace(audio=[0.1, 0.2], sample_rate=24_000)])
    client = TTSClient(
        model_name="baseline",
        model_loader=lambda _: model,
        audio_writer=write_fake_wav,
    )

    with pytest.raises(ValueError, match="must not be a symlink"):
        client.synthesize(
            SynthesisRequest(
                text="first\n\nsecond",
                text_chunks=("first", "second"),
                output_path=artifact_path("chunked.wav"),
                model_name="baseline",
            )
        )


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
