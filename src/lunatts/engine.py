from __future__ import annotations

import importlib.util
import logging
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from lunatts.io import prepare_output_path, validate_text, write_wav
from lunatts.types import (
    DEFAULT_SAMPLE_RATE,
    AudioWriter,
    ModelLoader,
    SynthesisRequest,
    SynthesisResult,
)

logger = logging.getLogger(__name__)


def _load_model(model_name: str) -> Any:
    _ensure_pip_available()

    from mlx_audio.tts.utils import load_model

    return load_model(model_name)


class TTSClient:
    def __init__(
        self,
        model_name: str,
        *,
        model_loader: ModelLoader | None = None,
        audio_writer: AudioWriter = write_wav,
    ) -> None:
        self.model_name = model_name
        self._model_loader = model_loader or _load_model
        self._audio_writer = audio_writer
        self._model: Any | None = None

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        text = validate_text(request.text)
        segments = request.text_chunks or (text,)
        output_path = prepare_output_path(request.output_path)
        logger.info(
            "Starting synthesis for %s with %d segment(s)",
            output_path,
            len(segments),
        )
        model = self._get_model(request.model_name)
        audio_segments: list[Any] = []
        sample_rate: int | None = None
        chunk_paths = _chunk_output_paths(output_path, len(segments))

        for index, segment in enumerate(segments, start=1):
            logger.info("Synthesizing chunk %d/%d", index, len(segments))
            chunks = list(
                model.generate(
                    text=validate_text(segment),
                    voice=request.voice,
                    speed=request.speed,
                    lang_code=request.lang_code,
                )
            )
            audio_segments.append(_extract_audio(chunks))
            current_rate = _resolve_sample_rate(chunks, model)
            if sample_rate is None:
                sample_rate = current_rate
            elif current_rate != sample_rate:
                msg = "TTS generation returned inconsistent sample rates across chunks"
                raise RuntimeError(msg)
            if chunk_paths is not None:
                chunk_path = chunk_paths[index - 1]
                self._audio_writer(chunk_path, audio_segments[-1], current_rate)
                logger.info("Wrote intermediate chunk WAV: %s", chunk_path)

        audio = _concatenate_audio(audio_segments)
        resolved_sample_rate = sample_rate or DEFAULT_SAMPLE_RATE
        self._audio_writer(output_path, audio, resolved_sample_rate)
        logger.info("Wrote final WAV: %s", output_path)
        return SynthesisResult(
            output_path=output_path,
            sample_rate=resolved_sample_rate,
            model_name=request.model_name,
        )

    def _get_model(self, requested_model_name: str) -> Any:
        if self._model is None or requested_model_name != self.model_name:
            self.model_name = requested_model_name
            self._model = self._model_loader(requested_model_name)
        return self._model


def _ensure_pip_available() -> None:
    if importlib.util.find_spec("pip") is not None:
        return

    result = subprocess.run(
        [sys.executable, "-m", "ensurepip", "--upgrade"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        stderr = result.stderr.strip() or result.stdout.strip() or "ensurepip failed"
        raise RuntimeError(f"Unable to bootstrap pip for mlx-audio runtime setup: {stderr}")
    logger.info("Bootstrapped pip with ensurepip for mlx-audio runtime setup")


def _extract_audio(chunks: Iterable[Any]) -> Any:
    final_chunk: Any | None = None
    for chunk in chunks:
        final_chunk = chunk

    if final_chunk is None or getattr(final_chunk, "audio", None) is None:
        msg = "TTS generation returned no audio"
        raise RuntimeError(msg)

    return final_chunk.audio


def _resolve_sample_rate(chunks: list[Any], model: Any) -> int:
    if chunks:
        chunk_rate = getattr(chunks[-1], "sample_rate", None)
        if isinstance(chunk_rate, int) and chunk_rate > 0:
            return chunk_rate

    model_rate = getattr(model, "sample_rate", None)
    if isinstance(model_rate, int) and model_rate > 0:
        return model_rate

    return DEFAULT_SAMPLE_RATE


def _concatenate_audio(audio_segments: list[Any]) -> Any:
    if not audio_segments:
        msg = "TTS generation returned no audio"
        raise RuntimeError(msg)

    if len(audio_segments) == 1:
        return audio_segments[0]

    return np.concatenate([np.asarray(segment) for segment in audio_segments])


def _chunk_output_paths(output_path: Path, chunk_count: int) -> list[Path] | None:
    if chunk_count <= 1:
        return None

    chunk_dir = output_path.parent / f"{output_path.stem}.chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    return [chunk_dir / f"chunk-{index:03d}.wav" for index in range(1, chunk_count + 1)]
