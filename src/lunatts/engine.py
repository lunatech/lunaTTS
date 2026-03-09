from __future__ import annotations

import importlib.util
import inspect
import logging
import re
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from lunatts.io import prepare_output_path, validate_text, write_wav
from lunatts.types import (
    DEFAULT_SAMPLE_RATE,
    MAX_AUDIO_SAMPLES,
    MAX_TEXT_SEGMENTS,
    AudioWriter,
    ModelLoader,
    SynthesisRequest,
    SynthesisResult,
)

logger = logging.getLogger(__name__)
MIN_WAV_SIZE_BYTES = 1_024
MIN_PROMPT_TOKEN_BUDGET = 75
MAX_PROMPT_TOKEN_BUDGET = 250
TOKEN_AWARE_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n+")
TOKEN_AWARE_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])(?:\s+|\n+)(?=[A-Z0-9\"'(\[])")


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
        segments = _resolve_segments_for_model(model, segments)
        if len(segments) > MAX_TEXT_SEGMENTS:
            msg = f"input expands to too many segments ({len(segments)} > {MAX_TEXT_SEGMENTS})"
            raise ValueError(msg)
        audio_segments: list[Any] = []
        total_audio_samples = 0
        sample_rate: int | None = None
        chunk_paths = _chunk_output_paths(output_path, len(segments))

        for index, segment in enumerate(segments, start=1):
            segment_text = validate_text(segment)
            logger.info("Synthesizing chunk %d/%d", index, len(segments))
            logger.debug("Chunk %d/%d text: %r", index, len(segments), segment_text)
            generate_kwargs = _build_generate_kwargs(model, request, segment_text)
            _log_generate_kwargs(
                model,
                chunk_index=index,
                chunk_count=len(segments),
                text=segment_text,
                generate_kwargs=generate_kwargs,
            )
            audio_segment, current_rate, piece_count = _consume_generation(
                model.generate(**generate_kwargs),
                model=model,
            )
            logger.info(
                "Model returned %d audio piece(s) for chunk %d/%d",
                piece_count,
                index,
                len(segments),
            )
            audio_segments.append(audio_segment)
            total_audio_samples += _audio_sample_count(audio_segment)
            if total_audio_samples > MAX_AUDIO_SAMPLES:
                msg = (
                    "generated audio exceeds the configured safety limit "
                    f"({MAX_AUDIO_SAMPLES} samples)"
                )
                raise RuntimeError(msg)
            if sample_rate is None:
                sample_rate = current_rate
            elif current_rate != sample_rate:
                msg = "TTS generation returned inconsistent sample rates across chunks"
                raise RuntimeError(msg)
            if chunk_paths is not None:
                chunk_path = chunk_paths[index - 1]
                self._audio_writer(chunk_path, audio_segments[-1], current_rate)
                _validate_wav_size(chunk_path, min_bytes=MIN_WAV_SIZE_BYTES)
                logger.info("Wrote intermediate chunk WAV: %s", chunk_path)

        audio = _concatenate_audio(audio_segments)
        resolved_sample_rate = sample_rate or DEFAULT_SAMPLE_RATE
        self._audio_writer(output_path, audio, resolved_sample_rate)
        _validate_wav_size(output_path, min_bytes=MIN_WAV_SIZE_BYTES)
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


def _build_generate_kwargs(model: Any, request: SynthesisRequest, text: str) -> dict[str, Any]:
    generate = model.generate
    signature = inspect.signature(generate)
    accepts_var_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    model_type = getattr(getattr(model, "config", None), "tts_model_type", None)

    kwargs: dict[str, Any] = {}
    candidates = {
        "text": text,
        "voice": request.voice if model_type != "voice_design" else None,
        "instruct": request.instruct,
        "speed": request.speed,
        "lang_code": request.lang_code,
        "temperature": request.temperature,
        "top_p": request.top_p,
        "top_k": request.top_k,
        "max_tokens": request.max_tokens,
        "repetition_penalty": request.repetition_penalty,
    }

    for key, value in candidates.items():
        if value is None:
            continue
        if accepts_var_kwargs or key in signature.parameters:
            kwargs[key] = value

    return kwargs


def _resolve_segments_for_model(model: Any, segments: tuple[str, ...]) -> tuple[str, ...]:
    tokenizer = getattr(model, "tokenizer", None)
    if tokenizer is None:
        return segments
    prompt_token_budget = _resolve_prompt_token_budget(model)

    resolved: list[str] = []
    for segment in segments:
        resolved.extend(
            _split_segment_by_token_budget(
                segment,
                tokenizer=tokenizer,
                max_tokens=prompt_token_budget,
            )
        )

    if len(resolved) != len(segments):
        logger.info(
            "Rechunked tokenized input from %d to %d segments using a %d-token prompt budget",
            len(segments),
            len(resolved),
            prompt_token_budget,
        )

    return tuple(resolved)


def _split_segment_by_token_budget(text: str, *, tokenizer: Any, max_tokens: int) -> list[str]:
    if _count_tokens(tokenizer, text) <= max_tokens:
        return [text]

    paragraphs = [
        part.strip() for part in TOKEN_AWARE_PARAGRAPH_SPLIT_RE.split(text) if part.strip()
    ]
    blocks = paragraphs or [text]
    packed = _pack_blocks_by_token_budget(
        blocks,
        tokenizer=tokenizer,
        max_tokens=max_tokens,
        joiner="\n\n",
    )

    if all(_count_tokens(tokenizer, block) <= max_tokens for block in packed):
        return packed

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    packed = _pack_blocks_by_token_budget(
        lines or [text],
        tokenizer=tokenizer,
        max_tokens=max_tokens,
        joiner="\n",
    )
    if all(_count_tokens(tokenizer, block) <= max_tokens for block in packed):
        return packed

    words = text.split()
    chunks: list[str] = []
    current: list[str] = []
    for word in words:
        candidate = " ".join([*current, word]).strip()
        if current and _count_tokens(tokenizer, candidate) > max_tokens:
            chunks.append(" ".join(current))
            current = [word]
            continue
        current.append(word)

    if current:
        chunks.append(" ".join(current))

    return chunks or [text]


def _pack_blocks_by_token_budget(
    blocks: list[str],
    *,
    tokenizer: Any,
    max_tokens: int,
    joiner: str,
) -> list[str]:
    packed: list[str] = []
    current: list[str] = []

    for block in blocks:
        sub_blocks = _split_oversized_block_by_sentence(
            block,
            tokenizer=tokenizer,
            max_tokens=max_tokens,
        )
        for sub_block in sub_blocks:
            candidate = joiner.join([*current, sub_block]).strip() if current else sub_block
            if current and _count_tokens(tokenizer, candidate) > max_tokens:
                packed.append(joiner.join(current))
                current = [sub_block]
                continue
            current = [*current, sub_block]

    if current:
        packed.append(joiner.join(current))

    return packed


def _split_oversized_block_by_sentence(block: str, *, tokenizer: Any, max_tokens: int) -> list[str]:
    if _count_tokens(tokenizer, block) <= max_tokens:
        return [block]

    sentences = [
        part.strip() for part in TOKEN_AWARE_SENTENCE_SPLIT_RE.split(block) if part.strip()
    ]
    if len(sentences) > 1:
        return _pack_blocks_by_token_budget(
            sentences,
            tokenizer=tokenizer,
            max_tokens=max_tokens,
            joiner=" ",
        )

    return [block]


def _count_tokens(tokenizer: Any, text: str) -> int:
    return len(tokenizer.encode(text))


def _log_generate_kwargs(
    model: Any,
    *,
    chunk_index: int,
    chunk_count: int,
    text: str,
    generate_kwargs: dict[str, Any],
) -> None:
    if not logger.isEnabledFor(logging.DEBUG):
        return

    tokenizer = getattr(model, "tokenizer", None)
    prompt_token_count = _count_tokens(tokenizer, text) if tokenizer is not None else None
    debug_kwargs = dict(generate_kwargs)
    if "text" in debug_kwargs:
        debug_kwargs["text"] = f"<{len(text)} chars>"

    logger.debug(
        "Chunk %d/%d generation kwargs=%s prompt_tokens=%s",
        chunk_index,
        chunk_count,
        debug_kwargs,
        prompt_token_count if prompt_token_count is not None else "unknown",
    )


def _resolve_prompt_token_budget(model: Any) -> int:
    advertised_limit = _find_advertised_token_limit(model)
    if advertised_limit is None:
        return MAX_PROMPT_TOKEN_BUDGET

    dynamic_budget = advertised_limit // 16
    return min(MAX_PROMPT_TOKEN_BUDGET, max(MIN_PROMPT_TOKEN_BUDGET, dynamic_budget))


def _find_advertised_token_limit(model: Any) -> int | None:
    tokenizer = getattr(model, "tokenizer", None)
    tokenizer_limit = getattr(tokenizer, "model_max_length", None)
    if isinstance(tokenizer_limit, int) and 0 < tokenizer_limit < 1_000_000:
        return tokenizer_limit

    for value in _iter_token_limit_candidates(getattr(model, "config", None)):
        if isinstance(value, int) and value > 0:
            return value

    return None


def _iter_token_limit_candidates(config: Any) -> Iterable[int | None]:
    if config is None:
        return

    yield getattr(config, "max_position_embeddings", None)
    yield getattr(config, "model_max_length", None)
    yield getattr(config, "max_length", None)
    yield getattr(config, "n_positions", None)

    nested = getattr(config, "talker_config", None)
    if nested is not None:
        yield getattr(nested, "max_position_embeddings", None)
        yield getattr(nested, "model_max_length", None)
        yield getattr(nested, "max_length", None)
        yield getattr(nested, "n_positions", None)


def _extract_audio(chunks: Iterable[Any]) -> Any:
    latest_audio: Any | None = None
    for chunk in chunks:
        audio = getattr(chunk, "audio", None)
        if audio is not None:
            latest_audio = audio

    if latest_audio is None:
        msg = "TTS generation returned no audio"
        raise RuntimeError(msg)

    return latest_audio


def _consume_generation(chunks: Iterable[Any], *, model: Any) -> tuple[Any, int, int]:
    piece_count = 0
    latest_audio: Any | None = None
    latest_sample_rate: int | None = None

    for piece_count, chunk in enumerate(chunks, start=1):
        audio = getattr(chunk, "audio", None)
        if audio is not None:
            latest_audio = audio
        chunk_rate = getattr(chunk, "sample_rate", None)
        if isinstance(chunk_rate, int) and chunk_rate > 0:
            latest_sample_rate = chunk_rate

    if latest_audio is None:
        msg = "TTS generation returned no audio"
        raise RuntimeError(msg)

    return latest_audio, latest_sample_rate or _resolve_sample_rate([], model), piece_count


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


def _audio_sample_count(audio: Any) -> int:
    return int(np.asarray(audio).size)


def _validate_wav_size(output_path: Path, *, min_bytes: int) -> None:
    try:
        size_bytes = output_path.stat().st_size
    except FileNotFoundError as exc:
        raise RuntimeError(f"WAV file was not written: {output_path}") from exc

    logger.info("WAV size for %s: %d bytes", output_path, size_bytes)
    if size_bytes < min_bytes:
        raise RuntimeError(
            "WAV file is suspiciously small: "
            f"{output_path} ({size_bytes} bytes, expected at least {min_bytes})"
        )


def _chunk_output_paths(output_path: Path, chunk_count: int) -> list[Path] | None:
    if chunk_count <= 1:
        return None

    chunk_dir = output_path.parent / f"{output_path.stem}.chunks"
    if chunk_dir.exists() and not chunk_dir.is_dir():
        raise FileExistsError(f"refusing to reuse existing chunk artifact path: {chunk_dir}")
    if chunk_dir.is_symlink():
        raise ValueError(f"chunk artifact directory must not be a symlink: {chunk_dir}")
    chunk_dir.mkdir(parents=True, exist_ok=True)
    return [chunk_dir / f"chunk-{index:03d}.wav" for index in range(1, chunk_count + 1)]
