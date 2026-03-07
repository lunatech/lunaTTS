"""lunaTTS package."""

from lunatts.engine import TTSClient
from lunatts.types import (
    DEFAULT_CHUNK_LINE_THRESHOLD,
    DEFAULT_LANG_CODE,
    DEFAULT_MODEL_NAME,
    DEFAULT_OUTPUT_PATH,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_SPEED,
    DEFAULT_VOICE,
    SynthesisRequest,
    SynthesisResult,
)

__all__ = [
    "DEFAULT_CHUNK_LINE_THRESHOLD",
    "DEFAULT_LANG_CODE",
    "DEFAULT_MODEL_NAME",
    "DEFAULT_OUTPUT_PATH",
    "DEFAULT_SAMPLE_RATE",
    "DEFAULT_SPEED",
    "DEFAULT_VOICE",
    "SynthesisRequest",
    "SynthesisResult",
    "TTSClient",
]
