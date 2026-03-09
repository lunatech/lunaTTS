from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_MODEL_NAME = "mlx-community/Kokoro-82M-bf16"
DEFAULT_VOICE = "af_heart"
DEFAULT_LANG_CODE = "a"
DEFAULT_SPEED = 1.0
DEFAULT_SAMPLE_RATE = 24_000
DEFAULT_OUTPUT_PATH = Path("artifacts/audio/output.wav")
DEFAULT_ARTIFACTS_DIR = Path("artifacts/audio")
DEFAULT_CHUNK_LINE_THRESHOLD = 80
MAX_INPUT_BYTES = 1_000_000
MAX_INPUT_CHARS = 100_000
MAX_TEXT_SEGMENTS = 128
MAX_AUDIO_SAMPLES = DEFAULT_SAMPLE_RATE * 60 * 15

AudioWriter = Callable[[Path, Any, int], None]
ModelLoader = Callable[[str], Any]


@dataclass(slots=True)
class SynthesisRequest:
    text: str
    text_chunks: tuple[str, ...] | None = None
    output_path: Path = DEFAULT_OUTPUT_PATH
    voice: str = DEFAULT_VOICE
    instruct: str | None = None
    speed: float = DEFAULT_SPEED
    lang_code: str = DEFAULT_LANG_CODE
    model_name: str = DEFAULT_MODEL_NAME
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    max_tokens: int | None = None
    repetition_penalty: float | None = None


@dataclass(slots=True)
class SynthesisResult:
    output_path: Path
    sample_rate: int
    model_name: str
