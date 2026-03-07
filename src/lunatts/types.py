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
DEFAULT_CHUNK_LINE_THRESHOLD = 80

AudioWriter = Callable[[Path, Any, int], None]
ModelLoader = Callable[[str], Any]


@dataclass(slots=True)
class SynthesisRequest:
    text: str
    text_chunks: tuple[str, ...] | None = None
    output_path: Path = DEFAULT_OUTPUT_PATH
    voice: str = DEFAULT_VOICE
    speed: float = DEFAULT_SPEED
    lang_code: str = DEFAULT_LANG_CODE
    model_name: str = DEFAULT_MODEL_NAME


@dataclass(slots=True)
class SynthesisResult:
    output_path: Path
    sample_rate: int
    model_name: str
