from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Sequence

from lunatts.engine import TTSClient
from lunatts.io import read_input_text
from lunatts.types import (
    DEFAULT_CHUNK_LINE_THRESHOLD,
    DEFAULT_LANG_CODE,
    DEFAULT_MODEL_NAME,
    DEFAULT_OUTPUT_PATH,
    DEFAULT_SPEED,
    DEFAULT_VOICE,
    SynthesisRequest,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate speech locally with mlx-audio.")
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--text", help="Text to synthesize.")
    source_group.add_argument(
        "--input-file",
        type=Path,
        help=(
            "Read text from a local file. Markdown files are cleaned and keep "
            "bold text as a best-effort emphasis hint."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output WAV path.",
    )
    parser.add_argument(
        "--voice",
        default=DEFAULT_VOICE,
        help="Voice name or preset for models that use speaker selection.",
    )
    parser.add_argument(
        "--instruct",
        help="Natural-language voice/style instruction for models such as Qwen VoiceDesign.",
    )
    parser.add_argument("--speed", type=float, default=DEFAULT_SPEED, help="Playback speed.")
    parser.add_argument("--lang-code", default=DEFAULT_LANG_CODE, help="Language code.")
    parser.add_argument("--temperature", type=float, help="Sampling temperature.")
    parser.add_argument("--top-p", "--top_p", dest="top_p", type=float, help="Top-p sampling.")
    parser.add_argument("--top-k", "--top_k", dest="top_k", type=int, help="Top-k sampling.")
    parser.add_argument(
        "--max-tokens",
        "--max_tokens",
        dest="max_tokens",
        type=int,
        help="Maximum number of generation tokens.",
    )
    parser.add_argument(
        "--repetition-penalty",
        "--repetition_penalty",
        dest="repetition_penalty",
        type=float,
        help="Penalty applied to repeated tokens.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )
    parser.add_argument(
        "--chunk-line-threshold",
        type=int,
        default=DEFAULT_CHUNK_LINE_THRESHOLD,
        help="Chunk long file input by paragraphs after this many lines.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME, help="Model name.")
    return parser


def main(argv: Sequence[str] | None = None, *, engine: TTSClient | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        if args.text is not None:
            text = args.text
            text_chunks = None
        else:
            text, text_chunks = read_input_text(
                args.input_file,
                chunk_line_threshold=args.chunk_line_threshold,
            )
        client = engine or TTSClient(model_name=args.model)
        request = SynthesisRequest(
            text=text,
            text_chunks=text_chunks,
            output_path=args.output,
            voice=args.voice,
            instruct=args.instruct,
            speed=args.speed,
            lang_code=args.lang_code,
            model_name=args.model,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            max_tokens=args.max_tokens,
            repetition_penalty=args.repetition_penalty,
        )
        result = client.synthesize(request)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(result.output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
