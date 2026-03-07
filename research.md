# Research: Python TTS on a MacBook Air M3

Date: March 7, 2026

## Goal

Build a local text-to-speech system in Python on this machine:

- MacBook Air (`Mac15,12`)
- Apple M3, 8 CPU cores
- 16 GB unified memory
- 500 GB SSD
- Metal 4 available

Preferred direction:

1. Use Apple Foundation Models if that can realistically produce TTS.
2. Otherwise use the `mlx-audio` approach on Apple Silicon.

## Bottom line

The best current path for a Python TTS project on this machine is `mlx-audio`, not Apple Foundation Models.

Why:

- Apple’s public Foundation Models materials describe it as access to Apple’s on-device large language model.
- Apple’s examples and code-along flow are Swift/Xcode-based, not Python-first.
- Apple’s public materials describe Foundation Models for text generation, summarization, extraction, structured output, streaming, and tool calling, not as a speech-synthesis API.
- Apple’s own audio docs point developers to `AVSpeechSynthesizer` when the task is speech synthesis.

Conclusion:

- "Foundation Models only" is not currently a practical pure-Python TTS route.
- If you want a Python-native TTS stack on Apple Silicon, `mlx-audio` is the right starting point.

## What Apple officially supports

### 1. Foundation Models

As of March 7, 2026, Apple publicly presents Foundation Models as:

- an on-device large language model behind Apple Intelligence
- exposed through a Swift API
- intended for text-centric tasks such as summarization, extraction, classification, structured generation, and tool calling

Important constraint:

- I did not find Apple documentation describing Foundation Models as a text-to-speech engine.
- I also did not find an Apple-provided Python SDK for it.

Inference from the official docs:

- You could use Foundation Models to help generate or rewrite text before speech.
- You would still need a separate speech synthesis layer to produce audio.

### 2. Apple speech synthesis

Apple’s public audio guidance points to `AVSpeechSynthesizer` for turning text into speech.

That means the Apple-native routes are:

- Swift app using `AVSpeechSynthesizer`
- Python calling a small Swift helper or macOS system tooling

This is viable, but it is not "TTS with Foundation Models". It is standard Apple speech synthesis.

## Practical options

| Option | Pure Python | Uses Apple Foundation Models | Produces speech | Recommendation |
| --- | --- | --- | --- | --- |
| Foundation Models only | No practical public Python route | Yes | No direct Apple TTS path found | No |
| Foundation Models + Swift bridge + Apple speech APIs | Not pure Python | Partly | Yes | Only if you specifically need Apple Intelligence for text prep |
| `mlx-audio` on MLX | Yes | No | Yes | Recommended |

## Why `mlx-audio` fits this machine

`mlx-audio` is explicitly built for Apple Silicon and exposes a Python API.

What its current public README says:

- supports TTS, STT, and STS
- supports Apple Silicon Macs including M1/M2/M3/M4
- requires Python 3.10+
- uses Apple’s MLX framework underneath
- has a Python API, CLI, and an OpenAI-compatible REST API

For your hardware, my recommendation is:

- start with `mlx-community/Kokoro-82M-bf16`
- consider `Qwen3-TTS-12Hz-0.6B-Base-bf16` after the baseline works
- avoid beginning with the larger 1.7B voice-design model on a 16 GB fanless Air unless you specifically need it

The last point is an inference based on your 16 GB unified-memory budget and the thermal limits of a MacBook Air.

## Recommended build plan

### Phase 1: get a known-good local baseline

Use `mlx-audio` with Kokoro first.

Why Kokoro first:

- small enough to be comfortable on this machine
- fast baseline
- multilingual
- simple voice preset interface

### Phase 2: wrap it in a Python module

Build a small module with:

- `synthesize(text, voice, speed, model_name) -> wav_path`
- a cache directory for downloaded models
- a fixed output directory like `artifacts/audio/`

### Phase 3: add a stable API boundary

Choose one:

- keep it as a local Python library
- add a FastAPI wrapper
- or use `mlx-audio`'s OpenAI-compatible server if you want API compatibility quickly

### Phase 4: only then test more advanced models

After the baseline works, compare:

- Kokoro for fast narration
- Qwen3-TTS for richer voice control
- CSM only if voice cloning is required

## Python implementation sketch

### Environment setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install mlx mlx-audio soundfile numpy
```

Optional:

```bash
brew install ffmpeg
```

Notes:

- `ffmpeg` is only needed for MP3/FLAC output according to the `mlx-audio` README.
- WAV works without it.

### First pass: verify the CLI path

Before writing your own code, this is the fastest smoke test:

```bash
mlx_audio.tts.generate \
  --model mlx-community/Kokoro-82M-bf16 \
  --text "Hello from the M3 MacBook Air." \
  --voice af_heart \
  --lang_code a \
  --output_path ./artifacts/audio
```

Why this first:

- it validates model download, MLX execution, and output generation
- it avoids guessing library internals too early

### Minimal Python direction

The public README shows this pattern:

```python
from mlx_audio.tts.utils import load_model

model = load_model("mlx-community/Kokoro-82M-bf16")

for result in model.generate(
    text="Hello from MLX-Audio!",
    voice="af_heart",
    speed=1.0,
    lang_code="a",
):
    audio = result.audio
```

A practical project wrapper would look roughly like this:

```python
from pathlib import Path

import numpy as np
import soundfile as sf
from mlx_audio.tts.utils import load_model


class LocalTTS:
    def __init__(self, model_name: str = "mlx-community/Kokoro-82M-bf16"):
        self.model_name = model_name
        self.model = load_model(model_name)

    def synthesize(
        self,
        text: str,
        output_path: str,
        voice: str = "af_heart",
        speed: float = 1.0,
        lang_code: str = "a",
    ) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        chunks = list(
            self.model.generate(
                text=text,
                voice=voice,
                speed=speed,
                lang_code=lang_code,
            )
        )
        if not chunks:
            raise RuntimeError("TTS generation returned no audio")

        # The README confirms result.audio is an MLX array.
        # Confirm the exact sample-rate accessor against the installed version.
        audio = np.array(chunks[-1].audio)
        sample_rate = 24000  # verify from model/library metadata before production use

        sf.write(out, audio, sample_rate)
        return out
```

Notes on the sample above:

- the `24000` value should be treated as a placeholder until verified against the installed model/library metadata
- the main point is the structure: load once, generate, convert the MLX array, write WAV
- for the first implementation, the CLI may be more stable than assuming internals

### Better production shape

If I were coding this next, I would build:

1. `src/lunatts/engine.py`
2. `src/lunatts/cli.py`
3. `artifacts/audio/`
4. a small benchmark script

Suggested responsibilities:

- `engine.py`: model loading, generation, output writing
- `cli.py`: text input, voice selection, output path, model choice
- benchmark script: latency, peak memory, output duration

## If you still want Apple Foundation Models involved

This is the only version that makes architectural sense:

1. Python sends input text to a tiny Swift helper.
2. The Swift helper uses Foundation Models to rewrite, summarize, or style the text.
3. The helper returns plain text back to Python.
4. Python synthesizes speech with `mlx-audio`.

That gives you:

- Apple on-device language assistance
- Python-native audio generation

But it is still not Apple Foundation Models doing the speech synthesis itself.

## Recommendation

Start with this exact order:

1. `mlx-audio` CLI + Kokoro
2. small Python wrapper around the same model
3. output WAV only
4. benchmark on your M3 Air
5. only then evaluate Qwen3-TTS or voice cloning

That is the shortest path to a working local TTS system in Python on this hardware.

## Sources

- Apple WWDC25: Meet the Foundation Models framework  
  https://developer.apple.com/videos/play/wwdc2025/286/
- Apple Foundation Models code-along  
  https://developer.apple.com/events/resources/code-along-205/
- Apple machine learning resources  
  https://developer.apple.com/machine-learning/resources/
- Apple macOS 26: What’s new  
  https://developer.apple.com/macos/whats-new/
- Apple audio and music overview  
  https://developer.apple.com/documentation/technologyoverviews/audio-and-music
- Apple `AVSpeechSynthesizer` documentation  
  https://developer.apple.com/documentation/avfaudio/avspeechsynthesizer
- Apple `SystemLanguageModel` documentation  
  https://developer.apple.com/documentation/foundationmodels/systemlanguagemodel
- Apple Foundation Models adapter training toolkit  
  https://developer.apple.com/jp/apple-intelligence/foundation-models-adapter/
- MLX repository  
  https://github.com/ml-explore/mlx
- `mlx-audio` repository  
  https://github.com/Blaizzy/mlx-audio

## What I would do next

If the next step is implementation, I would build a minimal local CLI around `mlx-audio` first, then add a Python module API after the baseline works.
