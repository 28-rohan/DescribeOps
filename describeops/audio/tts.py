"""Kokoro TTS wrapper — synthesis and duration measurement.

Per plan §1: duration estimation must synthesize and measure, never
estimate from character counts. S8 (drafts) and S9 (solve) call
`measure_duration()` in their inner loop to size candidate descriptions
against gap windows; S10 (tts render) calls `synthesize_to_file()` to
render the final AD track.

Requires the Kokoro-82M ONNX model files (not checked into the repo —
~90MB/~27MB binaries). Download once into `.cache/kokoro/` (or point
`model_path`/`voices_path` elsewhere)::

    curl -L -o .cache/kokoro/kokoro-v1.0.int8.onnx \\
        https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx
    curl -L -o .cache/kokoro/voices-v1.0.bin \\
        https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin

No JSON schema here — this is a synthesis utility, not a pipeline stage.
"""

from __future__ import annotations

import wave
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

_DEFAULT_MODEL_PATH = Path(".cache/kokoro/kokoro-v1.0.int8.onnx")
_DEFAULT_VOICES_PATH = Path(".cache/kokoro/voices-v1.0.bin")
_DEFAULT_VOICE = "af_heart"

# Keyed by (model_path, voices_path) so a ~90MB ONNX model loads once per
# process rather than once per synthesize/measure call -- S8 and S9 call
# measure_duration() once per draft (S9 potentially several times per
# repair attempt), and reloading the model each time dominates runtime.
_KOKORO_CACHE: dict[tuple[str, str], Any] = {}


class TTSError(RuntimeError):
    """Raised when Kokoro model files are missing or synthesis fails."""


def _load_kokoro(model_path: Path, voices_path: Path) -> Any:
    cache_key = (str(model_path), str(voices_path))
    if cache_key not in _KOKORO_CACHE:
        if not model_path.is_file() or not voices_path.is_file():
            raise TTSError(
                f"Kokoro model files not found at {model_path} / {voices_path}; "
                "see describeops/audio/tts.py module docstring for download commands"
            )
        from kokoro_onnx import Kokoro

        from describeops.llm.vision import shared_model

        if shared_model() and not os.getenv("ONNX_PROVIDER") and hasattr(Kokoro, "from_session"):
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = min(os.cpu_count() or 1, 4)
            opts.inter_op_num_threads = 1
            session = ort.InferenceSession(str(model_path), sess_options=opts,
                                           providers=["CPUExecutionProvider"])
            _KOKORO_CACHE[cache_key] = Kokoro.from_session(session, str(voices_path))
        else:
            _KOKORO_CACHE[cache_key] = Kokoro(str(model_path), str(voices_path))
    return _KOKORO_CACHE[cache_key]


# Keep measured PCM on the host through export. A long silent reel can have
# more than 32 consecutive lines, causing a full second synthesis pass if
# the first line evicts the next one during sequential playback.
@lru_cache(maxsize=96)
def _synthesize_samples(
    text: str,
    voice: str,
    speed: float,
    model_path: Path,
    voices_path: Path,
) -> tuple[np.ndarray, int]:
    from describeops import checkpoints as cp
    import io
    import zipfile

    key = cp.key("speech-v1", text, voice, speed, cp.stamp(model_path), cp.stamp(voices_path))
    if key and key.is_file():
        try:
            with np.load(key, allow_pickle=False) as data:
                samples, rate = data["samples"], int(data["rate"])
                if rate > 0 and samples.ndim == 1 and samples.size and np.isfinite(samples).all():
                    return samples, rate
        except (ValueError, KeyError, EOFError, zipfile.BadZipFile):
            pass
    kokoro = _load_kokoro(model_path, voices_path)
    samples, sample_rate = kokoro.create(text, voice=voice, speed=speed, lang="en-us")
    if key:
        buffer = io.BytesIO()
        np.savez(buffer, samples=samples, rate=sample_rate)
        cp.write(key, buffer.getvalue())
    return samples, sample_rate


def measure_duration(
    text: str,
    voice: str = _DEFAULT_VOICE,
    speed: float = 1.0,
    model_path: str | Path = _DEFAULT_MODEL_PATH,
    voices_path: str | Path = _DEFAULT_VOICES_PATH,
) -> float:
    """Synthesize `text` in memory and return its spoken duration in seconds.

    No file is written — this is the cheap, repeated call the solver's
    inner loop makes to check whether a draft fits a candidate gap.
    """
    samples, sample_rate = _synthesize_samples(
        text, voice, speed, Path(model_path), Path(voices_path)
    )
    return len(samples) / sample_rate


def synthesize_to_file(
    text: str,
    output_path: str | Path,
    voice: str = _DEFAULT_VOICE,
    speed: float = 1.0,
    model_path: str | Path = _DEFAULT_MODEL_PATH,
    voices_path: str | Path = _DEFAULT_VOICES_PATH,
) -> float:
    """Synthesize `text` and write it to `output_path` as 16-bit PCM WAV.

    Returns the spoken duration in seconds (also derivable from the WAV
    header, but returned directly for callers that just need the number).
    """
    samples, sample_rate = _synthesize_samples(
        text, voice, speed, Path(model_path), Path(voices_path)
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pcm16 = np.clip(samples, -1.0, 1.0)
    pcm16 = (pcm16 * 32767.0).astype(np.int16)

    with wave.open(str(output_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm16.tobytes())

    return len(samples) / sample_rate
