"""S3 — asr.

Reads S1's `media.json` for the extracted audio track, transcribes it with
WhisperX (word-level forced alignment on top of Whisper's segment
transcription), and writes `transcript.json` plus a `captions.srt` into the
run directory.

Input: `run_dir/media.json`, as written by `s01_ingest.run`. The video must
have an audio track (`media["has_audio"]` is true).

Output JSON (`transcript.json`), all timestamps float seconds from video
start::

    {
        "video_id": str,
        "source_path": str,
        "audio_path": str,
        "language": str,
        "model": str,               # WhisperX model name used
        "segments": [
            {
                "start": float,
                "end": float,
                "text": str,
                "words": [
                    {"word": str, "start": float, "end": float, "score": float | null}
                ]
            }
        ],
        "words": [                  # flattened across all segments, in order
            {"word": str, "start": float, "end": float, "score": float | null}
        ],
        "captions_path": str
    }

WhisperX occasionally leaves a word unaligned (no start/end in its output,
e.g. for stray punctuation or numerals); those words are dropped rather
than emitted with fabricated timestamps, since every timestamp in this
pipeline must be a real float second.

Re-running `run()` overwrites transcript.json and captions.srt in place —
this stage is idempotent and safe to re-run via `describeops run
--from-stage 3`.
"""

from __future__ import annotations

import json
import gc
import os
import warnings
from pathlib import Path
from typing import Any

from describeops.stages._audio import load_pcm16_mono


class ASRError(RuntimeError):
    """Raised when transcription can't proceed (e.g. no audio track)."""


def _format_srt_timestamp(seconds: float) -> str:
    millis_total = round(seconds * 1000)
    hours, millis_total = divmod(millis_total, 3_600_000)
    minutes, millis_total = divmod(millis_total, 60_000)
    secs, millis = divmod(millis_total, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _write_srt(segments: list[dict[str, Any]], srt_path: Path) -> None:
    lines = []
    for i, segment in enumerate(segments, start=1):
        lines.append(str(i))
        start_ts = _format_srt_timestamp(segment["start"])
        end_ts = _format_srt_timestamp(segment["end"])
        lines.append(f"{start_ts} --> {end_ts}")
        lines.append(segment["text"].strip())
        lines.append("")
    srt_path.write_text("\n".join(lines), encoding="utf-8")


def _clean_words(raw_words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    words = []
    for w in raw_words:
        if "start" not in w or "end" not in w:
            continue
        words.append(
            {
                "word": w["word"],
                "start": float(w["start"]),
                "end": float(w["end"]),
                "score": float(w["score"]) if w.get("score") is not None else None,
            }
        )
    return words


def _gpu_speech(model_name):
    from describeops.llm.vision import shared_model

    if (not shared_model() or model_name not in {"tiny", "base", "small", "medium"}
            or os.getenv("DESCRIBEOPS_ASR_CPU") == "1"):
        return False
    import torch

    return torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 4 * 1024**3


def _transcribe(whisperx, name, audio, device, compute_type):
    model = whisperx.load_model(name, device, compute_type=compute_type)
    return model.transcribe(audio, batch_size=4)


def run(
    run_dir: str | Path,
    model_name: str = "medium",
    device: str = "auto",
    compute_type: str = "int8",
) -> dict[str, Any]:
    """Transcribe the ingested audio with WhisperX and write transcript.json.

    Args:
        run_dir: run directory containing `media.json` (from S1 ingest).
        model_name: WhisperX/Whisper model to load (e.g. "medium", "large-v3").
        device: "cpu", "cuda" or "auto" for memory-checked GPU use.
        compute_type: ctranslate2 compute type (e.g. "int8", "float16").

    Returns:
        The transcript.json dict (also written to `run_dir/transcript.json`).
    """
    run_dir = Path(run_dir)
    media_json_path = run_dir / "media.json"
    if not media_json_path.is_file():
        raise FileNotFoundError(
            f"media.json not found in {run_dir}; run S1 ingest first"
        )

    media = json.loads(media_json_path.read_text())
    if not (media["has_audio"] or media.get("synthetic_silence")) or not media["audio_path"]:
        raise ASRError(f"no audio track to transcribe for video {media['video_id']}")

    audio_path = Path(media["audio_path"])
    if not audio_path.is_file():
        raise FileNotFoundError(f"audio file not found: {audio_path}")

    # Only exact digital silence qualifies. Quiet or noisy speech still
    # goes through the usual transcription and independent VAD checks.
    samples = load_pcm16_mono(audio_path)
    digital_silence = bool(samples.size and not samples.any())
    del samples
    auto = device == "auto"
    if auto:
        device = "cpu"
    if digital_silence:
        transcription = {"language": "und", "segments": []}
    else:
        import whisperx

        audio = whisperx.load_audio(str(audio_path))
        if auto and _gpu_speech(model_name):
            import torch

            try:
                transcription = _transcribe(whisperx, model_name, audio, "cuda", "int8_float16")
                device = "cuda"
            except (RuntimeError, ValueError, OSError) as exc:
                warnings.warn(f"CUDA speech recognition failed, retrying on CPU: {exc}", stacklevel=2)
            gc.collect()
            torch.cuda.empty_cache()
            if device == "cpu":
                transcription = _transcribe(whisperx, model_name, audio, device, compute_type)
        else:
            transcription = _transcribe(whisperx, model_name, audio, device, compute_type)

    language = transcription["language"]
    aligned = {"segments": []}
    if transcription["segments"]:
        # Keep the alignment model off the GPU in auto mode so long
        # utterances cannot compete with the cached visual models.
        align_device = "cpu" if auto else device
        align_model, metadata = whisperx.load_align_model(
            language_code=language, device=align_device
        )
        aligned = whisperx.align(
            transcription["segments"], align_model, metadata, audio, align_device
        )

    segments = []
    all_words = []
    for segment in aligned["segments"]:
        words = _clean_words(segment.get("words", []))
        segments.append(
            {
                "start": float(segment["start"]),
                "end": float(segment["end"]),
                "text": segment["text"].strip(),
                "words": words,
            }
        )
        all_words.extend(words)

    captions_path = run_dir / "captions.srt"
    _write_srt(segments, captions_path)

    transcript: dict[str, Any] = {
        "video_id": media["video_id"],
        "source_path": media["source_path"],
        "audio_path": str(audio_path),
        "language": language,
        "digital_silence": digital_silence,
        "asr_device": None if digital_silence else device,
        "model": model_name,
        "segments": segments,
        "words": all_words,
        "captions_path": str(captions_path),
    }

    (run_dir / "transcript.json").write_text(json.dumps(transcript, indent=2))

    return transcript
