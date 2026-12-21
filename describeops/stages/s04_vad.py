"""S4 — vad.

Reads S1's `media.json` for the extracted audio track and runs Silero VAD
over it independently of ASR (WhisperX's own word timings can miss
non-speech vocalizations, so speech/non-speech is detected fresh here).
Writes `speech_map.json` into the run directory.

Input: `run_dir/media.json`, as written by `s01_ingest.run`. The video must
have an audio track (`media["has_audio"]` is true).

Output JSON (`speech_map.json`), all timestamps float seconds from video
start::

    {
        "video_id": str,
        "source_path": str,
        "audio_path": str,
        "duration_sec": float,
        "time_resolution_sec": float,   # 0.01 (10ms), per plan
        "speech_regions": [
            {"start": float, "end": float}
        ]
    }

`speech_regions` are non-overlapping and sorted by start time. S5 (gaps)
takes their complement within `[0, duration_sec]` as candidate AD windows.

Re-running `run()` overwrites speech_map.json in place — this stage is
idempotent and safe to re-run via `describeops run --from-stage 4`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import silero_vad
import torch

from describeops.stages._audio import load_pcm16_mono

_SAMPLE_RATE = 16000
_TIME_RESOLUTION_SEC = 0.01  # 10ms, per plan §2


class VADError(RuntimeError):
    """Raised when VAD can't proceed (e.g. no audio track)."""


def run(
    run_dir: str | Path,
    threshold: float = 0.5,
    min_speech_duration_ms: int = 250,
    min_silence_duration_ms: int = 100,
    speech_pad_ms: int = 30,
) -> dict[str, Any]:
    """Detect speech regions in the ingested audio with Silero VAD.

    Args:
        run_dir: run directory containing `media.json` (from S1 ingest).
        threshold: speech probability threshold (Silero VAD default 0.5).
        min_speech_duration_ms: discard speech regions shorter than this.
        min_silence_duration_ms: minimum gap between two speech regions
            before they're merged into one.
        speech_pad_ms: padding added to each side of a detected region.

    Returns:
        The speech_map.json dict (also written to `run_dir/speech_map.json`).
    """
    run_dir = Path(run_dir)
    media_json_path = run_dir / "media.json"
    if not media_json_path.is_file():
        raise FileNotFoundError(
            f"media.json not found in {run_dir}; run S1 ingest first"
        )

    media = json.loads(media_json_path.read_text())
    if not (media["has_audio"] or media.get("synthetic_silence")) or not media["audio_path"]:
        raise VADError(f"no audio track to run VAD on for video {media['video_id']}")

    audio_path = Path(media["audio_path"])
    if not audio_path.is_file():
        raise FileNotFoundError(f"audio file not found: {audio_path}")

    model = silero_vad.load_silero_vad()
    # silero_vad.read_audio() goes through torchaudio, whose sox/soundfile
    # backends aren't available on Windows; S1 always extracts 16kHz mono
    # PCM, so read it directly instead.
    audio = torch.from_numpy(load_pcm16_mono(audio_path))

    # time_resolution=2 -> timestamps rounded to 2 decimal places (10ms).
    timestamps = silero_vad.get_speech_timestamps(
        audio,
        model,
        sampling_rate=_SAMPLE_RATE,
        threshold=threshold,
        min_speech_duration_ms=min_speech_duration_ms,
        min_silence_duration_ms=min_silence_duration_ms,
        speech_pad_ms=speech_pad_ms,
        return_seconds=True,
        time_resolution=2,
    )

    speech_regions = [
        {"start": float(ts["start"]), "end": float(ts["end"])} for ts in timestamps
    ]

    speech_map: dict[str, Any] = {
        "video_id": media["video_id"],
        "source_path": media["source_path"],
        "audio_path": str(audio_path),
        "duration_sec": media["duration_sec"],
        "time_resolution_sec": _TIME_RESOLUTION_SEC,
        "speech_regions": speech_regions,
        "synthetic_silence": media.get("synthetic_silence", False),
    }

    (run_dir / "speech_map.json").write_text(json.dumps(speech_map, indent=2))

    return speech_map
