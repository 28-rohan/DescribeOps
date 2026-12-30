"""S5 — gaps.

Reads S4's `speech_map.json` and S3's `transcript.json`, unions VAD's
speech regions with ASR's per-word timestamps (either signal marks a
span as speech), takes the complement within `[0, duration_sec]` as
candidate AD windows, pads each raw gap inward by 150ms on each side,
drops anything left shorter than 1.2s usable, and classifies the
remainder with an AST (Audio Spectrogram Transformer) audio classifier
as `clear`, `occupied`, or `music`.

The union matters in practice: Silero VAD can miss a brief line buried
in loud non-speech audio (observed on a real clip -- a shouted line
under action-scene music scored 0.0 speech probability at every frame)
that WhisperX's ASR transcribes correctly. Relying on VAD alone would
let the solver place a description right over that missed line,
violating the "never overlap speech" hard constraint silently, since
S12's timing-violations check also reads speech_map.json and would be
blind to the same miss. ASR can equally miss non-lexical speech (a
grunt/scream with no words) that VAD catches, which is why VAD isn't
just replaced with ASR-derived regions -- both signals protect a
region no upstream stage can safely guarantee to be non-speech.

Input: `run_dir/speech_map.json` (S4 vad) and `run_dir/transcript.json`
(S3 asr).

Output JSON (`gaps.json`), all timestamps float seconds from video start::

    {
        "video_id": str,
        "source_path": str,
        "audio_path": str,
        "duration_sec": float,
        "padding_sec": float,             # 0.15
        "min_usable_duration_sec": float, # 1.2
        "gaps": [
            {
                "start": float,           # usable window start, post-padding
                "end": float,             # usable window end, post-padding
                "usable_duration": float,
                "class": "clear" | "occupied" | "music",
                "preference_weight": float
            }
        ]
    }

`class` follows the ACB placement rules from plan §2: `clear` gaps are
preferred, `music` is usable but lower preference, `occupied` (meaningful
sound design — footsteps, phone, sting) must never be used by the solver.
`preference_weight` encodes that ordering directly so S9 can sort on it
without re-deriving the rule.

Re-running `run()` overwrites gaps.json in place — this stage is
idempotent and safe to re-run via `describeops run --from-stage 5`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import transformers

from describeops._compat import stub_broken_torchcodec
from describeops.stages._audio import load_pcm16_mono

_PADDING_SEC = 0.15
_MIN_USABLE_DURATION_SEC = 1.2
_AST_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
_AST_SAMPLE_RATE = 16000

_PREFERENCE_WEIGHTS = {"clear": 1.0, "music": 0.5, "occupied": 0.0}

# AudioSet label -> gap class. Curated, not exhaustive: unmatched labels
# default to "clear" since gaps are already known non-speech (post-VAD),
# so the common case is ambient/room tone rather than a labeled sound event.
_MUSIC_LABELS = {
    "Music",
    "Musical instrument",
    "Song",
    "Background music",
    "Theme music",
}
_OCCUPIED_LABELS = {
    "Footsteps",
    "Telephone",
    "Telephone bell ringing",
    "Ringtone",
    "Door",
    "Slam",
    "Knock",
    "Glass",
    "Gunshot, gunfire",
    "Explosion",
    "Siren",
    "Alarm",
    "Vehicle horn, car horn, honking",
    "Doorbell",
}


class GapExtractionError(RuntimeError):
    """Raised when gap extraction can't proceed (e.g. no speech map)."""


def _union_regions(regions: list[dict[str, float]]) -> list[dict[str, float]]:
    """Merge overlapping/touching regions from combined VAD+ASR sources."""
    sorted_regions = sorted(regions, key=lambda r: r["start"])
    merged: list[dict[str, float]] = []
    for region in sorted_regions:
        if merged and region["start"] <= merged[-1]["end"]:
            merged[-1]["end"] = max(merged[-1]["end"], region["end"])
        else:
            merged.append(dict(region))
    return merged


def _complement_regions(
    speech_regions: list[dict[str, float]], duration_sec: float
) -> list[tuple[float, float]]:
    sorted_regions = sorted(speech_regions, key=lambda r: r["start"])
    gaps = []
    cursor = 0.0
    for region in sorted_regions:
        if region["start"] > cursor:
            gaps.append((cursor, region["start"]))
        cursor = max(cursor, region["end"])
    if cursor < duration_sec:
        gaps.append((cursor, duration_sec))
    return gaps


def _pad_and_filter(
    raw_gaps: list[tuple[float, float]],
) -> list[tuple[float, float, float]]:
    usable = []
    for start, end in raw_gaps:
        usable_start = start + _PADDING_SEC
        usable_end = end - _PADDING_SEC
        usable_duration = usable_end - usable_start
        if usable_duration >= _MIN_USABLE_DURATION_SEC:
            usable.append((usable_start, usable_end, usable_duration))
    return usable


def _classify_label(label: str) -> str:
    if label in _MUSIC_LABELS:
        return "music"
    if label in _OCCUPIED_LABELS:
        return "occupied"
    return "clear"


def _classify_gap(
    classifier: Any, samples: np.ndarray, start: float, end: float
) -> str:
    start_sample = int(start * _AST_SAMPLE_RATE)
    end_sample = int(end * _AST_SAMPLE_RATE)
    segment = samples[start_sample:end_sample]

    predictions = classifier({"array": segment, "sampling_rate": _AST_SAMPLE_RATE})
    top_label = predictions[0]["label"]
    return _classify_label(top_label)


def run(run_dir: str | Path) -> dict[str, Any]:
    """Extract and classify candidate AD gaps from the speech map.

    Args:
        run_dir: run directory containing `speech_map.json` (from S4 vad)
            and `transcript.json` (from S3 asr).

    Returns:
        The gaps.json dict (also written to `run_dir/gaps.json`).
    """
    run_dir = Path(run_dir)
    speech_map_path = run_dir / "speech_map.json"
    if not speech_map_path.is_file():
        raise FileNotFoundError(
            f"speech_map.json not found in {run_dir}; run S4 vad first"
        )
    transcript_path = run_dir / "transcript.json"
    if not transcript_path.is_file():
        raise FileNotFoundError(
            f"transcript.json not found in {run_dir}; run S3 asr first"
        )

    speech_map = json.loads(speech_map_path.read_text())
    transcript = json.loads(transcript_path.read_text())
    audio_path = Path(speech_map["audio_path"])
    if not audio_path.is_file():
        raise FileNotFoundError(f"audio file not found: {audio_path}")

    duration_sec = speech_map["duration_sec"]
    word_regions = [{"start": w["start"], "end": w["end"]} for w in transcript["words"]]
    speech_regions = _union_regions(speech_map["speech_regions"] + word_regions)
    raw_gaps = _complement_regions(speech_regions, duration_sec)
    usable_gaps = _pad_and_filter(raw_gaps)

    samples = load_pcm16_mono(audio_path)
    silent = transcript.get("digital_silence") and samples.size and not samples.any()
    if usable_gaps and not silent:
        stub_broken_torchcodec()
        # Reserve GPU memory for the resident 4-bit Qwen model in S6-S9.
        classifier = transformers.pipeline("audio-classification", model=_AST_MODEL, device=-1)

    gaps = []
    for start, end, usable_duration in usable_gaps:
        gap_class = "clear" if silent else _classify_gap(classifier, samples, start, end)
        gaps.append(
            {
                "start": start,
                "end": end,
                "usable_duration": usable_duration,
                "class": gap_class,
                "preference_weight": _PREFERENCE_WEIGHTS[gap_class],
            }
        )

    result: dict[str, Any] = {
        "video_id": speech_map["video_id"],
        "source_path": speech_map["source_path"],
        "audio_path": str(audio_path),
        "duration_sec": duration_sec,
        "padding_sec": _PADDING_SEC,
        "min_usable_duration_sec": _MIN_USABLE_DURATION_SEC,
        "gaps": gaps,
        "synthetic_silence": speech_map.get("synthetic_silence", False),
    }

    (run_dir / "gaps.json").write_text(json.dumps(result, indent=2))

    return result
