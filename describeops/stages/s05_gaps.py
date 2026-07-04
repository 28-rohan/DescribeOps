"""S5 — gaps.

Reads S4's `speech_map.json`, takes the complement of the speech regions
within `[0, duration_sec]` as candidate AD windows, pads each raw gap
inward by 150ms on each side, drops anything left shorter than 1.2s
usable, and classifies the remainder with an AST (Audio Spectrogram
Transformer) audio classifier as `clear`, `occupied`, or `music`.

Input: `run_dir/speech_map.json`, as written by `s04_vad.run`.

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
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import transformers

from describeops.stages._audio import load_pcm16_mono


def _stub_broken_torchcodec() -> None:
    """transformers' audio-classification pipeline unconditionally imports
    torchcodec if it's installed, but torchcodec's native DLLs don't load
    on Windows (a known upstream issue). We only ever pass it a raw numpy
    array, never a torchcodec decoder, so stub the module rather than
    require a working torchcodec build just to satisfy an unused import.
    """
    if "torchcodec" in sys.modules:
        return
    try:
        import torchcodec  # noqa: F401
    except Exception:
        stub = types.ModuleType("torchcodec")
        decoders = types.ModuleType("torchcodec.decoders")
        decoders.AudioDecoder = type("AudioDecoder", (), {})
        stub.decoders = decoders
        sys.modules["torchcodec"] = stub
        sys.modules["torchcodec.decoders"] = decoders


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
        run_dir: run directory containing `speech_map.json` (from S4 vad).

    Returns:
        The gaps.json dict (also written to `run_dir/gaps.json`).
    """
    run_dir = Path(run_dir)
    speech_map_path = run_dir / "speech_map.json"
    if not speech_map_path.is_file():
        raise FileNotFoundError(
            f"speech_map.json not found in {run_dir}; run S4 vad first"
        )

    speech_map = json.loads(speech_map_path.read_text())
    audio_path = Path(speech_map["audio_path"])
    if not audio_path.is_file():
        raise FileNotFoundError(f"audio file not found: {audio_path}")

    duration_sec = speech_map["duration_sec"]
    raw_gaps = _complement_regions(speech_map["speech_regions"], duration_sec)
    usable_gaps = _pad_and_filter(raw_gaps)

    samples = load_pcm16_mono(audio_path)
    _stub_broken_torchcodec()
    classifier = transformers.pipeline("audio-classification", model=_AST_MODEL)

    gaps = []
    for start, end, usable_duration in usable_gaps:
        gap_class = _classify_gap(classifier, samples, start, end)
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
    }

    (run_dir / "gaps.json").write_text(json.dumps(result, indent=2))

    return result
