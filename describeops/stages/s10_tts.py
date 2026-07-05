"""S10 — tts (render).

Reads S9's `schedule.json` and renders each placed description to a WAV
file via Kokoro (real synthesis, not the solver's earlier
duration-*measurement* — S9 never wrote audio to disk), writing to
`run_dir/ad_audio/`. Re-measures each render's actual duration and
compares it against the duration S9 already verified via `measure_fn` —
plan §2 names this stage's deliverable "rendered clips, verified
durations." A mismatch should be rare (S9 and this stage both call
`audio/tts.py` with the same default voice/speed, so synthesis is
deterministic and the two measurements should agree closely) but is
recorded rather than silently ignored, since a drift here would mean a
description no longer actually fits the gap it was placed in.

Dropped drafts (`schedule.json`'s `"dropped"` list) are not rendered —
nothing to synthesize for a description that didn't make the schedule.

Input: `run_dir/schedule.json`, as written by `s09_solve.run`.

Output JSON (`ad_audio.json`)::

    {
        "video_id": str,
        "source_path": str,
        "audio_dir": str,
        "clips": [
            {
                "shot_index": int,
                "text": str,
                "audio_path": str,
                "start": float,
                "expected_duration": float,   # from schedule.json (S9's verified duration)
                "actual_duration": float,      # measured from the rendered file
                "gap_class": "clear" | "music",
                "merged_shot_indices": [int, ...] | None
            }
        ],
        "duration_mismatches": [
            {"shot_index": int, "expected": float, "actual": float, "delta": float}
        ]
    }

Re-running `run()` overwrites ad_audio/ and ad_audio.json in place —
this stage is idempotent and safe to re-run via `describeops run
--from-stage 10`.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from describeops.audio import tts

_DURATION_TOLERANCE_SEC = 0.05


def run(run_dir: str | Path) -> dict[str, Any]:
    """Render each scheduled placement to a WAV file and write ad_audio.json.

    Args:
        run_dir: run directory containing `schedule.json` (from S9 solve).

    Returns:
        The ad_audio.json dict (also written to `run_dir/ad_audio.json`).
    """
    run_dir = Path(run_dir)
    schedule_path = run_dir / "schedule.json"
    if not schedule_path.is_file():
        raise FileNotFoundError(f"schedule.json not found in {run_dir}; run S9 solve first")

    schedule_data = json.loads(schedule_path.read_text())

    audio_dir = run_dir / "ad_audio"
    if audio_dir.exists():
        shutil.rmtree(audio_dir)
    audio_dir.mkdir(parents=True)

    clips: list[dict[str, Any]] = []
    duration_mismatches: list[dict[str, Any]] = []

    for placement in schedule_data["placements"]:
        shot_index = placement["shot_index"]
        text = placement["text"]
        expected_duration = placement["duration"]

        output_path = audio_dir / f"shot_{shot_index:04d}.wav"
        actual_duration = tts.synthesize_to_file(text, output_path)

        delta = actual_duration - expected_duration
        if abs(delta) > _DURATION_TOLERANCE_SEC:
            duration_mismatches.append(
                {
                    "shot_index": shot_index,
                    "expected": expected_duration,
                    "actual": actual_duration,
                    "delta": delta,
                }
            )

        clips.append(
            {
                "shot_index": shot_index,
                "text": text,
                "audio_path": str(output_path),
                "start": placement["start"],
                "expected_duration": expected_duration,
                "actual_duration": actual_duration,
                "gap_class": placement["gap_class"],
                "merged_shot_indices": placement["merged_shot_indices"],
            }
        )

    result: dict[str, Any] = {
        "video_id": schedule_data["video_id"],
        "source_path": schedule_data["source_path"],
        "audio_dir": str(audio_dir),
        "clips": clips,
        "duration_mismatches": duration_mismatches,
    }

    (run_dir / "ad_audio.json").write_text(json.dumps(result, indent=2))

    return result
