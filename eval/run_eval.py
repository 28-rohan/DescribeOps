"""S12 — eval harness (core, mechanical metrics).

Computes the metrics from plan §2 that are derived purely from existing
pipeline artifacts -- no hand-labeling or extra LLM calls required:

- **Timing violations**: placements from S9's `schedule.json` that overlap
  a VAD speech region or a transcribed word. Must be 0 -- the solver only
  places into gaps computed as speech's complement (S5), so a nonzero count
  here indicates padding/rounding drift worth investigating, not a solver bug
  per se.
- **Gap-fit rate**: fraction of original drafts (placements + dropped) that
  ended up placed without needing the `compress` repair. Matches plan
  wording exactly ("% of descriptions that fit without compression/drop") --
  compressed-and-placed and dropped drafts both count against the rate,
  merge/relocate do not (they still "fit" the original text/duration).
- **Cost**: `llm/client.py`'s SQLite cost log, grouped by stage, plus
  $/video-minute (plan's comparison point: $15-75/min human AD benchmark).

Metrics requiring a human reference AD track or hand-labeled events
(semantic similarity, event coverage, caption WER, LLM-as-judge) are out
of scope here -- they need a golden set with real human tracks, not yet
sourced.

Input: `run_dir/schedule.json` (S9) and `run_dir/speech_map.json` (S4),
plus the run-local `llm_costs.sqlite3` database.

Output JSON (`eval.json`)::

    {
        "video_id": str,
        "source_path": str,
        "timing_violations": [
            {"shot_index": int, "start": float, "end": float,
             "overlaps_speech_region": {"start": float, "end": float}}
        ],
        "num_timing_violations": int,
        "gap_fit_rate": float,
        "cost_by_stage": {
            stage: {"num_calls": int, "total_tokens": int,
                     "total_cost_usd": float, "avg_latency_sec": float}
        },
        "total_cost_usd": float,
        "cost_per_video_minute_usd": float
    }

Re-running `run()` overwrites eval.json in place -- this stage is
idempotent and safe to re-run any time schedule.json/speech_map.json
or the cost log change.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


def compute_timing_violations(
    schedule: dict[str, Any], speech_map: dict[str, Any]
) -> list[dict[str, Any]]:
    """Placements whose [start, start+duration) overlaps a speech region."""
    violations = []
    for placement in schedule["placements"]:
        start = placement["start"]
        end = start + placement["duration"]
        for region in speech_map["speech_regions"]:
            if start < region["end"] and region["start"] < end:
                violations.append(
                    {
                        "shot_index": placement["shot_index"],
                        "start": start,
                        "end": end,
                        "overlaps_speech_region": region,
                    }
                )
                break
    return violations


def compute_gap_fit_rate(schedule: dict[str, Any]) -> float:
    """Fraction of original drafts placed without the compress repair."""
    total = len(schedule["placements"]) + len(schedule["dropped"])
    if total == 0:
        return 1.0
    fit = sum(1 for p in schedule["placements"] if "compress" not in p["repairs_applied"])
    return fit / total


def compute_cost_breakdown(db_path: str | Path, video_duration_sec: float) -> dict[str, Any]:
    """Cost/token/latency totals grouped by stage, plus $/video-minute."""
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT stage, COUNT(*), SUM(prompt_tokens + completion_tokens), "
            "SUM(cost_usd), AVG(latency_sec) FROM llm_calls GROUP BY stage"
        ).fetchall()
    finally:
        conn.close()

    cost_by_stage = {
        stage: {
            "num_calls": num_calls,
            "total_tokens": total_tokens,
            "total_cost_usd": total_cost,
            "avg_latency_sec": avg_latency,
        }
        for stage, num_calls, total_tokens, total_cost, avg_latency in rows
    }

    total_cost_usd = sum(v["total_cost_usd"] for v in cost_by_stage.values())
    video_duration_min = video_duration_sec / 60.0
    cost_per_video_minute_usd = total_cost_usd / video_duration_min if video_duration_min > 0 else 0.0

    return {
        "cost_by_stage": cost_by_stage,
        "total_cost_usd": total_cost_usd,
        "cost_per_video_minute_usd": cost_per_video_minute_usd,
    }


def run(run_dir: str | Path, db_path: str | Path | None = None) -> dict[str, Any]:
    """Compute the mechanical eval metrics and write eval.json.

    Args:
        run_dir: run directory containing `schedule.json` (S9) and
            `speech_map.json` (S4).
        db_path: SQLite file for llm/client.py's cost/trace log.

    Returns:
        The eval.json dict (also written to `run_dir/eval.json`).
    """
    run_dir = Path(run_dir)
    schedule_path = run_dir / "schedule.json"
    speech_map_path = run_dir / "speech_map.json"
    if not schedule_path.is_file():
        raise FileNotFoundError(f"schedule.json not found in {run_dir}; run S9 solve first")
    if not speech_map_path.is_file():
        raise FileNotFoundError(f"speech_map.json not found in {run_dir}; run S4 vad first")

    schedule = json.loads(schedule_path.read_text())
    speech_map = json.loads(speech_map_path.read_text())

    transcript = run_dir / "transcript.json"
    if transcript.is_file():
        words = json.loads(transcript.read_text())["words"]
        speech_map["speech_regions"].extend(words)
    timing_violations = compute_timing_violations(schedule, speech_map)
    gap_fit_rate = compute_gap_fit_rate(schedule)
    local_db = run_dir / "llm_costs.sqlite3"
    if db_path is not None and (run_dir / "run.json").exists() and Path(db_path).resolve() != local_db.resolve():
        raise ValueError("managed runs must use their own cost database")
    cost_breakdown = compute_cost_breakdown(db_path or local_db, speech_map["duration_sec"])

    result: dict[str, Any] = {
        "video_id": schedule["video_id"],
        "source_path": schedule["source_path"],
        "timing_violations": timing_violations,
        "num_timing_violations": len(timing_violations),
        "gap_fit_rate": gap_fit_rate,
        **cost_breakdown,
    }

    (run_dir / "eval.json").write_text(json.dumps(result, indent=2))

    return result
