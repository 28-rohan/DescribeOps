"""S9 — solve (orchestration).

Reads S5's `gaps.json` and S8's `drafts.json`, wires the real compress/
measure callbacks (compression via `agents/compression.py`'s LLM call,
duration measurement via `audio/tts.py`'s real Kokoro synthesis, both
memoized so a repeatedly re-measured compressed/merged string only
synthesizes once), calls the pure solver (`solver/scheduler.py`), and
writes `schedule.json`.

Default backend is "local" (Qwen2.5-VL-7B-Instruct) per CLAUDE.md, for
the compression repair move specifically (the solver itself makes no
LLM/VLM calls). `backend="claude"` and `backend="gemini"` are optional
comparison arms.

Input: `run_dir/gaps.json` (S5) and `run_dir/drafts.json` (S8).

Output JSON (`schedule.json`) — see `describeops/solver/scheduler.py`'s
module docstring for the exact schema (`placements`, `dropped`, `trace`);
this stage just adds `video_id`/`source_path` and writes the file.

Re-running `run()` overwrites schedule.json in place — this stage is
idempotent and safe to re-run via `describeops run --from-stage 9`.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

from describeops.agents import compression
from describeops.audio import tts
from describeops.llm import client as llm_client
from describeops.solver import scheduler


def run(
    run_dir: str | Path,
    compression_backend: str = "local",
    compression_model: str | None = None,
    db_path: str | Path = llm_client.DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Place S8's drafts into S5's gaps and write schedule.json.

    Args:
        run_dir: run directory containing `gaps.json` (S5) and
            `drafts.json` (S8).
        compression_backend: "local" (default, Qwen2.5-VL), "claude", or
            "gemini" -- backend for the solver's compress repair move.
        compression_model: model name; defaults per compression_backend
            if not given.
        db_path: SQLite file for llm/client.py's cost/trace log.

    Returns:
        The schedule.json dict (also written to `run_dir/schedule.json`).
    """
    run_dir = Path(run_dir)
    gaps_path = run_dir / "gaps.json"
    drafts_path = run_dir / "drafts.json"
    if not gaps_path.is_file():
        raise FileNotFoundError(f"gaps.json not found in {run_dir}; run S5 gaps first")
    if not drafts_path.is_file():
        raise FileNotFoundError(f"drafts.json not found in {run_dir}; run S8 drafts first")

    gaps_data = json.loads(gaps_path.read_text())
    drafts_data = json.loads(drafts_path.read_text())

    compress_fn = functools.partial(
        compression.compress_text,
        backend=compression_backend,
        model=compression_model,
        db_path=db_path,
    )
    measure_fn = functools.lru_cache(maxsize=None)(tts.measure_duration)

    solved = scheduler.solve(
        drafts_data["drafts"],
        gaps_data["gaps"],
        compress_fn=compress_fn,
        measure_fn=measure_fn,
    )

    # Make unscheduled narration editable even when no gap fits the shot.
    by_shot = {d["shot_index"]: d for d in drafts_data["drafts"]}
    for missed in solved["dropped"]:
        draft = by_shot[missed["shot_index"]]
        missed.update(text=draft["text"], anchor_time=draft["anchor_time"])
    for failure in drafts_data.get("draft_errors", []) + drafts_data.get("scene_errors", []):
        solved["dropped"].append({"shot_index": failure["shot_index"], "reason": failure["error"]})

    result: dict[str, Any] = {
        "video_id": drafts_data["video_id"],
        "source_path": drafts_data["source_path"],
        **solved,
    }

    (run_dir / "schedule.json").write_text(json.dumps(result, indent=2))

    return result
