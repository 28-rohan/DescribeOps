"""Review UI backend (plan §2, W11): accept/edit/reject on S9's placements.

Not a pipeline stage -- a thin FastAPI read/write layer over existing
run-directory artifacts (`schedule.json` from S9, optionally
`ad_audio.json` from S10 for playback). Decisions are appended to
`runs/<video_id>/review_preferences.jsonl`, one JSON object per line,
never mutating `schedule.json` itself -- the pipeline's own artifacts
stay untouched; review decisions are a separate, append-only log meant
to become training/preference data later (plan §2).

Preference JSONL record shape, one per decision (re-reviewing a shot
appends a new record rather than overwriting -- the log is a full
history, latest record per shot_index wins for "current" state)::

    {
        "timestamp": str,               # ISO 8601
        "shot_index": int,
        "action": "accept" | "edit" | "reject",
        "original_text": str,
        "edited_text": str | null,      # set only when action == "edit"
        "start": float,
        "duration": float
    }

Run with: uv run uvicorn review-ui.backend.main:app --reload --app-dir .
(invoked with a hyphenated directory name, so run from the repo root
with --app-dir . rather than relying on package-style imports).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

RUNS_ROOT = Path("runs")

app = FastAPI(title="DescribeOps Review UI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ReviewDecision(BaseModel):
    action: Literal["accept", "edit", "reject"]
    edited_text: str | None = None


def _run_dir(video_id: str) -> Path:
    run_dir = RUNS_ROOT / video_id
    if not run_dir.is_dir():
        raise HTTPException(404, f"no run directory for video_id {video_id!r}")
    return run_dir


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _latest_decisions(run_dir: Path) -> dict[int, dict[str, Any]]:
    """Latest preference record per shot_index, keyed for O(1) lookup."""
    prefs_path = run_dir / "review_preferences.jsonl"
    if not prefs_path.is_file():
        return {}
    latest: dict[int, dict[str, Any]] = {}
    for line in prefs_path.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        latest[record["shot_index"]] = record
    return latest


@app.get("/api/runs")
def list_runs() -> list[str]:
    if not RUNS_ROOT.is_dir():
        return []
    return sorted(
        p.name for p in RUNS_ROOT.iterdir() if p.is_dir() and (p / "schedule.json").is_file()
    )


@app.get("/api/runs/{video_id}/placements")
def get_placements(video_id: str) -> dict[str, Any]:
    run_dir = _run_dir(video_id)
    schedule_path = run_dir / "schedule.json"
    if not schedule_path.is_file():
        raise HTTPException(404, f"schedule.json not found for {video_id!r}; run S9 solve first")

    schedule = _load_json(schedule_path)
    decisions = _latest_decisions(run_dir)

    ad_audio_path = run_dir / "ad_audio.json"
    audio_by_shot: dict[int, str] = {}
    if ad_audio_path.is_file():
        ad_audio = _load_json(ad_audio_path)
        audio_by_shot = {clip["shot_index"]: clip["audio_path"] for clip in ad_audio["clips"]}

    placements = []
    for p in schedule["placements"]:
        decision = decisions.get(p["shot_index"])
        placements.append(
            {
                **p,
                "review_action": decision["action"] if decision else None,
                "review_edited_text": decision.get("edited_text") if decision else None,
                "has_audio": p["shot_index"] in audio_by_shot,
            }
        )

    return {
        "video_id": schedule["video_id"],
        "placements": placements,
        "dropped": schedule["dropped"],
    }


@app.post("/api/runs/{video_id}/placements/{shot_index}/review")
def submit_review(video_id: str, shot_index: int, decision: ReviewDecision) -> dict[str, Any]:
    run_dir = _run_dir(video_id)
    schedule = _load_json(run_dir / "schedule.json")

    placement = next((p for p in schedule["placements"] if p["shot_index"] == shot_index), None)
    if placement is None:
        raise HTTPException(404, f"no placement for shot_index {shot_index} in {video_id!r}")

    if decision.action == "edit" and not decision.edited_text:
        raise HTTPException(400, "edited_text is required when action is 'edit'")

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "shot_index": shot_index,
        "action": decision.action,
        "original_text": placement["text"],
        "edited_text": decision.edited_text if decision.action == "edit" else None,
        "start": placement["start"],
        "duration": placement["duration"],
    }

    prefs_path = run_dir / "review_preferences.jsonl"
    with prefs_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    return record


@app.get("/api/runs/{video_id}/audio/{shot_index}")
def get_audio(video_id: str, shot_index: int) -> FileResponse:
    run_dir = _run_dir(video_id)
    ad_audio_path = run_dir / "ad_audio.json"
    if not ad_audio_path.is_file():
        raise HTTPException(404, f"ad_audio.json not found for {video_id!r}; run S10 tts first")

    ad_audio = _load_json(ad_audio_path)
    clip = next((c for c in ad_audio["clips"] if c["shot_index"] == shot_index), None)
    if clip is None:
        raise HTTPException(404, f"no audio clip for shot_index {shot_index}")

    audio_path = Path(clip["audio_path"])
    if not audio_path.is_file():
        raise HTTPException(404, f"audio file missing on disk: {audio_path}")

    return FileResponse(audio_path, media_type="audio/wav")
