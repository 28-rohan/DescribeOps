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

Also runs the pipeline itself for newly-uploaded videos: `POST
/api/upload` saves the file under `uploads/` and starts `describeops
run --to-stage 9` (through S9 solve -- enough for placements to review;
S10/S11 audio rendering is a separate, heavier step not run
automatically) as a background subprocess, tracked in-memory by a job
id. This is a real, slow (10-30 min) GPU job on the target hardware --
`GET /api/jobs/{job_id}` reports which stage is currently running by
tailing the subprocess's own stdout for `describeops run`'s `[S{n}
{name}] running...`/`wrote ...` lines (`cli.py` already prints these;
parsing them is simpler and less coupled than teaching the CLI to emit
structured progress).

Job record shape (in-memory only, lost on backend restart)::

    {
        "video_id": str,
        "status": "running" | "done" | "failed",
        "current_stage": int | null,     # None once done/failed
        "completed_stages": [int, ...],
        "log_tail": str                  # last ~4000 chars of subprocess output
    }

Run with: uv run uvicorn main:app --reload --app-dir review-ui/backend
(the directory name has a hyphen, so it can't be a dotted import path --
--app-dir adds it to sys.path and imports the bare module name instead).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

RUNS_ROOT = Path("runs")
UPLOAD_DIR = Path("uploads")
_TO_STAGE = 9  # through S9 solve -- enough to review placements
_STAGE_LINE_RE = re.compile(r"\[S(\d+) \w+\] (running\.\.\.|wrote )")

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


# job_id -> job record. In-memory and single-process by design, matching
# the rest of this backend's no-DB, filesystem-first approach -- job
# state doesn't need to survive a backend restart, unlike run artifacts.
_jobs: dict[str, dict[str, Any]] = {}


def _parse_progress(log_text: str) -> tuple[int | None, list[int]]:
    """Returns (current_stage, completed_stages) from describeops run's stdout."""
    current: int | None = None
    completed: list[int] = []
    for match in _STAGE_LINE_RE.finditer(log_text):
        stage_num, verb = int(match.group(1)), match.group(2)
        if verb == "running...":
            current = stage_num
        else:
            completed.append(stage_num)
            current = None
    return current, completed


def _launch(cmd: list[str]) -> subprocess.Popen[str]:
    """The real subprocess launcher -- a module-level name so tests can
    monkeypatch it (`monkeypatch.setattr(module, "_launch", fake)`) rather
    than actually spawning the real 10-30 min pipeline."""
    return subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )


def run_pipeline_job(job_id: str, video_path: Path) -> None:
    """Runs in a background thread; updates `_jobs[job_id]` in place."""
    job = _jobs[job_id]
    log_path = Path(job["log_path"])
    cmd = [sys.executable, "-u", "-m", "describeops.cli", "run", str(video_path),
           "--to-stage", str(_TO_STAGE), "--run-id", job["video_id"], "--runs-root", str(RUNS_ROOT)]
    with log_path.open("w", encoding="utf-8") as log_file:
        try:
            process = _launch(cmd)
        except OSError as exc:
            log_file.write(f"Unable to launch pipeline: {exc}")
            job["status"] = "failed"
            return
        assert process.stdout is not None
        for line in process.stdout:
            log_file.write(line)
            log_file.flush()
        process.wait()
    job["status"] = "done" if process.returncode == 0 else "failed"


def _run_dir(video_id: str) -> Path:
    if Path(video_id).name != video_id or video_id in (".", ".."):
        raise HTTPException(404, "invalid run ID")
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


_VALID_VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".avi"}


@app.post("/api/upload")
def upload_video(file: UploadFile) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(400, "no filename provided")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in _VALID_VIDEO_SUFFIXES:
        raise HTTPException(
            400, f"unsupported file type {suffix!r}; expected one of {sorted(_VALID_VIDEO_SUFFIXES)}"
        )

    UPLOAD_DIR.mkdir(exist_ok=True)
    video_id = str(uuid.uuid4())
    video_path = UPLOAD_DIR / f"{video_id}{suffix}"
    with video_path.open("xb") as f:
        shutil.copyfileobj(file.file, f, length=1024 * 1024)
    job_id = str(uuid.uuid4())
    log_path = UPLOAD_DIR / f"{job_id}.log"
    _jobs[job_id] = {"video_id": video_id, "status": "running", "log_path": str(log_path)}

    thread = threading.Thread(target=run_pipeline_job, args=(job_id, video_path), daemon=True)
    thread.start()

    return {"job_id": job_id, "video_id": video_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(404, f"no job {job_id!r}")

    log_path = Path(job["log_path"])
    log_text = log_path.read_text(encoding="utf-8") if log_path.is_file() else ""
    current_stage, completed_stages = _parse_progress(log_text)
    if job["status"] != "running":
        current_stage = None

    return {
        "video_id": job["video_id"],
        "status": job["status"],
        "current_stage": current_stage,
        "completed_stages": completed_stages,
        "log_tail": log_text[-4000:],
    }
