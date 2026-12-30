"""Single-user DescribeOps studio API. Launch from the repository root."""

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
from pydantic import BaseModel, Field

from describeops import review
from describeops.audio.tts import TTSError
from fastapi.responses import JSONResponse

RUNS_ROOT = Path("runs")
UPLOAD_DIR = Path("uploads")
_TO_STAGE = 9  # through S9 solve -- enough to review placements
_STAGE_LINE_RE = re.compile(r"\[S(\d+) \w+\] (running\.\.\.|wrote )")

app = FastAPI(title="DescribeOps Review UI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(TTSError)
async def voice_error(request, exc: TTSError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": str(exc)})


class ReviewDecision(BaseModel):
    action: Literal["accept", "edit", "reject"]
    edited_text: str | None = Field(default=None, max_length=1500)
    revision: str | None = None
    start: float | None = Field(default=None, ge=0, allow_inf_nan=False)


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
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )


gpu = threading.Lock()


def queued_job(job_id: str, video_path: Path) -> None:
    with gpu:
        try:
            run_pipeline_job(job_id, video_path)
        finally:
            if _jobs[job_id]["status"] == "running":
                _jobs[job_id]["status"] = "failed"


def run_pipeline_job(job_id: str, video_path: Path) -> None:
    """Runs in a background thread; updates `_jobs[job_id]` in place."""
    job = _jobs[job_id]
    log_path = Path(job["log_path"])
    cmd = [
        sys.executable,
        "-X",
        "utf8",
        "-u",
        "-m",
        "describeops.cli",
        "run",
        str(video_path),
        "--to-stage",
        str(_TO_STAGE),
        "--run-id",
        job["video_id"],
        "--runs-root",
        str(RUNS_ROOT),
    ]
    if job.get("resume"):
        cmd.append("--resume")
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
    if not video_id or Path(video_id).name != video_id or video_id in (".", ".."):
        raise HTTPException(404, "invalid run ID")
    run_dir = RUNS_ROOT / video_id
    if not run_dir.is_dir():
        raise HTTPException(404, f"no run directory for video_id {video_id!r}")
    return run_dir


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


@app.get("/api/runs")
def list_runs() -> list[str]:
    if not RUNS_ROOT.is_dir():
        return []
    return sorted(
        p.name for p in RUNS_ROOT.iterdir() if (p / "schedule.json").is_file()
    )


def _name(folder: Path) -> str:
    label = UPLOAD_DIR / f"{folder.name}.json"
    if label.exists():
        return review.read(label)["name"]
    return Path(review.read(folder / "schedule.json")["source_path"]).name


@app.get("/api/projects")
def projects() -> list[dict]:
    folders = sorted(
        (RUNS_ROOT / name for name in list_runs()),
        key=lambda f: (f / "schedule.json").stat().st_mtime,
        reverse=True,
    )
    return [{"id": f.name, "name": _name(f)} for f in folders]


@app.get("/api/runs/{video_id}/placements")
def get_placements(video_id: str) -> dict:
    folder = _run_dir(video_id)
    if not (folder / "schedule.json").exists():
        raise HTTPException(404, "Generate a schedule first.")
    media = (
        review.read(folder / "media.json") if (folder / "media.json").exists() else {}
    )
    with review.lock:
        schedule = review.read(folder / "schedule.json")
        gaps = (
            review.read(folder / "gaps.json") if (folder / "gaps.json").exists() else {}
        )
        audio = folder / "ad_audio.json"
        clips = (
            {c["shot_index"]: c for c in review.read(audio)["clips"]}
            if audio.exists()
            else {}
        )
        rows = review.lines(folder)
        for row in rows:
            row["has_audio"] = (
                row["shot_index"] in clips
                and not row["review_edited_text"]
                and row["review_action"] != "reject"
            )
        return {
            "frames": len(media.get("frames", [])),
            "video_id": video_id,
            "name": _name(folder),
            "revision": review.revision(folder),
            "placements": rows,
            "dropped": schedule["dropped"],
            "gaps": gaps.get("gaps", []),
            "duration": gaps.get("duration_sec", 0),
        }


@app.get("/api/runs/{video_id}/source")
def source(video_id: str) -> FileResponse:
    folder = _run_dir(video_id)
    path = Path(review.read(folder / "schedule.json")["source_path"])
    if not path.is_file():
        raise HTTPException(404, "Original video missing.")
    return FileResponse(path)


@app.get("/api/runs/{video_id}/waveform")
def waveform(video_id: str) -> list:
    import numpy as np
    from describeops.stages._audio import load_pcm16_mono

    path = _run_dir(video_id) / "audio.wav"
    if not path.exists():
        return []
    samples = np.abs(load_pcm16_mono(path))
    if not len(samples):
        return []
    width = max(1, len(samples) // 2400)
    peaks = np.maximum.reduceat(samples, np.arange(0, len(samples), width))
    return np.round(np.sqrt(peaks / max(float(peaks.max()), 1e-8)), 3).tolist()


@app.post("/api/runs/{video_id}/placements/{shot_index}/review")
def submit_review(video_id: str, shot_index: int, decision: ReviewDecision) -> dict:
    folder = _run_dir(video_id)
    if not (folder / "schedule.json").is_file():
        raise HTTPException(404, "No schedule for this run.")
    with review.lock:
        if decision.revision and decision.revision != review.revision(folder):
            raise HTTPException(
                409, "Review changed in another window. Reload to continue."
            )
        rows = review.lines(folder)
        row = next((r for r in rows if r["shot_index"] == shot_index), None)
        text = (decision.edited_text or "").strip()
        if decision.action == "edit" and not text:
            raise HTTPException(400, "Enter a description.")
        if (
            shot_index == -1
            and decision.action == "edit"
            and decision.start is not None
        ):
            shot_index = (
                max(
                    [r["shot_index"] for r in rows]
                    + [
                        r["shot_index"]
                        for r in review.read(folder / "schedule.json")["dropped"]
                    ]
                    + [-1]
                )
                + 1
            )
            row = {"custom": True, "text": text, "start": decision.start, "duration": 0}
        if row is None:
            raise HTTPException(404, "Unknown placement")
        if decision.action != "edit":
            text = row.get("review_edited_text") or row["text"]
        start = round(decision.start if decision.start is not None else row["start"], 3)
        duration = row["duration"]
        gap = row.get("gap_class", "clear")
        if decision.action != "reject" and (folder / "gaps.json").exists():
            if decision.action == "edit":
                _, duration = review.audition(folder, text)
            try:
                gap = review.check(folder, shot_index, start, duration)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "shot_index": shot_index,
            "action": decision.action,
            "original_text": row["text"],
            "edited_text": text
            if text != row["text"] or decision.action == "edit"
            else None,
            "start": start,
            "duration": duration,
            "gap_class": gap,
            "custom": row.get("custom", False),
        }
        with (folder / "review_preferences.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")
        (folder / "reviewed_schedule.json").unlink(missing_ok=True)
        return record


class Line(BaseModel):
    text: str = Field(min_length=1, max_length=1500)
    start: float = Field(ge=0, allow_inf_nan=False)
    shot_index: int


@app.post("/api/runs/{video_id}/audition")
def audition(video_id: str, line: Line) -> dict:
    folder = _run_dir(video_id)
    if not line.text.strip():
        raise HTTPException(400, "Enter a description.")
    key, duration = review.audition(folder, line.text.strip())
    try:
        with review.lock:
            review.check(folder, line.shot_index, round(line.start, 3), duration)
        warning = None
    except ValueError as exc:
        warning = str(exc)
    return {"key": key, "duration": duration, "warning": warning}


@app.get("/api/runs/{video_id}/audition/{key}")
def listen(video_id: str, key: str) -> FileResponse:
    if not re.fullmatch("[a-f0-9]{64}", key):
        raise HTTPException(404)
    path = _run_dir(video_id) / "auditions" / f"{key}.wav"
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, media_type="audio/wav")


class Render(BaseModel):
    revision: str = Field(pattern="^[a-f0-9]{64}$")
    final: bool


@app.post("/api/runs/{video_id}/render")
def render(video_id: str, request: Render) -> dict:
    folder = _run_dir(video_id)
    try:
        return {"revision": review.render(folder, request.revision, request.final)}
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/runs/{video_id}/renders/{revision}/{kind}")
def output(
    video_id: str, revision: str, kind: Literal["preview", "export"]
) -> FileResponse:
    folder = _run_dir(video_id)
    if revision != review.revision(folder):
        raise HTTPException(409, "This render is outdated.")
    target = folder / "renders" / revision
    if kind == "export" and (target / "approved").exists():
        return FileResponse(
            target / "output.mp4", filename=f"{Path(_name(folder)).stem}-described.mp4"
        )
    if kind == "preview" and (target / "ready").exists():
        return FileResponse(target / "preview.mp4")
    raise HTTPException(404, "Render this revision first.")


@app.get("/api/runs/{video_id}/audio/{shot_index}")
def get_audio(video_id: str, shot_index: int) -> FileResponse:
    run_dir = _run_dir(video_id)
    ad_audio_path = run_dir / "ad_audio.json"
    if not ad_audio_path.is_file():
        raise HTTPException(
            404, f"ad_audio.json not found for {video_id!r}; run S10 tts first"
        )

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
            400,
            f"unsupported file type {suffix!r}; expected one of {sorted(_VALID_VIDEO_SUFFIXES)}",
        )

    UPLOAD_DIR.mkdir(exist_ok=True)
    video_id = str(uuid.uuid4())
    video_path = UPLOAD_DIR / f"{video_id}{suffix}"
    with video_path.open("xb") as f:
        shutil.copyfileobj(file.file, f, length=1024 * 1024)
    (UPLOAD_DIR / f"{video_id}.json").write_text(
        json.dumps({"name": Path(file.filename).name})
    )
    return _queue_upload(video_id, video_path)


_resume_lock = threading.Lock()


@app.post("/api/runs/{video_id}/resume")
def resume_run(video_id: str) -> dict:
    try:
        video_id = str(uuid.UUID(video_id))
    except ValueError:
        raise HTTPException(404, "Invalid upload ID")
    with _resume_lock:
        for jid, job in list(_jobs.items()):
            if job["video_id"] == video_id and job["status"] == "running":
                return {"job_id": jid, "video_id": video_id}
        folder = _run_dir(video_id)
        if not (folder / "timings.json").is_file():
            raise HTTPException(409, "No checkpoint available. Upload the video again.")
        last = _load_json(folder / "timings.json")["last_completed"]
        if last >= _TO_STAGE and (folder / "schedule.json").is_file():
            return {"done": True, "video_id": video_id}
        source = next((UPLOAD_DIR / (video_id + ext) for ext in _VALID_VIDEO_SUFFIXES
                       if (UPLOAD_DIR / (video_id + ext)).is_file()), None)
        if not source:
            raise HTTPException(404, "Original upload is unavailable.")
        return _queue_upload(video_id, source, resume=True)


def _queue_upload(video_id: str, video_path: Path, resume: bool = False) -> dict:
    job_id = str(uuid.uuid4())
    log_path = UPLOAD_DIR / f"{job_id}.log"
    _jobs[job_id] = {
        "video_id": video_id,
        "status": "running",
        "log_path": str(log_path),
        "resume": resume,
    }

    thread = threading.Thread(target=queued_job, args=(job_id, video_path), daemon=True)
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


@app.post("/api/runs/{video_id}/rewrite")
def rewrite(video_id: str, line: Line) -> dict:
    folder = _run_dir(video_id)
    with gpu:
        try:
            result = subprocess.run(
                [sys.executable, "-X", "utf8", "-m", "describeops.rewrite"],
                input=json.dumps({"folder": str(folder), "text": line.text}),
                text=True,
                encoding="utf-8",
                capture_output=True,
                timeout=600,
                check=True,
            )
            return {"text": json.loads(result.stdout.strip().splitlines()[-1])}
        except (subprocess.SubprocessError, ValueError, IndexError) as exc:
            raise HTTPException(
                422,
                "Could not rewrite with local Qwen. Check GPU and model availability.",
            ) from exc


@app.get("/api/runs/{video_id}/frame/{index}")
def frame(video_id: str, index: int) -> FileResponse:
    folder = _run_dir(video_id)
    path = folder / "frames" / f"frame_{index:06d}.jpg"
    if not path.exists():
        raise HTTPException(404)
    return FileResponse(
        path,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=3600"},
    )
