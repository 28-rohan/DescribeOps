"""Materialize the latest editorial decisions, keeping original S9 data immutable."""

import hashlib
import json
import shutil
import subprocess
import threading
import uuid
import wave
from pathlib import Path

from describeops.audio import tts
from describeops.solver.scheduler import _INTER_DRAFT_PADDING_SEC
from describeops.stages import s10_tts, s11_mux

lock = threading.RLock()
render_lock = threading.Lock()
voice_lock = threading.Lock()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def revision(folder: Path) -> str:
    digest = hashlib.sha256()
    for name in ("schedule.json", "review_preferences.jsonl", "gaps.json"):
        path = folder / name
        if path.exists():
            digest.update(path.read_bytes())
    return digest.hexdigest()


def decisions(folder: Path) -> dict:
    path = folder / "review_preferences.jsonl"
    if not path.exists():
        return {}
    records = (
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    )
    return {row["shot_index"]: row for row in records}


def lines(folder: Path) -> list[dict]:
    originals = read(folder / "schedule.json")["placements"]
    latest = decisions(folder)
    rows = []
    for original in originals:
        item = latest.get(original["shot_index"], {})
        rows.append(
            {
                **original,
                "review_action": item.get("action"),
                "review_edited_text": item.get("edited_text"),
                "start": item.get("start", original["start"]),
                "duration": item.get("duration", original["duration"]),
                "gap_class": item.get("gap_class", original["gap_class"]),
            }
        )
    for index, item in latest.items():
        if item.get("custom"):
            rows.append(
                {
                    **item,
                    "text": item["original_text"],
                    "merged_shot_indices": None,
                    "repairs_applied": [],
                    "review_action": item["action"],
                    "review_edited_text": item.get("edited_text"),
                }
            )
    return sorted(rows, key=lambda row: (row["start"], row["shot_index"]))


def check(folder: Path, index: int, start: float, duration: float) -> str:
    end = start + duration
    gaps = read(folder / "gaps.json")
    gap = next(
        (
            g
            for g in gaps["gaps"]
            if g["class"] in ("clear", "music")
            and g["start"] <= start + 1e-9
            and end <= g["end"] + 1e-9
        ),
        None,
    )
    if not gap or start < 0 or end > gaps["duration_sec"]:
        raise ValueError(
            f"Voice needs {duration:.2f}s. Shorten the line or move it inside a clear or music gap."
        )
    for other in lines(folder):
        if other["shot_index"] == index or other["review_action"] == "reject":
            continue
        if (
            start < other["start"] + other["duration"] + _INTER_DRAFT_PADDING_SEC - 1e-9
            and end + _INTER_DRAFT_PADDING_SEC > other["start"] + 1e-9
        ):
            raise ValueError(
                f"Leave a 0.25s pause around the line at {other['start']:.2f}s."
            )
    return gap["class"]


def audition(folder: Path, text: str) -> tuple[str, float]:
    key = hashlib.sha256(text.encode()).hexdigest()
    path = folder / "auditions" / f"{key}.wav"
    with voice_lock:
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            tmp = path.with_suffix(".tmp.wav")
            tts.synthesize_to_file(text, tmp)
            tmp.replace(path)
        with wave.open(str(path), "rb") as audio:
            return key, audio.getnframes() / audio.getframerate()


def snapshot(folder: Path, expected: str, final: bool) -> dict:
    if revision(folder) != expected:
        raise ValueError("Review changed. Reload before rendering.")
    schedule = read(folder / "schedule.json")
    rows = lines(folder)
    if final and any(not row["review_action"] for row in rows):
        raise ValueError("Review every remaining line before export.")
    schedule["placements"] = [
        {**row, "text": row["review_edited_text"] or row["text"]}
        for row in rows
        if row["review_action"] != "reject"
    ]
    if not schedule["placements"]:
        raise ValueError("Add or restore a narration line first.")
    return schedule


def render(folder: Path, expected: str, final: bool) -> str:
    """Render a private revision. Publish only after WAV validation and mux succeed."""
    with render_lock:
        with lock:
            schedule = snapshot(folder, expected, final)
        target = folder / "renders" / expected
        if not (target / "ready").exists():
            source = Path(schedule["source_path"])
            manifest = folder / "run.json"
            if manifest.exists():
                with source.open("rb") as file:
                    if (
                        hashlib.file_digest(file, "sha256").hexdigest()
                        != read(manifest)["project_id"]
                    ):
                        raise ValueError("Source changed. Upload it as a new project.")
            target.mkdir(parents=True, exist_ok=True)
            for name in ("gaps.json", "captions.srt"):
                if (folder / name).is_file():
                    shutil.copyfile(folder / name, target / name)
            (target / "schedule.json").write_text(json.dumps(schedule, indent=2))
            with voice_lock:
                s10_tts.run(target)
            s11_mux.run(target)
            # Browsers typically select only the first track. Remux the actual AD mix for preview.
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    str(target / "output.mp4"),
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a:1",
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(target / "preview.mp4"),
                ],
                check=True,
            )
            (target / "ready").touch()
        with lock:
            if expected != revision(folder):
                raise ValueError("Review changed during render. Render again.")
            if final:
                tmp = folder / f"{uuid.uuid4()}.tmp"
                shutil.copyfile(target / "schedule.json", tmp)
                tmp.replace(folder / "reviewed_schedule.json")
                (target / "approved").touch()
        return expected
