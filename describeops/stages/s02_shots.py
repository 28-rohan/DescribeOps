"""S2 — shots.

Reads S1's `media.json`, runs PySceneDetect (`ContentDetector`) over the
source video to find shot boundaries, and extracts ordered samples within each shot.
The midpoint remains available as a standalone keyframe. Writes `shots.json`
into the run directory, alongside a `shot_keyframes/` directory.

Input: `run_dir/media.json`, as written by `s01_ingest.run`.

Output JSON (`shots.json`), all timestamps float seconds from video start::

    {
        "video_id": str,
        "source_path": str,
        "num_shots": int,
        "keyframes_dir": str,
        "shots": [
            {
                "shot_index": int,
                "start": float,
                "end": float,
                "duration": float,
                "keyframe_path": str,
                "frame_paths": [str], "sample_times": [float]
            }
        ]
    }

If PySceneDetect finds no cuts (e.g. a single continuous shot), the whole
video is emitted as one shot spanning `media.json`'s `duration_sec`.

Re-running `run()` overwrites shots.json and shot_keyframes/ in place —
this stage is idempotent and safe to re-run via `describeops run
--from-stage 2`.
"""

from __future__ import annotations

import json
import math
import statistics
import shutil
from pathlib import Path
from typing import Any

import cv2
from scenedetect import ContentDetector, detect

from describeops.stages._ffmpeg import run_cmd


class ShotDetectionError(RuntimeError):
    """Raised when shot detection or keyframe extraction fails."""


def _detect_scenes(
    video_path: Path, fallback_duration: float
) -> list[tuple[float, float]]:
    scene_list = detect(str(video_path), ContentDetector())
    if not scene_list:
        return [(0.0, fallback_duration)]
    shots = [(start.seconds, end.seconds) for start, end in scene_list]
    # ContentDetector can leave a flash-length tail at EOF. Keep its time
    # in the preceding narration window instead of narrating it in isolation.
    if len(shots) > 1 and shots[-1][1] - shots[-1][0] < 0.25:
        shots[-2:] = [(shots[-2][0], shots[-1][1])]
    return shots


def _extract_keyframe(video_path: Path, time_sec: float, output_path: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        f"{time_sec:.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        str(output_path),
    ]
    result = run_cmd(cmd)
    if result.returncode != 0:
        raise ShotDetectionError(
            f"keyframe extraction failed at {time_sec}s for {video_path}: "
            f"{result.stderr}"
        )


def _long_windows(video_path: Path, scenes: list[tuple[float, float]], fps: float):
    """Recover high-contrast monochrome cuts and cap narration windows at 20 s."""
    if all(end - start <= 20 for start, end in scenes):
        return scenes
    windows = []
    capture = cv2.VideoCapture(str(video_path))
    try:
        for start, end in scenes:
            if end - start <= 20:
                windows.append((start, end))
                continue
            scores = []
            previous = None
            step = max(1, round(fps / 3))
            if capture.set(cv2.CAP_PROP_POS_MSEC, 1000 * start):
                for i in range(int((end - start) * fps)):
                    if not capture.grab():
                        break
                    if i % step:
                        continue
                    ok, image = capture.retrieve()
                    if not ok:
                        break
                    thumb = cv2.cvtColor(cv2.resize(image, (64, 36)), cv2.COLOR_BGR2GRAY)
                    if previous is not None:
                        scores.append((float(cv2.absdiff(thumb, previous).mean()), start + i / fps))
                    previous = thumb
            cuts = _cut_points(scores, start, end)
            for left, right in zip(cuts, cuts[1:]):
                count = math.ceil((right - left) / 20)
                points = [left + (right - left) * i / count for i in range(count)] + [right]
                windows.extend(zip(points, points[1:]))
    finally:
        capture.release()
    return windows


def _cut_points(scores: list[tuple[float, float]], start: float, end: float) -> list[float]:
    if not scores:
        return [start, end]
    threshold = max(32.0, 3.5 * statistics.median(score for score, _ in scores))
    cuts = [start, end]
    for score, t in sorted(scores, reverse=True):
        if score < threshold:
            break
        if all(abs(t - other) >= 1.0 for other in cuts):
            cuts.append(t)
    return sorted(cuts)


def _samples(start: float, end: float, fps: float) -> list[float]:
    # Stay off cut boundaries and bound the image budget.
    span = end - start
    count = 1 if span * fps < 4 else 5 if span >= 10 else 3
    return [start + span * (i + 0.5) / count for i in range(count)]


def run(run_dir: str | Path) -> dict[str, Any]:
    """Detect shots in the ingested video and extract chronological samples.

    Args:
        run_dir: run directory containing `media.json` (from S1 ingest).

    Returns:
        The shots.json dict (also written to `run_dir/shots.json`).
    """
    run_dir = Path(run_dir)
    media_json_path = run_dir / "media.json"
    if not media_json_path.is_file():
        raise FileNotFoundError(
            f"media.json not found in {run_dir}; run S1 ingest first"
        )

    media = json.loads(media_json_path.read_text())
    video_path = Path(media["source_path"])
    if not video_path.is_file():
        raise FileNotFoundError(f"source video not found: {video_path}")

    scenes = _detect_scenes(video_path, media["duration_sec"])
    scenes = _long_windows(video_path, scenes, media["fps"])

    keyframes_dir = run_dir / "shot_keyframes"
    if keyframes_dir.exists():
        shutil.rmtree(keyframes_dir)
    keyframes_dir.mkdir(parents=True)

    shots = []
    capture = cv2.VideoCapture(str(video_path))
    try:
        for i, (start, end) in enumerate(scenes):
            times = _samples(start, end, media["fps"])
            if len(times) == 5 or (len(times) == 3 and end - start >= 4):
                from describeops.stages.evidence import dense_enabled

                if dense_enabled():
                    times = [start + (end - start) * (j + .5) / 9 for j in range(9)]
            paths = []
            for j, t in enumerate(times):
                middle = j == len(times) // 2
                dest = keyframes_dir / (f"shot_{i:04d}.jpg" if middle else f"sample_{i:04d}_{j}.jpg")
                ok, frame = (capture.read() if capture.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
                             else (False, None))
                if ok:
                    encoded, jpeg = cv2.imencode(".jpg", frame)
                    if not encoded:
                        raise ShotDetectionError(f"Cannot encode frame at {t}s")
                    dest.write_bytes(jpeg.tobytes())
                else:
                    _extract_keyframe(video_path, t, dest)
                if not dest.is_file():
                    raise ShotDetectionError(f"Missing frame at {t}s")
                paths.append(str(dest))
            shots.append({
                "shot_index": i, "start": start, "end": end, "duration": end - start,
                "keyframe_path": paths[len(paths) // 2], "frame_paths": paths, "sample_times": times,
            })
    finally:
        capture.release()

    result: dict[str, Any] = {
        "video_id": media["video_id"],
        "source_path": str(video_path),
        "num_shots": len(shots),
        "keyframes_dir": str(keyframes_dir),
        "shots": shots,
    }

    (run_dir / "shots.json").write_text(json.dumps(result, indent=2))

    return result
