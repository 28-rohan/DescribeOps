"""S2 — shots.

Reads S1's `media.json`, runs PySceneDetect (`ContentDetector`) over the
source video to find shot boundaries, and extracts one representative
keyframe per shot (at the shot's midpoint) via ffmpeg. Writes `shots.json`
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
                "keyframe_path": str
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
import shutil
from pathlib import Path
from typing import Any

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
    return [(start.seconds, end.seconds) for start, end in scene_list]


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


def run(run_dir: str | Path) -> dict[str, Any]:
    """Detect shots in the ingested video and extract one keyframe per shot.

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

    keyframes_dir = run_dir / "shot_keyframes"
    if keyframes_dir.exists():
        shutil.rmtree(keyframes_dir)
    keyframes_dir.mkdir(parents=True)

    shots = []
    for i, (start, end) in enumerate(scenes):
        midpoint = start + (end - start) / 2
        keyframe_path = keyframes_dir / f"shot_{i:04d}.jpg"
        _extract_keyframe(video_path, midpoint, keyframe_path)
        shots.append(
            {
                "shot_index": i,
                "start": start,
                "end": end,
                "duration": end - start,
                "keyframe_path": str(keyframe_path),
            }
        )

    result: dict[str, Any] = {
        "video_id": media["video_id"],
        "source_path": str(video_path),
        "num_shots": len(shots),
        "keyframes_dir": str(keyframes_dir),
        "shots": shots,
    }

    (run_dir / "shots.json").write_text(json.dumps(result, indent=2))

    return result
