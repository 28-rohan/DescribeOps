"""S1 — ingest.

Reads a source video, probes it with ffprobe, extracts a mono 16kHz PCM
audio track, and dumps frames at a fixed time interval (not shot-aware —
shot-aware keyframing is S2's job). Writes `media.json` into the run
directory, alongside `audio.wav` and a `frames/` directory.

Input: a path to a video file (any container ffmpeg can read).

Output JSON (`media.json`), all timestamps float seconds from video start::

    {
        "video_id": str,               # run ID, defaults to filename stem for standalone ingestion
        "source_path": str,            # absolute path to the input video
        "duration_sec": float,
        "width": int,
        "height": int,
        "fps": float,
        "video_codec": str,
        "has_audio": bool,
        "audio_codec": str | null,      # null if has_audio is false
        "audio_sample_rate": int | null,
        "audio_path": str | null,       # path to extracted audio.wav, null if has_audio is false
        "frame_interval_sec": float,
        "frames_dir": str,
        "frames": [
            {"time": float, "path": str}
        ]
    }

Re-running `run()` for the same video_id overwrites media.json, audio.wav,
and frames/ in place — this stage is idempotent and safe to re-run via
`describeops run --from-stage 1`.
"""

from __future__ import annotations

import json
import wave
import shutil
from fractions import Fraction
from pathlib import Path
from typing import Any

from describeops.stages._ffmpeg import run_cmd


class FFProbeError(RuntimeError):
    """Raised when ffprobe fails or returns unexpected data."""


class FFmpegError(RuntimeError):
    """Raised when an ffmpeg extraction command fails."""


def _probe(video_path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    result = run_cmd(cmd)
    if result.returncode != 0:
        raise FFProbeError(f"ffprobe failed on {video_path}: {result.stderr}")
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise FFProbeError(f"ffprobe returned invalid JSON for {video_path}") from exc


def _parse_frame_rate(rate: str) -> float:
    return float(Fraction(rate))


def _extract_media_info(probe: dict[str, Any], video_path: Path) -> dict[str, Any]:
    streams = probe.get("streams", [])
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]

    if not video_streams:
        raise FFProbeError(f"no video stream found in {video_path}")
    video_stream = video_streams[0]

    fmt = probe.get("format", {})
    duration_sec = float(fmt.get("duration", video_stream.get("duration", 0.0)))

    info: dict[str, Any] = {
        "duration_sec": duration_sec,
        "width": int(video_stream["width"]),
        "height": int(video_stream["height"]),
        "fps": _parse_frame_rate(video_stream["r_frame_rate"]),
        "video_codec": video_stream.get("codec_name", "unknown"),
        "has_audio": bool(audio_streams),
        "audio_codec": None,
        "audio_sample_rate": None,
    }

    if audio_streams:
        audio_stream = audio_streams[0]
        info["audio_codec"] = audio_stream.get("codec_name", "unknown")
        info["audio_sample_rate"] = int(audio_stream["sample_rate"])

    return info


def _extract_audio(video_path: Path, audio_path: Path) -> None:
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-acodec",
        "pcm_s16le",
        str(audio_path),
    ]
    result = run_cmd(cmd)
    if result.returncode != 0:
        raise FFmpegError(f"audio extraction failed for {video_path}: {result.stderr}")


def _extract_frames(
    video_path: Path, frames_dir: Path, interval_sec: float
) -> list[dict[str, Any]]:
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vf",
        f"fps=1/{interval_sec}",
        "-start_number",
        "0",
        str(frames_dir / "frame_%06d.jpg"),
    ]
    result = run_cmd(cmd)
    if result.returncode != 0:
        raise FFmpegError(f"frame extraction failed for {video_path}: {result.stderr}")

    frame_paths = sorted(frames_dir.glob("frame_*.jpg"))
    return [
        {"time": i * interval_sec, "path": str(path)}
        for i, path in enumerate(frame_paths)
    ]


def run(
    video_path: str | Path,
    run_dir: str | Path,
    frame_interval_sec: float = 2.0,
    video_id: str | None = None,
    fill_silence: bool = False,
) -> dict[str, Any]:
    """Ingest a source video: probe, extract audio, dump frames, write media.json.

    Args:
        video_path: path to the source video file.
        run_dir: directory to write outputs into (created if missing).
        frame_interval_sec: spacing between dumped frames, in seconds.

    Returns:
        The media.json dict (also written to `run_dir/media.json`).
    """
    video_path = Path(video_path).resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"video not found: {video_path}")

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    probe = _probe(video_path)
    media = _extract_media_info(probe, video_path)

    media["video_id"] = video_id or video_path.stem
    media["source_path"] = str(video_path)
    media["frame_interval_sec"] = frame_interval_sec

    if media["has_audio"]:
        audio_path = run_dir / "audio.wav"
        _extract_audio(video_path, audio_path)
        media["audio_path"] = str(audio_path)
    elif fill_silence:
        # Keep has_audio truthful. Studio and the CLI opt into an aligned bed
        # for genuinely video-only sources, never on decode errors.
        audio_path = run_dir / "silence.wav"
        remaining = round(media["duration_sec"] * 16000)
        with wave.open(str(audio_path), "wb") as bed:
            bed.setparams((1, 2, 16000, 0, "NONE", ""))
            while remaining > 0:
                count = min(remaining, 16000 * 10)
                bed.writeframesraw(bytes(2 * count))
                remaining -= count
        media["audio_path"] = str(audio_path)
        media["synthetic_silence"] = True
    else:
        media["audio_path"] = None

    frames_dir = run_dir / "frames"
    media["frames_dir"] = str(frames_dir)
    media["frames"] = _extract_frames(video_path, frames_dir, frame_interval_sec)

    media_json_path = run_dir / "media.json"
    media_json_path.write_text(json.dumps(media, indent=2))

    return media
