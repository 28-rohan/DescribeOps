"""S11 — mux.

Reads S10's `ad_audio.json` and muxes the original video with a second,
audio-description audio stream (original audio + narration clips
overlaid at their placed start times, via ffmpeg's `adelay`/`amix`) and
S3's `captions.srt`, producing a single playable `output.mp4` — plan §2
calls this "the demo milestone."

The output carries **two audio streams**, matching how real AD delivery
works (a viewer picks a track in their player): stream 0 is the original
program audio, untouched; stream 1 is the AD-mixed track (original audio
plus narration). Validate the rendered WAV durations against S5 gaps
before muxing. Limit peaks in the mixed stream.

Input: `run_dir/ad_audio.json`, as written by `s10_tts.run`, plus
`run_dir/captions.srt` (from S3), if present.

Output JSON (`mux.json`)::

    {
        "video_id": str,
        "source_path": str,
        "output_path": str,
        "captions_path": str | null,   # null if captions.srt wasn't found
        "num_ad_clips": int,
        "has_ad_track": bool,           # false if there were no clips to overlay
        "ffmpeg_command": [str, ...]
    }

If there are no AD clips at all (every draft was dropped), the output
still gets produced -- original video + audio + captions, just without
a second AD audio stream (nothing to overlay).

Re-running `run()` overwrites output.mp4 and mux.json in place -- this
stage is idempotent and safe to re-run via `describeops run
--from-stage 11`.
"""

from __future__ import annotations

import json
import math
import subprocess
import wave
from pathlib import Path
from typing import Any

from describeops.solver.scheduler import _INTER_DRAFT_PADDING_SEC


class MuxError(RuntimeError):
    """Raised when the ffmpeg mux command fails."""


def _build_ffmpeg_command(
    source_path: Path,
    clips: list[dict[str, Any]],
    captions_path: Path | None,
    output_path: Path,
    silence_path: Path | None = None,
) -> list[str]:
    cmd = ["ffmpeg", "-y", "-i", str(source_path)]

    for clip in clips:
        cmd += ["-i", clip["audio_path"]]

    captions_input_index: int | None = None
    if captions_path is not None:
        captions_input_index = 1 + len(clips)
        cmd += ["-i", str(captions_path)]

    bed = "0:a:0"
    if silence_path is not None:
        bed = f"{1 + len(clips) + int(captions_path is not None)}:a:0"
        cmd += ["-i", str(silence_path)]

    if clips:
        filter_parts = []
        clip_labels = []
        for i, clip in enumerate(clips):
            start_ms = round(clip["start"] * 1000)
            label = f"clip{i}"
            input_index = i + 1
            filter_parts.append(f"[{input_index}:a]adelay={start_ms}:all=1[{label}]")
            clip_labels.append(f"[{label}]")
        filter_parts.append(
            f"{''.join(clip_labels)}amix=inputs={len(clips)}:duration=longest:normalize=0[narration]"
        )
        filter_parts.append(f"[{bed}][narration]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95:level=0:latency=1[ad_audio]")
        cmd += ["-filter_complex", ";".join(filter_parts)]

    cmd += ["-map", "0:v:0", "-map", bed]
    if clips:
        cmd += ["-map", "[ad_audio]"]
    if captions_input_index is not None:
        cmd += ["-map", f"{captions_input_index}:s"]

    cmd += ["-c:v", "copy", "-c:a", "aac"]
    if captions_input_index is not None:
        cmd += ["-c:s", "mov_text"]
    if clips:
        cmd += ["-metadata:s:a:0", "handler_name=Silence" if silence_path else "handler_name=Original Audio"]
        cmd += ["-metadata:s:a:1", "handler_name=Audio Description"]

    cmd += [str(output_path)]
    return cmd


def _validate_audio(run_dir: Path, clips: list[dict[str, Any]]) -> None:
    """Use the same millisecond offsets as adelay and S5's padded ASR/VAD gaps."""
    if not clips:
        return
    gap_map = json.loads((run_dir / "gaps.json").read_text())
    previous_end = None
    for clip in sorted(clips, key=lambda item: item["start"]):
        shot = clip["shot_index"]
        if not math.isfinite(clip["start"]) or clip["start"] < 0:
            raise MuxError(f"Invalid start for shot {shot}")
        start = round(clip["start"] * 1000) / 1000
        with wave.open(clip["audio_path"], "rb") as audio:
            duration = audio.getnframes() / audio.getframerate()
        end = start + duration
        if duration <= 0 or end > gap_map["duration_sec"]:
            raise MuxError(f"Shot {shot} is empty or exceeds the video duration")
        if previous_end is not None and start < previous_end + _INTER_DRAFT_PADDING_SEC - 1e-9:
            raise MuxError(f"Shot {shot} overlaps the preceding narration or its required pause")
        if not any(
            gap["class"] in ("clear", "music")
            and gap["start"] <= start + 1e-9 and end <= gap["end"] + 1e-9
            for gap in gap_map["gaps"]
        ):
            raise MuxError(f"Shot {shot} ({start:.3f}-{end:.3f}s) outside safe gaps, rerun scheduling")
        previous_end = end


def _narration_mix(clips, destination):
    """Assemble validated, non-overlapping PCM without one FFmpeg input per line."""
    fmt = None
    with wave.open(str(destination), "wb") as out:
        for clip in sorted(clips, key=lambda c: c["start"]):
            with wave.open(str(clip["audio_path"]), "rb") as src:
                current = (src.getnchannels(), src.getsampwidth(), src.getframerate())
                if fmt is None:
                    fmt = current
                    out.setparams(src.getparams())
                elif fmt != current:
                    raise MuxError("Inconsistent narration WAV formats. Rerun speech synthesis.")
                channels, width, rate = fmt
                offset = round(round(clip["start"] * 1000) * rate / 1000)
                silence = bytes([128 if width == 1 else 0]) * (channels * width)
                while out.tell() < offset:
                    out.writeframesraw(silence * min(rate, offset - out.tell()))
                out.writeframesraw(src.readframes(src.getnframes()))
    return [{"start": 0, "audio_path": str(destination)}]


def run(run_dir: str | Path) -> dict[str, Any]:
    """Mux the original video with the AD audio track and captions.

    Args:
        run_dir: run directory containing `ad_audio.json` (from S10 tts).

    Returns:
        The mux.json dict (also written to `run_dir/mux.json`).
    """
    run_dir = Path(run_dir)
    ad_audio_path = run_dir / "ad_audio.json"
    if not ad_audio_path.is_file():
        raise FileNotFoundError(f"ad_audio.json not found in {run_dir}; run S10 tts first")

    ad_audio_data = json.loads(ad_audio_path.read_text())
    source_path = Path(ad_audio_data["source_path"])
    if not source_path.is_file():
        raise FileNotFoundError(f"source video not found: {source_path}")

    clips = ad_audio_data["clips"]
    _validate_audio(run_dir, clips)

    captions_path = run_dir / "captions.srt"
    if not captions_path.is_file() or not captions_path.stat().st_size:
        captions_path = None

    output_path = run_dir / "output.mp4"

    gaps_path = run_dir / "gaps.json"
    gaps = json.loads(gaps_path.read_text()) if gaps_path.is_file() else {}
    bed = Path(gaps["audio_path"]) if gaps.get("synthetic_silence") else None
    cmd = _build_ffmpeg_command(source_path, clips, captions_path, output_path, bed)
    # Windows CreateProcess limits the entire command to 32,767 UTF-16 units.
    if clips and len(subprocess.list2cmdline(cmd).encode("utf-16-le")) > 60_000:
        single = _narration_mix(clips, run_dir / "narration.wav")
        cmd = _build_ffmpeg_command(source_path, single, captions_path, output_path, bed)
    partial = output_path.with_suffix(".partial.mp4")
    try:
        result = subprocess.run([*cmd[:-1], str(partial)], capture_output=True, text=True)
        if result.returncode != 0:
            raise MuxError(f"ffmpeg mux failed for {source_path}: {result.stderr}")
        partial.replace(output_path)
    finally:
        partial.unlink(missing_ok=True)

    mux_result: dict[str, Any] = {
        "video_id": ad_audio_data["video_id"],
        "source_path": str(source_path),
        "output_path": str(output_path),
        "captions_path": str(captions_path) if captions_path is not None else None,
        "num_ad_clips": len(clips),
        "has_ad_track": bool(clips),
        "ffmpeg_command": cmd,
    }

    (run_dir / "mux.json").write_text(json.dumps(mux_result, indent=2))

    return mux_result
