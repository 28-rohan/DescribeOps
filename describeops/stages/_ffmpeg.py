"""Shared subprocess helper for ffmpeg/ffprobe calls used by ingest stages."""

from __future__ import annotations

import subprocess


def run_cmd(cmd: list[str]) -> subprocess.CompletedProcess:
    """Run a command, printing it (and stderr) on failure."""
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"command failed: {' '.join(cmd)}")
        print(result.stderr)
    return result
