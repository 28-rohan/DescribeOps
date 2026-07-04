import shutil
import subprocess
from pathlib import Path

import pytest
import silero_vad

from describeops.stages import s01_ingest, s04_vad

FFMPEG_AVAILABLE = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None

pytestmark = pytest.mark.skipif(
    not FFMPEG_AVAILABLE, reason="ffmpeg/ffprobe not installed"
)

FAKE_TIMESTAMPS = [
    {"start": 0.5, "end": 1.75},
    {"start": 2.5, "end": 3.9},
]


def _patch_silero(monkeypatch):
    monkeypatch.setattr(silero_vad, "load_silero_vad", lambda: object())
    monkeypatch.setattr(silero_vad, "read_audio", lambda path, sampling_rate=16000: "FAKE_AUDIO")
    monkeypatch.setattr(
        silero_vad,
        "get_speech_timestamps",
        lambda audio, model, **kwargs: FAKE_TIMESTAMPS,
    )


def _make_video_with_audio(path: Path, duration: float = 4.0) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=duration={duration}:size=320x240:rate=25",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:duration={duration}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        str(path),
    ]
    subprocess.run(cmd, capture_output=True, check=True)


def _make_video_without_audio(path: Path, duration: float = 3.0) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=duration={duration}:size=320x240:rate=25",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(path),
    ]
    subprocess.run(cmd, capture_output=True, check=True)


@pytest.fixture
def ingested_run_with_audio(tmp_path):
    video_path = tmp_path / "clip.mp4"
    _make_video_with_audio(video_path)
    run_dir = tmp_path / "run"
    s01_ingest.run(video_path, run_dir)
    return run_dir


@pytest.fixture
def ingested_run_without_audio(tmp_path):
    video_path = tmp_path / "clip_silent.mp4"
    _make_video_without_audio(video_path)
    run_dir = tmp_path / "run"
    s01_ingest.run(video_path, run_dir)
    return run_dir


def test_vad_produces_expected_schema(ingested_run_with_audio, monkeypatch):
    _patch_silero(monkeypatch)

    speech_map = s04_vad.run(ingested_run_with_audio)

    assert speech_map["time_resolution_sec"] == 0.01
    assert speech_map["duration_sec"] == pytest.approx(4.0, abs=0.2)
    assert speech_map["speech_regions"] == [
        {"start": 0.5, "end": 1.75},
        {"start": 2.5, "end": 3.9},
    ]
    for region in speech_map["speech_regions"]:
        assert isinstance(region["start"], float)
        assert isinstance(region["end"], float)
        assert region["start"] < region["end"]

    speech_map_json_path = ingested_run_with_audio / "speech_map.json"
    assert speech_map_json_path.is_file()


def test_vad_no_audio_raises(ingested_run_without_audio, monkeypatch):
    _patch_silero(monkeypatch)

    with pytest.raises(s04_vad.VADError):
        s04_vad.run(ingested_run_without_audio)


def test_vad_missing_media_json_raises(tmp_path, monkeypatch):
    _patch_silero(monkeypatch)

    with pytest.raises(FileNotFoundError):
        s04_vad.run(tmp_path / "run")


def test_vad_is_rerunnable(ingested_run_with_audio, monkeypatch):
    _patch_silero(monkeypatch)

    first = s04_vad.run(ingested_run_with_audio)
    second = s04_vad.run(ingested_run_with_audio)

    assert first == second
