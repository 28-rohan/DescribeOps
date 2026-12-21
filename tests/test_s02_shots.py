import shutil
import subprocess
from pathlib import Path

import pytest

from describeops.stages import s01_ingest, s02_shots

FFMPEG_AVAILABLE = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None

pytestmark = pytest.mark.skipif(
    not FFMPEG_AVAILABLE, reason="ffmpeg/ffprobe not installed"
)


def _make_two_shot_video(path: Path) -> None:
    """A 4s clip with a hard cut at t=2s (red -> blue), for scene detection."""
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=red:s=320x240:d=2:r=25",
        "-f",
        "lavfi",
        "-i",
        "color=c=blue:s=320x240:d=2:r=25",
        "-filter_complex",
        "[0:v][1:v]concat=n=2:v=1:a=0[v]",
        "-map",
        "[v]",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(path),
    ]
    subprocess.run(cmd, capture_output=True, check=True)


def _make_single_shot_video(path: Path, duration: float = 3.0) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=green:s=320x240:d={duration}:r=25",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(path),
    ]
    subprocess.run(cmd, capture_output=True, check=True)


@pytest.fixture
def ingested_two_shot_run(tmp_path):
    video_path = tmp_path / "two_shot.mp4"
    _make_two_shot_video(video_path)
    run_dir = tmp_path / "run"
    s01_ingest.run(video_path, run_dir)
    return run_dir


@pytest.fixture
def ingested_single_shot_run(tmp_path):
    video_path = tmp_path / "single_shot.mp4"
    _make_single_shot_video(video_path, duration=3.0)
    run_dir = tmp_path / "run"
    s01_ingest.run(video_path, run_dir)
    return run_dir


def test_shots_detects_cut_boundary(ingested_two_shot_run):
    shots = s02_shots.run(ingested_two_shot_run)

    assert shots["num_shots"] == 2
    assert shots["shots"][0]["shot_index"] == 0
    assert shots["shots"][0]["start"] == pytest.approx(0.0, abs=0.05)
    assert shots["shots"][0]["end"] == pytest.approx(2.0, abs=0.2)
    assert shots["shots"][1]["start"] == pytest.approx(2.0, abs=0.2)
    assert shots["shots"][1]["end"] == pytest.approx(4.0, abs=0.2)

    for shot in shots["shots"]:
        assert shot["duration"] == pytest.approx(shot["end"] - shot["start"])
        assert Path(shot["keyframe_path"]).is_file()

    shots_json_path = ingested_two_shot_run / "shots.json"
    assert shots_json_path.is_file()


def test_shots_single_shot_video(ingested_single_shot_run):
    shots = s02_shots.run(ingested_single_shot_run)

    assert shots["num_shots"] == 1
    shot = shots["shots"][0]
    assert shot["start"] == pytest.approx(0.0, abs=0.05)
    assert shot["end"] == pytest.approx(3.0, abs=0.2)
    assert Path(shot["keyframe_path"]).is_file()


def test_shots_missing_media_json_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        s02_shots.run(tmp_path / "run")


def test_shots_is_rerunnable(ingested_two_shot_run):
    first = s02_shots.run(ingested_two_shot_run)
    second = s02_shots.run(ingested_two_shot_run)

    assert first == second
    assert len(
        list(Path(first["keyframes_dir"]).glob("shot_*.jpg"))
    ) == first["num_shots"]

def test_temporal_sampling_is_bounded_and_ordered(ingested_two_shot_run):
    shots = s02_shots.run(ingested_two_shot_run)["shots"]
    for shot in shots:
        times = shot["sample_times"]
        assert len(times) == 3 and times == sorted(set(times))
        assert shot["start"] < min(times) < max(times) < shot["end"]
        assert all(Path(p).is_file() for p in shot["frame_paths"])
        assert shot["keyframe_path"] == shot["frame_paths"][1]
    assert len(s02_shots._samples(2, 2.05, 24)) == 1
    assert len(s02_shots._samples(2, 120, 24)) == 5


@pytest.mark.parametrize("cut, count", [(7.85, 1), (7.5, 2)])
def test_short_trailing_flash_retains_full_duration(monkeypatch, cut, count):
    from types import SimpleNamespace

    start, middle, end = [SimpleNamespace(seconds=s) for s in (0, cut, 8)]
    monkeypatch.setattr(s02_shots, "detect", lambda *args: [(start, middle), (middle, end)])
    shots = s02_shots._detect_scenes(Path("test.mp4"), 8)
    assert len(shots) == count
    assert shots[0][0] == 0 and shots[-1][1] == 8
