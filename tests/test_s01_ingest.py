import shutil
import subprocess
from pathlib import Path

import pytest

from describeops.stages import s01_ingest

FFMPEG_AVAILABLE = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None

pytestmark = pytest.mark.skipif(
    not FFMPEG_AVAILABLE, reason="ffmpeg/ffprobe not installed"
)


def _make_synthetic_video(
    path: Path, duration: float = 5.0, with_audio: bool = True
) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=duration={duration}:size=320x240:rate=25",
    ]
    if with_audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if with_audio:
        cmd += ["-c:a", "aac"]
    cmd += [str(path)]
    subprocess.run(cmd, capture_output=True, check=True)


@pytest.fixture
def synthetic_video(tmp_path):
    video_path = tmp_path / "clip.mp4"
    _make_synthetic_video(video_path, duration=5.0, with_audio=True)
    return video_path


@pytest.fixture
def synthetic_video_no_audio(tmp_path):
    video_path = tmp_path / "clip_silent.mp4"
    _make_synthetic_video(video_path, duration=3.0, with_audio=False)
    return video_path


def test_ingest_produces_expected_schema(synthetic_video, tmp_path):
    run_dir = tmp_path / "run"
    media = s01_ingest.run(synthetic_video, run_dir, frame_interval_sec=1.0)

    assert media["video_id"] == "clip"
    assert media["source_path"] == str(synthetic_video.resolve())
    assert media["duration_sec"] == pytest.approx(5.0, abs=0.2)
    assert media["width"] == 320
    assert media["height"] == 240
    assert media["fps"] == pytest.approx(25.0, abs=0.1)
    assert media["has_audio"] is True
    assert media["audio_codec"] is not None
    assert media["audio_sample_rate"] is not None
    assert media["frame_interval_sec"] == 1.0

    audio_path = Path(media["audio_path"])
    assert audio_path.is_file()
    assert audio_path.name == "audio.wav"

    frames_dir = Path(media["frames_dir"])
    assert frames_dir.is_dir()
    assert len(media["frames"]) >= 4
    for frame in media["frames"]:
        assert Path(frame["path"]).is_file()
        assert isinstance(frame["time"], float)

    media_json_path = run_dir / "media.json"
    assert media_json_path.is_file()


def test_ingest_video_without_audio(synthetic_video_no_audio, tmp_path):
    run_dir = tmp_path / "run"
    media = s01_ingest.run(synthetic_video_no_audio, run_dir, frame_interval_sec=1.0)

    assert media["has_audio"] is False
    assert media["audio_codec"] is None
    assert media["audio_sample_rate"] is None
    assert media["audio_path"] is None
    assert not (run_dir / "audio.wav").exists()
    assert len(media["frames"]) >= 2


def test_ingest_missing_video_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        s01_ingest.run(tmp_path / "does_not_exist.mp4", tmp_path / "run")


def test_ingest_is_rerunnable(synthetic_video, tmp_path):
    run_dir = tmp_path / "run"
    first = s01_ingest.run(synthetic_video, run_dir, frame_interval_sec=1.0)
    second = s01_ingest.run(synthetic_video, run_dir, frame_interval_sec=1.0)

    assert first == second
    assert len(list(Path(first["frames_dir"]).glob("frame_*.jpg"))) == len(
        first["frames"]
    )


def test_video_only_cli_bed_survives_export(synthetic_video_no_audio, tmp_path):
    import json
    import wave

    from describeops.stages import s11_mux

    folder = tmp_path / "run"
    media = s01_ingest.run(synthetic_video_no_audio, folder, fill_silence=True)
    assert not media["has_audio"] and media["synthetic_silence"]
    with wave.open(media["audio_path"]) as wav:
        assert wav.getnframes() == 48000
        assert not any(wav.readframes(48000))
    voice = folder / "test.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    "sine=frequency=500:duration=1", str(voice)], check=True)
    (folder / "gaps.json").write_text(json.dumps({
        "audio_path": media["audio_path"], "duration_sec": 3, "synthetic_silence": True,
        "gaps": [{"class": "clear", "start": .15, "end": 2.85}],
    }))
    (folder / "ad_audio.json").write_text(json.dumps({
        "source_path": media["source_path"], "video_id": "test",
        "clips": [{"shot_index": 0, "audio_path": str(voice), "start": .5}],
    }))
    output = s11_mux.run(folder)
    for stream in (0, 1):
        audio = subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", output["output_path"],
            "-map", f"0:a:{stream}", "-f", "s16le", "-",
        ])
        assert len(audio) > 0 and any(audio) == bool(stream)
