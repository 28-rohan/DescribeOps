import json
import shutil
import subprocess

import pytest

from describeops.stages import s11_mux

FFMPEG_AVAILABLE = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None

pytestmark = pytest.mark.skipif(
    not FFMPEG_AVAILABLE, reason="ffmpeg/ffprobe not installed"
)


def _make_video_with_audio(path, duration=5.0):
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


def _make_clip(path, duration=1.0):
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=880:duration={duration}",
        "-ac",
        "1",
        "-ar",
        "24000",
        str(path),
    ]
    subprocess.run(cmd, capture_output=True, check=True)


def _probe_streams(path):
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(result.stdout)["streams"]


@pytest.fixture
def run_dir_with_clips(tmp_path):
    video_path = tmp_path / "clip.mp4"
    _make_video_with_audio(video_path, duration=5.0)

    (tmp_path / "gaps.json").write_text(json.dumps({
        "duration_sec": 5.0,
        "gaps": [{"start": 0.15, "end": 4.85, "class": "clear"}],
    }))
    clip0_path = tmp_path / "clip0.wav"
    clip1_path = tmp_path / "clip1.wav"
    _make_clip(clip0_path, duration=1.0)
    _make_clip(clip1_path, duration=0.8)

    ad_audio = {
        "video_id": "demo",
        "source_path": str(video_path),
        "audio_dir": str(tmp_path),
        "clips": [
            {
                "shot_index": 0,
                "text": "first clip",
                "audio_path": str(clip0_path),
                "start": 1.0,
                "expected_duration": 1.0,
                "actual_duration": 1.0,
                "gap_class": "clear",
                "merged_shot_indices": None,
            },
            {
                "shot_index": 1,
                "text": "second clip",
                "audio_path": str(clip1_path),
                "start": 3.0,
                "expected_duration": 0.8,
                "actual_duration": 0.8,
                "gap_class": "music",
                "merged_shot_indices": None,
            },
        ],
        "duration_mismatches": [],
    }
    (tmp_path / "ad_audio.json").write_text(json.dumps(ad_audio))
    return tmp_path


def test_mux_produces_playable_output_with_ad_track_and_captions(run_dir_with_clips):
    (run_dir_with_clips / "captions.srt").write_text(
        "1\n00:00:01,000 --> 00:00:02,000\nHello there\n"
    )

    result = s11_mux.run(run_dir_with_clips)

    assert result["has_ad_track"] is True
    assert result["num_ad_clips"] == 2
    assert result["captions_path"] is not None

    output_path = run_dir_with_clips / "output.mp4"
    assert output_path.is_file()

    streams = _probe_streams(output_path)
    kinds = [s["codec_type"] for s in streams]
    assert kinds.count("video") == 1
    assert kinds.count("audio") == 2
    assert kinds.count("subtitle") == 1
    assert [s["tags"]["handler_name"] for s in streams if s["codec_type"] == "audio"] == [
        "Original Audio", "Audio Description"
    ]


def test_mux_without_captions_skips_subtitle_stream(run_dir_with_clips):
    result = s11_mux.run(run_dir_with_clips)

    assert result["captions_path"] is None

    streams = _probe_streams(run_dir_with_clips / "output.mp4")
    kinds = [s["codec_type"] for s in streams]
    assert "subtitle" not in kinds
    assert kinds.count("audio") == 2


def test_mux_with_no_clips_produces_single_audio_stream(tmp_path):
    video_path = tmp_path / "clip.mp4"
    _make_video_with_audio(video_path, duration=3.0)

    ad_audio = {
        "video_id": "demo",
        "source_path": str(video_path),
        "audio_dir": str(tmp_path),
        "clips": [],
        "duration_mismatches": [],
    }
    (tmp_path / "ad_audio.json").write_text(json.dumps(ad_audio))

    result = s11_mux.run(tmp_path)

    assert result["has_ad_track"] is False
    assert result["num_ad_clips"] == 0

    streams = _probe_streams(tmp_path / "output.mp4")
    kinds = [s["codec_type"] for s in streams]
    assert kinds.count("audio") == 1
    assert kinds.count("video") == 1


def test_mux_missing_ad_audio_json_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        s11_mux.run(tmp_path)


def test_mux_missing_source_video_raises(tmp_path):
    ad_audio = {
        "video_id": "demo",
        "source_path": str(tmp_path / "does_not_exist.mp4"),
        "audio_dir": str(tmp_path),
        "clips": [],
        "duration_mismatches": [],
    }
    (tmp_path / "ad_audio.json").write_text(json.dumps(ad_audio))

    with pytest.raises(FileNotFoundError):
        s11_mux.run(tmp_path)


def test_mux_is_rerunnable(run_dir_with_clips):
    first = s11_mux.run(run_dir_with_clips)
    second = s11_mux.run(run_dir_with_clips)

    assert first == second


@pytest.mark.parametrize("start,reason", [(2.1, "pause"), (4.3, "exceeds"), (4.1, "safe gaps")])
def test_mux_blocks_unsafe_rendered_audio(run_dir_with_clips, start, reason):
    path = run_dir_with_clips / "ad_audio.json"
    data = json.loads(path.read_text())
    data["clips"][1].update(start=start, actual_duration=0.01)
    path.write_text(json.dumps(data))
    with pytest.raises(s11_mux.MuxError, match=reason):
        s11_mux.run(run_dir_with_clips)
    assert not (run_dir_with_clips / "output.mp4").exists()


def test_long_mix_preserves_offsets_and_samples(tmp_path):
    import wave

    clips = []
    for i, start in enumerate([0.125, 2.3736]):
        path = tmp_path / f"{i}.wav"
        with wave.open(str(path), "wb") as audio:
            audio.setparams((1, 2, 1000, 0, "NONE", "not compressed"))
            audio.writeframes(bytes([i+1, 0]) * 10)
        clips.append({"start": start, "audio_path": str(path)})
    single = s11_mux._narration_mix(clips[::-1], tmp_path / "mix.wav")
    assert len(single) == 1 and single[0]["start"] == 0
    with wave.open(single[0]["audio_path"]) as audio:
        assert audio.getnframes() == 2384
        assert audio.readframes(125) == bytes(250)
        assert audio.readframes(10) == bytes([1, 0]) * 10
        assert audio.readframes(2239) == bytes(4478)
        assert audio.readframes(10) == bytes([2, 0]) * 10
