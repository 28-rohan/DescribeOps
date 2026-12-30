import shutil
import subprocess
from pathlib import Path

import pytest
import whisperx

from describeops.stages import s01_ingest, s03_asr

FFMPEG_AVAILABLE = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None

pytestmark = pytest.mark.skipif(
    not FFMPEG_AVAILABLE, reason="ffmpeg/ffprobe not installed"
)

FAKE_TRANSCRIBE_RESULT = {
    "language": "en",
    "segments": [
        {"start": 0.0, "end": 2.0, "text": " hello world"},
        {"start": 2.0, "end": 4.0, "text": " second segment"},
    ],
}

FAKE_ALIGNED_RESULT = {
    "segments": [
        {
            "start": 0.0,
            "end": 2.0,
            "text": "hello world",
            "words": [
                {"word": "hello", "start": 0.0, "end": 0.5, "score": 0.9},
                {"word": "world", "start": 0.6, "end": 1.0, "score": 0.85},
            ],
        },
        {
            "start": 2.0,
            "end": 4.0,
            "text": "second segment",
            "words": [
                {"word": "second", "start": 2.0, "end": 2.4, "score": 0.8},
                # "segment" is intentionally left unaligned (no start/end),
                # matching WhisperX's real behavior for stray tokens.
                {"word": "segment"},
            ],
        },
    ],
}


class _FakeModel:
    def transcribe(self, audio, batch_size=16):
        return FAKE_TRANSCRIBE_RESULT


def _patch_whisperx(monkeypatch):
    monkeypatch.setattr(whisperx, "load_model", lambda *a, **kw: _FakeModel())
    monkeypatch.setattr(whisperx, "load_audio", lambda path: "FAKE_AUDIO")
    monkeypatch.setattr(
        whisperx, "load_align_model", lambda language_code, device: (object(), object())
    )
    monkeypatch.setattr(
        whisperx,
        "align",
        lambda segments, align_model, metadata, audio, device: FAKE_ALIGNED_RESULT,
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


def test_asr_produces_expected_schema(ingested_run_with_audio, monkeypatch):
    _patch_whisperx(monkeypatch)

    transcript = s03_asr.run(ingested_run_with_audio, model_name="tiny")

    assert transcript["language"] == "en"
    assert transcript["model"] == "tiny"
    assert len(transcript["segments"]) == 2
    assert transcript["segments"][0]["text"] == "hello world"

    # "segment" (no start/end) must be dropped from the flattened list.
    assert [w["word"] for w in transcript["words"]] == ["hello", "world", "second"]
    for w in transcript["words"]:
        assert isinstance(w["start"], float)
        assert isinstance(w["end"], float)

    # but it's still present in the segment's own words list.
    assert [w["word"] for w in transcript["segments"][1]["words"]] == ["second"]

    transcript_json_path = ingested_run_with_audio / "transcript.json"
    assert transcript_json_path.is_file()

    captions_path = Path(transcript["captions_path"])
    assert captions_path.is_file()
    srt_text = captions_path.read_text()
    assert "00:00:00,000 --> 00:00:02,000" in srt_text
    assert "hello world" in srt_text
    assert "second segment" in srt_text


def test_asr_no_audio_raises(ingested_run_without_audio, monkeypatch):
    _patch_whisperx(monkeypatch)

    with pytest.raises(s03_asr.ASRError):
        s03_asr.run(ingested_run_without_audio)


def test_asr_missing_media_json_raises(tmp_path, monkeypatch):
    _patch_whisperx(monkeypatch)

    with pytest.raises(FileNotFoundError):
        s03_asr.run(tmp_path / "run")


def test_asr_is_rerunnable(ingested_run_with_audio, monkeypatch):
    _patch_whisperx(monkeypatch)

    first = s03_asr.run(ingested_run_with_audio, model_name="tiny")
    second = s03_asr.run(ingested_run_with_audio, model_name="tiny")

    assert first == second

def test_empty_transcript_needs_no_alignment(ingested_run_with_audio, monkeypatch):
    _patch_whisperx(monkeypatch)
    monkeypatch.setattr(_FakeModel, "transcribe", lambda *a, **k: {"segments": [], "language": "en"})
    monkeypatch.setattr(whisperx, "load_align_model", lambda **k: pytest.fail("unexpected alignment"))
    assert not s03_asr.run(ingested_run_with_audio)["words"]


def test_auto_speech_falls_back_to_cpu(ingested_run_with_audio, monkeypatch):
    _patch_whisperx(monkeypatch)
    monkeypatch.setattr(s03_asr, "_gpu_speech", lambda name: True)
    tried = []

    def transcribe(module, name, audio, device, compute_type):
        tried.append((device, compute_type))
        if device == "cuda":
            raise RuntimeError("not enough device memory")
        return FAKE_TRANSCRIBE_RESULT

    monkeypatch.setattr(s03_asr, "_transcribe", transcribe)
    with pytest.warns(UserWarning, match="retrying on CPU"):
        result = s03_asr.run(ingested_run_with_audio)
    assert result["asr_device"] == "cpu"
    assert tried == [("cuda", "int8_float16"), ("cpu", "int8")]
