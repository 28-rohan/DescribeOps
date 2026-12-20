import json
import shutil
import subprocess
from pathlib import Path

import pytest
import transformers

from describeops.stages import s01_ingest, s05_gaps

FFMPEG_AVAILABLE = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None

pytestmark = pytest.mark.skipif(
    not FFMPEG_AVAILABLE, reason="ffmpeg/ffprobe not installed"
)


class _FakeClassifier:
    def __init__(self, labels):
        self.labels = labels
        self.calls = []

    def __call__(self, inputs):
        self.calls.append(inputs)
        label = self.labels[len(self.calls) - 1]
        return [{"label": label, "score": 0.9}]


def _patch_transformers(monkeypatch, labels):
    fake_classifier = _FakeClassifier(labels)
    monkeypatch.setattr(
        transformers, "pipeline", lambda task, model=None, device=None: fake_classifier
    )
    return fake_classifier


def _make_video_with_audio(path: Path, duration: float = 10.0) -> None:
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


@pytest.fixture
def run_dir_with_speech_map(tmp_path):
    """duration=10s, speech at [2,3] and [9.5,9.6] -> two usable gaps
    ((0,2) and (3,9.5)) plus one gap ((9.6,10)) that's too short to survive
    padding + the 1.2s minimum."""
    video_path = tmp_path / "clip.mp4"
    _make_video_with_audio(video_path, duration=10.0)
    run_dir = tmp_path / "run"
    media = s01_ingest.run(video_path, run_dir)

    speech_map = {
        "video_id": media["video_id"],
        "source_path": media["source_path"],
        "audio_path": media["audio_path"],
        "duration_sec": media["duration_sec"],
        "time_resolution_sec": 0.01,
        "speech_regions": [
            {"start": 2.0, "end": 3.0},
            {"start": 9.5, "end": 9.6},
        ],
    }
    (run_dir / "speech_map.json").write_text(json.dumps(speech_map))

    transcript = {
        "video_id": media["video_id"],
        "source_path": media["source_path"],
        "audio_path": media["audio_path"],
        "language": "en",
        "model": "test",
        "segments": [],
        "words": [],
        "captions_path": None,
    }
    (run_dir / "transcript.json").write_text(json.dumps(transcript))
    return run_dir


def test_gaps_filters_and_classifies(run_dir_with_speech_map, monkeypatch):
    _patch_transformers(monkeypatch, labels=["Music", "Footsteps"])

    result = s05_gaps.run(run_dir_with_speech_map)

    assert result["padding_sec"] == 0.15
    assert result["min_usable_duration_sec"] == 1.2
    assert len(result["gaps"]) == 2

    gap0 = result["gaps"][0]
    assert gap0["start"] == pytest.approx(0.15)
    assert gap0["end"] == pytest.approx(1.85)
    assert gap0["usable_duration"] == pytest.approx(1.7)
    assert gap0["class"] == "music"
    assert gap0["preference_weight"] == 0.5

    gap1 = result["gaps"][1]
    assert gap1["start"] == pytest.approx(3.15)
    assert gap1["end"] == pytest.approx(9.35)
    assert gap1["usable_duration"] == pytest.approx(6.2)
    assert gap1["class"] == "occupied"
    assert gap1["preference_weight"] == 0.0

    gaps_json_path = run_dir_with_speech_map / "gaps.json"
    assert gaps_json_path.is_file()


@pytest.mark.parametrize(
    "label,expected_class",
    [
        ("Music", "music"),
        ("Song", "music"),
        ("Footsteps", "occupied"),
        ("Telephone bell ringing", "occupied"),
        ("Speech, kids speaking", "clear"),
        ("Silence", "clear"),
        ("Some unmapped label", "clear"),
    ],
)
def test_classify_label_mapping(label, expected_class):
    assert s05_gaps._classify_label(label) == expected_class


def test_gaps_missing_speech_map_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        s05_gaps.run(tmp_path / "run")


def test_gaps_missing_transcript_raises(run_dir_with_speech_map):
    (run_dir_with_speech_map / "transcript.json").unlink()
    with pytest.raises(FileNotFoundError):
        s05_gaps.run(run_dir_with_speech_map)


def test_union_regions_merges_overlapping():
    merged = s05_gaps._union_regions(
        [{"start": 1.0, "end": 2.0}, {"start": 1.5, "end": 3.0}, {"start": 5.0, "end": 6.0}]
    )
    assert merged == [{"start": 1.0, "end": 3.0}, {"start": 5.0, "end": 6.0}]


def test_union_regions_merges_touching():
    merged = s05_gaps._union_regions([{"start": 1.0, "end": 2.0}, {"start": 2.0, "end": 3.0}])
    assert merged == [{"start": 1.0, "end": 3.0}]


def test_asr_word_missed_by_vad_still_blocks_a_gap(run_dir_with_speech_map, monkeypatch):
    # VAD (speech_map) found nothing in [4, 5]; ASR transcribed a word there
    # anyway (the real-world failure mode this fix targets: a brief line
    # buried in loud audio that Silero VAD misses but WhisperX catches).
    transcript_path = run_dir_with_speech_map / "transcript.json"
    transcript = json.loads(transcript_path.read_text())
    transcript["words"] = [{"word": "hey", "start": 4.2, "end": 4.6, "score": 0.9}]
    transcript_path.write_text(json.dumps(transcript))

    # the [3, 4.2] slice of the old gap no longer survives padding/the 1.2s
    # minimum (0.9s usable), so only 2 gaps remain overall -> 2 classifier calls
    _patch_transformers(monkeypatch, labels=["Music", "Footsteps"])

    result = s05_gaps.run(run_dir_with_speech_map)

    # the (3, 9.5) gap must now split around the missed word at [4.2, 4.6]
    starts_ends = [(round(g["start"], 2), round(g["end"], 2)) for g in result["gaps"]]
    assert (0.15, 1.85) in starts_ends  # untouched by the ASR word
    assert not any(start < 4.4 < end for start, end in starts_ends)  # word itself never in a gap


def test_gaps_is_rerunnable(run_dir_with_speech_map, monkeypatch):
    _patch_transformers(monkeypatch, labels=["Music", "Footsteps"])
    first = s05_gaps.run(run_dir_with_speech_map)

    _patch_transformers(monkeypatch, labels=["Music", "Footsteps"])
    second = s05_gaps.run(run_dir_with_speech_map)

    assert first == second
