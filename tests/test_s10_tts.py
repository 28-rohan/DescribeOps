import json

import pytest

from describeops.audio import tts
from describeops.stages import s10_tts


@pytest.fixture
def run_dir_with_schedule(tmp_path):
    schedule = {
        "video_id": "demo",
        "source_path": "/videos/demo.mp4",
        "placements": [
            {
                "shot_index": 0,
                "text": "A dragon crashes through the roof.",
                "start": 10.0,
                "duration": 3.0,
                "gap_class": "music",
                "merged_shot_indices": None,
                "repairs_applied": [],
            },
            {
                "shot_index": 1,
                "text": "The shepherd stares in disbelief.",
                "start": 15.0,
                "duration": 2.5,
                "gap_class": "clear",
                "merged_shot_indices": [2],
                "repairs_applied": ["merge"],
            },
        ],
        "dropped": [{"shot_index": 3, "reason": "no fitting gap"}],
        "trace": [],
    }
    (tmp_path / "schedule.json").write_text(json.dumps(schedule))
    return tmp_path


def _patch_tts(monkeypatch, durations=None):
    calls = []

    def fake_synthesize_to_file(text, output_path, **kwargs):
        calls.append((text, output_path))
        output_path = type(output_path)(output_path)
        output_path.write_bytes(b"fake wav bytes")
        if durations is not None:
            return durations[len(calls) - 1]
        return 3.0

    monkeypatch.setattr(tts, "synthesize_to_file", fake_synthesize_to_file)
    return calls


def test_tts_renders_only_placed_clips(run_dir_with_schedule, monkeypatch):
    calls = _patch_tts(monkeypatch, durations=[3.0, 2.5])

    result = s10_tts.run(run_dir_with_schedule)

    assert len(calls) == 2  # dropped shot 3 is never synthesized
    assert len(result["clips"]) == 2
    assert result["duration_mismatches"] == []

    clip0 = result["clips"][0]
    assert clip0["shot_index"] == 0
    assert clip0["expected_duration"] == 3.0
    assert clip0["actual_duration"] == 3.0
    assert clip0["start"] == 10.0

    clip1 = result["clips"][1]
    assert clip1["merged_shot_indices"] == [2]

    ad_audio_json_path = run_dir_with_schedule / "ad_audio.json"
    assert ad_audio_json_path.is_file()
    audio_dir = run_dir_with_schedule / "ad_audio"
    assert (audio_dir / "shot_0000.wav").is_file()
    assert (audio_dir / "shot_0001.wav").is_file()


def test_tts_flags_duration_mismatch(run_dir_with_schedule, monkeypatch):
    # expected 3.0/2.5, actual renders drift beyond tolerance
    _patch_tts(monkeypatch, durations=[3.2, 2.5])

    result = s10_tts.run(run_dir_with_schedule)

    assert len(result["duration_mismatches"]) == 1
    mismatch = result["duration_mismatches"][0]
    assert mismatch["shot_index"] == 0
    assert mismatch["expected"] == 3.0
    assert mismatch["actual"] == 3.2
    assert mismatch["delta"] == pytest.approx(0.2)


def test_tts_within_tolerance_not_flagged(run_dir_with_schedule, monkeypatch):
    _patch_tts(monkeypatch, durations=[3.01, 2.5])

    result = s10_tts.run(run_dir_with_schedule)

    assert result["duration_mismatches"] == []


def test_tts_missing_schedule_json_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        s10_tts.run(tmp_path)


def test_tts_is_rerunnable(run_dir_with_schedule, monkeypatch):
    _patch_tts(monkeypatch, durations=[3.0, 2.5])
    first = s10_tts.run(run_dir_with_schedule)

    _patch_tts(monkeypatch, durations=[3.0, 2.5])
    second = s10_tts.run(run_dir_with_schedule)

    assert first == second


def test_tts_no_placements_produces_empty_clips(tmp_path, monkeypatch):
    schedule = {
        "video_id": "demo",
        "source_path": "/videos/demo.mp4",
        "placements": [],
        "dropped": [],
        "trace": [],
    }
    (tmp_path / "schedule.json").write_text(json.dumps(schedule))
    _patch_tts(monkeypatch)

    result = s10_tts.run(tmp_path)

    assert result["clips"] == []
    assert result["duration_mismatches"] == []
