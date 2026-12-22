import json

import pytest

from describeops.agents import compression
from describeops.audio import tts
from describeops.stages import s09_solve


@pytest.fixture
def run_dir_basic(tmp_path):
    gaps = {
        "video_id": "demo",
        "source_path": "/videos/demo.mp4",
        "audio_path": "/videos/demo.wav",
        "duration_sec": 10.0,
        "padding_sec": 0.15,
        "min_usable_duration_sec": 1.2,
        "gaps": [
            {"start": 0.0, "end": 4.0, "usable_duration": 4.0, "class": "clear", "preference_weight": 1.0}
        ],
    }
    drafts = {
        "video_id": "demo",
        "source_path": "/videos/demo.mp4",
        "backend": "local",
        "model": "test-model",
        "drafts": [
            {
                "shot_index": 0,
                "text": "a description",
                "anchor_time": 4.0,
                "priority": 3,
                "min_duration": 2.0,
                "valid_window": {"earliest": 0.0, "latest": 4.0},
            }
        ],
        "draft_errors": [],
    }
    (tmp_path / "gaps.json").write_text(json.dumps(gaps))
    (tmp_path / "drafts.json").write_text(json.dumps(drafts))
    return tmp_path


def test_solve_produces_expected_schema(run_dir_basic):
    result = s09_solve.run(run_dir_basic)

    assert result["video_id"] == "demo"
    assert result["source_path"] == "/videos/demo.mp4"
    assert len(result["placements"]) == 1
    assert result["placements"][0]["shot_index"] == 0
    assert result["dropped"] == []

    schedule_json_path = run_dir_basic / "schedule.json"
    assert schedule_json_path.is_file()


def test_solve_wires_compress_and_measure_fns(tmp_path, monkeypatch):
    gaps = {
        "video_id": "demo",
        "source_path": "/videos/demo.mp4",
        "audio_path": "/videos/demo.wav",
        "duration_sec": 10.0,
        "padding_sec": 0.15,
        "min_usable_duration_sec": 1.2,
        "gaps": [
            {"start": 0.0, "end": 3.0, "usable_duration": 3.0, "class": "clear", "preference_weight": 1.0}
        ],
    }
    drafts = {
        "video_id": "demo",
        "source_path": "/videos/demo.mp4",
        "backend": "local",
        "model": "test-model",
        "drafts": [
            {
                "shot_index": 0,
                "text": "a long description that needs compressing",
                "anchor_time": 3.0,
                "priority": 3,
                "min_duration": 5.0,  # doesn't fit the 3.0s gap
                "valid_window": {"earliest": 0.0, "latest": 3.0},
            }
        ],
        "draft_errors": [],
    }
    (tmp_path / "gaps.json").write_text(json.dumps(gaps))
    (tmp_path / "drafts.json").write_text(json.dumps(drafts))

    compress_calls = []
    measure_calls = []

    def fake_compress_text(text, target_duration, **kwargs):
        compress_calls.append((text, target_duration))
        return "shortened"

    def fake_measure_duration(text):
        measure_calls.append(text)
        return 2.5

    monkeypatch.setattr(compression, "compress_text", fake_compress_text)
    monkeypatch.setattr(tts, "measure_duration", fake_measure_duration)

    result = s09_solve.run(tmp_path)

    assert len(compress_calls) == 1
    assert measure_calls == ["shortened"]
    assert result["placements"][0]["text"] == "shortened"
    assert result["placements"][0]["repairs_applied"] == ["compress"]


def test_solve_missing_gaps_json_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        s09_solve.run(tmp_path)


def test_solve_missing_drafts_json_raises(tmp_path):
    gaps = {
        "video_id": "demo",
        "source_path": "/videos/demo.mp4",
        "audio_path": "/videos/demo.wav",
        "duration_sec": 10.0,
        "padding_sec": 0.15,
        "min_usable_duration_sec": 1.2,
        "gaps": [],
    }
    (tmp_path / "gaps.json").write_text(json.dumps(gaps))

    with pytest.raises(FileNotFoundError):
        s09_solve.run(tmp_path)


def test_solve_is_rerunnable(run_dir_basic):
    first = s09_solve.run(run_dir_basic)
    second = s09_solve.run(run_dir_basic)

    assert first == second


def test_no_room_keeps_caption_for_review(run_dir_basic):
    p = run_dir_basic / "drafts.json"
    data = json.loads(p.read_text())
    data["drafts"][0].update(in_shot_only=True, min_duration=None)
    data["scene_errors"] = [{"shot_index": 1, "error": "invalid scene"}]
    p.write_text(json.dumps(data))
    result = s09_solve.run(run_dir_basic)
    assert not result["placements"]
    assert result["dropped"][0]["text"] == "a description"
    assert result["dropped"][0]["anchor_time"] == 4
    assert result["dropped"][1]["reason"] == "invalid scene"


def test_adjacent_exact_repeats_are_suppressed_in_time_order():
    solved = {
        "placements": [
            {"shot_index": i, "text": text, "start": start}
            for i, start, text in [(2, 16.7, "Two men talk."), (1, 3.3, "Two men talk."),
                                   (3, 21, "Two men talk."), (4, 47, "Two men talk."),
                                   (5, 51, "Two men leave."), (8, 61, "Two men leave.")]
        ],
        "dropped": [],
        "trace": [],
    }
    s09_solve._suppress_repeats(solved)
    assert [p["shot_index"] for p in solved["placements"]] == [1, 4, 5, 8]
    assert [d["shot_index"] for d in solved["dropped"]] == [2, 3]
    assert len(solved["trace"]) == 2
