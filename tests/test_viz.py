import json

import pytest

from describeops import viz


@pytest.fixture
def run_dir_with_speech_and_gaps(tmp_path):
    speech_map = {
        "video_id": "demo",
        "duration_sec": 10.0,
        "speech_regions": [
            {"start": 2.0, "end": 3.0},
            {"start": 6.0, "end": 6.5},
        ],
    }
    gaps = {
        "gaps": [
            {"start": 0.15, "end": 1.85, "usable_duration": 1.7, "class": "clear"},
            {"start": 3.15, "end": 5.85, "usable_duration": 2.7, "class": "music"},
            {"start": 6.65, "end": 9.85, "usable_duration": 3.2, "class": "occupied"},
        ]
    }
    (tmp_path / "speech_map.json").write_text(json.dumps(speech_map))
    (tmp_path / "gaps.json").write_text(json.dumps(gaps))
    return tmp_path


def test_plot_gap_timeline_writes_png(run_dir_with_speech_and_gaps):
    output_path = viz.plot_gap_timeline(run_dir_with_speech_and_gaps)

    assert output_path == run_dir_with_speech_and_gaps / "timeline.png"
    assert output_path.is_file()
    assert output_path.stat().st_size > 0


def test_plot_gap_timeline_custom_output_path(run_dir_with_speech_and_gaps, tmp_path):
    custom_path = tmp_path / "custom" / "plot.png"
    output_path = viz.plot_gap_timeline(run_dir_with_speech_and_gaps, custom_path)

    assert output_path == custom_path
    assert custom_path.is_file()


def test_plot_gap_timeline_missing_speech_map_raises(tmp_path):
    (tmp_path / "gaps.json").write_text(json.dumps({"gaps": []}))
    with pytest.raises(FileNotFoundError):
        viz.plot_gap_timeline(tmp_path)


def test_plot_gap_timeline_missing_gaps_raises(tmp_path):
    (tmp_path / "speech_map.json").write_text(
        json.dumps({"video_id": "demo", "duration_sec": 10.0, "speech_regions": []})
    )
    with pytest.raises(FileNotFoundError):
        viz.plot_gap_timeline(tmp_path)
