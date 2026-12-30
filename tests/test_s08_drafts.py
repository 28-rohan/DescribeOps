import json

import pytest

from describeops.audio import tts
from describeops.llm import client as llm_client
from describeops.stages import s08_drafts


def _make_scene(shot_index, start, end, setting, actions=None, on_screen_text=None, plot_salience=2):
    return {
        "shot_index": shot_index,
        "start": start,
        "end": end,
        "keyframe_path": f"/frames/shot_{shot_index:04d}.jpg",
        "setting": setting,
        "entities": [],
        "actions": actions or [],
        "on_screen_text": on_screen_text or [],
        "plot_salience": plot_salience,
    }


@pytest.fixture
def run_dir_basic(tmp_path):
    """3 real shots + 1 S6-failed shot, plus one entity (entity_0001) that
    first appears in shot 0 (entrance) and last appears in shot 1 (exit)."""
    scenes = {
        "video_id": "demo",
        "source_path": "/videos/demo.mp4",
        "backend": "local",
        "model": "test-model",
        "scenes": [
            _make_scene(0, 0.0, 2.0, "a village", actions=["walking"], plot_salience=2),
            _make_scene(
                1, 2.0, 4.0, "a village", actions=["talking"],
                on_screen_text=["INN"], plot_salience=3,
            ),
            _make_scene(2, 4.0, 6.0, "a forest", actions=["running"], plot_salience=2),
            {"shot_index": 3, "start": 6.0, "end": 8.0, "error": "S6 failed to parse"},
        ],
    }
    entities = {
        "video_id": "demo",
        "source_path": "/videos/demo.mp4",
        "backend": "local",
        "model": "test-model",
        "entities": [
            {
                "entity_id": "entity_0001",
                "canonical_desc": "a woman in a red cloak",
                "attributes": ["determined"],
                "mentions": [
                    {"shot_index": 0, "desc": "a woman in a red cloak", "attributes": ["determined"]},
                    {"shot_index": 1, "desc": "a woman in a red cloak", "attributes": ["determined"]},
                ],
            }
        ],
        "shot_entity_map": {"0": ["entity_0001"], "1": ["entity_0001"], "2": []},
        "resolution_errors": [],
    }
    (tmp_path / "scenes.json").write_text(json.dumps(scenes))
    (tmp_path / "entities.json").write_text(json.dumps(entities))
    return tmp_path


def _patch_backends(monkeypatch, texts=None, duration=1.5):
    calls = []

    def fake_complete(**kwargs):
        calls.append(kwargs)
        if texts is not None:
            return texts[len(calls) - 1]
        return f"description {len(calls)}"

    monkeypatch.setattr(llm_client, "complete", fake_complete)
    monkeypatch.setattr(tts, "measure_duration", lambda text: duration)
    return calls


def test_drafts_produces_expected_schema_and_skips_error_shots(run_dir_basic, monkeypatch):
    calls = _patch_backends(monkeypatch)

    result = s08_drafts.run(run_dir_basic)

    assert result["backend"] == "local"
    assert result["model"] == llm_client.DEFAULT_LOCAL_VLM_MODEL
    assert len(calls) == 3  # shot 3 (error) skipped
    assert len(result["drafts"]) == 3
    assert result["draft_errors"] == []

    shots_seen = [d["shot_index"] for d in result["drafts"]]
    assert shots_seen == [0, 1, 2]

    draft0 = result["drafts"][0]
    assert draft0["text"] == "description 1"
    assert draft0["anchor_time"] == 0.0
    assert draft0["min_duration"] == 1.5
    assert draft0["valid_window"] == {"earliest": 0.0, "latest": 2.0}

    drafts_json_path = run_dir_basic / "drafts.json"
    assert drafts_json_path.is_file()


def test_drafts_priority_from_plot_salience_and_event_types(run_dir_basic, monkeypatch):
    _patch_backends(monkeypatch)

    result = s08_drafts.run(run_dir_basic)
    priorities = {d["shot_index"]: d["priority"] for d in result["drafts"]}

    # shot 0: plot_salience 2 + entrance (entity_0001 first appears here) = 3
    assert priorities[0] == 3
    # shot 1: plot_salience 3 + exit (entity_0001 last appears here) + on_screen_text = 5
    assert priorities[1] == 5
    # shot 2: plot_salience 2 + scene change ("a village" -> "a forest") = 3
    assert priorities[2] == 3


def test_drafts_priority_capped_at_5(tmp_path, monkeypatch):
    scenes = {
        "video_id": "demo",
        "source_path": "/videos/demo.mp4",
        "backend": "local",
        "model": "test-model",
        "scenes": [
            _make_scene(0, 0.0, 2.0, "a village", on_screen_text=["SIGN"], plot_salience=5),
        ],
    }
    entities = {
        "video_id": "demo",
        "source_path": "/videos/demo.mp4",
        "backend": "local",
        "model": "test-model",
        "entities": [],
        "shot_entity_map": {},
        "resolution_errors": [],
    }
    (tmp_path / "scenes.json").write_text(json.dumps(scenes))
    (tmp_path / "entities.json").write_text(json.dumps(entities))
    _patch_backends(monkeypatch)

    result = s08_drafts.run(tmp_path)

    assert result["drafts"][0]["priority"] == 5


def test_drafts_valid_window_lookback_clamped_at_zero(run_dir_basic, monkeypatch):
    _patch_backends(monkeypatch)

    result = s08_drafts.run(run_dir_basic)
    draft2 = next(d for d in result["drafts"] if d["shot_index"] == 2)

    # anchor_time = 4.0, lookback 8.0 -> earliest clamped to 0.0, not -4.0
    assert draft2["anchor_time"] == 4.0
    assert draft2["valid_window"] == {"earliest": 0.0, "latest": 4.0}


def test_drafts_records_empty_text_as_error(run_dir_basic, monkeypatch):
    _patch_backends(monkeypatch, texts=["", "a description", "another description"])

    result = s08_drafts.run(run_dir_basic)

    assert len(result["drafts"]) == 2
    assert len(result["draft_errors"]) == 1
    assert result["draft_errors"][0]["shot_index"] == 0
    assert "empty draft text" in result["draft_errors"][0]["error"]


def test_drafts_backend_default_models(run_dir_basic, monkeypatch):
    _patch_backends(monkeypatch)

    result = s08_drafts.run(run_dir_basic, backend="claude")
    assert result["model"] == llm_client.DEFAULT_CLAUDE_VISION_MODEL

    result = s08_drafts.run(run_dir_basic, backend="gemini")
    assert result["model"] == llm_client.DEFAULT_GEMINI_MODEL


def test_drafts_missing_scenes_json_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        s08_drafts.run(tmp_path)


def test_drafts_missing_entities_json_raises(tmp_path):
    scenes = {
        "video_id": "demo",
        "source_path": "/videos/demo.mp4",
        "backend": "local",
        "model": "test-model",
        "scenes": [],
    }
    (tmp_path / "scenes.json").write_text(json.dumps(scenes))

    with pytest.raises(FileNotFoundError):
        s08_drafts.run(tmp_path)


def test_drafts_is_rerunnable(run_dir_basic, monkeypatch):
    monkeypatch.setattr(llm_client, "complete", lambda **kwargs: "a fixed description")
    monkeypatch.setattr(tts, "measure_duration", lambda text: 1.5)

    first = s08_drafts.run(run_dir_basic)
    second = s08_drafts.run(run_dir_basic)

    assert first == second

def test_grounded_line_uses_shot_window_and_no_extra_generation(run_dir_basic, monkeypatch):
    path = run_dir_basic / "scenes.json"
    data = json.loads(path.read_text())
    data["model"] = llm_client.DEFAULT_LOCAL_VLM_MODEL
    data["scenes"][2].update(description="She opens her eyes.", sample_times=[4.2, 5, 5.8])
    path.write_text(json.dumps(data))
    calls = _patch_backends(monkeypatch)
    result = s08_drafts.run(run_dir_basic)
    assert len(calls) == 2
    assert result["drafts"][2]["text"] == "She opens her eyes."
    assert result["drafts"][2]["valid_window"] == {"earliest": 4, "latest": 6}


def test_drafting_excludes_future_character_state(run_dir_basic, monkeypatch):
    path = run_dir_basic / "entities.json"
    data = json.loads(path.read_text())
    data["entities"][0]["attributes"].append("injured later")
    path.write_text(json.dumps(data))
    calls = _patch_backends(monkeypatch)
    s08_drafts.run(run_dir_basic)
    assert "injured later" not in calls[0]["messages"][0]["content"]


def test_speech_blocked_caption_is_kept_without_tts(run_dir_basic, monkeypatch):
    path = run_dir_basic / "scenes.json"
    data = json.loads(path.read_text())
    data["scenes"][0]["available_sec"] = 0
    path.write_text(json.dumps(data))
    _patch_backends(monkeypatch)
    measured = []
    monkeypatch.setattr(tts, "measure_duration", lambda text: measured.append(text) or 1.25)
    drafts = s08_drafts.run(run_dir_basic)["drafts"]
    assert drafts[0]["text"] and drafts[0]["min_duration"] is None
    assert measured == [drafts[1]["text"], drafts[2]["text"]]
