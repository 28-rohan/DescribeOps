import json

import pytest

from describeops.llm import client as llm_client
from describeops.stages import s06_scenes


@pytest.fixture
def run_dir_with_shots(tmp_path):
    shots = {
        "video_id": "demo",
        "source_path": "/videos/demo.mp4",
        "num_shots": 2,
        "keyframes_dir": str(tmp_path / "shot_keyframes"),
        "shots": [
            {
                "shot_index": 0,
                "start": 0.0,
                "end": 2.0,
                "duration": 2.0,
                "keyframe_path": str(tmp_path / "shot_keyframes" / "shot_0000.jpg"),
            },
            {
                "shot_index": 1,
                "start": 2.0,
                "end": 4.0,
                "duration": 2.0,
                "keyframe_path": str(tmp_path / "shot_keyframes" / "shot_0001.jpg"),
            },
        ],
    }
    (tmp_path / "shots.json").write_text(json.dumps(shots))
    return tmp_path


def _valid_scene_json(setting="a village", plot_salience=3):
    return json.dumps(
        {
            "setting": setting,
            "entities": [{"desc": "a woman", "attributes": ["cloaked", "determined"]}],
            "actions": ["walking", "looking around"],
            "on_screen_text": [],
            "plot_salience": plot_salience,
        }
    )


def test_scenes_produces_expected_schema(run_dir_with_shots, monkeypatch):
    responses = [_valid_scene_json("a village", 2), _valid_scene_json("a forest", 5)]
    calls = []

    def fake_describe_image(**kwargs):
        calls.append(kwargs)
        return responses[len(calls) - 1]

    monkeypatch.setattr(llm_client, "describe_image", fake_describe_image)

    result = s06_scenes.run(run_dir_with_shots)

    assert result["backend"] == "local"
    assert result["model"] == llm_client.DEFAULT_LOCAL_VLM_MODEL
    assert len(result["scenes"]) == 2

    scene0 = result["scenes"][0]
    assert scene0["shot_index"] == 0
    assert scene0["start"] == 0.0
    assert scene0["end"] == 2.0
    assert scene0["setting"] == "a village"
    assert scene0["entities"] == [{"desc": "a woman", "attributes": ["cloaked", "determined"]}]
    assert scene0["actions"] == ["walking", "looking around"]
    assert scene0["plot_salience"] == 2

    scene1 = result["scenes"][1]
    assert scene1["setting"] == "a forest"
    assert scene1["plot_salience"] == 5

    assert len(calls) == 2
    assert calls[0]["backend"] == "local"

    scenes_json_path = run_dir_with_shots / "scenes.json"
    assert scenes_json_path.is_file()


def test_scenes_claude_backend_uses_claude_default_model(run_dir_with_shots, monkeypatch):
    monkeypatch.setattr(llm_client, "describe_image", lambda **kwargs: _valid_scene_json())

    result = s06_scenes.run(run_dir_with_shots, backend="claude")

    assert result["backend"] == "claude"
    assert result["model"] == llm_client.DEFAULT_CLAUDE_VISION_MODEL


def test_scenes_gemini_backend_uses_gemini_default_model(run_dir_with_shots, monkeypatch):
    monkeypatch.setattr(llm_client, "describe_image", lambda **kwargs: _valid_scene_json())

    result = s06_scenes.run(run_dir_with_shots, backend="gemini")

    assert result["backend"] == "gemini"
    assert result["model"] == llm_client.DEFAULT_GEMINI_MODEL


def test_scenes_repairs_malformed_json(run_dir_with_shots, monkeypatch):
    # shot 0: first call malformed, repair call succeeds. shot 1: succeeds first try.
    responses = [
        "not json at all",
        _valid_scene_json("repaired setting", 4),
        _valid_scene_json("second shot setting", 1),
    ]
    calls = []

    def fake_describe_image(**kwargs):
        calls.append(kwargs)
        return responses[len(calls) - 1]

    monkeypatch.setattr(llm_client, "describe_image", fake_describe_image)

    result = s06_scenes.run(run_dir_with_shots)

    scene0 = result["scenes"][0]
    assert scene0["setting"] == "repaired setting"
    assert scene0["plot_salience"] == 4
    assert "error" not in scene0

    assert len(calls) == 3
    assert "could not be parsed as JSON" in calls[1]["prompt"]


def test_scenes_records_error_after_failed_repair(run_dir_with_shots, monkeypatch):
    monkeypatch.setattr(llm_client, "describe_image", lambda **kwargs: "still not json")

    result = s06_scenes.run(run_dir_with_shots)

    scene0 = result["scenes"][0]
    assert "error" in scene0
    assert "failed to parse VLM output after repair attempt" in scene0["error"]
    assert scene0["shot_index"] == 0
    assert scene0["start"] == 0.0


def test_scenes_strips_markdown_fence():
    fenced = '```json\n{"setting": "x", "plot_salience": 1}\n```'
    scene = s06_scenes._parse_scene_json(fenced)
    assert scene["setting"] == "x"


@pytest.mark.parametrize("raw_salience,expected", [(0, 1), (10, 5), (3, 3)])
def test_scenes_clamps_plot_salience(raw_salience, expected):
    text = json.dumps({"setting": "x", "plot_salience": raw_salience})
    scene = s06_scenes._parse_scene_json(text)
    assert scene["plot_salience"] == expected


def test_scenes_missing_shots_json_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        s06_scenes.run(tmp_path)


def test_scenes_is_rerunnable(run_dir_with_shots, monkeypatch):
    monkeypatch.setattr(llm_client, "describe_image", lambda **kwargs: _valid_scene_json())

    first = s06_scenes.run(run_dir_with_shots)
    second = s06_scenes.run(run_dir_with_shots)

    assert first == second
