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

def test_frame_order_independent_cast_and_bounded_speech(run_dir_with_shots, monkeypatch):
    path = run_dir_with_shots / "shots.json"
    doc = json.loads(path.read_text())
    doc["shots"][0]["frame_paths"] = ["a.jpg", "b.jpg", "c.jpg"]
    path.write_text(json.dumps(doc))
    (run_dir_with_shots / "transcript.json").write_text(json.dumps({"segments": [
        {"start": 1, "end": 1.8, "text": "Close the gate."},
        {"start": 2.5, "end": 3.5, "text": "Wait here."},
        {"start": 4, "end": 5, "text": "Future reveal."},
    ]}))
    calls = []
    def fake(**kwargs):
        calls.append(kwargs)
        return '{"people":["woman in red"],"description":"The woman turns."}'
    monkeypatch.setattr(llm_client, "describe_image", fake)
    scenes = s06_scenes.run(run_dir_with_shots)["scenes"]
    assert calls[0]["image_path"] == ["a.jpg", "b.jpg", "c.jpg"]
    assert "Wait here." not in calls[0]["prompt"]
    assert "woman in red" not in calls[1]["prompt"]
    assert scenes[1]["dialogue"] == ["Close the gate.", "Wait here."]
    assert "Future reveal." not in calls[1]["prompt"]


def test_crossing_segment_excludes_future_words():
    segment = {"start": 1, "end": 4, "text": "Look behind you", "words": [
        {"word": "Look", "end": 1.5}, {"word": "behind", "end": 2.5},
        {"word": "you", "end": 4},
    ]}
    assert s06_scenes._dialogue([segment], 0, 2) == ["Look"]
    assert s06_scenes._dialogue([segment], 9, 10) == []


def test_normalize_people_with_explicit_visual_labels():
    scene = s06_scenes._parse_scene_json(
        '{"people":[{"description":"man in blue"}, "woman in green"]}'
    )
    assert [e["desc"] for e in scene["entities"]] == ["man in blue", "woman in green"]
    with pytest.raises(ValueError):
        s06_scenes._parse_scene_json('{"people":[{"age":25}]}')


def test_nested_cast_retains_maximum_simultaneous_count():
    scene = s06_scenes._parse_scene_json(
        '{"setting":["street"],"people":[["runner"],["runner","runner"],["runner","child"]]}'
    )
    assert [e["desc"] for e in scene["entities"]] == ["runner", "runner", "child"]
    assert scene["setting"] == "street"


@pytest.mark.parametrize("replacement", ["A person turns.", "Possibly a person.", ""])
def test_recheck_does_not_repeat_guess(run_dir_with_shots, monkeypatch, replacement):
    def describe(**kw):
        if kw["stage"] == "s06_check":
            assert "distress" not in kw["prompt"]
            return replacement
        return '{"people":["person"],"description":"A person in distress."}'

    monkeypatch.setattr(llm_client, "describe_image", describe)
    scene = s06_scenes.run(run_dir_with_shots)["scenes"][0]
    if replacement == "A person turns.":
        assert scene["actions"] == [scene["description"]] == [replacement]
    else:
        assert scene["error"] == "visual recheck inconclusive"
        assert "description" not in scene


def test_motion_selects_task():
    assert "Avoid inferring motion" in s06_scenes._visual_prompt({"peak_change": 0}, 8, [], True)
    assert "Compare" in s06_scenes._visual_prompt({"peak_change": .25}, 8, [], True)


def test_crowd_overflow_retry_does_not_copy_boxes(run_dir_with_shots, monkeypatch):
    calls = []

    def describe(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return '{"people":[{"position":[50,70,80'
        return '{"description":"People cross the street."}'

    monkeypatch.setattr(llm_client, "describe_image", describe)
    scene = s06_scenes.run(run_dir_with_shots)["scenes"][0]
    assert scene["description"] == "People cross the street."
    assert "position" not in calls[1]["prompt"]
    assert calls[0]["image_path"] == calls[1]["image_path"]


def test_placeholder_not_accepted_as_description():
    with pytest.raises(ValueError):
        s06_scenes._parse_scene_json('{"description":"..."}')
    assert not s06_scenes._plain_line("...")


def test_caption_independent_of_metadata(monkeypatch, tmp_path):
    responses = iter(["Caption: A cyclist pedals uphill.", "invalid metadata"])
    monkeypatch.setattr(llm_client, "describe_image", lambda **kw: next(responses))
    shot = {"shot_index": 0, "start": 0, "end": 4, "keyframe_path": "b.jpg",
            "frame_paths": ["a.jpg", "b.jpg", "c.jpg"]}
    result = s06_scenes._describe_shot(shot, "local", "test", tmp_path / "db", [])
    assert result["description"] == "A cyclist pedals uphill."
    assert result["entities"] == []


def test_metadata_people_and_text_stay_separate():
    data = s06_scenes._metadata('{"people":["man in green","woman in gray"],"on_screen_text":["Exit"]}')
    assert len(data["entities"]) == 2
    assert data["on_screen_text"] == ["Exit"]
    assert s06_scenes._metadata("broken")["entities"] == []


def test_reconcile_observable_motion_without_interpretation():
    details = s06_scenes._metadata('{"people":["a woman in a hat"]}')
    result = s06_scenes._reconcile("The subject nods, suggesting agreement.", details)
    assert result["description"] == "The woman nods."
    assert result["actions"] == ["The woman nods."]


def test_interaction_fallback_does_not_assert_contact():
    details = s06_scenes._metadata('{"people":["a man in blue", "a child"]}')
    result = s06_scenes._reconcile("A man grabs the child.", details)
    assert "grabs" not in result["description"]
    assert result["review_reason"] == "uncertain physical interaction"


def test_movement_scale_guides_prompt_without_assuming_direction():
    assert "size or distance" in s06_scenes._visual_prompt({"peak_change": .8}, 10, [], True)
    localized = {"peak_change": .06, "intervals": [{"aligned": True}]}
    assert "stable background" in s06_scenes._visual_prompt(localized, 10, [], True)


def test_action_after_short_subject_is_retained():
    raw = "A tall cyclist. Close view. She turns left. More scenery."
    assert s06_scenes._plain_line(raw, 6) == "A tall cyclist. She turns left."
    assert s06_scenes._plain_line(raw, 4) == "A tall cyclist."
    assert s06_scenes._plain_line("A man walks. He jumps.") == "A man walks."


def test_group_direction_needs_individual_tracks():
    data = s06_scenes._metadata("{}")
    result = s06_scenes._reconcile("vehicles move from right to left.", data)
    assert result["description"] == "Vehicles move."


def test_shot_size_is_not_an_action():
    assert s06_scenes._plain_line("A cat. Close-up of nose. It steps forward.") == "A cat. It steps forward."
    assert s06_scenes._plain_line("A door closes. Someone steps away.") == "A door closes."


def test_gap_capacity_clips_each_interval_separately():
    gaps = [{"start": 0, "end": 5}, {"start": 6, "end": 9}]
    assert s06_scenes._window_capacity({"start": 4, "end": 8}, gaps) == 2
    assert s06_scenes._window_capacity({"start": 5, "end": 6}, gaps) == 0
    assert not s06_scenes._needs_details("The woman sits.", 0)
    assert s06_scenes._needs_details("The woman sits.", 3)


def test_dialogue_names_are_not_exposed_to_visual_inference():
    prompt = s06_scenes._production_prompt({}, 10, ["Hello, Robin."], 5)
    assert "Robin" not in prompt
    assert "No names" in prompt


def test_grid_needs_visual_confirmation(monkeypatch, tmp_path):
    shot = {"shot_index": 0, "start": 0, "end": 4, "keyframe_path": "b.jpg",
            "frame_paths": [str(__file__)] * 3}
    monkeypatch.setattr(s06_scenes, "measure", lambda _: {"grid": True})
    for answer, expected in [("Video call with eight tiles.", "A video call grid."),
                             ("Tiled wall.", "Tiled wall.")]:
        monkeypatch.setattr(llm_client, "describe_image", lambda **kw: answer)
        scene = s06_scenes._describe_shot(shot, "local", "test", tmp_path / "db", [], [])
        assert scene["description"] == expected
