import json

import pytest

from describeops.llm import client as llm_client
from describeops.stages import s07_continuity


def _make_scenes(entities_by_shot):
    """entities_by_shot: list of (shot_index, [{"desc":..., "attributes":[...]}, ...])
    or None for shots that failed S6 (carry an "error" key)."""
    scenes = []
    for shot_index, entities in entities_by_shot:
        if entities is None:
            scenes.append({"shot_index": shot_index, "start": 0.0, "end": 1.0, "error": "boom"})
        else:
            scenes.append(
                {
                    "shot_index": shot_index,
                    "start": float(shot_index) * 2.0,
                    "end": float(shot_index) * 2.0 + 2.0,
                    "setting": "a village",
                    "entities": entities,
                    "actions": [],
                    "on_screen_text": [],
                    "plot_salience": 2,
                }
            )
    return {
        "video_id": "demo",
        "source_path": "/videos/demo.mp4",
        "backend": "local",
        "model": "test-model",
        "scenes": scenes,
    }


@pytest.fixture
def run_dir_with_scenes(tmp_path):
    def _write(entities_by_shot):
        scenes = _make_scenes(entities_by_shot)
        (tmp_path / "scenes.json").write_text(json.dumps(scenes))
        return tmp_path

    return _write


def test_continuity_new_entity_needs_no_llm_call(run_dir_with_scenes, monkeypatch):
    calls = []
    monkeypatch.setattr(
        llm_client, "complete", lambda **kwargs: calls.append(kwargs) or "unused"
    )

    run_dir = run_dir_with_scenes(
        [(0, [{"desc": "a large stone bridge", "attributes": ["ancient"]}])]
    )

    result = s07_continuity.run(run_dir)

    assert len(calls) == 0  # no candidates -> no LLM call needed
    assert len(result["entities"]) == 1
    entity = result["entities"][0]
    assert entity["canonical_desc"] == "a large stone bridge"
    assert entity["attributes"] == ["ancient"]
    assert entity["mentions"] == [
        {"shot_index": 0, "desc": "a large stone bridge", "attributes": ["ancient"]}
    ]
    assert result["shot_entity_map"] == {"0": [entity["entity_id"]]}
    assert result["resolution_errors"] == []


def test_continuity_resolves_same_entity_across_shots(run_dir_with_scenes, monkeypatch):
    run_dir = run_dir_with_scenes(
        [
            (0, [{"desc": "a woman in a red cloak", "attributes": ["determined"]}]),
            (1, [{"desc": "a woman wearing a red cloak", "attributes": ["walking"]}]),
        ]
    )

    calls = []

    def fake_complete(**kwargs):
        calls.append(kwargs)
        return '{"match_entity_id": "entity_0001"}'

    monkeypatch.setattr(llm_client, "complete", fake_complete)

    result = s07_continuity.run(run_dir)

    assert len(calls) == 1  # embedding similarity should surface entity_0001 as a candidate
    assert len(result["entities"]) == 1
    entity = result["entities"][0]
    assert entity["entity_id"] == "entity_0001"
    assert len(entity["mentions"]) == 2
    # attributes merged/deduped across mentions
    assert set(entity["attributes"]) == {"determined", "walking"}
    assert result["shot_entity_map"]["0"] == ["entity_0001"]
    assert result["shot_entity_map"]["1"] == ["entity_0001"]


def test_continuity_llm_can_reject_candidate_as_new_entity(run_dir_with_scenes, monkeypatch):
    run_dir = run_dir_with_scenes(
        [
            (0, [{"desc": "a woman in a red cloak", "attributes": []}]),
            (1, [{"desc": "a woman wearing a red cloak", "attributes": []}]),
        ]
    )
    monkeypatch.setattr(llm_client, "complete", lambda **kwargs: '{"match_entity_id": null}')

    result = s07_continuity.run(run_dir)

    assert len(result["entities"]) == 2
    assert result["shot_entity_map"]["0"] != result["shot_entity_map"]["1"]


def test_continuity_string_null_treated_as_no_match(run_dir_with_scenes, monkeypatch):
    # observed with the local Qwen backend: it sometimes emits the JSON
    # *string* "null" instead of the JSON literal null for "no match".
    run_dir = run_dir_with_scenes(
        [
            (0, [{"desc": "a woman in a red cloak", "attributes": []}]),
            (1, [{"desc": "a woman wearing a red cloak", "attributes": []}]),
        ]
    )
    monkeypatch.setattr(llm_client, "complete", lambda **kwargs: '{"match_entity_id": "null"}')

    result = s07_continuity.run(run_dir)

    assert len(result["entities"]) == 2
    assert result["resolution_errors"] == []


def test_continuity_repairs_malformed_response(run_dir_with_scenes, monkeypatch):
    run_dir = run_dir_with_scenes(
        [
            (0, [{"desc": "a woman in a red cloak", "attributes": []}]),
            (1, [{"desc": "a woman wearing a red cloak", "attributes": []}]),
        ]
    )
    responses = ["not json", '{"match_entity_id": "entity_0001"}']
    calls = []

    def fake_complete(**kwargs):
        calls.append(kwargs)
        return responses[len(calls) - 1]

    monkeypatch.setattr(llm_client, "complete", fake_complete)

    result = s07_continuity.run(run_dir)

    assert len(calls) == 2
    assert "could not be parsed as JSON" in calls[1]["messages"][0]["content"]
    assert len(result["entities"]) == 1
    assert result["resolution_errors"] == []


def test_continuity_records_error_and_creates_new_entity_after_failed_repair(
    run_dir_with_scenes, monkeypatch
):
    run_dir = run_dir_with_scenes(
        [
            (0, [{"desc": "a woman in a red cloak", "attributes": []}]),
            (1, [{"desc": "a woman wearing a red cloak", "attributes": []}]),
        ]
    )
    monkeypatch.setattr(llm_client, "complete", lambda **kwargs: "still not json")

    result = s07_continuity.run(run_dir)

    assert len(result["entities"]) == 2  # unresolved mention becomes its own entity
    assert len(result["resolution_errors"]) == 1
    err = result["resolution_errors"][0]
    assert err["shot_index"] == 1
    assert "failed to parse resolution response after repair" in err["error"]


def test_continuity_hallucinated_entity_id_triggers_repair(run_dir_with_scenes, monkeypatch):
    run_dir = run_dir_with_scenes(
        [
            (0, [{"desc": "a woman in a red cloak", "attributes": []}]),
            (1, [{"desc": "a woman wearing a red cloak", "attributes": []}]),
        ]
    )
    responses = ['{"match_entity_id": "entity_9999"}', '{"match_entity_id": "entity_0001"}']
    calls = []

    def fake_complete(**kwargs):
        calls.append(kwargs)
        return responses[len(calls) - 1]

    monkeypatch.setattr(llm_client, "complete", fake_complete)

    result = s07_continuity.run(run_dir)

    assert len(calls) == 2
    assert len(result["entities"]) == 1


def test_continuity_skips_shots_with_error_field(run_dir_with_scenes, monkeypatch):
    monkeypatch.setattr(llm_client, "complete", lambda **kwargs: '{"match_entity_id": null}')
    run_dir = run_dir_with_scenes(
        [
            (0, None),
            (1, [{"desc": "a large stone bridge", "attributes": []}]),
        ]
    )

    result = s07_continuity.run(run_dir)

    assert "0" not in result["shot_entity_map"]
    assert "1" in result["shot_entity_map"]
    assert len(result["entities"]) == 1


def test_continuity_backend_default_models(run_dir_with_scenes, monkeypatch):
    monkeypatch.setattr(llm_client, "complete", lambda **kwargs: '{"match_entity_id": null}')
    run_dir = run_dir_with_scenes([(0, [{"desc": "a bridge", "attributes": []}])])

    result = s07_continuity.run(run_dir, backend="claude")
    assert result["model"] == llm_client.DEFAULT_CLAUDE_VISION_MODEL

    result = s07_continuity.run(run_dir, backend="gemini")
    assert result["model"] == llm_client.DEFAULT_GEMINI_MODEL


def test_continuity_missing_scenes_json_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        s07_continuity.run(tmp_path)


def test_continuity_is_rerunnable(run_dir_with_scenes, monkeypatch):
    monkeypatch.setattr(llm_client, "complete", lambda **kwargs: '{"match_entity_id": null}')
    run_dir = run_dir_with_scenes(
        [
            (0, [{"desc": "a woman in a red cloak", "attributes": []}]),
            (1, [{"desc": "a woman wearing a red cloak", "attributes": []}]),
        ]
    )

    first = s07_continuity.run(run_dir)
    second = s07_continuity.run(run_dir)

    assert first == second

def test_specific_label_reused_but_two_people_in_same_shot_stay_distinct(run_dir_with_scenes, monkeypatch):
    person = {"desc": "the red-haired woman", "attributes": []}
    folder = run_dir_with_scenes([(0, [person]), (1, [person, person])])
    monkeypatch.setattr(s07_continuity, "_embed", lambda _: pytest.fail("unneeded embedding"))
    result = s07_continuity.run(folder)
    assert result["shot_entity_map"]["1"] == ["entity_0001", "entity_0002"]
    assert s07_continuity._recent_match("a woman", 2, result["entities"]) is None
    assert s07_continuity._recent_match(person["desc"], 2, result["entities"]) is None


def test_reordered_hair_label_and_conflicting_traits(run_dir_with_scenes, monkeypatch):
    folder = run_dir_with_scenes([
        (0, [{"desc": "woman with red hair"}]),
        (1, [{"desc": "red-haired woman"}]),
        (2, [{"desc": "woman with black hair"}]),
        (3, [{"desc": "man with red hair"}]),
        (4, [{"desc": "woman"}]),
    ])
    monkeypatch.setattr(s07_continuity, "_embed", lambda _: pytest.fail("unsupported candidate"))
    mapping = s07_continuity.run(folder)["shot_entity_map"]
    assert mapping["0"] == mapping["1"]
    assert len({ids[0] for ids in mapping.values()}) == 4


def test_ambiguous_match_stays_unresolved(run_dir_with_scenes, monkeypatch):
    person = {"desc": "man in blue"}
    folder = run_dir_with_scenes([(0, [person, person]), (1, [person])])
    monkeypatch.setattr(s07_continuity, "_embed", lambda _: pytest.fail("ambiguous"))
    mapping = s07_continuity.run(folder)["shot_entity_map"]
    assert mapping["1"][0] not in mapping["0"]


def test_null_response_is_no_match_and_wrong_type_is_repairable():
    assert s07_continuity._parse_match_response("null", {"one"}) is None
    with pytest.raises(ValueError):
        s07_continuity._parse_match_response("[]", {"one"})


@pytest.mark.parametrize("response, expected", [("Yes.", True), ("uncertain", False), ("No", False)])
def test_visual_check_only_for_unique_adjacent_candidate(tmp_path, monkeypatch, response, expected):
    old = {"frame_paths": ["first", "last"], "shot_index": 0}
    new = {"frame_paths": ["next", "end"], "shot_index": 1, "entities": [{}]}
    registry = [{"entity_id": "one", "mentions": [{"shot_index": 0, "desc": "black-haired man"}]}]
    calls = []
    monkeypatch.setattr(llm_client, "describe_image", lambda **kw: calls.append(kw) or response)
    args = ("brown-haired man", "model", tmp_path / "db")
    assert bool(s07_continuity._across_cut(new, old, registry, *args)) == expected
    assert calls[0]["image_path"] == ["last", "next"]
    assert s07_continuity._across_cut(new, old, registry * 2, *args) is None
    assert len(calls) == 1
