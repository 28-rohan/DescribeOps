import json

from describeops.stages import evidence, grounding, s07_continuity


def test_arms_require_repeated_visible_positions():
    def change(states):
        return evidence._arm_change([(i, 0, 0, [], False, v) for i, v in enumerate(states)])
    assert change([False, False, True, True]) == "up"
    assert change([True, True, False, False]) == "down"
    assert change([None, None, True, True]) is None
    assert change([True, False, True, False]) is None
    assert "start and end" in grounding.task(None, {"people": [{"arm_change": "down"}]})


def test_appearance_cannot_drift_through_successive_matches():
    scenes = [{"shot_index": i, "evidence": {"people": [{"appearance": hist}]}}
              for i, hist in enumerate([[1, 0], [.85, .15], [.70, .30]])]
    evidence.assign_ids(scenes)
    a, b, c = [s["evidence"]["people"][0]["track_id"] for s in scenes]
    assert a == b != c


def test_track_reaches_continuity_without_assigning_names(tmp_path):
    scenes = []
    for i, label in enumerate(["man", "man", "woman"]):
        proof = {"people": [{"appearance": [1., 0.]}]}
        scene = {"shot_index": i, "description": f"A {label} opens a door.",
                 "entities": [], "evidence": proof}
        grounding.ground(scene, proof)
        scenes.append(scene)
    evidence.assign_ids(scenes)
    (tmp_path / "scenes.json").write_text(json.dumps({
        "scenes": scenes, "video_id": "test", "source_path": "test.mp4"}))
    mapping = s07_continuity.run(tmp_path)["shot_entity_map"]
    assert mapping["0"] == mapping["1"] != mapping["2"]


def test_ambiguous_people_and_uncertain_actions():
    for line in ["A man joins a crowd.", "A man greets a woman.", "A man appears to fall."]:
        scene = {"description": line, "entities": []}
        grounding.ground(scene, {"people": [{}]})
        assert scene["entities"] == []
    assert scene["review_only"]


def test_strip_intent_and_check_serial_number():
    scene = {"description": "People raise their arms in a gesture of celebration."}
    grounding.ground(scene, {})
    assert scene["description"] == "People raise their arms."
    line = "A train numbered 821 moves away."
    for words, expected in [([], "A train moves away."), (["821"], line)]:
        scene = {"description": line}
        grounding.ground(scene, {"text": words})
        assert scene["description"] == expected
