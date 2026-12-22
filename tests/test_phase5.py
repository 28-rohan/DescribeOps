import json

import numpy as np

from describeops.stages import evidence as ev
from describeops.stages import s06_scenes, s07_continuity


def test_alert_requires_repeated_location_and_action():
    first = {"softwareupdate": ("Softwareupdate", .2, .2, .3),
             "installnow": ("Install now", .1, .3, .3)}
    assert ev.notice(ev.confirmed_text(first, {})) is None
    moved = {**first, "installnow": ("Install now", .1, .5, .3)}
    assert ev.notice(ev.confirmed_text(first, moved)) is None
    assert ev.notice(ev.confirmed_text(first, first)) == "A software update prompt appears."
    assert ev.notice(["Update", "Your software"]) is None


def test_tracks_reject_blips_and_match_appearance():
    a = (.2, .4, np.array([1., 0.]), True, False)
    b = (.7, .4, np.array([0., 1.]), False, True)
    people = ev.tracks([[a, b], [b, a], [a]])
    assert len(people) == 2
    assert people[0]["inverted"] and people[1]["arms_up"]
    assert not ev.tracks([[b], [a]])
    scenes = [{"shot_index": i, "evidence": {"people": ev.tracks(frames)}}
              for i, frames in [(0, [[a], [a]]), (1, [[b, a], [b, a]]),
                                (2, [[a, a], [a, a]]), (11, [[a], [a]])]]
    ev.assign_ids(scenes)
    ids = [[p["track_id"] for p in scene["evidence"]["people"]] for scene in scenes]
    assert ids[0][0] == ids[1][1] != ids[1][0]
    assert ids[0][0] not in ids[2] + ids[3]


def test_adaptive_samples_preserve_order():
    assert ev.select_frames({}, 9) == [0, 2, 4, 6, 8]
    proof = {"people": [{"centers": [[0, .1, .1], [3, .7, .2], [5, .1, .3]]}]}
    assert ev.select_frames(proof, 9) == [0, 3, 4, 5, 8]
    assert ev.object_motion([np.zeros((20, 20, 3), np.uint8)] * 3) == []


def test_inconclusive_action_needs_review(tmp_path, monkeypatch):
    monkeypatch.setattr(s06_scenes, "measure", lambda _: {"peak_change": .1})
    shot = {"shot_index": 0, "start": 0, "end": 6, "keyframe_path": "x",
            "frame_paths": [__file__] * 3, "evidence": {"text": [], "people": []}}

    def respond(**kw):
        return {"s06_scenes": "A woman plays piano.", "s06_details": "{}",
                "s06_check": "NO"}[kw["stage"]]

    monkeypatch.setattr(s06_scenes.llm_client, "describe_image", respond)
    scene = s06_scenes._describe_shot(shot, "local", "test", tmp_path / "db", [], [])
    assert scene["review_only"]
    shot["evidence"]["text"] = ["Software update", "Install now"]
    scene = s06_scenes._describe_shot(shot, "local", "test", tmp_path / "db", [], [])
    assert scene["description"] == "A software update prompt appears."


def test_visual_ids_never_override_incompatible_labels(tmp_path):
    scenes = [{"shot_index": i, "entities": [{"desc": label, "attributes": []}],
               "evidence": {"people": [{"track_id": "track_1"}]}}
              for i, label in enumerate(["man", "man", "woman"])]
    (tmp_path / "scenes.json").write_text(json.dumps({
        "video_id": "v", "source_path": "x", "scenes": scenes,
    }))
    result = s07_continuity.run(tmp_path)
    ids = result["shot_entity_map"]
    assert ids["0"] == ids["1"] != ids["2"]

