import json

import numpy as np
import pytest

from eval import human_ad_eval


def _placement(shot_index, start, duration, text):
    return {
        "shot_index": shot_index,
        "text": text,
        "start": start,
        "duration": duration,
        "gap_class": "clear",
        "merged_shot_indices": None,
        "repairs_applied": [],
    }


def _schedule(placements):
    return {
        "video_id": "demo",
        "source_path": "demo.mp4",
        "placements": placements,
        "dropped": [],
        "trace": [],
    }


def _event(event_id, begin_sec, end_sec, text):
    return {"event_id": event_id, "begin_sec": begin_sec, "end_sec": end_sec, "text": text}


def _reference(events):
    return {"video_id": "demo", "events": events}


@pytest.fixture(autouse=True)
def _stub_embeddings(monkeypatch):
    # deterministic fake embeddings: identical text -> identical vector,
    # otherwise orthogonal, so similarity is exactly 1.0 or 0.0 -- isolates
    # the scoring/matching logic from the real embedding model's behavior.
    vectors = {
        "a woman in a red cloak fights a bandit": np.array([1.0, 0.0, 0.0]),
        "sintel battles the bandit": np.array([1.0, 0.0, 0.0]),  # same "meaning" as above
        "a glowing yurt in the snow": np.array([0.0, 1.0, 0.0]),
        "completely unrelated text": np.array([0.0, 0.0, 1.0]),
    }

    def fake_embed(text):
        return vectors[text]

    monkeypatch.setattr(human_ad_eval, "_embed", fake_embed)


def test_perfect_match_scored_before_end():
    schedule = _schedule(
        [_placement(0, 1.0, 2.0, "sintel battles the bandit")]  # completes at 3.0
    )
    reference = _reference([_event("1", 0.0, 5.0, "a woman in a red cloak fights a bandit")])

    result = human_ad_eval.score_against_human_ad(schedule, reference)

    r = result["results"][0]
    assert r["similarity"] == pytest.approx(1.0)
    assert r["described_before_end"] is True
    assert r["covered"] is True
    assert result["event_coverage_rate"] == pytest.approx(1.0)
    assert result["mean_similarity"] == pytest.approx(1.0)


def test_match_exists_but_completes_after_event_end_not_covered():
    schedule = _schedule(
        [_placement(0, 4.0, 2.0, "sintel battles the bandit")]  # completes at 6.0
    )
    reference = _reference([_event("1", 0.0, 5.0, "a woman in a red cloak fights a bandit")])

    result = human_ad_eval.score_against_human_ad(schedule, reference)

    r = result["results"][0]
    assert r["described_before_end"] is False
    assert r["covered"] is False
    assert result["event_coverage_rate"] == pytest.approx(0.0)


def test_only_semantically_unrelated_placements_in_time_not_covered():
    schedule = _schedule([_placement(0, 0.0, 1.0, "completely unrelated text")])
    reference = _reference([_event("1", 0.0, 5.0, "a woman in a red cloak fights a bandit")])

    result = human_ad_eval.score_against_human_ad(schedule, reference)

    r = result["results"][0]
    assert r["covered"] is False
    assert r["similarity"] == pytest.approx(0.0)


def test_no_placements_before_event_end_at_all():
    schedule = _schedule([])
    reference = _reference([_event("1", 0.0, 5.0, "a woman in a red cloak fights a bandit")])

    result = human_ad_eval.score_against_human_ad(schedule, reference)

    r = result["results"][0]
    assert r["best_placement_shot_index"] is None
    assert r["covered"] is False


def test_picks_best_similarity_among_in_time_candidates():
    schedule = _schedule(
        [
            _placement(0, 0.0, 1.0, "completely unrelated text"),  # completes at 1.0, unrelated
            _placement(1, 1.5, 1.0, "sintel battles the bandit"),  # completes at 2.5, related
        ]
    )
    reference = _reference([_event("1", 0.0, 5.0, "a woman in a red cloak fights a bandit")])

    result = human_ad_eval.score_against_human_ad(schedule, reference)

    r = result["results"][0]
    assert r["best_placement_shot_index"] == 1
    assert r["covered"] is True


def test_multiple_events_aggregate_rates():
    schedule = _schedule(
        [
            _placement(0, 0.0, 1.0, "sintel battles the bandit"),
            _placement(1, 10.0, 1.0, "a glowing yurt in the snow"),
        ]
    )
    reference = _reference(
        [
            _event("1", 0.0, 5.0, "a woman in a red cloak fights a bandit"),
            _event("2", 8.0, 12.0, "completely unrelated text"),  # nothing matches this one
        ]
    )

    result = human_ad_eval.score_against_human_ad(schedule, reference)

    assert result["num_events"] == 2
    assert result["event_coverage_rate"] == pytest.approx(0.5)


def test_run_writes_output_json(tmp_path):
    schedule = _schedule([_placement(0, 1.0, 2.0, "sintel battles the bandit")])
    (tmp_path / "schedule.json").write_text(json.dumps(schedule))

    reference_path = tmp_path / "human_ad.json"
    reference_path.write_text(
        json.dumps(_reference([_event("1", 0.0, 5.0, "a woman in a red cloak fights a bandit")]))
    )

    result = human_ad_eval.run(tmp_path, reference_path)

    assert (tmp_path / "human_ad_eval.json").is_file()
    assert result["event_coverage_rate"] == pytest.approx(1.0)


def test_run_missing_schedule_raises(tmp_path):
    reference_path = tmp_path / "human_ad.json"
    reference_path.write_text(json.dumps(_reference([])))

    with pytest.raises(FileNotFoundError):
        human_ad_eval.run(tmp_path, reference_path)


def test_prior_unrelated_scene_cannot_get_later_credit():
    result = human_ad_eval.score_against_human_ad(
        _schedule([_placement(0, 1, 1, "sintel battles the bandit")]),
        _reference([_event("later", 8, 10, "sintel battles the bandit")]),
    )
    assert result["event_coverage_rate"] == 0
