import json

import pytest

from eval import entity_eval


def _entities(entity_specs):
    """entity_specs: list of (entity_id, [(shot_index, desc), ...])."""
    return {
        "video_id": "demo",
        "source_path": "demo.mp4",
        "backend": "local",
        "model": "test-model",
        "entities": [
            {
                "entity_id": entity_id,
                "canonical_desc": mentions[0][1],
                "attributes": [],
                "mentions": [{"shot_index": s, "desc": d, "attributes": []} for s, d in mentions],
            }
            for entity_id, mentions in entity_specs
        ],
        "shot_entity_map": {},
        "resolution_errors": [],
    }


def _pair(shot_a, desc_a, shot_b, desc_b, same_entity):
    return {"shot_a": shot_a, "desc_a": desc_a, "shot_b": shot_b, "desc_b": desc_b, "same_entity": same_entity}


def test_all_correct_predictions():
    entities = _entities(
        [
            ("entity_0001", [(0, "a woman"), (2, "the same woman")]),
            ("entity_0002", [(1, "a man")]),
        ]
    )
    pairs = [
        _pair(0, "a woman", 2, "the same woman", True),  # S7 merged -> predicted same -> correct
        _pair(0, "a woman", 1, "a man", False),  # S7 kept separate -> predicted different -> correct
    ]

    result = entity_eval.score_entity_pairs(entities, pairs)

    assert result["accuracy"] == pytest.approx(1.0)
    assert result["num_pairs"] == 2
    assert result["num_correct"] == 2


def test_false_negative_counted_as_incorrect():
    # ground truth says same, but S7 registered them as separate entities
    entities = _entities(
        [
            ("entity_0001", [(0, "a woman")]),
            ("entity_0002", [(2, "the same woman, different angle")]),
        ]
    )
    pairs = [_pair(0, "a woman", 2, "the same woman, different angle", True)]

    result = entity_eval.score_entity_pairs(entities, pairs)

    assert result["accuracy"] == pytest.approx(0.0)
    assert result["results"][0]["predicted_same"] is False
    assert result["results"][0]["correct"] is False


def test_false_positive_counted_as_incorrect():
    # ground truth says different, but S7 wrongly merged them into one entity
    entities = _entities([("entity_0001", [(0, "a woman"), (5, "a different woman")])])
    pairs = [_pair(0, "a woman", 5, "a different woman", False)]

    result = entity_eval.score_entity_pairs(entities, pairs)

    assert result["accuracy"] == pytest.approx(0.0)
    assert result["results"][0]["predicted_same"] is True
    assert result["results"][0]["correct"] is False


def test_precision_recall_breakdown():
    entities = _entities(
        [
            ("entity_0001", [(0, "a"), (1, "b")]),  # predicted same
            ("entity_0002", [(2, "c")]),
            ("entity_0003", [(3, "d")]),
        ]
    )
    pairs = [
        _pair(0, "a", 1, "b", True),  # true positive
        _pair(2, "c", 3, "d", True),  # false negative (predicted different, actually same)
        _pair(0, "a", 2, "c", False),  # true negative
    ]

    result = entity_eval.score_entity_pairs(entities, pairs)

    assert result["true_positives"] == 1
    assert result["false_negatives"] == 1
    assert result["true_negatives"] == 1
    assert result["false_positives"] == 0
    assert result["precision"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(0.5)


def test_mention_not_found_raises_key_error():
    entities = _entities([("entity_0001", [(0, "a woman")])])
    pairs = [_pair(0, "a woman", 1, "not in entities.json", True)]

    with pytest.raises(KeyError):
        entity_eval.score_entity_pairs(entities, pairs)


def test_run_writes_entity_eval_json(tmp_path):
    entities = _entities(
        [
            ("entity_0001", [(0, "a woman"), (2, "the same woman")]),
            ("entity_0002", [(1, "a man")]),
        ]
    )
    (tmp_path / "entities.json").write_text(json.dumps(entities))

    pairs_data = {
        "video_id": "demo",
        "pairs": [
            _pair(0, "a woman", 2, "the same woman", True),
            _pair(0, "a woman", 1, "a man", False),
        ],
    }
    pairs_path = tmp_path / "pairs.json"
    pairs_path.write_text(json.dumps(pairs_data))

    result = entity_eval.run(tmp_path, pairs_path)

    assert (tmp_path / "entity_eval.json").is_file()
    assert result["accuracy"] == pytest.approx(1.0)


def test_run_missing_entities_json_raises(tmp_path):
    pairs_path = tmp_path / "pairs.json"
    pairs_path.write_text(json.dumps({"video_id": "demo", "pairs": []}))

    with pytest.raises(FileNotFoundError):
        entity_eval.run(tmp_path, pairs_path)
