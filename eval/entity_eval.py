"""Deferred W5-6 entity/continuity eval.

Scores S7's actual entity resolution (`entities.json`) against a
hand-labeled set of ground-truth "same entity across shots" pairs
(`eval/entity_pairs.json`), per the plan's W5-6 checklist item: "Build a
tiny eval here: 20 hand-labeled 'same entity across shots' pairs,
measure resolution accuracy."

A pair references two mentions by `(shot_index, desc)`, matching
`entities.json`'s `entities[*].mentions[*]` shape exactly (S7's mention
text is unique enough per shot to serve as a lookup key here). For each
pair, "predicted same" is whether the two mentions resolved to the same
`entity_id`; this is compared against the hand-labeled `same_entity`
ground truth.

Not a pipeline stage -- no `run_dir` schema of its own; reads S7's
`entities.json` and a ground-truth pairs file, writes `entity_eval.json`
into the same directory as `entities.json`.

Output JSON (`entity_eval.json`)::

    {
        "video_id": str,
        "num_pairs": int,
        "num_correct": int,
        "accuracy": float,
        "true_positives": int,
        "false_positives": int,
        "true_negatives": int,
        "false_negatives": int,
        "precision": float,
        "recall": float,
        "results": [
            {
                "shot_a": int, "desc_a": str, "shot_b": int, "desc_b": str,
                "ground_truth_same": bool, "predicted_same": bool, "correct": bool
            }
        ]
    }
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _build_mention_lookup(entities: dict[str, Any]) -> dict[tuple[int, str], str]:
    lookup: dict[tuple[int, str], str] = {}
    for entity in entities["entities"]:
        for mention in entity["mentions"]:
            lookup[(mention["shot_index"], mention["desc"])] = entity["entity_id"]
    return lookup


def score_entity_pairs(entities: dict[str, Any], pairs: list[dict[str, Any]]) -> dict[str, Any]:
    """Score S7's resolution in `entities` against hand-labeled `pairs`.

    Raises `KeyError` if a pair references a `(shot_index, desc)` mention
    that isn't in `entities` -- a mismatch between the ground-truth file
    and the entities.json it's meant to score, not something to guess past.
    """
    lookup = _build_mention_lookup(entities)

    results = []
    true_positives = false_positives = true_negatives = false_negatives = 0

    for pair in pairs:
        try:
            id_a = lookup[(pair["shot_a"], pair["desc_a"])]
            id_b = lookup[(pair["shot_b"], pair["desc_b"])]
        except KeyError as exc:
            raise KeyError(f"mention not found in entities.json: {exc}") from exc

        predicted_same = id_a == id_b
        ground_truth_same = pair["same_entity"]
        correct = predicted_same == ground_truth_same

        if ground_truth_same and predicted_same:
            true_positives += 1
        elif ground_truth_same and not predicted_same:
            false_negatives += 1
        elif not ground_truth_same and predicted_same:
            false_positives += 1
        else:
            true_negatives += 1

        results.append(
            {
                "shot_a": pair["shot_a"],
                "desc_a": pair["desc_a"],
                "shot_b": pair["shot_b"],
                "desc_b": pair["desc_b"],
                "ground_truth_same": ground_truth_same,
                "predicted_same": predicted_same,
                "correct": correct,
            }
        )

    num_pairs = len(pairs)
    num_correct = sum(1 for r in results if r["correct"])
    predicted_positives = true_positives + false_positives
    actual_positives = true_positives + false_negatives

    return {
        "num_pairs": num_pairs,
        "num_correct": num_correct,
        "accuracy": num_correct / num_pairs if num_pairs else 1.0,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "true_negatives": true_negatives,
        "false_negatives": false_negatives,
        "precision": true_positives / predicted_positives if predicted_positives else 0.0,
        "recall": true_positives / actual_positives if actual_positives else 0.0,
        "results": results,
    }


def run(run_dir: str | Path, pairs_path: str | Path) -> dict[str, Any]:
    """Score S7's entities.json against a hand-labeled pairs file and write entity_eval.json.

    Args:
        run_dir: run directory containing `entities.json` (S7 continuity).
        pairs_path: path to a ground-truth pairs JSON file (see
            `eval/entity_pairs.json`'s `"pairs"` list for the shape).

    Returns:
        The entity_eval.json dict (also written to `run_dir/entity_eval.json`).
    """
    run_dir = Path(run_dir)
    entities_path = run_dir / "entities.json"
    if not entities_path.is_file():
        raise FileNotFoundError(f"entities.json not found in {run_dir}; run S7 continuity first")

    entities = json.loads(entities_path.read_text())
    pairs_data = json.loads(Path(pairs_path).read_text())

    scored = score_entity_pairs(entities, pairs_data["pairs"])
    result: dict[str, Any] = {"video_id": entities["video_id"], **scored}

    (run_dir / "entity_eval.json").write_text(json.dumps(result, indent=2))

    return result
