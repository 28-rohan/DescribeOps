"""Golden-set comparison against a real human AD reference track.

Scores our system's actual placements (`schedule.json`, S9) against a
human-authored reference AD track (see `eval/golden/sintel_clip_human_ad.json`
for provenance and time-alignment notes), per plan §2's "Semantic
similarity" and "Event coverage" metrics:

- **Semantic similarity**: for each reference event, the best cosine
  similarity (bge-small embeddings, same model S7 continuity uses)
  between its text and any of our placements' text.
- **Event coverage**: % of reference events where a semantically similar
  placement (similarity >= 0.5) both exists AND completes
  (`start + duration`) at or before the event's `end_sec` -- "describe
  before it matters," the same completion-before-anchor rule the solver
  itself enforces (plan §2, rule 3).

Only candidate placements that start inside the event and complete in time are considered for the
best-match search; a placement that would only "match" after the event
has already passed isn't a real match for coverage purposes, even if
its text is semantically closest.

Not a pipeline stage -- no `run_dir` schema of its own; reads S9's
`schedule.json` and a reference events file, writes `human_ad_eval.json`
into the same directory as `schedule.json`.

Output JSON (`human_ad_eval.json`)::

    {
        "video_id": str,
        "num_events": int,
        "event_coverage_rate": float,
        "mean_similarity": float,
        "results": [
            {
                "event_id": str, "begin_sec": float, "end_sec": float, "text": str,
                "best_placement_shot_index": int | null,
                "best_placement_text": str | null,
                "similarity": float,
                "described_before_end": bool,
                "covered": bool
            }
        ]
    }
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from describeops._compat import stub_broken_torchcodec

_EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
_SIMILARITY_THRESHOLD = 0.5

_EMBEDDING_MODEL_CACHE: dict[str, Any] = {}


def _load_embedding_model() -> Any:
    if _EMBEDDING_MODEL_NAME not in _EMBEDDING_MODEL_CACHE:
        stub_broken_torchcodec()
        from sentence_transformers import SentenceTransformer

        _EMBEDDING_MODEL_CACHE[_EMBEDDING_MODEL_NAME] = SentenceTransformer(_EMBEDDING_MODEL_NAME)
    return _EMBEDDING_MODEL_CACHE[_EMBEDDING_MODEL_NAME]


def _embed(text: str) -> np.ndarray:
    return _load_embedding_model().encode(text)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def score_against_human_ad(schedule: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    """Score `schedule`'s placements against `reference`'s human AD events."""
    placements = schedule["placements"]
    placement_embeddings = [_embed(p["text"]) for p in placements]

    results = []
    for event in reference["events"]:
        event_embedding = _embed(event["text"])
        in_time_candidates = [
            (i, p) for i, p in enumerate(placements)
            if event["begin_sec"] <= p["start"]
            and p["start"] + p["duration"] <= event["end_sec"] + 1e-6
        ]

        best_index: int | None = None
        best_similarity = 0.0
        for i, p in in_time_candidates:
            sim = _cosine_similarity(event_embedding, placement_embeddings[i])
            if sim > best_similarity:
                best_similarity = sim
                best_index = i

        described_before_end = best_index is not None
        covered = described_before_end and best_similarity >= _SIMILARITY_THRESHOLD

        results.append(
            {
                "event_id": event["event_id"],
                "begin_sec": event["begin_sec"],
                "end_sec": event["end_sec"],
                "text": event["text"],
                "best_placement_shot_index": placements[best_index]["shot_index"]
                if best_index is not None
                else None,
                "best_placement_text": placements[best_index]["text"] if best_index is not None else None,
                "similarity": best_similarity,
                "described_before_end": described_before_end,
                "covered": covered,
            }
        )

    num_events = len(results)
    num_covered = sum(1 for r in results if r["covered"])
    mean_similarity = sum(r["similarity"] for r in results) / num_events if num_events else 0.0

    return {
        "num_events": num_events,
        "event_coverage_rate": num_covered / num_events if num_events else 1.0,
        "mean_similarity": mean_similarity,
        "results": results,
    }


def run(run_dir: str | Path, reference_path: str | Path) -> dict[str, Any]:
    """Score S9's schedule.json against a human AD reference and write human_ad_eval.json.

    Args:
        run_dir: run directory containing `schedule.json` (S9 solve).
        reference_path: path to a human AD reference JSON file (see
            `eval/golden/sintel_clip_human_ad.json` for the shape).

    Returns:
        The human_ad_eval.json dict (also written to `run_dir/human_ad_eval.json`).
    """
    run_dir = Path(run_dir)
    schedule_path = run_dir / "schedule.json"
    if not schedule_path.is_file():
        raise FileNotFoundError(f"schedule.json not found in {run_dir}; run S9 solve first")

    schedule = json.loads(schedule_path.read_text())
    reference = json.loads(Path(reference_path).read_text())

    scored = score_against_human_ad(schedule, reference)
    result: dict[str, Any] = {"video_id": schedule["video_id"], **scored}

    (run_dir / "human_ad_eval.json").write_text(json.dumps(result, indent=2))

    return result
