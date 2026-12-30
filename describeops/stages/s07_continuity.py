"""S7 — continuity.

Reads S6's `scenes.json` and resolves each shot's entity mentions against
a running registry, so later drafts can say "Maria returns" instead of
"a woman appears" every time she's on screen — the known failure mode of
naive per-scene VLM pipelines that plan §2 flags for the writeup.

Resolution is two-stage per plan §2: a `sentence-transformers`
(BAAI/bge-small-en-v1.5) embedding similarity pass pre-filters the
registry down to a handful of plausible candidates, then an LLM call
(via `llm/client.py`) decides which candidate (if any) the new mention
actually matches. Entities with no candidates above the similarity
threshold are registered as new without spending an LLM call at all —
the embedding pass is a pre-filter, not a replacement for judgment.

Default backend is "local" (Qwen2.5-VL-7B-Instruct) per CLAUDE.md.
`backend="claude"` and `backend="gemini"` are optional comparison arms —
pass one explicitly, neither is ever the default.

Input: `run_dir/scenes.json`, as written by `s06_scenes.run`. Shots whose
scene entry carries an `"error"` key (S6 failed to parse that shot) are
skipped — they have no entities to resolve.

Output JSON (`entities.json`)::

    {
        "video_id": str,
        "source_path": str,
        "backend": str,
        "model": str,
        "entities": [
            {
                "entity_id": str,          # e.g. "entity_0001"
                "canonical_desc": str,     # first-seen description
                "attributes": [str, ...],  # deduped union across mentions
                "mentions": [
                    {"shot_index": int, "desc": str, "attributes": [str, ...]}
                ]
            }
        ],
        "shot_entity_map": {"<shot_index>": [entity_id, ...]},
        "resolution_errors": [
            {"shot_index": int, "desc": str, "error": str}
        ]
    }

A malformed resolution response gets one repair attempt (re-prompted
with the parse error); if that also fails, the mention is registered as
a new entity (safer than a wrong merge) and the failure is recorded in
`resolution_errors` rather than crashing the stage.

Re-running `run()` overwrites entities.json in place — this stage is
idempotent and safe to re-run via `describeops run --from-stage 7`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from describeops._compat import stub_broken_torchcodec
from describeops.llm import client as llm_client

_EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
_SIMILARITY_THRESHOLD = 0.65
_MAX_CANDIDATES = 3

_EMBEDDING_MODEL_CACHE: dict[str, Any] = {}


class ContinuityError(RuntimeError):
    """Raised when continuity resolution can't proceed (e.g. no scenes.json)."""


def _load_embedding_model() -> Any:
    if _EMBEDDING_MODEL_NAME not in _EMBEDDING_MODEL_CACHE:
        stub_broken_torchcodec()
        from sentence_transformers import SentenceTransformer

        _EMBEDDING_MODEL_CACHE[_EMBEDDING_MODEL_NAME] = SentenceTransformer(_EMBEDDING_MODEL_NAME, device="cpu")
    return _EMBEDDING_MODEL_CACHE[_EMBEDDING_MODEL_NAME]


def _entity_text(desc: str, attributes: list[str]) -> str:
    if attributes:
        return f"{desc} ({', '.join(attributes)})"
    return desc


def _embed(text: str) -> np.ndarray:
    model = _load_embedding_model()
    return model.encode(text)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def _strip_markdown_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    return text


def _parse_match_response(text: str, candidate_ids: set[str]) -> str | None:
    data = json.loads(_strip_markdown_fence(text))
    if data is None:
        return None
    if not isinstance(data, dict):
        raise ValueError("expected entity match object or null")
    match_id = data.get("match_entity_id")
    if match_id is None:
        return None
    match_id = str(match_id)
    # some backends (observed with the local Qwen model) emit the JSON
    # string "null" rather than the JSON literal null for "no match" --
    # treat it the same way rather than rejecting it as an invalid id.
    if match_id.strip().lower() in ("null", "none"):
        return None
    if match_id not in candidate_ids:
        raise ValueError(f"model returned entity_id {match_id!r} not among candidates {candidate_ids}")
    return match_id


def _build_resolve_prompt(
    shot_index: int, desc: str, attributes: list[str], candidates: list[dict[str, Any]]
) -> str:
    new_entity_json = json.dumps({"desc": desc, "attributes": attributes})
    candidates_json = json.dumps(
        [
            {"entity_id": c["entity_id"], "desc": c["canonical_desc"], "attributes": c["attributes"]}
            for c in candidates
        ]
    )
    return (
        "You are resolving character/object continuity across shots in a video, "
        'so later drafts can say "Maria returns" instead of "a woman appears" '
        "every time she's on screen.\n\n"
        f"New entity mention (from shot {shot_index}):\n{new_entity_json}\n\n"
        "Candidate existing entities it might match (already-seen characters/"
        f"objects, ranked by embedding similarity):\n{candidates_json}\n\n"
        "Require compatible visible features. Do not match merely because both are people. "
        "Does the new mention refer to one of these candidates, or is it a "
        "genuinely new character/object? Respond with ONLY a JSON object "
        '(no markdown fences, no commentary): {"match_entity_id": "<id>" or null}'
    )


def _resolve_mention(
    shot_index: int,
    desc: str,
    attributes: list[str],
    candidates: list[dict[str, Any]],
    backend: str,
    model: str,
    db_path: Path,
) -> tuple[str | None, str | None]:
    """Returns (matched_entity_id_or_None, error_or_None)."""
    candidate_ids = {c["entity_id"] for c in candidates}
    prompt = _build_resolve_prompt(shot_index, desc, attributes, candidates)

    text = llm_client.complete(
        stage="s07_continuity",
        model=model,
        messages=[{"role": "user", "content": prompt}],
        backend=backend,
        db_path=db_path,
    )

    try:
        return _parse_match_response(text, candidate_ids), None
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        repair_prompt = (
            f"{prompt}\n\nYour previous response could not be parsed as JSON "
            f"(error: {exc}). Previous response:\n{text}\n\n"
            "Reply again with ONLY the corrected JSON object."
        )
        repaired_text = llm_client.complete(
            stage="s07_continuity",
            model=model,
            messages=[{"role": "user", "content": repair_prompt}],
            backend=backend,
            db_path=db_path,
        )
        try:
            return _parse_match_response(repaired_text, candidate_ids), None
        except (json.JSONDecodeError, TypeError, ValueError) as repair_exc:
            return None, f"failed to parse resolution response after repair: {repair_exc}"


def _label(text: str) -> str:
    return re.sub(r"^(the|a|an) ", "", " ".join(re.findall(r"\w+", text.casefold())))


_HAIR = re.compile(r"\b(black|brown|red|blond|blonde|grey|gray|white|blue|green|pink|purple) hair(?:ed)?\b")
_PERSON = re.compile(r"\b(woman|man|girl|boy|person)\b")


def _traits(text: str) -> tuple[str, str]:
    label = _label(text)
    role = _PERSON.search(label)
    hair = _HAIR.search(label)
    color = hair[1] if hair else ""
    if "bald" in label.split():
        color = "bald"
    return (role[1] if role else "", {"grey": "gray", "blonde": "blond"}.get(color, color))


def _compatible(left: str, right: str) -> bool:
    a, b = _traits(left), _traits(right)
    groups = {"woman": "f", "girl": "f", "man": "m", "boy": "m"}
    if ((a[1] == "bald" and re.search(r"\bhair(?:ed)?\b", _label(right)))
            or (b[1] == "bald" and re.search(r"\bhair(?:ed)?\b", _label(left)))):
        return False
    if a[0] in groups and b[0] in groups and groups[a[0]] != groups[b[0]]:
        return False
    return not (a[1] and b[1] and a[1] != b[1])


def _consistent_view(scene, earlier):
    # A clothing histogram alone is weak evidence, especially on monochrome film.
    # For anonymous captions require a repeated view. A changed angle may fragment
    # one identity, but should not transfer it to another actor.
    if scene["shot_index"] - earlier["shot_index"] > 6:
        return False
    paths = [item.get("keyframe_path") for item in (scene, earlier)]
    if not any(paths):
        return True  # Legacy metadata without a frame reference.
    import cv2

    vectors = []
    for path in paths:
        if not path or not Path(path).is_file():
            return False
        frame = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if frame is None:
            return False
        tile = cv2.resize(frame, (16, 12), interpolation=cv2.INTER_AREA).astype(float)
        if tile.std() < 5:
            return False
        vectors.append(((tile - tile.mean()) / tile.std()).ravel())
    return float(np.mean(vectors[0] * vectors[1])) >= .5


def _recent_match(desc: str, shot_index: int, candidates: list[dict]) -> str | None:
    # Generic labels ("a man") cannot establish identity on their own.
    label = _label(desc)
    if len(label.split()) < 3:
        return None
    role, hair = _traits(desc)
    matches = []
    for entity in candidates:
        if shot_index - entity["mentions"][-1]["shot_index"] > 3:
            continue
        earlier = entity["canonical_desc"]
        if _label(earlier) == label or (role and hair and _traits(earlier) == (role, hair)):
            matches.append(entity["entity_id"])
    return matches[0] if len(matches) == 1 else None


def _across_cut(scene, previous, registry, desc, model, db_path):
    """Check a unique, conflicting hair label against the two sides of a cut."""
    role, hair = _traits(desc)
    if (not previous or not role or not hair or hair == "bald"
            or len(scene["entities"]) != 1 or not scene.get("frame_paths")
            or not previous.get("frame_paths") or scene["shot_index"] != previous["shot_index"] + 1):
        return None
    candidates = [
        e for e in registry if e["mentions"][-1]["shot_index"] == previous["shot_index"]
        and _traits(e["mentions"][-1]["desc"])[0] == role
    ]
    if len(candidates) != 1:
        return None
    other = _traits(candidates[0]["mentions"][-1]["desc"])[1]
    if not other or other in ("bald", hair):
        return None
    answer = llm_client.describe_image(
        stage="s07_visual_match", model=model,
        image_path=[previous["frame_paths"][-1], scene["frame_paths"][0]],
        prompt=(f"Is the {role} in the first frame the same character as the {role} "
                "in the second frame? Compare face, hairstyle and clothes. "
                "Answer only yes if clearly the same, otherwise no."),
        max_tokens=5, backend="local", db_path=db_path,
    )
    if answer.strip().lower().strip(".!") == "yes":
        return candidates[0]["entity_id"]
    return None


def run(
    run_dir: str | Path,
    backend: str = "local",
    model: str | None = None,
    db_path: str | Path = llm_client.DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Resolve entity continuity across shots and write entities.json.

    Args:
        run_dir: run directory containing `scenes.json` (from S6 scenes).
        backend: "local" (default, Qwen2.5-VL), "claude", or "gemini"
            (comparison arms).
        model: model name; defaults per backend if not given.
        db_path: SQLite file for llm/client.py's cost/trace log.

    Returns:
        The entities.json dict (also written to `run_dir/entities.json`).
    """
    run_dir = Path(run_dir)
    scenes_json_path = run_dir / "scenes.json"
    if not scenes_json_path.is_file():
        raise FileNotFoundError(f"scenes.json not found in {run_dir}; run S6 scenes first")

    scenes_data = json.loads(scenes_json_path.read_text())

    if model is None:
        model = {
            "local": llm_client.DEFAULT_LOCAL_VLM_MODEL,
            "claude": llm_client.DEFAULT_CLAUDE_VISION_MODEL,
            "gemini": llm_client.DEFAULT_GEMINI_MODEL,
        }.get(backend, llm_client.DEFAULT_LOCAL_VLM_MODEL)

    db_path = Path(db_path)

    registry: list[dict[str, Any]] = []
    embeddings: dict[str, np.ndarray] = {}

    def vector(label: str) -> np.ndarray:
        if label not in embeddings:
            embeddings[label] = _embed(label)
        return embeddings[label]
    shot_entity_map: dict[str, list[str]] = {}
    resolution_errors: list[dict[str, Any]] = []
    next_id = 1
    visual_ids = {}
    by_index = {s["shot_index"]: s for s in scenes_data["scenes"] if "error" not in s}

    for offset, scene in enumerate(scenes_data["scenes"]):
        if "error" in scene:
            continue

        shot_index = scene["shot_index"]
        seen_in_shot: list[str] = []

        people = scene.get("evidence", {}).get("people", [])
        track = people[0].get("track_id") if len(people) == len(scene.get("entities", [])) == 1 else None
        for entity in scene.get("entities", []):
            desc = entity["desc"]
            attributes = entity.get("attributes", [])
            available = [
                e for e in registry if e["entity_id"] not in seen_in_shot
                and _compatible(desc, e["canonical_desc"])
                and _compatible(desc, e["mentions"][-1]["desc"])
            ]
            # A generic person label or two identical candidates cannot
            # establish which individual is on screen.
            if _label(desc) in {"woman", "man", "person", "child", "boy", "girl"}:
                available = []
            if sum(_label(e["canonical_desc"]) == _label(desc) for e in available) > 1:
                available = []
            visual = track if _traits(desc)[0] else None
            if visual:
                available = [e for e in registry if e["entity_id"] == visual_ids.get(visual)
                             and _compatible(desc, e["canonical_desc"])
                             and _compatible(desc, e["mentions"][-1]["desc"])]
                if available and scene.get("caption_model"):
                    last = available[0]["mentions"][-1]["shot_index"]
                    if not _consistent_view(scene, by_index[last]):
                        available = []
            matched_id = available[0]["entity_id"] if visual and available else _recent_match(
                desc, shot_index, available
            )
            if not matched_id and not visual and offset and backend == "local":
                matched_id = _across_cut(
                    scene, scenes_data["scenes"][offset - 1], registry, desc, model, db_path
                )
            if not matched_id and available:
                query = vector(_entity_text(desc, attributes))
                scored = []
                for candidate in available:
                    first = candidate["mentions"][0]
                    similarity = _cosine_similarity(query, vector(_entity_text(first["desc"], first["attributes"])))
                    if similarity >= _SIMILARITY_THRESHOLD:
                        scored.append((similarity, candidate))
                scored.sort(key=lambda pair: pair[0], reverse=True)
                candidates = [entry for _, entry in scored[:_MAX_CANDIDATES]]
            else:
                candidates = []
            if candidates:
                matched_id, error = _resolve_mention(
                    shot_index, desc, attributes, candidates, backend, model, db_path
                )
                if error is not None:
                    resolution_errors.append(
                        {"shot_index": shot_index, "desc": desc, "error": error}
                    )

            if matched_id is not None:
                entry = next(e for e in registry if e["entity_id"] == matched_id)
                entry["mentions"].append(
                    {"shot_index": shot_index, "desc": desc, "attributes": attributes}
                )
                for attr in attributes:
                    if attr not in entry["attributes"]:
                        entry["attributes"].append(attr)
            else:
                entity_id = f"entity_{next_id:04d}"
                next_id += 1
                registry.append(
                    {
                        "entity_id": entity_id,
                        "canonical_desc": desc,
                        "attributes": list(attributes),
                        "mentions": [
                            {"shot_index": shot_index, "desc": desc, "attributes": attributes}
                        ],
                    }
                )
                matched_id = entity_id

            if visual:
                visual_ids[visual] = matched_id
            if matched_id not in seen_in_shot:
                seen_in_shot.append(matched_id)

        if seen_in_shot:
            shot_entity_map[str(shot_index)] = seen_in_shot

    result: dict[str, Any] = {
        "video_id": scenes_data["video_id"],
        "source_path": scenes_data["source_path"],
        "backend": backend,
        "model": model,
        "entities": registry,
        "shot_entity_map": shot_entity_map,
        "resolution_errors": resolution_errors,
        "visual_ids": visual_ids,
    }

    (run_dir / "entities.json").write_text(json.dumps(result, indent=2))

    return result
