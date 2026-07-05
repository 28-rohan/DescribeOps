"""Critic agent — reviews a placed AD description against style guidelines.

RAG-backed per plan §2: `describeops/agents/ad_guidelines.py`'s rule
corpus is indexed in ChromaDB (embedded with the same
`BAAI/bge-small-en-v1.5` model S7 continuity uses, for consistency); a
review call retrieves the handful of rules most relevant to the
description under review, then an LLM call (via `llm/client.py`)
decides `{pass | revise, cited_rule, reason}`. `review_and_revise()`
wraps this in the plan's "one revision loop max": on `revise`, a second
LLM call rewrites the text per the critic's stated reason, and the
critic reviews once more -- it never loops a third time.

Not a pipeline stage -- no JSON schema, no run_dir. Intended to be
wired in as an optional post-S9 (or post-S8) check; not yet called from
any stage module.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import chromadb

from describeops._compat import stub_broken_torchcodec
from describeops.agents.ad_guidelines import RULES
from describeops.llm import client as llm_client

_EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
_EMBEDDING_MODEL_CACHE: dict[str, Any] = {}
_COLLECTION_NAME = "ad_guidelines"
DEFAULT_PERSIST_DIR = Path("runs") / ".chroma"


class CriticError(RuntimeError):
    """Raised when the critic can't parse a review response after repair."""


def _load_embedding_model() -> Any:
    if _EMBEDDING_MODEL_NAME not in _EMBEDDING_MODEL_CACHE:
        stub_broken_torchcodec()
        from sentence_transformers import SentenceTransformer

        _EMBEDDING_MODEL_CACHE[_EMBEDDING_MODEL_NAME] = SentenceTransformer(_EMBEDDING_MODEL_NAME)
    return _EMBEDDING_MODEL_CACHE[_EMBEDDING_MODEL_NAME]


def _embed(text: str) -> list[float]:
    model = _load_embedding_model()
    return model.encode(text).tolist()


def build_index(persist_dir: str | Path = DEFAULT_PERSIST_DIR) -> chromadb.api.models.Collection.Collection:
    """Get (or build, if empty) the ChromaDB collection of AD guideline rules."""
    client = chromadb.PersistentClient(path=str(persist_dir))
    collection = client.get_or_create_collection(_COLLECTION_NAME)

    if collection.count() == 0:
        collection.add(
            ids=[rule["rule_id"] for rule in RULES],
            embeddings=[_embed(rule["text"]) for rule in RULES],
            documents=[rule["text"] for rule in RULES],
            metadatas=[{"source": rule["source"], "section": rule["section"]} for rule in RULES],
        )

    return collection


def retrieve_relevant_rules(
    text: str, collection: chromadb.api.models.Collection.Collection, n_results: int = 3
) -> list[dict[str, Any]]:
    """Returns the `n_results` guideline rules most relevant to `text`."""
    result = collection.query(query_embeddings=[_embed(text)], n_results=n_results)
    return [
        {"rule_id": rule_id, "text": document, **metadata}
        for rule_id, document, metadata in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0]
        )
    ]


def _strip_markdown_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    return text


def _build_review_prompt(
    text: str, shot_context: str, candidate_rules: list[dict[str, Any]]
) -> str:
    rules_json = json.dumps(
        [{"rule_id": r["rule_id"], "text": r["text"]} for r in candidate_rules]
    )
    return (
        "You are a critic reviewing an audio description (AD) line against "
        "style guidelines, for a blind/low-vision viewer.\n\n"
        f"Shot context: {shot_context}\n\n"
        f"Proposed AD line: {text!r}\n\n"
        f"Relevant style guideline rules:\n{rules_json}\n\n"
        "Does this AD line violate any of these rules? Respond with ONLY a "
        'JSON object (no markdown fences, no commentary): {"verdict": "pass" '
        'or "revise", "cited_rule": "<rule_id>" or null, "reason": "<short '
        'explanation>"}. cited_rule must be one of the rule_ids above, or '
        "null if verdict is \"pass\"."
    )


def _parse_review_response(text: str, candidate_ids: set[str]) -> dict[str, Any]:
    data = json.loads(_strip_markdown_fence(text))
    verdict = data["verdict"]
    if verdict not in ("pass", "revise"):
        raise ValueError(f"unexpected verdict {verdict!r}")
    cited_rule = data.get("cited_rule")
    if cited_rule is not None and cited_rule not in candidate_ids:
        raise ValueError(f"model returned cited_rule {cited_rule!r} not among candidates {candidate_ids}")
    return {"verdict": verdict, "cited_rule": cited_rule, "reason": data.get("reason", "")}


def review_description(
    text: str,
    shot_context: str,
    collection: chromadb.api.models.Collection.Collection,
    backend: str = "local",
    model: str | None = None,
    db_path: str | Path = llm_client.DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Review one AD line against the retrieved guideline rules.

    Returns `{"verdict": "pass"|"revise", "cited_rule": str|None, "reason": str}`.
    A malformed response gets one repair attempt (re-prompted with the parse
    error); if that also fails, raises `CriticError` rather than guessing.
    """
    candidates = retrieve_relevant_rules(text, collection)
    candidate_ids = {c["rule_id"] for c in candidates}
    prompt = _build_review_prompt(text, shot_context, candidates)

    response = llm_client.complete(
        stage="critic_review",
        model=model,
        messages=[{"role": "user", "content": prompt}],
        backend=backend,
        db_path=db_path,
    )

    try:
        return _parse_review_response(response, candidate_ids)
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        repair_prompt = (
            f"{prompt}\n\nYour previous response could not be parsed "
            f"(error: {exc}). Previous response:\n{response}\n\n"
            "Reply again with ONLY the corrected JSON object."
        )
        repaired = llm_client.complete(
            stage="critic_review",
            model=model,
            messages=[{"role": "user", "content": repair_prompt}],
            backend=backend,
            db_path=db_path,
        )
        try:
            return _parse_review_response(repaired, candidate_ids)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as repair_exc:
            raise CriticError(
                f"failed to parse critic response after repair: {repair_exc}"
            ) from repair_exc


def _revise_text(
    text: str,
    reason: str,
    backend: str,
    model: str | None,
    db_path: str | Path,
) -> str:
    prompt = (
        "Rewrite this audio description line to fix the style issue noted "
        "below. Keep it factual and concise -- do not add new visual "
        "details that weren't in the original.\n\n"
        f"Original line: {text!r}\n"
        f"Issue: {reason}\n\n"
        "Respond with ONLY the rewritten line, no commentary or quotes."
    )
    return llm_client.complete(
        stage="critic_revise",
        model=model,
        messages=[{"role": "user", "content": prompt}],
        backend=backend,
        db_path=db_path,
    ).strip()


def review_and_revise(
    text: str,
    shot_context: str,
    collection: chromadb.api.models.Collection.Collection,
    backend: str = "local",
    model: str | None = None,
    db_path: str | Path = llm_client.DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Review a line and, on `revise`, rewrite it once and review again.

    Returns `{"text": str, "verdict": "pass"|"revise", "cited_rule": str|None,
    "reason": str, "revised": bool}`. Never loops more than one revision,
    per plan §2 ("One revision loop max.").
    """
    verdict = review_description(text, shot_context, collection, backend, model, db_path)
    if verdict["verdict"] == "pass":
        return {**verdict, "text": text, "revised": False}

    revised_text = _revise_text(text, verdict["reason"], backend, model, db_path)
    second_verdict = review_description(revised_text, shot_context, collection, backend, model, db_path)
    return {**second_verdict, "text": revised_text, "revised": True}
