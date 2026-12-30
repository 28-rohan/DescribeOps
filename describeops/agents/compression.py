"""Compression agent — shortens a draft description to fit a duration budget.

Unlike S6/7/8, which inline their LLM calls directly in `stages/` (fine
there, since those are 1:1 stage-orchestration calls), compression is
factored into `agents/` because it's invoked as a callback from inside
S9's solver repair loop, potentially per draft per repair attempt, and
`solver/scheduler.py` must stay free of any `llm/`/`agents/` imports per
CLAUDE.md — so it needs to be independently mockable/swappable rather
than owned by one stage's orchestration.

Not a pipeline stage — no JSON schema, no run_dir. `compress_text()` is
the callback `s09_solve.py` wires into `scheduler.solve(compress_fn=...)`.
"""

from __future__ import annotations

import re
from pathlib import Path

from describeops.llm import client as llm_client


def preserve_actions(text: str, target_duration: float) -> str | None:
    """Try dropping an intervening participial modifier before losing a second action."""
    match = re.fullmatch(
        r"([^,]+), (?:[a-z]+ing [^,]+), ((?:while|as) [^,]+[.!?])", text
    )
    if match is None or not re.search(r"\b(?:is|are|was|were|has|have)\b", match[1]):
        return None
    result = f"{match[1]}, {match[2]}"
    if len(result.split()) <= target_duration * 2.25:
        return result
    return None


def compress_text(
    text: str,
    target_duration: float,
    backend: str = "local",
    model: str | None = None,
    db_path: str | Path = llm_client.DEFAULT_DB_PATH,
) -> str:
    """Shorten `text` to fit a hard duration budget, via an LLM call.

    Args:
        text: the original draft description.
        target_duration: the hard budget (seconds) the shortened text
            should fit within once synthesized — a target for the model
            to aim for, not a guarantee (the caller re-measures the
            actual result via TTS).
        backend: "local" (default, Qwen2.5-VL), "claude", or "gemini".
        model: model name; defaults per backend if not given.
        db_path: SQLite file for llm/client.py's cost/trace log.

    Returns:
        The shortened text.
    """
    from describeops.llm.vision import generate_many, shared_model

    shared = shared_model() if backend == "local" and model is None else None
    if model is None:
        model = {
            "local": llm_client.DEFAULT_LOCAL_VLM_MODEL,
            "claude": llm_client.DEFAULT_CLAUDE_VISION_MODEL,
            "gemini": llm_client.DEFAULT_GEMINI_MODEL,
        }.get(backend, llm_client.DEFAULT_LOCAL_VLM_MODEL)

    prompt = (
        "Shorten this audio description sentence so it can be spoken in "
        f"at most {max(1, int(target_duration * 1.9))} words ({target_duration:.1f} seconds), while keeping it "
        "objective, present tense, and preserving the single most "
        "important visual detail. Respond with ONLY the shortened "
        "sentence -- no quotes, no commentary, no preamble.\n\n"
        f"Original: {text}"
    )

    if shared:
        compact = preserve_actions(text, target_duration)
        if compact:
            return compact
        # A text-only turn on the existing caption model avoids loading a second VLM.
        response = llm_client._dispatch_and_log(
            "s09_solve_compress", "local", shared, db_path,
            lambda: generate_many(shared, [([], prompt)], max_tokens=40)[0],
        )
        line = response.strip().strip('"')
        if not line or "\n" in line or not any(c.isalpha() for c in line):
            raise ValueError("invalid compact narration")
        return line

    return llm_client.complete(
        stage="s09_solve_compress",
        model=model,
        messages=[{"role": "user", "content": prompt}],
        backend=backend,
        db_path=db_path,
        max_tokens=64,
    ).strip()
