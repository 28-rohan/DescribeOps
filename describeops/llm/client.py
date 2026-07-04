"""LLM/VLM call client — cost, token, and latency logger.

Per CLAUDE.md: all LLM/VLM calls must go through `complete()` here, which
logs tokens, cost, latency, and stage name to SQLite. No raw model calls
elsewhere — `agents/` must call this module, never the Anthropic SDK or a
local model loader directly.

Default backend is "local" (self-hosted Qwen2.5-VL, free — cost is always
logged as $0.0). "claude" is the optional comparison-arm backend for the
golden eval set per plan §1 (Sonnet for drafting/vision, Haiku for
compression) — callers must pass `backend="claude"` explicitly; it is
never the default.

SQLite schema (`llm_calls` table, one row per call), in the file at
`db_path` (default `runs/llm_costs.sqlite3`, created if missing)::

    id                 INTEGER PRIMARY KEY
    timestamp          TEXT     -- ISO 8601 UTC
    stage              TEXT     -- e.g. "s06_scenes"
    backend            TEXT     -- "local" | "claude"
    model              TEXT
    prompt_tokens      INTEGER
    completion_tokens  INTEGER
    cost_usd           REAL     -- 0.0 for "local"
    latency_sec        REAL
"""

from __future__ import annotations

import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_DEFAULT_DB_PATH = Path("runs") / "llm_costs.sqlite3"

# USD per 1M tokens: (input, output). Only models this project actually
# calls need an entry — per plan §1, Sonnet for drafting/vision, Haiku for
# compression, on the optional comparison arm.
_CLAUDE_PRICING: dict[str, tuple[float, float]] = {
    "claude-sonnet-5": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
}


class LLMClientError(RuntimeError):
    """Raised for backend/pricing errors in the LLM client."""


def _init_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS llm_calls (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                stage TEXT NOT NULL,
                backend TEXT NOT NULL,
                model TEXT NOT NULL,
                prompt_tokens INTEGER NOT NULL,
                completion_tokens INTEGER NOT NULL,
                cost_usd REAL NOT NULL,
                latency_sec REAL NOT NULL
            )
            """
        )


def _estimate_cost(backend: str, model: str, prompt_tokens: int, completion_tokens: int) -> float:
    if backend == "local":
        return 0.0
    if backend == "claude":
        pricing = _CLAUDE_PRICING.get(model)
        if pricing is None:
            raise LLMClientError(f"no pricing entry for claude model {model!r}")
        input_price, output_price = pricing
        return (prompt_tokens / 1_000_000) * input_price + (
            completion_tokens / 1_000_000
        ) * output_price
    raise LLMClientError(f"unknown backend {backend!r}; expected 'local' or 'claude'")


def _log_call(
    db_path: Path,
    stage: str,
    backend: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    cost_usd: float,
    latency_sec: float,
) -> None:
    _init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO llm_calls
                (timestamp, stage, backend, model, prompt_tokens,
                 completion_tokens, cost_usd, latency_sec)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                stage,
                backend,
                model,
                prompt_tokens,
                completion_tokens,
                cost_usd,
                latency_sec,
            ),
        )


def get_calls(db_path: str | Path = _DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Read back logged calls, oldest first. Used by tests and cost analysis (W12)."""
    db_path = Path(db_path)
    if not db_path.is_file():
        return []
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM llm_calls ORDER BY id").fetchall()
    return [dict(row) for row in rows]


def _call_local(model: str, messages: list[dict[str, Any]], **kwargs: Any) -> tuple[str, int, int]:
    raise NotImplementedError(
        "local Qwen2.5-VL backend not implemented yet -- build this out in "
        "llm/client.py when S6 scene understanding needs it (plan §1)."
    )


def _call_claude(
    model: str, messages: list[dict[str, Any]], max_tokens: int = 1024, **kwargs: Any
) -> tuple[str, int, int]:
    import anthropic

    client = anthropic.Anthropic()
    response = client.messages.create(
        model=model, max_tokens=max_tokens, messages=messages, **kwargs
    )
    text = "".join(block.text for block in response.content if block.type == "text")
    return text, response.usage.input_tokens, response.usage.output_tokens


def complete(
    stage: str,
    model: str,
    messages: list[dict[str, Any]],
    backend: str = "local",
    db_path: str | Path = _DEFAULT_DB_PATH,
    **kwargs: Any,
) -> str:
    """Make one LLM/VLM call, logging tokens/cost/latency/stage to SQLite.

    Args:
        stage: the calling pipeline stage or agent, e.g. "s06_scenes".
        model: model name (backend-specific).
        messages: Anthropic-style message list (`[{"role": ..., "content": ...}]`).
        backend: "local" (default, self-hosted Qwen2.5-VL, $0 cost) or
            "claude" (optional comparison arm; must be requested explicitly).
        db_path: SQLite file to log to (default `runs/llm_costs.sqlite3`).
        **kwargs: forwarded to the backend call (e.g. `max_tokens` for Claude).

    Returns:
        The model's text response.
    """
    db_path = Path(db_path)

    start = time.monotonic()
    if backend == "local":
        text, prompt_tokens, completion_tokens = _call_local(model, messages, **kwargs)
    elif backend == "claude":
        text, prompt_tokens, completion_tokens = _call_claude(model, messages, **kwargs)
    else:
        raise LLMClientError(f"unknown backend {backend!r}; expected 'local' or 'claude'")
    latency_sec = time.monotonic() - start

    cost_usd = _estimate_cost(backend, model, prompt_tokens, completion_tokens)
    _log_call(
        db_path, stage, backend, model, prompt_tokens, completion_tokens, cost_usd, latency_sec
    )

    return text
