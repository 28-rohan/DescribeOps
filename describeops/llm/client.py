"""LLM/VLM call client — cost, token, and latency logger.

Per CLAUDE.md: all LLM/VLM calls must go through `complete()` /
`describe_image()` here, which log tokens, cost, latency, and stage name
to SQLite. No raw model calls elsewhere — `agents/` and stage modules
must call this module, never the Anthropic SDK or a local model loader
directly.

Default backend is "local" (self-hosted Qwen2.5-VL-7B-Instruct, 4-bit,
free — cost is always logged as $0.0). Loading a 7B model in 4-bit
requires a CUDA GPU (plan §1 assumes Colab/your own GPU for this backend).
Two comparison-arm backends are available for the golden eval set,
never the default — callers must pass them explicitly:

- "claude": Sonnet for drafting/vision, Haiku for compression (plan §1).
- "gemini": a cheap third comparison point (Gemini 2.5 Flash-Lite by
  default) — useful for a cost/quality spread beyond just local-vs-Claude.

SQLite schema (`llm_calls` table, one row per call), in the file at
`db_path` (default `runs/llm_costs.sqlite3`, created if missing)::

    id                 INTEGER PRIMARY KEY
    timestamp          TEXT     -- ISO 8601 UTC
    stage              TEXT     -- e.g. "s06_scenes"
    backend            TEXT     -- "local" | "claude" | "gemini"
    model              TEXT
    prompt_tokens      INTEGER
    completion_tokens  INTEGER
    cost_usd           REAL     -- 0.0 for "local"
    latency_sec        REAL
"""

from __future__ import annotations

import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Loads ANTHROPIC_API_KEY / GEMINI_API_KEY from a .env file at the repo
# root into the environment, if present. This is the sole gateway for
# LLM/VLM calls (per CLAUDE.md), so loading here covers every entrypoint
# (CLI, scripts, tests) without needing to load .env in each of them.
load_dotenv()

DEFAULT_DB_PATH = Path("runs") / "llm_costs.sqlite3"
DEFAULT_LOCAL_VLM_MODEL = os.getenv("DESCRIBEOPS_LOCAL_MODEL") or "Qwen/Qwen2.5-VL-7B-Instruct"
DEFAULT_CLAUDE_VISION_MODEL = "claude-sonnet-5"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash-lite"

# USD per 1M tokens: (input, output). Only models this project actually
# calls need an entry — per plan §1, Sonnet for drafting/vision, Haiku for
# compression, on the optional comparison arm.
_CLAUDE_PRICING: dict[str, tuple[float, float]] = {
    "claude-sonnet-5": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
}

# USD per 1M tokens: (input, output), standard (non-batch) tier.
_GEMINI_PRICING: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
}

# Lazily-loaded (model, processor) pairs, keyed by model name, so a 7B VLM
# is loaded once per process rather than once per image.
_LOCAL_VLM_CACHE: dict[str, tuple[Any, Any]] = {}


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


_BACKEND_PRICING: dict[str, dict[str, tuple[float, float]]] = {
    "claude": _CLAUDE_PRICING,
    "gemini": _GEMINI_PRICING,
}


def _validate_pricing_known(backend: str, model: str) -> None:
    """Raises before any API call is made, not after -- if this were part
    of _estimate_cost (called only after the response comes back), an
    unknown-model failure would mean real API spend was never logged."""
    if backend == "local":
        return
    if backend not in _BACKEND_PRICING:
        raise LLMClientError(f"unknown backend {backend!r}; expected 'local', 'claude', or 'gemini'")
    if model not in _BACKEND_PRICING[backend]:
        raise LLMClientError(f"no pricing entry for {backend} model {model!r}")


def _estimate_cost(backend: str, model: str, prompt_tokens: int, completion_tokens: int) -> float:
    if backend == "local":
        return 0.0
    input_price, output_price = _BACKEND_PRICING[backend][model]
    return (prompt_tokens / 1_000_000) * input_price + (
        completion_tokens / 1_000_000
    ) * output_price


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


def get_calls(db_path: str | Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Read back logged calls, oldest first. Used by tests and cost analysis (W12)."""
    db_path = Path(db_path)
    if not db_path.is_file():
        return []
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM llm_calls ORDER BY id").fetchall()
    return [dict(row) for row in rows]


def _dispatch_and_log(
    stage: str,
    backend: str,
    model: str,
    db_path: Path,
    call_fn: Any,
) -> str:
    _validate_pricing_known(backend, model)

    start = time.monotonic()
    text, prompt_tokens, completion_tokens = call_fn()
    latency_sec = time.monotonic() - start

    cost_usd = _estimate_cost(backend, model, prompt_tokens, completion_tokens)
    _log_call(
        db_path, stage, backend, model, prompt_tokens, completion_tokens, cost_usd, latency_sec
    )
    return text


def _load_local_vlm(model: str) -> tuple[Any, Any]:
    if model not in _LOCAL_VLM_CACHE:
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        )
        # device_map="auto" refuses to load on a 6GB card -- its memory
        # estimate leaves enough headroom that it insists on offloading some
        # layers to CPU/disk even though the whole 4-bit model (~5.8GB) fits.
        # Forcing everything onto GPU 0 works; this assumes a single-GPU
        # machine, matching this project's target hardware.
        vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model, quantization_config=quant_config, device_map={"": 0},
            dtype=torch.float16, attn_implementation="sdpa"
        )
        processor = AutoProcessor.from_pretrained(model)
        _LOCAL_VLM_CACHE[model] = (vlm, processor)
    return _LOCAL_VLM_CACHE[model]


def _call_local(model: str, messages: list[dict[str, Any]], **kwargs: Any) -> tuple[str, int, int]:
    vlm, processor = _load_local_vlm(model)

    text_prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    from qwen_vl_utils import process_vision_info

    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text_prompt],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(vlm.device)

    max_new_tokens = kwargs.get("max_tokens", 1024)
    import torch

    with torch.inference_mode():
        generated_ids = vlm.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]

    prompt_tokens = int(inputs.input_ids.shape[1])
    completion_tokens = int(generated_ids_trimmed[0].shape[0])
    return output_text, prompt_tokens, completion_tokens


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


def _gemini_generate(model: str, contents: Any, max_tokens: int) -> tuple[str, int, int]:
    from google import genai
    from google.genai import types

    client = genai.Client()
    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(max_output_tokens=max_tokens),
    )
    if response.text is None:
        # Blocked (safety filter), no candidates, or a non-text response
        # (e.g. hit max_tokens before emitting any text).
        finish_reason = response.candidates[0].finish_reason if response.candidates else None
        raise LLMClientError(
            f"gemini returned no text (finish_reason={finish_reason!r}, "
            f"prompt_feedback={response.prompt_feedback!r})"
        )
    usage = response.usage_metadata
    prompt_tokens = usage.prompt_token_count or 0
    completion_tokens = usage.candidates_token_count or 0
    return response.text, prompt_tokens, completion_tokens


def _messages_to_gemini_contents(messages: list[dict[str, Any]]) -> list[Any]:
    from google.genai import types

    contents = []
    for message in messages:
        content = message["content"]
        if isinstance(content, str):
            text = content
        else:
            text = "\n".join(block["text"] for block in content if block.get("type") == "text")
        role = "model" if message.get("role") == "assistant" else "user"
        contents.append(types.Content(role=role, parts=[types.Part.from_text(text=text)]))
    return contents


def _call_gemini(
    model: str, messages: list[dict[str, Any]], max_tokens: int = 1024, **kwargs: Any
) -> tuple[str, int, int]:
    contents = _messages_to_gemini_contents(messages)
    return _gemini_generate(model, contents, max_tokens)


def _call_gemini_vision(
    model: str, paths: list[Path], prompt: str, max_tokens: int = 1024
) -> tuple[str, int, int]:
    from google.genai import types

    parts = [types.Part.from_bytes(data=p.read_bytes(), mime_type=_guess_media_type(p)) for p in paths]
    return _gemini_generate(model, [*parts, prompt], max_tokens)


def complete(
    stage: str,
    model: str,
    messages: list[dict[str, Any]],
    backend: str = "local",
    db_path: str | Path = DEFAULT_DB_PATH,
    **kwargs: Any,
) -> str:
    """Make one text-only LLM call, logging tokens/cost/latency/stage to SQLite.

    Args:
        stage: the calling pipeline stage or agent, e.g. "s08_drafts".
        model: model name (backend-specific).
        messages: Anthropic-style message list (`[{"role": ..., "content": ...}]`).
        backend: "local" (default, self-hosted Qwen2.5-VL, $0 cost),
            "claude", or "gemini" (comparison arms; must be requested explicitly).
        db_path: SQLite file to log to (default `runs/llm_costs.sqlite3`).
        **kwargs: forwarded to the backend call (e.g. `max_tokens` for Claude/Gemini).

    Returns:
        The model's text response.
    """
    db_path = Path(db_path)

    if backend == "local":
        call_fn = lambda: _call_local(model, messages, **kwargs)  # noqa: E731
    elif backend == "claude":
        call_fn = lambda: _call_claude(model, messages, **kwargs)  # noqa: E731
    elif backend == "gemini":
        call_fn = lambda: _call_gemini(model, messages, **kwargs)  # noqa: E731
    else:
        raise LLMClientError(
            f"unknown backend {backend!r}; expected 'local', 'claude', or 'gemini'"
        )

    return _dispatch_and_log(stage, backend, model, db_path, call_fn)


def _guess_media_type(image_path: Path) -> str:
    suffix = image_path.suffix.lower()
    return {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }.get(suffix, "image/jpeg")


def describe_image(
    stage: str,
    model: str,
    image_path: str | Path | list[str],
    prompt: str,
    backend: str = "local",
    max_tokens: int = 1024,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> str:
    """Make one image+text (vision) LLM/VLM call, logging to SQLite.

    Builds the backend-appropriate message shape internally (Qwen2.5-VL's
    chat-template format for "local", Anthropic content blocks for
    "claude", `Part`s for "gemini") so callers never touch
    backend-specific message schemas.

    Args:
        stage: the calling pipeline stage, e.g. "s06_scenes".
        model: model name (backend-specific).
        image_path: single keyframe or chronological frames of the same shot.
        prompt: the text instruction accompanying the image.
        backend: "local" (default, self-hosted Qwen2.5-VL), "claude", or
            "gemini" (comparison arms; must be requested explicitly).
        max_tokens: max tokens to generate.
        db_path: SQLite file to log to (default `runs/llm_costs.sqlite3`).

    Returns:
        The model's text response.
    """
    db_path = Path(db_path)
    paths = [Path(p) for p in image_path] if isinstance(image_path, list) else [Path(image_path)]
    if not paths:
        raise ValueError("vision request needs at least one frame")

    if backend == "local":
        messages = [
            {
                "role": "user",
                "content": [
                    *[{"type": "image", "image": str(p),
                       "max_pixels": max(64, 384 // len(paths)) * 28 * 28} for p in paths],
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        call_fn = lambda: _call_local(model, messages, max_tokens=max_tokens)  # noqa: E731
    elif backend == "claude":
        import base64

        images = [
            {"type": "image", "source": {
                "type": "base64", "media_type": _guess_media_type(p),
                "data": base64.standard_b64encode(p.read_bytes()).decode("utf-8"),
            }} for p in paths
        ]
        messages = [{"role": "user", "content": [*images, {"type": "text", "text": prompt}]}]
        call_fn = lambda: _call_claude(model, messages, max_tokens=max_tokens)  # noqa: E731
    elif backend == "gemini":
        call_fn = lambda: _call_gemini_vision(  # noqa: E731
            model, paths, prompt, max_tokens=max_tokens
        )
    else:
        raise LLMClientError(
            f"unknown backend {backend!r}; expected 'local', 'claude', or 'gemini'"
        )

    return _dispatch_and_log(stage, backend, model, db_path, call_fn)
