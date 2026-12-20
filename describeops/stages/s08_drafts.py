"""S8 — drafts.

Reads S6's `scenes.json` and S7's `entities.json`, generates one candidate
audio-description draft per shot (skipping shots S6 failed to describe),
and measures each draft's real spoken duration via Kokoro TTS — plan §1:
never estimate duration from character counts, synthesize and measure.

Default backend is "local" (Qwen2.5-VL-7B-Instruct) per CLAUDE.md.
`backend="claude"` and `backend="gemini"` are optional comparison arms —
pass one explicitly, neither is ever the default.

Input: `run_dir/scenes.json` (S6) and `run_dir/entities.json` (S7).

Output JSON (`drafts.json`), all timestamps float seconds from video start::

    {
        "video_id": str,
        "source_path": str,
        "backend": str,
        "model": str,
        "drafts": [
            {
                "shot_index": int,
                "text": str,
                "anchor_time": float,       # shot start, see valid_window for deadline
                "priority": int,            # 1-5, plot_salience + event-type bonus
                "min_duration": float,      # seconds, measured via Kokoro TTS
                "valid_window": {"earliest": float, "latest": float}
            }
        ],
        "draft_errors": [
            {"shot_index": int, "error": str}
        ]
    }

Priority raises above the shot's base `plot_salience` (S6) for the event
types plan §2 calls out: scene change (setting differs from the previous
non-error shot), character entrance/exit (an entity's first/last
appearance across the whole video, per S7's registry), and on-screen
text — each contributes +1, capped at 5.

`anchor_time` is the shot's start (the description must be heard before
its content becomes relevant, per S9's "describe before it matters"
placement rule). `valid_window` gives S9 a lookback window ending at
`anchor_time` (default 8s, clamped to 0) rather than the zero-width
window you'd get by starting from the previous shot's end — shots are
contiguous, so that would leave the solver no room to place anything.

A draft whose LLM call returns empty text is recorded in `draft_errors`
and dropped rather than crashing the stage.

Re-running `run()` overwrites drafts.json in place — this stage is
idempotent and safe to re-run via `describeops run --from-stage 8`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from describeops.audio import tts
from describeops.llm import client as llm_client

_LOOKBACK_SECONDS = 8.0


def _build_entity_shot_bounds(entities_data: dict[str, Any]) -> tuple[dict[str, int], dict[str, int]]:
    first_shot: dict[str, int] = {}
    last_shot: dict[str, int] = {}
    for entity in entities_data["entities"]:
        shot_indices = [m["shot_index"] for m in entity["mentions"]]
        first_shot[entity["entity_id"]] = min(shot_indices)
        last_shot[entity["entity_id"]] = max(shot_indices)
    return first_shot, last_shot


def _compute_priority(
    scene: dict[str, Any],
    shot_index: int,
    entity_ids: list[str],
    first_shot: dict[str, int],
    last_shot: dict[str, int],
    prev_setting: str | None,
) -> int:
    bonus = 0
    if prev_setting is not None and scene["setting"] != prev_setting:
        bonus += 1
    if any(first_shot.get(eid) == shot_index for eid in entity_ids):
        bonus += 1
    if any(last_shot.get(eid) == shot_index for eid in entity_ids):
        bonus += 1
    if scene.get("on_screen_text"):
        bonus += 1
    return max(1, min(5, scene["plot_salience"] + bonus))


def _build_draft_prompt(scene: dict[str, Any], entity_descs: list[dict[str, Any]]) -> str:
    return (
        "Write a single concise audio description sentence for this video shot, "
        "following ACB Audio Description Project style: describe only what is "
        "visually essential, present tense, objective (no interpretation), "
        "as short as possible while remaining clear.\n\n"
        f"Setting: {scene['setting']}\n"
        f"Characters/objects present: {json.dumps(entity_descs)}\n"
        f"Actions: {json.dumps(scene.get('actions', []))}\n"
        f"On-screen text to convey: {json.dumps(scene.get('on_screen_text', []))}\n\n"
        "Respond with ONLY the description sentence -- no quotes, no commentary, "
        "no preamble."
    )


def run(
    run_dir: str | Path,
    backend: str = "local",
    model: str | None = None,
    db_path: str | Path = llm_client.DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Generate one draft description per shot and write drafts.json.

    Args:
        run_dir: run directory containing `scenes.json` (S6) and
            `entities.json` (S7).
        backend: "local" (default, Qwen2.5-VL), "claude", or "gemini"
            (comparison arms).
        model: model name; defaults per backend if not given.
        db_path: SQLite file for llm/client.py's cost/trace log.

    Returns:
        The drafts.json dict (also written to `run_dir/drafts.json`).
    """
    run_dir = Path(run_dir)
    scenes_path = run_dir / "scenes.json"
    entities_path = run_dir / "entities.json"
    if not scenes_path.is_file():
        raise FileNotFoundError(f"scenes.json not found in {run_dir}; run S6 scenes first")
    if not entities_path.is_file():
        raise FileNotFoundError(f"entities.json not found in {run_dir}; run S7 continuity first")

    scenes_data = json.loads(scenes_path.read_text())
    entities_data = json.loads(entities_path.read_text())

    if model is None:
        model = {
            "local": llm_client.DEFAULT_LOCAL_VLM_MODEL,
            "claude": llm_client.DEFAULT_CLAUDE_VISION_MODEL,
            "gemini": llm_client.DEFAULT_GEMINI_MODEL,
        }.get(backend, llm_client.DEFAULT_LOCAL_VLM_MODEL)

    db_path = Path(db_path)

    first_shot, last_shot = _build_entity_shot_bounds(entities_data)
    entity_lookup = {e["entity_id"]: e for e in entities_data["entities"]}
    shot_entity_map = entities_data["shot_entity_map"]

    drafts: list[dict[str, Any]] = []
    draft_errors: list[dict[str, Any]] = []
    prev_setting: str | None = None

    for scene in scenes_data["scenes"]:
        shot_index = scene["shot_index"]
        if "error" in scene:
            continue

        entity_ids = shot_entity_map.get(str(shot_index), [])
        entity_descs = [
            {"desc": entity_lookup[eid]["canonical_desc"], "attributes": entity_lookup[eid]["attributes"]}
            for eid in entity_ids
            if eid in entity_lookup
        ]

        priority = _compute_priority(scene, shot_index, entity_ids, first_shot, last_shot, prev_setting)

        prompt = _build_draft_prompt(scene, entity_descs)
        text = llm_client.complete(
            stage="s08_drafts",
            model=model,
            messages=[{"role": "user", "content": prompt}],
            backend=backend,
            db_path=db_path,
        ).strip()

        prev_setting = scene["setting"]

        if not text:
            draft_errors.append(
                {"shot_index": shot_index, "error": "LLM returned empty draft text"}
            )
            continue

        anchor_time = scene["start"]
        min_duration = tts.measure_duration(text)

        drafts.append(
            {
                "shot_index": shot_index,
                "text": text,
                "anchor_time": anchor_time,
                "priority": priority,
                "min_duration": min_duration,
                "valid_window": {
                    "earliest": max(0.0, anchor_time - _LOOKBACK_SECONDS),
                    "latest": scene["end"] if anchor_time == 0 else anchor_time,
                },
            }
        )

    result: dict[str, Any] = {
        "video_id": scenes_data["video_id"],
        "source_path": scenes_data["source_path"],
        "backend": backend,
        "model": model,
        "drafts": drafts,
        "draft_errors": draft_errors,
    }

    (run_dir / "drafts.json").write_text(json.dumps(result, indent=2))

    return result
