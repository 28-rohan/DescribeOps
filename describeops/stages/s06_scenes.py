"""S6 — scenes.

Reads S2's `shots.json` and sends each shot's keyframe to a VLM (via
`llm/client.py`'s `describe_image()`), asking for a structured JSON scene
description. Writes `scenes.json` into the run directory.

Default backend is "local" (Qwen2.5-VL-7B-Instruct, 4-bit) per CLAUDE.md.
`backend="claude"` and `backend="gemini"` are optional comparison arms for
the golden eval set (plan §1) — pass one explicitly, neither is ever the
default.

Input: `run_dir/shots.json`, as written by `s02_shots.run`.

Output JSON (`scenes.json`), all timestamps float seconds from video start::

    {
        "video_id": str,
        "source_path": str,
        "backend": "local" | "claude",
        "model": str,
        "scenes": [
            {
                "shot_index": int,
                "start": float,
                "end": float,
                "keyframe_path": str,
                "setting": str,
                "entities": [{"desc": str, "attributes": [str, ...]}],
                "actions": [str, ...],
                "on_screen_text": [str, ...],
                "plot_salience": int   # 1 (background) .. 5 (plot-critical)
            }
        ]
    }

Qwen2.5-VL needs firmer JSON-schema prompting than a frontier model (a
known limitation of naive per-scene VLM pipelines, worth a writeup
section per plan §2). A malformed response gets one repair attempt
(re-prompted with the parse error and the bad output); if that also
fails to parse, the shot's entry carries an `"error"` key instead of
scene fields, so continuity resolution (S7) can skip it without the
whole stage failing.

Re-running `run()` overwrites scenes.json in place — this stage is
idempotent and safe to re-run via `describeops run --from-stage 6`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from describeops.llm import client as llm_client

_PROMPT = (
    "Describe this single video keyframe for an audio description track. "
    "Respond with ONLY a JSON object (no markdown fences, no commentary) "
    "matching exactly this schema:\n"
    '{"setting": string, "entities": [{"desc": string, "attributes": [string]}], '
    '"actions": [string], "on_screen_text": [string], "plot_salience": integer 1-5}\n\n'
    "plot_salience: 1 = incidental background detail, 5 = plot-critical action "
    "or reveal. on_screen_text: any readable text visible in the frame (titles, "
    "signs, notes); empty list if none."
)


class SceneUnderstandingError(RuntimeError):
    """Raised when scene understanding can't proceed (e.g. no shots.json)."""


def _strip_markdown_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    return text


def _parse_scene_json(text: str) -> dict[str, Any]:
    data = json.loads(_strip_markdown_fence(text))
    return {
        "setting": str(data.get("setting", "")),
        "entities": [
            {
                "desc": str(entity.get("desc", "")),
                "attributes": [str(a) for a in entity.get("attributes", [])],
            }
            for entity in data.get("entities", [])
        ],
        "actions": [str(a) for a in data.get("actions", [])],
        "on_screen_text": [str(t) for t in data.get("on_screen_text", [])],
        "plot_salience": max(1, min(5, int(data.get("plot_salience", 1)))),
    }


def _describe_shot(
    shot: dict[str, Any], backend: str, model: str, db_path: Path
) -> dict[str, Any]:
    image_path = shot["keyframe_path"]
    base_fields = {
        "shot_index": shot["shot_index"],
        "start": shot["start"],
        "end": shot["end"],
        "keyframe_path": image_path,
    }

    text = llm_client.describe_image(
        stage="s06_scenes",
        model=model,
        image_path=image_path,
        prompt=_PROMPT,
        backend=backend,
        db_path=db_path,
    )

    try:
        scene = _parse_scene_json(text)
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        repair_prompt = (
            f"{_PROMPT}\n\nYour previous response could not be parsed as JSON "
            f"(error: {exc}). Previous response:\n{text}\n\n"
            "Reply again with ONLY the corrected JSON object."
        )
        repaired_text = llm_client.describe_image(
            stage="s06_scenes",
            model=model,
            image_path=image_path,
            prompt=repair_prompt,
            backend=backend,
            db_path=db_path,
        )
        try:
            scene = _parse_scene_json(repaired_text)
        except (json.JSONDecodeError, TypeError, ValueError) as repair_exc:
            return {
                **base_fields,
                "error": f"failed to parse VLM output after repair attempt: {repair_exc}",
            }

    return {**base_fields, **scene}


def run(
    run_dir: str | Path,
    backend: str = "local",
    model: str | None = None,
    db_path: str | Path = llm_client.DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Describe each shot's keyframe with a VLM and write scenes.json.

    Args:
        run_dir: run directory containing `shots.json` (from S2 shots).
        backend: "local" (default, Qwen2.5-VL), "claude", or "gemini"
            (comparison arms).
        model: model name; defaults per backend if not given.
        db_path: SQLite file for llm/client.py's cost/trace log.

    Returns:
        The scenes.json dict (also written to `run_dir/scenes.json`).
    """
    run_dir = Path(run_dir)
    shots_json_path = run_dir / "shots.json"
    if not shots_json_path.is_file():
        raise FileNotFoundError(f"shots.json not found in {run_dir}; run S2 shots first")

    shots_data = json.loads(shots_json_path.read_text())

    if model is None:
        model = {
            "local": llm_client.DEFAULT_LOCAL_VLM_MODEL,
            "claude": llm_client.DEFAULT_CLAUDE_VISION_MODEL,
            "gemini": llm_client.DEFAULT_GEMINI_MODEL,
        }.get(backend, llm_client.DEFAULT_LOCAL_VLM_MODEL)

    scenes = [
        _describe_shot(shot, backend, model, Path(db_path)) for shot in shots_data["shots"]
    ]

    result: dict[str, Any] = {
        "video_id": shots_data["video_id"],
        "source_path": shots_data["source_path"],
        "backend": backend,
        "model": model,
        "scenes": scenes,
    }

    (run_dir / "scenes.json").write_text(json.dumps(result, indent=2))

    return result
