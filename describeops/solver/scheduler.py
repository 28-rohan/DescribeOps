"""S9 — solve (the constraint solver).

Pure, deterministic placement logic — **zero imports beyond stdlib**, per
CLAUDE.md's rule that `solver/` must never import from `agents/` or
`llm/`. LLMs decide WHAT to say (drafts, compression); this module
decides WHERE it fits. The two external effects a repair move needs
(shortening text, measuring spoken duration) are injected as optional
callbacks (`compress_fn`, `measure_fn`) rather than imported directly —
`describeops/stages/s09_solve.py` wires in the real LLM/TTS calls;
`solve()` itself never touches either.

Placement rules (ACB guidelines, plan §2):
1. Never overlap speech — gaps are already non-speech, so this holds by
   construction as long as a placement stays within `[gap.start, gap.end]`.
2. Prefer `clear` gaps over `music`; never use `occupied` gaps.
3. Description must complete by its deadline (the opening shot may
   be narrated during the shot) — enforced via `effective_end = min(gap.end, window.latest)`
   everywhere a placement's end time is checked, not `gap.end` alone.
4. Fit: spoken duration <= usable (remaining) gap duration.

Algorithm (v1, "keep it explainable" per plan §2): sort drafts by
priority desc, then anchor_time asc. Greedily assign each to its
best-fitting valid gap (multiple drafts can share one gap, placed
back-to-back with a small inter-draft pause). On failure, repair moves
in order: compress -> merge -> relocate -> drop, each logged to a
human-readable trace (every draft gets at least one trace entry, "trace
is demo gold").

Input: `drafts` (S8's `drafts.json`'s `"drafts"` list) and `gaps` (S5's
`gaps.json`'s `"gaps"` list), as plain dicts — see those stages' module
docstrings for the exact field shapes. Neither input is mutated.

Output (`schedule.json`'s shape, written by `s09_solve.py`)::

    {
        "placements": [
            {
                "shot_index": int,
                "text": str,                              # post-repair if applicable
                "start": float,
                "duration": float,                          # final measured duration
                "gap_class": "clear" | "music",
                "merged_shot_indices": [int, ...] | None,  # non-null if this absorbed another draft
                "repairs_applied": [str, ...]                # e.g. ["compress"], ["compress","merge"], []
            }
        ],
        "dropped": [
            {"shot_index": int, "reason": str}
        ],
        "trace": [
            {"shot_index": int, "step": "greedy"|"compress"|"merge"|"relocate"|"drop", "detail": str}
        ]
    }
"""

from __future__ import annotations

import copy
import math
from typing import Any, Callable

_INTER_DRAFT_PADDING_SEC = 0.25


def _delay(seconds: float) -> float:
    """Round forwards to an FFmpeg adelay tick, ignoring float noise."""
    return math.ceil(seconds * 1000 - 1e-9) / 1000


def _effective_end(gap: dict[str, Any], window: dict[str, float]) -> float:
    return min(gap["end"], window["latest"])


def _find_candidates(
    draft_duration: float, window: dict[str, float], gaps: list[dict[str, Any]]
) -> list[tuple[int, float, float]]:
    """Returns (gap_index, available_start, slack) for every gap that could
    hold `draft_duration` within `window`, sorted best-first."""
    candidates = []
    for i, gap in enumerate(gaps):
        if gap["class"] == "occupied":
            continue
        # Occupants are chronological even though priority determines insertion order.
        left = _delay(max(gap["start"], window["earliest"]))
        right = _effective_end(gap, window)
        for occ in gap["_occupants"]:
            limit = min(right, occ["start"] - _INTER_DRAFT_PADDING_SEC)
            slack = limit - left - draft_duration
            if slack >= -1e-9:
                candidates.append((i, left, max(0.0, slack)))
            left = max(left, _delay(occ["start"] + occ["duration"] + _INTER_DRAFT_PADDING_SEC))
        slack = right - left - draft_duration
        if slack >= -1e-9:
            candidates.append((i, left, max(0.0, slack)))

    candidates.sort(
        key=lambda c: (
            -gaps[c[0]]["preference_weight"],
            c[2],
            gaps[c[0]]["start"],
            c[0],
        )
    )
    return candidates


def _place_in_gap(
    gap: dict[str, Any],
    shot_index: int,
    start: float,
    duration: float,
    window: dict[str, float],
    text: str,
) -> None:
    gap["_occupants"].append(
        {
            "shot_index": shot_index,
            "start": start,
            "duration": duration,
            "window": window,
            "text": text,
        }
    )
    gap["_occupants"].sort(key=lambda occ: occ["start"])


def _try_place(
    shot_index: int,
    text: str,
    duration: float,
    window: dict[str, float],
    gaps: list[dict[str, Any]],
) -> dict[str, Any] | None:
    candidates = _find_candidates(duration, window, gaps)
    if not candidates:
        return None
    gap_index, start, _slack = candidates[0]
    gap = gaps[gap_index]
    _place_in_gap(gap, shot_index, start, duration, window, text)
    return {
        "shot_index": shot_index,
        "text": text,
        "start": start,
        "duration": duration,
        "gap_class": gap["class"],
        "merged_shot_indices": None,
        "repairs_applied": [],
        "_gap_index": gap_index,
    }


def _widen_window(window: dict[str, float]) -> dict[str, float]:
    width = window["latest"] - window["earliest"]
    return {"earliest": max(0.0, window["earliest"] - width), "latest": window["latest"]}


def _find_merge_candidates(
    window: dict[str, float], gaps: list[dict[str, Any]]
) -> list[tuple[int, dict[str, Any]]]:
    """(gap_index, occupant) pairs for already-placed drafts in gaps the
    failing draft could itself use, sorted by that gap's current slack.

    Use raw gap spans because merging can reclaim occupied time.
    """
    results = []
    for gap_index, gap in enumerate(gaps):
        if gap["class"] == "occupied":
            continue
        if not (gap["start"] < window["latest"] and window["earliest"] < gap["end"]):
            continue
        for occupant in gap["_occupants"]:
            occ_window = occupant["window"]
            if occupant["start"] < window["latest"] and occ_window["latest"] > window["earliest"]:
                results.append((gap_index, occupant))

    def slack_key(pair: tuple[int, dict[str, Any]]) -> float:
        gap = gaps[pair[0]]
        return gap["end"] - gap["start"] - sum(o["duration"] for o in gap["_occupants"])

    results.sort(key=slack_key)
    return results


def _repack_gap_with_replacement(
    gap: dict[str, Any], remove_shot_index: int, insert_occupant: dict[str, Any]
) -> bool:
    """Try replacing `remove_shot_index`'s occupant record with
    `insert_occupant` (same relative position) and re-pack every occupant
    sequentially from gap start. Commits and returns True on success;
    leaves the gap untouched and returns False if any occupant (including
    ones after the replaced slot) no longer fits."""

    new_order = []
    inserted = False
    for occ in gap["_occupants"]:
        if occ["shot_index"] == remove_shot_index:
            new_order.append(insert_occupant)
            inserted = True
        else:
            new_order.append(occ)
    if not inserted:
        new_order.append(insert_occupant)

    cursor = gap["start"]
    repacked = []
    for occ in new_order:
        start = _delay(max(cursor, occ["window"]["earliest"]))
        effective_end = _effective_end(gap, occ["window"])
        end = start + occ["duration"]
        if end > effective_end:
            return False
        repacked.append({**occ, "start": start})
        cursor = end + _INTER_DRAFT_PADDING_SEC

    gap["_occupants"] = repacked
    return True


def solve(
    drafts: list[dict[str, Any]],
    gaps: list[dict[str, Any]],
    compress_fn: Callable[[str, float], str] | None = None,
    measure_fn: Callable[[str], float] | None = None,
    max_compress_attempts: int = 1,
) -> dict[str, Any]:
    """Place drafts into gaps, applying repair moves on failure.

    Args:
        drafts: S8's draft list (plain dicts, not mutated).
        gaps: S5's gap list (plain dicts, not mutated).
        compress_fn: `(text, target_duration) -> shorter_text`. If None,
            the compress repair move is skipped (logged, not silent).
        measure_fn: `(text) -> duration_sec`, for re-measuring compressed
            or merged text. If None, both compress and merge are skipped
            (neither is safe to attempt without a way to verify duration).
        max_compress_attempts: cap on compress retries per draft (v1 tries
            once; the cap exists so a compress_fn that never converges
            can't loop forever).

    Returns:
        Dict with "placements", "dropped", "trace" (see module docstring).
    """
    working_gaps = copy.deepcopy(gaps)
    for gap in working_gaps:
        gap["_occupants"] = []

    ordered_drafts = sorted(drafts, key=lambda d: (-d["priority"], d["anchor_time"]))

    placements_by_shot: dict[int, dict[str, Any]] = {}
    dropped: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []

    for draft in ordered_drafts:
        shot_index = draft["shot_index"]
        text = draft["text"]
        duration = draft["min_duration"]
        window = dict(draft["valid_window"])
        deferred = duration is None and draft.get("compress_first") and draft.get("in_shot_only")
        if draft.get("in_shot_only") and duration is None and not deferred:
            reason = "no speech-free interval in shot"
            dropped.append({"shot_index": shot_index, "reason": reason})
            trace.append({"shot_index": shot_index, "step": "drop", "detail": reason})
            continue

        placed = None if deferred else _try_place(shot_index, text, duration, window, working_gaps)
        if placed is not None:
            trace.append(
                {
                    "shot_index": shot_index,
                    "step": "greedy",
                    "detail": f"placed at {placed['start']:.2f}s in {placed['gap_class']} gap",
                }
            )
            placements_by_shot[shot_index] = placed
            continue

        trace.append(
            {"shot_index": shot_index, "step": "greedy", "detail": "no gap fits (before repairs)"}
        )

        # Duration zero finds windows we could use after shortening.
        candidates = _find_candidates(0.0, window, working_gaps)
        target_duration = max((c[2] for c in candidates), default=0.)
        # --- compress ---
        if compress_fn is None or measure_fn is None:
            missing = "compress_fn" if compress_fn is None else "measure_fn"
            trace.append(
                {"shot_index": shot_index, "step": "compress", "detail": f"skipped: no {missing} provided"}
            )
        else:
            if not candidates:
                trace.append(
                    {"shot_index": shot_index, "step": "compress", "detail": "skipped: no candidate gap to target"}
                )
            else:
                try:
                    if deferred and target_duration < 0.5:
                        raise ValueError("less than half a second for narration")
                    new_text = compress_fn(text, target_duration)
                    new_duration = measure_fn(new_text)
                except Exception as exc:  # noqa: BLE001 -- injected callback, must not crash the solve
                    if isinstance(exc, (MemoryError, OSError)) or "cuda" in str(exc).lower():
                        raise
                    trace.append(
                        {
                            "shot_index": shot_index,
                            "step": "compress",
                            "detail": f"compress_fn/measure_fn raised: {exc}",
                        }
                    )
                    new_text = None
                if new_text is not None:
                    placed = _try_place(shot_index, new_text, new_duration, window, working_gaps)
                    if placed is not None:
                        placed["repairs_applied"] = ["compress"]
                        trace.append(
                            {
                                "shot_index": shot_index,
                                "step": "compress",
                                "detail": ("unmeasured" if deferred else f"{duration:.2f}s")
                                          + f" -> {new_duration:.2f}s, placed at {placed['start']:.2f}s",
                            }
                        )
                        placements_by_shot[shot_index] = placed
                        continue
                    else:
                        trace.append(
                            {
                                "shot_index": shot_index,
                                "step": "compress",
                                "detail": f"compressed to {new_duration:.2f}s, still doesn't fit",
                            }
                        )

        if deferred:
            # A word-rate heuristic can be wrong. Try the original with real
            # synthesis if the repair failed and there is still usable room.
            if candidates and target_duration >= 0.5 and measure_fn is not None:
                duration = measure_fn(text)
                placed = _try_place(shot_index, text, duration, window, working_gaps)
                if placed is not None:
                    placements_by_shot[shot_index] = placed
                    continue
            reason = "no fitting speech-free interval in shot"
            dropped.append({"shot_index": shot_index, "reason": reason})
            trace.append({"shot_index": shot_index, "step": "drop", "detail": reason})
            continue

        # --- merge ---
        if measure_fn is None:
            trace.append(
                {"shot_index": shot_index, "step": "merge", "detail": "skipped: no measure_fn provided"}
            )
        else:
            merge_candidates = _find_merge_candidates(window, working_gaps)
            if not merge_candidates:
                trace.append({"shot_index": shot_index, "step": "merge", "detail": "no candidate"})
            else:
                merged = False
                for gap_index, occupant in merge_candidates:
                    occ_window = occupant["window"]
                    other_draft = {
                        "shot_index": occupant["shot_index"],
                        "anchor_time": occ_window["latest"],
                        "text": occupant.get("text", ""),
                        "window": occ_window,
                    }
                    this_draft = {
                        "shot_index": shot_index,
                        "anchor_time": window["latest"],
                        "text": text,
                        "window": window,
                    }
                    first, second = sorted([this_draft, other_draft], key=lambda d: d["anchor_time"])

                    merged_earliest = max(window["earliest"], occ_window["earliest"])
                    merged_latest = min(window["latest"], occ_window["latest"])
                    if merged_earliest >= merged_latest:
                        trace.append(
                            {
                                "shot_index": shot_index,
                                "step": "merge",
                                "detail": f"windows don't overlap with shot {occupant['shot_index']}",
                            }
                        )
                        continue

                    first_text = first["text"].rstrip()
                    if first_text and first_text[-1] not in ".!?":
                        first_text += "."
                    merged_text = f"{first_text} {second['text']}".strip()
                    try:
                        merged_duration = measure_fn(merged_text)
                    except Exception as exc:  # noqa: BLE001 -- injected callback, must not crash the solve
                        if isinstance(exc, (MemoryError, OSError)) or "cuda" in str(exc).lower():
                            raise
                        trace.append(
                            {
                                "shot_index": shot_index,
                                "step": "merge",
                                "detail": f"measure_fn raised for shot {occupant['shot_index']}: {exc}",
                            }
                        )
                        continue
                    merged_window = {"earliest": merged_earliest, "latest": merged_latest}

                    # The merged block keeps the already-placed occupant's
                    # slot (shot_index); the currently-failing draft is
                    # what gets absorbed into it, per "merge with an
                    # adjacent draft in the same gap" -- this draft merges
                    # *into* an existing placement, not the reverse.
                    kept_shot_index = occupant["shot_index"]
                    merged_occupant = {
                        "shot_index": kept_shot_index,
                        "start": 0.0,
                        "duration": merged_duration,
                        "window": merged_window,
                        "text": merged_text,
                    }
                    gap = working_gaps[gap_index]
                    if _repack_gap_with_replacement(gap, kept_shot_index, merged_occupant):
                        final_start = next(
                            o["start"] for o in gap["_occupants"] if o["shot_index"] == kept_shot_index
                        )
                        prior_placement = placements_by_shot[kept_shot_index]
                        prior_merged = prior_placement.get("merged_shot_indices") or []
                        prior_repairs = prior_placement.get("repairs_applied") or []
                        placements_by_shot[kept_shot_index] = {
                            "shot_index": kept_shot_index,
                            "text": merged_text,
                            "start": final_start,
                            "duration": merged_duration,
                            "gap_class": gap["class"],
                            "merged_shot_indices": [*prior_merged, shot_index],
                            "repairs_applied": [*prior_repairs, "merge"],
                            "_gap_index": gap_index,
                        }
                        # Repacking may have shifted *other* occupants of
                        # this gap too (the merged block's duration can
                        # differ from what it replaced) -- refresh their
                        # recorded start times to match.
                        for occ in gap["_occupants"]:
                            if occ["shot_index"] != kept_shot_index and occ["shot_index"] in placements_by_shot:
                                placements_by_shot[occ["shot_index"]]["start"] = occ["start"]
                        trace.append(
                            {
                                "shot_index": shot_index,
                                "step": "merge",
                                "detail": f"merged with shot {occupant['shot_index']} in gap {gap_index}",
                            }
                        )
                        merged = True
                        break
                    else:
                        trace.append(
                            {
                                "shot_index": shot_index,
                                "step": "merge",
                                "detail": f"merge with shot {occupant['shot_index']} would break a later occupant, rolled back",
                            }
                        )
                if merged:
                    continue

        # --- relocate ---
        if draft.get("in_shot_only"):
            reason = "no fitting speech-free interval in shot"
            dropped.append({"shot_index": shot_index, "reason": reason})
            trace.append({"shot_index": shot_index, "step": "drop", "detail": reason})
            continue
        widened_window = _widen_window(window)
        placed = _try_place(shot_index, text, duration, widened_window, working_gaps)
        if placed is not None:
            placed["repairs_applied"] = ["relocate"]
            trace.append(
                {
                    "shot_index": shot_index,
                    "step": "relocate",
                    "detail": f"widened window to [{widened_window['earliest']:.2f}, {widened_window['latest']:.2f}], placed at {placed['start']:.2f}s",
                }
            )
            placements_by_shot[shot_index] = placed
            continue
        else:
            trace.append(
                {"shot_index": shot_index, "step": "relocate", "detail": "widened window still doesn't fit"}
            )

        # --- drop ---
        reason = "no gaps available" if not working_gaps else "no fitting gap after all repairs"
        dropped.append({"shot_index": shot_index, "reason": reason})
        trace.append({"shot_index": shot_index, "step": "drop", "detail": reason})

    placements = []
    for p in placements_by_shot.values():
        p = dict(p)
        p.pop("_gap_index", None)
        placements.append(p)

    return {"placements": placements, "dropped": dropped, "trace": trace}
