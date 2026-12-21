import copy

import pytest

from describeops.solver import scheduler

_PADDING = scheduler._INTER_DRAFT_PADDING_SEC


def _draft(shot_index, text, anchor_time, priority, min_duration, earliest=None, latest=None):
    if latest is None:
        latest = anchor_time
    if earliest is None:
        earliest = max(0.0, anchor_time - 8.0)
    return {
        "shot_index": shot_index,
        "text": text,
        "anchor_time": anchor_time,
        "priority": priority,
        "min_duration": min_duration,
        "valid_window": {"earliest": earliest, "latest": latest},
    }


def _gap(start, end, gap_class="clear", weight=None):
    if weight is None:
        weight = {"clear": 1.0, "music": 0.5, "occupied": 0.0}[gap_class]
    return {
        "start": start,
        "end": end,
        "usable_duration": end - start,
        "class": gap_class,
        "preference_weight": weight,
    }


def _placements_by_shot(result):
    return {p["shot_index"]: p for p in result["placements"]}


def _dropped_by_shot(result):
    return {d["shot_index"]: d for d in result["dropped"]}


# 1. No valid gap at all -> drops; widened window reaches a gap -> placed via relocate.
def test_no_valid_gap_drops():
    drafts = [_draft(0, "text", anchor_time=1.0, priority=3, min_duration=1.0, earliest=0.5)]
    gaps = [_gap(10.0, 15.0)]

    result = scheduler.solve(drafts, gaps)

    assert result["placements"] == []
    assert 0 in _dropped_by_shot(result)


def test_no_valid_gap_relocate_widened_window_reaches_gap():
    # window is [earliest=8.0, latest=10.0] (width 2.0), and the only gap
    # [0,7] ends entirely before earliest -> greedy genuinely fails.
    # Widening extends earliest back by the window's own width (2.0) ->
    # new_earliest=6.0, which now overlaps [0,7].
    drafts = [_draft(0, "text", anchor_time=10.0, priority=3, min_duration=1.0, earliest=8.0)]
    gaps = [_gap(0.0, 7.0)]

    result = scheduler.solve(drafts, gaps)

    placements = _placements_by_shot(result)
    assert 0 in placements
    assert placements[0]["repairs_applied"] == ["relocate"]


# 2. Completion-before-anchor enforcement (the core bug fix).
def test_completion_must_be_before_latest_not_just_gap_end():
    # Gap has huge raw capacity (ends at 100), but the window's latest is 5.0.
    # Starting right at cursor=0 with duration=6.0 would finish at 6.0, past latest=5.0.
    drafts = [_draft(0, "text", anchor_time=5.0, priority=3, min_duration=6.0, earliest=0.0)]
    gaps = [_gap(0.0, 100.0)]

    result = scheduler.solve(drafts, gaps)

    # Must NOT be placed via plain greedy (gap.end=100 alone would wrongly allow it).
    placements = _placements_by_shot(result)
    assert 0 not in placements or placements[0]["repairs_applied"] != []
    # With no compress/measure fn, it can't be rescued -> drop.
    assert 0 in _dropped_by_shot(result)


# 3. Gap too short, compression rescues it.
def test_compression_rescues_too_short_gap():
    # window [0,5] (latest=5) has capacity 5.0; min_duration=6.0 doesn't fit.
    drafts = [_draft(0, "a long description", anchor_time=5.0, priority=3, min_duration=6.0)]
    gaps = [_gap(0.0, 6.0)]

    def compress_fn(text, target_duration):
        return "short"

    def measure_fn(text):
        return 4.0 if text == "short" else 6.0

    result = scheduler.solve(drafts, gaps, compress_fn=compress_fn, measure_fn=measure_fn)

    placements = _placements_by_shot(result)
    assert 0 in placements
    assert placements[0]["repairs_applied"] == ["compress"]
    assert placements[0]["text"] == "short"
    assert placements[0]["duration"] == 4.0


# 4. Compression insufficient -> merge (no candidate) -> relocate (still short) -> drop.
def test_compression_insufficient_falls_through_to_drop():
    drafts = [_draft(0, "a long description", anchor_time=5.0, priority=3, min_duration=6.0)]
    gaps = [_gap(0.0, 5.0)]

    def compress_fn(text, target_duration):
        return "still too long"

    def measure_fn(text):
        return 5.5  # still doesn't fit capacity of 5.0

    result = scheduler.solve(drafts, gaps, compress_fn=compress_fn, measure_fn=measure_fn)

    assert result["placements"] == []
    dropped = _dropped_by_shot(result)
    assert 0 in dropped


# 5. Compression provided but result still doesn't fit; max_compress_attempts respected.
def test_max_compress_attempts_respected():
    drafts = [_draft(0, "text", anchor_time=5.0, priority=3, min_duration=6.0)]
    gaps = [_gap(0.0, 5.0)]

    calls = []

    def compress_fn(text, target_duration):
        calls.append((text, target_duration))
        return "compressed"

    def measure_fn(text):
        return 5.5

    result = scheduler.solve(
        drafts, gaps, compress_fn=compress_fn, measure_fn=measure_fn, max_compress_attempts=1
    )

    assert len(calls) == 1  # only tried once, no retry loop
    assert result["placements"] == []
    trace_details = " ".join(t["detail"] for t in result["trace"] if t["shot_index"] == 0)
    assert "5.5" in trace_details or "compress" in trace_details


# 6. Competing drafts, one gap fits only one at a time.
def test_competing_drafts_higher_priority_wins_gap():
    drafts = [
        _draft(0, "low priority", anchor_time=5.0, priority=2, min_duration=4.0),
        _draft(1, "high priority", anchor_time=5.0, priority=5, min_duration=4.0),
    ]
    gaps = [_gap(0.0, 5.0)]  # only fits one 4.0s draft (leaves 1.0s, not enough for the second)

    result = scheduler.solve(drafts, gaps)

    placements = _placements_by_shot(result)
    assert 1 in placements  # higher priority wins
    assert 0 not in placements or 0 in _dropped_by_shot(result)


# 7. Competing drafts, gap fits both back-to-back.
def test_competing_drafts_both_fit_back_to_back():
    drafts = [
        _draft(0, "first", anchor_time=10.0, priority=5, min_duration=2.0),
        _draft(1, "second", anchor_time=10.0, priority=4, min_duration=2.0),
    ]
    gaps = [_gap(0.0, 10.0)]

    result = scheduler.solve(drafts, gaps)

    placements = _placements_by_shot(result)
    assert 0 in placements and 1 in placements
    first, second = placements[0], placements[1]
    assert second["start"] == pytest.approx(first["start"] + first["duration"] + _PADDING)


# 8. Occupied-only gaps overlapping the window -> drops; occupied gap untouched.
def test_occupied_gaps_never_used():
    drafts = [_draft(0, "text", anchor_time=5.0, priority=3, min_duration=1.0)]
    gaps = [_gap(0.0, 10.0, gap_class="occupied")]

    result = scheduler.solve(drafts, gaps)

    assert result["placements"] == []
    assert 0 in _dropped_by_shot(result)


# 9. Priority tie, different anchor_time -> earlier anchor wins.
def test_priority_tie_earlier_anchor_wins():
    drafts = [
        _draft(0, "later", anchor_time=8.0, priority=3, min_duration=4.0),
        _draft(1, "earlier", anchor_time=4.0, priority=3, min_duration=4.0),
    ]
    gaps = [_gap(0.0, 5.0)]  # only fits one 4.0s draft

    result = scheduler.solve(drafts, gaps)

    placements = _placements_by_shot(result)
    assert 1 in placements  # earlier anchor_time (shot 1, anchor=4.0) wins the tie
    assert 0 not in placements


# 10. Empty drafts list.
def test_empty_drafts_list():
    result = scheduler.solve([], [_gap(0.0, 10.0)])

    assert result["placements"] == []
    assert result["dropped"] == []
    assert result["trace"] == []


# 11. Empty gaps list.
def test_empty_gaps_list():
    drafts = [_draft(0, "text", anchor_time=5.0, priority=3, min_duration=1.0)]

    result = scheduler.solve(drafts, [])

    assert result["placements"] == []
    dropped = _dropped_by_shot(result)
    assert 0 in dropped
    assert "no gaps" in dropped[0]["reason"].lower()


# 12. Zero-width valid_window.
def test_zero_width_window_drops_cleanly_when_no_gap_matches():
    drafts = [_draft(0, "text", anchor_time=0.0, priority=3, min_duration=1.0, earliest=0.0)]
    gaps = [_gap(5.0, 10.0)]

    result = scheduler.solve(drafts, gaps)

    assert result["placements"] == []
    assert 0 in _dropped_by_shot(result)


def test_zero_width_window_places_when_gap_straddles_instant():
    drafts = [_draft(0, "text", anchor_time=0.0, priority=3, min_duration=0.0, earliest=0.0)]
    gaps = [_gap(0.0, 10.0)]

    result = scheduler.solve(drafts, gaps)

    assert 0 in _placements_by_shot(result)


# 13. compress_fn / measure_fn None -> repair steps skipped honestly.
def test_compress_skipped_without_fns_falls_to_merge_then_relocate_then_drop():
    drafts = [_draft(0, "text", anchor_time=5.0, priority=3, min_duration=6.0)]
    gaps = [_gap(0.0, 5.0)]

    result = scheduler.solve(drafts, gaps)  # no compress_fn, no measure_fn

    assert result["placements"] == []
    trace_steps = [t["step"] for t in result["trace"] if t["shot_index"] == 0]
    assert "compress" in trace_steps
    compress_entry = next(t for t in result["trace"] if t["shot_index"] == 0 and t["step"] == "compress")
    assert "skip" in compress_entry["detail"].lower()


# 14. Merge success: anchor-ordered text, intersection window, merged_shot_indices.
def test_merge_success_intersection_window_and_text_order():
    # A (anchor 4) placed first at start=0, cursor->2.25. C (anchor 10) placed
    # second at 2.25, cursor->4.5. B (anchor 2, so it narrates *before* A) fails
    # alone (window [0,2] can't reach past cursor 4.5) and must merge with A --
    # B's tight window [0,2] excludes C (C's start 2.25 isn't < 2), isolating
    # the merge candidate to exactly A.
    drafts = [
        _draft(0, "A", anchor_time=4.0, priority=5, min_duration=2.0, earliest=0.0),
        _draft(2, "C", anchor_time=10.0, priority=4, min_duration=2.0, earliest=0.0),
        _draft(1, "B", anchor_time=2.0, priority=3, min_duration=3.0, earliest=0.0),
    ]
    gaps = [_gap(0.0, 10.0)]

    def measure_fn(text):
        assert text == "B. A"  # narration follows anchor order: B (anchor 2) then A (anchor 4)
        return 1.8

    result = scheduler.solve(drafts, gaps, measure_fn=measure_fn)

    placements = _placements_by_shot(result)
    merged = placements.get(0)
    assert merged is not None
    assert merged["merged_shot_indices"] == [1]
    assert merged["text"] == "B. A"
    assert merged["repairs_applied"] == ["merge"]
    assert 1 not in placements  # absorbed into shot 0's placement

    # C's placement survived, repacked after the (shorter) merged block.
    assert 2 in placements
    assert placements[2]["start"] == pytest.approx(
        placements[0]["start"] + placements[0]["duration"] + _PADDING
    )


def test_merge_rolls_back_if_repack_breaks_later_occupant():
    # A (anchor 10) placed first at 0, cursor->2.25. C (anchor 4.25, latest=4.25
    # so it has *zero* slack: placed at 2.25, ends exactly at 4.25) placed
    # second. B (anchor 10, dur 3.0) fails alone (gap ends at 4.5, cursor
    # already at 4.5). Its wide window [0,10] makes both A and C merge
    # candidates; measure_fn always returns a duration too big for either
    # merge to fit (self-violating for the A attempt, and breaking C's
    # zero-slack placement for the C attempt) -> both roll back, B drops,
    # A and C's original placements must be untouched.
    drafts = [
        _draft(0, "A", anchor_time=10.0, priority=5, min_duration=2.0, earliest=0.0),
        _draft(2, "C", anchor_time=4.25, priority=4, min_duration=2.0, earliest=0.0),
        _draft(1, "B", anchor_time=10.0, priority=3, min_duration=3.0, earliest=0.0),
    ]
    gaps = [_gap(0.0, 4.5)]

    def measure_fn(text):
        return 8.0  # far too long for any merge in this tight gap to succeed

    result = scheduler.solve(drafts, gaps, measure_fn=measure_fn)

    placements = _placements_by_shot(result)
    # C's original placement must be untouched.
    assert 2 in placements
    assert placements[2]["start"] == pytest.approx(2.25)
    assert placements[2]["duration"] == 2.0
    # A must still be its own (unmerged) placement, since both merges rolled back.
    assert 0 in placements
    assert placements[0]["start"] == 0.0
    assert placements[0]["merged_shot_indices"] is None
    # B could not merge and has no other rescue -> dropped.
    assert 1 in _dropped_by_shot(result)


# 16. Three drafts sharing a gap; only two fit even after full repair chain.
def test_third_draft_failure_does_not_disturb_earlier_placements():
    drafts = [
        _draft(0, "A", anchor_time=10.0, priority=5, min_duration=3.0, earliest=0.0),
        _draft(1, "B", anchor_time=10.0, priority=4, min_duration=3.0, earliest=0.0),
        _draft(2, "C", anchor_time=10.0, priority=3, min_duration=5.0, earliest=0.0),
    ]
    gaps = [_gap(0.0, 7.0)]  # fits A+B back to back (3+0.25+3=6.25 <= 7), no room for C's 5.0

    result = scheduler.solve(drafts, gaps)

    placements = _placements_by_shot(result)
    assert 0 in placements
    assert 1 in placements
    assert 2 in _dropped_by_shot(result)
    # A and B's placements must be exactly as they'd be without C's interference.
    assert placements[0]["start"] == 0.0
    assert placements[1]["start"] == pytest.approx(3.0 + _PADDING)


# 17. solve() re-sorts drafts internally regardless of input order.
def test_solve_resorts_drafts_internally():
    drafts = [
        _draft(1, "low priority draft", anchor_time=5.0, priority=1, min_duration=4.0),
        _draft(0, "high priority draft", anchor_time=5.0, priority=5, min_duration=4.0),
    ]
    gaps = [_gap(0.0, 5.0)]

    result = scheduler.solve(drafts, gaps)

    placements = _placements_by_shot(result)
    assert 0 in placements  # higher priority (shot 0) wins despite being second in input order


# 18. Clear-vs-music preference wins over slack.
def test_clear_preferred_over_tighter_music_gap():
    drafts = [_draft(0, "text", anchor_time=10.0, priority=3, min_duration=2.0, earliest=0.0)]
    gaps = [
        _gap(0.0, 2.1, gap_class="music"),   # tighter slack (0.1s) but music
        _gap(3.0, 8.0, gap_class="clear"),   # looser slack (3.0s) but clear
    ]

    result = scheduler.solve(drafts, gaps)

    placements = _placements_by_shot(result)
    assert placements[0]["gap_class"] == "clear"
    assert placements[0]["start"] == 3.0


# 19. Determinism: identical input (fresh literals) -> identical output.
def test_solve_is_deterministic():
    def build():
        return (
            [
                _draft(0, "A", anchor_time=10.0, priority=5, min_duration=2.0, earliest=0.0),
                _draft(1, "B", anchor_time=8.0, priority=3, min_duration=2.0, earliest=0.0),
            ],
            [_gap(0.0, 10.0), _gap(0.0, 5.0, gap_class="music")],
        )

    drafts1, gaps1 = build()
    drafts2, gaps2 = build()
    gaps1_before = copy.deepcopy(gaps1)

    result1 = scheduler.solve(drafts1, gaps1)
    result2 = scheduler.solve(drafts2, gaps2)

    assert result1 == result2
    # Confirm the caller's gap list isn't mutated (internal deep copy).
    assert gaps1 == gaps1_before


# 20. compress_fn raising must not crash the whole solve -- falls through
# to merge/relocate/drop like any other compress failure.
def test_compress_fn_exception_is_caught_and_falls_through():
    drafts = [_draft(0, "text", anchor_time=5.0, priority=3, min_duration=6.0)]
    gaps = [_gap(0.0, 5.0)]

    def compress_fn(text, target_duration):
        raise RuntimeError("simulated API outage")

    def measure_fn(text):
        return 5.5

    result = scheduler.solve(drafts, gaps, compress_fn=compress_fn, measure_fn=measure_fn)

    assert result["placements"] == []
    assert 0 in _dropped_by_shot(result)
    compress_entries = [t for t in result["trace"] if t["shot_index"] == 0 and t["step"] == "compress"]
    assert any("raised" in e["detail"] for e in compress_entries)


# 21. measure_fn raising during a merge attempt must not crash the solve --
# that candidate is skipped and the next one (or relocate/drop) is tried.
def test_merge_measure_fn_exception_is_caught_and_falls_through():
    drafts = [
        _draft(0, "A", anchor_time=4.0, priority=5, min_duration=2.0, earliest=0.0),
        _draft(1, "B", anchor_time=2.0, priority=3, min_duration=3.0, earliest=0.0),
    ]
    gaps = [_gap(0.0, 4.0)]

    def measure_fn(text):
        raise RuntimeError("simulated TTS failure")

    result = scheduler.solve(drafts, gaps, measure_fn=measure_fn)

    placements = _placements_by_shot(result)
    assert 0 in placements
    assert placements[0]["merged_shot_indices"] is None  # merge never succeeded
    assert 1 in _dropped_by_shot(result)
    merge_entries = [t for t in result["trace"] if t["shot_index"] == 1 and t["step"] == "merge"]
    assert any("raised" in e["detail"] for e in merge_entries)


# 22. Merge appends to (doesn't overwrite) a prior repair's history.
def test_merge_appends_to_existing_repairs_applied():
    # A needs compression to fit at all (min_duration 12 vs gap 10), placed
    # via compress at start=0, duration=3.0 (compressed), cursor->3.25.
    # B (tight window [0,3], can't reach past cursor on its own) then
    # merges into A's now-compressed slot.
    drafts = [
        _draft(0, "A", anchor_time=10.0, priority=5, min_duration=12.0, earliest=0.0),
        _draft(1, "B", anchor_time=3.0, priority=3, min_duration=1.0, earliest=0.0),
    ]
    gaps = [_gap(0.0, 10.0)]

    def compress_fn(text, target_duration):
        return "A-short"

    def measure_fn(text):
        if text == "A-short":
            return 3.0
        if text == "B. A-short":
            return 2.5
        raise AssertionError(f"unexpected text measured: {text!r}")

    result = scheduler.solve(drafts, gaps, compress_fn=compress_fn, measure_fn=measure_fn)

    placements = _placements_by_shot(result)
    assert 0 in placements
    assert placements[0]["repairs_applied"] == ["compress", "merge"]
    assert placements[0]["merged_shot_indices"] == [1]
    assert placements[0]["text"] == "B. A-short"


def test_backfill_before_higher_priority_line():
    drafts = [_draft(1, "early", 3, 1, 2), _draft(2, "late", 12, 5, 2)]
    result = scheduler.solve(drafts, [_gap(0, 12)])
    assert not result["dropped"]
    assert {p["shot_index"]: p["start"] for p in result["placements"]} == {1: 0, 2: 4}


def test_backfill_middle_preserves_both_pauses():
    drafts = [
        _draft(1, "first", 2, 5, 2),
        _draft(2, "last", 9, 4, 2, earliest=6),
        _draft(3, "middle", 6, 2, 4 - 2 * _PADDING),
    ]
    result = scheduler.solve(drafts, [_gap(0, 9)])
    assert not result["dropped"]
    assert _placements_by_shot(result)[3]["start"] == pytest.approx(2 + _PADDING)


def test_millisecond_delay_cannot_round_into_protected_time():
    drafts = [_draft(0, "first", 2, 5, 1.0002), _draft(1, "last", 4, 4, 1)]
    placed = _placements_by_shot(scheduler.solve(drafts, [_gap(0.1501, 4)]))
    assert placed[0]["start"] == 0.151
    assert placed[1]["start"] == 1.402


def test_temporal_shot_cannot_relocate_into_earlier_scene():
    d = dict(_draft(2, "The door opens.", 5, 3, 2, 5, 8), in_shot_only=True)
    result = scheduler.solve([d], [_gap(2, 5)])
    assert not result["placements"]
    assert "in shot" in result["dropped"][0]["reason"]


def test_blocked_draft_skips_repair_callbacks():
    d = dict(_draft(1, "A bus stops.", 2, 1, None, 2, 4), in_shot_only=True)
    result = scheduler.solve([d], [], compress_fn=pytest.fail, measure_fn=pytest.fail)
    assert len(result["dropped"]) == 1
    assert result["trace"][0]["step"] == "drop"
