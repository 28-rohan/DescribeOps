import sqlite3

import pytest

from eval import run_eval


def _schedule(placements=None, dropped=None):
    return {
        "video_id": "demo",
        "source_path": "demo.mp4",
        "placements": placements or [],
        "dropped": dropped or [],
        "trace": [],
    }


def _speech_map(regions=None, duration_sec=10.0):
    return {
        "video_id": "demo",
        "source_path": "demo.mp4",
        "audio_path": "demo.wav",
        "duration_sec": duration_sec,
        "time_resolution_sec": 0.01,
        "speech_regions": regions or [],
    }


def _placement(shot_index, start, duration, repairs_applied=None, gap_class="clear"):
    return {
        "shot_index": shot_index,
        "text": "a description",
        "start": start,
        "duration": duration,
        "gap_class": gap_class,
        "merged_shot_indices": None,
        "repairs_applied": repairs_applied or [],
    }


# --- timing violations ---


def test_no_violations_when_placements_avoid_speech():
    schedule = _schedule(placements=[_placement(0, 1.0, 2.0)])
    speech_map = _speech_map(regions=[{"start": 5.0, "end": 6.0}])

    violations = run_eval.compute_timing_violations(schedule, speech_map)

    assert violations == []


def test_violation_detected_on_overlap():
    schedule = _schedule(placements=[_placement(0, 4.5, 1.0)])  # spans 4.5-5.5
    speech_map = _speech_map(regions=[{"start": 5.0, "end": 6.0}])

    violations = run_eval.compute_timing_violations(schedule, speech_map)

    assert len(violations) == 1
    assert violations[0]["shot_index"] == 0
    assert violations[0]["overlaps_speech_region"] == {"start": 5.0, "end": 6.0}


def test_violation_detected_on_exact_boundary_touch_is_not_a_violation():
    # placement ends exactly when speech starts -- touching, not overlapping
    schedule = _schedule(placements=[_placement(0, 4.0, 1.0)])  # spans 4.0-5.0
    speech_map = _speech_map(regions=[{"start": 5.0, "end": 6.0}])

    violations = run_eval.compute_timing_violations(schedule, speech_map)

    assert violations == []


def test_multiple_placements_multiple_regions_only_overlaps_reported():
    schedule = _schedule(
        placements=[
            _placement(0, 1.0, 1.0),  # 1.0-2.0, clean
            _placement(1, 4.5, 1.0),  # 4.5-5.5, overlaps 5.0-6.0
        ]
    )
    speech_map = _speech_map(regions=[{"start": 2.5, "end": 3.0}, {"start": 5.0, "end": 6.0}])

    violations = run_eval.compute_timing_violations(schedule, speech_map)

    assert len(violations) == 1
    assert violations[0]["shot_index"] == 1


def test_no_placements_no_violations():
    schedule = _schedule(placements=[])
    speech_map = _speech_map(regions=[{"start": 1.0, "end": 2.0}])

    assert run_eval.compute_timing_violations(schedule, speech_map) == []


# --- gap-fit rate ---


def test_gap_fit_rate_all_fit_without_repair():
    schedule = _schedule(
        placements=[_placement(0, 0, 1, repairs_applied=[]), _placement(1, 2, 1, repairs_applied=["merge"])]
    )

    assert run_eval.compute_gap_fit_rate(schedule) == pytest.approx(1.0)


def test_gap_fit_rate_excludes_compressed():
    schedule = _schedule(
        placements=[
            _placement(0, 0, 1, repairs_applied=[]),
            _placement(1, 2, 1, repairs_applied=["compress"]),
        ]
    )

    assert run_eval.compute_gap_fit_rate(schedule) == pytest.approx(0.5)


def test_gap_fit_rate_excludes_dropped_from_numerator_but_counts_in_denominator():
    schedule = _schedule(
        placements=[_placement(0, 0, 1, repairs_applied=[])],
        dropped=[{"shot_index": 1, "reason": "no gaps available"}],
    )

    assert run_eval.compute_gap_fit_rate(schedule) == pytest.approx(0.5)


def test_gap_fit_rate_no_drafts_at_all_is_perfect_by_convention():
    schedule = _schedule(placements=[], dropped=[])

    assert run_eval.compute_gap_fit_rate(schedule) == pytest.approx(1.0)


def test_gap_fit_rate_all_dropped_is_zero():
    schedule = _schedule(placements=[], dropped=[{"shot_index": 0, "reason": "no gaps available"}])

    assert run_eval.compute_gap_fit_rate(schedule) == pytest.approx(0.0)


# --- cost breakdown ---


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "llm_costs.sqlite3"
    conn = sqlite3.connect(path)
    conn.execute(
        """CREATE TABLE llm_calls (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            stage TEXT NOT NULL,
            backend TEXT NOT NULL,
            model TEXT NOT NULL,
            prompt_tokens INTEGER NOT NULL,
            completion_tokens INTEGER NOT NULL,
            cost_usd REAL NOT NULL,
            latency_sec REAL NOT NULL
        )"""
    )
    rows = [
        ("2026-01-01T00:00:00", "s06_scenes", "local", "qwen", 100, 20, 0.0, 1.5),
        ("2026-01-01T00:00:01", "s06_scenes", "local", "qwen", 100, 20, 0.0, 1.2),
        ("2026-01-01T00:00:02", "s08_drafts", "claude", "claude-opus-4-8", 200, 50, 0.01, 2.0),
    ]
    conn.executemany(
        "INSERT INTO llm_calls (timestamp, stage, backend, model, prompt_tokens, "
        "completion_tokens, cost_usd, latency_sec) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()
    conn.close()
    return path


def test_cost_breakdown_groups_by_stage(db_path):
    breakdown = run_eval.compute_cost_breakdown(db_path, video_duration_sec=60.0)

    assert breakdown["cost_by_stage"]["s06_scenes"]["num_calls"] == 2
    assert breakdown["cost_by_stage"]["s06_scenes"]["total_cost_usd"] == pytest.approx(0.0)
    assert breakdown["cost_by_stage"]["s06_scenes"]["total_tokens"] == 240
    assert breakdown["cost_by_stage"]["s06_scenes"]["avg_latency_sec"] == pytest.approx(1.35)

    assert breakdown["cost_by_stage"]["s08_drafts"]["num_calls"] == 1
    assert breakdown["cost_by_stage"]["s08_drafts"]["total_cost_usd"] == pytest.approx(0.01)


def test_cost_breakdown_totals_and_per_minute(db_path):
    breakdown = run_eval.compute_cost_breakdown(db_path, video_duration_sec=60.0)

    assert breakdown["total_cost_usd"] == pytest.approx(0.01)
    assert breakdown["cost_per_video_minute_usd"] == pytest.approx(0.01)


def test_cost_breakdown_empty_db(tmp_path):
    path = tmp_path / "empty.sqlite3"
    conn = sqlite3.connect(path)
    conn.execute(
        """CREATE TABLE llm_calls (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            stage TEXT NOT NULL,
            backend TEXT NOT NULL,
            model TEXT NOT NULL,
            prompt_tokens INTEGER NOT NULL,
            completion_tokens INTEGER NOT NULL,
            cost_usd REAL NOT NULL,
            latency_sec REAL NOT NULL
        )"""
    )
    conn.commit()
    conn.close()

    breakdown = run_eval.compute_cost_breakdown(path, video_duration_sec=60.0)

    assert breakdown["cost_by_stage"] == {}
    assert breakdown["total_cost_usd"] == pytest.approx(0.0)
    assert breakdown["cost_per_video_minute_usd"] == pytest.approx(0.0)


def test_cost_breakdown_zero_duration_avoids_division_by_zero(db_path):
    breakdown = run_eval.compute_cost_breakdown(db_path, video_duration_sec=0.0)

    assert breakdown["cost_per_video_minute_usd"] == pytest.approx(0.0)


# --- run_eval orchestration ---


@pytest.fixture
def run_dir(tmp_path, db_path):
    import json

    (tmp_path / "schedule.json").write_text(
        json.dumps(
            _schedule(
                placements=[_placement(0, 1.0, 1.0, repairs_applied=[])],
                dropped=[{"shot_index": 1, "reason": "no gaps available"}],
            )
        )
    )
    (tmp_path / "speech_map.json").write_text(json.dumps(_speech_map(regions=[], duration_sec=10.0)))
    return tmp_path


def test_run_eval_writes_eval_json(run_dir, db_path):
    result = run_eval.run(run_dir, db_path=db_path)

    assert (run_dir / "eval.json").is_file()
    assert result["video_id"] == "demo"
    assert result["num_timing_violations"] == 0
    assert result["gap_fit_rate"] == pytest.approx(0.5)
    assert "cost_by_stage" in result


def test_run_eval_missing_schedule_raises(tmp_path, db_path):
    with pytest.raises(FileNotFoundError):
        run_eval.run(tmp_path, db_path=db_path)


def test_run_eval_missing_speech_map_raises(tmp_path, db_path):
    import json

    (tmp_path / "schedule.json").write_text(json.dumps(_schedule()))

    with pytest.raises(FileNotFoundError):
        run_eval.run(tmp_path, db_path=db_path)


def test_run_eval_is_rerunnable(run_dir, db_path):
    first = run_eval.run(run_dir, db_path=db_path)
    second = run_eval.run(run_dir, db_path=db_path)

    assert first == second


def test_managed_run_rejects_shared_cost_database(run_dir):
    (run_dir / "run.json").write_text("{}")
    with pytest.raises(ValueError, match="own cost"):
        run_eval.run(run_dir, run_dir / "shared.db")


def test_eval_includes_dialogue_only_found_by_asr(run_dir, db_path):
    (run_dir / "transcript.json").write_text('{"words":[{"start":1.5,"end":2.5}]}')
    assert run_eval.run(run_dir, db_path)["num_timing_violations"] == 1
