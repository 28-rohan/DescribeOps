import json
import sqlite3

import torch

from eval import benchmark


def test_benchmark_reports_failed_scene_without_counting_it_as_placed(tmp_path, monkeypatch):
    for name, value in {
        "run": {"project_id": "project"},
        "scenes": {"model": "fixture", "scenes": [{"shot_index": 0, "error": "invalid"}]},
        "schedule": {"placements": [], "dropped": []},
        "mux": {"has_ad_track": False},
    }.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(value))
    with sqlite3.connect(tmp_path / "llm_costs.sqlite3") as db:
        db.execute("CREATE TABLE llm_calls(stage TEXT, completion_tokens INTEGER)")
        db.execute("INSERT INTO llm_calls VALUES ('s06_scenes', 12)")
    monkeypatch.setattr(benchmark.cli, "run_pipeline", lambda *a, **kw: tmp_path)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "GPU")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 2**20)
    benchmark.benchmark(tmp_path / "input.mp4", tmp_path, "medium")
    result = json.loads((tmp_path / "benchmark.json").read_text())
    assert result["scene_errors"] == [0]
    assert result["calls"] == [["s06_scenes", 12]]
    assert result["peak_allocated_mib"] == 1
    assert not result["placements"] and not result["has_ad_track"]

