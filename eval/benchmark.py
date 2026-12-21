"""Time complete runs in order with shared model caches, using the current checkout."""

import argparse
import json
import sqlite3
import time
from pathlib import Path

from describeops import cli


def benchmark(video: Path, root: Path, asr_model: str) -> dict:
    import torch

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    run = cli.run_pipeline(video, runs_root=root, asr_model=asr_model)
    elapsed = time.perf_counter() - start

    def artifact(name):
        return json.loads((run / f"{name}.json").read_text(encoding="utf8"))

    with sqlite3.connect(run / "llm_costs.sqlite3") as db:
        calls = db.execute("SELECT stage, completion_tokens FROM llm_calls").fetchall()

    result = {
        "run_id": run.name,
        "project_id": artifact("run")["project_id"],
        "gpu": torch.cuda.get_device_name(),
        "model": artifact("scenes")["model"],
        "asr_model": asr_model,
        "seconds": round(elapsed, 3),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20),
        "calls": calls,
        "placements": artifact("schedule")["placements"],
        "dropped": artifact("schedule")["dropped"],
        "scene_errors": [
            s["shot_index"] for s in artifact("scenes")["scenes"] if "error" in s
        ],
        "has_ad_track": artifact("mux")["has_ad_track"],
    }
    (run / "benchmark.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--runs-root", type=Path, default=Path("runs/benchmarks"))
    parser.add_argument("--asr-model", default="medium")
    args = parser.parse_args()
    for clip in args.videos:
        print(json.dumps(benchmark(clip, args.runs_root, args.asr_model)), flush=True)


if __name__ == "__main__":
    main()

