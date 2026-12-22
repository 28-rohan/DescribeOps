"""Time S6 on frozen local shots. Run once per configuration in a fresh process."""
from __future__ import annotations

import argparse
import ctypes
import json
import platform
import shutil
import time
from pathlib import Path


def active_time():
    if platform.system() != "Windows":
        return time.monotonic()
    value = ctypes.c_ulonglong()
    if not ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(value)):
        raise ctypes.WinError()
    return value.value / 10_000_000


def prepare(source: Path, output: Path, indices: list[int], even_five=False):
    data = json.loads((source / "shots.json").read_text(encoding="utf8"))
    selected = [s for s in data["shots"] if s["shot_index"] in indices]
    if not indices or len(indices) != len(set(indices)) or len(selected) != len(indices):
        raise ValueError("select valid, unique shot indices")
    for shot in selected:
        if even_five and len(shot["frame_paths"]) == 9:
            for field in ("frame_paths", "sample_times"):
                shot[field] = shot[field][::2]
    output.mkdir(parents=True, exist_ok=False)
    for name in ("gaps.json", "transcript.json"):
        shutil.copyfile(source / name, output / name)
    data.update(shots=selected, num_shots=len(selected))
    (output / "shots.json").write_text(json.dumps(data), encoding="utf8")


def measure(folder: Path):
    import torch
    from describeops.stages import s06_scenes

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = active_time()
    wall = time.perf_counter()
    result = s06_scenes.run(folder, db_path=folder / "costs.sqlite3")
    torch.cuda.synchronize()
    stats = {
        "active_seconds": active_time() - start,
        "wall_seconds": time.perf_counter() - wall,
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
        "gpu": torch.cuda.get_device_name(),
        "shots": len(result["scenes"]),
        "errors": sum("error" in s for s in result["scenes"]),
        "review_only": sum(bool(s.get("review_only")) for s in result["scenes"]),
    }
    (folder / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("warmup", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("shots", type=int, nargs="+")
    parser.add_argument("--even-five", action="store_true", help="Phase 4 sampling on nine-frame inputs")
    args = parser.parse_args()
    prepare(args.warmup, args.output / "warm", [0], args.even_five)
    prepare(args.source, args.output / "timed", args.shots, args.even_five)
    for tag in ("warm", "timed"):
        print(tag, measure(args.output / tag))


if __name__ == "__main__":
    main()

