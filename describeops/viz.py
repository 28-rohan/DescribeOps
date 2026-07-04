"""Speech-vs-gaps timeline plot.

Not a pipeline stage — a reporting utility for the W2 deliverable in plan
§4: a matplotlib PNG showing S4's speech regions against S5's classified
gaps, for the writeup. Reads `speech_map.json` and `gaps.json` from a run
directory and writes a PNG (default: `run_dir/timeline.png`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

_GAP_CLASS_COLORS = {"clear": "#2ca02c", "music": "#ff7f0e", "occupied": "#d62728"}
_SPEECH_COLOR = "#1f77b4"


def plot_gap_timeline(run_dir: str | Path, output_path: str | Path | None = None) -> Path:
    """Plot S4 speech regions vs. S5 classified gaps for a run directory.

    Args:
        run_dir: run directory containing `speech_map.json` and `gaps.json`.
        output_path: where to save the PNG (default: `run_dir/timeline.png`).

    Returns:
        The path the PNG was written to.
    """
    run_dir = Path(run_dir)
    speech_map_path = run_dir / "speech_map.json"
    gaps_path = run_dir / "gaps.json"
    if not speech_map_path.is_file():
        raise FileNotFoundError(f"speech_map.json not found in {run_dir}")
    if not gaps_path.is_file():
        raise FileNotFoundError(f"gaps.json not found in {run_dir}")

    speech_map = json.loads(speech_map_path.read_text())
    gaps = json.loads(gaps_path.read_text())

    duration = speech_map["duration_sec"]
    speech_bars = [
        (r["start"], r["end"] - r["start"]) for r in speech_map["speech_regions"]
    ]

    gaps_by_class: dict[str, list[tuple[float, float]]] = {}
    for g in gaps["gaps"]:
        gaps_by_class.setdefault(g["class"], []).append((g["start"], g["end"] - g["start"]))

    fig, ax = plt.subplots(figsize=(12, 2.5))

    ax.broken_barh(speech_bars, (10, 8), facecolors=_SPEECH_COLOR, label="speech")
    for gap_class, bars in gaps_by_class.items():
        color = _GAP_CLASS_COLORS.get(gap_class, "#7f7f7f")
        ax.broken_barh(bars, (0, 8), facecolors=color, label=f"gap ({gap_class})")

    ax.set_xlim(0, duration)
    ax.set_ylim(0, 20)
    ax.set_yticks([4, 14])
    ax.set_yticklabels(["gaps", "speech"])
    ax.set_xlabel("time (s)")
    ax.set_title(f"{speech_map['video_id']}: speech vs. gaps")

    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc="upper right", fontsize=8)

    fig.tight_layout()

    output_path = Path(output_path) if output_path else run_dir / "timeline.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    return output_path


if __name__ == "__main__":
    plot_gap_timeline(sys.argv[1])
