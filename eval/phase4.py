"""Generate a time-aligned, human-reviewable comparison from two real runs.

A line is eligible if its midpoint falls within the event. This accommodates
slightly rounded reference times without awarding credit to earlier scenes.
Candidate selection is temporal only. The reviewer judges actual meaning.
"""

import argparse
import csv
import json
from pathlib import Path

REFERENCES = Path(__file__).parent / "golden" / "phase4.json"


def _read(folder, name):
    return json.loads((folder / f"{name}.json").read_text(encoding="utf8"))


def observations(folder: Path) -> dict:
    """Collect generated material only, excluding Studio decisions."""
    schedule = _read(folder, "schedule")
    shots = {s["shot_index"]: s for s in _read(folder, "shots")["shots"]}
    drafts = _read(folder, "drafts")["drafts"]
    gaps = _read(folder, "gaps")["gaps"]
    lines = sorted(schedule["placements"], key=lambda p: p["start"])
    outside = []
    previous = 0
    for p in lines:
        start = p["start"]
        end = start + p["duration"]
        if start < previous - .001 or p["duration"] <= 0:
            raise ValueError(f"invalid or overlapping placements in {folder}")
        previous = end
        if not any(g["start"] <= start + .001 and g["end"] >= end - .001
                   and g["class"] != "occupied" for g in gaps):
            raise ValueError(f"placement outside usable gaps in {folder}")
        shot = shots[p["shot_index"]]
        if start < shot["start"] - .001 or end > shot["end"] + .001:
            outside.append(p["shot_index"])
    if bool(lines) != _read(folder, "mux")["has_ad_track"]:
        raise ValueError(f"schedule and mux disagree in {folder}")
    return {
        "project": _read(folder, "run")["project_id"],
        "spoken": lines,
        "drafts": [
            {**d, "start": shots[d["shot_index"]]["start"], "end": shots[d["shot_index"]]["end"]}
            for d in drafts
        ],
        "outside_shot": outside,
        "stages": _read(folder, "timings")["stages_sec"],
    }


def candidates(run, begin, end):
    return {
        "drafts": [d["text"] for d in run["drafts"] if d["start"] < end and begin < d["end"]],
        "spoken": [p["text"] for p in run["spoken"] if begin <= p["start"] + p["duration"] / 2 < end],
    }


def compare(name, reference, before, after):
    if before["project"] != after["project"]:
        raise ValueError(f"mismatched source videos for {name}")
    rows = []
    for i, (start, end, fact) in enumerate(reference["events"], 1):
        row = {"event": f"{name}-{i}", "start": start, "end": end, "reference": fact}
        for label, data in (("before", before), ("after", after)):
            for field, texts in candidates(data, start, end).items():
                row[f"{label}_{field}"] = " | ".join(texts)
                row[f"{label}_{field}_credit"] = "" if texts else 0
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSON mapping clip name to [baseline, candidate] paths")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    refs = json.loads(REFERENCES.read_text(encoding="utf8"))
    for file in ("phase5.json", "phase6.json", "phase7.json"):
        refs.update(json.loads(REFERENCES.with_name(file).read_text(encoding="utf8")))
    pairs = json.loads(args.manifest.read_text(encoding="utf8"))
    rows = []
    for name, (before, after) in pairs.items():
        rows.extend(compare(name, refs[name], observations(Path(before)), observations(Path(after))))
    if not rows:
        parser.error("provide at least one pair with reference events")
    with args.output.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
