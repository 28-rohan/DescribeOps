"""Optional CPU evidence for local, chronological shot analysis."""
from __future__ import annotations

import importlib.util
import os
import re
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


@lru_cache(maxsize=1)
def engines():
    if os.getenv("DESCRIBEOPS_EVIDENCE", "auto").lower() in {"off", "0"}:
        return None, None
    pose = reader = None
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        pass
    else:
        reader = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
    model = Path(os.getenv("DESCRIBEOPS_POSE_MODEL", ".cache/pose_landmarker_lite.task"))
    if model.is_file() and importlib.util.find_spec("mediapipe"):
        import mediapipe as mp

        pose = mp.tasks.vision.PoseLandmarker.create_from_options(
            mp.tasks.vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model)), num_poses=4
            )
        )
    return pose, reader


def _words(reader, image):
    height, width = image.shape[:2]
    result = {}
    for quad, text, confidence in reader(image)[0] or []:
        key = re.sub(r"\W", "", text.casefold())
        if confidence < .88 or len(key) < 4 or len(text) > 80:
            continue
        x, y, w, h = cv2.boundingRect(np.asarray(quad, dtype=np.float32))
        centrality = 1 - abs((x + w / 2) / width - .5) - abs((y + h / 2) / height - .5)
        result[key] = (text, h / height * (.5 + centrality), x / width, y / height)
    return result


def confirmed_text(first, second):
    matches = [value for key, value in first.items() if key in second
               and abs(value[2] - second[key][2]) + abs(value[3] - second[key][3]) < .08]
    return [v[0] for v in sorted(matches, key=lambda v: -v[1])[:16]]


def notice(words):
    keys = {re.sub(r"\W", "", word.lower()) for word in words}
    if keys & {"softwareupdate", "systemupdate", "appupdate"} and any(
        k.startswith(("install", "download", "updatenow")) for k in keys
    ):
        return "A software update prompt appears."
    if "lowbattery" in keys and any("charge" in k or "power" in k for k in keys):
        return "A low battery warning appears."
    return None


def _bodies(engine, frame):
    import mediapipe as mp

    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    bodies = []
    for pts in engine.detect(image).pose_landmarks:
        if min(pts[i].visibility for i in (11, 12)) < .65:
            continue
        x, y = np.mean([(pts[i].x, pts[i].y) for i in (11, 12)], axis=0)
        radius = abs(pts[11].x - pts[12].x) * .32
        if radius < .025 or not 0 < x < 1 or not 0 < y < 1:
            continue
        h, w = frame.shape[:2]
        patch = frame[int(y*h):int((y+radius)*h), int(max(0, x-radius)*w):int((x+radius)*w)]
        if patch.size == 0:
            continue
        hist = cv2.calcHist([cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)], [0, 1, 2],
                            None, [8, 3, 3], [0, 180, 0, 256, 0, 256])
        inverted = all(pts[i].visibility > .7 and pts[i].y < y - .12 for i in (27, 28))
        # Hidden wrists give no evidence of a down position.
        wrists = [pts[i].y - y for i in (15, 16) if pts[i].visibility > .7]
        raised = None
        if len(wrists) == 2:
            if max(wrists) < -.08:
                raised = True
            elif min(wrists) > .04:
                raised = False
        bodies.append((float(x), float(y), (hist / hist.sum()).flatten(), inverted, raised))
    return bodies


def similarity(a, b):
    return float(np.minimum(a, b).sum())


def _arm_change(track):
    """Require two observations on each side of a transition, with no dropped frame."""
    for a, b, c, d in zip(track, track[1:], track[2:], track[3:]):
        if d[0] - a[0] != 3:
            continue
        states = [row[5] for row in (a, b, c, d)]
        if states == [False, False, True, True]:
            return "up"
        if states == [True, True, False, False]:
            return "down"
    return None


def tracks(frames):
    active = []
    for i, bodies in enumerate(frames):
        used = set()
        for x, y, hist, inverted, raised in bodies:
            choices = []
            for j, t in enumerate(active):
                if j in used or i - t[-1][0] > 2:
                    continue
                _, px, py, ph, *_ = t[-1]
                distance = abs(x-px) + abs(y-py)
                score = similarity(hist, ph)
                if distance < .35 and score > .55:
                    choices.append((score - distance, j))
            choices.sort(reverse=True)
            if not choices or (len(choices) > 1 and choices[0][0] - choices[1][0] < .1):
                active.append([])
                j = len(active) - 1
            else:
                j = choices[0][1]
            used.add(j)
            active[j].append((i, x, y, hist, inverted, raised))
    result = []
    for t in active:
        if len(t) < 2:
            continue
        result.append({
            "centers": [[i, round(x, 3), round(y, 3)] for i, x, y, *_ in t],
            "appearance": np.mean([p[3] for p in t], axis=0).round(4).tolist(),
            "inverted": sum(bool(p[4]) for p in t) >= 2,
            "arm_change": _arm_change(t),
            "arms_up": sum(bool(p[5]) for p in t) >= 2,
        })
    return result


def object_motion(frames):
    """Track textured points through the shot, subtract median camera movement."""
    gray = [cv2.cvtColor(cv2.resize(f, (320, 180)), cv2.COLOR_BGR2GRAY) for f in frames]
    points = cv2.goodFeaturesToTrack(gray[0], 100, .02, 8)
    if points is None:
        return []
    ids = np.arange(len(points))
    paths = {int(i): [p[0].round().astype(int).tolist()] for i, p in enumerate(points)}
    offset = np.zeros((1, 2))
    for a, b in zip(gray, gray[1:]):
        nxt, status, err = cv2.calcOpticalFlowPyrLK(a, b, points, None)
        back, valid, _ = cv2.calcOpticalFlowPyrLK(b, a, nxt, None)
        keep = ((status & valid).ravel().astype(bool) & (err.ravel() < 20)
                & (np.linalg.norm(back - points, axis=2).ravel() < 1.5))
        if keep.sum() < 5:
            break
        delta = np.median((nxt - points)[keep], axis=0)
        offset += delta
        ids, points = ids[keep], nxt[keep]
        for i, p in zip(ids, (points - offset)[:, 0]):
            paths[int(i)].append(p.round().astype(int).tolist())
    return [p for p in paths.values() if len(p) >= 3 and np.linalg.norm(
        np.subtract(p[-1], p[0])) > 8]


def analyze(paths, pose, reader):
    frames = [cv2.imread(str(p)) for p in paths]
    if any(f is None for f in frames):
        return {}
    mid = len(frames) // 2
    words = []
    if reader:
        first = _words(reader, frames[mid])
        if first:
            words = confirmed_text(first, _words(reader, frames[mid-1]))
    people = tracks([_bodies(pose, frame) for frame in frames]) if pose else []
    paths = object_motion(frames)
    return {"text": words, "people": people, "point_tracks": paths[:12],
            "moving_regions": moving_regions(paths)}


def assign_ids(scenes):
    registry = {}
    anchors = {}
    for scene in scenes:
        idx = scene["shot_index"]
        people = scene.get("evidence", {}).get("people", [])
        matches = []
        for person in people:
            scores = sorted(((min(similarity(person["appearance"], hist),
                                  similarity(person["appearance"], anchors[key])), key)
                             for key, (last, hist) in registry.items() if 0 < idx-last <= 6),
                            reverse=True)
            matches.append(scores[0][1] if scores and scores[0][0] >= .79
                           and (len(scores) == 1 or scores[0][0]-scores[1][0] > .1) else None)
        for p, match in zip(people, matches):
            if not match or matches.count(match) != 1:
                match = f"track_{len(registry)+1}"
            anchors.setdefault(match, p["appearance"])
            registry[match] = (idx, p["appearance"])
            p["track_id"] = match



def dense_enabled():
    return (os.getenv("DESCRIBEOPS_EVIDENCE", "auto").lower() not in {"off", "0"}
            and importlib.util.find_spec("mediapipe") is not None
            and Path(os.getenv("DESCRIBEOPS_POSE_MODEL", ".cache/pose_landmarker_lite.task")).is_file())


def select_frames(proof, count):
    """Keep both endpoints, midpoint and the strongest changes either side."""
    scores = [0.] * count
    for track in proof.get("people", []):
        points = track["centers"]
        for (_, x, y), (i, xx, yy) in zip(points, points[1:]):
            scores[i] += abs(x-xx) + abs(y-yy)
    for path in proof.get("point_tracks", []):
        for i, (a, b) in enumerate(zip(path, path[1:]), 1):
            scores[i] += float(np.linalg.norm(np.subtract(a, b))) / 320
    mid = count // 2

    def peak(start, stop):
        return max(range(start, stop), key=lambda i: (scores[i], -abs(i-(start+stop-1)/2)))

    return [0, peak(1, mid), mid, peak(mid+1, count-1), count-1]


def moving_regions(paths):
    """Group nearby points with similar motion into anonymous box tracks."""
    if not paths:
        return []
    starts = np.array([path[0] for path in paths])
    changes = np.array([path[2] for path in paths]) - starts
    seen = set()
    boxes = []
    for i in range(len(paths)):
        if i in seen:
            continue
        near = np.linalg.norm(starts - starts[i], axis=1) <= 48
        alike = np.linalg.norm(changes - changes[i], axis=1) <= 7
        group = [j for j in np.flatnonzero(near & alike) if j not in seen]
        if len(group) < 3:
            continue
        seen.update(group)
        track = []
        for frame in range(max(len(paths[j]) for j in group)):
            pts = np.array([paths[j][frame] for j in group if frame < len(paths[j])])
            if len(pts) < 3:
                break
            track.append([*pts.min(axis=0).tolist(), *pts.max(axis=0).tolist()])
        boxes.append(track)
    return boxes


_LOCATION = re.compile(
    r"\s+(?:in|near|at|inside|outside|within|from)\s+(?:the\s+)?"
    r"(?P<name>[A-Z][a-zA-Z'-]+(?:\s+[A-Z][a-zA-Z'-]+){0,5})[.]?$"
)


def remove_unverified_place(line, words):
    match = _LOCATION.search(line)
    if not match:
        return line
    name = re.sub(r"\W", "", match["name"].casefold())
    if any(name in re.sub(r"\W", "", word.casefold()) for word in words):
        return line
    prefix = line[:match.start()].rstrip(", ")
    if len(prefix.split()) < 3:
        return line
    return prefix + "."


def opening_title(words, caption, budget):
    """Only accept a multi-line heading with a subordinate line, not a name tag."""
    if len(words) < 2 or not re.match(r"^(on|of|in|at|for|from|by)\s", words[1]):
        return caption
    title = words[0]
    if not re.fullmatch(r"[A-Z][a-z]+(?: [A-Z][a-z]+){1,4}", title):
        return caption
    heading = f'Title, {title}.'
    # Omit the subtitle if it duplicates the place already shown under the heading.
    prefix = re.split(r"\s+(?:on|in|at|near) the [A-Z]", caption, maxsplit=1)[0].rstrip(".")
    if prefix.startswith("A herd of ") and " stands " in prefix:
        prefix = prefix.removeprefix("A herd of ").capitalize().replace(" stands ", " stand ", 1)
    combined = f"{heading} {prefix}."
    return combined if len(combined.split()) <= budget and len(prefix.split()) >= 3 else caption


_ACTIVITY = re.compile(
    r"\b(table tennis|ping[ -]?pong|tennis|badminton|pool|billiards|snooker|"
    r"baseball|hockey|basketball|soccer|football|golf|volleyball|squash|"
    r"piano|guitar|violin|drums|chess|boxing|wrestling)\b", re.I
)


def activity(line):
    match = _ACTIVITY.search(line)
    if not match:
        return None
    name = match[0].lower()
    if name.startswith("ping"):
        return "table tennis"
    if name == "pool":
        return "billiards" if re.search(r"\b(play\w* pool|pool table)\b", line, re.I) else None
    return name


def check_activity_changes(scenes):
    """Hold short conflicting cutaways bracketed by the same activity for review."""
    labels = [activity(s.get("description", "")) for s in scenes]
    for i, scene in enumerate(scenes):
        if (not labels[i] or "evidence" not in scene or scene["end"] - scene["start"] > 5
                or scene.get("review_only")):
            continue
        left = {labels[j] for j in range(max(0, i-6), i)
                if labels[j] and scene["start"] - scenes[j]["end"] <= 15}
        right = {labels[j] for j in range(i+1, min(len(scenes), i+7))
                 if labels[j] and scenes[j]["start"] - scene["end"] <= 15}
        support = left & right
        if (len(support) == 1 and labels[i] not in support
                and labels[i] not in [activity(t) for t in scene["evidence"].get("text", [])]):
            scene.update(review_only=True, review_reason="activity conflicts with surrounding shots")
