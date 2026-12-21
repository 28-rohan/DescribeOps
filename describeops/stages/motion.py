"""Small, camera-compensated change measurements for shot analysis."""

from pathlib import Path

import cv2
import numpy as np


def _pair(a: np.ndarray, b: np.ndarray) -> dict:
    # Estimate background motion before interpreting a pan as subject motion.
    points = cv2.goodFeaturesToTrack(a, 200, 0.01, 5)
    warp = None
    if points is not None and len(points) >= 12:
        moved, status, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None)
        valid = status.ravel() == 1
        if valid.sum() >= 12:
            matrix, inliers = cv2.estimateAffinePartial2D(
                points[valid], moved[valid], ransacReprojThreshold=1.5
            )
            if matrix is not None and inliers.mean() >= 0.7:
                warp = matrix

    h, w = a.shape
    mask = np.ones_like(a)
    if warp is not None:
        mask = cv2.warpAffine(mask, warp, (w, h), flags=cv2.INTER_NEAREST)
        if mask.mean() >= 0.65:
            a = cv2.warpAffine(a, warp, (w, h))
        else:
            mask.fill(1)
            warp = None
    changed = cv2.absdiff(a, b)[mask > 0] > 20
    return {"changed_fraction": round(float(changed.mean()), 4), "aligned": warp is not None}


def has_grid(gray: np.ndarray) -> bool:
    """Detect rows and columns of repeated rectangles, not their meaning."""
    contours, _ = cv2.findContours(cv2.Canny(gray, 40, 100), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not 0.015 * gray.size < w * h < 0.3 * gray.size:
            continue
        if cv2.contourArea(contour) < 0.9 * w * h:
            continue
        if any(abs(x - i) < w / 8 and abs(y - j) < h / 8 for i, j, _, _ in boxes):
            continue
        boxes.append((x, y, w, h))
    for _, _, w, h in boxes:
        group = [(x, y) for x, y, a, b in boxes if abs(a - w) < w / 8 and abs(b - h) < h / 8]
        if len(group) >= 4:
            xs, ys = zip(*group)
            if max(xs) - min(xs) >= w and max(ys) - min(ys) >= h:
                return True
    return False


def measure(paths: list[str]) -> dict:
    """Keep every interval so an action returning to its start isn't lost."""
    frames = []
    grid = False
    for i, path in enumerate(paths):
        frame = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if frame is None:
            return {}
        if i == len(paths) // 2:
            grid = has_grid(frame)
        small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        frames.append(cv2.GaussianBlur(small, (5, 5), 0))
    pairs = [_pair(a, b) for a, b in zip(frames, frames[1:])]
    if not pairs:
        return {}
    return {"grid": grid, "intervals": pairs, "peak_change": max(p["changed_fraction"] for p in pairs)}

