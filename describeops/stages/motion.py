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


def measure(paths: list[str]) -> dict:
    """Keep every interval so an action returning to its start isn't lost."""
    frames = []
    for path in paths:
        frame = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if frame is None:
            return {}
        small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        frames.append(cv2.GaussianBlur(small, (5, 5), 0))
    pairs = [_pair(a, b) for a, b in zip(frames, frames[1:])]
    if not pairs:
        return {}
    return {"intervals": pairs, "peak_change": max(p["changed_fraction"] for p in pairs)}

