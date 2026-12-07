"""Cross-view consistency and structure metrics for edited multi-view images.

At every held-out LiDAR anchor visible in two cameras ``i`` and ``j``:

* 3D-CEC: ``|dL_i - dL_j|``, the difference of the CIELAB lightness edit;
* 3D-CCC: L2 distance between the full CIELAB edit vectors;
* R-CEC: 3D-CEC divided by the mean edit magnitude of the two views
  (lower-bounded by one lightness level).

Anchors are averaged per frame, frames per weather and weathers equally.
"""

from __future__ import annotations

import itertools

import cv2
import numpy as np

from ..correction import Images, Projections, lab_edit_vectors

FAILURE_THRESHOLD = 18.0


def correspondence_metrics(
    clear: Images,
    edited: Images,
    projections: Projections,
    anchor_mask: np.ndarray,
) -> dict:
    vectors = lab_edit_vectors(clear, edited, projections)
    cec, ccc, relative = [], [], []
    for left, right in itertools.combinations(sorted(clear), 2):
        valid = anchor_mask & projections[left].visible & projections[right].visible
        if not valid.any():
            continue
        a, b = vectors[left][valid], vectors[right][valid]
        delta = a - b
        cec.append(np.abs(delta[:, 0]))
        ccc.append(np.linalg.norm(delta, axis=1))
        strength = 0.5 * (np.abs(a[:, 0]) + np.abs(b[:, 0]))
        relative.append(cec[-1] / np.maximum(strength, 1.0))
    if not cec:
        raise RuntimeError("no held-out anchor is shared by two cameras")
    return {
        "3D-CEC": float(np.concatenate(cec).mean()),
        "3D-CCC": float(np.concatenate(ccc).mean()),
        "R-CEC": float(np.concatenate(relative).mean()),
        "pair_count": int(sum(len(x) for x in cec)),
    }


def canny_f1(clear: np.ndarray, edited: np.ndarray, tolerance: int = 1) -> float:
    """F1 of Canny edges with a one-pixel matching tolerance."""
    a = cv2.Canny(cv2.cvtColor(clear, cv2.COLOR_BGR2GRAY), 100, 200) > 0
    b = cv2.Canny(cv2.cvtColor(edited, cv2.COLOR_BGR2GRAY), 100, 200) > 0
    kernel = np.ones((2 * tolerance + 1, 2 * tolerance + 1), np.uint8)
    a_dilated = cv2.dilate(a.astype(np.uint8), kernel) > 0
    b_dilated = cv2.dilate(b.astype(np.uint8), kernel) > 0
    precision = (b & a_dilated).sum() / max(b.sum(), 1)
    recall = (a & b_dilated).sum() / max(a.sum(), 1)
    return float(2 * precision * recall / max(precision + recall, 1e-8))


def structure_metrics(clear: np.ndarray, edited: np.ndarray) -> dict:
    from skimage.metrics import structural_similarity

    clear_gray = cv2.cvtColor(clear, cv2.COLOR_BGR2GRAY)
    edited_gray = cv2.cvtColor(edited, cv2.COLOR_BGR2GRAY)
    return {
        "SSIM": float(structural_similarity(clear_gray, edited_gray, data_range=255)),
        "Canny": canny_f1(clear, edited),
        "Edit": float(np.abs(clear.astype(np.float32) - edited.astype(np.float32)).mean()),
    }


def summarize_frames(frames: list[dict], structure: list[dict]) -> dict:
    """Average frame-level correspondence metrics and image-level structure metrics."""
    out = {
        key: float(np.mean([row[key] for row in frames]))
        for key in ("3D-CEC", "3D-CCC", "R-CEC")
    }
    out["Fail"] = float(np.mean([row["3D-CEC"] > FAILURE_THRESHOLD for row in frames]))
    for key in ("SSIM", "Canny", "Edit"):
        out[key] = float(np.mean([row[key] for row in structure]))
    out["frames"] = len(frames)
    out["images"] = len(structure)
    out["held_out_pairs"] = int(sum(row["pair_count"] for row in frames))
    return out


def macro_average(per_weather: dict[str, dict]) -> dict:
    keys = ("3D-CEC", "3D-CCC", "R-CEC", "SSIM", "Canny", "Edit", "Fail")
    return {key: float(np.mean([row[key] for row in per_weather.values()])) for key in keys}
