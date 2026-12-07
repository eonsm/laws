"""LiDAR-anchored cross-view correction of independently edited views.

A frozen image editor processes every camera separately, so the same 3D
surface can receive a different weather response in each view. LiDAR returns
projected into several cameras give pixel correspondences of the same physical
point without any feature matching. This module uses those correspondences to
measure and reduce the cross-view disagreement of the weather edit.

Two correction schemes are provided:

``correct_views``
    Luminance-only correction (Sec. 3.2 of the paper): trigger on the
    anchor-level inconsistency, normalise the global edit magnitude across
    cameras, then propagate the residual to a reference camera with linear
    interpolation over the anchors. Chroma of the edit is left untouched.

``correct_views_consensus``
    CIELAB variant used for the Waymo benchmark tables: every camera is pulled
    towards the per-anchor median edit vector of all cameras, optionally after
    a robust per-channel affine alignment.

All functions take BGR ``uint8`` images keyed by camera id and
:class:`~laws.geometry.Projection` objects computed from the same sweep, so the
anchor index is shared across cameras.
"""

from __future__ import annotations

import itertools
import math
import warnings
from typing import Any, Optional, Sequence

import cv2
import numpy as np
from scipy.interpolate import griddata
from scipy.ndimage import distance_transform_edt

from .geometry import Projection

Images = dict[int, np.ndarray]
Projections = dict[int, Projection]

DEFAULT_TRIGGER = 18.0
MIN_PAIR_ANCHORS = 20


def _cameras(images: Images) -> list[int]:
    return sorted(images)


# ---------------------------------------------------------------------------
# Luminance correction
# ---------------------------------------------------------------------------

def luminance_edits(clear: Images, edited: Images) -> dict[int, np.ndarray]:
    """Per-pixel change of the YCrCb luminance introduced by the editor."""
    edits = {}
    for camera in _cameras(clear):
        source = cv2.cvtColor(clear[camera], cv2.COLOR_BGR2YCrCb)[..., 0]
        target = cv2.cvtColor(edited[camera], cv2.COLOR_BGR2YCrCb)[..., 0]
        edits[camera] = target.astype(np.float32) - source.astype(np.float32)
    return edits


def pairwise_inconsistency(
    clear: Images,
    edited: Images,
    projections: Projections,
    anchor_mask: np.ndarray,
) -> dict[str, Any]:
    """Mean absolute luminance-edit difference at shared anchors (Eq. 3)."""
    edits = luminance_edits(clear, edited)
    pairs: dict[str, dict[str, Any]] = {}
    errors: list[np.ndarray] = []
    for left, right in itertools.combinations(_cameras(clear), 2):
        lp, rp = projections[left], projections[right]
        shared = anchor_mask & lp.visible & rp.visible
        key = f"cam{left}_cam{right}"
        if not shared.any():
            pairs[key] = {"cameras": [left, right], "count": 0, "error": None}
            continue
        error = np.abs(
            edits[left][lp.v[shared], lp.u[shared]]
            - edits[right][rp.v[shared], rp.u[shared]]
        )
        errors.append(error)
        pairs[key] = {
            "cameras": [left, right],
            "count": int(len(error)),
            "error": float(error.mean()),
            "p50": float(np.percentile(error, 50)),
            "p90": float(np.percentile(error, 90)),
        }
    if not errors:
        return {"available": False, "count": 0, "error": None, "pairs": pairs}
    joined = np.concatenate(errors)
    return {
        "available": True,
        "count": int(len(joined)),
        "error": float(joined.mean()),
        "p50": float(np.percentile(joined, 50)),
        "p90": float(np.percentile(joined, 90)),
        "pairs": pairs,
    }


def normalize_edit_magnitude(
    clear: Images,
    edited: Images,
    min_magnitude: float = 0.5,
    min_adjustment: float = 0.02,
    eps: float = 0.1,
) -> tuple[Images, dict[str, Any]]:
    """Rescale each view's luminance edit to the mean magnitude (Eq. 4).

    Views whose edit is almost zero, or whose scale is within
    ``min_adjustment`` of one, are returned unchanged.
    """
    edits = luminance_edits(clear, edited)
    cameras = _cameras(clear)
    magnitudes = {camera: float(np.mean(np.abs(edits[camera]))) for camera in cameras}
    target = float(np.mean(list(magnitudes.values())))
    normalized: Images = {}
    scales: dict[str, float] = {}
    for camera in cameras:
        scale = target / max(magnitudes[camera], eps)
        scales[str(camera)] = scale
        source = cv2.cvtColor(clear[camera], cv2.COLOR_BGR2YCrCb).astype(np.float32)
        result = cv2.cvtColor(edited[camera], cv2.COLOR_BGR2YCrCb).astype(np.float32)
        if magnitudes[camera] >= min_magnitude and abs(scale - 1.0) >= min_adjustment:
            result[..., 0] = np.clip(source[..., 0] + edits[camera] * scale, 0, 255)
        normalized[camera] = cv2.cvtColor(result.astype(np.uint8), cv2.COLOR_YCrCb2BGR)
    return normalized, {"target_magnitude": target, "scales": scales}


def select_reference_camera(
    inconsistency: dict[str, Any], cameras: Sequence[int]
) -> tuple[int, dict[int, float], dict[int, int]]:
    """Pick the camera the other views are aligned to.

    Side cameras usually overlap only with the centre camera, so the camera
    with the most shared anchors is preferred; the mean inconsistency over its
    neighbours breaks ties.
    """
    disparities: dict[int, list[float]] = {camera: [] for camera in cameras}
    counts: dict[int, int] = {camera: 0 for camera in cameras}
    for row in inconsistency["pairs"].values():
        if row.get("error") is None:
            continue
        for camera in row["cameras"]:
            disparities[camera].append(float(row["error"]))
            counts[camera] += int(row.get("count", 0))
    means = {
        camera: float(np.mean(values)) if values else math.inf
        for camera, values in disparities.items()
    }
    reference = min(cameras, key=lambda camera: (-counts[camera], means[camera], camera))
    return reference, means, counts


def interpolate_residuals(
    width: int,
    height: int,
    u: np.ndarray,
    v: np.ndarray,
    values: np.ndarray,
    sigma: float = 15.0,
    min_points: int = MIN_PAIR_ANCHORS,
) -> np.ndarray:
    """Dense residual field: linear interpolation inside the anchor hull, zero outside."""
    points = np.column_stack([u, v]).astype(np.float32)
    if len(points) < min_points:
        return np.zeros((height, width), dtype=np.float32)
    grid_x, grid_y = np.meshgrid(np.arange(width), np.arange(height))
    query = np.column_stack([grid_x.ravel(), grid_y.ravel()]).astype(np.float32)
    field = griddata(points, values.astype(np.float32), query, method="linear", fill_value=0.0)
    field = field.reshape(height, width).astype(np.float32)
    return cv2.GaussianBlur(field, (0, 0), sigmaX=sigma)


def correct_views(
    clear: Images,
    edited: Images,
    projections: Projections,
    anchor_mask: np.ndarray,
    trigger: float = DEFAULT_TRIGGER,
    min_pair_anchors: int = MIN_PAIR_ANCHORS,
    sigma: float = 15.0,
    shuffle_seed: Optional[int] = None,
) -> tuple[Images, dict[str, Any]]:
    """Correct one synchronized group of edited views.

    Args:
        clear: clear-weather views.
        edited: independently edited views of the same timestamp.
        projections: projection of one LiDAR sweep into every camera.
        anchor_mask: LiDAR returns allowed to drive the correction.
        trigger: inconsistency (in luminance levels) below which the group is
            returned unchanged.
        shuffle_seed: if set, the anchor pairing between the reference and
            the target camera is randomly permuted. Used as a control that
            keeps anchor locations but breaks the 3D correspondence.

    Returns:
        The corrected views and a report of the applied operations.
    """
    cameras = _cameras(clear)
    before = pairwise_inconsistency(clear, edited, projections, anchor_mask)
    if not before["available"] or before["error"] <= trigger:
        return {camera: image.copy() for camera, image in edited.items()}, {
            "status": "unchanged",
            "before": before,
        }

    normalized, magnitude = normalize_edit_magnitude(clear, edited)
    reference, disparity, counts = select_reference_camera(before, cameras)
    edits = luminance_edits(clear, normalized)
    ref = projections[reference]
    corrected = {camera: image.copy() for camera, image in normalized.items()}
    applied: list[dict[str, Any]] = []

    for camera in cameras:
        if camera == reference:
            continue
        proj = projections[camera]
        shared = np.flatnonzero(anchor_mask & ref.visible & proj.visible)
        if len(shared) < min_pair_anchors:
            continue
        ref_indices = shared
        if shuffle_seed is not None:
            ref_indices = np.random.default_rng(shuffle_seed + camera).permutation(shared)
        residual = (
            edits[reference][ref.v[ref_indices], ref.u[ref_indices]]
            - edits[camera][proj.v[shared], proj.u[shared]]
        )
        height, width = clear[camera].shape[:2]
        field = interpolate_residuals(
            width, height, proj.u[shared], proj.v[shared], residual,
            sigma=sigma, min_points=min_pair_anchors,
        )
        ycc = cv2.cvtColor(normalized[camera], cv2.COLOR_BGR2YCrCb).astype(np.float32)
        ycc[..., 0] = np.clip(ycc[..., 0] + field, 0, 255)
        corrected[camera] = cv2.cvtColor(ycc.astype(np.uint8), cv2.COLOR_YCrCb2BGR)
        applied.append(
            {
                "camera": camera,
                "anchors": int(len(shared)),
                "mean_abs_field": float(np.mean(np.abs(field))),
            }
        )

    after = pairwise_inconsistency(clear, corrected, projections, anchor_mask)
    return corrected, {
        "status": "applied" if applied else "no_pair_with_enough_anchors",
        "before": before,
        "after": after,
        "magnitude_normalization": magnitude,
        "reference_camera": reference,
        "camera_mean_disparity": disparity,
        "camera_anchor_counts": counts,
        "corrections": applied,
    }


# ---------------------------------------------------------------------------
# CIELAB consensus correction
# ---------------------------------------------------------------------------

def lab_edit_vectors(
    clear: Images, edited: Images, projections: Projections
) -> dict[int, np.ndarray]:
    """CIELAB edit vector of every LiDAR return in every camera (NaN if not visible)."""
    vectors = {}
    for camera in _cameras(clear):
        clear_lab = cv2.cvtColor(clear[camera], cv2.COLOR_BGR2LAB).astype(np.float32)
        edited_lab = cv2.cvtColor(edited[camera], cv2.COLOR_BGR2LAB).astype(np.float32)
        proj = projections[camera]
        visible = proj.visible
        values = np.full((len(proj.u), 3), np.nan, dtype=np.float32)
        values[visible] = edited_lab[proj.v[visible], proj.u[visible]]
        values[visible] -= clear_lab[proj.v[visible], proj.u[visible]]
        vectors[camera] = values
    return vectors


def _consensus(vectors: dict[int, np.ndarray]) -> np.ndarray:
    stack = np.stack([vectors[camera] for camera in sorted(vectors)], axis=1)
    with warnings.catch_warnings():
        # Anchors seen by no camera give an all-NaN slice.
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmedian(stack, axis=1)


def binned_residual_field(
    height: int,
    width: int,
    u: np.ndarray,
    v: np.ndarray,
    residual: np.ndarray,
    cell: int = 8,
    sigma: float = 2.0,
    limit: float = 20.0,
) -> np.ndarray:
    """Average residuals on a coarse grid, fill empty cells from the nearest
    occupied cell, smooth, clip and upsample to image resolution."""
    grid_h = (height + cell - 1) // cell
    grid_w = (width + cell - 1) // cell
    channels = residual.shape[1]
    grid_sum = np.zeros((grid_h, grid_w, channels), dtype=np.float32)
    grid_weight = np.zeros((grid_h, grid_w), dtype=np.float32)
    gx = np.clip(u // cell, 0, grid_w - 1)
    gy = np.clip(v // cell, 0, grid_h - 1)
    np.add.at(grid_sum, (gy, gx), residual)
    np.add.at(grid_weight, (gy, gx), 1.0)
    occupied = grid_weight > 0
    if not occupied.any():
        return np.zeros((height, width, channels), dtype=np.float32)
    grid = np.zeros_like(grid_sum)
    grid[occupied] = grid_sum[occupied] / grid_weight[occupied, None]
    _, nearest = distance_transform_edt(~occupied, return_indices=True)
    grid[~occupied] = grid[nearest[0][~occupied], nearest[1][~occupied]]
    for channel in range(channels):
        grid[..., channel] = cv2.GaussianBlur(grid[..., channel], (0, 0), sigmaX=sigma, sigmaY=sigma)
    grid = np.clip(grid, -limit, limit)
    return cv2.resize(grid, (width, height), interpolation=cv2.INTER_LINEAR)


def global_affine_align(
    clear: Images,
    edited: Images,
    projections: Projections,
    anchor_mask: np.ndarray,
    scale_range: tuple[float, float] = (0.8, 1.2),
) -> Images:
    """Match each view's edit-vector median and spread to the anchor consensus."""

    def spread(values: np.ndarray) -> np.ndarray:
        center = np.median(values, axis=0)
        mad = np.median(np.abs(values - center), axis=0)
        return np.maximum(1.4826 * mad, 1.0)

    vectors = lab_edit_vectors(clear, edited, projections)
    consensus = _consensus(vectors)
    aligned: Images = {}
    for camera in _cameras(clear):
        valid = (
            anchor_mask
            & projections[camera].visible
            & np.isfinite(vectors[camera]).all(axis=1)
            & np.isfinite(consensus).all(axis=1)
        )
        if not valid.any():
            aligned[camera] = edited[camera].copy()
            continue
        source, target = vectors[camera][valid], consensus[valid]
        source_center = np.median(source, axis=0)
        target_center = np.median(target, axis=0)
        scale = np.clip(spread(target) / spread(source), *scale_range)
        clear_lab = cv2.cvtColor(clear[camera], cv2.COLOR_BGR2LAB).astype(np.float32)
        edited_lab = cv2.cvtColor(edited[camera], cv2.COLOR_BGR2LAB).astype(np.float32)
        edit = target_center + scale * (edited_lab - clear_lab - source_center)
        output = np.clip(clear_lab + edit, 0.0, 255.0).astype(np.uint8)
        aligned[camera] = cv2.cvtColor(output, cv2.COLOR_LAB2BGR)
    return aligned


def correct_views_consensus(
    clear: Images,
    edited: Images,
    projections: Projections,
    anchor_mask: np.ndarray,
    global_align: bool = False,
    cell: int = 8,
    sigma: float = 2.0,
    limit: float = 20.0,
) -> Images:
    """Pull every view towards the per-anchor median CIELAB edit.

    ``anchor_mask`` should contain returns visible in at least two cameras.
    With ``global_align`` the views are first aligned by
    :func:`global_affine_align`.
    """
    if global_align:
        edited = global_affine_align(clear, edited, projections, anchor_mask)
    vectors = lab_edit_vectors(clear, edited, projections)
    consensus = _consensus(vectors)
    corrected: Images = {}
    for camera in _cameras(clear):
        proj = projections[camera]
        anchors = anchor_mask & proj.visible & np.isfinite(consensus).all(axis=1)
        residual = consensus[anchors] - vectors[camera][anchors]
        height, width = clear[camera].shape[:2]
        field = binned_residual_field(
            height, width, proj.u[anchors], proj.v[anchors], residual,
            cell=cell, sigma=sigma, limit=limit,
        )
        edited_lab = cv2.cvtColor(edited[camera], cv2.COLOR_BGR2LAB).astype(np.float32)
        output = np.clip(edited_lab + field, 0.0, 255.0).astype(np.uint8)
        corrected[camera] = cv2.cvtColor(output, cv2.COLOR_LAB2BGR)
    return corrected
