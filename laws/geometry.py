"""LiDAR-to-camera projection with a sparse depth test."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Projection:
    """Per-point image coordinates and visibility for one camera.

    ``u`` and ``v`` are rounded pixel coordinates; they are only meaningful
    where ``visible`` is true.
    """

    u: np.ndarray
    v: np.ndarray
    depth: np.ndarray
    visible: np.ndarray


def project_points(
    xyz: np.ndarray,
    intrinsic: np.ndarray,
    sensor_to_camera: np.ndarray,
    width: int,
    height: int,
    min_depth: float = 0.5,
    z_tolerance: float | None = 0.30,
) -> Projection:
    """Project 3D points into a pinhole camera.

    A point is visible when it has depth above ``min_depth``, lands inside the
    image, and lies within ``z_tolerance`` metres of the nearest LiDAR return
    projected to the same pixel. Pass ``z_tolerance=None`` to skip the depth
    test.
    """
    xyz = np.asarray(xyz)
    homogeneous = np.column_stack([xyz, np.ones(len(xyz), dtype=xyz.dtype)])
    camera_xyz = (sensor_to_camera @ homogeneous.T).T[:, :3]
    depth = camera_xyz[:, 2]
    in_front = np.isfinite(camera_xyz).all(axis=1) & (depth > min_depth)
    safe_depth = np.where(in_front, depth, 1.0)
    u_float = intrinsic[0, 0] * camera_xyz[:, 0] / safe_depth + intrinsic[0, 2]
    v_float = intrinsic[1, 1] * camera_xyz[:, 1] / safe_depth + intrinsic[1, 2]
    u_float = np.where(in_front & np.isfinite(u_float), u_float, -1.0)
    v_float = np.where(in_front & np.isfinite(v_float), v_float, -1.0)
    u = np.rint(u_float).astype(np.int32)
    v = np.rint(v_float).astype(np.int32)
    valid = in_front & (u >= 0) & (u < width) & (v >= 0) & (v < height)

    if z_tolerance is None:
        return Projection(u=u, v=v, depth=depth, visible=valid)

    visible = np.zeros(len(xyz), dtype=bool)
    if valid.any():
        linear = v[valid] * width + u[valid]
        nearest = np.full(height * width, np.inf, dtype=np.float64)
        np.minimum.at(nearest, linear, depth[valid])
        visible[np.flatnonzero(valid)] = depth[valid] <= nearest[linear] + z_tolerance
    return Projection(u=u, v=v, depth=depth, visible=visible)


def split_anchors(
    indices: np.ndarray, salt: int
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic, disjoint correction / evaluation split of LiDAR anchors.

    ``indices`` are stable per-return identifiers (for example the row index in
    the original sweep) and ``salt`` varies per frame.
    """
    indices = np.asarray(indices, dtype=np.uint64)
    hashed = indices * np.uint64(2654435761) + np.uint64(salt) * np.uint64(1013904223)
    correction = (hashed & np.uint64(1)) == 0
    return correction, ~correction


def thin_anchors(mask: np.ndarray, keep_fraction: float, salt: int) -> np.ndarray:
    """Keep a deterministic ``keep_fraction`` of the anchors in ``mask``."""
    if not 0.0 <= keep_fraction <= 1.0:
        raise ValueError("keep_fraction must be in [0, 1]")
    if keep_fraction == 0.0:
        return np.zeros_like(mask)
    if keep_fraction == 1.0:
        return mask.copy()
    indices = np.arange(len(mask), dtype=np.uint64)
    hashed = indices * np.uint64(11400714819323198485) + np.uint64(salt)
    uniform = hashed.astype(np.float64) / float(np.iinfo(np.uint64).max)
    return mask & (uniform < keep_fraction)
