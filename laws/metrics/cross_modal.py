"""Camera-LiDAR weather-response correlation.

For every clean LiDAR return visible in a camera, a camera response (local
luminance change and contrast loss) and a LiDAR response (intensity
attenuation and early-range shift of the angularly matched beam; a dropped
beam counts as full response) are computed. Frame-CM-rho is the Spearman
correlation of the two responses within one frame; frame values are combined
with a Fisher-z mean.
"""

from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from ..geometry import project_points

MAX_ANCHORS = 20_000
ANGULAR_MATCH = 0.0025


def local_contrast(gray: np.ndarray, sigma: float = 3.0) -> np.ndarray:
    gray = gray.astype(np.float32)
    mean = cv2.GaussianBlur(gray, (0, 0), sigma)
    square_mean = cv2.GaussianBlur(gray * gray, (0, 0), sigma)
    return np.sqrt(np.maximum(square_mean - mean * mean, 0.0))


def camera_response(
    xyz: np.ndarray,
    views: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Mean camera response of every point over the cameras that see it.

    ``views`` yields ``(clear_gray, weather_gray, intrinsic, ego_to_camera)``.
    Points seen by no camera get NaN.
    """
    total = np.zeros(len(xyz), np.float32)
    count = np.zeros(len(xyz), np.int16)
    for clear, weather, intrinsic, ego_to_camera in views:
        height, width = clear.shape
        proj = project_points(xyz, intrinsic, ego_to_camera, width, height)
        vis = proj.visible
        u, v = proj.u[vis], proj.v[vis]
        clear_contrast = local_contrast(clear)
        weather_contrast = local_contrast(weather)
        luminance = np.abs(weather[v, u].astype(np.float32) - clear[v, u].astype(np.float32)) / 64.0
        contrast = np.maximum(0.0, clear_contrast[v, u] - weather_contrast[v, u])
        contrast /= clear_contrast[v, u] + 8.0
        total[vis] += np.clip(0.65 * luminance + 0.35 * contrast, 0.0, 1.0)
        count[vis] += 1
    response = np.full(len(xyz), np.nan, np.float32)
    seen = count > 0
    response[seen] = total[seen] / count[seen]
    return response


def lidar_response(clear: np.ndarray, degraded: np.ndarray) -> np.ndarray:
    """Per-beam LiDAR response of a degraded sweep relative to the clean sweep.

    Both sweeps are N x 4 ``x, y, z, intensity`` (intensity in [0, 255]).
    """
    clear_range = np.linalg.norm(clear[:, :3], axis=1)
    degraded_range = np.linalg.norm(degraded[:, :3], axis=1)
    clear_dir = clear[:, :3] / np.maximum(clear_range[:, None], 1e-6)
    degraded_dir = degraded[:, :3] / np.maximum(degraded_range[:, None], 1e-6)
    distance, index = cKDTree(degraded_dir).query(
        clear_dir, k=1, distance_upper_bound=ANGULAR_MATCH, workers=-1
    )
    matched = np.isfinite(distance) & (index < len(degraded))
    response = np.ones(len(clear), np.float32)
    if matched.any():
        target = index[matched]
        clear_intensity = np.clip(clear[matched, 3] / 255.0, 0.0, 1.0)
        degraded_intensity = np.clip(degraded[target, 3] / 255.0, 0.0, 1.0)
        attenuation = np.maximum(0.0, 1.0 - degraded_intensity / np.maximum(clear_intensity, 0.02))
        early = np.maximum(0.0, 1.0 - degraded_range[target] / np.maximum(clear_range[matched], 1e-3))
        response[matched] = np.clip(0.70 * attenuation + 0.30 * early, 0.0, 1.0)
    return response


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    valid = np.isfinite(a) & np.isfinite(b)
    if valid.sum() < 3 or np.std(a[valid]) == 0 or np.std(b[valid]) == 0:
        return float("nan")
    return float(spearmanr(a[valid], b[valid])[0])


def fisher_mean(values: Iterable[float]) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    if not len(array):
        return float("nan")
    return float(np.tanh(np.mean(np.arctanh(np.clip(array, -0.999999, 0.999999)))))


def frame_cm_rho(
    camera: np.ndarray,
    lidar: np.ndarray,
    rng: np.random.Generator,
    max_anchors: int = MAX_ANCHORS,
) -> dict:
    """Spearman correlation of camera and LiDAR responses within one frame."""
    indices = np.flatnonzero(np.isfinite(camera) & np.isfinite(lidar))
    if len(indices) > max_anchors:
        indices = rng.choice(indices, max_anchors, replace=False)
    if len(indices) < 3:
        raise RuntimeError(f"only {len(indices)} valid anchors in frame")
    return {
        "anchors": int(len(indices)),
        "Frame-CM-rho": spearman(camera[indices], lidar[indices]),
        "camera_strength_mean": float(camera[indices].mean()),
        "lidar_strength_mean": float(lidar[indices].mean()),
    }
