"""Camera response driven by the shared weather field.

The weather density along each LiDAR beam is turned into an optical response
``1 - exp(-beta * r * W)``, splatted onto a coarse image grid, densified and
used to modulate the corrected weather edit and blend in airlight. Because the
density comes from the same :class:`~laws.lidar_weather.SharedWeatherField4D`
instance as the LiDAR degradation, both sensors respond to the same weather
state at the same 3D locations.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from .geometry import project_points
from .lidar_weather import LidarWeatherConfig, SharedWeatherField4D

AIRLIGHT_BGR = {
    "rain": np.array([188, 194, 198], np.float32),
    "snow": np.array([240, 240, 238], np.float32),
    "fog": np.array([225, 225, 220], np.float32),
}


def weather_response_map(
    xyz: np.ndarray,
    intrinsic: np.ndarray,
    ego_to_camera: np.ndarray,
    height: int,
    width: int,
    field: SharedWeatherField4D,
    config: LidarWeatherConfig,
    frame_time: float,
    cell: int = 8,
    sigma: float = 2.0,
) -> np.ndarray:
    """Dense per-pixel weather response in [0, 1) for one camera."""
    proj = project_points(xyz, intrinsic, ego_to_camera, width, height, z_tolerance=None)
    valid = proj.visible
    ranges = np.linalg.norm(xyz, axis=1)
    density = field.density(xyz * 0.5, float(frame_time))
    response = 1.0 - np.exp(-config.beta_m_inv * ranges * density)

    grid_h = (height + cell - 1) // cell
    grid_w = (width + cell - 1) // cell
    grid_sum = np.zeros((grid_h, grid_w), np.float32)
    grid_weight = np.zeros((grid_h, grid_w), np.float32)
    gx, gy = proj.u[valid] // cell, proj.v[valid] // cell
    np.add.at(grid_sum, (gy, gx), response[valid].astype(np.float32))
    np.add.at(grid_weight, (gy, gx), 1.0)
    occupied = grid_weight > 0
    grid = np.zeros_like(grid_sum)
    if occupied.any():
        grid[occupied] = grid_sum[occupied] / grid_weight[occupied]
        _, nearest = distance_transform_edt(~occupied, return_indices=True)
        grid[~occupied] = grid[nearest[0][~occupied], nearest[1][~occupied]]
    grid = cv2.GaussianBlur(grid, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return cv2.resize(grid, (width, height), interpolation=cv2.INTER_LINEAR)


def apply_camera_weather(
    clear: np.ndarray,
    edited: np.ndarray,
    response: np.ndarray,
    weather: str,
    edit_gain: tuple[float, float] = (0.70, 0.60),
    airlight_gain: float = 0.08,
    airlight_max: float = 0.12,
) -> np.ndarray:
    """Modulate the edit by the response map and add airlight.

    The edit ``edited - clear`` is scaled by ``a + b * s`` where ``s`` is the
    response normalised by its 95th percentile, and airlight is blended with
    weight ``min(airlight_gain * response, airlight_max)``.
    """
    clear = clear.astype(np.float32)
    edited = edited.astype(np.float32)
    scale = response / max(float(np.quantile(response, 0.95)), 1e-6)
    scale = np.clip(scale, 0.0, 1.5)
    base, gain = edit_gain
    modulated = clear + (edited - clear) * (base + gain * scale[..., None])
    alpha = np.clip(airlight_gain * response, 0.0, airlight_max)[..., None]
    output = modulated * (1.0 - alpha) + AIRLIGHT_BGR[weather] * alpha
    return np.clip(output, 0, 255).astype(np.uint8)
