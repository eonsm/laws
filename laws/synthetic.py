"""Small synthetic driving scene for the quick start and the tests.

Three overlapping front cameras look at a sloped road with walls on both sides
and a box-shaped obstacle. The "edited" views imitate an independent per-view
image editor: every camera receives a different global gain and offset plus a
smooth spatial bias, so the same 3D point is edited differently in each view.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

WEATHER_EDITS = {
    # weather: (gain, offset) shared by all cameras before per-camera drift
    "rain": (0.80, -10.0),
    "snow": (0.95, 40.0),
    "fog": (0.70, 50.0),
}
CAMERA_YAWS = (0.0, 0.5, -0.5)


def _write_calibration(root: Path, width: int, height: int) -> None:
    focal = 0.61 * width
    for camera, yaw in enumerate(CAMERA_YAWS):
        np.savetxt(root / "intrinsics" / f"{camera}.txt",
                   [focal, focal, width / 2, height / 2, 0, 0, 0, 0, 0])
        pose = np.eye(4)
        pose[:3, :3] = [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]
        pose[:3, 3] = [1.5, 0.0, 1.8]
        np.savetxt(root / "extrinsics" / f"{camera}.txt", pose)


def _sweep(rng: np.random.Generator) -> np.ndarray:
    n_ground, n_wall, n_box = 30000, 20000, 4000
    x = rng.uniform(2, 60, n_ground)
    ground = np.column_stack([x, rng.uniform(-40, 40, n_ground), 0.02 * x - 0.3])
    wall = np.column_stack([
        rng.uniform(15, 50, n_wall), rng.choice([-12.0, 12.0], n_wall), rng.uniform(0.0, 6.0, n_wall)
    ])
    box = np.column_stack([
        rng.uniform(10, 14, n_box), rng.uniform(-1, 1, n_box), rng.uniform(0.0, 1.6, n_box)
    ])
    points = np.vstack([ground, wall, box])
    sweep = np.zeros((len(points), 14), np.float32)
    sweep[:, 3:6] = points
    sweep[:n_ground, 10] = 1.0
    sweep[:, 11] = rng.uniform(0.05, 1.0, len(points))
    return sweep


def make_scene(
    root: str | Path,
    frames: int = 3,
    width: int = 360,
    height: int = 240,
    weathers=tuple(WEATHER_EDITS),
    seed: int = 0,
) -> Path:
    """Write a processed scene with clear views and per-weather edited views."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    for name in ("intrinsics", "extrinsics", "lidar", "images"):
        (root / name).mkdir(parents=True, exist_ok=True)
    for weather in weathers:
        (root / "edits" / weather).mkdir(parents=True, exist_ok=True)
    _write_calibration(root, width, height)

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    for t in range(frames):
        _sweep(rng).tofile(root / "lidar" / f"{t:03d}.bin")
        for camera in range(len(CAMERA_YAWS)):
            clear = rng.uniform(0, 255, (height, width, 3)).astype(np.float32)
            clear = cv2.normalize(cv2.GaussianBlur(clear, (0, 0), 6), None, 30, 220, cv2.NORM_MINMAX)
            cv2.imwrite(str(root / "images" / f"{t:03d}_{camera}.jpg"), clear.astype(np.uint8))
            drift = (-1.0, 0.0, 1.0)[camera]
            bias = 12.0 * np.sin(2.0 * np.pi * xx / width + camera)
            for weather in weathers:
                gain, offset = WEATHER_EDITS[weather]
                edited = clear * (gain + 0.08 * drift) + offset + 25.0 * drift + bias[..., None]
                edited = np.clip(edited + rng.normal(0, 2, edited.shape), 0, 255).astype(np.uint8)
                cv2.imwrite(str(root / "edits" / weather / f"{t:03d}_{camera}.png"), edited)
    return root
