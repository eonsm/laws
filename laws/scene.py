"""Per-frame LiDAR anchors for a processed multi-camera scene."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .geometry import Projection, project_points, split_anchors
from .io import lidar_path, load_calibrations, read_lidar_bin, top_lidar_mask


@dataclass
class FrameAnchors:
    xyz: np.ndarray
    projections: dict[int, Projection]
    shared: np.ndarray
    correction: np.ndarray
    evaluation: np.ndarray

    def counts(self) -> dict[str, int]:
        return {
            "shared": int(self.shared.sum()),
            "correction": int(self.correction.sum()),
            "evaluation": int(self.evaluation.sum()),
        }


class SceneAnchors:
    """Projects the top-LiDAR sweep of each timestep into every camera.

    Returns visible in at least two cameras are split deterministically into
    disjoint correction and evaluation anchors.
    """

    def __init__(
        self,
        scene_dir: str | Path,
        cameras: Sequence[int],
        width: int,
        height: int,
        seed: int,
        min_range: float = 1.5,
        max_range: float = 80.0,
        z_tolerance: float = 0.30,
    ):
        self.scene_dir = Path(scene_dir)
        self.cameras = list(cameras)
        self.calibrations = load_calibrations(scene_dir, self.cameras)
        self.width, self.height = width, height
        self.seed = seed
        self.min_range, self.max_range = min_range, max_range
        self.z_tolerance = z_tolerance
        self._cache: dict[int, FrameAnchors] = {}

    def top_lidar(self, timestep: int) -> tuple[np.ndarray, np.ndarray]:
        """Points and their row indices in the original sweep."""
        sweep = read_lidar_bin(lidar_path(self.scene_dir, timestep))
        keep = top_lidar_mask(sweep, self.min_range, self.max_range)
        return sweep[keep, 3:6], np.flatnonzero(keep)

    def __call__(self, timestep: int) -> FrameAnchors:
        if timestep in self._cache:
            return self._cache[timestep]
        xyz, rows = self.top_lidar(timestep)
        projections = {
            camera: project_points(
                xyz, intrinsic, ego_to_camera, self.width, self.height,
                z_tolerance=self.z_tolerance,
            )
            for camera, (intrinsic, ego_to_camera) in self.calibrations.items()
        }
        shared = np.stack([p.visible for p in projections.values()]).sum(axis=0) >= 2
        correction, _ = split_anchors(rows, timestep + self.seed)
        frame = FrameAnchors(
            xyz=xyz,
            projections=projections,
            shared=shared,
            correction=shared & correction,
            evaluation=shared & ~correction,
        )
        self._cache[timestep] = frame
        return frame
