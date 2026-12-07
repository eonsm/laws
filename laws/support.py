"""Scene support for weather particles built from LiDAR returns.

Ground returns form a height grid used for ground contact; non-ground returns
form a set of occupied voxels in which no particle may be spawned. Snow that
reaches the ground can be turned into flat deposit Gaussians oriented along
the local ground normal.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from .io import lidar_path, read_lidar_bin

DEFAULT_GROUND_Z = -2.0


def accumulate_lidar(
    scene_dir: str | Path, timesteps: Iterable[int], max_range: float = 80.0
) -> tuple[np.ndarray, np.ndarray]:
    """Collect ground and non-ground returns from several sweeps.

    Returns two N x 3 arrays taken from columns 3-5 of the processed sweeps.
    """
    ground, non_ground = [], []
    for t in timesteps:
        path = lidar_path(scene_dir, t)
        if not path.exists():
            continue
        data = read_lidar_bin(path)
        if len(data) == 0:
            continue
        xyz = data[:, 3:6]
        is_ground = data[:, 10]
        keep = np.linalg.norm(xyz, axis=1) < max_range
        xyz, is_ground = xyz[keep], is_ground[keep]
        if len(xyz) == 0:
            continue
        ground.append(xyz[is_ground > 0.5])
        non_ground.append(xyz[is_ground <= 0.5])
    empty = np.zeros((0, 3), np.float32)
    return (
        np.concatenate(ground, axis=0) if ground else empty,
        np.concatenate(non_ground, axis=0) if non_ground else empty,
    )


class GroundHeightField:
    """Ground height on a regular XY grid.

    Each cell keeps the highest ground return; empty cells take the value of
    the nearest filled cell.
    """

    def __init__(self, ground_pts: np.ndarray, cell_size: float = 1.0):
        self._empty = len(ground_pts) < 10
        if self._empty:
            return
        self._cell_size = cell_size
        xs, ys, zs = ground_pts[:, 0], ground_pts[:, 1], ground_pts[:, 2]
        self._x_min = float(xs.min())
        self._y_min = float(ys.min())
        self._nx = int((xs.max() - xs.min()) / cell_size) + 1
        self._ny = int((ys.max() - ys.min()) / cell_size) + 1

        grid = np.full((self._nx, self._ny), np.nan, dtype=np.float32)
        ix = np.clip(((xs - self._x_min) / cell_size).astype(int), 0, self._nx - 1)
        iy = np.clip(((ys - self._y_min) / cell_size).astype(int), 0, self._ny - 1)
        np.fmax.at(grid, (ix, iy), zs)

        filled = ~np.isnan(grid)
        _, nearest = distance_transform_edt(~filled, return_indices=True)
        grid[~filled] = grid[nearest[0][~filled], nearest[1][~filled]]
        self._grid = grid

    def is_valid(self) -> bool:
        return not self._empty

    def query_z(self, positions: torch.Tensor) -> torch.Tensor:
        """Ground height below each (N, 3) position, on the input device."""
        if self._empty:
            return torch.full((len(positions),), DEFAULT_GROUND_Z, device=positions.device)
        xy = positions[:, :2].detach().cpu().numpy()
        ix = np.clip(((xy[:, 0] - self._x_min) / self._cell_size).astype(int), 0, self._nx - 1)
        iy = np.clip(((xy[:, 1] - self._y_min) / self._cell_size).astype(int), 0, self._ny - 1)
        return torch.from_numpy(self._grid[ix, iy]).to(positions.device)


class OccupiedVoxelSet:
    """Voxels of edge ``voxel_size`` that contain at least one non-ground return."""

    def __init__(self, non_ground_pts: np.ndarray, voxel_size: float = 0.4):
        self._empty = len(non_ground_pts) < 10
        self._voxel_size = voxel_size
        if self._empty:
            return
        self._origin = non_ground_pts.min(axis=0)
        self._occupied = set(map(tuple, self._index(non_ground_pts).tolist()))

    def _index(self, xyz: np.ndarray) -> np.ndarray:
        return ((xyz - self._origin) / self._voxel_size).astype(int)

    def is_valid(self) -> bool:
        return not self._empty

    def free_mask(self, positions: torch.Tensor) -> torch.Tensor:
        """True for (N, 3) positions that are not inside an occupied voxel."""
        if self._empty:
            return torch.ones(len(positions), dtype=torch.bool, device=positions.device)
        keys = self._index(positions.detach().cpu().numpy()).tolist()
        free = np.fromiter((tuple(k) not in self._occupied for k in keys), dtype=bool, count=len(keys))
        return torch.from_numpy(free).to(positions.device)


class SnowDepositionLayer:
    """Flat Gaussians left where snow particles reach the ground."""

    def __init__(
        self,
        ground_pts: np.ndarray,
        max_deposits: int = 8000,
        min_spacing: float = 0.15,
        normal_radius: float = 1.0,
        opacity: float = 0.6,
        radius: float = 0.04,
        thickness: float = 0.005,
        brightness: float = 0.96,
    ):
        self._ground = ground_pts
        self.max_deposits = max_deposits
        self.min_spacing = min_spacing
        self.normal_radius = normal_radius
        self.opacity = opacity
        self.radius = radius
        self.thickness = thickness
        self.brightness = brightness
        self._positions: list[np.ndarray] = []
        self._normals: list[np.ndarray] = []
        self._xy = np.zeros((0, 2), dtype=np.float32)

    def count(self) -> int:
        return len(self._positions)

    def try_deposit(self, positions: torch.Tensor, indices: torch.Tensor) -> None:
        """Add deposits for ``positions[indices]``, keeping a minimum spacing."""
        if len(indices) == 0:
            return
        for pos in positions[indices].detach().cpu().numpy():
            if self.count() >= self.max_deposits:
                break
            if len(self._xy) and np.linalg.norm(self._xy - pos[:2], axis=1).min() < self.min_spacing:
                continue
            self._positions.append(pos.copy())
            self._normals.append(self._ground_normal(pos[:2]))
            self._xy = np.vstack([self._xy, pos[:2]]) if len(self._xy) else pos[:2].reshape(1, 2)

    def _ground_normal(self, xy: np.ndarray) -> np.ndarray:
        up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        if len(self._ground) < 3:
            return up
        nearby = self._ground[np.linalg.norm(self._ground[:, :2] - xy, axis=1) < self.normal_radius]
        if len(nearby) < 3:
            return up
        _, _, vt = np.linalg.svd(nearby - nearby.mean(axis=0), full_matrices=False)
        normal = vt[-1]
        if normal[2] < 0:
            normal = -normal
        return normal.astype(np.float32)

    def to_gaussians(self, device: str | torch.device = "cuda") -> Optional[dict]:
        """Deposits as a Gaussian parameter dict, or ``None`` if there are none."""
        n = self.count()
        if n == 0:
            return None
        means = torch.from_numpy(np.stack(self._positions).astype(np.float32)).to(device)
        return dict(
            _means=means,
            _rgbs=torch.full((n, 3), self.brightness, device=device),
            _opacities=torch.full((n, 1), self.opacity, device=device),
            _scales=torch.tensor([[self.radius, self.radius, self.thickness]] * n, device=device),
            _quats=_z_to_normal_quaternions(self._normals, device),
        )


def _z_to_normal_quaternions(normals: list[np.ndarray], device) -> torch.Tensor:
    """wxyz quaternions rotating the z axis onto each normal."""
    z = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    quats = []
    for n in normals:
        n = n / (np.linalg.norm(n) + 1e-8)
        axis = np.cross(z, n)
        axis_norm = np.linalg.norm(axis)
        dot = float(np.dot(z, n))
        if axis_norm < 1e-6:
            quats.append([1.0, 0.0, 0.0, 0.0] if dot > 0 else [0.0, 1.0, 0.0, 0.0])
            continue
        half = math.acos(max(-1.0, min(1.0, dot))) / 2
        axis = axis / axis_norm
        s = math.sin(half)
        quats.append([math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s])
    return torch.tensor(quats, dtype=torch.float32, device=device)


class LidarSupport:
    """Ground grid, occupied voxels and (for snow) a deposition layer."""

    def __init__(
        self,
        scene_dir: str | Path,
        timesteps: Iterable[int] = (0,),
        snow: bool = False,
        ground_cell: float = 0.8,
        voxel_size: float = 0.4,
        max_range: float = 80.0,
    ):
        ground, non_ground = accumulate_lidar(scene_dir, timesteps, max_range=max_range)
        self.num_ground = len(ground)
        self.num_non_ground = len(non_ground)
        self.ground = GroundHeightField(ground, cell_size=ground_cell)
        self.occupied = OccupiedVoxelSet(non_ground, voxel_size=voxel_size)
        self.deposition = SnowDepositionLayer(ground) if snow else None

    def __repr__(self) -> str:
        return (
            f"LidarSupport(ground={self.num_ground}, non_ground={self.num_non_ground}, "
            f"ground_valid={self.ground.is_valid()}, occupied_valid={self.occupied.is_valid()})"
        )
