"""Readers for processed driving scenes and nuScenes samples.

Processed scenes follow the DriveStudio layout::

    <scene>/images/{t:03d}_{cam}.jpg
    <scene>/intrinsics/{cam}.txt      fx fy cx cy ...
    <scene>/extrinsics/{cam}.txt      4x4 camera-to-ego (OpenCV camera axes)
    <scene>/lidar/{t:03d}.bin         float32, 14 columns per return

LiDAR columns: 0-2 ray origin, 3-5 point (ego frame), 6-9 scene flow and flow
class, 10 ground flag, 11 intensity in [0, 1], 12 elongation, 13 laser id
(0 = top LiDAR).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

LIDAR_COLUMNS = 14
TOP_LIDAR_ID = 0

# OpenCV camera axes (x right, y down, z forward) to Waymo axes
# (x forward, y left, z up).
OPENCV_TO_WAYMO = np.array(
    [[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]],
    dtype=np.float64,
)

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


# ---------------------------------------------------------------------------
# Processed scenes
# ---------------------------------------------------------------------------

def read_lidar_bin(path: str | Path) -> np.ndarray:
    """Read an N x 14 LiDAR sweep. Returns an empty array for invalid files."""
    try:
        data = np.fromfile(path, dtype=np.float32)
    except OSError:
        return np.zeros((0, LIDAR_COLUMNS), dtype=np.float32)
    if data.size == 0 or data.size % LIDAR_COLUMNS:
        return np.zeros((0, LIDAR_COLUMNS), dtype=np.float32)
    return data.reshape(-1, LIDAR_COLUMNS)


def lidar_path(scene_dir: str | Path, timestep: int) -> Path:
    return Path(scene_dir) / "lidar" / f"{int(timestep):03d}.bin"


def top_lidar_mask(
    sweep: np.ndarray, min_range: float, max_range: float
) -> np.ndarray:
    """Top-LiDAR returns with finite coordinates inside a range window."""
    xyz = sweep[:, 3:6]
    ranges = np.linalg.norm(xyz, axis=1)
    return (
        (sweep[:, 13] == TOP_LIDAR_ID)
        & (ranges >= min_range)
        & (ranges <= max_range)
        & np.isfinite(xyz).all(axis=1)
    )


def read_top_lidar_xyzi(
    path: str | Path, min_range: float = 0.8, max_range: float = 120.0
) -> np.ndarray:
    """Top-LiDAR sweep as N x 4 ``x, y, z, intensity`` with intensity in [0, 255]."""
    sweep = read_lidar_bin(path)
    sweep = sweep[sweep[:, 13] == TOP_LIDAR_ID]
    points = np.column_stack(
        [sweep[:, 3:6], np.clip(sweep[:, 11], 0.0, 1.0) * 255.0]
    ).astype(np.float32)
    ranges = np.linalg.norm(points[:, :3], axis=1)
    keep = (
        np.isfinite(points).all(axis=1)
        & (ranges >= min_range)
        & (ranges <= max_range)
    )
    return points[keep]


def read_xyzi_bin(path: str | Path) -> np.ndarray:
    """Read a generated N x 4 float32 point cloud."""
    values = np.fromfile(path, dtype=np.float32)
    if values.size % 4:
        raise ValueError(f"{path} is not an N x 4 float32 point cloud")
    points = values.reshape(-1, 4)
    if not np.isfinite(points).all():
        raise ValueError(f"{path} contains non-finite values")
    return points


def load_calibration(
    scene_dir: str | Path, camera: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the 3x3 intrinsic matrix and the 4x4 ego-to-camera transform."""
    scene_dir = Path(scene_dir)
    fx, fy, cx, cy = np.loadtxt(scene_dir / "intrinsics" / f"{camera}.txt")[:4]
    intrinsic = np.array(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    camera_to_ego = np.loadtxt(scene_dir / "extrinsics" / f"{camera}.txt")
    camera_to_ego = camera_to_ego @ OPENCV_TO_WAYMO
    return intrinsic, np.linalg.inv(camera_to_ego)


def load_calibrations(
    scene_dir: str | Path, cameras: Sequence[int]
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    return {camera: load_calibration(scene_dir, camera) for camera in cameras}


# ---------------------------------------------------------------------------
# nuScenes
# ---------------------------------------------------------------------------

def quaternion_rotation(wxyz: Sequence[float]) -> np.ndarray:
    q = np.asarray(wxyz, dtype=np.float64)
    if q.shape != (4,):
        raise ValueError(f"expected a wxyz quaternion, got shape {q.shape}")
    norm = float(np.linalg.norm(q))
    if norm <= 0:
        raise ValueError("zero quaternion")
    w, x, y, z = q / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def pose_matrix(pose: dict[str, Any]) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = quaternion_rotation(pose["rotation_wxyz"])
    matrix[:3, 3] = np.asarray(pose["translation"], dtype=np.float64)
    return matrix


def sensor_to_global(record: dict[str, Any]) -> np.ndarray:
    return pose_matrix(record["ego_to_global"]) @ pose_matrix(record["sensor_to_ego"])


def read_nuscenes_lidar(
    path: str | Path, min_range: float = 1.5, max_range: float = 80.0
) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.float32)
    if raw.size % 5:
        raise ValueError(f"{path} is not a nuScenes LIDAR_TOP file")
    xyz = raw.reshape(-1, 5)[:, :3]
    ranges = np.linalg.norm(xyz, axis=1)
    keep = np.isfinite(xyz).all(axis=1) & (ranges >= min_range) & (ranges <= max_range)
    return xyz[keep].astype(np.float64)


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------

def find_image(directory: str | Path, stem: str) -> Path:
    directory = Path(directory)
    for suffix in IMAGE_SUFFIXES:
        candidate = directory / f"{stem}{suffix}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(directory / stem)


def read_image(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    image = cv2.imread(str(path), flags)
    if image is None:
        raise FileNotFoundError(path)
    return image


def read_view_group(
    directory: str | Path, group_id: str, cameras: Sequence[int]
) -> dict[int, np.ndarray]:
    """Read ``{group_id}_{camera}`` images that share one timestamp."""
    images = {
        camera: read_image(find_image(directory, f"{group_id}_{camera}"))
        for camera in cameras
    }
    shapes = {image.shape for image in images.values()}
    if len(shapes) != 1:
        raise ValueError(f"views of group {group_id} differ in shape: {shapes}")
    return images


def write_view_group(
    images: dict[int, np.ndarray], directory: str | Path, group_id: str
) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for camera, image in images.items():
        target = directory / f"{group_id}_{camera}.png"
        temporary = target.with_name(target.stem + ".tmp.png")
        if not cv2.imwrite(str(temporary), image, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
            raise OSError(f"failed to write {temporary}")
        temporary.replace(target)
