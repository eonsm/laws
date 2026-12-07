"""Frame-level camera-LiDAR weather-response correlation (Frame-CM-rho).

Example::

    python scripts/evaluate_cross_modal.py --scene-dir data/waymo/processed/training/002 \
        --clear-dir data/waymo/processed/training/002/images \
        --camera-dir outputs/camera --lidar-dir outputs/lidar --output metrics/cross_modal.json

``--camera-dir`` and ``--lidar-dir`` hold one sub-directory per weather.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from laws.io import find_image, lidar_path, load_calibrations, read_image, read_top_lidar_xyzi, read_xyzi_bin
from laws.metrics.cross_modal import camera_response, fisher_mean, frame_cm_rho, lidar_response


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--clear-dir", type=Path, required=True)
    parser.add_argument("--camera-dir", type=Path, required=True)
    parser.add_argument("--lidar-dir", type=Path, required=True)
    parser.add_argument("--weather", nargs="+", default=["rain", "snow", "fog"])
    parser.add_argument("--cameras", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=15, help="exclusive")
    parser.add_argument("--seed", type=int, default=20260725, help="anchor subsampling seed")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    calibrations = load_calibrations(args.scene_dir, args.cameras)
    per_weather = {}
    for w_index, weather in enumerate(args.weather):
        frames = []
        for t in range(args.start, args.end):
            clear_points = read_top_lidar_xyzi(lidar_path(args.scene_dir, t))
            degraded = read_xyzi_bin(args.lidar_dir / weather / f"{t:03d}.bin")
            views = []
            for camera in args.cameras:
                stem = f"{t:03d}_{camera}"
                views.append((
                    read_image(find_image(args.clear_dir, stem), cv2.IMREAD_GRAYSCALE),
                    read_image(find_image(args.camera_dir / weather, stem), cv2.IMREAD_GRAYSCALE),
                    *calibrations[camera],
                ))
            cam = camera_response(clear_points[:, :3], views)
            lid = lidar_response(clear_points, degraded)
            rng = np.random.default_rng(args.seed + 100 * w_index + t)
            frames.append({"timestep": t, **frame_cm_rho(cam, lid, rng)})
        per_weather[weather] = {
            "Frame-CM-rho": fisher_mean(row["Frame-CM-rho"] for row in frames),
            "frames": frames,
        }
        print(weather, per_weather[weather]["Frame-CM-rho"], flush=True)

    payload = {
        "seed": args.seed,
        "Frame-CM-rho": fisher_mean(v["Frame-CM-rho"] for v in per_weather.values()),
        "per_weather": per_weather,
    }
    print("macro", payload["Frame-CM-rho"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
