"""Apply the shared weather field to corrected camera views.

Uses the same field (configuration and seed) as ``simulate_lidar.py``, so the
camera and LiDAR outputs respond to one weather state.

Example::

    python scripts/render_camera_weather.py --scene-dir data/waymo/processed/training/002 \
        --clear-dir data/waymo/processed/training/002/images \
        --corrected-dir outputs/corrected --output-dir outputs/camera --weather rain snow fog

``--corrected-dir`` holds one sub-directory per weather.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from laws.camera_weather import apply_camera_weather, weather_response_map
from laws.io import find_image, lidar_path, load_calibrations, read_image, read_lidar_bin, top_lidar_mask
from laws.lidar_weather import WEATHERS, SharedWeatherField4D, load_configs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--clear-dir", type=Path, required=True)
    parser.add_argument("--corrected-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--weather", nargs="+", choices=WEATHERS, default=list(WEATHERS))
    parser.add_argument("--cameras", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=15, help="exclusive")
    parser.add_argument("--seed", type=int, default=20260723)
    parser.add_argument("--config", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configs = load_configs(args.config)
    calibrations = load_calibrations(args.scene_dir, args.cameras)
    for weather in args.weather:
        config = configs[weather]
        field = SharedWeatherField4D(config, seed=args.seed)
        out_dir = args.output_dir / weather
        out_dir.mkdir(parents=True, exist_ok=True)
        records = []
        for t in range(args.start, args.end):
            sweep = read_lidar_bin(lidar_path(args.scene_dir, t))
            xyz = sweep[top_lidar_mask(sweep, 1.5, 80.0), 3:6]
            for camera in args.cameras:
                stem = f"{t:03d}_{camera}"
                clear = read_image(find_image(args.clear_dir, stem))
                corrected = read_image(find_image(args.corrected_dir / weather, stem))
                height, width = clear.shape[:2]
                intrinsic, ego_to_camera = calibrations[camera]
                response = weather_response_map(
                    xyz, intrinsic, ego_to_camera, height, width, field, config, frame_time=t
                )
                image = apply_camera_weather(clear, corrected, response, weather)
                cv2.imwrite(str(out_dir / f"{stem}.png"), image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
                records.append({
                    "timestep": t,
                    "camera": camera,
                    "response_mean": float(response.mean()),
                    "response_p95": float(np.quantile(response, 0.95)),
                })
            print(f"{weather} {t:03d}", flush=True)
        manifest = {"weather": weather, "field_seed": args.seed, "records": records}
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
