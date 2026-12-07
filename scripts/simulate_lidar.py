"""Degrade the top-LiDAR sweeps of a processed scene with rain, snow or fog.

Writes ``{timestep:03d}.bin`` (float32, N x 4: x, y, z, intensity in [0, 255])
and a ``manifest.json`` per weather. One shared weather field is used for the
whole sequence, so consecutive frames see the same advected weather state.

Example::

    python scripts/simulate_lidar.py --scene-dir data/waymo/processed/training/002 \
        --output-dir outputs/lidar --weather rain snow fog
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from laws.io import lidar_path, read_top_lidar_xyzi
from laws.lidar_weather import WEATHERS, SharedWeatherField4D, load_configs, simulate_lidar_weather


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--weather", nargs="+", choices=WEATHERS, default=list(WEATHERS))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=15, help="exclusive")
    parser.add_argument("--seed", type=int, default=20260723)
    parser.add_argument("--config", type=Path, default=None,
                        help="YAML with per-weather overrides (see configs/lidar_weather.yaml)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configs = load_configs(args.config)
    for weather in args.weather:
        config = configs[weather]
        field = SharedWeatherField4D(config, seed=args.seed)
        out_dir = args.output_dir / weather
        out_dir.mkdir(parents=True, exist_ok=True)
        records = []
        for t in range(args.start, args.end):
            points = read_top_lidar_xyzi(lidar_path(args.scene_dir, t))
            start = time.perf_counter()
            degraded, summary = simulate_lidar_weather(
                points, config, frame_time=float(t), seed=args.seed + t, field=field
            )
            degraded.astype(np.float32).tofile(out_dir / f"{t:03d}.bin")
            summary.update(timestep=t, seconds=time.perf_counter() - start)
            records.append(summary)
            print(f"{weather} {t:03d}: {len(points)} -> {len(degraded)}", flush=True)
        manifest = {"weather": weather, "field_seed": args.seed, "records": records}
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
