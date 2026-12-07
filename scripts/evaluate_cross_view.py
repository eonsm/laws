"""Cross-view consistency (3D-CEC, 3D-CCC, R-CEC) and structure metrics.

Metrics are computed on the evaluation half of the LiDAR anchors, which is
disjoint from the half used by ``correct_views.py`` when the same ``--seed``
is used.

Example::

    python scripts/evaluate_cross_view.py --scene-dir data/waymo/processed/training/002 \
        --clear-dir data/waymo/processed/training/002/images \
        --method WeatherEdit=outputs/edited --method LAWS=outputs/corrected \
        --output metrics/cross_view.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from laws.io import read_view_group
from laws.metrics.cross_view import (
    correspondence_metrics,
    macro_average,
    structure_metrics,
    summarize_frames,
)
from laws.scene import SceneAnchors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--clear-dir", type=Path, required=True)
    parser.add_argument("--method", action="append", required=True, metavar="NAME=DIR",
                        help="results directory with one sub-directory per weather")
    parser.add_argument("--weather", nargs="+", default=["rain", "snow", "fog"])
    parser.add_argument("--cameras", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=15, help="exclusive")
    parser.add_argument("--seed", type=int, default=20260723)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    methods = dict(item.split("=", 1) for item in args.method)
    timesteps = range(args.start, args.end)
    clear = {t: read_view_group(args.clear_dir, f"{t:03d}", args.cameras) for t in timesteps}
    height, width = clear[args.start][args.cameras[0]].shape[:2]
    anchors = SceneAnchors(args.scene_dir, args.cameras, width, height, args.seed)

    results = {}
    for name, root in methods.items():
        per_weather = {}
        for weather in args.weather:
            frames, structure = [], []
            for t in timesteps:
                edited = read_view_group(Path(root) / weather, f"{t:03d}", args.cameras)
                frame = anchors(t)
                frames.append(correspondence_metrics(clear[t], edited, frame.projections, frame.evaluation))
                structure.extend(structure_metrics(clear[t][c], edited[c]) for c in args.cameras)
            per_weather[weather] = summarize_frames(frames, structure)
        results[name] = {"per_weather": per_weather, "average": macro_average(per_weather)}
        print(name, json.dumps(results[name]["average"]), flush=True)

    payload = {
        "seed": args.seed,
        "timesteps": list(timesteps),
        "cameras": args.cameras,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
