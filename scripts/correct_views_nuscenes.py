"""Stage 1 correction on nuScenes keyframes.

The manifest lists synchronized groups::

    {"groups": [{"group_id": "000", "scene_name": "...",
                 "lidar": {"filename": "samples/LIDAR_TOP/...bin",
                           "sensor_to_ego": {...}, "ego_to_global": {...}},
                 "cameras": {"0": {"camera_intrinsic": [[...]],
                                   "sensor_to_ego": {...}, "ego_to_global": {...}},
                             ...}}]}

Poses are ``{"translation": [x, y, z], "rotation_wxyz": [w, x, y, z]}``.
Images are ``{group_id}_{camera}`` in the clear and edited directories.
Correction uses one half of the LiDAR anchors; the report gives the
inconsistency on the other half before and after correction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from laws.correction import correct_views, pairwise_inconsistency
from laws.geometry import project_points, split_anchors, thin_anchors
from laws.io import read_nuscenes_lidar, read_view_group, sensor_to_global, write_view_group


def project_group(group: dict, dataset_root: Path, cameras, width: int, height: int):
    xyz = read_nuscenes_lidar(dataset_root / str(group["lidar"]["filename"]))
    lidar_to_global = sensor_to_global(group["lidar"])
    projections = {}
    for camera in cameras:
        record = group["cameras"][str(camera)]
        lidar_to_camera = np.linalg.inv(sensor_to_global(record)) @ lidar_to_global
        intrinsic = np.asarray(record["camera_intrinsic"], dtype=np.float64)
        projections[camera] = project_points(xyz, intrinsic, lidar_to_camera, width, height)
    return len(xyz), projections


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--clear-dir", type=Path, required=True)
    parser.add_argument("--edited-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--cameras", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--lidar-keep-fraction", type=float, default=1.0,
                        help="use only this fraction of the correction anchors")
    parser.add_argument("--shuffle-correspondence", action="store_true",
                        help="control: permute the anchor pairing between views")
    parser.add_argument("--seed", type=int, default=20260903)
    parser.add_argument("--trigger", type=float, default=18.0)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    groups = json.loads(args.manifest.read_text())["groups"][: args.limit]
    report = {
        "seed": args.seed,
        "trigger": args.trigger,
        "lidar_keep_fraction": args.lidar_keep_fraction,
        "shuffle_correspondence": args.shuffle_correspondence,
        "groups": [],
    }
    for i, group in enumerate(groups, start=1):
        group_id = str(group["group_id"])
        clear = read_view_group(args.clear_dir, group_id, args.cameras)
        edited = read_view_group(args.edited_dir, group_id, args.cameras)
        height, width = clear[args.cameras[0]].shape[:2]
        num_points, projections = project_group(group, args.dataset_root, args.cameras, width, height)

        salt = int(group_id) + args.seed
        correction, evaluation = split_anchors(np.arange(num_points), salt)
        correction = thin_anchors(correction, args.lidar_keep_fraction, salt + 7919)
        corrected, info = correct_views(
            clear, edited, projections, correction,
            trigger=args.trigger,
            shuffle_seed=args.seed + int(group_id) * 17 if args.shuffle_correspondence else None,
        )
        write_view_group(corrected, args.output_dir, group_id)
        report["groups"].append({
            "group_id": group_id,
            "scene_name": group.get("scene_name"),
            "points": num_points,
            "correction_anchors": int(correction.sum()),
            "evaluation_anchors": int(evaluation.sum()),
            "heldout_before": pairwise_inconsistency(clear, edited, projections, evaluation),
            "heldout_after": pairwise_inconsistency(clear, corrected, projections, evaluation),
            "correction": info,
        })
        print(f"[{i}/{len(groups)}] {group_id}: {info['status']}", flush=True)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
