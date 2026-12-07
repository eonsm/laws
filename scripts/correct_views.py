"""Stage 1: LiDAR-anchored correction of independently edited views.

Works on a processed scene (DriveStudio layout). Images are named
``{timestep:03d}_{camera}`` in the clear and edited directories.

Example::

    python scripts/correct_views.py \
        --scene-dir data/waymo/processed/training/002 \
        --clear-dir data/waymo/processed/training/002/images \
        --edited-dir outputs/edited/rain \
        --output-dir outputs/corrected/rain
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from laws.correction import correct_views, correct_views_consensus
from laws.io import read_view_group, write_view_group
from laws.scene import SceneAnchors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--clear-dir", type=Path, required=True)
    parser.add_argument("--edited-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cameras", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=15, help="exclusive")
    parser.add_argument(
        "--method",
        choices=("luminance", "consensus"),
        default="luminance",
        help="luminance: Sec. 3.2 correction; consensus: CIELAB consensus variant",
    )
    parser.add_argument("--global-align", action="store_true",
                        help="consensus only: robust affine alignment before the local field")
    parser.add_argument("--trigger", type=float, default=18.0,
                        help="luminance only: skip groups below this inconsistency")
    parser.add_argument("--seed", type=int, default=20260723, help="anchor split salt")
    parser.add_argument("--report", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = {"method": args.method, "seed": args.seed, "frames": {}}
    anchors = None
    for t in range(args.start, args.end):
        group = f"{t:03d}"
        clear = read_view_group(args.clear_dir, group, args.cameras)
        edited = read_view_group(args.edited_dir, group, args.cameras)
        if anchors is None:
            height, width = clear[args.cameras[0]].shape[:2]
            anchors = SceneAnchors(args.scene_dir, args.cameras, width, height, args.seed)
        frame = anchors(t)

        if args.method == "luminance":
            corrected, info = correct_views(
                clear, edited, frame.projections, frame.correction, trigger=args.trigger
            )
            status = info["status"]
        else:
            corrected = correct_views_consensus(
                clear, edited, frame.projections, frame.correction,
                global_align=args.global_align,
            )
            info, status = {}, "applied"

        write_view_group(corrected, args.output_dir, group)
        report["frames"][group] = {"anchors": frame.counts(), "status": status, **info}
        print(f"{group}: {status}", flush=True)

    report_path = args.report or args.output_dir / "correction_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
