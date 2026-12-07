"""Run the whole pipeline on a synthetic scene (CPU, no data or weights needed).

    python scripts/demo.py --output outputs/demo

Every step is executed through the same command-line scripts used on real
data; the commands are printed as they run.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from laws.synthetic import make_scene  # noqa: E402

WEATHERS = ("rain", "snow", "fog")


def run(script: str, *args) -> None:
    command = [sys.executable, str(ROOT / "scripts" / script), *map(str, args)]
    print("$", " ".join(shlex.quote(c) for c in command[1:]), flush=True)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]))
    subprocess.run(command, check=True, env=env, stdout=subprocess.DEVNULL)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("outputs/demo"))
    parser.add_argument("--frames", type=int, default=3)
    args = parser.parse_args()

    out = args.output
    scene = make_scene(out / "scene", frames=args.frames)
    print(f"synthetic scene: {scene}")
    frames = ["--end", args.frames]

    for weather in WEATHERS:
        run("correct_views.py", "--scene-dir", scene, "--clear-dir", scene / "images",
            "--edited-dir", scene / "edits" / weather, "--output-dir", out / "corrected" / weather, *frames)
    run("simulate_lidar.py", "--scene-dir", scene, "--output-dir", out / "lidar", *frames)
    run("render_camera_weather.py", "--scene-dir", scene, "--clear-dir", scene / "images",
        "--corrected-dir", out / "corrected", "--output-dir", out / "camera", *frames)
    run("evaluate_cross_view.py", "--scene-dir", scene, "--clear-dir", scene / "images",
        "--method", f"edited={scene / 'edits'}", "--method", f"corrected={out / 'corrected'}",
        "--output", out / "metrics" / "cross_view.json", *frames)
    run("evaluate_cross_modal.py", "--scene-dir", scene, "--clear-dir", scene / "images",
        "--camera-dir", out / "camera", "--lidar-dir", out / "lidar",
        "--output", out / "metrics" / "cross_modal.json", *frames)

    cross_view = json.loads((out / "metrics" / "cross_view.json").read_text())["results"]
    cross_modal = json.loads((out / "metrics" / "cross_modal.json").read_text())
    print()
    print(f"{'weather':<8}{'3D-CEC edited':>15}{'3D-CEC corrected':>18}{'Frame-CM-rho':>14}")
    for weather in WEATHERS:
        before = cross_view["edited"]["per_weather"][weather]["3D-CEC"]
        after = cross_view["corrected"]["per_weather"][weather]["3D-CEC"]
        rho = cross_modal["per_weather"][weather]["Frame-CM-rho"]
        print(f"{weather:<8}{before:>15.2f}{after:>18.2f}{rho:>14.3f}")
    print(f"\noutputs written to {out}")


if __name__ == "__main__":
    main()
