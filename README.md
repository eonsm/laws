<div align="center">

<h1>🌦️ LAWS</h1>
<h2>LiDAR-Anchored Multimodal Weather Synthesis<br>with Physically Grounded 4D Dynamics</h2>
<h3>AAAI 2027</h3>

<p>
  Yansen Ma<sup>1</sup> &nbsp;·&nbsp;
  Bing Li<sup>1,†</sup> &nbsp;·&nbsp;
  Xianjing Han<sup>1</sup> &nbsp;·&nbsp;
  Xueyang Kang<sup>1</sup> &nbsp;·&nbsp;
  Bohao Qu<sup>2</sup> &nbsp;·&nbsp;
  Qing Guo<sup>3</sup> &nbsp;·&nbsp;
  Wee Peng Tay<sup>1</sup>
</p>

<p>
  <sup>1</sup>Nanyang Technological University, Singapore<br>
  <sup>2</sup>A*STAR, Singapore &nbsp;&nbsp; <sup>3</sup>Nankai University, China<br>
  <sup>†</sup>Corresponding author
</p>

<p>
  <img src="https://img.shields.io/badge/AAAI_2027-Accepted-b31b1b?style=flat-square" alt="Accepted at AAAI 2027">
  <a href="https://github.com/eonsm/laws"><img src="https://img.shields.io/badge/GitHub-Code-181717?style=flat-square&amp;logo=github" alt="GitHub code"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Quick_Start-CPU_Demo-2563eb?style=flat-square" alt="Quick start with the CPU demo"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-15803d?style=flat-square" alt="MIT License"></a>
</p>

<p><strong>One evolving weather field. Synchronized cameras and LiDAR.</strong></p>
<p>Rain, snow, and fog synthesis for multimodal driving scenes.</p>

<h3 id="video-demo">🎬 Multimodal Weather Demo</h3>

<a href="assets/laws-demo.mp4">
  <img src="assets/laws-demo.gif" width="100%" alt="Complete 32-second animation at the original 10 fps: synchronized camera and LiDAR observations in clear weather, rain, snow, and fog">
</a>

<p><em>Full 32-second sequence at the original 10 fps: clear, rain, snow, and fog in synchronized camera and LiDAR views.</em></p>

<p>
  <a href="#video-demo">Video</a> &nbsp;·&nbsp;
  <a href="#overview">Overview</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#installation">Installation</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#usage">Usage</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

</div>

---

## Overview

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="LAWS synthesizes multi-view camera images and LiDAR point clouds for rain, fog, and snow from clear-weather driving observations">
</p>

This repository provides the official code for **LAWS**. LAWS turns a clear-weather driving sequence (synchronized multi-view images and
LiDAR) into rain, snow and fog observations for both sensors. Its two core
contributions are:

- **Multi-view consistency anchored by LiDAR correspondences.** LAWS uses
  LiDAR-derived 3D physical correspondences to align weather responses at the
  same scene locations across cameras. These geometric constraints reduce
  cross-view disagreement in weather edits and provide consistent supervision
  for 3D Gaussian scene reconstruction.
- **Multimodal consistency through causal camera–LiDAR coupling.** LAWS builds
  a unified, LiDAR-constrained spatiotemporal weather field. The same evolving
  physical weather state drives camera optical responses and LiDAR laser
  responses through sensor-specific observation models, coupling image and
  point-cloud degradation through a shared physical cause.

<p align="center">
  <img src="assets/pipeline.png" width="100%" alt="LAWS method: LiDAR-anchored cross-view edit correction and LiDAR-constrained dynamic weather synthesis">
</p>

## Results

<p align="center">
  <img src="assets/multimodal.jpg" width="100%" alt="Qualitative clear, rain, snow, and fog comparison; each condition shows three synchronized camera views with projected LiDAR returns">
</p>

<p align="center"><em>Clear, rain, snow, and fog. Each condition shows three camera views with projected LiDAR returns.</em></p>

---

## Repository layout

```
laws/
  geometry.py         LiDAR-to-camera projection, anchor split
  correction.py       Stage 1: LiDAR-anchored cross-view correction
  support.py          Stage 2: ground height grid, occupied voxels, snow deposition
  particles.py        Stage 2: particle dynamics and lifecycle
  lidar_weather.py    LiDAR observation model and shared 4D weather field
  camera_weather.py   camera response to the shared weather field
  scene.py, io.py     data access for processed scenes and nuScenes
  metrics/            3D-CEC / 3D-CCC / R-CEC, Frame-CM-rho
scripts/              command-line entry points
configs/              LiDAR and particle settings used in the paper
tests/
```

## Installation

```bash
git clone https://github.com/eonsm/laws.git
cd laws
pip install -e .            # add [test] for pytest
```

The package needs NumPy, SciPy, OpenCV, scikit-image, PyYAML and PyTorch.

## Quick Start

```bash
python scripts/demo.py
```

The demo writes a small synthetic scene (three overlapping cameras, a LiDAR
sweep per frame and independently edited views for each weather) to
`outputs/demo`, runs all steps below on it and prints the cross-view error
before and after correction together with Frame-CM-rho. It runs on CPU in
about ten seconds. The numbers only confirm that the pipeline works end to end
and are not comparable to the paper.

## Data

Scenes are expected in the processed layout produced by the
[DriveStudio](https://github.com/ziyc/drivestudio) Waymo preprocessing:

```
<scene>/images/{t:03d}_{cam}.jpg
<scene>/intrinsics/{cam}.txt
<scene>/extrinsics/{cam}.txt
<scene>/lidar/{t:03d}.bin        # 14 float32 columns per return
```

Edited views must use the same `{t:03d}_{cam}` names, one directory per
weather. Any image editor can be used to prepare these particle-free weather
targets.

For nuScenes, `scripts/correct_views_nuscenes.py` reads a JSON manifest of
synchronized keyframes (format in the script header).

## Usage

The commands below process the first 15 frames of a scene with the three front
cameras (`--cameras 0 1 2`, `--start 0 --end 15` are the defaults).

**1. Cross-view correction (Stage 1)**

```bash
for w in rain snow fog; do
  python scripts/correct_views.py --scene-dir $SCENE --clear-dir $SCENE/images \
      --edited-dir edits/$w --output-dir outputs/corrected/$w
done
```

`--method luminance` (default) implements Sec. 3.2: groups whose anchor-level
inconsistency exceeds `--trigger` are normalised in global edit magnitude and
then aligned to a reference camera through a residual field interpolated over
the shared anchors. `--method consensus [--global-align]` is the CIELAB
variant that aligns every view to the per-anchor median edit of all views.
Half of the anchors are used for correction; the other half is reserved for
evaluation.

The corrected views replace the clear images when training the background
3DGS.

**2. LiDAR observations**

```bash
python scripts/simulate_lidar.py --scene-dir $SCENE --output-dir outputs/lidar
```

**3. Camera response to the shared field**

```bash
python scripts/render_camera_weather.py --scene-dir $SCENE --clear-dir $SCENE/images \
    --corrected-dir outputs/corrected --output-dir outputs/camera
```

Steps 2 and 3 use the same field seed (`--seed`, default 20260723) and the
same weather settings (`configs/lidar_weather.yaml`).

**4. Weather particles**

See [Weather particles](#weather-particles).

## Evaluation

```bash
# cross-view consistency on held-out anchors
python scripts/evaluate_cross_view.py --scene-dir $SCENE --clear-dir $SCENE/images \
    --method Edited=edits --method LAWS=outputs/corrected --output metrics/cross_view.json

# camera-LiDAR response correlation
python scripts/evaluate_cross_modal.py --scene-dir $SCENE --clear-dir $SCENE/images \
    --camera-dir outputs/camera --lidar-dir outputs/lidar --output metrics/cross_modal.json
```

3D-CEC is the mean absolute difference of the CIELAB lightness edit between two
views at a shared held-out anchor, 3D-CCC the L2 distance of the full CIELAB
edit vectors, and R-CEC the 3D-CEC normalised by the mean edit magnitude.
Frame-CM-rho is the per-frame Spearman correlation between camera and LiDAR
weather responses, combined over frames and weathers with a Fisher-z mean.
FPD, JSD and MMD for LiDAR follow the public implementations used by
[WeatherGen](https://github.com/wuyang98/weathergen).

## Weather particles

`laws.particles.ParticleWeather` adds the LAWS dynamics and LiDAR constraints
to an explicit particle layer of a 3DGS renderer. It works on the particle
tensors owned by the renderer (centres in the scene frame, z up), so it can be
attached to any 3DGS implementation with three calls:

```python
import yaml
from laws.particles import ParticleWeather

cfg = yaml.safe_load(open("configs/particles.yaml"))["snow"]
weather = ParticleWeather(cfg, "snow", cfg["num_particles"], cfg["fall_speed"], device="cuda")

# once: build the ground height grid, occupied voxels and deposition layer
# from the scene LiDAR and move particles out of occupied space
means = weather.attach_support(scene_dir, timesteps=range(30), positions=means)

# every frame
means = weather.advance(means)                       # fall, wind, ground contact, respawn
gaussians = weather.appearance(cam_pos, means, opacities, scales, rgbs, quats, long_axis=2)
deposits = weather.deposits(device="cuda")           # snow deposits, or None
```

`appearance` returns the particle Gaussians to render for one camera (near
clipping, distance fade, wind-stretched rain streaks and phase-function
shading); `deposits` returns the accumulated snow deposits as Gaussians to
render with the scene. `configs/particles.yaml` holds the settings used for
the paper renders. Each weather block accepts:

| Key | Default | Meaning |
| --- | --- | --- |
| `use_physical_constraints` | `true` | disable to fall back to plain falling particles |
| `lidar_spawn_filter` | `true` | move particles out of occupied voxels |
| `lidar_ground_contact` | `true` | respawn particles that reach the ground |
| `snow_deposition` | `true` | leave deposit Gaussians where snow lands |
| `wind_speed`, `wind_motion_scale` | `[0, 0, 0]`, `1.0` | wind velocity per frame and its scale |
| `wind_tilt_gain`, `wind_opacity_gain`, `wind_streak_stretch` | `1.0`, `0.0`, `0.0` | rain streak orientation, opacity and length under wind |
| `near_clip_dist`, `far_fade_dist` | `1.5`, `38.0` | particle visibility range in metres |
| `phase_g` | `0.0` | Henyey-Greenstein asymmetry of particle brightness |
| `light_color` | `[1, 1, 1]` | particle tint |
| `respawn_zband_frac`, `respawn_xy_jitter` | `0.15`, `2.0` | respawn band at the top of the column and horizontal jitter |
| `snow_*` | see `laws/particles.py` | snow damping, turbulence, gusts and flutter |
| `fog_turbulence`, `height_density_exp` | `0.0`, `0.0` | fog drift and vertical density profile |

## Tests

```bash
pytest
```

The tests build a small synthetic scene and run on CPU.

## Citation

```bibtex
@inproceedings{ma2027laws,
  title     = {{LAWS}: LiDAR-Anchored Multimodal Weather Synthesis with Physically Grounded 4D Dynamics},
  author    = {Ma, Yansen and Li, Bing and Han, Xianjing and Kang, Xueyang and Qu, Bohao and Guo, Qing and Tay, Wee Peng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgements

We include [WeatherEdit](https://github.com/Jumponthemoon/WeatherEdit) as a
baseline in our comparative evaluation and thank its authors for making their
code publicly available. We also thank the authors of
[DriveStudio](https://github.com/ziyc/drivestudio) for their data preprocessing
framework.

## License

This project is released under the [MIT License](LICENSE).
