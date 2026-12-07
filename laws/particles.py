"""Dynamics and lifecycle of explicit weather particles.

:class:`ParticleWeather` holds everything that LAWS adds on top of a plain
falling-particle layer: wind, snow flutter and damping, per-drop rain speed,
fog drift, and the LiDAR constraints on where particles may exist
(no spawning inside occupied voxels, ground contact with respawn, snow
deposition). It works on the particle tensors owned by the renderer, so it can
be attached to any 3DGS particle implementation.

Settings are read from one weather block of ``configs/particles.yaml``.
Missing keys fall back to the defaults below.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional

import torch

from .support import LidarSupport

GROUND_CONTACT_TOLERANCE = 0.05
RESPAWN_CLEARANCE = 0.3
SPAWN_JITTER = 0.6


def _get(cfg: Mapping[str, Any], key: str, default):
    value = cfg.get(key, default) if cfg is not None else default
    return default if value is None else value


class SnowMotion:
    """Damped random walk with wind gusts and per-flake flutter."""

    def __init__(self, num: int, cfg: Mapping[str, Any], fall_speed: float, device):
        self.turbulence = float(_get(cfg, "snow_turbulence", 0.006))
        self.damping = float(_get(cfg, "snow_damping", 0.95))
        self.path_wobble = float(_get(cfg, "snow_path_wobble", 0.65))
        self.gust_strength = float(_get(cfg, "snow_wind_gust_strength", 0.02))
        self.time_step = float(_get(cfg, "snow_time_step", 1.0))
        self.device = device
        self.frame = 0

        spread = float(_get(cfg, "snow_init_velocity", 0.02))
        self.velocity = torch.zeros(num, 3, device=device)
        self.velocity[:, 0] = torch.randn(num, device=device) * spread
        self.velocity[:, 1] = torch.randn(num, device=device) * spread * 0.35
        self.velocity[:, 2] = torch.randn(num, device=device) * spread * 0.5 - fall_speed * 0.25
        self.phase = torch.rand(num, 3, device=device) * (2.0 * 3.14159265)

        amp = float(_get(cfg, "snow_wind_flutter_amp", 0.03))
        amp_std = float(_get(cfg, "snow_wind_flutter_amp_std", 0.015))
        self.flutter_amp = (torch.randn(num, device=device) * amp_std + amp).clamp(0.006, 0.14)
        freq = float(_get(cfg, "snow_wind_flutter_freq", 0.32))
        freq_std = float(_get(cfg, "snow_wind_flutter_freq_std", 0.1))
        self.flutter_freq = (torch.randn(num, device=device) * freq_std + freq).clamp(0.1, 0.9)

    def step(
        self, wind: torch.Tensor, wind_scale: float, fall_speed: float, z_up: bool
    ) -> torch.Tensor:
        """Advance one frame and return the displacement of every flake."""
        self.frame += 1
        t = self.frame * self.time_step
        v = self.velocity
        v += (torch.rand_like(v) - 0.5) * 2.0 * self.turbulence
        v *= self.damping

        gust = self.gust_strength * (
            torch.sin(torch.tensor(0.11 * t, device=self.device))
            + 0.55 * torch.sin(torch.tensor(0.074 * t + 1.6, device=self.device))
        )
        amp, freq, phase = self.flutter_amp, self.flutter_freq, self.phase
        fx = amp * (
            torch.sin(freq * t + phase[:, 0])
            + 0.45 * torch.sin(freq * 1.73 * t + phase[:, 1])
        )
        fy = amp * 0.4 * (
            torch.cos(freq * 1.21 * t + phase[:, 2])
            + 0.4 * torch.sin(freq * 0.64 * t + phase[:, 0] * 1.85)
        )
        v[:, 0] += wind[0] * wind_scale * 0.055 + gust + fx * self.path_wobble
        v[:, 1] += wind[1] * wind_scale * 0.045 + gust * 0.35 + fy * self.path_wobble
        if z_up:
            v[:, 2] -= fall_speed
        else:
            v[:, 1] += fall_speed
        return v


class ParticleWeather:
    """Physical behaviour of one weather particle layer."""

    def __init__(
        self,
        cfg: Mapping[str, Any],
        weather_type: str,
        num_particles: int,
        fall_speed: float,
        device: str | torch.device = "cuda",
    ):
        self.weather_type = weather_type
        self.is_rain = weather_type.startswith("rain")
        self.is_snow = weather_type.startswith("snow")
        self.is_fog = weather_type.startswith("fog")
        self.fall_speed = float(fall_speed)
        self.device = device

        self.enabled = bool(_get(cfg, "use_physical_constraints", True))
        self.spawn_filter = bool(_get(cfg, "lidar_spawn_filter", True))
        self.ground_contact = bool(_get(cfg, "lidar_ground_contact", True))
        self.deposition_enabled = bool(_get(cfg, "snow_deposition", True))
        self.respawn_band = float(_get(cfg, "respawn_zband_frac", 0.15))
        self.respawn_xy_jitter = float(_get(cfg, "respawn_xy_jitter", 2.0))

        self.wind = torch.tensor(
            list(_get(cfg, "wind_speed", [0.0, 0.0, 0.0])), device=device, dtype=torch.float32
        )
        self.wind_scale = float(_get(cfg, "wind_motion_scale", 1.0))
        self.wind_tilt_gain = float(_get(cfg, "wind_tilt_gain", 1.0))
        self.wind_opacity_gain = float(_get(cfg, "wind_opacity_gain", 0.0))
        self.wind_streak_stretch = float(_get(cfg, "wind_streak_stretch", 0.0))
        self.near_clip = float(_get(cfg, "near_clip_dist", 1.5))
        self.far_fade = float(_get(cfg, "far_fade_dist", 38.0))
        self.phase_g = float(_get(cfg, "phase_g", 0.0))
        self.light_color = torch.tensor(
            list(_get(cfg, "light_color", [1.0, 1.0, 1.0])), device=device, dtype=torch.float32
        )
        self.fog_turbulence = float(_get(cfg, "fog_turbulence", 0.0))
        self.height_density_exp = float(_get(cfg, "height_density_exp", 0.0))

        self.snow: Optional[SnowMotion] = None
        if self.is_snow and self.enabled:
            self.snow = SnowMotion(num_particles, cfg, self.fall_speed, device)
        self.rain_speed: Optional[torch.Tensor] = None
        if self.is_rain and self.enabled:
            self.rain_speed = 0.8 + torch.rand(num_particles, device=device) * 0.4

        self.support: Optional[LidarSupport] = None

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def shape_fog_heights(self, positions: torch.Tensor, height_axis: int) -> torch.Tensor:
        """Exponential height profile for fog particles (denser near the ground)."""
        if not (self.enabled and self.weather_type == "foggy" and self.height_density_exp > 0.0):
            return positions
        u = torch.rand(len(positions), device=positions.device).clamp(1e-6, 1.0)
        height = -torch.log(u) / self.height_density_exp
        h_max = positions[:, height_axis].max()
        h_min = positions[:, height_axis].min()
        positions[:, height_axis] = height / (height.max() + 1e-6) * (h_max - h_min) + h_min
        return positions

    def wind_tilt(self) -> float:
        """Extra rotation of rain streaks so they follow the wind direction."""
        if not (self.enabled and self.is_rain and self.wind.norm() > 1e-4):
            return 0.0
        return self.wind_tilt_gain * float(
            torch.atan2(self.wind[0], torch.tensor(self.fall_speed + 1e-6)).item()
        )

    def tint(self, rgb: torch.Tensor) -> torch.Tensor:
        if self.enabled:
            rgb = rgb * self.light_color.unsqueeze(0)
        return rgb.clamp(0.0, 1.0)

    # ------------------------------------------------------------------
    # LiDAR support
    # ------------------------------------------------------------------

    def attach_support(
        self,
        scene_dir: str,
        timesteps: Iterable[int],
        positions: torch.Tensor,
        ground_cell: float = 0.8,
        voxel_size: float = 0.4,
    ) -> torch.Tensor:
        """Build the LiDAR support and move particles out of occupied voxels."""
        self.support = LidarSupport(
            scene_dir,
            timesteps,
            snow=self.is_snow,
            ground_cell=ground_cell,
            voxel_size=voxel_size,
        )
        return self.reject_occupied(positions)

    def reject_occupied(self, positions: torch.Tensor) -> torch.Tensor:
        """Relocate particles inside occupied voxels next to random free ones."""
        if not (self.enabled and self.spawn_filter and self.support is not None):
            return positions
        occupied = self.support.occupied
        if not occupied.is_valid():
            return positions
        free = occupied.free_mask(positions)
        num_occupied = int((~free).sum().item())
        free_idx = torch.where(free)[0]
        if num_occupied == 0 or len(free_idx) == 0:
            return positions
        source = free_idx[torch.randint(0, len(free_idx), (num_occupied,), device=positions.device)]
        jitter = (torch.rand(num_occupied, 3, device=positions.device) - 0.5) * SPAWN_JITTER
        result = positions.clone()
        result[torch.where(~free)[0]] = positions[source] + jitter
        return result

    def respawn(self, positions: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """Send particles that reached the ground back to the top of the column.

        The new height is drawn from the top ``respawn_zband_frac`` of the
        current particle column and the horizontal position is jittered
        locally. A respawned particle is kept above the local ground.
        """
        device = positions.device
        z = positions[:, 2]
        z_max = float(z.max().item())
        z_span = float((z.max() - z.min()).item())
        band = z_span * self.respawn_band
        new_z = torch.rand(len(idx), device=device) * band + z_max - band
        new_xy = positions[idx, :2] + (torch.rand(len(idx), 2, device=device) - 0.5) * self.respawn_xy_jitter
        new_pos = torch.stack([new_xy[:, 0], new_xy[:, 1], new_z], dim=1)

        ground = self.support.ground if self.support is not None else None
        if self.ground_contact and ground is not None and ground.is_valid():
            ground_z = ground.query_z(new_pos).float()
            low = new_pos[:, 2] <= ground_z + RESPAWN_CLEARANCE
            new_pos[low, 2] = ground_z[low] + RESPAWN_CLEARANCE

        result = positions.clone()
        result[idx] = new_pos
        return result

    # ------------------------------------------------------------------
    # Per-frame update
    # ------------------------------------------------------------------

    def advance(self, positions: torch.Tensor, z_up: bool = True) -> torch.Tensor:
        """Advance the particle layer by one frame (in the scene frame)."""
        if self.snow is not None:
            positions = positions + self.snow.step(self.wind, self.wind_scale, self.fall_speed, z_up)
        elif z_up:
            step = self.fall_speed if self.rain_speed is None else self.fall_speed * self.rain_speed
            positions[:, 2] -= step
        else:
            positions[:, 1] += self.fall_speed

        if not self.enabled:
            return positions
        if self.snow is None and self.wind.norm() > 1e-4:
            positions = positions + self.wind.unsqueeze(0) * self.wind_scale
        if self.fog_turbulence > 0.0:
            positions = positions + (torch.rand_like(positions) - 0.5) * 2.0 * self.fog_turbulence
        return self._ground_contact(positions)

    def _ground_contact(self, positions: torch.Tensor) -> torch.Tensor:
        if self.is_fog or not self.ground_contact or self.support is None:
            return positions
        ground = self.support.ground
        if not ground.is_valid():
            return positions
        hit = positions[:, 2] <= ground.query_z(positions).float() + GROUND_CONTACT_TOLERANCE
        if not hit.any():
            return positions
        idx = torch.where(hit)[0]
        deposition = self.support.deposition
        if self.is_snow and self.deposition_enabled and deposition is not None:
            deposition.try_deposit(positions, idx)
        return self.respawn(positions, idx)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def appearance(
        self,
        cam_pos: torch.Tensor,
        positions: torch.Tensor,
        opacity: torch.Tensor,
        scales: torch.Tensor,
        rgbs: torch.Tensor,
        quats: torch.Tensor,
        long_axis: int,
    ) -> dict[str, torch.Tensor]:
        """View-dependent particle Gaussians for one camera.

        Particles closer than ``near_clip_dist`` are dropped, opacity fades out
        towards ``far_fade_dist``, wind lengthens and strengthens rain streaks,
        and a Henyey-Greenstein phase term modulates brightness.
        """
        diff = positions - cam_pos.reshape(1, 3)
        dist = diff.norm(dim=-1)
        keep = dist > self.near_clip if self.enabled else torch.ones_like(dist, dtype=torch.bool)
        view_dir = diff / (dist.unsqueeze(1) + 1e-8)

        far_start = self.far_fade * 0.85
        far_weight = ((self.far_fade - dist) / (self.far_fade - far_start + 1e-6)).clamp(0.0, 1.0)
        alpha = opacity.squeeze(1) * far_weight

        if self.enabled and self.wind.norm() > 1e-4 and self.fall_speed > 1e-6:
            ratio = (self.wind.norm() / torch.tensor(self.fall_speed, device=positions.device)).clamp(0.0, 3.0)
            alpha = (alpha * (1.0 + self.wind_opacity_gain * ratio)).clamp(0.0, 1.0)
            if self.wind_streak_stretch > 0.0:
                scales = scales.clone()
                scales[:, long_axis] *= 1.0 + self.wind_streak_stretch * ratio

        g = self.phase_g if self.enabled else 0.0
        if abs(g) > 1e-3:
            down = torch.tensor([0.0, 0.0, -1.0], device=positions.device)
            cos_theta = (view_dir * down.unsqueeze(0)).sum(dim=-1).clamp(-1.0, 1.0)
            phase = (1.0 - g * g) / ((1.0 + g * g - 2.0 * g * cos_theta).clamp(min=1e-6) ** 1.5)
            phase = (phase / (phase.mean() + 1e-8)).clamp(0.5, 2.0)
            rgbs = (rgbs * phase.unsqueeze(1)).clamp(0.0, 1.0)

        return dict(
            _means=positions[keep],
            _opacities=alpha[keep].unsqueeze(1),
            _rgbs=rgbs[keep],
            _scales=scales[keep],
            _quats=quats[keep],
        )

    def deposits(self, device) -> Optional[dict[str, torch.Tensor]]:
        if not (self.deposition_enabled and self.support is not None):
            return None
        layer = self.support.deposition
        if layer is None or layer.count() == 0:
            return None
        return {k: v.float() for k, v in layer.to_gaussians(device).items()}


__all__ = ["ParticleWeather", "SnowMotion"]
