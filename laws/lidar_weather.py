"""LiDAR observation model for rain, snow and fog.

Every beam is degraded according to the weather density it crosses:

* the hard-target return is attenuated by two-way Beer-Lambert transmittance
  and may fall below a soft receiver threshold (dropout);
* the beam may instead be scattered by the weather medium, producing an
  earlier return on the same beam;
* range and intensity receive sensor noise.

The density is queried from :class:`SharedWeatherField4D`, the same
world-frame field that drives the camera response, and all randomness is
counter-based (indexed by seed, frame and beam), so results do not depend on
processing order.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal, Optional

import numpy as np

Weather = Literal["rain", "snow", "fog"]
WEATHERS: tuple[Weather, ...] = ("rain", "snow", "fog")


@dataclass(frozen=True)
class LidarWeatherConfig:
    weather: Weather
    beta_m_inv: float
    scatter_rate_m_inv: float
    receiver_threshold: float
    dropout_softness: float
    backscatter_gain: float
    range_noise_std_m: float
    intensity_noise_std: float
    wind_xyz_m_per_frame: tuple[float, float, float]
    field_contrast: float = 0.45
    field_scale_m: float = 18.0
    min_range_m: float = 0.8
    max_range_m: float = 120.0


# Settings used in the paper, selected on the validation split.
DEFAULT_CONFIGS: dict[Weather, LidarWeatherConfig] = {
    "rain": LidarWeatherConfig(
        weather="rain",
        beta_m_inv=0.0012,
        scatter_rate_m_inv=0.0006,
        receiver_threshold=3.0,
        dropout_softness=3.0,
        backscatter_gain=34.0,
        range_noise_std_m=0.035,
        intensity_noise_std=1.5,
        wind_xyz_m_per_frame=(0.10, 0.05, 0.0),
    ),
    "snow": LidarWeatherConfig(
        weather="snow",
        beta_m_inv=0.015,
        scatter_rate_m_inv=0.010,
        receiver_threshold=20.0,
        dropout_softness=3.5,
        backscatter_gain=48.0,
        range_noise_std_m=0.055,
        intensity_noise_std=2.0,
        wind_xyz_m_per_frame=(0.04, -0.02, 0.0),
    ),
    "fog": LidarWeatherConfig(
        weather="fog",
        beta_m_inv=0.020,
        scatter_rate_m_inv=0.018,
        receiver_threshold=30.0,
        dropout_softness=4.0,
        backscatter_gain=25.0,
        range_noise_std_m=0.020,
        intensity_noise_std=1.0,
        wind_xyz_m_per_frame=(0.02, 0.01, 0.0),
        field_contrast=0.30,
        field_scale_m=28.0,
    ),
}


def load_configs(path: Optional[str | Path] = None) -> dict[Weather, LidarWeatherConfig]:
    """Load per-weather settings from YAML, falling back to :data:`DEFAULT_CONFIGS`."""
    if path is None:
        return dict(DEFAULT_CONFIGS)
    import yaml

    data = yaml.safe_load(Path(path).read_text()) or {}
    configs = dict(DEFAULT_CONFIGS)
    for weather, values in data.items():
        values = dict(values)
        if "wind_xyz_m_per_frame" in values:
            values["wind_xyz_m_per_frame"] = tuple(values["wind_xyz_m_per_frame"])
        base = configs.get(weather)
        configs[weather] = (
            replace(base, **values) if base is not None
            else LidarWeatherConfig(weather=weather, **values)
        )
    return configs


class SharedWeatherField4D:
    """Smooth, wind-advected density field W(x, t) shared by all sensors."""

    _FREQUENCIES = np.array([1.0, 1.7, 2.6, 4.1])
    _WEIGHTS = np.array([0.42, 0.28, 0.18, 0.12], dtype=np.float64)

    def __init__(self, config: LidarWeatherConfig, seed: int = 0) -> None:
        self.config = config
        rng = np.random.default_rng(seed)
        directions = rng.normal(size=(4, 3))
        self._directions = directions / np.linalg.norm(directions, axis=1, keepdims=True)
        self._phases = rng.uniform(0.0, 2.0 * np.pi, size=4)

    def density(self, xyz: np.ndarray, time: float) -> np.ndarray:
        """Relative density (mean 1, clipped to [0.2, 1.8]) at ``xyz`` and frame ``time``."""
        xyz = np.asarray(xyz, dtype=np.float64)
        advected = xyz - time * np.asarray(self.config.wind_xyz_m_per_frame)
        projected = advected @ self._directions.T / self.config.field_scale_m
        waves = np.sin(projected * self._FREQUENCIES + self._phases)
        density = 1.0 + self.config.field_contrast * (waves @ self._WEIGHTS)
        return np.clip(density, 0.2, 1.8)


def counter_uniform(n: int, seed: int, stream: int) -> np.ndarray:
    """``n`` uniform samples in [0, 1) that depend only on (index, seed, stream)."""
    value = np.arange(n, dtype=np.uint64) + np.uint64(seed) + np.uint64(stream * 0x9E3779B1)
    value ^= value >> np.uint64(16)
    value *= np.uint64(0x7FEB352D)
    value ^= value >> np.uint64(15)
    value *= np.uint64(0x846CA68B)
    value ^= value >> np.uint64(16)
    return (value & np.uint64(0xFFFFFFFF)).astype(np.float64) / 2.0**32


def _counter_normal(n: int, seed: int, streams: tuple[int, int]) -> np.ndarray:
    u = np.maximum(counter_uniform(n, seed, streams[0]), 1e-12)
    v = counter_uniform(n, seed, streams[1])
    return np.sqrt(-2.0 * np.log(u)) * np.cos(2.0 * np.pi * v)


def simulate_lidar_weather(
    points: np.ndarray,
    config: LidarWeatherConfig,
    *,
    frame_time: float = 0.0,
    seed: int = 0,
    field: SharedWeatherField4D | None = None,
) -> tuple[np.ndarray, dict]:
    """Degrade an N x 4 (or wider) ``x, y, z, intensity`` sweep.

    Coordinates are in the sensor frame. Intensity may be in [0, 1] or
    [0, 255]; the input scale is preserved. Extra columns are carried through.
    Returns the degraded sweep (dropped returns removed, order preserved) and a
    summary of what happened.
    """
    source = np.asarray(points)
    if source.ndim != 2 or source.shape[1] < 4:
        raise ValueError("points must be N x 4 or wider")
    if len(source) == 0:
        return source.copy(), {"input_points": 0, "output_points": 0}
    if not np.isfinite(source[:, :4]).all():
        raise ValueError("points contain non-finite coordinates or intensity")

    n = len(source)
    output = source.copy().astype(np.float32)
    xyz = output[:, :3].astype(np.float64)
    intensity = output[:, 3].astype(np.float64)
    intensity_scale = 255.0 if float(np.nanmax(intensity)) > 1.5 else 1.0

    ranges = np.linalg.norm(xyz, axis=1)
    valid = (ranges >= config.min_range_m) & (ranges <= config.max_range_m) & np.isfinite(ranges)
    safe_ranges = np.maximum(ranges, 1e-6)
    directions = xyz / safe_ranges[:, None]

    if field is None:
        field = SharedWeatherField4D(config, seed=seed)
    density = field.density(xyz * 0.5, frame_time)

    # Hard target: attenuation, intensity noise, soft detection threshold.
    transmittance = np.exp(-2.0 * config.beta_m_inv * safe_ranges * density)
    hard_intensity = intensity / intensity_scale * transmittance
    hard_intensity += _counter_normal(n, seed, (3, 4)) * (config.intensity_noise_std / 255.0)
    hard_intensity = np.clip(hard_intensity, 0.0, 1.0)
    threshold = config.receiver_threshold / 255.0
    softness = max(config.dropout_softness / 255.0, 1e-6)
    p_detect = 1.0 / (1.0 + np.exp(-(hard_intensity - threshold) / softness))
    detected = counter_uniform(n, seed, 5) < p_detect

    # Volume scattering: first event before the hard target.
    p_scatter = 1.0 - np.exp(-config.scatter_rate_m_inv * safe_ranges * density)
    scattered = (counter_uniform(n, seed, 6) < p_scatter) & valid
    scatter_u = np.clip(counter_uniform(n, seed, 7), 1e-7, 1 - 1e-7)
    rate = np.maximum(config.scatter_rate_m_inv * density, 1e-8)
    event_range = -np.log(1.0 - scatter_u * (1.0 - np.exp(-rate * safe_ranges))) / rate
    event_range = np.clip(event_range, config.min_range_m, safe_ranges)

    noisy_range = np.maximum(
        config.min_range_m,
        safe_ranges + _counter_normal(n, seed, (8, 9)) * config.range_noise_std_m,
    )
    chosen_range = np.where(scattered, event_range, noisy_range)
    output[:, :3] = (directions * chosen_range[:, None]).astype(np.float32)

    scatter_intensity = (
        config.backscatter_gain / 255.0
        * density
        * np.exp(-2.0 * config.beta_m_inv * event_range)
        / (1.0 + 0.015 * event_range**2)
    )
    chosen_intensity = np.where(scattered, scatter_intensity, hard_intensity)
    output[:, 3] = np.clip(chosen_intensity * intensity_scale, 0, intensity_scale)

    keep = valid & (scattered | detected)
    output = output[keep]
    summary = {
        "config": asdict(config),
        "seed": int(seed),
        "frame_time": float(frame_time),
        "input_points": int(n),
        "output_points": int(len(output)),
        "retention": float(len(output) / n),
        "hard_target_dropped": int((valid & ~detected & ~scattered).sum()),
        "early_returns": int((valid & scattered).sum()),
        "mean_density": float(density[valid].mean()) if valid.any() else 0.0,
        "mean_transmittance": float(transmittance[valid].mean()) if valid.any() else 0.0,
    }
    return output, summary


__all__ = [
    "DEFAULT_CONFIGS",
    "LidarWeatherConfig",
    "SharedWeatherField4D",
    "counter_uniform",
    "load_configs",
    "simulate_lidar_weather",
]
