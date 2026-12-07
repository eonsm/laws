import numpy as np

from laws.lidar_weather import (
    DEFAULT_CONFIGS,
    SharedWeatherField4D,
    load_configs,
    simulate_lidar_weather,
)


def synthetic_sweep(n=2048):
    rng = np.random.default_rng(7)
    xyz = rng.normal(size=(n, 3))
    xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)
    xyz *= rng.uniform(2.0, 80.0, size=(n, 1))
    intensity = rng.uniform(5.0, 255.0, size=(n, 1))
    return np.hstack([xyz, intensity]).astype(np.float32)


def test_deterministic_and_finite():
    points = synthetic_sweep()
    a, meta_a = simulate_lidar_weather(points, DEFAULT_CONFIGS["fog"], seed=11, frame_time=3)
    b, meta_b = simulate_lidar_weather(points, DEFAULT_CONFIGS["fog"], seed=11, frame_time=3)
    assert np.array_equal(a, b)
    assert meta_a == meta_b
    assert np.isfinite(a).all()
    assert 0 < len(a) <= len(points)


def test_field_does_not_depend_on_query_order():
    field = SharedWeatherField4D(DEFAULT_CONFIGS["rain"], seed=5)
    xyz = synthetic_sweep(64)[:, :3]
    np.testing.assert_allclose(field.density(xyz, 2), field.density(xyz[::-1], 2)[::-1])


def test_weather_degrades_the_sweep():
    points = synthetic_sweep()
    for weather, config in DEFAULT_CONFIGS.items():
        output, meta = simulate_lidar_weather(points, config, seed=23)
        assert meta["mean_transmittance"] < 1.0, weather
        assert meta["early_returns"] + meta["hard_target_dropped"] > 0, weather
        assert len(output) <= len(points)


def test_yaml_overrides(tmp_path):
    path = tmp_path / "lidar.yaml"
    path.write_text("fog:\n  beta_m_inv: 0.05\n")
    configs = load_configs(path)
    assert configs["fog"].beta_m_inv == 0.05
    assert configs["fog"].scatter_rate_m_inv == DEFAULT_CONFIGS["fog"].scatter_rate_m_inv
    assert configs["rain"] == DEFAULT_CONFIGS["rain"]
