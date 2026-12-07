import numpy as np
import torch

from laws.particles import ParticleWeather
from laws.support import GroundHeightField, LidarSupport, OccupiedVoxelSet


def test_ground_height_follows_terrain():
    x = np.linspace(0, 40, 4000)
    y = np.tile(np.linspace(-10, 10, 40), 100)
    ground = np.column_stack([x, y, 0.05 * x]).astype(np.float32)
    field = GroundHeightField(ground, cell_size=1.0)
    query = torch.tensor([[1.0, 0.0, 5.0], [39.0, 0.0, 5.0]])
    z = field.query_z(query)
    assert z[0] < 0.2 and z[1] > 1.8


def test_occupied_voxels():
    block = np.random.default_rng(0).uniform(0, 1, (500, 3)).astype(np.float32)
    voxels = OccupiedVoxelSet(block, voxel_size=0.4)
    free = voxels.free_mask(torch.tensor([[0.5, 0.5, 0.5], [5.0, 5.0, 5.0]]))
    assert free.tolist() == [False, True]


def test_lidar_support_from_scene(scene):
    support = LidarSupport(scene, timesteps=[0, 1], snow=True)
    assert support.ground.is_valid() and support.occupied.is_valid()
    assert support.deposition is not None


def test_particles_stay_above_ground_and_outside_obstacles(scene):
    torch.manual_seed(0)
    n = 3000
    weather = ParticleWeather(
        {"wind_speed": [0.05, 0.0, 0.0], "wind_motion_scale": 1.0},
        "snowy", n, fall_speed=0.4, device="cpu",
    )
    positions = torch.rand(n, 3) * torch.tensor([40.0, 30.0, 8.0]) + torch.tensor([5.0, -15.0, 0.0])
    positions = weather.attach_support(scene, [0, 1], positions)
    occupied = ~weather.support.occupied.free_mask(positions)
    assert occupied.float().mean() < 0.01

    for _ in range(20):
        positions = weather.advance(positions, z_up=True)
    ground_z = weather.support.ground.query_z(positions)
    assert (positions[:, 2] > ground_z).all()
    assert weather.support.deposition.count() > 0
    deposits = weather.deposits("cpu")
    assert deposits["_means"].shape[1] == 3 and deposits["_quats"].shape[1] == 4
