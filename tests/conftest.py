from pathlib import Path

import pytest

from laws.synthetic import make_scene

HEIGHT, WIDTH = 120, 180
CAMERAS = (0, 1, 2)


@pytest.fixture(scope="session")
def scene(tmp_path_factory) -> Path:
    return make_scene(tmp_path_factory.mktemp("scene"), frames=2, width=WIDTH, height=HEIGHT)
