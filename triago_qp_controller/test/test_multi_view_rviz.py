"""Regression tests for the three-window RViz launch configuration."""

from pathlib import Path

import pytest
import yaml


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ('filename', 'geometry'),
    (
        (
            'rviz2.conf.rviz',
            {'X': 0, 'Y': 0, 'Width': 960, 'Height': 1080},
        ),
        (
            'rviz2.table_side.rviz',
            {'X': 960, 'Y': 0, 'Width': 960, 'Height': 540},
        ),
        (
            'rviz2.object_front.rviz',
            {'X': 960, 'Y': 540, 'Width': 960, 'Height': 540},
        ),
    ),
)
def test_view_configs_tile_a_1920_by_1080_screen(filename, geometry):
    config = yaml.safe_load((PACKAGE_ROOT / 'rviz' / filename).read_text())

    assert {
        key: config['Window Geometry'][key] for key in geometry
    } == geometry


@pytest.mark.parametrize('filename', ('robot.launch.py', 'simulation.launch.py'))
def test_real_and_simulation_launch_all_three_views(filename):
    launch_source = (PACKAGE_ROOT / 'launch' / filename).read_text()

    assert "'multi_view_rviz'" in launch_source
    assert "default_value='true'" in launch_source
    assert "'rviz2.table_side.rviz'" in launch_source
    assert "'rviz2.object_front.rviz'" in launch_source
    assert "name='rviz2_table_side'" in launch_source
    assert "name='rviz2_object_front'" in launch_source
