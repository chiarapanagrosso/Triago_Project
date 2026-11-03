"""Regression tests for the standard Gazebo/RViz window tiling.

Gazebo's window geometry is seeded from SAVED_LAYOUT in window_layout.py at
launch time (see write_gazebo_gui_ini()). RViz2 windows are loaded with -d
pointing straight at their .rviz file in triago_qp_controller/rviz/ (the
installed share/ copy, no per-launch temp copy) -- their Window Geometry is
whatever is baked into that file directly, edited and saved like any other
RViz display setting, so it isn't asserted here. compute_layout() is the
formula SAVED_LAYOUT originally came from; it's exercised here for its own
sake (screens of other sizes) but isn't what the launch files use by
default.
"""

import sys
from pathlib import Path

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / 'launch'))

from window_layout import SAVED_LAYOUT, compute_layout, saved_layout  # noqa: E402


def test_saved_layout_matches_the_frozen_snapshot():
    assert saved_layout() == SAVED_LAYOUT
    # saved_layout() must hand back a copy, not the module-level dict itself,
    # so a caller mutating its copy can't corrupt the shared default.
    assert saved_layout() is not SAVED_LAYOUT


@pytest.mark.parametrize('screen_size', ((1920, 1080), (2560, 1440), (1921, 1081), (3840, 2160)))
def test_formula_bottom_row_always_covers_the_full_screen_width(screen_size):
    layout = compute_layout(screen_size)
    width, _ = screen_size

    bottom_width = (
        layout['rviz_main'][2]
        + layout['rviz_left_arm'][2]
        + layout['rviz_right_arm'][2]
    )
    assert bottom_width == width

    top_width = layout['gazebo'][2] + layout['camera'][2]
    assert top_width == width


def test_formula_bottom_row_is_split_half_quarter_quarter():
    layout = compute_layout((1920, 1080))

    assert layout['rviz_main'][2] == layout['rviz_left_arm'][2] * 2
    assert layout['rviz_left_arm'][2] == layout['rviz_right_arm'][2]


@pytest.mark.parametrize('filename', ('robot.launch.py', 'simulation.launch.py'))
def test_real_and_simulation_launch_all_four_views(filename):
    launch_source = (PACKAGE_ROOT / 'launch' / filename).read_text()

    assert "'multi_view_rviz'" in launch_source
    assert "default_value='true'" in launch_source
    assert "'rviz2.left_arm.rviz'" in launch_source
    assert "'rviz2.right_arm.rviz'" in launch_source
    assert "'rviz2.image_view.rviz'" in launch_source
    assert "name='rviz2_left_arm'" in launch_source
    assert "name='rviz2_right_arm'" in launch_source
    assert "name='rviz2_image_view'" in launch_source
    # Both point -d straight at the installed rviz/ dir, not a patched
    # temp copy -- no temp-file helper should be imported or called.
    assert 'write_tiled_rviz_configs' not in launch_source
    assert 'tempfile' not in launch_source


def test_simulation_launch_seeds_gazebo_window_geometry():
    launch_source = (PACKAGE_ROOT / 'launch' / 'simulation.launch.py').read_text()

    assert 'from window_layout import' in launch_source
    assert 'saved_layout()' in launch_source
    assert 'write_gazebo_gui_ini' in launch_source


def test_robot_launch_has_no_gazebo_and_no_window_layout_dependency():
    # robot.launch.py runs on real hardware -- no Gazebo pane, so it has no
    # reason to depend on window_layout.py at all any more.
    launch_source = (PACKAGE_ROOT / 'launch' / 'robot.launch.py').read_text()

    assert 'window_layout' not in launch_source
