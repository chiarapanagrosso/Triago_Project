import numpy as np

from prodmp_processing.online.quaternion import _rotvec_to_quat
from shared_autonomy_arbitrator.path_geometry import (
    arc_length_lookahead_index,
    trajectory_angular_tangent_and_speed,
    trajectory_tangent_and_speed,
)


def _q_from_rotvec(rv):
    return _rotvec_to_quat(np.asarray(rv, dtype=float))


def test_angular_tangent_tracks_constant_z_rotation():
    trajectory = np.column_stack([
        np.zeros(7), np.zeros(7), np.linspace(0.0, 0.6, 7)])
    tangent, speed = trajectory_angular_tangent_and_speed(
        trajectory, np.array([0.0, 0.0, 0.0, 1.0]),
        index=3, dt=0.1, half_window=2, active_length=len(trajectory))
    np.testing.assert_allclose(tangent, [0.0, 0.0, 1.0], atol=1e-10)
    assert np.isclose(speed, 1.0, atol=1e-10)


def test_arc_length_lookahead_bounds_target_in_metres():
    # 1 mm per sample: 2 cm look-ahead is 20 samples.
    cumulative = np.arange(101) * 0.001
    assert arc_length_lookahead_index(cumulative, 10, 0.02, 100) == 30
    # Clamped to the active endpoint.
    assert arc_length_lookahead_index(cumulative, 90, 0.02, 95) == 95
    # Disabled distance keeps the index.
    assert arc_length_lookahead_index(cumulative, 10, 0.0, 100) == 10
    # A path that starts at rest: flat cumulative arc has no sample within range.
    flat = np.concatenate([np.zeros(50), np.arange(51) * 0.01])
    assert arc_length_lookahead_index(flat, 0, 0.02, 100) == 52


# ------------------------------------------- tangent degeneracy floor (min_speed)
#
# 2026-09-28: at low-covariance points (start/goal), per-sample motion can be
# a few microns/microradians -- not exactly zero, so the old check
# (distance/speed < 1e-12) let it through as a "genuine" but noise-dominated
# unit direction, rendered by the vector_field renderer at its HIGHEST gain
# (robot_confidence peaks exactly there too). Reported as the device
# rotating almost at random. min_speed makes "too slow to trust" explicit.

def test_linear_tangent_below_min_speed_is_treated_as_unknown():
    # 1 micron over a 0.2 s window: a real, nonzero, but physically
    # meaningless direction at this scale.
    trajectory = np.zeros((21, 3))
    trajectory[:, 0] = np.linspace(0.0, 1e-6, 21)
    tangent, speed = trajectory_tangent_and_speed(
        trajectory, index=10, dt=0.01, half_window=10, active_length=21,
        min_speed=0.005)   # 5 mm/s floor
    np.testing.assert_allclose(tangent, np.zeros(3))
    assert 0.0 < speed < 0.005


def test_linear_tangent_above_min_speed_is_unaffected():
    trajectory = np.zeros((21, 3))
    trajectory[:, 0] = np.linspace(0.0, 0.1, 21)   # a real 0.1 m move
    tangent, speed = trajectory_tangent_and_speed(
        trajectory, index=10, dt=0.01, half_window=10, active_length=21,
        min_speed=0.005)
    np.testing.assert_allclose(tangent, [1.0, 0.0, 0.0])
    assert speed > 0.005


def test_linear_min_speed_defaults_to_the_original_exactly_zero_behaviour():
    trajectory = np.zeros((21, 3))
    trajectory[:, 0] = np.linspace(0.0, 1e-6, 21)
    tangent, _speed = trajectory_tangent_and_speed(
        trajectory, index=10, dt=0.01, half_window=10, active_length=21)
    np.testing.assert_allclose(tangent, [1.0, 0.0, 0.0])   # unaffected, min_speed=0.0


def test_angular_tangent_below_min_speed_is_treated_as_unknown():
    # A tiny rotation (1e-6 rad) over the window -- noise-scale, not signal.
    trajectory = np.zeros((7, 3))
    trajectory[:, 2] = np.linspace(0.0, 1e-6, 7)
    tangent, speed = trajectory_angular_tangent_and_speed(
        trajectory, np.array([0.0, 0.0, 0.0, 1.0]),
        index=3, dt=0.1, half_window=2, active_length=len(trajectory),
        min_speed=0.05)   # ~3 deg/s floor
    np.testing.assert_allclose(tangent, np.zeros(3))
    assert 0.0 < speed < 0.05


def test_angular_tangent_above_min_speed_is_unaffected():
    trajectory = np.zeros((7, 3))
    trajectory[:, 2] = np.linspace(0.0, 0.6, 7)   # matches the existing test above
    tangent, speed = trajectory_angular_tangent_and_speed(
        trajectory, np.array([0.0, 0.0, 0.0, 1.0]),
        index=3, dt=0.1, half_window=2, active_length=len(trajectory),
        min_speed=0.05)
    np.testing.assert_allclose(tangent, [0.0, 0.0, 1.0], atol=1e-9)
    assert speed > 0.05


# ------------------------------------- operator-velocity low-pass filter
