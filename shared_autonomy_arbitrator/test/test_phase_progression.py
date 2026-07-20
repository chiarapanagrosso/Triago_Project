"""Regression tests for trajectory phase progression near the skill goal."""

from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from shared_autonomy_arbitrator.arbitrator_node import SharedAutonomyArbitrator


def _node(*, forward_only=True, window=20):
    node = SharedAutonomyArbitrator.__new__(SharedAutonomyArbitrator)
    node.phase_forward_only = forward_only
    node.nearest_search_window = window
    node.orientation_weight = 0.0
    return node


def _context(*, previous, active_length):
    return SimpleNamespace(
        j_prev=previous,
        policy_j_prev=previous,
        n_active=active_length,
        mu_t=None,
        mu_t_ori=None,
        has_orientation=False,
        terminal_target_locked=False,
        arm='right',
    )


def _straight_path(length=101):
    return np.column_stack((
        np.linspace(0.0, 1.0, length),
        np.zeros(length),
        np.zeros(length),
    ))


def test_blending_phase_cannot_rewind_when_operator_adjusts_near_goal():
    trajectory = _straight_path()
    ctx = _context(previous=95, active_length=len(trajectory))

    # The operator/reference moved geometrically backward along the path while
    # refining the grasp.  Projection alone would select index 85.
    phase = _node(forward_only=True)._find_nearest_point(
        ctx, trajectory[85], mu_t=trajectory)

    assert phase == 95
    assert ctx.j_prev == 95


def test_blending_phase_stays_at_endpoint_without_wrapping():
    trajectory = _straight_path()
    ctx = _context(previous=100, active_length=len(trajectory))

    phase = _node(forward_only=True)._find_nearest_point(
        ctx, trajectory[80], mu_t=trajectory)
    target = min(phase + 5, ctx.n_active - 1)

    assert phase == 100
    assert target == 100


def test_endpoint_orientation_target_does_not_roll_back_with_position_phase():
    trajectory = _straight_path()
    orientation = np.column_stack((
        np.zeros(len(trajectory)),
        np.zeros(len(trajectory)),
        np.linspace(0.0, 1.0, len(trajectory)),
    ))
    ctx = _context(previous=100, active_length=len(trajectory))
    ctx.has_orientation = True
    ctx.mu_t_ori = orientation

    phase = _node(forward_only=True)._find_nearest_point(
        ctx, trajectory[85], orientation[85],
        mu_t=trajectory, mu_t_ori=orientation)
    target = min(phase + 5, ctx.n_active - 1)

    assert phase == 100
    np.testing.assert_allclose(orientation[target], orientation[-1])


def test_haptic_policy_phase_uses_the_same_forward_only_guarantee():
    trajectory = _straight_path()
    ctx = _context(previous=95, active_length=len(trajectory))

    phase = _node(forward_only=True)._find_policy_nearest_point(
        ctx, trajectory[85], trajectory)

    assert phase == 95
    assert ctx.policy_j_prev == 95


def test_rewind_remains_available_only_when_explicitly_enabled():
    trajectory = _straight_path()
    ctx = _context(previous=95, active_length=len(trajectory))

    phase = _node(forward_only=False)._find_nearest_point(
        ctx, trajectory[85], mu_t=trajectory)

    assert phase == 85


def _terminal_selector():
    return SimpleNamespace(
        lookahead_steps=3,
        terminal_target_lock_enabled=True,
        terminal_target_lock_radius_m=0.05,
        terminal_target_unlock_radius_m=0.10,
        get_logger=lambda: SimpleNamespace(info=lambda _message: None),
    )


def test_terminal_command_stays_at_exact_goal_while_phase_rewinds_locally():
    trajectory = _straight_path()
    # Samples 91..100 represent an excluded settle tail; the exact goal is at
    # 100 while ordinary look-ahead stops at active sample 90.
    ctx = _context(previous=87, active_length=91)
    selector = _terminal_selector()

    target = SharedAutonomyArbitrator._select_command_target_index(
        selector, ctx, 87, trajectory[96], trajectory)
    assert target == 100
    assert ctx.terminal_target_locked

    # A local final correction may project phase backward, but must not select
    # an earlier position/orientation command sample.
    target = SharedAutonomyArbitrator._select_command_target_index(
        selector, ctx, 72, trajectory[95], trajectory)
    assert target == 100
    assert ctx.terminal_target_locked


def test_terminal_command_unlocks_for_a_deliberate_large_retreat():
    trajectory = _straight_path()
    ctx = _context(previous=87, active_length=91)
    ctx.terminal_target_locked = True
    selector = _terminal_selector()

    target = SharedAutonomyArbitrator._select_command_target_index(
        selector, ctx, 70, trajectory[70], trajectory)

    assert target == 73
    assert not ctx.terminal_target_locked


def test_shortest_quaternion_error_does_not_request_a_full_roll_at_pi():
    q_target = Rotation.from_euler('z', 86.0, degrees=True).as_quat()
    q_current = Rotation.from_euler('z', 181.0, degrees=True).as_quat()

    error = SharedAutonomyArbitrator._shortest_spatial_rotation_error(
        q_target, q_current)

    np.testing.assert_allclose(
        error, np.array([0.0, 0.0, np.deg2rad(-95.0)]), atol=1e-12)


def test_shortest_quaternion_error_is_invariant_to_quaternion_sign():
    q_target = Rotation.from_euler('xyz', [20.0, -15.0, 70.0], degrees=True).as_quat()
    q_current = Rotation.from_euler('xyz', [-10.0, 5.0, 30.0], degrees=True).as_quat()

    positive = SharedAutonomyArbitrator._shortest_spatial_rotation_error(
        q_target, q_current)
    negative = SharedAutonomyArbitrator._shortest_spatial_rotation_error(
        -q_target, q_current)

    np.testing.assert_allclose(positive, negative, atol=1e-12)
