"""Regression tests for the vector field's shared terminal target lock."""
from types import SimpleNamespace

import numpy as np

from shared_autonomy_arbitrator.policy_field_arbitrator import (
    SharedAutonomyArbitrator,
)


def _node(*, window=1):
    node = SharedAutonomyArbitrator.__new__(SharedAutonomyArbitrator)
    node.nearest_search_window = window
    node.phase_forward_only = False
    return node


def _trajectory():
    # Samples 0..5 are active; 6..7 emulate the converged settle tail.
    active = np.column_stack((
        np.linspace(0.0, 1.0, 6),
        np.zeros(6),
        np.zeros(6),
    ))
    return np.vstack((active, active[-1], active[-1]))


def _context(*, locked, previous=3):
    return SimpleNamespace(
        terminal_target_locked=locked,
        policy_j_prev=previous,
        n_active=6,
    )


def test_terminal_lock_uses_exact_goal_anchor_and_final_active_tangent():
    trajectory = _trajectory()
    ctx = _context(locked=True, previous=3)

    anchor, tangent, confidence = (
        _node()._select_policy_geometry_indices(
            ctx, trajectory[1], trajectory))

    assert anchor == len(trajectory) - 1
    assert tangent == ctx.n_active - 1
    assert confidence == ctx.n_active - 1
    # The independent raw-operator phase is frozen while the shared terminal
    # target lock is active; grasp corrections cannot make it oscillate.
    assert ctx.policy_j_prev == 3
    assert ctx._policy_terminal_locked_last_tick


def test_terminal_unlock_reseeds_policy_projection_globally():
    trajectory = _trajectory()
    ctx = _context(locked=True, previous=5)
    node = _node(window=1)

    node._select_policy_geometry_indices(ctx, trajectory[-1], trajectory)
    ctx.terminal_target_locked = False

    # A stale local search around index 5 could only return 4..5. Resetting the
    # phase on unlock allows the current raw operator pose to project to 1.
    anchor, tangent, confidence = node._select_policy_geometry_indices(
        ctx, trajectory[1], trajectory)

    assert (anchor, tangent, confidence) == (1, 1, 1)
    assert ctx.policy_j_prev == 1
    assert not ctx._policy_terminal_locked_last_tick


def test_unlocked_policy_keeps_its_independent_raw_operator_phase():
    trajectory = _trajectory()
    ctx = _context(locked=False, previous=3)

    anchor, tangent, confidence = (
        _node(window=2)._select_policy_geometry_indices(
            ctx, trajectory[2], trajectory))

    assert (anchor, tangent, confidence) == (2, 2, 2)
    assert ctx.policy_j_prev == 2
