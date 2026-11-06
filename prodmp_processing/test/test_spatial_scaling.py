"""Stage 2 checks: rotation-based spatial scaling (Cai & Liu 2023, Sec. 2.2)
against a step-by-step simulation of the coupled 3-axis equation, and against
the naive per-axis alternative it replaces.

Tolerances come from a scratch run of the same checks (recorded in the Stage 2
proposal / build log) with headroom, not tuned to make the tests pass.
"""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from prodmp_processing.core.phase import phase, forcing_basis
from prodmp_processing.core.position_basis import PositionBasis
from prodmp_processing.core.boundary import position_terms
from prodmp_processing.core.spatial_scaling import unit_direction, rotation_matrix, scaling, scaled_position

ALPHA = 25.0
ALPHA_X = 3.0
N_BASIS = 25
RNG = np.random.default_rng(2)


def _random_unit_vector():
    v = RNG.normal(size=3)
    return v / np.linalg.norm(v)


def test_rotation_matrix_maps_direction_and_is_orthogonal():
    """Over many random direction pairs, R must map n_from exactly onto n_to
    and be a proper rotation (orthogonal, determinant +1)."""
    for _ in range(2000):
        n_from, n_to = _random_unit_vector(), _random_unit_vector()
        r = rotation_matrix(n_from, n_to)
        assert np.linalg.norm(r @ n_from - n_to) < 1e-9
        assert np.abs(r.T @ r - np.eye(3)).max() < 1e-9
        assert np.linalg.det(r) == pytest.approx(1.0, abs=1e-9)


def test_rotation_matrix_is_reflection_at_180_degrees():
    """Cai & Liu Eq. 7 as written: R = -I when the directions are opposite,
    a reflection (determinant -1), not a rotation. Not special-cased away."""
    n_from = np.array([1.0, 0.0, 0.0])
    r = rotation_matrix(n_from, -n_from)
    assert np.allclose(r, -np.eye(3))
    assert np.linalg.det(r) == pytest.approx(-1.0)


def test_scaling_is_identity_when_goal_unchanged():
    """Reusing a shape at its own start and goal must not alter it."""
    start, goal = np.array([0.1, 0.2, 0.3]), np.array([0.4, 0.1, 0.5])
    gamma, r = scaling(start, goal, start, goal)
    assert gamma == pytest.approx(1.0)
    assert np.allclose(r, np.eye(3), atol=1e-9)


def test_naive_per_axis_scaling_blows_up_where_rotation_based_does_not():
    """The failure Cai & Liu's method exists to avoid: a nominal reach nearly
    flat on one axis makes naive per-axis scaling explode or divide by zero,
    while gamma stays a bounded, sane number."""
    start_d, goal_d = np.array([0.0, 0.0, 0.0]), np.array([0.30, 1e-4, 0.0])
    start, goal = np.array([0.0, 0.0, 0.0]), np.array([0.30, 0.20, 0.0])
    with np.errstate(divide="ignore", invalid="ignore"):
        naive_ratio = (goal - start) / (goal_d - start_d)
    assert naive_ratio[1] > 100, "the y-axis ratio should blow up on a near-zero nominal span"
    assert np.isnan(naive_ratio[2]), "0/0 on the untouched z axis should be undefined, not silently 0 or 1"

    gamma, _ = scaling(start_d, goal_d, start, goal)
    assert 0.5 < gamma < 2.0, "the rotation-based scale factor should stay a sane, bounded ratio"


def test_scaled_position_matches_coupled_simulation():
    """The closed form with gamma*R applied must match a from-scratch
    simulation of the true coupled 3-axis equation (build-log Sec. 6)."""
    tau = 30.0
    basis = PositionBasis(tau, ALPHA, ALPHA_X, N_BASIS, t_end=tau, points_per_tau=100000)
    weights = RNG.normal(0.0, 1.0, (3, N_BASIS))
    for axis in range(3):
        peak = np.abs(basis.Phi[:, :N_BASIS] @ weights[axis]).max()
        weights[axis] *= 0.10 / peak

    start_d, goal_d = np.zeros(3), np.array([0.30, 0.0, 0.0])
    start, goal = np.zeros(3), np.array([0.20, 0.25, 0.05])
    gamma, r = scaling(start_d, goal_d, start, goal)
    gr = gamma * r
    beta = ALPHA / 4.0

    def rhs(t, state):
        y, dy = state[:3], state[3:]
        push = np.array([(forcing_basis(phase(np.array([t]), tau, ALPHA_X),
                                         basis.centres, basis.widths) @ weights[a])[0]
                          for a in range(3)])
        force = gr @ push
        ddy = (ALPHA * (beta * (goal - y) - tau * dy) + force) / tau ** 2
        return np.r_[dy, ddy]

    t = np.linspace(0.0, tau, 301)
    sol = solve_ivp(rhs, (0.0, tau), np.r_[start, np.zeros(3)], t_eval=t,
                     method="DOP853", rtol=1e-12, atol=1e-14)
    y_sim = sol.y[:3].T

    y_closed = scaled_position(basis, t, 0.0, start, np.zeros(3), weights, goal, gamma, r)
    assert np.linalg.norm(y_closed - y_sim, axis=1).max() < 1e-6


def test_boundary_condition_preserved_under_scaling():
    """Rotating and scaling the nudges must not disturb the exact start state:
    the bracket they multiply is zero at t_b regardless of gamma, R."""
    tau = 30.0
    basis = PositionBasis(tau, ALPHA, ALPHA_X, N_BASIS, t_end=3 * tau, points_per_tau=10000)
    weights = RNG.normal(0.0, 1.0, (3, N_BASIS))
    t_b = 0.4 * tau
    y_b, dy_b = np.array([0.05, 0.03, 0.01]), np.array([0.01, -0.02, 0.0]) / tau
    goal = np.array([0.3, 0.1, 0.0])
    gamma, r = scaling(np.zeros(3), np.array([0.3, 0.0, 0.0]), y_b, goal)

    y_start = scaled_position(basis, np.array([t_b]), t_b, y_b, dy_b, weights, goal, gamma, r)[0]
    assert np.allclose(y_start, y_b, atol=1e-9)


def test_convergence_unaffected_by_rotation():
    """Whatever the rotation, the nudges fade with the phase and only the
    untouched goal term survives, so the path still reaches the new goal."""
    tau = 30.0
    basis = PositionBasis(tau, ALPHA, ALPHA_X, N_BASIS, t_end=3 * tau, points_per_tau=10000)
    weights = RNG.normal(0.0, 1.0, (3, N_BASIS))
    goal = np.array([0.3, 0.1, -0.05])
    gamma, r = scaling(np.zeros(3), np.array([0.3, 0.0, 0.0]), np.zeros(3), goal)

    y_end = scaled_position(basis, np.array([3 * tau]), 0.0, np.zeros(3), np.zeros(3),
                             weights, goal, gamma, r)[0]
    assert np.abs(y_end - goal).max() < 5e-4
