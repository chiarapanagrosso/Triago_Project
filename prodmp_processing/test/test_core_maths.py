"""Stage 1 checks: the core ProDMP maths against a step-by-step simulation.

No demonstrations and no ROS are involved here -- only synthetic, known
weights on one or several degrees of freedom. Tolerances were set from a
scratch run of the same checks (recorded in the Stage 1 proposal / build log)
with headroom, not tuned to make the tests pass.
"""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from prodmp_processing.core.phase import phase, forcing_basis
from prodmp_processing.core.position_basis import PositionBasis, complementary
from prodmp_processing.core.boundary import position, velocity, position_terms
from prodmp_processing.core.distribution import trajectory_distribution

ALPHA = 25.0
ALPHA_X = 3.0
N_BASIS = 25
RNG = np.random.default_rng(0)


def _random_weights(basis, bend_m=0.15):
    """Random nudge weights scaled so the resulting bend is about bend_m."""
    w = RNG.normal(0.0, 1.0, basis.n_basis)
    peak = np.abs(basis.Phi[:, :N_BASIS] @ w).max()
    return w * (bend_m / peak)


def _simulate(tau, t_b, y_b, dy_b, w, g, t_eval, centres, widths):
    """Brute-force step-by-step integration of Li/Ijspeert Eq. 1-2 (no shortcuts)."""
    beta = ALPHA / 4.0

    def rhs(t, state):
        y, dy = state
        f = (forcing_basis(phase(np.array([t]), tau, ALPHA_X), centres, widths) @ w)[0]
        ddy = (ALPHA * (beta * (g - y) - tau * dy) + f) / tau ** 2
        return [dy, ddy]

    sol = solve_ivp(rhs, (t_b, t_eval[-1]), [y_b, dy_b], t_eval=t_eval,
                     method="DOP853", rtol=1e-12, atol=1e-14)
    return sol.y[0], sol.y[1]


@pytest.mark.parametrize("tau", [1.0, 30.0])
def test_position_table_matches_simulation(tau):
    """The precomputed table must reproduce a from-scratch simulation, and the
    error must shrink like the trapezoid rule's (~100x per 10x finer grid)."""
    basis_ref = PositionBasis(tau, ALPHA, ALPHA_X, N_BASIS, t_end=3 * tau, points_per_tau=100000)
    w = _random_weights(basis_ref)
    g = 0.30
    t = np.linspace(0.0, tau, 401)
    y_sim, _ = _simulate(tau, 0.0, 0.0, 0.0, w, g, t, basis_ref.centres, basis_ref.widths)

    errors = []
    for ppt in (1000, 10000, 100000):
        basis = PositionBasis(tau, ALPHA, ALPHA_X, N_BASIS, t_end=3 * tau, points_per_tau=ppt)
        y = position(basis, t, 0.0, 0.0, 0.0, np.r_[w, g])
        errors.append(np.abs(y - y_sim).max())

    assert errors[-1] < 5e-8, f"finest-grid error {errors[-1]*1e6:.4f} um exceeds 0.05 um"
    assert errors[0] / errors[1] > 50, "10x finer grid should cut error by >50x"
    assert errors[1] / errors[2] > 50, "10x finer grid should cut error by >50x"


@pytest.mark.parametrize("tau", [1.0, 30.0])
@pytest.mark.parametrize("frac", [0.3, 0.9])
def test_replanning_matches_start_state_and_simulation(tau, frac):
    """Starting from an arbitrary off-path state must hit that state exactly
    and track a from-scratch simulation continued from the same state."""
    basis = PositionBasis(tau, ALPHA, ALPHA_X, N_BASIS, t_end=3 * tau, points_per_tau=100000)
    w = _random_weights(basis)
    g = 0.30
    t_full = np.linspace(0.0, tau, 401)
    y_nom, dy_nom = _simulate(tau, 0.0, 0.0, 0.0, w, g, t_full, basis.centres, basis.widths)

    t_b = frac * tau
    y_b = float(np.interp(t_b, t_full, y_nom)) + 0.05  # 5 cm off the nominal path
    dy_b = float(np.interp(t_b, t_full, dy_nom)) + 0.1 / tau

    y_start = position(basis, np.array([t_b]), t_b, y_b, dy_b, np.r_[w, g])[0]
    assert y_start == pytest.approx(y_b, abs=1e-9)

    t2 = np.linspace(t_b, tau, 301)
    y_sim, _ = _simulate(tau, t_b, y_b, dy_b, w, g, t2, basis.centres, basis.widths)
    y = position(basis, t2, t_b, y_b, dy_b, np.r_[w, g])
    assert np.abs(y - y_sim).max() < 1e-7


@pytest.mark.parametrize("tau", [1.0, 30.0])
def test_velocity_matches_boundary_and_simulation(tau):
    """The velocity formula must reproduce the boundary speed exactly and
    match a from-scratch simulation of dy/dt."""
    basis = PositionBasis(tau, ALPHA, ALPHA_X, N_BASIS, t_end=3 * tau, points_per_tau=30000)
    w = _random_weights(basis)
    g = 0.30
    t_b, y_b, dy_b = 0.4 * tau, 0.12, 0.3 / tau

    v_start = velocity(basis, np.array([t_b]), t_b, y_b, dy_b, np.r_[w, g])[0]
    assert v_start == pytest.approx(dy_b, abs=1e-9)

    t2 = np.linspace(t_b, tau, 301)
    _, dy_sim = _simulate(tau, t_b, y_b, dy_b, w, g, t2, basis.centres, basis.widths)
    v = velocity(basis, t2, t_b, y_b, dy_b, np.r_[w, g])
    assert np.abs(v - dy_sim).max() < 1e-5


@pytest.mark.parametrize("tau", [1.0, 30.0])
def test_rubber_band_alone_converges_without_overshoot(tau):
    """With every nudge at zero, the path must never pass the goal and must
    land within 0.5 mm of it by three durations (Ijspeert critical damping)."""
    basis = PositionBasis(tau, ALPHA, ALPHA_X, N_BASIS, t_end=3 * tau, points_per_tau=10000)
    g, y0 = 0.30, 0.0
    w_g = np.r_[np.zeros(N_BASIS), g]
    t = np.linspace(0.0, 3 * tau, 600)
    y = position(basis, t, 0.0, y0, 0.0, w_g)

    assert y.max() <= g + 1e-6, "critically damped band must not overshoot the goal"
    assert abs(y[-1] - g) < 5e-4


@pytest.mark.parametrize("tau", [1.0, 30.0])
def test_with_nudges_reaches_goal_within_three_durations(tau):
    """With active nudges the path may still be short of the goal at t = tau
    (the phase has not fully decayed), but must be within 0.5 mm by 3 tau."""
    basis = PositionBasis(tau, ALPHA, ALPHA_X, N_BASIS, t_end=3 * tau, points_per_tau=10000)
    w = _random_weights(basis)
    g = 0.30
    y_3tau = position(basis, np.array([3 * tau]), 0.0, 0.0, 0.0, np.r_[w, g])[0]
    assert abs(y_3tau - g) < 5e-4


def test_shape_is_invariant_to_duration():
    """The same movement at two different durations, compared at the same
    fraction of progress, must trace the same shape (tau only rescales time)."""
    basis_1s = PositionBasis(1.0, ALPHA, ALPHA_X, N_BASIS, t_end=3.0, points_per_tau=100000)
    w = _random_weights(basis_1s)
    g = 0.30
    basis_30s = PositionBasis(30.0, ALPHA, ALPHA_X, N_BASIS, t_end=90.0, points_per_tau=100000)

    s = np.linspace(0.0, 1.0, 201)
    y_1s = position(basis_1s, s, 0.0, 0.0, 0.0, np.r_[w, g])
    y_30s = position(basis_30s, s * 30.0, 0.0, 0.0, 0.0, np.r_[w, g])
    assert np.abs(y_1s - y_30s).max() < 1e-8


def test_distribution_matches_monte_carlo():
    """The closed-form mean and covariance (Eqs. 16-17) must match the mean
    and covariance of trajectories sampled from the weight distribution."""
    tau, n_dof = 30.0, 3
    basis = PositionBasis(tau, ALPHA, ALPHA_X, N_BASIS, t_end=tau, points_per_tau=30000)
    t = np.linspace(0.0, tau, 60)
    n_w = n_dof * (N_BASIS + 1)

    a = RNG.normal(0.0, 1.0, (n_w, n_w))
    sigma = a @ a.T
    _, _, h = position_terms(basis, t, 0.0)
    h_all = np.kron(np.eye(n_dof), h)
    scale = 0.04 / np.sqrt(np.diag(h_all @ sigma @ h_all.T).max())
    sigma *= scale ** 2
    mu = RNG.normal(0.0, 1.0, n_w) * 5.0
    y_b = np.array([0.4, 0.2, 0.7])
    dy_b = np.zeros(3)

    mean, cov = trajectory_distribution(basis, t, 0.0, y_b, dy_b, mu, sigma)

    n_samples = 20000
    samples = RNG.multivariate_normal(mu, sigma, n_samples)
    xi1, xi2, _ = position_terms(basis, t, 0.0)
    trajectories = np.stack([
        np.concatenate([
            xi1 * y_b[d] + xi2 * dy_b[d] + h @ s[d * (N_BASIS + 1):(d + 1) * (N_BASIS + 1)]
            for d in range(n_dof)
        ])
        for s in samples
    ])

    assert np.abs(trajectories.mean(axis=0) - mean).max() < 1.5e-3
    assert np.abs(trajectories.std(axis=0) - np.sqrt(np.diag(cov))).max() < 1e-3
    mc_cov = np.cov(trajectories.T)
    assert np.abs(mc_cov - cov).max() / np.abs(cov).max() < 0.05
    assert np.sqrt(np.diag(cov))[0] == pytest.approx(0.0, abs=1e-9), \
        "the band must be zero-width at the boundary instant t_b"
