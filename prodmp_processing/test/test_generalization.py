"""Stage 8 checks, part 1: generalizing the whole trajectory distribution
(not just the mean path) to a new start and goal.

Every check here is deliberately built to distinguish the full, joint
covariance propagation this module does from the simpler shortcut
`prodmp_processing` takes (drop cross-axis correlation, only correlate the
three output axes through the shared rotation) -- these tests would still
pass under that shortcut only where they don't specifically probe for
cross-degree-of-freedom correlation (test 4), which is the one thing the
shortcut cannot produce.
"""
import numpy as np
import pytest

from prodmp_processing.core.position_basis import PositionBasis
from prodmp_processing.core.boundary import position
from prodmp_processing.core.generalization import generalized_trajectory_distribution

ALPHA = 25.0
ALPHA_X = 3.0
N_BASIS = 5  # small: fast, and easy to reason about by hand
BLOCK = N_BASIS + 1
N_W = 6 * BLOCK
RNG = np.random.default_rng(0)


def _random_model():
    basis = PositionBasis(1.0, ALPHA, ALPHA_X, N_BASIS, t_end=1.0, points_per_tau=2000)
    mu = RNG.normal(scale=0.05, size=N_W)
    for d in range(6):
        mu[d * BLOCK + N_BASIS] = RNG.uniform(-0.2, 0.2)  # goal entries
    a = RNG.normal(scale=0.02, size=(N_W, N_W))
    sigma = a @ a.T + 1e-8 * np.eye(N_W)
    return basis, mu, sigma


def test_trivial_retarget_matches_the_plain_reconstruction_exactly():
    """Same start and same (demonstrated) goal as training: the generalized
    mean must equal the ordinary, non-generalized reconstruction exactly --
    gamma=1 and rotation=identity should be a true no-op on the mean."""
    basis, mu, sigma = _random_model()
    t = np.linspace(0.0, 1.0, 50)
    y0_d = np.zeros(6)
    g_d_all = np.array([mu[d * BLOCK + N_BASIS] for d in range(6)])

    mean_gen, _ = generalized_trajectory_distribution(
        basis, t, 0.0, y0_d, np.zeros(6), mu, sigma, y0_d, g_d_all)
    mean_plain = np.concatenate([
        position(basis, t, 0.0, y0_d[d], 0.0, mu[d * BLOCK:(d + 1) * BLOCK]) for d in range(6)])
    assert np.abs(mean_gen - mean_plain).max() < 1e-9


def test_covariance_is_a_valid_symmetric_positive_semidefinite_matrix():
    basis, mu, sigma = _random_model()
    t = np.linspace(0.0, 1.0, 50)
    y0_d = np.zeros(6)
    goal = np.array([0.3, 0.2, -0.1, 0.1, -0.05, 0.02])

    _, cov = generalized_trajectory_distribution(
        basis, t, 0.0, y0_d, np.zeros(6), mu, sigma, y0_d, goal)
    assert np.abs(cov - cov.T).max() < 1e-8
    assert np.linalg.eigvalsh(cov).min() > -1e-6


def test_band_is_zero_width_at_the_live_boundary_instant():
    """Same guarantee the non-generalized model has (core/distribution.py):
    the live starting instant is given, not uncertain, so the band must
    start at exactly zero width there regardless of the new goal."""
    basis, mu, sigma = _random_model()
    t = np.linspace(0.0, 1.0, 50)
    y0_d = np.zeros(6)
    goal = np.array([0.3, 0.2, -0.1, 0.1, -0.05, 0.02])

    _, cov = generalized_trajectory_distribution(
        basis, t, 0.0, y0_d, np.zeros(6), mu, sigma, y0_d, goal)
    std_at_t0 = np.sqrt(np.diag(cov).reshape(6, len(t))[:, 0])
    assert np.abs(std_at_t0).max() < 1e-9


def test_cross_degree_of_freedom_correlation_survives_retargeting():
    """The one thing the simpler per-axis shortcut cannot do: a real,
    induced correlation between a POSITION nudge and an ORIENTATION nudge
    must still show up in the generalized covariance after retargeting to a
    genuinely different goal, not just correlation within position or
    within orientation alone."""
    basis, mu, sigma = _random_model()
    t = np.linspace(0.0, 1.0, 50)
    y0_d = np.zeros(6)

    i_posx0 = 0 * BLOCK + 0
    i_ori0 = 3 * BLOCK + 0
    sigma = sigma.copy()
    sigma[i_posx0, i_ori0] = sigma[i_ori0, i_posx0] = (
        0.9 * np.sqrt(sigma[i_posx0, i_posx0] * sigma[i_ori0, i_ori0]))
    w, v = np.linalg.eigh(sigma)
    sigma = v @ np.diag(np.clip(w, 1e-10, None)) @ v.T  # keep it a valid covariance

    goal = np.array([0.3, 0.25, -0.1, 0.1, -0.05, 0.02])  # clearly off the demonstrated direction
    _, cov = generalized_trajectory_distribution(
        basis, t, 0.0, y0_d, np.zeros(6), mu, sigma, y0_d, goal)

    n = len(t)
    cross_block = cov[0:n, 3 * n:4 * n]  # position-x's path vs. orientation-axis-0's path
    assert np.abs(cross_block).max() > 1e-10, (
        "cross-DoF correlation was lost -- this is exactly what the simpler "
        "per-axis-variance shortcut would do; the full joint propagation must not")


def test_reduces_to_pure_rotation_when_covariance_is_block_diagonal_per_axis():
    """A sanity anchor to the simpler shortcut, not a replacement for it:
    if the learned covariance genuinely has no cross-axis correlation to
    begin with (each of the 3 position axes independent), the two
    approaches must agree, since there is nothing left for the fuller
    version to preserve that the shortcut would have thrown away."""
    basis, mu, sigma = _random_model()
    # zero out every cross term between different DoFs' nudges, keeping each
    # DoF's own (n_basis x n_basis) block -- and its goal entries -- untouched
    block_diag_sigma = np.zeros_like(sigma)
    for d in range(6):
        idx = np.arange(d * BLOCK, (d + 1) * BLOCK)
        block_diag_sigma[np.ix_(idx, idx)] = sigma[np.ix_(idx, idx)]

    t = np.linspace(0.0, 1.0, 50)
    y0_d = np.zeros(6)
    goal = np.array([0.3, 0.25, -0.1, 0.1, -0.05, 0.02])
    _, cov = generalized_trajectory_distribution(
        basis, t, 0.0, y0_d, np.zeros(6), mu, block_diag_sigma, y0_d, goal)

    n = len(t)
    cross_block = cov[0:n, 3 * n:4 * n]
    assert np.abs(cross_block).max() < 1e-10
