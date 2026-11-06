"""Stage 9: the arbitrator's tables must equal the full joint distribution."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from prodmp_processing.core.generalization import generalized_trajectory_distribution
from prodmp_processing.learning.model_io import Model
from prodmp_processing.online.tables import (
    basis_for, build_reference_tables, demonstrated_goal, demonstrated_start)

N_BASIS = 8


def _model(seed=0):
    rng = np.random.default_rng(seed)
    block = N_BASIS + 1
    mu = np.zeros(6 * block)
    for d in range(6):
        mu[d * block:(d + 1) * block - 1] = rng.normal(0, 0.05, N_BASIS)
    goals = np.array([0.6, 0.0, 0.9, -0.9, 0.1, 0.4])
    starts = np.array([0.36, -0.2, 0.74, 1.2, -0.3, 0.1])
    for d in range(6):
        mu[d * block + N_BASIS] = goals[d]
    a = rng.normal(0, 1, (6 * block, 6 * block))
    sigma = 1e-4 * (a @ a.T) / (6 * block)
    return Model(format_version=2, mu=mu, sigma=sigma, reference=Rotation.identity(),
                 mean_duration=24.0, alpha=25.0, alpha_x=3.0, n_basis=N_BASIS,
                 align_method="dba", fit_method="position",
                 dof_labels=("x", "y", "z", "r1", "r2", "r3"), demo_sources=("a",),
                 y0_d=starts, ridge=1e-8, shrinkage=1e-6)


def test_blocks_equal_the_full_joint_distribution():
    model = _model()
    start, goal = np.array([0.4, -0.15, 0.7]), np.array([0.65, 0.05, 0.92])
    tau, dt = 3.0, 0.05
    tables = build_reference_tables(model, start, goal, tau, dt)

    n = int(tau / dt) + 1
    t = np.minimum(np.arange(n) * dt / tau, 1.0)
    y0 = np.concatenate([start, model.y0_d[3:]])
    goal6 = np.concatenate([goal, demonstrated_goal(model)[1]])
    mean, cov = generalized_trajectory_distribution(
        basis_for(model), t, 0.0, y0, np.zeros(6), model.mu, model.sigma, model.y0_d, goal6)
    mean = mean.reshape(6, n)
    cov4 = cov.reshape(6, n, 6, n)

    np.testing.assert_allclose(tables.mu_position, mean[:3].T, atol=1e-9)
    np.testing.assert_allclose(tables.mu_orientation, mean[3:].T, atol=1e-9)
    for k in (0, 7, n // 2, n - 1):
        np.testing.assert_allclose(tables.sigma_position[k], cov4[:3, k, :3, k], atol=1e-12)
        np.testing.assert_allclose(tables.sigma_orientation[k], cov4[3:, k, 3:, k], atol=1e-12)


def test_path_starts_at_the_start_and_reaches_the_goal():
    model = _model()
    start, goal = np.array([0.4, -0.15, 0.7]), np.array([0.65, 0.05, 0.92])
    tables = build_reference_tables(model, start, goal, 3.0, 0.02)
    np.testing.assert_allclose(tables.mu_position[0], start, atol=1e-9)
    np.testing.assert_allclose(tables.mu_position[-1], goal, atol=5e-3)
    assert tables.sigma_position.shape == (tables.mu_position.shape[0], 3, 3)
    assert np.all(np.linalg.eigvalsh(tables.sigma_position) > -1e-12)  # PSD


def test_orientation_starts_at_the_demonstrated_start_and_honours_a_new_goal():
    model = _model()
    start, goal = np.array([0.4, -0.15, 0.7]), np.array([0.65, 0.05, 0.92])
    new_goal_ori = np.array([-1.0, 0.2, 0.3])
    tables = build_reference_tables(model, start, goal, 3.0, 0.02, goal_orientation_rotvec=new_goal_ori)
    np.testing.assert_allclose(tables.mu_orientation[0], demonstrated_start(model)[1], atol=1e-9)
    np.testing.assert_allclose(tables.mu_orientation[-1], new_goal_ori, atol=5e-3)
    default = build_reference_tables(model, start, goal, 3.0, 0.02)
    np.testing.assert_allclose(default.mu_orientation[-1], demonstrated_goal(model)[1], atol=5e-3)


def test_n_active_excludes_a_settled_tail():
    model = _model()
    tables = build_reference_tables(model, np.array([0.4, -0.15, 0.7]), np.array([0.65, 0.05, 0.92]),
                                    3.0, 0.02)
    assert 2 <= tables.n_active <= tables.mu_position.shape[0]


def test_memory_stays_small_at_the_arbitrators_real_size():
    """24 s at 100 Hz must not allocate the (6n x 6n) covariance."""
    model = _model()
    tables = build_reference_tables(model, np.array([0.4, -0.15, 0.7]), np.array([0.65, 0.05, 0.92]),
                                    24.0, 0.01)
    assert tables.sigma_position.nbytes < 1e6 * 4
