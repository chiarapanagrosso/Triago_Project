"""Stage 5 checks, part 2: the mean path and the weight distribution.

The distribution tests exist specifically to verify Chiara's instruction
for how mean and covariance are estimated: the mean is the weights of the
mean path itself, not the sample average of the individual demonstrations'
own weights -- a real, deliberate difference from the textbook ProDMP
estimator, checked directly by constructing a case where the two would
disagree if the code silently fell back to the textbook one.
"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from prodmp_processing.core.position_basis import PositionBasis
from prodmp_processing.core.boundary import position
from prodmp_processing.learning.demos import Demonstration
from prodmp_processing.learning.alignment import align_with_dba
from prodmp_processing.learning.mean_path import mean_path
from prodmp_processing.learning.distribution import weights_distribution, learn
from prodmp_processing.learning import fit

ALPHA = 25.0
ALPHA_X = 3.0
N_BASIS = 25
REFERENCE = Rotation.identity()
BASIS = PositionBasis(1.0, ALPHA, ALPHA_X, N_BASIS, t_end=1.0, points_per_tau=2000)


def _demo_from_weights(w_g_per_dof, tau=6.0, n=300, source="demo"):
    s = np.linspace(0.0, 1.0, n)
    t = s * tau
    y = np.stack([position(BASIS, s, 0.0, 0.0, 0.0, w_g_per_dof[d]) for d in range(6)], axis=1)
    return Demonstration(t=t, position=y[:, :3],
                          orientation=REFERENCE * Rotation.from_rotvec(y[:, 3:]), source=source)


def test_mean_path_normalization_is_a_plain_average_on_a_shared_progress_axis():
    """Two constant-velocity demonstrations of different durations: their
    plain average at each progress fraction is easy to predict by hand."""
    t1 = np.linspace(0.0, 2.0, 201)
    d1 = Demonstration(t=t1, position=np.stack([t1, np.zeros_like(t1), np.zeros_like(t1)], axis=1),
                        orientation=Rotation.identity() * Rotation.from_rotvec(np.zeros((201, 3))), source="d1")
    t2 = np.linspace(0.0, 4.0, 401)
    d2 = Demonstration(t=t2, position=np.stack([np.zeros_like(t2), t2, np.zeros_like(t2)], axis=1),
                        orientation=Rotation.identity() * Rotation.from_rotvec(np.zeros((401, 3))), source="d2")

    demo, trajectories = mean_path([d1, d2], method="normalization", n_points=101)
    assert demo.t[-1] == pytest.approx(3.0)  # mean of 2.0 and 4.0
    # at progress fraction s, d1 has moved s*2.0 in x (since t1 spans [0,2] at unit speed);
    # d2 has moved s*4.0 in y. The plain average is (s*2.0)/2 in x, (s*4.0)/2 in y.
    s = np.linspace(0.0, 1.0, 101)
    assert np.abs(demo.position[:, 0] - s * 1.0).max() < 1e-9
    assert np.abs(demo.position[:, 1] - s * 2.0).max() < 1e-9
    assert trajectories == [d1, d2]


def test_mean_path_dba_uses_the_real_barycenter_and_its_own_timeline():
    demos = []
    rng = np.random.default_rng(0)
    t_shape = np.linspace(0.0, 10.0, 300)
    shape = np.stack([np.sin(2 * np.pi * t_shape / 10), np.cos(2 * np.pi * t_shape / 10),
                       t_shape / 10], axis=1)
    for k, power in enumerate((0.8, 1.0, 1.2)):
        t = np.linspace(0.0, 10.0, 300)
        g = 10.0 * (t / 10.0) ** power
        pos = np.stack([np.interp(g, t_shape, shape[:, i]) for i in range(3)], axis=1)
        demos.append(Demonstration(t=t, position=pos, orientation=Rotation.identity(len(t)), source=f"d{k}"))

    demo, trajectories = mean_path(demos, method="dba", n_points=150)
    _, barycenter, _, _ = align_with_dba(demos, dtw_points=150)
    assert np.array_equal(demo.position, barycenter)
    # built by two different (mathematically equivalent) linspace constructions -- allclose, not exact
    assert np.allclose(demo.t, trajectories[0].t)


def test_weights_distribution_means_is_the_mean_paths_own_fit_not_the_sample_average():
    """Construct 4 demonstrations and a *separate* mean path whose weights
    are deliberately far from the average of the 4 -- if the code fell back
    to the textbook "average the per-demo weights" estimator, mu would equal
    per_demo.mean(axis=0) instead, which this asserts it does not.

    mu is checked against fit.fit_demo(mean_demo, ...) called directly,
    rather than against the weight vector the mean path was generated from:
    the position basis is severely ill-conditioned (test_fit.py), so a fit
    is not obliged to recover an arbitrary injected weight component
    exactly, only to be *the mean path's own fit* -- which this checks
    exactly, bit for bit."""
    rng = np.random.default_rng(1)
    demo_weights = [rng.normal(scale=0.05, size=(6, N_BASIS + 1)) for _ in range(4)]
    for w in demo_weights:
        w[:, -1] = rng.uniform(-0.3, 0.3, size=6)
    demos = [_demo_from_weights(w, source=f"d{i}") for i, w in enumerate(demo_weights)]

    mean_weights = rng.normal(scale=0.05, size=(6, N_BASIS + 1)) + 5.0  # far from any demo's weights
    mean_weights[:, -1] = rng.uniform(-0.3, 0.3, size=6)
    mean_demo = _demo_from_weights(mean_weights, source="mean")

    mu, sigma, per_demo = weights_distribution(mean_demo, demos, BASIS, REFERENCE,
                                                method="position", shrinkage=0.0, ridge=1e-10)

    expected_mu = fit.fit_demo(mean_demo, BASIS, REFERENCE, method="position", ridge=1e-10)
    naive_mu = per_demo.mean(axis=0)
    assert np.array_equal(mu, expected_mu)
    assert np.abs(mu - naive_mu).max() > 1.0, "mu matches the naive per-demo average -- the fixed-mean rule was not applied"

    expected_sigma = (per_demo - mu).T @ (per_demo - mu) / len(demos)
    assert np.abs(sigma - expected_sigma).max() < 1e-9


def test_learn_end_to_end_on_synthetic_demonstrations():
    rng = np.random.default_rng(2)
    demo_weights = [rng.normal(scale=0.05, size=(6, N_BASIS + 1)) for _ in range(4)]
    for w in demo_weights:
        w[:, -1] = rng.uniform(-0.3, 0.3, size=6)
    demos = [_demo_from_weights(w, tau=tau, source=f"d{i}")
             for i, (w, tau) in enumerate(zip(demo_weights, (5.0, 6.0, 5.5, 6.5)))]

    mu, sigma, mean_demo, per_demo, trajectories = learn(demos, BASIS, align_method="normalization",
                                                          fit_method="position", shrinkage=1e-8,
                                                          fit_kwargs=dict(ridge=1e-8))
    assert mu.shape == (6 * (N_BASIS + 1),)
    assert sigma.shape == (6 * (N_BASIS + 1), 6 * (N_BASIS + 1))
    assert per_demo.shape == (4, 6 * (N_BASIS + 1))
    assert len(trajectories) == 4
    assert np.all(np.linalg.eigvalsh(sigma) > 0), "sigma must stay positive definite"
