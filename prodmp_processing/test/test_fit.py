"""Stage 5 checks, part 1: weight fitting.

Build a trajectory whose weights are
known exactly (via core.boundary.position, the closed-form ProDMP solution
itself), fit it back, then reconstruct a trajectory from the *fitted*
weights and compare that reconstruction to the original recording -- not
the fitted weight vector to the true one component-by-component.

That distinction matters here and is not just test pedantry: the position
basis is severely ill-conditioned (condition number ~7.5e8 for these
settings -- checked directly below), because the earliest-firing basis
functions have almost decayed to nothing by the time their effect could
show up in the position signal (Phi(t) itself starts at exactly zero). Their
true weight barely moves the trajectory at all, so it is not identifiable
from position data alone: two very different values for an early weight can
explain the same recording equally well. A fit is only obliged to explain
the *data* well, not to guess an unidentifiable internal number -- exactly
the "rebuild each demonstration from its own weights and measure the worst
gap" check from the Stage 5 proposal.
"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from prodmp_processing.core.position_basis import PositionBasis
from prodmp_processing.core.boundary import position, position_terms
from prodmp_processing.learning.demos import Demonstration
from prodmp_processing.learning import fit_position

ALPHA = 25.0
ALPHA_X = 3.0
N_BASIS = 25
RNG = np.random.default_rng(0)
REFERENCE = Rotation.identity()


def test_position_basis_is_severely_ill_conditioned():
    """Documents the numerical fact the rest of this file's test design
    relies on, so it is caught immediately if it ever stops being true."""
    basis = PositionBasis(1.0, ALPHA, ALPHA_X, N_BASIS, t_end=1.0, points_per_tau=2000)
    _, _, h = position_terms(basis, np.linspace(0.0, 1.0, 400), 0.0)
    condition = np.linalg.cond(h)
    assert condition > 1e6, f"expected severe ill-conditioning, got condition number {condition:.2e}"


def _synthetic_demo(tau=6.0, n=400, y_b=None, dy_b=None, seed=0):
    """A 6-DoF trajectory generated from known weights via the closed form
    itself -- position route's own equation -- so its weights are exact,
    not approximate, ground truth."""
    rng = np.random.default_rng(seed)
    basis = PositionBasis(1.0, ALPHA, ALPHA_X, N_BASIS, t_end=1.0, points_per_tau=2000)
    w_true = rng.normal(scale=0.05, size=(6, N_BASIS + 1))
    w_true[:, -1] = rng.uniform(-0.3, 0.3, size=6)  # goals

    y_b = np.zeros(6) if y_b is None else y_b
    dy_b = np.zeros(6) if dy_b is None else dy_b
    s = np.linspace(0.0, 1.0, n)
    t = s * tau
    y = np.stack([position(basis, s, 0.0, y_b[d], dy_b[d], w_true[d]) for d in range(6)], axis=1)

    demo = Demonstration(t=t, position=y[:, :3],
                          orientation=REFERENCE * Rotation.from_rotvec(y[:, 3:]),
                          source="synthetic")
    return demo, basis


def _reconstruct(basis, w_fit, demo):
    """Rebuild the 6-DoF trajectory from a fitted weight vector, using the
    same per-DoF boundary state the position route's own fit used -- the
    "rebuild from its own weights" check from the Stage 5 proposal."""
    w_fit = w_fit.reshape(6, N_BASIS + 1)
    s = (demo.t - demo.t[0]) / (demo.t[-1] - demo.t[0])
    from prodmp_processing.learning.orientation import to_rotation_vectors
    signals = np.concatenate([demo.position, to_rotation_vectors(demo.orientation, REFERENCE)], axis=1)
    recon = np.empty_like(signals)
    for d in range(6):
        y_b, dy_b = fit_position.boundary_state(demo.t, signals[:, d])
        recon[:, d] = position(basis, s, 0.0, y_b, dy_b, w_fit[d])
    return signals, recon


def test_fit_position_reconstructs_the_recording_essentially_exactly():
    """Tolerance from a scratch run (recorded in the build log): 3.0e-4,
    with headroom. Not machine precision, even with a tiny ridge (1e-10):
    the position basis is so ill-conditioned (see the test above) that any
    nonzero ridge measurably perturbs the solution in its worst-conditioned
    directions, which is a real, expected property of this system, not
    something a smaller ridge should be tuned away."""
    demo, basis = _synthetic_demo()
    w_fit = fit_position.fit_demo(demo, basis, REFERENCE, ridge=1e-10)
    signals, recon = _reconstruct(basis, w_fit, demo)
    assert np.abs(signals - recon).max() < 1e-3


def test_fit_position_reconstructs_from_a_moving_start():
    """Same check with nonzero boundary velocity, the more typical case for
    a trimmed real recording."""
    y_b = np.array([0.1, -0.05, 0.2, 0.0, 0.0, 0.0])
    dy_b = np.array([0.02, 0.01, -0.03, 0.05, -0.02, 0.01])
    demo, basis = _synthetic_demo(y_b=y_b, dy_b=dy_b)
    w_fit = fit_position.fit_demo(demo, basis, REFERENCE, ridge=1e-10)
    signals, recon = _reconstruct(basis, w_fit, demo)
    assert np.abs(signals - recon).max() < 1e-3


def test_boundary_state_dy_b_is_in_fraction_units():
    """dy_b must be the derivative with respect to progress fraction, not
    seconds: a linear ramp y = t over a 4 s trajectory has dy/dt = 1 but
    dy/d(fraction) = 4, since fraction = t / 4."""
    t = np.linspace(0.0, 4.0, 100)
    y = t.copy()
    y_b, dy_b = fit_position.boundary_state(t, y)
    assert y_b == pytest.approx(0.0)
    assert dy_b == pytest.approx(4.0, abs=1e-6)
