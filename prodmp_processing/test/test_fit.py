"""Stage 5 checks, part 1: the two weight-fitting routes.

Both routes are checked the same way: build a trajectory whose weights are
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

from prodmp_processing.core.phase import phase
from prodmp_processing.core.position_basis import PositionBasis
from prodmp_processing.core.boundary import position, velocity, position_terms
from prodmp_processing.learning.demos import Demonstration
from prodmp_processing.learning import fit_position, fit_forcing, fit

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


def test_fit_forcing_reconstructs_the_recording_approximately():
    """The forcing route differentiates twice numerically and cannot match
    to machine precision, but on a clean, densely-sampled synthetic
    trajectory its reconstruction should still track the recording closely."""
    demo, basis = _synthetic_demo(n=2000)
    w_fit = fit_forcing.fit_demo(demo, basis, REFERENCE)
    signals, recon = _reconstruct(basis, w_fit, demo)
    gap = np.abs(signals - recon).max()
    assert gap < 0.01, f"reconstruction gap {gap:.4f} -- forcing route diverged from the recording"


def test_fit_forcing_stays_bounded_when_a_basis_sees_almost_no_coverage():
    """The forcing route's weight for one basis is a sum of "push needed,
    weighted by how awake that basis was" divided by a sum of "how awake
    that basis was, weighted by itself" -- a plain weighted average. If a
    basis's bell-shaped window barely overlaps any instant the recording
    actually covers, that second sum lands at or near zero and, unprotected,
    the division either fails outright or returns an arbitrarily large
    number (checkpoint review, 15 Sep).

    Forced here by giving fit_dof a nominal duration (tau=6.0) far longer
    than the 0.02 s the sample points actually span: the phase barely moves
    off 1.0, so it never reaches the region the later-firing bases are
    centred on -- the same situation a recording trimmed hard by Stage 3's
    cleaning could produce on a real basis. Confirmed below that this setup
    genuinely drives several of the raw (unprotected) denominators to
    exactly zero, not just close to it, before checking DENOMINATOR_FLOOR
    (fit_forcing.py) keeps the fitted weight finite and bounded instead."""
    basis = PositionBasis(1.0, ALPHA, ALPHA_X, N_BASIS, t_end=1.0, points_per_tau=2000)
    t = np.linspace(0.0, 0.02, 30)
    y = 0.05 * np.sin(2 * np.pi * t / 0.02)
    tau = 6.0

    x = phase(t, tau, ALPHA_X)
    bumps = fit_forcing._unnormalized_bumps(x, basis.centres, basis.widths)
    raw_denominator = (bumps * x[:, None] ** 2).sum(axis=0)
    assert raw_denominator.min() == 0.0, \
        "test setup must genuinely zero out a denominator, or it isn't testing the guard"

    w = fit_forcing.fit_dof(t, y, tau, basis.alpha, basis.alpha_x, basis.centres, basis.widths)
    assert np.isfinite(w).all(), "a zeroed-out denominator must not produce NaN/Inf"
    assert np.abs(w).max() < 1e5, "the floor should keep the weight bounded, not merely finite"


def test_fit_forcing_with_a_recorded_velocity_reconstructs_far_better():
    """Stage 7's whole point for this route: differentiating position twice
    (the default) means every sample carries two rounds of finite-difference
    truncation error; passing a real, exactly-known velocity as `dy` cuts
    that to one round (velocity -> acceleration only). Isolated here from
    sensor noise entirely -- both fits see the same exact, noiseless
    position at a realistic 100 Hz -- so this is purely the numerical-
    differentiation benefit Stage 7's proposal claimed, not a noise story."""
    basis = PositionBasis(1.0, ALPHA, ALPHA_X, N_BASIS, t_end=1.0, points_per_tau=2000)
    rng = np.random.default_rng(3)
    tau, dt = 6.0, 0.01
    n = int(tau / dt) + 1
    w_true = rng.normal(scale=0.05, size=N_BASIS + 1)
    w_true[-1] = 0.2
    t = np.linspace(0.0, tau, n)
    s = t / tau
    y = position(basis, s, 0.0, 0.0, 0.0, w_true)
    dy_exact = velocity(basis, s, 0.0, 0.0, 0.0, w_true) / tau  # exact real-time velocity

    w_no_dy = fit_forcing.fit_dof(t, y, tau, ALPHA, ALPHA_X, basis.centres, basis.widths)
    w_with_dy = fit_forcing.fit_dof(t, y, tau, ALPHA, ALPHA_X, basis.centres, basis.widths, dy=dy_exact)

    gap_no_dy = np.abs(y - position(basis, s, 0.0, float(y[0]), dy_exact[0], w_no_dy)).max()
    gap_with_dy = np.abs(y - position(basis, s, 0.0, float(y[0]), dy_exact[0], w_with_dy)).max()
    assert gap_with_dy < gap_no_dy / 5, (
        f"recorded velocity should cut the reconstruction gap sharply "
        f"(got {gap_with_dy:.2e} vs {gap_no_dy:.2e} without it)")


def test_fit_forcing_demo_uses_recorded_velocity_for_position_only():
    """fit_demo must pass demo.velocity's 3 columns as `dy` for the 3
    position degrees of freedom, and leave the 3 orientation degrees of
    freedom differentiating the rotation vector as before (Demonstration's
    docstring: angular_velocity is not wired through, on purpose)."""
    demo, basis = _synthetic_demo(n=400)
    rng = np.random.default_rng(5)
    demo.velocity = rng.normal(scale=0.01, size=(len(demo.t), 3))

    w = fit_forcing.fit_demo(demo, basis, REFERENCE)
    w6 = w.reshape(6, N_BASIS + 1)

    from prodmp_processing.learning.orientation import to_rotation_vectors
    signals = np.concatenate([demo.position, to_rotation_vectors(demo.orientation, REFERENCE)], axis=1)
    tau = float(demo.t[-1] - demo.t[0])

    for d in range(3):
        expected = fit_forcing.fit_dof(demo.t, signals[:, d], tau, basis.alpha, basis.alpha_x,
                                        basis.centres, basis.widths, dy=demo.velocity[:, d])
        assert np.array_equal(w6[d], expected), f"position DoF {d} must use the recorded velocity"
    for d in range(3, 6):
        expected = fit_forcing.fit_dof(demo.t, signals[:, d], tau, basis.alpha, basis.alpha_x,
                                        basis.centres, basis.widths, dy=None)
        assert np.array_equal(w6[d], expected), f"orientation DoF {d} must still differentiate twice"


def test_fit_dispatches_on_method_name():
    demo, basis = _synthetic_demo()
    w_position = fit.fit_demo(demo, basis, REFERENCE, method="position", ridge=1e-10)
    w_direct = fit_position.fit_demo(demo, basis, REFERENCE, ridge=1e-10)
    assert np.array_equal(w_position, w_direct)
    with pytest.raises(ValueError, match="unknown fit method"):
        fit.fit_demo(demo, basis, REFERENCE, method="not-a-real-method")


def test_boundary_state_dy_b_is_in_fraction_units():
    """dy_b must be the derivative with respect to progress fraction, not
    seconds: a linear ramp y = t over a 4 s trajectory has dy/dt = 1 but
    dy/d(fraction) = 4, since fraction = t / 4."""
    t = np.linspace(0.0, 4.0, 100)
    y = t.copy()
    y_b, dy_b = fit_position.boundary_state(t, y)
    assert y_b == pytest.approx(0.0)
    assert dy_b == pytest.approx(4.0, abs=1e-6)
