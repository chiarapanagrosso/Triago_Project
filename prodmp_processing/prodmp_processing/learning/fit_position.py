"""The position route: fit reconstructed position directly to recorded
position, using the ProDMP closed form. Part of Step 6 (weight fitting).

[Addition, but literature-natural]: none of the three sources say to fit
this way, but it is the direct, intended use of Li et al.'s closed form
(Eq. 15): position is linear in the weights, so the weights that best
explain a recorded position are found by an ordinary (ridge) least-squares
solve, with no differentiation of the recording at all.

Fitting works in *progress fraction* (0 at the start of the trajectory, 1
at the end), not real seconds, using one canonical `PositionBasis` built
with tau=1.0 shared by every trajectory regardless of its own real
duration. This is safe because the model is exactly duration-invariant at
matched progress fractions (Li et al.'s Eq. 15 construction; checked
directly in test_core_maths.py::test_shape_is_invariant_to_duration) -- a
demonstration at any real duration and one built with tau=1.0, evaluated at
the same fraction, trace the same shape for the same weights. One shared
basis therefore fits demonstrations of different durations (normalisation)
and one shared duration (DBA) with identical code.
"""
import numpy as np

from ..core.boundary import position_terms
from .orientation import to_rotation_vectors

DEFAULT_RIDGE = 1e-8
"""The tuned value (see fit_dof's docstring for the trade-off it settles).
Named so every caller that needs to *record* what ridge was actually used
(model_io.py's saved file, the plotter) can reference this one place
instead of repeating the number."""


def boundary_state(t, y):
    """(y_b, dy_b) at the trajectory's own start, `dy_b` in progress-fraction
    units. [Addition]: none of the three sources say how to estimate a
    velocity from discrete samples; `np.gradient` matches the finite
    difference already used for the same purpose in preprocess.py.

    dy_b is a derivative with respect to *fraction*, not seconds: by the
    chain rule, d y/d(fraction) = (dy/dt) * duration, since fraction =
    t / duration.
    """
    duration = float(t[-1] - t[0])
    y_b = float(y[0])
    dy_b = float(np.gradient(y, t)[0]) * duration
    return y_b, dy_b


def fit_dof(t, y, basis, ridge=DEFAULT_RIDGE):
    """Ridge-regularised least squares weight+goal vector for one degree of
    freedom (Appendix formula in the Stage 5 proposal): w_g minimising
    ||y - xi1 y_b - xi2 dy_b - H w_g||^2 + ridge ||w_g||^2.

    `basis` must be built with tau=1.0; `t` is this trajectory's own real
    time (seconds, starting at 0) and is converted to progress fraction
    internally.

    `ridge` [Addition, not fixed by Li et al.] is a genuine trade-off, not a
    free safety margin, because the position basis is severely ill-
    conditioned (test_fit.py): a larger ridge keeps the weight values in the
    poorly-identified directions contained, but does so by pulling the fit
    away from the data, which directly costs reconstruction accuracy. On
    the real left-arm data, ridge=1e-6 (an earlier, untuned default) cost
    about 1.3 cm of avoidable worst-case reconstruction gap (2.35 cm vs.
    about 1.0 cm at the smallest ridge tried, where the gain plateaus) --
    but going all the way to that smallest ridge lets weight values swing
    into the thousands in directions the data says nothing about (versus
    hundreds at 1e-6). 1e-8 recovers most of the reconstruction gain
    (2.35 -> 1.64 cm) and, measured directly, most of leave-one-out
    coverage's sensitivity to this parameter (see the build log), without
    the most extreme instability.
    """
    duration = float(t[-1] - t[0])
    s = (np.asarray(t, dtype=float) - t[0]) / duration
    y_b, dy_b = boundary_state(t, y)
    xi1, xi2, h = position_terms(basis, s, 0.0)
    z = np.asarray(y, dtype=float) - xi1 * y_b - xi2 * dy_b
    return np.linalg.solve(h.T @ h + ridge * np.eye(h.shape[1]), h.T @ z)


def fit_demo(demo, basis, reference, ridge=DEFAULT_RIDGE):
    """Fit all 6 degrees of freedom (position x, y, z, then the three
    rotation-vector components relative to `reference`), stacked DoF-major
    to match core/distribution.py's convention."""
    rotvec = to_rotation_vectors(demo.orientation, reference)
    signals = np.concatenate([demo.position, rotvec], axis=1)
    return np.concatenate([fit_dof(demo.t, signals[:, d], basis, ridge) for d in range(6)])
