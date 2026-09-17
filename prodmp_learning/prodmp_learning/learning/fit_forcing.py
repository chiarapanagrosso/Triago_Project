"""The forcing route: differentiate position twice, fit basis weights to the
reconstructed push. Part of Step 6 (weight fitting).

This is the classical Ijspeert et al. 2013 route, applied per degree of
freedom: recover the forcing term f(x) that the spring-damper equation
(tau^2 y'' = alpha(beta(g-y) - tau y') + f(x)) would have needed to produce
the recorded motion, then find the basis weights by locally weighted
regression (LWR) -- Ijspeert's own fitting method, one basis function's
weight found independently of the others, each a weighted least-squares fit
of f_target against phase, weighted by that basis's own bump.

Unlike the position route, this works in real seconds with the
demonstration's own tau throughout, matching Ijspeert's formula directly --
it is not duration-invariant, since y', y'' are the recording's own real-time
derivatives. The goal is the recording's own end point, not fit jointly with
the weights, again matching Ijspeert's classical DMP rather than Li et al.'s
closed form.

Differentiating twice amplifies any noise left in the recording; Step 2 has
already smoothed the raw recording once (preprocess.smooth_position), and no
further smoothing is added here -- this route is deliberately left as a fair,
literature-standard baseline to compare against the position route, not
improved to make it win the comparison.
"""
import numpy as np

from ..core.phase import phase
from .orientation import to_rotation_vectors


DENOMINATOR_FLOOR = 1e-6
"""[Addition, checkpoint review 15 Sep] The trusted sources never fix this:
Ijspeert's LWR weight for basis i is one weighted sum divided by another,
the second being how much that basis actually fired across the recording.
If a basis's window barely overlaps any instant the recording covers -- a
short or hard-trimmed recording, or a lightly sampled one -- that second sum
can land at or near zero, and dividing by it produces an arbitrarily large
weight, or worse a literal division failure. On the real left-arm data this
never happens (checkpoint review measured the smallest such sum at 0.27,
comfortably above this floor, so nothing here is touched by it); it exists
so a future recording that hits the near-zero case gets a bounded, if
useless, weight instead of an unbounded one. See test_fit.py for the
adversarial case this guards against."""


def _unnormalized_bumps(x, centres, widths):
    """The raw Gaussian bumps phi_i(x) = exp(-h_i (x - c_i)^2) (Ijspeert et
    al. 2013), before the normalisation and phase multiply that
    core/phase.py's forcing_basis applies for evaluating f(x). Needed here,
    separately from the normalised column, because Ijspeert's LWR weights
    each basis's own least-squares fit by its own raw bump, not by the
    already-normalised column."""
    x = np.asarray(x, dtype=float)[:, None]
    return np.exp(-widths * (x - centres) ** 2)


def fit_dof(t, y, tau, alpha, alpha_x, centres, widths, dy=None):
    """Ijspeert locally weighted regression for one degree of freedom.

    For each basis i, minimises sum_t phi_i(x_t) (f_target(t) - x_t w_i)^2,
    whose closed-form solution is a ratio of two weighted sums (Ijspeert et
    al. 2013). The goal g is the trajectory's own final sample.

    `dy` [Addition, Chiara's instruction, Stage 7]: the velocity to use, if
    a real sensor measurement is available (demo.velocity, position DoFs
    only -- see fit_demo), instead of differentiating `y` itself. This
    removes one of the two differentiations of noisy data that made this
    route reconstruct worse than the position route (checkpoint review);
    acceleration is still always derived from `dy` by one differentiation,
    since nothing in the stack publishes it directly. Left as the default
    None, this reduces exactly to the original double-differentiation-from-
    position route.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    beta = alpha / 4.0
    dy = np.gradient(y, t) if dy is None else np.asarray(dy, dtype=float)
    ddy = np.gradient(dy, t)
    g = float(y[-1])
    x = phase(t, tau, alpha_x)
    f_target = tau ** 2 * ddy - alpha * (beta * (g - y) - tau * dy)

    bumps = _unnormalized_bumps(x, centres, widths)  # (n, n_basis)
    numerator = (bumps * x[:, None] * f_target[:, None]).sum(axis=0)
    denominator = (bumps * x[:, None] ** 2).sum(axis=0)
    w = numerator / np.maximum(denominator, DENOMINATOR_FLOOR)
    return np.r_[w, g]


def fit_demo(demo, basis, reference):
    """Fit all 6 degrees of freedom, stacked DoF-major to match
    core/distribution.py's convention -- the same stacking fit_position.py
    uses, so both routes' outputs mean the same thing downstream. Reuses
    `basis` only for its alpha, alpha_x, centres and widths (this route
    needs no tabulated position basis); tau is this demonstration's own
    real duration, not the shared tau=1.0 the position route uses.

    When `demo.velocity` is present (Stage 7), the 3 position DoFs (x, y, z)
    use it as `dy` in fit_dof, instead of differentiating position twice.
    [Scope note]: the 3 orientation DoFs always still differentiate the
    rotation vector twice -- demo.angular_velocity is not the same quantity
    as a rotation vector's own rate of change (see Demonstration's
    docstring) and is not wired through here.
    """
    rotvec = to_rotation_vectors(demo.orientation, reference)
    signals = np.concatenate([demo.position, rotvec], axis=1)
    tau = float(demo.t[-1] - demo.t[0])
    dys = [None] * 6
    if demo.velocity is not None:
        dys[0], dys[1], dys[2] = demo.velocity[:, 0], demo.velocity[:, 1], demo.velocity[:, 2]
    return np.concatenate([
        fit_dof(demo.t, signals[:, d], tau, basis.alpha, basis.alpha_x, basis.centres, basis.widths,
                dy=dys[d])
        for d in range(6)
    ])
