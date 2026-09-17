"""The precomputed position table: what each nudge and the goal do to position.

Li et al. 2023, Eqs. 5 and 9-11 (position) and Eq. 13 (velocity).
"""
import numpy as np
from scipy.integrate import cumulative_trapezoid

from .phase import phase, rbf_centres_widths, forcing_basis


def complementary(t, tau, alpha):
    """y1(t), y2(t) and their time derivatives. Li et al. 2023, Eq. 5.

    The two independent solutions of the rubber band's own equation with no
    push at all (the "homogeneous" equation), for the critically damped case
    beta = alpha / 4 that both Ijspeert et al. and Li et al. use throughout.
    """
    t = np.asarray(t, dtype=float)
    k = alpha / (2.0 * tau)
    e = np.exp(-k * t)
    y1, y2 = e, t * e
    dy1, dy2 = -k * e, (1.0 - k * t) * e
    return y1, y2, dy1, dy2


class PositionBasis:
    """Tabulated Phi(t) and dPhi(t); the last column is the goal's own basis.

    Li et al. 2023 write the position as
        y = c1 y1 + c2 y2 + Phi(t)^T [w; g]                              (Eq. 11)
    where Phi bundles, for every nudge, "how much this nudge alone moves the
    position by time t if the band starts at rest at the origin", plus one
    more column for the goal's own pull. Computing Phi once and reusing it
    for every trajectory is the entire point of ProDMP: producing a path
    afterwards is a table lookup and a weighted sum, not a simulation.

    Li et al. state that the two running sums inside Phi (their p1, p2 in
    Eqs. 9-10) "can be solved numerically" without saying how. [Addition]:
    here they are accumulated by the trapezoid rule on a fixed fine grid of
    `points_per_tau` points per duration, then read off by linear
    interpolation in `at()`. Halving the grid spacing should roughly
    quarter the error against a step-by-step simulation (trapezoid rule is
    second order); this is checked in test_core_maths.py.
    """

    def __init__(self, tau, alpha=25.0, alpha_x=3.0, n_basis=25,
                 t_end=None, points_per_tau=10000):
        if tau <= 0:
            raise ValueError("tau must be positive")
        self.tau = float(tau)
        self.alpha = float(alpha)
        self.alpha_x = float(alpha_x)
        self.n_basis = int(n_basis)
        self.centres, self.widths = rbf_centres_widths(self.n_basis, self.alpha_x)

        t_end = 3.0 * self.tau if t_end is None else float(t_end)
        n_points = max(int(round(points_per_tau * t_end / self.tau)) + 1, 3)
        tg = np.linspace(0.0, t_end, n_points)

        k = self.alpha / (2.0 * self.tau)
        forcing = forcing_basis(phase(tg, self.tau, self.alpha_x), self.centres, self.widths)
        exp_kt = np.exp(k * tg)[:, None]

        # p1, p2: Li et al. Eq. 9-10, integrated from t = 0 to t (running sum).
        p1 = cumulative_trapezoid(tg[:, None] * exp_kt * forcing, tg, axis=0, initial=0.0) / self.tau ** 2
        p2 = cumulative_trapezoid(exp_kt * forcing, tg, axis=0, initial=0.0) / self.tau ** 2
        # q1, q2: Li et al. Eq. 9-10, closed form (the goal's own integral has an exact solution).
        q1 = (k * tg - 1.0) * np.exp(k * tg) + 1.0
        q2 = k * (np.exp(k * tg) - 1.0)

        y1, y2, dy1, dy2 = complementary(tg, self.tau, self.alpha)
        self.t_grid = tg
        # Eq. 11: Phi = [y2 p2 - y1 p1 | y2 q2 - y1 q1]
        self.Phi = np.hstack([
            y2[:, None] * p2 - y1[:, None] * p1,
            (y2 * q2 - y1 * q1)[:, None],
        ])
        # Eq. 13: dPhi is the same construction with y1, y2 replaced by dy1, dy2.
        self.dPhi = np.hstack([
            dy2[:, None] * p2 - dy1[:, None] * p1,
            (dy2 * q2 - dy1 * q1)[:, None],
        ])

    def at(self, t):
        """[Addition] Linear interpolation of the tabulated Phi, dPhi at time(s) t.

        Returns (Phi, dPhi), each of shape (len(t), n_basis + 1).
        """
        t = np.atleast_1d(np.asarray(t, dtype=float))
        if t.min() < -1e-9 or t.max() > self.t_grid[-1] + 1e-9:
            raise ValueError(
                f"t={t.min():.4g}..{t.max():.4g} outside tabulated range "
                f"[0, {self.t_grid[-1]:.4g}]; build with a larger t_end")
        t_clamped = np.clip(t, self.t_grid[0], self.t_grid[-1])
        cols = range(self.n_basis + 1)
        phi = np.stack([np.interp(t_clamped, self.t_grid, self.Phi[:, i]) for i in cols], axis=1)
        dphi = np.stack([np.interp(t_clamped, self.t_grid, self.dPhi[:, i]) for i in cols], axis=1)
        return phi, dphi
