"""Starting the path from any position and velocity (replanning).

Li et al. 2023, Eq. 15 (position) and its velocity counterpart [Addition].
"""
import numpy as np

from .position_basis import complementary


def _xi_coefficients(basis, t, t_b, derivative):
    """xi_1..xi_4 of Li et al. 2023 Eq. 15, or their time derivatives.

    derivative=False reproduces Eq. 15 exactly, substituting y1(t), y2(t)
    for the boundary values y1b, y2b (evaluated at t_b) in the numerator.
    derivative=True [Addition] differentiates the same expression with
    respect to t, following the same step Li et al. use to go from their
    Eq. 11 (position) to Eq. 13 (velocity): replace y1(t), y2(t) in the
    numerator by their derivatives dy1(t), dy2(t), while the boundary-time
    quantities (subscript b) and the shared denominator stay unchanged.
    """
    y1, y2, dy1, dy2 = complementary(t, basis.tau, basis.alpha)
    if derivative:
        y1, y2 = dy1, dy2
    y1b, y2b, dy1b, dy2b = complementary(t_b, basis.tau, basis.alpha)
    den = y1b * dy2b - y2b * dy1b
    xi1 = (dy2b * y1 - dy1b * y2) / den
    xi2 = (y1b * y2 - y2b * y1) / den
    xi3 = (dy1b * y2 - dy2b * y1) / den
    xi4 = (y2b * y1 - y1b * y2) / den
    return xi1, xi2, xi3, xi4


def position_terms(basis, t, t_b):
    """xi1, xi2 and H(t) = xi3 Phi_b + xi4 dPhi_b + Phi(t). Li et al. Eq. 15.

    y(t) = xi1 * y_b + xi2 * dy_b + H(t)^T w_g is then linear in the boundary
    state and in the weights, which is what lets the trajectory distribution
    (distribution.py) pass a Gaussian over w_g straight through to a Gaussian
    over y(t).
    """
    xi1, xi2, xi3, xi4 = _xi_coefficients(basis, t, t_b, derivative=False)
    phi, _ = basis.at(t)
    phi_b, dphi_b = basis.at(t_b)
    h = xi3[:, None] * phi_b + xi4[:, None] * dphi_b + phi
    return xi1, xi2, h


def velocity_terms(basis, t, t_b):
    """[Addition] Time derivative of position_terms, by the same construction
    Li et al. use to derive their Eq. 13 from their Eq. 11.
    """
    dxi1, dxi2, dxi3, dxi4 = _xi_coefficients(basis, t, t_b, derivative=True)
    _, dphi = basis.at(t)
    phi_b, dphi_b = basis.at(t_b)
    dh = dxi3[:, None] * phi_b + dxi4[:, None] * dphi_b + dphi
    return dxi1, dxi2, dh


def position(basis, t, t_b, y_b, dy_b, w_g):
    """y(t) for a single degree of freedom, starting at (y_b, dy_b) at t_b."""
    xi1, xi2, h = position_terms(basis, t, t_b)
    return xi1 * y_b + xi2 * dy_b + h @ w_g


def velocity(basis, t, t_b, y_b, dy_b, w_g):
    """[Addition] dy/dt for a single degree of freedom, same boundary state."""
    dxi1, dxi2, dh = velocity_terms(basis, t, t_b)
    return dxi1 * y_b + dxi2 * dy_b + dh @ w_g
