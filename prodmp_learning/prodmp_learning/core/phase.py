"""The internal clock and the nudges (basis functions).

Ijspeert et al. 2013 / Li et al. 2023 Eq. 1.
"""
import numpy as np


def phase(t, tau, alpha_x):
    """Phase x(t) = exp(-alpha_x t / tau). Li et al. 2023, Eq. 1.

    Starts at 1 when t = 0 and decays smoothly toward 0 as t grows. The
    forcing term is driven by this phase rather than by wall-clock time, so
    stretching tau slows the whole clock without changing the shape.
    """
    return np.exp(-alpha_x * np.asarray(t, dtype=float) / tau)


def rbf_centres_widths(n_basis, alpha_x):
    """[Addition] Centres and widths of the n_basis bell-shaped bumps.

    Neither the placement nor the width of the basis functions is specified
    by any of the three sources; Li et al. only say "RBF". Centres are placed
    evenly spaced *in time* over one duration (t in [0, tau]) and then mapped
    through the phase, so they land unevenly spaced in phase -- denser late,
    where the phase itself is compressed. Each bump's width is fixed so it
    reaches half its peak at the midpoint to its neighbour.
    """
    if n_basis < 2:
        raise ValueError("need at least two basis functions to space them")
    centres = np.exp(-alpha_x * np.linspace(0.0, 1.0, n_basis))
    widths = np.empty(n_basis)
    widths[:-1] = 1.0 / np.diff(centres) ** 2
    widths[-1] = widths[-2]
    return centres, widths


def forcing_basis(x, centres, widths):
    """Normalised, phase-scaled basis so that f(x) = forcing_basis(x) @ w.

    Li et al. 2023 Eq. 1: f(x) = x * sum_i(phi_i(x) w_i) / sum_i(phi_i(x)),
    with unnormalized bumps phi_i(x) = exp(-h_i (x - c_i)^2). Multiplying by
    the phase x makes every nudge fade to zero as the phase approaches zero,
    which is why the rubber-band term alone decides the end of the movement.

    Parameters
    ----------
    x : array (T,) -- phase values.
    centres, widths : array (N,) -- from rbf_centres_widths.

    Returns
    -------
    array (T, N) such that this array @ w gives f(x) for every row of x.
    """
    x = np.asarray(x, dtype=float)[:, None]
    unnormalized = np.exp(-widths * (x - centres) ** 2)
    return x * unnormalized / unnormalized.sum(axis=1, keepdims=True)
