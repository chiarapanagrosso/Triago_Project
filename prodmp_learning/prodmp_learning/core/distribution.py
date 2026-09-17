"""The average path and its band, from an average and a spread of the weights.

Li et al. 2023, Eqs. 16-17.
"""
import numpy as np

from .boundary import position_terms


def trajectory_distribution(basis, t, t_b, y_b, dy_b, mu_wg, sigma_wg, sigma_n=0.0):
    """Mean and covariance of the trajectory, Li et al. 2023 Eqs. 16-17.

    Several degrees of freedom (DoFs) share one basis and one boundary time
    t_b, but each has its own boundary state and its own block of weights.
    ``mu_wg`` and ``sigma_wg`` stack those blocks in DoF order (Li et al.'s
    block-diagonal Psi is this function's ``np.kron(eye(n_dof), H)``); the
    returned mean and covariance are likewise ordered DoF-major, then time
    (matching Li et al.'s Fig. 12 convention), so ``mean`` has length
    ``n_dof * len(t)`` and reshapes to ``(n_dof, len(t))``.

    Because position is linear in w_g (Eq. 15), a Gaussian over the weights
    becomes an exact Gaussian over the whole trajectory -- no sampling.

    Parameters
    ----------
    y_b, dy_b : array (n_dof,) -- boundary position and velocity per DoF.
    mu_wg : array (n_dof * (n_basis + 1),) -- weight + goal mean, DoF-major.
    sigma_wg : array (n_dof * (n_basis + 1), same) -- joint covariance.
    sigma_n : float -- observation-noise std added to the diagonal [Addition;
        Li et al. include this term but do not fix its value]. Zero unless a
        later stage measures it from held-out data.
    """
    y_b = np.asarray(y_b, dtype=float)
    dy_b = np.asarray(dy_b, dtype=float)
    n_dof = y_b.size
    if dy_b.size != n_dof:
        raise ValueError("y_b and dy_b must have the same length")

    xi1, xi2, h = position_terms(basis, t, t_b)
    h_all = np.kron(np.eye(n_dof), h)  # block-diagonal Psi of Li et al. Eq. 16

    boundary_mean = np.concatenate([xi1 * y_b[d] + xi2 * dy_b[d] for d in range(n_dof)])
    mean = boundary_mean + h_all @ mu_wg
    cov = h_all @ sigma_wg @ h_all.T + sigma_n ** 2 * np.eye(h_all.shape[0])
    return mean, cov
