"""Generalizing the whole trajectory *distribution* -- mean and band -- to a
new start and goal, not just the mean path.

[Addition]: none of the three trusted sources cover this; Cai & Liu's own
Sec. 2.2 only rescales and rotates a single learned shape, not a
distribution over shapes. `spatial_scaling.py` already does the mean-path
half (validated against the real fitted model in the Stage 6 generalization
check). This module does the other half: propagating the learned
*covariance* through the same rotate-and-rescale, so the band around the
mean also turns to match a new goal instead of staying pointed at the old
one.

Position (x, y, z) gets Cai & Liu's rotate-and-rescale; orientation (the 3
rotation-vector axes) does not -- only its own goal weight is substituted,
matching `prodmp_processing`'s own choice (Chiara, 15 Sep) that orientation
is not spatially scaled. Both are propagated through *one* linear map built
from the full, joint, 6-degree-of-freedom covariance (not each axis's own
variance in isolation, the simplification `prodmp_processing`'s own
`_generalized_moments` makes), so a real learned pattern between any two
degrees of freedom -- including between position and orientation -- survives
being pointed at a new start and goal, rather than being silently discarded.
"""
import numpy as np
from scipy.linalg import block_diag

from .boundary import position_terms
from .spatial_scaling import scaling


def generalized_trajectory_distribution(basis, t, t_b, y0, dy0, mu_wg, sigma_wg,
                                         y0_d, goal, sigma_n=0.0):
    """Mean and covariance of the trajectory, generalized to a new start and
    goal that may differ from the ones the model was trained on.

    Every one of the 6 degrees of freedom's own *goal* weight is replaced by
    the corresponding entry of `goal`, not propagated -- exactly as
    `spatial_scaling.scaled_position` already treats it for the mean path
    alone, and for the same reason: a retargeted goal is a given, fixed
    point, not still an uncertain quantity to infer. This means a case
    where `goal` happens to equal the demonstrated goal does *not* reduce
    exactly to `distribution.trajectory_distribution` (which does treat the
    goal weight as uncertain, part of the fitted random vector) -- the two
    functions answer different questions by design: "how much did the
    fitted goal vary" versus "given that the goal is exactly this point".

    Parameters
    ----------
    y0, dy0 : array (6,) -- the *live* boundary position and velocity for
        every degree of freedom (3 position in metres, 3 orientation as a
        rotation vector relative to the same `reference` the model was
        learned against), in the same units `distribution.trajectory_
        distribution` expects. `dy0` in progress-fraction units.
    mu_wg, sigma_wg : the learned mean and *joint* covariance, all 6 DoFs,
        DoF-major -- the same objects `distribution.trajectory_distribution`
        takes.
    y0_d : array (6,) -- the mean path's own demonstrated boundary position
        (model_io.py's `y0_d` field). Only its first 3 (position) entries
        are used, to measure Cai & Liu's rotate-and-rescale against; the
        demonstrated *goal* needed for the same comparison is recovered
        directly from `mu_wg` (each DoF's own last fitted weight is exactly
        that DoF's fitted goal -- see fit_position.py/fit_forcing.py), so it
        does not need to be stored anywhere separately.
    goal : array (6,) -- the new goal to retarget to, all 6 DoFs (3
        position in metres, 3 orientation as a rotation vector relative to
        `reference`).

    Returns
    -------
    (mean, cov) : mean has length 6 * len(t), reshapes to (6, len(t)),
        DoF-major then time -- matching `distribution.trajectory_
        distribution`'s own convention exactly, so both are drop-in
        interchangeable for anything downstream that only reads mean/cov.
    """
    y0 = np.asarray(y0, dtype=float)
    dy0 = np.asarray(dy0, dtype=float)
    y0_d = np.asarray(y0_d, dtype=float)
    goal = np.asarray(goal, dtype=float)
    n_dof = 6
    n_basis = basis.n_basis

    xi1, xi2, h = position_terms(basis, t, t_b)
    h_nudges, h_goal = h[:, :-1], h[:, -1]

    block = n_basis + 1
    nudge_idx = np.concatenate([np.arange(d * block, d * block + n_basis) for d in range(n_dof)])
    goal_idx = np.array([d * block + n_basis for d in range(n_dof)])
    mu_nudges = mu_wg[nudge_idx]                            # (6*n_basis,)
    sigma_nudges = sigma_wg[np.ix_(nudge_idx, nudge_idx)]   # (6*n_basis, 6*n_basis), joint

    g_d = mu_wg[goal_idx[:3]]   # demonstrated position goal, recovered from mu (see docstring)
    gamma, rot = scaling(y0_d[:3], g_d, y0[:3], goal[:3])

    # The one linear map: position's nudge weights get mixed by gamma*rot
    # (Cai & Liu); orientation's are left alone (mixed by the identity).
    # Built from the FULL joint sigma_nudges above, so any real correlation
    # between any two of the 6 degrees of freedom -- not just within
    # position or within orientation -- is carried through correctly.
    mixing = block_diag(gamma * rot, np.eye(3))              # (6, 6)
    big_map = np.kron(mixing, h_nudges)                      # (6*len(t), 6*n_basis)

    boundary_mean = np.concatenate([xi1 * y0[d] + xi2 * dy0[d] for d in range(n_dof)])
    goal_term = np.concatenate([h_goal * goal[d] for d in range(n_dof)])
    mean = boundary_mean + big_map @ mu_nudges + goal_term
    cov = big_map @ sigma_nudges @ big_map.T + sigma_n ** 2 * np.eye(big_map.shape[0])
    return mean, cov
