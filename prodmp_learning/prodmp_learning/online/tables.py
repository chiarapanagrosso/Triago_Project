"""The trajectory distribution the shared-autonomy arbitrator arbitrates over:
mean path and per-sample covariance, for one generalization specification.

Stage 9. [Addition]: not part of any of the three trusted sources. This is
`core/generalization.py`'s maths, evaluated the way the arbitrator consumes
it: on the arbitrator's own sample grid (`dt`), reduced to one 3x3 position
block and one 3x3 orientation block per sample instead of the full
(6 * n) x (6 * n) covariance, which for a 24 s path at 100 Hz would be ~1.7 GB.
The blocks are taken from the SAME joint 6-DoF covariance, so learned
correlation between position axes (and between orientation axes) is kept;
only the cross terms between position and orientation, which the arbitrator
does not use, are dropped.

No ROS imports: testable on its own, and shared by the arbitrator and the
reference generator so both see the identical trajectory.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import block_diag

from ..core.boundary import position_terms
from ..core.position_basis import PositionBasis
from ..core.spatial_scaling import scaling

_BASIS_CACHE = {}


def basis_for(model):
    """The basis the model was learned with, rebuilt from its own saved
    settings (never from module defaults), cached per settings."""
    key = (model.alpha, model.alpha_x, model.n_basis)
    if key not in _BASIS_CACHE:
        _BASIS_CACHE[key] = PositionBasis(1.0, model.alpha, model.alpha_x, model.n_basis,
                                          t_end=1.0, points_per_tau=2000)
    return _BASIS_CACHE[key]


@dataclass
class ReferenceTables:
    """One generalization, ready for the arbitrator. Position in metres,
    orientation as rotation vectors (rad) relative to `reference`."""
    mu_position: np.ndarray        # (n, 3)
    sigma_position: np.ndarray     # (n, 3, 3)
    mu_orientation: np.ndarray     # (n, 3)
    sigma_orientation: np.ndarray  # (n, 3, 3)
    tau: float
    n_active: int


def demonstrated_goal(model):
    """(position (3,), orientation rotvec (3,)) the model was fitted to end
    at: each DoF's own last weight is its fitted goal (see core/
    generalization.py)."""
    block = model.n_basis + 1
    goal = np.array([model.mu[d * block + model.n_basis] for d in range(6)])
    return goal[:3], goal[3:]


def demonstrated_start(model):
    """(position (3,), orientation rotvec (3,)) of the mean path's start."""
    return np.asarray(model.y0_d[:3], dtype=float), np.asarray(model.y0_d[3:], dtype=float)


def build_reference_tables(model, start_position, goal_position, tau, dt,
                           goal_orientation_rotvec=None, settle_motion_tol_m=1e-5):
    """Generalize `model` to `start_position` -> `goal_position` (and, when
    given, a new goal orientation) and sample it every `dt` seconds.

    The orientation start is always the model's own demonstrated start
    rotation vector: the generalization message has no field for a live
    start orientation (see online/reference_generator.py).
    `goal_orientation_rotvec=None` keeps the demonstrated goal orientation.
    """
    start_position = np.asarray(start_position, dtype=float)
    goal_position = np.asarray(goal_position, dtype=float)
    basis = basis_for(model)
    n_basis = model.n_basis
    block = n_basis + 1

    n = int(tau / dt) + 1
    t = np.minimum(np.arange(n) * dt / tau, 1.0)

    _, start_ori = demonstrated_start(model)
    _, goal_ori_d = demonstrated_goal(model)
    goal_ori = goal_ori_d if goal_orientation_rotvec is None else np.asarray(goal_orientation_rotvec, float)
    y0 = np.concatenate([start_position, start_ori])
    goal = np.concatenate([goal_position, goal_ori])

    xi1, xi2, h = position_terms(basis, t, 0.0)
    h_nudges, h_goal = h[:, :-1], h[:, -1]

    nudge_idx = np.concatenate([np.arange(d * block, d * block + n_basis) for d in range(6)])
    mu_nudges = model.mu[nudge_idx].reshape(6, n_basis)
    sigma_nudges = model.sigma[np.ix_(nudge_idx, nudge_idx)].reshape(6, n_basis, 6, n_basis)

    y0_d_position = np.asarray(model.y0_d[:3], dtype=float)
    g_d_position, _ = demonstrated_goal(model)
    gamma, rot = scaling(y0_d_position, g_d_position, start_position, goal_position)
    mixing = block_diag(gamma * rot, np.eye(3))                       # (6, 6)

    # mean: boundary term + mixed nudges + goal term (dy0 = 0)
    mixed_mu = mixing @ mu_nudges                                      # (6, n_basis)
    mean = np.stack([xi1 * y0[d] + h_nudges @ mixed_mu[d] + h_goal * goal[d] for d in range(6)], axis=1)

    # covariance, one 6x6 block per sample: q[k, c, d] = h_k Sigma_cd h_k^T, then mixed
    q = np.einsum('kn,cndm,km->kcd', h_nudges, sigma_nudges, h_nudges, optimize=True)
    cov = np.einsum('ac,kcd,bd->kab', mixing, q, mixing, optimize=True)
    cov = 0.5 * (cov + np.swapaxes(cov, 1, 2))

    seg = np.linalg.norm(np.diff(mean[:, :3], axis=0), axis=1)
    moving = np.where(seg > settle_motion_tol_m)[0]
    n_active = int(moving[-1]) + 2 if moving.size else n
    n_active = max(2, min(n, n_active))

    return ReferenceTables(
        mu_position=mean[:, :3], sigma_position=cov[:, :3, :3],
        mu_orientation=mean[:, 3:], sigma_orientation=cov[:, 3:, 3:],
        tau=float(tau), n_active=n_active)
