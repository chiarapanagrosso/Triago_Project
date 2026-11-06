"""Step 8: one self-describing model file, saved and loaded back.

[Addition]: none of the three sources specify a file format. Every setting
needed to rebuild the exact same basis and reconstruct trajectories from
the saved mean and covariance is stored inside the file itself -- so a
later change to a default constant elsewhere in the code (n_basis, alpha,
which ridge was used, ...) can never silently change what an
already-saved model means.
"""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

FORMAT_VERSION = 2
DOF_LABELS = ("position_x", "position_y", "position_z",
              "rotation_vector_1", "rotation_vector_2", "rotation_vector_3")


def save_model(path, mu, sigma, reference, mean_duration, alpha, alpha_x, n_basis,
               demo_sources, y0_d, ridge, shrinkage):
    """Write `path` (a .npz file) with the learned distribution and every
    setting needed to reproduce it.

    `y0_d` : array (6,) -- the mean path's own demonstrated boundary
    position, all 6 degrees of freedom [Addition, Stage 8, format version 2]:
    needed to retarget the learned shape to a new start/goal
    (core/generalization.py's Cai & Liu rotation compares the *demonstrated*
    start-to-goal direction against the new one). The demonstrated *goal*
    needed for the same comparison does not need its own field: it is
    exactly each degree of freedom's own last fitted weight, already inside
    `mu` (see fit_position.py).

    Creates any missing parent directories first [Addition], matching every
    other output path in this package (the validation plotter's `--out`).
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        format_version=FORMAT_VERSION,
        mu=np.asarray(mu),
        sigma=np.asarray(sigma),
        reference_quat=reference.as_quat(),
        mean_duration=float(mean_duration),
        alpha=float(alpha),
        alpha_x=float(alpha_x),
        n_basis=int(n_basis),
        dof_labels=np.array(DOF_LABELS),
        demo_sources=np.array([str(s) for s in demo_sources]),
        y0_d=np.asarray(y0_d, dtype=float),
        ridge=float(ridge),
        shrinkage=float(shrinkage),
    )


class Model:
    """What `load_model` returns. `mu`/`sigma` are DoF-major, matching
    core/distribution.py's convention; `alpha`, `alpha_x`, `n_basis`
    rebuild the exact basis (`PositionBasis(1.0, alpha, alpha_x, n_basis)`
    -- always tau=1.0, per fit_position.py's duration-invariance);
    `mean_duration` is the real-seconds duration to roll the basis out at.
    """

    def __init__(self, format_version, mu, sigma, reference, mean_duration,
                 alpha, alpha_x, n_basis, dof_labels, demo_sources, y0_d, ridge, shrinkage):
        self.format_version = format_version
        self.mu = mu
        self.sigma = sigma
        self.reference = reference
        self.mean_duration = mean_duration
        self.alpha = alpha
        self.alpha_x = alpha_x
        self.n_basis = n_basis
        self.dof_labels = dof_labels
        self.demo_sources = demo_sources
        self.y0_d = y0_d
        self.ridge = ridge
        self.shrinkage = shrinkage


def load_model(path):
    """Fields a file may carry beyond these (older files also store
    align_method/fit_method labels) are ignored."""
    data = np.load(path, allow_pickle=False)
    format_version = int(data["format_version"])
    if format_version != FORMAT_VERSION:
        raise ValueError(f"model file format version {format_version} is not the "
                          f"supported version {FORMAT_VERSION}")
    return Model(
        format_version=format_version,
        mu=data["mu"],
        sigma=data["sigma"],
        reference=Rotation.from_quat(data["reference_quat"]),
        mean_duration=float(data["mean_duration"]),
        alpha=float(data["alpha"]),
        alpha_x=float(data["alpha_x"]),
        n_basis=int(data["n_basis"]),
        dof_labels=tuple(str(s) for s in data["dof_labels"]),
        demo_sources=tuple(str(s) for s in data["demo_sources"]),
        y0_d=data["y0_d"],
        ridge=float(data["ridge"]),
        shrinkage=float(data["shrinkage"]),
    )
