"""Turning many demonstrations' weights into one mean and one covariance.
Step 7 of the offline pipeline.

[Addition, Chiara's instruction -- not Li et al.'s own estimator]: the
textbook approach (and Li et al.'s own Eqs. 16-17, which only describe how
a *given* Gaussian over the weights propagates to a trajectory, not how to
estimate that Gaussian) would set the mean to the sample average of every
demonstration's own fitted weights, and the covariance to their spread
around that same sample average. Here the mean is instead fixed to the
weights of *the mean path itself* (mean_path.py: the DBA barycenter, or
normalisation's plain average) -- the one trajectory Stage 4 was already
built to validate as the representative shape -- and the covariance is the
spread of every individual demonstration's own weights around that fixed
point, not around their own average.

Those two means need not coincide: fitting is linear, so they are
mathematically identical only if the mean path is exactly the elementwise
average of the demonstrations at every matched instant with matched
boundary conditions. DBA's mean path is not exactly that (it is filtered by
the post-convergence smoothing pass, alignment.py), so the two definitions
generally differ there.

Because the mean here is fixed and external to {per-demonstration weights},
not estimated from them, the unbiased spread estimator divides by N, not
N-1: Bessel's correction corrects for a mean estimated from the same
samples, which does not apply when the mean comes from somewhere else.
"""
import numpy as np

from . import fit
from .mean_path import mean_path
from .orientation import reference_orientation


def weights_distribution(mean_demo, demonstrations, basis, reference, method="position",
                          shrinkage=1e-6, **fit_kwargs):
    """mu = weights of `mean_demo`; sigma = spread of every demonstration's
    own weights around mu (not around their own sample mean), divided by N.

    `shrinkage` [Addition, not fixed by any source]: added to the diagonal
    so sigma stays invertible with few demonstrations (here, 7) and many
    weights (6 DoFs * 26 each = 156) -- far fewer samples than dimensions.

    Returns (mu, sigma, per_demo_weights): `per_demo_weights` (one row per
    demonstration) is exposed for validation (leave-one-out, reconstruction
    checks), not just the two summary statistics.
    """
    mu = fit.fit_demo(mean_demo, basis, reference, method=method, **fit_kwargs)
    per_demo = np.stack([
        fit.fit_demo(d, basis, reference, method=method, **fit_kwargs) for d in demonstrations
    ])
    deviations = per_demo - mu
    sigma = (deviations.T @ deviations) / len(demonstrations)
    sigma = sigma + shrinkage * np.eye(len(mu))
    return mu, sigma, per_demo


def learn(demonstrations, basis, align_method="normalization", fit_method="position",
          shrinkage=1e-6, n_points=400, align_kwargs=None, fit_kwargs=None):
    """The full Step 6+7 pipeline for one (alignment, fitting) combination:
    build the mean path, fit it and every demonstration, and derive the
    distribution from them per `weights_distribution`'s rule.

    Returns (mu, sigma, mean_demo, per_demo_weights, trajectories):
    `trajectories` are the demonstrations on the shared clock the mean path
    was built from (mean_path.py) -- exposed because validation needs to
    pair each row of `per_demo_weights` with the demonstration it came from.
    """
    reference = reference_orientation(demonstrations)
    demo, trajectories = mean_path(demonstrations, method=align_method, n_points=n_points,
                                    **(align_kwargs or {}))
    mu, sigma, per_demo = weights_distribution(demo, trajectories, basis, reference,
                                                method=fit_method, shrinkage=shrinkage,
                                                **(fit_kwargs or {}))
    return mu, sigma, demo, per_demo, trajectories
