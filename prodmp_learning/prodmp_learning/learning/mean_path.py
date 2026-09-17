"""One representative Demonstration for a chosen alignment method -- what
Stage 5's mean weights are fitted to (see distribution.py). [Addition]: none
of the three sources need this concept; it exists because Chiara's chosen
estimator (distribution.py) defines the mean of the weight distribution as
"the weights of the mean path", not as a sample average of per-demonstration
weights, so the mean path itself must be built as one concrete trajectory.

Normalisation has no averaging algorithm of its own (align.normalize_duration
is a pass-through), so its mean path is a plain, instant-by-instant average
of every demonstration resampled onto a shared 0-1 progress fraction --
exactly the "Normalisation" row already shown in the Stage 4 validation
figures. DBA's mean path is the real, converged (and smoothed) barycenter
for position; DBA's own iteration never touches orientation (align_with_dba),
so its mean path's orientation is, likewise, a plain average -- of the
barycenter-aligned demonstrations' rotation vectors, not a second barycenter
algorithm.

Both branches also return the demonstrations on the shared clock the mean
path was built from (aligned, for DBA; the cleaned demonstrations themselves,
for normalisation, since fitting works in progress fraction and needs no
common absolute clock) -- these are "the other trajectories of the training
set" distribution.py fits individually for the covariance.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from .alignment import align_with_dba, normalize_duration
from .demos import Demonstration
from .orientation import reference_orientation, to_rotation_vectors


def _resample_rotvec(demonstrations, progress_of, reference, s):
    return np.stack([
        np.stack([np.interp(s, progress_of(d), to_rotation_vectors(d.orientation, reference)[:, k])
                  for k in range(3)], axis=1)
        for d in demonstrations
    ])


def mean_path(demonstrations, method="normalization", n_points=400, **align_kwargs):
    """Returns (mean_demo, trajectories): `mean_demo` is the representative
    Demonstration for `method`; `trajectories` are the demonstrations on the
    shared clock it was built from, for distribution.py to fit individually.
    """
    reference = reference_orientation(demonstrations)
    mean_duration = float(np.mean([d.t[-1] - d.t[0] for d in demonstrations]))

    if method == "normalization":
        trajectories = normalize_duration(demonstrations)
        s = np.linspace(0.0, 1.0, n_points)
        progress_of = lambda d: (d.t - d.t[0]) / (d.t[-1] - d.t[0])
        position = np.mean([
            np.stack([np.interp(s, progress_of(d), d.position[:, k]) for k in range(3)], axis=1)
            for d in trajectories
        ], axis=0)
        rotvec = _resample_rotvec(trajectories, progress_of, reference, s).mean(axis=0)
    elif method == "dba":
        trajectories, barycenter, _, _ = align_with_dba(demonstrations, dtw_points=n_points, **align_kwargs)
        s = np.linspace(0.0, 1.0, n_points)
        position = barycenter
        rotvec = _resample_rotvec(trajectories, lambda d: s, reference, s).mean(axis=0)
    else:
        raise ValueError(f"unknown alignment method {method!r}; use 'normalization' or 'dba'")

    t = s * mean_duration
    orientation = reference * Rotation.from_rotvec(rotvec)
    mean_demo = Demonstration(t=t, position=position, orientation=orientation, source=f"mean({method})")
    return mean_demo, trajectories
