"""One representative Demonstration -- what the mean weights are fitted to
(see distribution.py). [Addition]: none of the three sources need this
concept; it exists because Chiara's chosen estimator (distribution.py)
defines the mean of the weight distribution as "the weights of the mean
path", not as a sample average of per-demonstration weights, so the mean
path itself must be built as one concrete trajectory.

Its position is the real, converged (and smoothed) DBA barycenter. DBA's own
iteration never touches orientation (align_with_dba), so its orientation is
a plain average of the barycenter-aligned demonstrations' rotation vectors,
not a second barycenter algorithm.

The aligned demonstrations are returned too -- these are "the other
trajectories of the training set" distribution.py fits individually for the
covariance.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from .alignment import align_with_dba
from .demos import Demonstration
from .orientation import reference_orientation, to_rotation_vectors


def _resample_rotvec(demonstrations, progress_of, reference, s):
    return np.stack([
        np.stack([np.interp(s, progress_of(d), to_rotation_vectors(d.orientation, reference)[:, k])
                  for k in range(3)], axis=1)
        for d in demonstrations
    ])


def mean_path(demonstrations, n_points=400, **align_kwargs):
    """Returns (mean_demo, trajectories): `mean_demo` is the representative
    Demonstration; `trajectories` are the demonstrations aligned onto its
    clock, for distribution.py to fit individually.
    """
    reference = reference_orientation(demonstrations)
    mean_duration = float(np.mean([d.t[-1] - d.t[0] for d in demonstrations]))

    trajectories, barycenter, _, _ = align_with_dba(demonstrations, dtw_points=n_points, **align_kwargs)
    s = np.linspace(0.0, 1.0, n_points)
    position = barycenter
    rotvec = _resample_rotvec(trajectories, lambda d: s, reference, s).mean(axis=0)

    t = s * mean_duration
    orientation = reference * Rotation.from_rotvec(rotvec)
    mean_demo = Demonstration(t=t, position=position, orientation=orientation, source="mean(dba)")
    return mean_demo, trajectories
