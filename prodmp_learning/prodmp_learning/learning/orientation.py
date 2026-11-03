"""Orientation as rotation vectors relative to a reference.

Step 3 of the offline pipeline. [Addition]: none of the three trusted
sources cover orientation. Rotation vectors add and average like ordinary
numbers as long as the angle from the reference stays well below 180
degrees, unlike quaternion components, whose component-wise average is not
generally a valid rotation. `reference_orientation` therefore picks the
reference so that this holds even for tasks that turn the hand by ~180
degrees (see its docstring).
"""
import numpy as np
from scipy.spatial.transform import Rotation


def _midpoint_orientation(orientation):
    """The orientation halfway ALONG the demonstration's own rotation path.

    Halfway is measured by accumulated turning (arc length), not by time and
    not as "the rotation between start and end": when start and end are
    (near) 180 degrees apart, that second definition has two equally good
    answers (turn either way round), and it is the demonstrated path that
    says which one this task uses.
    """
    steps = (orientation[:-1].inv() * orientation[1:]).magnitude()
    arc = np.concatenate([[0.0], np.cumsum(steps)])
    if arc[-1] < 1e-9:
        return orientation[0]
    return orientation[int(np.searchsorted(arc, 0.5 * arc[-1]))]


def reference_orientation(demonstrations):
    """The rotation every demonstration's rotation vector is measured from:
    the average of the demonstrations' MID-PATH orientations.

    [Addition] Previously the average of the starting orientations. A
    rotation vector is only continuous while the angle from its reference
    stays below 180 degrees; when a task turns the hand by (about) 180
    degrees relative to where it starts -- e.g. a top-down grasp -- the
    vector wraps to the opposite axis mid-recording, which shows up as
    jumps in the signals and ruins averaging and fitting. Measuring from the
    middle of the motion instead keeps every sample within about half of
    the total turn (~90 degrees for a 180 degree task). The reference is
    stored in the model file, so nothing downstream assumes it is the start
    (`y0_d` carries the start rotation vector explicitly).
    scipy's Rotation.mean() finds the rotation minimising the sum of squared
    angular distances to the inputs.
    """
    mids = Rotation.concatenate([_midpoint_orientation(d.orientation) for d in demonstrations])
    return mids.mean()


def to_rotation_vectors(orientation, reference):
    """Rotation vector of `orientation` relative to `reference`: the axis to
    turn about, scaled by the angle turned, in radians. [Addition]."""
    return (reference.inv() * orientation).as_rotvec()


def max_angle_from_reference(orientation, reference):
    """Largest angle (radians) any sample turns away from `reference` -- how
    close the data comes to the 180-degree point where a rotation vector's
    direction is no longer well defined."""
    return (reference.inv() * orientation).magnitude().max()
