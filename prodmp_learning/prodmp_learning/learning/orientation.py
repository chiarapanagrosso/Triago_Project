"""Orientation as rotation vectors relative to a reference.

Step 3 of the offline pipeline. [Addition]: none of the three trusted
sources cover orientation. Rotation vectors add and average like ordinary
numbers as long as the angle from the reference stays well below 180
degrees, unlike quaternion components, whose component-wise average is not
generally a valid rotation.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def reference_orientation(demonstrations):
    """The average of every demonstration's starting orientation.
    [Addition]: scipy's Rotation.mean() finds the rotation minimising the
    sum of squared angular distances to the inputs.
    """
    starts = Rotation.concatenate([d.orientation[0] for d in demonstrations])
    return starts.mean()


def to_rotation_vectors(orientation, reference):
    """Rotation vector of `orientation` relative to `reference`: the axis to
    turn about, scaled by the angle turned, in radians. [Addition]."""
    return (reference.inv() * orientation).as_rotvec()


def max_angle_from_reference(orientation, reference):
    """Largest angle (radians) any sample turns away from `reference` -- how
    close the data comes to the 180-degree point where a rotation vector's
    direction is no longer well defined."""
    return (reference.inv() * orientation).magnitude().max()
