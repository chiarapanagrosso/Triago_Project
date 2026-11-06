"""Loading recorded demonstrations from disk into one uniform structure.

Step 1 of the offline pipeline. Not part of any of the three trusted sources.
"""
import glob
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class Demonstration:
    """One demonstration.

    t : array (n,) -- seconds, starting at 0 for this file.
    position : array (n, 3) -- x, y, z in metres.
    orientation : scipy Rotation, length n -- one rotation per sample, kept
        as Rotation objects (never raw quaternion components) so that sign
        ambiguity (q and -q represent the same rotation) never needs
        separate handling downstream.
    source : str -- the file this came from, for traceability.
    velocity : array (n, 3) or None -- linear velocity in m/s, as measured
        live by the robot's own state (Stage 7's demo_recorder_node), not
        derived from `position`. None for files recorded before Stage 7, or
        by anything else that only writes the original 8-column format.
        [Addition, Chiara's instruction]: lets the forcing route
        (fit_forcing.py) differentiate only once (velocity -> acceleration)
        instead of twice (position -> velocity -> acceleration) when this
        is available, since differentiating noisy position data twice is
        the main reason the forcing route reconstructs worse than the
        position route (see the Stage 7 proposal / build log).
    angular_velocity : array (n, 3) or None -- same idea, in rad/s, from the
        live state's twist. [Scope note]: not yet used by anything
        downstream -- it is not the same quantity as a rotation vector's
        own rate of change and needs its own conversion before it could
        replace that differentiation (prodmp_processing's own
        rotvec_rate_to_angular_velocity does the reverse of that mapping).
        Recorded now because it costs nothing to capture, not because
        anything reads it yet.
    """
    t: np.ndarray
    position: np.ndarray
    orientation: Rotation
    source: str
    velocity: np.ndarray = None
    angular_velocity: np.ndarray = None


def load_demonstrations(directory, pattern="*.csv"):
    """Load every CSV demonstration matching `pattern` in `directory`.

    Expects columns time, pos_x, pos_y, pos_z, quat_x, quat_y, quat_z,
    quat_w -- the format prodmp_processing already records. Two more column
    groups are read when present -- vel_x/y/z and ang_vel_x/y/z (Stage 7's
    demo_recorder_node) -- and left as None otherwise, so files recorded
    before Stage 7 (or by anything else writing only the original 8-column
    format) still load unchanged.
    """
    files = sorted(glob.glob(str(Path(directory) / pattern)))
    if not files:
        raise FileNotFoundError(f"no files matching {pattern!r} in {directory}")
    demos = []
    for f in files:
        data = np.genfromtxt(f, delimiter=",", names=True)
        names = data.dtype.names
        # The recorder can log the same sim-clock stamp more than once (the
        # state topic runs faster than the simulation clock advances). Times
        # must be strictly increasing for interpolation, so keep the first
        # row of every repeated stamp and drop the rest.
        keep = np.concatenate([[True], np.diff(data["time"]) > 0.0])
        data = data[keep]
        t = data["time"] - data["time"][0]
        position = np.stack([data["pos_x"], data["pos_y"], data["pos_z"]], axis=1)
        quat = np.stack([data["quat_x"], data["quat_y"], data["quat_z"], data["quat_w"]], axis=1)
        velocity = (np.stack([data["vel_x"], data["vel_y"], data["vel_z"]], axis=1)
                    if "vel_x" in names else None)
        angular_velocity = (np.stack([data["ang_vel_x"], data["ang_vel_y"], data["ang_vel_z"]], axis=1)
                            if "ang_vel_x" in names else None)
        demos.append(Demonstration(t=t, position=position, orientation=Rotation.from_quat(quat),
                                    source=f, velocity=velocity, angular_velocity=angular_velocity))
    return demos
