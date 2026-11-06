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
    """
    t: np.ndarray
    position: np.ndarray
    orientation: Rotation
    source: str


def load_demonstrations(directory, pattern="*.csv"):
    """Load every CSV demonstration matching `pattern` in `directory`.

    Expects columns time, pos_x, pos_y, pos_z, quat_x, quat_y, quat_z,
    quat_w -- the format data_recorder_node records. Any other columns are
    ignored.
    """
    files = sorted(glob.glob(str(Path(directory) / pattern)))
    if not files:
        raise FileNotFoundError(f"no files matching {pattern!r} in {directory}")
    demos = []
    for f in files:
        data = np.genfromtxt(f, delimiter=",", names=True)
        # The recorder can log the same sim-clock stamp more than once (the
        # state topic runs faster than the simulation clock advances). Times
        # must be strictly increasing for interpolation, so keep the first
        # row of every repeated stamp and drop the rest.
        keep = np.concatenate([[True], np.diff(data["time"]) > 0.0])
        data = data[keep]
        t = data["time"] - data["time"][0]
        position = np.stack([data["pos_x"], data["pos_y"], data["pos_z"]], axis=1)
        quat = np.stack([data["quat_x"], data["quat_y"], data["quat_z"], data["quat_w"]], axis=1)
        demos.append(Demonstration(t=t, position=position, orientation=Rotation.from_quat(quat),
                                    source=f))
    return demos
