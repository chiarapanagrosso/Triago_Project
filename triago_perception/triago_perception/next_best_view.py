"""Generate deterministic Cartesian camera viewpoints around a scene target."""  # Describe the planner module.

from __future__ import annotations  # Keep annotations compatible with older Python versions.

from typing import Iterable, List  # Describe accepted vector collections.

import numpy as np  # Provide vector and matrix operations.

from triago_perception.head_motion_geometry import look_at_optical_pose  # Reuse the tested optical look-at convention.


class NextBestViewPlanner:  # Encapsulate Cartesian viewpoint generation independently from ROS control.
    """Build optical-frame poses around a target using configurable offsets."""  # Explain the planner contract.

    def __init__(self, flat_offsets: Iterable[float]) -> None:  # Construct the planner from flattened xyz offsets.
        values = np.asarray(list(flat_offsets), dtype=float)  # Convert launch parameters into a numeric array.
        if values.size < 3 or values.size % 3 != 0:  # Require one or more complete xyz offsets.
            raise ValueError("view_offsets must contain N*3 values")  # Report malformed configuration early.
        if not np.all(np.isfinite(values)):  # Reject NaN or infinite viewpoint coordinates.
            raise ValueError("view_offsets must contain only finite values")  # Prevent invalid commands reaching TSID.
        self._offsets = values.reshape((-1, 3))  # Store one Cartesian offset per planned view.

    @property  # Expose the number of configured candidate views without mutation.
    def view_count(self) -> int:  # Return the number of generated viewpoints.
        return int(self._offsets.shape[0])  # Convert NumPy shape to a plain integer.

    def plan(self, target_position: Iterable[float]) -> List[np.ndarray]:  # Generate world-to-optical target poses.
        target = np.asarray(list(target_position), dtype=float)  # Convert the target into a deterministic vector.
        if target.shape != (3,) or not np.all(np.isfinite(target)):  # Validate the target before generating motion.
            raise ValueError("target_position must contain three finite values")  # Explain invalid target input.
        return [look_at_optical_pose(target + offset, target) for offset in self._offsets]  # Point every optical +Z axis at the target.
