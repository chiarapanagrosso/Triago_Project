"""Pure geometry helpers for the live perception debug plotter.

The helpers deliberately avoid ROS and matplotlib imports so they can be tested
without a running ROS graph or display server.
"""

from __future__ import annotations

import math
import re
from typing import Optional, Sequence

import numpy as np


_TRACK_NAMESPACE = re.compile(r"^(?:object|target|obstacle)_(\d+)$")


def track_id_from_namespace(namespace: str, marker_id: int) -> Optional[int]:
    """Return the persistent track ID encoded by a perception marker namespace.

    Canonical RGB-D output uses ``object_<id>`` while internal/legacy streams use
    ``target_<id>`` or ``obstacle_<id>``. The marker ID is accepted as a
    fallback only for those known namespace families.
    """

    match = _TRACK_NAMESPACE.match(str(namespace))
    if match is None:
        return None
    parsed = int(match.group(1))
    return parsed if parsed >= 0 else int(marker_id)


def quaternion_to_yaw_xyzw(quaternion: Sequence[float]) -> float:
    """Return Z yaw in radians from an ``[x, y, z, w]`` quaternion."""

    q = np.asarray(quaternion, dtype=float).reshape(4)
    norm = float(np.linalg.norm(q))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("quaternion must be finite and non-zero")
    x, y, z, w = q / norm
    sin_yaw = 2.0 * (w * z + x * y)
    cos_yaw = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(sin_yaw, cos_yaw)


def rotated_rectangle_xy(
    center_xy: Sequence[float],
    size_xy: Sequence[float],
    yaw: float,
    *,
    close: bool = True,
) -> np.ndarray:
    """Return world-frame corners of a Z-aligned rectangle."""

    center = np.asarray(center_xy, dtype=float).reshape(2)
    size = np.asarray(size_xy, dtype=float).reshape(2)
    if np.any(~np.isfinite(center)) or np.any(~np.isfinite(size)):
        raise ValueError("rectangle center and size must be finite")
    if np.any(size < 0.0):
        raise ValueError("rectangle size must be non-negative")

    half_x, half_y = 0.5 * size
    local = np.asarray(
        [
            [-half_x, -half_y],
            [half_x, -half_y],
            [half_x, half_y],
            [-half_x, half_y],
        ],
        dtype=float,
    )
    c = math.cos(float(yaw))
    s = math.sin(float(yaw))
    rotation = np.asarray([[c, -s], [s, c]], dtype=float)
    world = local @ rotation.T + center
    if close:
        world = np.vstack((world, world[0]))
    return world


def projected_half_extent_xy(
    size_xy: Sequence[float], yaw: float, axis_index: int
) -> float:
    """Project a rotated rectangle's half extent onto world X or world Y."""

    size = np.asarray(size_xy, dtype=float).reshape(2)
    if axis_index not in (0, 1):
        raise ValueError("axis_index must be 0 (X) or 1 (Y)")
    c = abs(math.cos(float(yaw)))
    s = abs(math.sin(float(yaw)))
    if axis_index == 0:
        return 0.5 * (c * size[0] + s * size[1])
    return 0.5 * (s * size[0] + c * size[1])


def stable_subsample(points: np.ndarray, max_points: int) -> np.ndarray:
    """Return a deterministic, approximately uniform subset of a point array."""

    array = np.asarray(points)
    if array.ndim != 2:
        raise ValueError("points must be a two-dimensional array")
    if max_points < 1:
        raise ValueError("max_points must be positive")
    if len(array) <= max_points:
        return array
    indices = np.linspace(0, len(array) - 1, max_points, dtype=np.int64)
    return array[indices]
