"""Pure path-geometry helpers for the haptic guidance geometry.

Local tangents of the learned trajectory (translation in R^3, rotation on
SO(3)) and the arc-length look-ahead index. The tube law that uses them lives
in haption_force_manager's GuidanceVecFieldFeedback; this module only
describes the path.

The angular tangent is estimated from neighbouring trajectory quaternions and
is expressed in the same fixed frame as the operator twist, so translation and
rotation share one convention without privileged axes.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from prodmp_processing.prodmp_extractor import (
    _quat_conjugate,
    _quat_multiply,
    _quat_to_rotvec,
    rotvec_to_quaternion,
)


def _window_bounds(
    trajectory_length: int,
    index: int,
    half_window: int,
    active_length: int,
) -> Tuple[int, int]:
    """Return a clipped centered finite-difference window."""
    active_length = max(1, min(int(active_length), int(trajectory_length)))
    index = max(0, min(int(index), active_length - 1))
    half_window = max(1, int(half_window))
    return max(0, index - half_window), min(active_length - 1, index + half_window)


def trajectory_tangent_and_speed(
    trajectory: np.ndarray,
    index: int,
    dt: float,
    half_window: int,
    active_length: int,
    min_speed: float = 0.0,
) -> Tuple[np.ndarray, float]:
    """Local translational unit tangent and speed at ``index``.

    ``min_speed`` [m/s] is the smallest window-averaged speed the direction
    is trusted at; below it the tangent is treated as UNKNOWN (returns zero)
    rather than as "genuinely zero". The default zero-vs-nonzero check alone
    (``distance < 1e-12``) only ever catches an EXACTLY stationary window --
    it lets through a window that barely moved (a few microns near where
    "the demonstrated motion starts at rest", already a known property of
    these rollouts -- see lookahead_distance_m's docstring), whose
    delta/distance is then a unit vector pointing in whatever direction
    floating-point/discretisation noise in that tiny displacement happens to
    lie: a well-defined but physically meaningless direction. A caller that
    renders that direction (near start/goal, where this noise floor bites
    hardest) turns a few microns of numerical noise into a real,
    wildly-swinging torque -- the mechanism behind "the device starts
    rotating almost randomly" at low-covariance points. 0.0 (the default) preserves the
    original exactly-zero-only behaviour for callers that have not opted in
    to a physical threshold."""
    trajectory = np.asarray(trajectory, dtype=float)
    lo, hi = _window_bounds(len(trajectory), index, half_window, active_length)
    if hi <= lo:
        return np.zeros(3), 0.0

    delta = trajectory[hi] - trajectory[lo]
    distance = float(np.linalg.norm(delta))
    window_time = (hi - lo) * float(dt)
    speed = distance / window_time if window_time > 1e-12 else 0.0
    if distance < 1e-12 or speed < max(float(min_speed), 0.0):
        return np.zeros(3), speed
    return delta / distance, speed


def arc_length_lookahead_index(
    cumulative_arc: np.ndarray,
    index: int,
    distance: float,
    active_endpoint: int,
) -> int:
    """First sample at least ``distance`` of path length beyond ``index``.

    ``cumulative_arc[k]`` is the path length from sample 0 to sample ``k``.
    The result is clamped to ``active_endpoint``.  A fixed number of samples
    covers almost no distance where the demonstrated motion starts at rest,
    so a sample look-ahead alone leaves the guidance target on top of the
    nearest point there; this bounds it from below in metres instead.
    """
    index = max(0, min(int(index), int(active_endpoint)))
    if distance <= 0.0:
        return index
    target_arc = float(cumulative_arc[index]) + float(distance)
    found = int(np.searchsorted(cumulative_arc[:active_endpoint + 1], target_arc))
    return min(found, int(active_endpoint))


def trajectory_angular_tangent_and_speed(
    orientation_trajectory: np.ndarray,
    q0: np.ndarray,
    index: int,
    dt: float,
    half_window: int,
    active_length: int,
    min_speed: float = 0.0,
) -> Tuple[np.ndarray, float]:
    """Local spatial angular-twist direction and angular speed at ``index``.

    ``orientation_trajectory`` contains rotation vectors relative to ``q0``.
    The endpoint quaternions of a centered window are reconstructed and the
    shortest spatial relative rotation ``q_hi * inverse(q_lo)`` is divided by
    the window duration.  Its direction is the free rotational axis.

    ``min_speed`` [rad/s] is the smallest window-averaged angular speed the
    axis is trusted at; below it the axis is treated as UNKNOWN (returns
    zero) rather than as "genuinely zero" -- see trajectory_tangent_and_
    speed's docstring for why this matters: near start/goal, where the
    orientation has nearly converged, a barely-changing orientation
    yields an axis dominated by numerical noise in that tiny rotation,
    rendered as a wildly-swinging torque at high gain -- "the device starts
    rotating almost randomly". 0.0 (the default) preserves the original
    exactly-zero-only behaviour for callers that have not opted in to a
    physical threshold."""
    orientation_trajectory = np.asarray(orientation_trajectory, dtype=float)
    q0 = _normalized_quaternion(q0)
    lo, hi = _window_bounds(
        len(orientation_trajectory), index, half_window, active_length)
    if hi <= lo:
        return np.zeros(3), 0.0

    window_time = (hi - lo) * float(dt)
    if window_time <= 1e-12:
        return np.zeros(3), 0.0

    q_lo = _normalized_quaternion(
        rotvec_to_quaternion(orientation_trajectory[lo], q0))
    q_hi = _normalized_quaternion(
        rotvec_to_quaternion(orientation_trajectory[hi], q0))
    q_delta_spatial = _quat_multiply(q_hi, _quat_conjugate(q_lo))
    angular_displacement = _quat_to_rotvec(q_delta_spatial)
    angular_velocity = angular_displacement / window_time
    speed = float(np.linalg.norm(angular_velocity))
    if speed < max(float(min_speed), 1e-12):
        return np.zeros(3), speed
    return angular_velocity / speed, speed


def _normalized_quaternion(quaternion: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion, dtype=float)
    norm = float(np.linalg.norm(quaternion))
    if norm < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    return quaternion / norm
