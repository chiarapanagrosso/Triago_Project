"""Pure anisotropic tunnel-policy mathematics for haptic guidance.

The same dissipative law is used for translation and rotation:

* motion in the positive local trajectory-twist direction is free;
* motion against that direction is damped;
* motion perpendicular to that direction is damped only while leaving the
  trajectory corridor, while returning toward it remains free;
* no position or orientation spring is used.

The linear corridor lives in R^3.  The angular corridor lives on SO(3): the
local angular tangent is estimated from neighboring trajectory quaternions,
and the orientation error is the shortest spatial rotation taking the
operator orientation to the nearest learned orientation.  Both are expressed
in the same fixed frame as the operator twist, so the generic tunnel law can
be reused without privileged axes.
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
) -> Tuple[np.ndarray, float]:
    """Local translational unit tangent and speed at ``index``."""
    trajectory = np.asarray(trajectory, dtype=float)
    lo, hi = _window_bounds(len(trajectory), index, half_window, active_length)
    if hi <= lo:
        return np.zeros(3), 0.0

    delta = trajectory[hi] - trajectory[lo]
    distance = float(np.linalg.norm(delta))
    window_time = (hi - lo) * float(dt)
    speed = distance / window_time if window_time > 1e-12 else 0.0
    if distance < 1e-12:
        return np.zeros(3), speed
    return delta / distance, speed


def trajectory_angular_tangent_and_speed(
    orientation_trajectory: np.ndarray,
    q0: np.ndarray,
    index: int,
    dt: float,
    half_window: int,
    active_length: int,
) -> Tuple[np.ndarray, float]:
    """Local spatial angular-twist direction and angular speed at ``index``.

    ``orientation_trajectory`` contains rotation vectors relative to ``q0``.
    The endpoint quaternions of a centered window are reconstructed and the
    shortest spatial relative rotation ``q_hi * inverse(q_lo)`` is divided by
    the window duration.  Its direction is the tunnel's free rotational axis.
    """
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
    if speed < 1e-12:
        return np.zeros(3), speed
    return angular_velocity / speed, speed


def normal_error(
    query_position: np.ndarray,
    nearest_position: np.ndarray,
    tangent: np.ndarray,
) -> np.ndarray:
    """Displacement from query toward the corridor, normal to ``tangent``."""
    error = np.asarray(nearest_position, dtype=float) - np.asarray(
        query_position, dtype=float)
    tangent = np.asarray(tangent, dtype=float)
    return error - tangent * float(np.dot(tangent, error))


def spatial_orientation_error(
    query_quaternion: np.ndarray,
    nearest_quaternion: np.ndarray,
) -> np.ndarray:
    """Shortest spatial rotation taking ``query`` to ``nearest``.

    The result is expressed in the same fixed frame as the input quaternions,
    matching the spatial angular-velocity convention used by the teleoperator.
    """
    q_query = _normalized_quaternion(query_quaternion)
    q_nearest = _normalized_quaternion(nearest_quaternion)
    q_delta_spatial = _quat_multiply(q_nearest, _quat_conjugate(q_query))
    return _quat_to_rotvec(q_delta_spatial)


def orientation_normal_error(
    query_quaternion: np.ndarray,
    nearest_quaternion: np.ndarray,
    angular_tangent: np.ndarray,
) -> np.ndarray:
    """SO(3) corridor error perpendicular to the local angular tangent."""
    error = spatial_orientation_error(query_quaternion, nearest_quaternion)
    tangent = np.asarray(angular_tangent, dtype=float)
    return error - tangent * float(np.dot(tangent, error))


def decompose_velocity(
    velocity: np.ndarray,
    tangent: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """Signed parallel speed and perpendicular velocity component."""
    velocity = np.asarray(velocity, dtype=float)
    tangent = np.asarray(tangent, dtype=float)
    parallel_speed = float(np.dot(velocity, tangent))
    perpendicular_velocity = velocity - parallel_speed * tangent
    return parallel_speed, perpendicular_velocity


def compute_tunnel_field(
    tangent: np.ndarray,
    operator_velocity: np.ndarray,
    normal_displacement: np.ndarray,
    lateral_damping_gain: float,
    backward_damping_gain: float,
    robot_confidence: float,
    confidence_floor: float,
    max_field_magnitude: float,
) -> np.ndarray:
    """Purely dissipative anisotropic tunnel field.

    Positive motion along ``tangent`` is free.  Backward motion is damped.
    Perpendicular motion is damped only while moving away from the corridor;
    inward/returning motion is free.  On the corridor centerline, every
    perpendicular component is considered outward and is damped.
    """
    tangent = np.asarray(tangent, dtype=float)
    normal_displacement = np.asarray(normal_displacement, dtype=float)
    parallel_speed, perpendicular_velocity = decompose_velocity(
        operator_velocity, tangent)

    confidence = min(1.0, max(0.0, float(robot_confidence)))
    floor = min(1.0, max(0.0, float(confidence_floor)))
    confidence_factor = floor + (1.0 - floor) * confidence

    displacement_norm = float(np.linalg.norm(normal_displacement))
    if displacement_norm > 1e-9:
        outward = -normal_displacement / displacement_norm
        leaving_speed = float(np.dot(perpendicular_velocity, outward))
        if leaving_speed > 0.0:
            lateral_term = (
                -float(lateral_damping_gain)
                * confidence_factor
                * leaving_speed
                * outward
            )
        else:
            lateral_term = np.zeros(3)
    else:
        lateral_term = (
            -float(lateral_damping_gain)
            * confidence_factor
            * perpendicular_velocity
        )

    backward_term = (
        -float(backward_damping_gain)
        * confidence_factor
        * min(0.0, parallel_speed)
        * tangent
    )

    field = lateral_term + backward_term
    limit = float(max_field_magnitude)
    if limit > 1e-12:
        magnitude = float(np.linalg.norm(field))
        if magnitude > limit:
            field = field * (limit / magnitude)
    return field


def _normalized_quaternion(quaternion: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion, dtype=float)
    norm = float(np.linalg.norm(quaternion))
    if norm < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    return quaternion / norm
