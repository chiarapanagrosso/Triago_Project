"""Rigid-transform helpers shared by exploration and the QP target bridge."""

from __future__ import annotations

import math
from typing import Iterable, Tuple

import numpy as np


def _as_vector(values: Iterable[float], size: int, name: str) -> np.ndarray:
    vector = np.asarray(list(values), dtype=float)
    if vector.shape != (size,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain {size} finite values")
    return vector


def quaternion_xyzw_to_matrix(quaternion_xyzw: Iterable[float]) -> np.ndarray:
    """Convert a normalized ROS-order quaternion to a rotation matrix."""

    quaternion = _as_vector(quaternion_xyzw, 4, "quaternion_xyzw")
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1.0e-12:
        raise ValueError("quaternion_xyzw must be non-zero")
    x, y, z, w = quaternion / norm
    return np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def matrix_to_quaternion_xyzw(rotation: np.ndarray) -> np.ndarray:
    """Convert a rotation matrix to a deterministic ROS-order quaternion."""

    matrix = np.asarray(rotation, dtype=float)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError("rotation must be a finite 3x3 matrix")
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quaternion = np.asarray(
            [
                (matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
                0.25 * scale,
            ]
        )
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        scale = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
        quaternion = np.asarray(
            [
                0.25 * scale,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
                (matrix[2, 1] - matrix[1, 2]) / scale,
            ]
        )
    elif matrix[1, 1] > matrix[2, 2]:
        scale = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
        quaternion = np.asarray(
            [
                (matrix[0, 1] + matrix[1, 0]) / scale,
                0.25 * scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
            ]
        )
    else:
        scale = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
        quaternion = np.asarray(
            [
                (matrix[0, 2] + matrix[2, 0]) / scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
                0.25 * scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
            ]
        )
    quaternion /= float(np.linalg.norm(quaternion))
    return -quaternion if quaternion[3] < 0.0 else quaternion


def transform_matrix(
    translation: Iterable[float], quaternion_xyzw: Iterable[float]
) -> np.ndarray:
    """Build a homogeneous transform from ROS translation and quaternion values."""

    transform = np.eye(4, dtype=float)
    transform[:3, :3] = quaternion_xyzw_to_matrix(quaternion_xyzw)
    transform[:3, 3] = _as_vector(translation, 3, "translation")
    return transform


def look_at_optical_pose(
    camera_position: Iterable[float],
    target_position: Iterable[float],
    world_up: Iterable[float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Build a pose whose optical +Z axis observes the target."""

    camera = _as_vector(camera_position, 3, "camera_position")
    target = _as_vector(target_position, 3, "target_position")
    up = _as_vector(world_up, 3, "world_up")
    optical_z = target - camera
    distance = float(np.linalg.norm(optical_z))
    if distance <= 1.0e-9:
        raise ValueError("camera_position and target_position must differ")
    optical_z /= distance
    up_norm = float(np.linalg.norm(up))
    if up_norm <= 1.0e-9:
        raise ValueError("world_up must be non-zero")
    up /= up_norm
    if abs(float(np.dot(optical_z, up))) > 0.98:
        up = np.asarray([0.0, 1.0, 0.0])
    optical_x = np.cross(optical_z, up)
    optical_x /= float(np.linalg.norm(optical_x))
    optical_y = np.cross(optical_z, optical_x)
    optical_y /= float(np.linalg.norm(optical_y))
    pose = np.eye(4, dtype=float)
    pose[:3, :3] = np.column_stack((optical_x, optical_y, optical_z))
    pose[:3, 3] = camera
    return pose


def pose_components(transform: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Extract translation and ROS-order quaternion from a transform."""

    matrix = np.asarray(transform, dtype=float)
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        raise ValueError("transform must be a finite 4x4 matrix")
    return matrix[:3, 3].copy(), matrix_to_quaternion_xyzw(matrix[:3, :3])
