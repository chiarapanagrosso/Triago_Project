"""Geometry helpers for converting desired optical poses into TSID EE poses."""  # Explain the module purpose.

from __future__ import annotations  # Keep type annotations forward-compatible.

import math  # Provide scalar trigonometric operations.
from typing import Iterable, Tuple  # Document vector and transform return types.

import numpy as np  # Provide compact rigid-transform matrix operations.


def _as_vector(values: Iterable[float], expected_size: int, name: str) -> np.ndarray:  # Validate numeric vector inputs.
    vector = np.asarray(list(values), dtype=float)  # Convert the input into a deterministic floating-point array.
    if vector.shape != (expected_size,):  # Reject malformed vectors before matrix operations.
        raise ValueError(f"{name} must contain exactly {expected_size} values")  # Report the invalid argument clearly.
    if not np.all(np.isfinite(vector)):  # Reject NaN and infinite calibration values.
        raise ValueError(f"{name} must contain only finite values")  # Prevent invalid transforms from reaching the controller.
    return vector  # Return the validated vector.


def quaternion_xyzw_to_matrix(quaternion_xyzw: Iterable[float]) -> np.ndarray:  # Convert ROS quaternion ordering into a rotation matrix.
    quaternion = _as_vector(quaternion_xyzw, 4, "quaternion_xyzw")  # Validate the quaternion input.
    norm = float(np.linalg.norm(quaternion))  # Compute the quaternion magnitude.
    if norm <= 1.0e-12:  # Reject a zero quaternion because it has no valid rotation.
        raise ValueError("quaternion_xyzw norm must be greater than zero")  # Explain the invalid quaternion.
    x, y, z, w = quaternion / norm  # Normalize before constructing the rotation matrix.
    return np.asarray([  # Return the conventional active rotation matrix.
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],  # Fill the first row.
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],  # Fill the second row.
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],  # Fill the third row.
    ], dtype=float)  # Keep the matrix floating-point.


def matrix_to_quaternion_xyzw(rotation: np.ndarray) -> np.ndarray:  # Convert a rotation matrix into ROS quaternion ordering.
    matrix = np.asarray(rotation, dtype=float)  # Normalize the accepted array type.
    if matrix.shape != (3, 3):  # Require an actual three-dimensional rotation matrix.
        raise ValueError("rotation must have shape (3, 3)")  # Report invalid matrix dimensions.
    trace = float(np.trace(matrix))  # Compute the matrix trace for a stable conversion branch.
    if trace > 0.0:  # Use the positive-trace branch when possible.
        scale = math.sqrt(trace + 1.0) * 2.0  # Compute four times the scalar quaternion component.
        quaternion = np.asarray([  # Construct the quaternion in x, y, z, w ordering.
            (matrix[2, 1] - matrix[1, 2]) / scale,  # Compute x.
            (matrix[0, 2] - matrix[2, 0]) / scale,  # Compute y.
            (matrix[1, 0] - matrix[0, 1]) / scale,  # Compute z.
            0.25 * scale,  # Compute w.
        ], dtype=float)  # Keep the quaternion floating-point.
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:  # Select the largest diagonal term for numerical stability.
        scale = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0  # Compute four times x.
        quaternion = np.asarray([0.25 * scale, (matrix[0, 1] + matrix[1, 0]) / scale, (matrix[0, 2] + matrix[2, 0]) / scale, (matrix[2, 1] - matrix[1, 2]) / scale], dtype=float)  # Construct x-dominant quaternion.
    elif matrix[1, 1] > matrix[2, 2]:  # Select the y-dominant branch.
        scale = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0  # Compute four times y.
        quaternion = np.asarray([(matrix[0, 1] + matrix[1, 0]) / scale, 0.25 * scale, (matrix[1, 2] + matrix[2, 1]) / scale, (matrix[0, 2] - matrix[2, 0]) / scale], dtype=float)  # Construct y-dominant quaternion.
    else:  # Use the z-dominant branch.
        scale = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0  # Compute four times z.
        quaternion = np.asarray([(matrix[0, 2] + matrix[2, 0]) / scale, (matrix[1, 2] + matrix[2, 1]) / scale, 0.25 * scale, (matrix[1, 0] - matrix[0, 1]) / scale], dtype=float)  # Construct z-dominant quaternion.
    quaternion /= float(np.linalg.norm(quaternion))  # Normalize away numerical error.
    if quaternion[3] < 0.0:  # Prefer a deterministic quaternion hemisphere.
        quaternion = -quaternion  # Flip all components without changing the represented rotation.
    return quaternion  # Return x, y, z, w ordering used by ROS messages.


def transform_matrix(translation: Iterable[float], quaternion_xyzw: Iterable[float]) -> np.ndarray:  # Build a homogeneous transform from ROS translation and quaternion values.
    transform = np.eye(4, dtype=float)  # Start from an identity homogeneous transform.
    transform[:3, :3] = quaternion_xyzw_to_matrix(quaternion_xyzw)  # Insert the normalized rotation.
    transform[:3, 3] = _as_vector(translation, 3, "translation")  # Insert the validated translation.
    return transform  # Return the complete rigid transform.


def look_at_optical_pose(camera_position: Iterable[float], target_position: Iterable[float], world_up: Iterable[float] = (0.0, 0.0, 1.0)) -> np.ndarray:  # Build a desired optical-frame pose whose positive Z axis observes the target.
    camera = _as_vector(camera_position, 3, "camera_position")  # Validate the camera position.
    target = _as_vector(target_position, 3, "target_position")  # Validate the target position.
    up = _as_vector(world_up, 3, "world_up")  # Validate the preferred image-up reference.
    optical_z = target - camera  # Point the optical positive Z axis from camera to target.
    distance = float(np.linalg.norm(optical_z))  # Measure target distance.
    if distance <= 1.0e-9:  # Reject an undefined view direction.
        raise ValueError("camera_position and target_position must be different")  # Explain the degenerate viewpoint.
    optical_z /= distance  # Normalize the viewing axis.
    up_norm = float(np.linalg.norm(up))  # Measure the preferred up-vector magnitude.
    if up_norm <= 1.0e-9:  # Reject an unusable up vector.
        raise ValueError("world_up norm must be greater than zero")  # Explain the invalid orientation reference.
    up /= up_norm  # Normalize the up vector.
    if abs(float(np.dot(optical_z, up))) > 0.98:  # Detect a nearly parallel look direction and up reference.
        up = np.asarray([0.0, 1.0, 0.0], dtype=float)  # Select a stable fallback reference axis.
    optical_x = np.cross(optical_z, up)  # Build the optical positive X axis toward image right.
    optical_x /= float(np.linalg.norm(optical_x))  # Normalize the right axis.
    optical_y = np.cross(optical_z, optical_x)  # Build optical positive Y, which points down in the ROS optical convention.
    optical_y /= float(np.linalg.norm(optical_y))  # Normalize the image-down axis.
    pose = np.eye(4, dtype=float)  # Start the desired optical pose as an identity transform.
    pose[:3, :3] = np.column_stack((optical_x, optical_y, optical_z))  # Express optical axes as columns in the world frame.
    pose[:3, 3] = camera  # Place the optical origin at the requested camera point.
    return pose  # Return the desired world-to-optical pose.


def desired_ee_pose(desired_world_optical: np.ndarray, ee_to_optical: np.ndarray) -> np.ndarray:  # Convert a desired optical pose into the controller EE pose.
    world_optical = np.asarray(desired_world_optical, dtype=float)  # Normalize the desired-pose array type.
    fixed_ee_optical = np.asarray(ee_to_optical, dtype=float)  # Normalize the calibration-transform array type.
    if world_optical.shape != (4, 4) or fixed_ee_optical.shape != (4, 4):  # Require homogeneous transforms.
        raise ValueError("desired_world_optical and ee_to_optical must have shape (4, 4)")  # Report malformed transforms.
    return world_optical @ np.linalg.inv(fixed_ee_optical)  # Apply T_world_ee = T_world_optical * inverse(T_ee_optical).


def pose_components(transform: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:  # Extract ROS-ready translation and quaternion from a homogeneous transform.
    matrix = np.asarray(transform, dtype=float)  # Normalize the input array type.
    if matrix.shape != (4, 4):  # Require a homogeneous transform.
        raise ValueError("transform must have shape (4, 4)")  # Report invalid dimensions.
    translation = matrix[:3, 3].copy()  # Copy the translation to prevent accidental mutation.
    quaternion = matrix_to_quaternion_xyzw(matrix[:3, :3])  # Convert the rotation into ROS ordering.
    return translation, quaternion  # Return values ready for geometry_msgs/Pose.
