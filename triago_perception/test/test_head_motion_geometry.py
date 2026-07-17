"""Regression tests for optical-viewpoint and controlled-EE pose conversion."""  # Explain the test module purpose.

import numpy as np  # Provide numerical assertions and rigid transforms.

from triago_perception.head_motion_geometry import desired_ee_pose  # Test the optical-to-EE conversion contract.
from triago_perception.head_motion_geometry import look_at_optical_pose  # Test ROS optical-axis orientation generation.
from triago_perception.head_motion_geometry import pose_components  # Test ROS-ready pose extraction.
from triago_perception.head_motion_geometry import transform_matrix  # Build deterministic calibration transforms.


def test_identity_ee_to_optical_keeps_desired_pose() -> None:  # Cover simulation where EE and camera mount coincide.
    desired_optical = look_at_optical_pose([1.0, 0.0, 1.0], [0.0, 0.0, 0.0])  # Generate a nontrivial optical target pose.
    converted = desired_ee_pose(desired_optical, np.eye(4, dtype=float))  # Convert using an identity EE-to-optical transform.
    assert np.allclose(converted, desired_optical, atol=1.0e-12)  # Confirm no unintended offset is introduced.


def test_nonzero_camera_offset_is_removed_from_commanded_ee_pose() -> None:  # Cover calibrated real-robot camera mounting.
    desired_optical = np.eye(4, dtype=float)  # Request the optical origin at the world origin.
    desired_optical[0, 3] = 1.0  # Move the requested camera point one metre along world X.
    ee_to_optical = transform_matrix([0.1, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])  # Model the camera ten centimetres ahead of the EE.
    converted = desired_ee_pose(desired_optical, ee_to_optical)  # Compute the controlled-frame target.
    assert np.allclose(converted[:3, 3], [0.9, 0.0, 0.0], atol=1.0e-12)  # Confirm the EE stops behind the requested camera point.


def test_look_at_pose_points_optical_z_toward_target() -> None:  # Protect the ROS optical-axis convention used by viewpoint generation.
    camera = np.asarray([0.5, -0.2, 0.8], dtype=float)  # Define a representative camera point.
    target = np.asarray([0.0, 0.0, 0.2], dtype=float)  # Define a tabletop observation target.
    pose = look_at_optical_pose(camera, target)  # Construct the desired optical pose.
    expected_z = target - camera  # Compute the expected observation direction.
    expected_z /= np.linalg.norm(expected_z)  # Normalize the expected direction.
    assert np.allclose(pose[:3, 2], expected_z, atol=1.0e-12)  # Confirm optical positive Z looks at the target.
    assert np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1.0e-12)  # Confirm the generated basis is orthonormal.
    assert np.linalg.det(pose[:3, :3]) > 0.999999  # Confirm the generated frame is right-handed.


def test_pose_components_round_trip() -> None:  # Ensure transforms can populate geometry_msgs/Pose without convention changes.
    source = transform_matrix([0.2, -0.3, 0.4], [0.1, -0.2, 0.3, 0.9])  # Build a normalized nontrivial transform.
    translation, quaternion = pose_components(source)  # Extract ROS-ready pose components.
    rebuilt = transform_matrix(translation, quaternion)  # Reconstruct the homogeneous transform.
    assert np.allclose(rebuilt, source, atol=1.0e-12)  # Confirm translation and quaternion conventions are preserved.
