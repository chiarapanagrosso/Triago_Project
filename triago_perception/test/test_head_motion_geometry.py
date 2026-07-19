"""Regression tests for optical-viewpoint transform conventions."""

import numpy as np

from triago_perception.head_motion_geometry import (
    look_at_optical_pose,
    pose_components,
    transform_matrix,
)


def test_look_at_pose_points_optical_z_toward_target():
    camera = np.asarray([0.5, -0.2, 0.8])
    target = np.asarray([0.0, 0.0, 0.2])

    pose = look_at_optical_pose(camera, target)

    expected_z = target - camera
    expected_z /= np.linalg.norm(expected_z)
    np.testing.assert_allclose(pose[:3, 2], expected_z)
    np.testing.assert_allclose(
        pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1.0e-12
    )
    assert np.linalg.det(pose[:3, :3]) > 0.999999


def test_pose_components_round_trip():
    source = transform_matrix([0.2, -0.3, 0.4], [0.1, -0.2, 0.3, 0.9])

    translation, quaternion = pose_components(source)
    rebuilt = transform_matrix(translation, quaternion)

    np.testing.assert_allclose(rebuilt, source)
