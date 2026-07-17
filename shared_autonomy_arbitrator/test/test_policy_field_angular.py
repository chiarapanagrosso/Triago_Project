import numpy as np

from prodmp_processing.prodmp_extractor import _rotvec_to_quat
from shared_autonomy_arbitrator.policy_field import (
    compute_tunnel_field,
    orientation_normal_error,
    trajectory_angular_tangent_and_speed,
)


def _q_from_rotvec(rv):
    return _rotvec_to_quat(np.asarray(rv, dtype=float))


def test_angular_tangent_tracks_constant_z_rotation():
    trajectory = np.column_stack([
        np.zeros(7), np.zeros(7), np.linspace(0.0, 0.6, 7)])
    tangent, speed = trajectory_angular_tangent_and_speed(
        trajectory, np.array([0.0, 0.0, 0.0, 1.0]),
        index=3, dt=0.1, half_window=2, active_length=len(trajectory))
    np.testing.assert_allclose(tangent, [0.0, 0.0, 1.0], atol=1e-10)
    assert np.isclose(speed, 1.0, atol=1e-10)


def test_forward_rotation_is_free_and_backward_is_resisted():
    tangent = np.array([0.0, 0.0, 1.0])
    common = dict(
        tangent=tangent,
        normal_displacement=np.zeros(3),
        lateral_damping_gain=2.0,
        backward_damping_gain=3.0,
        robot_confidence=1.0,
        confidence_floor=0.2,
        max_field_magnitude=10.0,
    )
    forward = compute_tunnel_field(
        operator_velocity=np.array([0.0, 0.0, 0.5]), **common)
    backward = compute_tunnel_field(
        operator_velocity=np.array([0.0, 0.0, -0.5]), **common)
    np.testing.assert_allclose(forward, np.zeros(3), atol=1e-12)
    np.testing.assert_allclose(backward, [0.0, 0.0, 1.5], atol=1e-12)
    assert np.dot(backward, np.array([0.0, 0.0, -0.5])) < 0.0


def test_perpendicular_rotation_on_centerline_is_damped():
    field = compute_tunnel_field(
        tangent=np.array([0.0, 0.0, 1.0]),
        operator_velocity=np.array([0.4, 0.0, 0.0]),
        normal_displacement=np.zeros(3),
        lateral_damping_gain=2.0,
        backward_damping_gain=3.0,
        robot_confidence=1.0,
        confidence_floor=0.2,
        max_field_magnitude=10.0,
    )
    np.testing.assert_allclose(field, [-0.8, 0.0, 0.0], atol=1e-12)
    assert np.dot(field, np.array([0.4, 0.0, 0.0])) < 0.0


def test_orientation_corridor_allows_return_and_resists_leaving():
    tangent = np.array([0.0, 0.0, 1.0])
    query = _q_from_rotvec([0.2, 0.0, 0.0])
    nearest = _q_from_rotvec([0.0, 0.0, 0.0])
    normal = orientation_normal_error(query, nearest, tangent)
    assert normal[0] < 0.0

    leaving = compute_tunnel_field(
        tangent=tangent,
        operator_velocity=np.array([0.3, 0.0, 0.0]),
        normal_displacement=normal,
        lateral_damping_gain=2.0,
        backward_damping_gain=3.0,
        robot_confidence=1.0,
        confidence_floor=0.2,
        max_field_magnitude=10.0,
    )
    returning = compute_tunnel_field(
        tangent=tangent,
        operator_velocity=np.array([-0.3, 0.0, 0.0]),
        normal_displacement=normal,
        lateral_damping_gain=2.0,
        backward_damping_gain=3.0,
        robot_confidence=1.0,
        confidence_floor=0.2,
        max_field_magnitude=10.0,
    )
    np.testing.assert_allclose(leaving, [-0.6, 0.0, 0.0], atol=1e-10)
    np.testing.assert_allclose(returning, np.zeros(3), atol=1e-12)


def test_angular_field_is_purely_dissipative():
    rng = np.random.default_rng(7)
    tangent = np.array([0.2, -0.3, 0.9])
    tangent /= np.linalg.norm(tangent)
    normal = np.array([-0.4, 0.1, 0.2])
    normal -= tangent * np.dot(tangent, normal)
    for _ in range(200):
        omega = rng.normal(size=3)
        field = compute_tunnel_field(
            tangent=tangent,
            operator_velocity=omega,
            normal_displacement=normal,
            lateral_damping_gain=1.7,
            backward_damping_gain=2.3,
            robot_confidence=0.6,
            confidence_floor=0.3,
            max_field_magnitude=0.5,
        )
        assert np.dot(field, omega) <= 1e-12
        assert np.linalg.norm(field) <= 0.5 + 1e-12


def test_angular_geometry_is_rotation_equivariant():
    from scipy.spatial.transform import Rotation
    from shared_autonomy_arbitrator.policy_field import spatial_orientation_error

    query = Rotation.from_rotvec([0.2, -0.1, 0.05])
    nearest = Rotation.from_rotvec([-0.1, 0.3, 0.2])
    frame_rotation = Rotation.from_rotvec([0.4, -0.2, 0.1])

    error = spatial_orientation_error(query.as_quat(), nearest.as_quat())
    query_rotated = frame_rotation * query * frame_rotation.inv()
    nearest_rotated = frame_rotation * nearest * frame_rotation.inv()
    rotated_error = spatial_orientation_error(
        query_rotated.as_quat(), nearest_rotated.as_quat())
    np.testing.assert_allclose(
        rotated_error, frame_rotation.apply(error), atol=1e-10)
