"""Unit tests for :class:`ContinuousGraspManifold`.

Tests exercise the continuous cylinder-lateral manifold solver, verifying:
* solve() returns the closest point on the ring for various EE positions
* The returned orientation is consistent with the lateral basis and theta
* Pregrasp is correctly offset along the approach axis
* is_feasible() correctly gates the EE distance from the object center
* Height clamping works within the configured range
"""

import sys
from unittest.mock import MagicMock

# Mock ROS 2 message modules that are unavailable outside a colcon workspace.
for _mod in (
    'gazebo_msgs', 'gazebo_msgs.msg',
    'geometry_msgs', 'geometry_msgs.msg',
    'linkattacher_msgs', 'linkattacher_msgs.srv',
    'tf2_ros',
    'visualization_msgs', 'visualization_msgs.msg',
):
    sys.modules.setdefault(_mod, MagicMock())

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from triago_teleop_arms.grasp_module_manager import ContinuousGraspManifold


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _default_manifold(height_range=(0.0, 0.0), grasp_offset=None):
    """Create a manifold for a vertical cylinder with default parameters."""
    return ContinuousGraspManifold(
        cylinder_axis_object=np.array([0.0, 0.0, 1.0]),
        ee_z_direction_object=np.array([0.0, 0.0, -1.0]),
        grasp_offset=np.array([0.0, 0.0, 0.0]) if grasp_offset is None else grasp_offset,
        approach_axis_grasp=np.array([1.0, 0.0, 0.0]),
        pregrasp_distance=0.08,
        height_range=height_range,
    )


def _identity_orientation():
    """Identity quaternion (xyzw)."""
    return np.array([0.0, 0.0, 0.0, 1.0])


# --------------------------------------------------------------------------- #
# solve() - basic theta computation
# --------------------------------------------------------------------------- #
class TestSolve:
    """Tests for the solve() method of ContinuousGraspManifold."""

    def test_ee_on_positive_x_returns_theta_zero_direction(self):
        """EE on the +x side of the cylinder should yield theta near 0."""
        manifold = _default_manifold()
        object_pos = np.array([0.5, 0.0, 0.8])
        object_ori = _identity_orientation()
        ee_pos = np.array([0.7, 0.0, 0.8])

        pregrasp_pos, pregrasp_ori, grasp_pos = manifold.solve(
            ee_pos, object_pos, object_ori)

        # With zero grasp_radius, the grasp point should be at the object center
        # (radius 0 means the grasp is on the axis).
        np.testing.assert_allclose(grasp_pos, object_pos, atol=1e-9)

    def test_ee_on_positive_y_returns_theta_pi_over_2_direction(self):
        """EE on the +y side should yield theta near pi/2."""
        manifold = _default_manifold(grasp_offset=np.array([0.02, 0.0, 0.0]))
        object_pos = np.array([0.5, 0.0, 0.8])
        object_ori = _identity_orientation()
        ee_pos = np.array([0.5, 0.3, 0.8])

        pregrasp_pos, pregrasp_ori, grasp_pos = manifold.solve(
            ee_pos, object_pos, object_ori)

        # The grasp should be on the +y side of the cylinder ring.
        # With radius 0.02, the grasp point should be offset in +y direction.
        assert grasp_pos[1] > object_pos[1]

    def test_grasp_position_lies_at_correct_radius(self):
        """The solved grasp position should be at grasp_radius from the axis."""
        radius = 0.03
        manifold = _default_manifold(grasp_offset=np.array([radius, 0.0, 0.0]))
        object_pos = np.array([0.5, 0.0, 0.8])
        object_ori = _identity_orientation()
        ee_pos = np.array([0.7, 0.1, 0.8])

        pregrasp_pos, _, grasp_pos = manifold.solve(ee_pos, object_pos, object_ori)

        # Distance from object center in the radial plane (xy plane for
        # vertical cylinder with identity orientation).
        radial_dist = np.linalg.norm(grasp_pos[:2] - object_pos[:2])
        assert radial_dist == pytest.approx(radius, abs=1e-9)

    def test_pregrasp_offset_along_approach_axis(self):
        """Pregrasp should be pregrasp_distance behind the grasp along approach."""
        manifold = _default_manifold(grasp_offset=np.array([0.02, 0.0, 0.0]))
        object_pos = np.array([0.5, 0.0, 0.8])
        object_ori = _identity_orientation()
        ee_pos = np.array([0.7, 0.0, 0.8])

        pregrasp_pos, pregrasp_ori, grasp_pos = manifold.solve(
            ee_pos, object_pos, object_ori)

        # The distance from pregrasp to grasp should equal pregrasp_distance.
        dist = np.linalg.norm(pregrasp_pos - grasp_pos)
        assert dist == pytest.approx(0.08, abs=1e-9)

    def test_orientation_quaternion_is_normalized(self):
        """The returned orientation quaternion must be unit length."""
        manifold = _default_manifold(grasp_offset=np.array([0.02, 0.0, 0.0]))
        object_pos = np.array([0.5, 0.0, 0.8])
        object_ori = _identity_orientation()
        ee_pos = np.array([0.6, 0.15, 0.8])

        _, pregrasp_ori, _ = manifold.solve(ee_pos, object_pos, object_ori)

        assert np.linalg.norm(pregrasp_ori) == pytest.approx(1.0, abs=1e-9)

    def test_solve_with_rotated_object(self):
        """Solve should work correctly when the object is rotated."""
        manifold = _default_manifold(grasp_offset=np.array([0.02, 0.0, 0.0]))
        object_pos = np.array([0.5, 0.0, 0.8])
        # Rotate object 90 degrees around Z.
        object_ori = Rotation.from_euler('z', np.pi / 2).as_quat()
        ee_pos = np.array([0.7, 0.0, 0.8])

        pregrasp_pos, pregrasp_ori, grasp_pos = manifold.solve(
            ee_pos, object_pos, object_ori)

        # The grasp should still be valid (finite, reasonable distance).
        assert np.all(np.isfinite(grasp_pos))
        assert np.all(np.isfinite(pregrasp_ori))
        assert np.all(np.isfinite(pregrasp_pos))
        dist = np.linalg.norm(grasp_pos - object_pos)
        assert dist == pytest.approx(0.02, abs=1e-9)

    def test_solve_theta_tracks_ee_movement_around_ring(self):
        """As the EE moves around the cylinder, the grasp should follow."""
        manifold = _default_manifold(grasp_offset=np.array([0.02, 0.0, 0.0]))
        object_pos = np.array([0.5, 0.0, 0.8])
        object_ori = _identity_orientation()

        positions = []
        for angle in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            ee_pos = object_pos + np.array([0.1 * np.cos(angle),
                                            0.1 * np.sin(angle), 0.0])
            pregrasp_pos, _, grasp_pos = manifold.solve(ee_pos, object_pos, object_ori)
            positions.append(grasp_pos.copy())

        # Each successive grasp should be at a different angle around the ring.
        # Check that grasp positions are distinct (not all the same).
        for i in range(1, len(positions)):
            assert not np.allclose(positions[i], positions[0], atol=1e-6)


# --------------------------------------------------------------------------- #
# solve() - height clamping
# --------------------------------------------------------------------------- #
class TestHeightClamping:
    """Tests for height range clamping along the cylinder axis."""

    def test_height_clamped_to_zero_when_range_is_zero(self):
        """With height_range (0,0) the grasp stays at the cylinder center."""
        manifold = _default_manifold(
            height_range=(0.0, 0.0),
            grasp_offset=np.array([0.02, 0.0, 0.0]),
        )
        object_pos = np.array([0.5, 0.0, 0.8])
        object_ori = _identity_orientation()
        # EE is above the object center.
        ee_pos = np.array([0.6, 0.0, 1.0])

        pregrasp_pos, _, grasp_pos = manifold.solve(ee_pos, object_pos, object_ori)

        # Z of grasp should stay at object center height.
        assert grasp_pos[2] == pytest.approx(object_pos[2], abs=1e-9)

    def test_height_clamped_to_range_bounds(self):
        """The grasp height should be clamped to the specified range."""
        manifold = _default_manifold(
            height_range=(-0.05, 0.05),
            grasp_offset=np.array([0.02, 0.0, 0.0]),
        )
        object_pos = np.array([0.5, 0.0, 0.8])
        object_ori = _identity_orientation()
        # EE far above the object.
        ee_pos = np.array([0.6, 0.0, 1.5])

        pregrasp_pos, _, grasp_pos = manifold.solve(ee_pos, object_pos, object_ori)

        # Z of grasp should be clamped to object_pos[2] + 0.05 = 0.85.
        assert grasp_pos[2] == pytest.approx(0.85, abs=1e-9)

    def test_height_within_range_is_not_clamped(self):
        """When the EE height is within range, it should be used directly."""
        manifold = _default_manifold(
            height_range=(-0.05, 0.05),
            grasp_offset=np.array([0.02, 0.0, 0.0]),
        )
        object_pos = np.array([0.5, 0.0, 0.8])
        object_ori = _identity_orientation()
        # EE is 0.03 above object center (within [-0.05, 0.05]).
        ee_pos = np.array([0.6, 0.0, 0.83])

        pregrasp_pos, _, grasp_pos = manifold.solve(ee_pos, object_pos, object_ori)

        # Z of grasp should be at object_pos[2] + 0.03 = 0.83.
        assert grasp_pos[2] == pytest.approx(0.83, abs=1e-9)


# --------------------------------------------------------------------------- #
# is_feasible()
# --------------------------------------------------------------------------- #
class TestIsFeasible:
    """Tests for the feasibility region check."""

    def test_ee_within_radius_is_feasible(self):
        manifold = _default_manifold()
        ee_pos = np.array([0.6, 0.0, 0.8])
        object_pos = np.array([0.5, 0.0, 0.8])
        assert manifold.is_feasible(ee_pos, object_pos, feasibility_radius=0.25)

    def test_ee_outside_radius_is_not_feasible(self):
        manifold = _default_manifold()
        ee_pos = np.array([1.0, 0.0, 0.8])
        object_pos = np.array([0.5, 0.0, 0.8])
        assert not manifold.is_feasible(ee_pos, object_pos, feasibility_radius=0.25)

    def test_ee_exactly_at_radius_boundary_is_feasible(self):
        manifold = _default_manifold()
        object_pos = np.array([0.5, 0.0, 0.8])
        # Place EE exactly at the boundary.
        ee_pos = object_pos + np.array([0.25, 0.0, 0.0])
        # Floating point: at the boundary it should still be feasible
        # (distance <= radius).
        assert manifold.is_feasible(ee_pos, object_pos, feasibility_radius=0.25)

    def test_radial_band_too_close_is_not_feasible(self):
        manifold = _default_manifold()
        object_pos = np.array([0.5, 0.0, 0.8])
        # EE very close to object center (distance 0.01).
        ee_pos = object_pos + np.array([0.01, 0.0, 0.0])
        assert not manifold.is_feasible(
            ee_pos, object_pos, feasibility_radius=0.25,
            radial_band=(0.03, 0.20))

    def test_radial_band_too_far_is_not_feasible(self):
        manifold = _default_manifold()
        object_pos = np.array([0.5, 0.0, 0.8])
        # EE at distance 0.22, which is within the sphere but outside
        # the max radial band of 0.20.
        ee_pos = object_pos + np.array([0.22, 0.0, 0.0])
        assert not manifold.is_feasible(
            ee_pos, object_pos, feasibility_radius=0.25,
            radial_band=(0.03, 0.20))

    def test_radial_band_within_range_is_feasible(self):
        manifold = _default_manifold()
        object_pos = np.array([0.5, 0.0, 0.8])
        # EE at distance 0.10, within both the sphere and radial band.
        ee_pos = object_pos + np.array([0.10, 0.0, 0.0])
        assert manifold.is_feasible(
            ee_pos, object_pos, feasibility_radius=0.25,
            radial_band=(0.03, 0.20))

    def test_no_radial_band_only_sphere_check(self):
        manifold = _default_manifold()
        object_pos = np.array([0.5, 0.0, 0.8])
        ee_pos = object_pos + np.array([0.01, 0.0, 0.0])
        # Without radial_band, only sphere check matters.
        assert manifold.is_feasible(ee_pos, object_pos, feasibility_radius=0.25)


# --------------------------------------------------------------------------- #
# Integration: manifold with non-zero radius
# --------------------------------------------------------------------------- #
class TestNonZeroRadius:
    """Tests with a non-zero grasp radius (realistic cylinder grasp)."""

    def test_grasp_is_on_cylinder_surface(self):
        """Grasp position should be on the cylinder's outer surface."""
        radius = 0.02
        manifold = _default_manifold(grasp_offset=np.array([radius, 0.0, 0.0]))
        object_pos = np.array([0.5, 0.0, 0.8])
        object_ori = _identity_orientation()
        ee_pos = np.array([0.65, 0.1, 0.8])

        pregrasp_pos, _, grasp_pos = manifold.solve(ee_pos, object_pos, object_ori)

        # The grasp should be at distance `radius` from the object center
        # in the radial plane.
        radial_vec = grasp_pos[:2] - object_pos[:2]
        assert np.linalg.norm(radial_vec) == pytest.approx(radius, abs=1e-9)

    def test_pregrasp_is_further_from_object_than_grasp(self):
        """Pregrasp should be further away from the object center than grasp."""
        radius = 0.02
        manifold = _default_manifold(grasp_offset=np.array([radius, 0.0, 0.0]))
        object_pos = np.array([0.5, 0.0, 0.8])
        object_ori = _identity_orientation()
        ee_pos = np.array([0.65, 0.0, 0.8])

        pregrasp_pos, _, grasp_pos = manifold.solve(
            ee_pos, object_pos, object_ori)

        grasp_dist = np.linalg.norm(grasp_pos - object_pos)
        pregrasp_dist = np.linalg.norm(pregrasp_pos - object_pos)
        # The pregrasp (backed off along radial approach) is farther out.
        assert pregrasp_dist > grasp_dist


# --------------------------------------------------------------------------- #
# Orientation correctness: local +X points radially inward
# --------------------------------------------------------------------------- #
class TestOrientationCorrectness:
    """Tests that the returned orientation has local +X pointing radially inward."""

    def test_local_x_points_radially_inward_theta_zero(self):
        """For EE on +X side, local +X of the grasp frame should point toward -X (inward)."""
        radius = 0.03
        manifold = _default_manifold(grasp_offset=np.array([radius, 0.0, 0.0]))
        object_pos = np.array([0.5, 0.0, 0.8])
        object_ori = _identity_orientation()
        ee_pos = np.array([0.7, 0.0, 0.8])

        pregrasp_pos, pregrasp_ori, grasp_pos = manifold.solve(ee_pos, object_pos, object_ori)

        # Extract local +X axis from the returned quaternion.
        rot = Rotation.from_quat(pregrasp_ori)
        local_x = rot.apply([1.0, 0.0, 0.0])

        # Radial inward direction: from grasp_pos toward object center.
        radial_inward = object_pos - grasp_pos
        # Zero out the component along the cylinder axis (Z for vertical cylinder).
        radial_inward[2] = 0.0
        radial_inward_norm = radial_inward / np.linalg.norm(radial_inward)

        # local +X should be aligned with the radial inward direction.
        dot = np.dot(local_x, radial_inward_norm)
        assert dot == pytest.approx(1.0, abs=0.01), (
            f"local_x={local_x}, radial_inward={radial_inward_norm}, dot={dot}")

    def test_local_x_points_radially_inward_theta_pi_over_2(self):
        """For EE on +Y side, local +X should point toward -Y (inward)."""
        radius = 0.03
        manifold = _default_manifold(grasp_offset=np.array([radius, 0.0, 0.0]))
        object_pos = np.array([0.5, 0.0, 0.8])
        object_ori = _identity_orientation()
        ee_pos = np.array([0.5, 0.3, 0.8])

        pregrasp_pos, pregrasp_ori, grasp_pos = manifold.solve(ee_pos, object_pos, object_ori)

        rot = Rotation.from_quat(pregrasp_ori)
        local_x = rot.apply([1.0, 0.0, 0.0])

        radial_inward = object_pos - grasp_pos
        radial_inward[2] = 0.0
        radial_inward_norm = radial_inward / np.linalg.norm(radial_inward)

        dot = np.dot(local_x, radial_inward_norm)
        assert dot == pytest.approx(1.0, abs=0.01), (
            f"local_x={local_x}, radial_inward={radial_inward_norm}, dot={dot}")

    def test_local_x_points_radially_inward_theta_pi(self):
        """For EE on -X side, local +X should point toward +X (inward)."""
        radius = 0.03
        manifold = _default_manifold(grasp_offset=np.array([radius, 0.0, 0.0]))
        object_pos = np.array([0.5, 0.0, 0.8])
        object_ori = _identity_orientation()
        ee_pos = np.array([0.3, 0.0, 0.8])

        pregrasp_pos, pregrasp_ori, grasp_pos = manifold.solve(ee_pos, object_pos, object_ori)

        rot = Rotation.from_quat(pregrasp_ori)
        local_x = rot.apply([1.0, 0.0, 0.0])

        radial_inward = object_pos - grasp_pos
        radial_inward[2] = 0.0
        radial_inward_norm = radial_inward / np.linalg.norm(radial_inward)

        dot = np.dot(local_x, radial_inward_norm)
        assert dot == pytest.approx(1.0, abs=0.01), (
            f"local_x={local_x}, radial_inward={radial_inward_norm}, dot={dot}")

    def test_local_x_points_radially_inward_arbitrary_angle(self):
        """For EE at 135 degrees, local +X should point radially inward."""
        radius = 0.03
        manifold = _default_manifold(grasp_offset=np.array([radius, 0.0, 0.0]))
        object_pos = np.array([0.5, 0.0, 0.8])
        object_ori = _identity_orientation()
        angle = 3.0 * np.pi / 4.0  # 135 degrees
        ee_pos = object_pos + np.array([0.15 * np.cos(angle), 0.15 * np.sin(angle), 0.0])

        pregrasp_pos, pregrasp_ori, grasp_pos = manifold.solve(ee_pos, object_pos, object_ori)

        rot = Rotation.from_quat(pregrasp_ori)
        local_x = rot.apply([1.0, 0.0, 0.0])

        radial_inward = object_pos - grasp_pos
        radial_inward[2] = 0.0
        radial_inward_norm = radial_inward / np.linalg.norm(radial_inward)

        dot = np.dot(local_x, radial_inward_norm)
        assert dot == pytest.approx(1.0, abs=0.01), (
            f"local_x={local_x}, radial_inward={radial_inward_norm}, dot={dot}")

    def test_local_x_points_radially_inward_rotated_object(self):
        """With a rotated object, local +X should still point radially inward."""
        radius = 0.03
        manifold = _default_manifold(grasp_offset=np.array([radius, 0.0, 0.0]))
        object_pos = np.array([0.5, 0.0, 0.8])
        # Object rotated 45 degrees around Y axis.
        object_ori = Rotation.from_euler('y', np.pi / 4).as_quat()
        ee_pos = np.array([0.7, 0.0, 0.8])

        pregrasp_pos, pregrasp_ori, grasp_pos = manifold.solve(ee_pos, object_pos, object_ori)

        rot = Rotation.from_quat(pregrasp_ori)
        local_x = rot.apply([1.0, 0.0, 0.0])

        # Cylinder axis in world frame after rotation.
        obj_rot = Rotation.from_quat(object_ori).as_matrix()
        axis_world = obj_rot @ np.array([0.0, 0.0, 1.0])

        # Radial inward: from grasp_pos toward the cylinder axis line.
        delta = object_pos - grasp_pos
        along_axis = np.dot(delta, axis_world) * axis_world
        radial_inward = delta - along_axis
        if np.linalg.norm(radial_inward) > 1e-9:
            radial_inward_norm = radial_inward / np.linalg.norm(radial_inward)
            dot = np.dot(local_x, radial_inward_norm)
            assert dot == pytest.approx(1.0, abs=0.01), (
                f"local_x={local_x}, radial_inward={radial_inward_norm}, dot={dot}")


# --------------------------------------------------------------------------- #
# is_feasible() with object_orientation - true radial distance
# --------------------------------------------------------------------------- #
class TestIsFeasibleRadialDistance:
    """Tests for is_feasible() with true radial distance computation."""

    def test_radial_band_uses_true_radial_distance_vertical_cylinder(self):
        """For a vertical cylinder, EE above the object should have small radial distance."""
        manifold = _default_manifold()
        object_pos = np.array([0.5, 0.0, 0.8])
        object_ori = _identity_orientation()
        # EE is directly above the object (radial distance = 0, axial = 0.15).
        ee_pos = np.array([0.5, 0.0, 0.95])

        # The Euclidean distance is 0.15, but the true radial distance is 0.
        # With old code, this would fail the min_r=0.03 check using Euclidean.
        # With the fix, radial distance is 0, so it fails min_r check correctly
        # (too close to axis).
        assert not manifold.is_feasible(
            ee_pos, object_pos, feasibility_radius=0.25,
            radial_band=(0.03, 0.20), object_orientation=object_ori)

    def test_radial_band_ee_above_but_radially_valid(self):
        """EE above and radially offset should be feasible with true radial check."""
        manifold = _default_manifold()
        object_pos = np.array([0.5, 0.0, 0.8])
        object_ori = _identity_orientation()
        # EE is above and offset in X: Euclidean = sqrt(0.1^2 + 0.1^2) ~ 0.141
        # True radial distance (perpendicular to Z axis) = 0.1.
        ee_pos = np.array([0.6, 0.0, 0.9])

        # Euclidean distance is ~0.141, true radial is 0.1.
        # Band is (0.03, 0.20): radial 0.1 is within band.
        assert manifold.is_feasible(
            ee_pos, object_pos, feasibility_radius=0.25,
            radial_band=(0.03, 0.20), object_orientation=object_ori)

    def test_radial_band_tilted_cylinder_correct_rejection(self):
        """For a tilted cylinder, radial band should use distance from the tilted axis."""
        # Cylinder tilted 45 degrees around Y axis.
        manifold = ContinuousGraspManifold(
            cylinder_axis_object=np.array([0.0, 0.0, 1.0]),
            ee_z_direction_object=np.array([0.0, 0.0, -1.0]),
            grasp_offset=np.array([0.02, 0.0, 0.0]),
            approach_axis_grasp=np.array([1.0, 0.0, 0.0]),
            pregrasp_distance=0.08,
            height_range=(0.0, 0.0),
        )
        object_pos = np.array([0.5, 0.0, 0.8])
        # Object rotated 45 degrees around Y: cylinder axis in world is
        # (sin45, 0, cos45) = (0.707, 0, 0.707).
        object_ori = Rotation.from_euler('y', np.pi / 4).as_quat()

        # EE along the tilted axis direction (should have zero radial distance).
        axis_world = Rotation.from_quat(object_ori).as_matrix() @ np.array([0.0, 0.0, 1.0])
        ee_pos = object_pos + 0.1 * axis_world

        # True radial distance from the tilted axis is 0.
        assert not manifold.is_feasible(
            ee_pos, object_pos, feasibility_radius=0.25,
            radial_band=(0.03, 0.20), object_orientation=object_ori)

    def test_radial_band_tilted_cylinder_correct_acceptance(self):
        """For a tilted cylinder, EE perpendicular to the axis should be accepted."""
        manifold = ContinuousGraspManifold(
            cylinder_axis_object=np.array([0.0, 0.0, 1.0]),
            ee_z_direction_object=np.array([0.0, 0.0, -1.0]),
            grasp_offset=np.array([0.02, 0.0, 0.0]),
            approach_axis_grasp=np.array([1.0, 0.0, 0.0]),
            pregrasp_distance=0.08,
            height_range=(0.0, 0.0),
        )
        object_pos = np.array([0.5, 0.0, 0.8])
        object_ori = Rotation.from_euler('y', np.pi / 4).as_quat()

        # EE in the Y direction (perpendicular to both world Z and the tilted axis).
        ee_pos = object_pos + np.array([0.0, 0.1, 0.0])

        # True radial distance from the tilted axis is 0.1 (purely radial).
        assert manifold.is_feasible(
            ee_pos, object_pos, feasibility_radius=0.25,
            radial_band=(0.03, 0.20), object_orientation=object_ori)

    def test_radial_band_without_orientation_uses_euclidean_fallback(self):
        """Without object_orientation, falls back to Euclidean distance."""
        manifold = _default_manifold()
        object_pos = np.array([0.5, 0.0, 0.8])
        # EE directly above (Euclidean 0.15, true radial 0).
        ee_pos = np.array([0.5, 0.0, 0.95])

        # Without orientation, uses Euclidean (0.15) which is within band.
        assert manifold.is_feasible(
            ee_pos, object_pos, feasibility_radius=0.25,
            radial_band=(0.03, 0.20), object_orientation=None)


# --------------------------------------------------------------------------- #
# Integration: request_gripper preference logic (mock-based)
# --------------------------------------------------------------------------- #
class TestRequestGripperPreference:
    """Integration-style tests for the continuous-pose preference in request_gripper.

    Uses mocks to test that when continuous tracking is feasible, the
    continuously-tracked pose is preferred over discrete candidate selection.
    """

    def _build_mock_manager(self):
        """Build a minimal mock GraspModuleManager-like object for testing."""
        from triago_teleop_arms.grasp_module_manager import GraspModuleManager

        manager = MagicMock()
        manager.param.return_value = 0.3  # generic param fallback
        manager.get_logger.return_value = MagicMock()
        manager.claim_motion.return_value = True
        manager.now_seconds.return_value = 0.0
        manager.p_real_left = np.array([0.5, 0.0, 0.8])
        manager.q_real_left = np.array([0.0, 0.0, 0.0, 1.0])
        manager.p_real_right = np.array([-0.5, 0.0, 0.8])
        manager.q_real_right = np.array([0.0, 0.0, 0.0, 1.0])
        return manager

    def _build_grasp_module(self, manager):
        """Construct a GraspModuleManager with minimal state for testing request_gripper."""
        from triago_teleop_arms.grasp_module_manager import GraspModuleManager

        # We cannot call __init__ due to ROS dependencies, so we manually
        # construct the relevant state on a bare object.
        gm = object.__new__(GraspModuleManager)
        gm.manager = manager
        gm.enabled = True
        gm.state = {'left': GraspModuleManager.IDLE, 'right': GraspModuleManager.IDLE}
        gm.context = {'left': None, 'right': None}
        gm.attached = {'left': None, 'right': None}
        gm.deadline = {'left': 0.0, 'right': 0.0}
        gm.continuous_feasible = {'left': False, 'right': False}
        gm.continuous_tracking = {'left': None, 'right': None}
        gm.pregrasp_distance = 0.08
        gm.timeout_scale = 1.0
        gm.min_timeout_margin = 1.0
        gm.registry = {}
        gm.model_states = {}
        gm._publish_grasp_state = MagicMock()
        gm._enter_grasp_align = MagicMock()
        return gm

    def test_uses_continuous_pose_when_feasible(self):
        """When continuous tracking is feasible, it should be used over discrete."""
        from triago_teleop_arms.grasp_module_manager import GraspModuleManager, GraspCandidate

        manager = self._build_mock_manager()
        gm = self._build_grasp_module(manager)

        # Set up continuous tracking result.
        gm.continuous_feasible['left'] = True
        gm.continuous_tracking['left'] = {
            'object_id': 'test_object',
            'model': 'test_model',
            'link': 'link',
            'object_position': np.array([0.5, 0.0, 0.8]),
            'pregrasp_position': np.array([0.60, 0.0, 0.8]),
            'pregrasp_orientation': np.array([0.0, 0.0, 0.0, 1.0]),
            'grasp_position': np.array([0.52, 0.0, 0.8]),
        }

        # Call request_gripper with close command.
        result = GraspModuleManager.request_gripper(gm, 'left', 'close', source='test')

        assert result is True
        # Verify that the context was set to a continuous manifold candidate.
        assert gm.context['left'] is not None
        assert gm.context['left'].grasp_name == 'continuous_manifold'
        assert gm.context['left'].object_id == 'test_object'

    def test_closes_fingers_only_when_not_feasible(self):
        """When continuous tracking is not feasible, fingers close without grasp transaction."""
        from triago_teleop_arms.grasp_module_manager import GraspModuleManager

        manager = self._build_mock_manager()
        gm = self._build_grasp_module(manager)

        # Continuous tracking not feasible.
        gm.continuous_feasible['left'] = False
        gm.continuous_tracking['left'] = None

        result = GraspModuleManager.request_gripper(gm, 'left', 'close', source='test')

        # No continuous candidate, so fingers-only close.
        assert result is True
        manager._command_gripper_fingers.assert_called_with('left', 'close')

    def test_continuous_feasible_but_tracking_none_closes_fingers(self):
        """Edge case: feasible is True but tracking data is None -> close fingers only."""
        from triago_teleop_arms.grasp_module_manager import GraspModuleManager

        manager = self._build_mock_manager()
        gm = self._build_grasp_module(manager)

        # Feasible True but no tracking data (race condition).
        gm.continuous_feasible['left'] = True
        gm.continuous_tracking['left'] = None

        result = GraspModuleManager.request_gripper(gm, 'left', 'close', source='test')

        # No candidate available, so fingers-only close.
        assert result is True
        manager._command_gripper_fingers.assert_called_with('left', 'close')

    def test_does_not_use_continuous_when_state_not_idle(self):
        """If the arm is already in a transaction, request should be rejected."""
        from triago_teleop_arms.grasp_module_manager import GraspModuleManager

        manager = self._build_mock_manager()
        gm = self._build_grasp_module(manager)

        gm.state['left'] = GraspModuleManager.FINAL_APPROACH
        gm.continuous_feasible['left'] = True
        gm.continuous_tracking['left'] = {
            'object_id': 'test_object',
            'model': 'test_model',
            'link': 'link',
            'object_position': np.array([0.5, 0.0, 0.8]),
            'pregrasp_position': np.array([0.60, 0.0, 0.8]),
            'pregrasp_orientation': np.array([0.0, 0.0, 0.0, 1.0]),
            'grasp_position': np.array([0.52, 0.0, 0.8]),
        }

        result = GraspModuleManager.request_gripper(gm, 'left', 'close', source='test')

        # Should be rejected because state is FINAL_APPROACH.
        assert result is False
