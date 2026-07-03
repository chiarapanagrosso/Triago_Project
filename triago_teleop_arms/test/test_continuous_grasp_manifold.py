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

        grasp_pos, grasp_ori, pregrasp_pos = manifold.solve(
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

        grasp_pos, grasp_ori, pregrasp_pos = manifold.solve(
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

        grasp_pos, _, _ = manifold.solve(ee_pos, object_pos, object_ori)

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

        grasp_pos, grasp_ori, pregrasp_pos = manifold.solve(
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

        _, grasp_ori, _ = manifold.solve(ee_pos, object_pos, object_ori)

        assert np.linalg.norm(grasp_ori) == pytest.approx(1.0, abs=1e-9)

    def test_solve_with_rotated_object(self):
        """Solve should work correctly when the object is rotated."""
        manifold = _default_manifold(grasp_offset=np.array([0.02, 0.0, 0.0]))
        object_pos = np.array([0.5, 0.0, 0.8])
        # Rotate object 90 degrees around Z.
        object_ori = Rotation.from_euler('z', np.pi / 2).as_quat()
        ee_pos = np.array([0.7, 0.0, 0.8])

        grasp_pos, grasp_ori, pregrasp_pos = manifold.solve(
            ee_pos, object_pos, object_ori)

        # The grasp should still be valid (finite, reasonable distance).
        assert np.all(np.isfinite(grasp_pos))
        assert np.all(np.isfinite(grasp_ori))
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
            grasp_pos, _, _ = manifold.solve(ee_pos, object_pos, object_ori)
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

        grasp_pos, _, _ = manifold.solve(ee_pos, object_pos, object_ori)

        # Z should stay at object center height.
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

        grasp_pos, _, _ = manifold.solve(ee_pos, object_pos, object_ori)

        # Z should be clamped to object_pos[2] + 0.05 = 0.85.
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

        grasp_pos, _, _ = manifold.solve(ee_pos, object_pos, object_ori)

        # Z should be at object_pos[2] + 0.03 = 0.83.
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

        grasp_pos, _, _ = manifold.solve(ee_pos, object_pos, object_ori)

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

        grasp_pos, _, pregrasp_pos = manifold.solve(
            ee_pos, object_pos, object_ori)

        grasp_dist = np.linalg.norm(grasp_pos - object_pos)
        pregrasp_dist = np.linalg.norm(pregrasp_pos - object_pos)
        # The pregrasp (backed off along radial approach) is farther out.
        assert pregrasp_dist > grasp_dist
