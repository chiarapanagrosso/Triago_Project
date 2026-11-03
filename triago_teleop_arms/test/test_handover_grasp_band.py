"""Receiver/giver grasp compatibility on a cylinder (no overlapping hands)."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from triago_perception_msgs.msg import PerceivedObject

from triago_teleop_arms.grasp_module_manager import ContinuousGraspManifold
from triago_teleop_arms.handover_grasp_band import (
    clamp_to_range,
    cylinder_receiver_candidates,
    giver_axial_coordinate,
    receiver_axial_range,
    receiver_axial_target,
    usable_half_length,
)
from triago_teleop_arms.handover_task_coordinator_learned_orientation import (
    LearnedOrientationHandoverTaskCoordinator,
)

LENGTH = 0.15
MARGIN = 0.20
SEP = 0.05


def test_top_down_giver_leaves_the_lower_half_to_the_receiver():
    target = receiver_axial_target(giver_axial=0.075, length=LENGTH,
                                   margin_fraction=MARGIN, min_separation=SEP)
    assert target == -usable_half_length(LENGTH, MARGIN)
    assert target < 0.0


def test_lateral_giver_in_lower_half_pushes_receiver_to_the_upper_end():
    target = receiver_axial_target(-0.04, LENGTH, MARGIN, SEP)
    assert target == usable_half_length(LENGTH, MARGIN)


def test_receiver_never_grasps_at_mid_height():
    for giver_axial in np.linspace(-0.075, 0.075, 31):
        target = receiver_axial_target(float(giver_axial), LENGTH, MARGIN, SEP)
        if target is not None:
            assert abs(abs(target) - usable_half_length(LENGTH, MARGIN)) < 1e-12
            assert abs(target - giver_axial) >= SEP


def test_giver_at_mid_height_still_leaves_a_free_end():
    target = receiver_axial_target(0.0, LENGTH, MARGIN, SEP, preferred_sign=-1.0)
    assert target == -usable_half_length(LENGTH, MARGIN)


def test_rejects_when_the_hands_would_be_too_close():
    # Giver near the top of a short object, receiver end only 0.02 m away.
    assert receiver_axial_target(0.045, 0.10, 0.0, 0.10) is None
    assert receiver_axial_target(0.0, 0.05, 0.2, 0.05) is None


def test_giver_axial_uses_the_live_object_axis():
    orientation = Rotation.from_euler('x', np.pi / 2).as_quat()  # axis -> -Y
    axial = giver_axial_coordinate(
        np.array([0.5, -0.03, 0.8]), np.array([0.5, 0.0, 0.8]), orientation, LENGTH)
    assert abs(axial - 0.03) < 1e-9 or abs(axial + 0.03) < 1e-9
    assert abs(axial) == np.float64(abs(axial))
    far = giver_axial_coordinate(
        np.array([0.5, 0.0, 1.5]), np.array([0.5, 0.0, 0.8]),
        np.array([0.0, 0.0, 0.0, 1.0]), LENGTH)
    assert far == 0.5 * LENGTH  # clamped to the object's end


def test_candidates_all_sit_at_the_requested_height_facing_the_axis():
    center = np.array([0.7, -0.2, 0.775])
    orientation = Rotation.from_euler('z', 0.3).as_quat()
    axial = -0.06
    candidates = cylinder_receiver_candidates(
        center, orientation, 0.04, axial, 0.10, angle_samples=24)
    assert len(candidates) == 48
    axis = Rotation.from_quat(orientation).apply([0.0, 0.0, 1.0])
    for pregrasp, ori, grasp in candidates:
        assert abs(np.dot(pregrasp - center, axis) - axial) < 1e-9
        assert abs(np.dot(grasp - center, axis) - axial) < 1e-9
        assert abs(np.linalg.norm((pregrasp - center) - np.dot(pregrasp - center, axis) * axis)
                   - 0.10) < 1e-9
        # local +X of the hand points from the pregrasp to the axis
        approach = Rotation.from_quat(ori).apply([1.0, 0.0, 0.0])
        assert np.dot(approach, grasp - pregrasp) > 0.0


class _Logger:
    def info(self, *_a, **_k):
        pass

    warn = error = info


def _coordinator():
    node = LearnedOrientationHandoverTaskCoordinator.__new__(
        LearnedOrientationHandoverTaskCoordinator)
    node._pending_object_id = 'red_cylinder'
    node._held_object_id = ''
    node._detected_geometry_by_object = {
        'red_cylinder': (PerceivedObject.SHAPE_CYLINDER, (0.04, LENGTH))}
    node._solver = type('S', (), {'pregrasp_distance': 0.10})()
    node._candidate_counter = 0
    node.learned_orientation_max_error_rad = 3.2
    node.cylinder_end_margin_fraction = MARGIN
    node.receiver_min_grip_separation_m = SEP
    node.cylinder_mid_guard_m = 0.02
    node._receiver_ee_position = None
    node.receiver_angle_samples = 72
    node._giver_ee_position = np.array([0.7, -0.2, 0.775 + 0.07])
    node._learned_terminal_orientation = Rotation.from_euler(
        'zyx', [1.0, 0.0, 0.0]).as_quat()
    node.get_logger = lambda: _Logger()
    return node


def test_coordinator_locks_a_candidate_in_the_free_half_for_a_top_down_giver():
    node = _coordinator()
    center = np.array([0.7, -0.2, 0.775])
    orientation = np.array([0.0, 0.0, 0.0, 1.0])
    candidate = node._select_lateral_candidate(center, orientation, None)
    assert candidate is not None
    z = candidate['relative_position'][2]
    assert -usable_half_length(LENGTH, MARGIN) - 1e-9 <= z <= -0.02 + 1e-9  # inside the lower half's band


def test_coordinator_refuses_when_no_safe_grasp_exists():
    node = _coordinator()
    node.receiver_min_grip_separation_m = 0.30
    assert node._select_lateral_candidate(
        np.array([0.7, -0.2, 0.775]), np.array([0.0, 0.0, 0.0, 1.0]), None) is None


def test_manager_composes_the_cylinder_lock_with_contact_on_the_axis():
    from unittest.mock import MagicMock

    from triago_teleop_arms.scene_grasp_module_manager import (
        SceneGraspModuleManager)

    grasp = SceneGraspModuleManager.__new__(SceneGraspModuleManager)
    center = np.array([0.7, -0.2, 0.775])
    orientation = Rotation.from_euler('z', 0.4).as_quat()
    candidates = cylinder_receiver_candidates(center, orientation, 0.04, -0.06, 0.10, 8)
    pregrasp, ori, _ = candidates[3]
    rotation = Rotation.from_quat(orientation)
    grasp._handover_candidate_locks = {'left': {
        'object_id': 'red_cylinder', 'candidate_id': 1,
        'relative_position': rotation.inv().apply(pregrasp - center),
        'relative_orientation': (rotation.inv() * Rotation.from_quat(ori)).as_quat()}}
    grasp.IDLE = 0
    grasp.state = {'left': 0, 'right': 0}
    grasp._object_holder = lambda _id: 'right'
    grasp._box_solvers = {}
    manifold = ContinuousGraspManifold(
        np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]), np.zeros(3),
        np.array([1.0, 0.0, 0.0]), 0.10, (-0.06, 0.06))
    grasp._manifolds = {'red_cylinder': [('l', {}, manifold)]}
    grasp.registry = {'red_cylinder': {'gazebo_model': 'red_cylinder', 'gazebo_link': 'link'}}
    grasp.model_states = {'red_cylinder': (center, orientation)}
    grasp._world_to_base_pose = lambda position, quat: (position, quat)
    grasp.manager = MagicMock()
    grasp.manager.p_real_left = pregrasp + 0.01
    grasp.manager.q_real_left = ori

    result = grasp._compose_handover_candidate('left')

    assert result is not None
    np.testing.assert_allclose(result['pregrasp_position'], pregrasp, atol=1e-9)
    axis = rotation.apply([0.0, 0.0, 1.0])
    np.testing.assert_allclose(result['grasp_position'], center - 0.06 * axis, atol=1e-9)


def _tracking_manager(giver_ee, giver='right'):
    """Receiver ('left') tracking a cylinder currently attached to ``giver``."""
    from unittest.mock import MagicMock

    from triago_teleop_arms.grasp_module_manager import GraspModuleManager

    grasp = GraspModuleManager.__new__(GraspModuleManager)
    manager = MagicMock()
    manager.p_real_right = np.asarray(giver_ee, dtype=float)
    manager.p_real_left = np.array([0.6, 0.3, 0.80])
    grasp.manager = manager
    grasp.attached = {'left': None, 'right': None}
    grasp.attached[giver] = MagicMock(object_id='cup')
    grasp.handover_end_margin_fraction = MARGIN
    grasp.handover_min_grip_separation = SEP
    return grasp


CUP = {'visualization': {'dimensions': [0.02, LENGTH]}}


def test_tracker_gives_the_receiver_the_whole_free_half_in_pure_teleop():
    center = np.array([0.7, 0.0, 0.8])
    orientation = np.array([0.0, 0.0, 0.0, 1.0])
    # Giver's hand at the upper part of the cup.
    grasp = _tracking_manager(center + np.array([0.0, 0.0, 0.05]))
    height_range = grasp._receiver_height_range('left', 'cup', CUP, center, orientation)
    low, high = height_range
    assert abs(low + usable_half_length(LENGTH, MARGIN)) < 1e-9   # free end
    assert abs(high + 0.02) < 1e-9                                  # just short of mid-height
    # The giver's own tracking is unaffected.
    assert grasp._receiver_height_range('right', 'cup', CUP, center, orientation) is None


def test_tracker_is_unrestricted_when_nothing_is_held():
    grasp = _tracking_manager(np.array([0.7, 0.0, 0.8]))
    grasp.attached = {'left': None, 'right': None}
    assert grasp._receiver_height_range(
        'left', 'cup', CUP, np.array([0.7, 0.0, 0.8]),
        np.array([0.0, 0.0, 0.0, 1.0])) is None


def test_tracker_refuses_when_no_safe_grasp_is_left():
    grasp = _tracking_manager(np.array([0.7, 0.0, 0.8]))
    grasp.handover_min_grip_separation = 0.30
    assert grasp._receiver_height_range(
        'left', 'cup', CUP, np.array([0.7, 0.0, 0.8]),
        np.array([0.0, 0.0, 0.0, 1.0])) is grasp._NO_SAFE_GRASP


def test_manifold_solve_honours_the_height_override():
    manifold = ContinuousGraspManifold(
        np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]), np.zeros(3),
        np.array([1.0, 0.0, 0.0]), 0.10, (-0.06, 0.06))
    center = np.array([0.7, 0.0, 0.8])
    ee = center + np.array([-0.2, 0.0, 0.04])  # hand near the upper part
    _, _, grasp = manifold.solve(
        ee, center, np.array([0.0, 0.0, 0.0, 1.0]), height_range=(-0.06, -0.06))
    assert abs(grasp[2] - (0.8 - 0.06)) < 1e-9
    _, _, default = manifold.solve(ee, center, np.array([0.0, 0.0, 0.0, 1.0]))
    assert abs(default[2] - 0.84) < 1e-9


def test_range_covers_the_whole_free_half_not_just_its_end():
    low, high = receiver_axial_range(0.075, LENGTH, MARGIN, SEP, mid_guard=0.02)
    assert (low, high) == (-usable_half_length(LENGTH, MARGIN), -0.02)


def test_range_never_gets_closer_to_the_giver_than_the_separation():
    # giver low in the upper half: the band must stop SEP short of the hand
    low, high = receiver_axial_range(0.03, LENGTH, MARGIN, SEP, mid_guard=0.0)
    assert high == pytest.approx(0.03 - SEP) and low == -usable_half_length(LENGTH, MARGIN)
    assert receiver_axial_range(0.03, LENGTH, MARGIN, 0.2, mid_guard=0.0) is None


def test_lower_half_band_mirrors_for_a_giver_below_mid_height():
    low, high = receiver_axial_range(-0.05, LENGTH, MARGIN, SEP, mid_guard=0.02)
    assert low == pytest.approx(0.02) and high == usable_half_length(LENGTH, MARGIN)


def test_the_point_taken_follows_the_receivers_hand_inside_the_band():
    band = receiver_axial_range(0.075, LENGTH, MARGIN, SEP, mid_guard=0.02)
    assert clamp_to_range(-0.045, band) == -0.045            # hand already inside: keep its height
    assert clamp_to_range(-0.10, band) == band[0]             # hand below the band: lowest allowed
    assert clamp_to_range(0.0, band) == band[1]               # hand above: highest allowed (most clearance)


def test_coordinator_takes_the_band_point_nearest_the_receivers_hand():
    node = _coordinator()
    center = np.array([0.7, -0.2, 0.775])
    node._receiver_ee_position = center + np.array([-0.2, 0.0, -0.035])   # hand at axial -0.035
    candidate = node._select_lateral_candidate(center, np.array([0.0, 0.0, 0.0, 1.0]), None)
    assert abs(candidate['relative_position'][2] + 0.035) < 1e-9
