import numpy as np
import pytest

from prodmp_processing.prodmp_reference_generator_with_arbitrator_phase import (
    ProDMPReferenceGeneratorWithArbitratorPhase,
)
from triago_perception_msgs.msg import PerceivedObject, PerceivedScene


class _Logger:
    def info(self, _message):
        pass

    def warn(self, _message):
        pass

    def error(self, _message):
        pass


def _object(object_id, shape_type, dimensions):
    obj = PerceivedObject()
    obj.object_id = object_id
    obj.role = PerceivedObject.ROLE_GRASPABLE
    obj.shape_type = shape_type
    obj.lifecycle_state = PerceivedObject.STATE_CONFIRMED
    obj.dimensions = dimensions
    obj.pose.position.x = 0.7
    obj.pose.position.y = 0.1
    obj.pose.position.z = 0.8
    obj.pose.orientation.w = 1.0
    return obj


def _generator():
    node = ProDMPReferenceGeneratorWithArbitratorPhase.__new__(
        ProDMPReferenceGeneratorWithArbitratorPhase)
    node.grasp_goal_reference_frame = 'base_footprint'
    node.grasp_goal_require_converged_scene = True
    node.grasp_goal_selection_mode = 'single_box'
    node.grasp_goal_configured_object_id = ''
    node.grasp_goal_object_id = ''
    node._scene_box = None
    node._scene_box_count_logged = None
    node._grasp_goal_wait_logged = True
    node.initialized = False
    node.get_logger = lambda: _Logger()
    return node


def _scene(objects):
    scene = PerceivedScene()
    scene.header.frame_id = 'base_footprint'
    scene.converged = True
    scene.stale = False
    scene.objects = objects
    return scene


def test_single_box_is_selected_by_shape_and_preserves_full_dimensions():
    node = _generator()
    node._scene_for_goal_callback(_scene([
        _object('object_7', PerceivedObject.SHAPE_CYLINDER, [0.04, 0.10]),
        _object('object_12', PerceivedObject.SHAPE_BOX, [0.03, 0.05, 0.10]),
    ]))

    object_id, position, orientation, dimensions, shape_type = node._scene_box
    assert object_id == 'object_12'
    assert position == pytest.approx([0.7, 0.1, 0.8])
    assert orientation == pytest.approx([0.0, 0.0, 0.0, 1.0])
    assert dimensions == pytest.approx({'x': 0.03, 'y': 0.05, 'z': 0.10})
    assert shape_type == PerceivedObject.SHAPE_BOX


def test_multiple_boxes_are_rejected_instead_of_selecting_by_track_id():
    node = _generator()
    node._scene_for_goal_callback(_scene([
        _object('object_4', PerceivedObject.SHAPE_BOX, [0.03, 0.05, 0.10]),
        _object('object_9', PerceivedObject.SHAPE_BOX, [0.04, 0.06, 0.12]),
    ]))

    assert node._scene_box is None
    assert node.grasp_goal_object_id == ''


def test_simulation_object_id_selects_black_box_among_multiple_boxes():
    node = _generator()
    node.grasp_goal_selection_mode = 'object_id'
    node.grasp_goal_configured_object_id = 'black_box'
    node._scene_for_goal_callback(_scene([
        _object('another_box', PerceivedObject.SHAPE_BOX, [0.04, 0.06, 0.12]),
        _object('black_box', PerceivedObject.SHAPE_BOX, [0.03, 0.05, 0.10]),
    ]))

    assert node._scene_box[0] == 'black_box'
    assert node.grasp_goal_object_id == 'black_box'


def test_single_box_mode_ignores_a_cylinder_even_when_alone_on_the_scene():
    # single_box (the generic, non-object_id selection mode) stays box-only:
    # a lone cylinder must never be picked up implicitly by "the one box on
    # the table" logic, since that mode's whole premise is that a box exists.
    node = _generator()
    node._scene_for_goal_callback(_scene([
        _object('red_cylinder', PerceivedObject.SHAPE_CYLINDER, [0.04, 0.15]),
    ]))

    assert node._scene_box is None
    assert node.grasp_goal_object_id == ''


def test_object_id_mode_selects_a_requested_cylinder():
    node = _generator()
    node.grasp_goal_selection_mode = 'object_id'
    node.grasp_goal_configured_object_id = 'red_cylinder'
    node._scene_for_goal_callback(_scene([
        _object('blue_cylinder', PerceivedObject.SHAPE_CYLINDER, [0.04, 0.15]),
        _object('red_cylinder', PerceivedObject.SHAPE_CYLINDER, [0.04, 0.15]),
    ]))

    object_id, position, orientation, dimensions, shape_type = node._scene_box
    assert object_id == 'red_cylinder'
    assert dimensions == pytest.approx({'diameter': 0.04, 'length': 0.15})
    assert shape_type == PerceivedObject.SHAPE_CYLINDER
    assert node.grasp_goal_object_id == 'red_cylinder'


def _lateral_generator():
    import numpy as np
    from scipy.spatial.transform import Rotation

    node = _generator()
    node.grasp_goal_cylinder_grasp = 'lateral'
    node.grasp_goal_cylinder_end_margin_fraction = 0.20
    node.grasp_goal_cylinder_angle_samples = 72
    node.grasp_goal_learned_orientation_max_error = 0.80
    node.grasp_goal_pregrasp_distance = 0.10
    node.has_orientation = True
    # rack_world left model: demonstrated pre-grasp and final orientation.
    node.g_nom = np.array([0.655, 0.232, 0.842])
    node.q0_nom = np.array([0.0, 0.0, 0.0, 1.0])
    node.g_ori_nom = Rotation.from_quat([-0.947, 0.32, -0.001, 0.019]).as_rotvec()
    return node


def _place_cylinder(node, x, y):
    node._scene_box = ('red_cylinder', np.array([x, y, 0.78]),
                       np.array([0.0, 0.0, 0.0, 1.0]),
                       {'diameter': 0.04, 'length': 0.16},
                       PerceivedObject.SHAPE_CYLINDER)


def test_lateral_goal_follows_the_cylinder_with_the_learned_orientation():
    node = _lateral_generator()
    _place_cylinder(node, 0.81, 0.15)
    pregrasp, orientation, grasp, _ = node._resolve_grasp_goal_pose()
    assert grasp == pytest.approx([0.81, 0.15, 0.842], abs=1e-6)  # demonstrated height
    assert abs(pregrasp[2] - 0.842) < 1e-6                        # lateral: not raised
    assert np.linalg.norm(pregrasp[:2] - grasp[:2]) == pytest.approx(0.10, abs=1e-6)
    from scipy.spatial.transform import Rotation
    learned = Rotation.from_quat([-0.947, 0.32, -0.001, 0.019])
    assert (learned.inv() * Rotation.from_quat(orientation)).magnitude() < 0.1

    first = pregrasp.copy()
    _place_cylinder(node, 0.70, 0.20)  # moved: the goal moves with it
    moved, _, _, _ = node._resolve_grasp_goal_pose()
    assert moved - first == pytest.approx([-0.11, 0.05, 0.0], abs=1e-6)


def test_lateral_goal_is_refused_when_no_candidate_matches_the_learned_orientation():
    node = _lateral_generator()
    from scipy.spatial.transform import Rotation
    # approach axis pointing straight down: no LATERAL candidate looks like it
    node.g_ori_nom = Rotation.from_euler('y', 90, degrees=True).as_rotvec()
    node.grasp_goal_learned_orientation_max_error = 0.30
    _place_cylinder(node, 0.81, 0.15)
    assert node._resolve_grasp_goal_pose() is None
