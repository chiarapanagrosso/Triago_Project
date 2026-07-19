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

    object_id, position, orientation, dimensions = node._scene_box
    assert object_id == 'object_12'
    assert position == pytest.approx([0.7, 0.1, 0.8])
    assert orientation == pytest.approx([0.0, 0.0, 0.0, 1.0])
    assert dimensions == pytest.approx({'x': 0.03, 'y': 0.05, 'z': 0.10})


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
