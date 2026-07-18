import numpy as np
from scipy.spatial.transform import Rotation
from triago_perception_msgs.msg import PerceivedObject

from triago_teleop_arms.grasp_module_manager import DiscreteBoxGraspSolver
from triago_teleop_arms.handover_task_coordinator_scene_runtime import (
    OperatorSynchronizedSceneHandoverTaskCoordinator,
)


class _Logger:
    def info(self, *_args, **_kwargs):
        pass

    def warn(self, *_args, **_kwargs):
        pass

    def error(self, *_args, **_kwargs):
        pass


def _coordinator():
    node = OperatorSynchronizedSceneHandoverTaskCoordinator.__new__(
        OperatorSynchronizedSceneHandoverTaskCoordinator)
    node._pending_object_id = 'black_box'
    node._held_object_id = ''
    node._detected_geometry_by_object = {
        'black_box': (
            PerceivedObject.SHAPE_BOX,
            (0.03, 0.05, 0.10),
        ),
    }
    node._box_dimensions = {}
    node._solver = DiscreteBoxGraspSolver(
        pregrasp_distance=0.18,
        top_down_pregrasp_distance=0.18,
    )
    node._lateral_candidate_count = 8
    node._receiver_ee_orientation = np.array([0.0, 0.0, 0.0, 1.0])
    node.learned_pregrasp_offset_base = np.array([0.0, 0.18, 0.0])
    node.learned_pregrasp_direction_base = np.array([0.0, 1.0, 0.0])
    node.learned_pregrasp_face_alignment_min = 0.70
    node._candidate_counter = 0
    node.get_logger = lambda: _Logger()
    return node


def test_activation_goal_matches_demonstrated_plus_y_base_offset():
    node = _coordinator()

    object_position = np.array([
        0.7116072366329469,
        -0.019363445860155405,
        0.7624846584583536,
    ])
    object_orientation = np.array([
        0.0051605299660888735,
        -0.06750915099279177,
        0.015315056032939112,
        0.9975877568020817,
    ])
    # Deliberately far above the object. The old nearest-face solver projected
    # this height into the terminal goal; the learned terminal convention must
    # not depend on it.
    receiver_position = np.array([0.50, 0.10, 1.20])

    candidate = node._select_lateral_candidate(
        object_position,
        object_orientation,
        receiver_position,
    )

    assert candidate is not None
    R_object = Rotation.from_quat(object_orientation)
    composed_goal = (
        object_position
        + R_object.apply(candidate['relative_position'])
    )
    expected_goal = object_position + np.array([0.0, 0.18, 0.0])

    np.testing.assert_allclose(composed_goal, expected_goal, atol=1e-9)
    assert np.isclose(composed_goal[2], expected_goal[2], atol=1e-12)


def test_selected_gripper_orientation_approaches_from_plus_y_side():
    node = _coordinator()
    object_position = np.array([0.71, -0.02, 0.76])
    object_orientation = np.array([0.0, 0.0, 0.0, 1.0])

    candidate = node._select_lateral_candidate(
        object_position,
        object_orientation,
        np.array([0.5, 0.2, 0.8]),
    )

    R_object = Rotation.from_quat(object_orientation)
    orientation_base = (
        R_object
        * Rotation.from_quat(candidate['relative_orientation'])
    )
    ee_x_base = orientation_base.as_matrix()[:, 0]

    # The solver convention points EE local +X inward toward the object. For a
    # pregrasp on the +Y side, inward is -Y in base_footprint.
    assert float(np.dot(ee_x_base, np.array([0.0, -1.0, 0.0]))) > 0.999
