import numpy as np
from scipy.spatial.transform import Rotation
from triago_perception_msgs.msg import PerceivedObject

from triago_teleop_arms.grasp_module_manager import DiscreteBoxGraspSolver
from triago_teleop_arms.handover_task_coordinator_learned_orientation import (
    LearnedOrientationHandoverTaskCoordinator,
)


class _Logger:
    def info(self, *_args, **_kwargs):
        pass

    def warn(self, *_args, **_kwargs):
        pass

    def error(self, *_args, **_kwargs):
        pass


def _coordinator():
    node = LearnedOrientationHandoverTaskCoordinator.__new__(
        LearnedOrientationHandoverTaskCoordinator)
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
    node.learned_orientation_max_error_rad = 0.80
    node._candidate_counter = 0
    node.get_logger = lambda: _Logger()
    return node


def test_terminal_orientation_selects_plus_y_face_independent_of_current_ee():
    node = _coordinator()
    object_position = np.array([0.71, -0.02, 0.76])
    object_orientation = np.array([0.0, 0.0, 0.0, 1.0])

    candidates = node._solver.solve(
        object_position,
        object_orientation,
        {'x': 0.03, 'y': 0.05, 'z': 0.10},
        ee_position=None,
    )[:8]
    # Solver ordering: +X (2), -X (2), +Y (2), -Y (2). Use the learned
    # terminal quaternion from the first +Y branch.
    node._learned_terminal_orientation = np.asarray(candidates[4][1])

    selected = node._select_lateral_candidate(
        object_position,
        object_orientation,
        # Deliberately place the current EE near the -X face. It must not affect
        # learned-orientation candidate selection.
        np.array([0.45, -0.02, 0.76]),
    )

    assert selected is not None
    R_object = Rotation.from_quat(object_orientation)
    goal_base = object_position + R_object.apply(selected['relative_position'])
    np.testing.assert_allclose(
        goal_base,
        object_position + np.array([0.0, 0.18, 0.0]),
        atol=1e-9,
    )


def test_selected_orientation_matches_learned_endpoint():
    node = _coordinator()
    object_position = np.array([0.71, -0.02, 0.76])
    object_orientation = Rotation.from_euler('z', 0.2).as_quat()

    candidates = node._solver.solve(
        object_position,
        object_orientation,
        {'x': 0.03, 'y': 0.05, 'z': 0.10},
        ee_position=None,
    )[:8]
    desired_index = 5
    node._learned_terminal_orientation = np.asarray(candidates[desired_index][1])

    selected = node._select_lateral_candidate(
        object_position,
        object_orientation,
        np.array([1.0, 1.0, 1.0]),
    )

    selected_base_orientation = (
        Rotation.from_quat(object_orientation)
        * Rotation.from_quat(selected['relative_orientation'])
    ).as_quat()
    error = node._orientation_distance(
        node._learned_terminal_orientation,
        selected_base_orientation,
    )
    assert error < 1e-9
