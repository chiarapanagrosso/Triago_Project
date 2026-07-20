"""Contract tests for PerceivedScene -> grasp registry conversion."""
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
from triago_cbf_msgs.msg import HandoverSkillActivation
from triago_perception_msgs.msg import PerceivedObject

from triago_teleop_arms.grasp_module_manager import DiscreteBoxGraspSolver
from triago_teleop_arms.scene_grasp_module_manager import SceneGraspModuleManager


def _manager():
    manager = SceneGraspModuleManager.__new__(SceneGraspModuleManager)
    manager._shape_strategies = {
        'cylinder': [
            {'generator': 'cylinder_lateral', 'grasp_offset_radius_scale': 0.0},
            {'generator': 'top_down_only'},
        ],
        'box': [{'generator': 'discrete_box'}],
    }
    return manager


def test_cylinder_full_dimensions_become_half_extent_collision_geometry():
    obj = PerceivedObject()
    obj.object_id = 'red_cylinder'
    obj.attachment_model = 'red_cylinder'
    obj.attachment_link = 'link'
    obj.shape_type = PerceivedObject.SHAPE_CYLINDER
    obj.dimensions = [0.08, 0.24]

    entry = _manager()._registry_entry(obj)

    assert entry['collision_shape']['type'] == 'cylinder'
    assert entry['collision_shape']['dimensions'] == [0.04, 0.12, 0.0]
    assert entry['visualization']['dimensions'] == [0.04, 0.24]
    assert [grasp['generator'] for grasp in entry['grasps']] == [
        'cylinder_lateral', 'top_down_only']


def test_box_geometry_and_real_provider_attachment_fallback():
    obj = PerceivedObject()
    obj.object_id = 'object_17'
    obj.shape_type = PerceivedObject.SHAPE_BOX
    obj.dimensions = [0.10, 0.06, 0.20]

    entry = _manager()._registry_entry(obj)

    assert entry['gazebo_model'] == 'object_17'
    assert entry['gazebo_link'] == 'link'
    assert entry['collision_shape']['dimensions'] == [0.05, 0.03, 0.10]
    assert entry['grasps'][0]['generator'] == 'discrete_box'


def test_unknown_shape_is_not_graspable():
    obj = PerceivedObject()
    obj.object_id = 'ambiguous_object'
    obj.shape_type = PerceivedObject.SHAPE_UNKNOWN
    obj.dimensions = [0.1, 0.1, 0.1]

    assert _manager()._registry_entry(obj) is None


def test_attached_object_pose_replaces_frozen_scene_pose_for_receiver():
    manager = SceneGraspModuleManager.__new__(SceneGraspModuleManager)
    candidate = SimpleNamespace(object_id='object_17', model='object_17')
    manager.attached = {'left': None, 'right': candidate}
    manager.model_states = {
        'object_17': (
            np.array([0.70, 0.00, 0.76]),
            np.array([0.0, 0.0, 0.0, 1.0]),
        ),
    }
    live_pose = (
        np.array([0.48, 0.21, 1.04]),
        np.array([0.0, 0.0, 0.7071068, 0.7071068]),
    )
    manager._attached_object_pose = lambda arm: live_pose

    manager._refresh_attached_object_states()

    stored_position, stored_orientation = manager.model_states['object_17']
    np.testing.assert_allclose(stored_position, live_pose[0])
    np.testing.assert_allclose(stored_orientation, live_pose[1])
    assert stored_position is not live_pose[0]
    assert stored_orientation is not live_pose[1]


def test_valid_snapshot_blocks_later_live_scene_updates():
    manager = SceneGraspModuleManager.__new__(SceneGraspModuleManager)
    manager._snapshot_received = False
    manager.reference_frame = 'base_footprint'
    received = []
    manager._scene_callback = received.append
    snapshot = SimpleNamespace(
        stale=False,
        header=SimpleNamespace(frame_id='base_footprint'),
    )

    manager._snapshot_callback(snapshot)
    manager._live_scene_callback(SimpleNamespace(stale=True))

    assert manager._snapshot_received
    assert received == [snapshot]


class _Publisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


def _handover_activation(*, active=True):
    msg = HandoverSkillActivation()
    msg.active = active
    msg.receiver_arm = 'left'
    msg.object_id = 'object_17'
    msg.candidate_id = 42
    msg.candidate_object_to_pregrasp.translation.y = 0.18

    # First +Y-face wrist branch from DiscreteBoxGraspSolver for an identity-
    # oriented box, expressed in the object frame.
    solver = DiscreteBoxGraspSolver(
        pregrasp_distance=0.18,
        top_down_pregrasp_distance=0.10,
    )
    _, orientation, _ = solver.solve(
        np.zeros(3),
        np.array([0.0, 0.0, 0.0, 1.0]),
        {'x': 0.10, 'y': 0.06, 'z': 0.20},
        ee_position=None,
    )[4]
    rotation = msg.candidate_object_to_pregrasp.rotation
    rotation.x, rotation.y, rotation.z, rotation.w = orientation
    return msg


def test_handover_activation_candidate_overrides_independent_tracking():
    manager = SceneGraspModuleManager.__new__(SceneGraspModuleManager)
    manager._handover_candidate_locks = {}
    manager.state = {'left': manager.IDLE, 'right': manager.HOLD}
    manager.attached = {'left': None, 'right': None}
    manager.registry = {
        'object_17': {
            'gazebo_model': 'object_17',
            'gazebo_link': 'link',
        },
    }
    solver = DiscreteBoxGraspSolver(
        # Deliberately different from the activation standoff. This recreates
        # the former simulation mismatch: the local tracker used 0.10 m while
        # the learned trajectory ended at the coordinator's 0.18 m pose.
        pregrasp_distance=0.10,
        top_down_pregrasp_distance=0.10,
    )
    manager._box_solvers = {
        'object_17': (
            manager.registry['object_17'],
            solver,
            {'x': 0.10, 'y': 0.06, 'z': 0.20},
        ),
    }
    object_position = np.array([0.62, -0.08, 0.91])
    object_orientation = Rotation.from_euler(
        'xyz', [8.0, -5.0, 35.0], degrees=True).as_quat()
    manager.model_states = {
        'object_17': (object_position, object_orientation),
    }

    # Seed the result that an independent nearest-candidate pass produced.
    manager.continuous_tracking = {
        'left': {'pregrasp_position': np.array([9.0, 9.0, 9.0])},
        'right': None,
    }
    manager.continuous_feasible = {'left': False, 'right': False}
    manager._object_holder = lambda object_id: (
        'right' if object_id == 'object_17' else None)
    manager._check_lateral_grasp_alignment = lambda *_args: (0.0, 0.0, 0.0)
    manager.grasp_position_threshold_enter = 0.02
    manager.grasp_orientation_threshold_enter = 0.10
    manager.axis_alignment_threshold_enter = 0.10
    manager.plane_perpendicularity_threshold_enter = 0.10
    manager.centering_threshold_enter = 1.0
    manager._float64_multi_array_msg_type = lambda: SimpleNamespace(data=[])
    manager.grasp_error_pub = {'left': _Publisher(), 'right': _Publisher()}
    manager.manager = SimpleNamespace(
        p_real_left=np.array([0.0, 0.0, 0.0]),
        q_real_left=np.array([0.0, 0.0, 0.0, 1.0]),
        get_logger=lambda: SimpleNamespace(
            info=lambda *_args: None,
            error=lambda *_args: None,
        ),
    )

    activation = _handover_activation()
    manager._handover_skill_callback(activation)

    relative_position = np.array([0.0, 0.18, 0.0])
    expected_position = (
        object_position
        + Rotation.from_quat(object_orientation).apply(relative_position)
    )
    relative_orientation = np.array([
        activation.candidate_object_to_pregrasp.rotation.x,
        activation.candidate_object_to_pregrasp.rotation.y,
        activation.candidate_object_to_pregrasp.rotation.z,
        activation.candidate_object_to_pregrasp.rotation.w,
    ])
    expected_orientation = (
        Rotation.from_quat(object_orientation)
        * Rotation.from_quat(relative_orientation)
    )

    # Put the EE exactly on the authoritative pose so feasibility is also
    # evaluated against that pose, rather than the independently generated one.
    manager.manager.p_real_left = expected_position.copy()
    manager.manager.q_real_left = expected_orientation.as_quat()
    manager._apply_handover_candidate_locks()

    tracked = manager.continuous_tracking['left']
    np.testing.assert_allclose(
        tracked['pregrasp_position'], expected_position, atol=1e-12)
    orientation_error = (
        expected_orientation.inv()
        * Rotation.from_quat(tracked['pregrasp_orientation'])
    ).magnitude()
    assert orientation_error < 1e-12
    assert tracked['handover_candidate_id'] == 42
    assert manager.continuous_feasible['left']

    # Prove the test exercises the historical mismatch: an independent solver
    # at 0.10 m does not produce the activation's 0.18 m terminal position.
    independent_positions = [
        candidate[0]
        for candidate in solver.solve(
            object_position,
            object_orientation,
            {'x': 0.10, 'y': 0.06, 'z': 0.20},
            ee_position=expected_position,
        )[:8]
    ]
    assert min(
        np.linalg.norm(position - expected_position)
        for position in independent_positions
    ) > 0.07

    # The same immutable object-relative candidate must move rigidly with the
    # held object instead of being frozen at activation time.
    moved_position = np.array([0.74, 0.03, 1.02])
    moved_orientation = Rotation.from_euler(
        'xyz', [-4.0, 12.0, 58.0], degrees=True)
    manager.model_states['object_17'] = (
        moved_position,
        moved_orientation.as_quat(),
    )
    expected_moved_pregrasp = (
        moved_position + moved_orientation.apply(relative_position)
    )
    expected_moved_orientation = (
        moved_orientation * Rotation.from_quat(relative_orientation)
    )
    manager.manager.p_real_left = expected_moved_pregrasp.copy()
    manager.manager.q_real_left = expected_moved_orientation.as_quat()

    manager._apply_handover_candidate_locks()

    moved_tracking = manager.continuous_tracking['left']
    np.testing.assert_allclose(
        moved_tracking['pregrasp_position'],
        expected_moved_pregrasp,
        atol=1e-12,
    )
    moved_orientation_error = (
        expected_moved_orientation.inv()
        * Rotation.from_quat(moved_tracking['pregrasp_orientation'])
    ).magnitude()
    assert moved_orientation_error < 1e-12


def test_handover_deactivation_clears_authoritative_candidate():
    manager = SceneGraspModuleManager.__new__(SceneGraspModuleManager)
    manager._handover_candidate_locks = {}
    manager.manager = SimpleNamespace(
        get_logger=lambda: SimpleNamespace(
            info=lambda *_args: None,
            error=lambda *_args: None,
        ),
    )

    manager._handover_skill_callback(_handover_activation(active=True))
    assert manager._handover_candidate_locks['left']['candidate_id'] == 42

    manager._handover_skill_callback(_handover_activation(active=False))
    assert 'left' not in manager._handover_candidate_locks
