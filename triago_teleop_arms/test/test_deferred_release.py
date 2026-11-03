"""CBF collision pairs must not be restored while the gripper still overlaps.

Restoring the gripper<->object pair with the gripper still around the object
gives the QP a barrier that is already violated: infeasible, both arms frozen.
On a retreat that timed out the arm is still handed back to the operator
(nothing aborts) but RELEASED waits until the gripper is measured clear.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from triago_cbf_msgs.msg import GraspStateUpdate
from triago_teleop_arms.grasp_module_manager import GraspModuleManager

OBJECT = np.array([0.50, -0.20, 1.00])


def _backend(ee, elapsed):
    backend = GraspModuleManager.__new__(GraspModuleManager)
    manager = MagicMock()
    manager.now_seconds.return_value = elapsed
    manager.p_real_right = np.asarray(ee, dtype=float)
    manager.p_curr_right = np.array([0.45, -0.20, 1.00])
    manager.motion_owner = {'left': 'teleop', 'right': 'grasp_module'}
    backend.manager = manager
    backend.state = {'left': backend.IDLE, 'right': backend.ABORT_RETREAT}
    backend.context = {'left': None, 'right': SimpleNamespace(object_id='cup')}
    backend.retreat_start_time = {'left': 0.0, 'right': 0.0}
    backend.retreat_target = {'left': None, 'right': np.array([0.40, -0.20, 1.00])}
    backend.retreat_origin = {'left': None, 'right': np.array([0.50, -0.20, 1.00])}
    backend.retreat_position_tolerance = 0.02
    backend.retreat_timeout = 8.0
    backend.release_retreat_distance = 0.10
    backend.retreat_debug_period = 0.25
    backend.log_period = 0.5
    backend._last_retreat_debug = {'left': -float('inf'), 'right': -float('inf')}
    backend._logged_state = {'left': backend.IDLE, 'right': backend.IDLE}
    backend._object_position = lambda _id: OBJECT
    backend._publish_grasp_state = MagicMock()
    return backend


def test_timed_out_retreat_still_overlapping_hands_back_but_keeps_pairs_relaxed():
    backend = _backend(ee=OBJECT + np.array([-0.03, 0.0, 0.0]), elapsed=8.1)

    backend._tick_abort_retreat('right')

    backend.manager.release_motion.assert_called_once_with('right', 'grasp_module')
    assert backend.state['right'] == backend.IDLE
    backend._publish_grasp_state.assert_not_called()
    assert ('right', 'cup') in backend._pending_release


def test_deferred_restore_happens_once_the_operator_moves_clear():
    backend = _backend(ee=OBJECT + np.array([-0.03, 0.0, 0.0]), elapsed=8.1)
    backend._tick_abort_retreat('right')

    backend._process_pending_releases()
    backend._publish_grasp_state.assert_not_called()  # still overlapping

    backend.manager.p_real_right = OBJECT + np.array([-0.12, 0.0, 0.0])
    backend._process_pending_releases()
    backend._publish_grasp_state.assert_called_once_with(
        'right', 'cup', GraspStateUpdate.RELEASED)

    # RELEASED popping the pending entry is done by the real publisher.
    backend._pending_release.pop(('right', 'cup'))
    backend._process_pending_releases()
    backend._publish_grasp_state.assert_called_once()


def test_measured_clear_retreat_still_restores_immediately():
    backend = _backend(ee=[0.405, -0.20, 1.00], elapsed=2.1)

    backend._tick_abort_retreat('right')

    backend._publish_grasp_state.assert_called_once_with(
        'right', 'cup', GraspStateUpdate.RELEASED)
    assert not getattr(backend, '_pending_release', {})


def test_timed_out_but_already_clear_restores_immediately():
    backend = _backend(ee=OBJECT + np.array([-0.15, 0.0, 0.0]), elapsed=8.1)

    backend._tick_abort_retreat('right')

    backend._publish_grasp_state.assert_called_once_with(
        'right', 'cup', GraspStateUpdate.RELEASED)


def test_pending_restore_waits_while_the_arm_is_in_a_new_transaction():
    backend = _backend(ee=OBJECT + np.array([-0.03, 0.0, 0.0]), elapsed=8.1)
    backend._tick_abort_retreat('right')
    backend.state['right'] = backend.GRASP_ALIGN
    backend.manager.p_real_right = OBJECT + np.array([-0.20, 0.0, 0.0])

    backend._process_pending_releases()

    backend._publish_grasp_state.assert_not_called()


def test_real_publisher_clears_the_pending_entry_on_released():
    backend = GraspModuleManager.__new__(GraspModuleManager)
    backend._pending_release = {('right', 'cup'): 'timeout'}
    backend.manager = MagicMock()
    backend._get_collision_shape = lambda _id: (0, [0.02, 0.075, 0.0])
    backend.model_states = {}
    backend.registry = {'cup': {}}
    backend.attached = {'left': None, 'right': None}
    backend.attach_transform = {'left': None, 'right': None}
    backend.context = {'left': None, 'right': None}
    backend.grasp_state_pub = MagicMock()
    backend.grasp_state_pub_ = MagicMock()

    try:
        backend._publish_grasp_state('right', 'cup', GraspStateUpdate.RELEASED)
    except Exception:
        pass  # only the bookkeeping before the message is built matters here

    assert ('right', 'cup') not in backend._pending_release
