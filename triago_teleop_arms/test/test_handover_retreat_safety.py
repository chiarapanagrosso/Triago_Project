"""Regression tests for post-handover/retreat command ownership.

RELEASED (which restores the CBF collision pairs) and handing the arm back
to teleop happen either once the EE is MEASURED at the retreat target, or
once retreat_timeout_s elapses without reaching it -- whichever comes
first. The timeout is a deliberate give-up: a retreat that cannot complete
(a joint limit, a real blockage) must not leave the arm stuck indefinitely,
so control and collision are restored anyway once the cap is hit. See
GraspModuleManager._tick_abort_retreat / _tick_handover_departure.

A later version tried alternative retreat directions (up, sideways) once
stalled instead of giving up. That was reverted after it caused the two arms
to collide live: during a handover departure the CBF's giver<->receiver
end-effector pair is deliberately relaxed, so a direction chosen blind to the
other arm's position was unsafe. The retreat now always retries the single
planned direction and gives up (restoring CBF, handing back control) on
timeout -- see target_manager.py's grasp_module.retreat_timeout_s comment.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from triago_cbf_msgs.msg import GraspStateUpdate
from triago_teleop_arms.grasp_module_manager import GraspModuleManager
from triago_teleop_arms.target_manager import TargetManager


def _departure_backend(actual_position, elapsed):
    backend = GraspModuleManager.__new__(GraspModuleManager)
    manager = MagicMock()
    manager.now_seconds.return_value = elapsed
    manager.p_real_right = np.asarray(actual_position, dtype=float)
    manager.p_curr_right = np.array([0.45, -0.20, 1.00])
    manager.motion_owner = {'left': 'teleop', 'right': 'grasp_module'}
    backend.manager = manager
    backend.state = {'left': backend.IDLE, 'right': backend.HANDOVER_DEPART}
    backend.context = {
        'left': None, 'right': SimpleNamespace(object_id='black_box')}
    backend.retreat_start_time = {'left': 0.0, 'right': 0.0}
    backend.retreat_target = {
        'left': None, 'right': np.array([0.40, -0.20, 1.00])}
    backend.retreat_origin = {
        'left': None, 'right': np.array([0.50, -0.20, 1.00])}
    backend.retreat_position_tolerance = 0.02
    backend.retreat_timeout = 8.0
    backend.retreat_debug_period = 0.25
    backend.log_period = 0.5
    backend._last_retreat_debug = {'left': -float('inf'), 'right': -float('inf')}
    backend._logged_state = {'left': backend.IDLE, 'right': backend.IDLE}
    backend._publish_grasp_state = MagicMock()
    return backend


def test_departure_duration_is_not_mistaken_for_measured_clearance():
    backend = _departure_backend([0.46, -0.20, 1.00], elapsed=2.1)

    backend._tick_handover_departure('right')

    assert backend.state['right'] == backend.HANDOVER_DEPART
    backend._publish_grasp_state.assert_not_called()
    backend.manager.release_motion.assert_not_called()


def test_departure_releases_only_after_position_is_reached():
    backend = _departure_backend([0.405, -0.20, 1.00], elapsed=2.1)

    backend._tick_handover_departure('right')

    backend._publish_grasp_state.assert_called_once_with(
        'right', 'black_box', GraspStateUpdate.RELEASED)
    backend.manager.release_motion.assert_called_once_with(
        'right', 'grasp_module')
    assert backend.state['right'] == backend.IDLE


def test_departure_past_timeout_gives_up_and_hands_back_anyway():
    """Past retreat_timeout_s without measured clearance: RELEASED (CBF
    restored) and handed back to teleop anyway -- the retreat is not
    retried forever."""
    backend = _departure_backend([0.46, -0.20, 1.00], elapsed=8.1)

    backend._tick_handover_departure('right')

    backend._publish_grasp_state.assert_called_once_with(
        'right', 'black_box', GraspStateUpdate.RELEASED)
    backend.manager.release_motion.assert_called_once_with(
        'right', 'grasp_module')
    assert backend.state['right'] == backend.IDLE


def test_departure_does_not_time_out_before_the_timeout():
    backend = _departure_backend([0.46, -0.20, 1.00], elapsed=4.0)

    backend._tick_handover_departure('right')

    backend._publish_grasp_state.assert_not_called()
    backend.manager.release_motion.assert_not_called()
    assert backend.state['right'] == backend.HANDOVER_DEPART


def test_abort_retreat_gives_up_on_timeout_too():
    """Same rule for the abort/release-retreat path (_tick_abort_retreat)."""
    backend = _departure_backend([0.46, -0.20, 1.00], elapsed=8.1)
    backend.state['right'] = backend.ABORT_RETREAT

    backend._tick_abort_retreat('right')

    backend._publish_grasp_state.assert_called_once_with(
        'right', 'black_box', GraspStateUpdate.RELEASED)
    backend.manager.release_motion.assert_called_once_with(
        'right', 'grasp_module')
    assert backend.state['right'] == backend.IDLE


def test_abort_retreat_releases_once_measured_clear():
    backend = _departure_backend([0.405, -0.20, 1.00], elapsed=2.1)
    backend.state['right'] = backend.ABORT_RETREAT

    backend._tick_abort_retreat('right')

    backend._publish_grasp_state.assert_called_once_with(
        'right', 'black_box', GraspStateUpdate.RELEASED)
    backend.manager.release_motion.assert_called_once_with(
        'right', 'grasp_module')
    assert backend.state['right'] == backend.IDLE


def test_release_motion_reanchors_shared_mode_at_achieved_pose():
    manager = TargetManager.__new__(TargetManager)
    manager.motion_owner = {'left': 'teleop', 'right': 'grasp_module'}
    manager.p_real_right = np.array([0.40, -0.20, 1.00])
    manager.q_real_right = np.array([0.0, 0.0, 0.0, 1.0])
    manager.p_curr_right = np.array([0.35, -0.20, 1.00])
    manager.q_curr_right = np.array([0.0, 0.0, 0.0, 1.0])
    manager.v_curr_right = np.ones(3)
    manager.w_curr_right = np.ones(3)
    manager.mode_right = 'MIN_JERK'
    manager._reanchor = True
    manager._anchor_pos = {
        'left': None, 'right': np.array([0.50, -0.20, 1.00])}
    manager._anchor_quat = {
        'left': None, 'right': np.array([0.0, 0.0, 0.0, 1.0])}
    manager.get_logger = MagicMock()
    manager.now_seconds = lambda: 12.0
    manager.teleop_resume_time = {'left': None, 'right': None}

    assert manager.release_motion('right', 'grasp_module')
    assert manager.teleop_resume_time['right'] == 12.0

    np.testing.assert_allclose(manager.p_curr_right, manager.p_real_right)
    np.testing.assert_allclose(manager._anchor_pos['right'], manager.p_real_right)
    np.testing.assert_allclose(manager.v_curr_right, np.zeros(3))
    assert manager.motion_owner['right'] == 'teleop'
    assert manager.mode_right == 'TELEOP'
