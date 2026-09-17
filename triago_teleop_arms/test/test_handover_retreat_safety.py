"""Regression tests for safe post-handover command ownership."""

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
    backend._last_retreat_debug = {'left': -float('inf'), 'right': -float('inf')}
    backend._retreat_timeout_reported = {'left': False, 'right': False}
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


def test_departure_timeout_keeps_safe_owner_and_relaxed_pairs():
    backend = _departure_backend([0.46, -0.20, 1.00], elapsed=8.1)

    backend._tick_handover_departure('right')

    assert backend.state['right'] == backend.HANDOVER_DEPART
    backend._publish_grasp_state.assert_not_called()
    backend.manager.release_motion.assert_not_called()
    backend.manager.get_logger.return_value.error.assert_called_once()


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

    assert manager.release_motion('right', 'grasp_module')

    np.testing.assert_allclose(manager.p_curr_right, manager.p_real_right)
    np.testing.assert_allclose(manager._anchor_pos['right'], manager.p_real_right)
    np.testing.assert_allclose(manager.v_curr_right, np.zeros(3))
    assert manager.motion_owner['right'] == 'teleop'
    assert manager.mode_right == 'TELEOP'
