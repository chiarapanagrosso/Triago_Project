"""Regression tests for grasp_module.retreat_skip_motion (TEST MODE).

When enabled, releasing a held object -- via a simple release or a handover
departure -- must restore the CBF collision pairs and hand control back to
teleop immediately, with NO backing-out motion commanded at all. This exists
to observe whether the QP/CBF alone drives a clean separation from the
reanchored-in-place pose (see GraspModuleManager._initiate_handover_departure
/ _initiate_release_retreat).
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from triago_cbf_msgs.msg import GraspStateUpdate
from triago_teleop_arms.grasp_module_manager import GraspModuleManager


def _skip_motion_backend():
    backend = GraspModuleManager.__new__(GraspModuleManager)
    manager = MagicMock()
    manager.now_seconds.return_value = 3.0
    manager.p_real_right = np.array([0.40, -0.20, 1.00])
    manager.q_real_right = np.array([0.0, 0.0, 0.0, 1.0])
    manager.motion_owner = {'left': 'teleop', 'right': 'teleop'}
    manager.claim_motion.return_value = True
    backend.manager = manager
    backend.state = {'left': backend.IDLE, 'right': backend.IDLE}
    backend.context = {'left': None, 'right': None}
    backend.retreat_start_time = {'left': 0.0, 'right': 0.0}
    backend.retreat_target = {'left': None, 'right': None}
    backend.retreat_origin = {'left': None, 'right': None}
    backend._last_retreat_debug = {'left': -float('inf'), 'right': -float('inf')}
    backend.retreat_skip_motion = True
    backend.attached = {'left': None, 'right': SimpleNamespace()}
    backend.attach_transform = {'left': None, 'right': SimpleNamespace()}
    backend._publish_grasp_state = MagicMock()
    return backend


def test_handover_departure_skips_track_command_when_skip_motion_enabled():
    backend = _skip_motion_backend()
    candidate = SimpleNamespace(object_id='black_box')

    backend._initiate_handover_departure('right', candidate)

    backend.manager.set_goal_pose.assert_not_called()
    backend._publish_grasp_state.assert_called_once_with(
        'right', 'black_box', GraspStateUpdate.RELEASED)
    backend.manager.release_motion.assert_called_once_with(
        'right', 'grasp_module')
    assert backend.state['right'] == backend.IDLE
    assert backend.context['right'] is None


def test_release_retreat_skips_track_command_when_skip_motion_enabled():
    backend = _skip_motion_backend()
    candidate = SimpleNamespace(object_id='black_box')

    backend._initiate_release_retreat('right', candidate)

    backend.manager.set_goal_pose.assert_not_called()
    backend._publish_grasp_state.assert_called_once_with(
        'right', 'black_box', GraspStateUpdate.RELEASED)
    backend.manager.release_motion.assert_called_once_with(
        'right', 'grasp_module')
    assert backend.state['right'] == backend.IDLE
    assert backend.attached['right'] is None


def test_handover_departure_still_retreats_when_skip_motion_disabled():
    backend = _skip_motion_backend()
    backend.retreat_skip_motion = False
    backend.release_retreat_distance = 0.10
    backend.retreat_speed_mps = 0.10
    backend.retreat_timeout = 5.0
    backend.track_kp_lin = 1.5
    backend.track_kp_ang = 1.5
    backend.track_w_max_radps = 0.6
    candidate = SimpleNamespace(object_id='black_box')

    backend._initiate_handover_departure('right', candidate)

    backend.manager.set_goal_pose.assert_called_once()
    backend._publish_grasp_state.assert_not_called()
    backend.manager.release_motion.assert_not_called()
    assert backend.state['right'] == backend.HANDOVER_DEPART
