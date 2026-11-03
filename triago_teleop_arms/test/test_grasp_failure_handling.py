"""Failure handling around the link-attacher during grasps and handovers.

The grasp module parks arms in ATTACH/DETACH while a link-attacher call is in
flight and tick() skips those states, so an unanswered call used to freeze
the arm -- in a handover, both arms at once, each waiting on the other.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from triago_teleop_arms import grasp_module_manager
from triago_teleop_arms.grasp_module_manager import (
    GraspCandidate, GraspModuleManager)


class _FakeLinkService:
    """Stands in for AttachLink/DetachLink: a fresh request object every time."""

    Request = staticmethod(lambda: SimpleNamespace())


@pytest.fixture(autouse=True)
def _fresh_link_requests(monkeypatch):
    monkeypatch.setattr(grasp_module_manager, 'AttachLink', _FakeLinkService)
    monkeypatch.setattr(grasp_module_manager, 'DetachLink', _FakeLinkService)


class _Clock:
    def __init__(self):
        self.t = 0.0


def _backend(clock):
    grasp = GraspModuleManager.__new__(GraspModuleManager)
    manager = MagicMock()
    manager.now_seconds.side_effect = lambda: clock.t
    manager.claim_motion.return_value = True
    for arm in ('left', 'right'):
        setattr(manager, f'p_real_{arm}', np.array([0.5, 0.1 if arm == 'left' else -0.1, 1.0]))
        setattr(manager, f'q_real_{arm}', np.array([0.0, 0.0, 0.0, 1.0]))
    grasp.manager = manager
    grasp.state = {'left': grasp.IDLE, 'right': grasp.IDLE}
    grasp.context = {'left': None, 'right': None}
    grasp.attached = {'left': None, 'right': None}
    grasp.attach_transform = {'left': None, 'right': None}
    grasp.retreat_target = {'left': None, 'right': None}
    grasp.retreat_origin = {'left': None, 'right': None}
    grasp.retreat_start_time = {'left': 0.0, 'right': 0.0}
    grasp._last_retreat_debug = {'left': -float('inf'), 'right': -float('inf')}
    grasp.retreat_skip_motion = False
    grasp.release_retreat_distance = 0.10
    grasp.retreat_speed_mps = 0.1
    grasp.robot_model = 'triago'
    grasp.ee_links = {'left': 'ee_left', 'right': 'ee_right'}
    grasp.detach_client = MagicMock()
    grasp.detach_client.service_is_ready.return_value = True
    grasp.attach_client = MagicMock()
    grasp.attach_client.service_is_ready.return_value = True
    grasp._command_track = MagicMock(return_value=True)
    grasp._publish_grasp_state = MagicMock()
    grasp._capture_attach_transform = MagicMock()
    grasp._enter_hold = MagicMock()
    grasp._log_phase_transition = MagicMock()
    return grasp


def _candidate(held_by=None):
    return GraspCandidate(
        object_id='cup', grasp_name='continuous_manifold', model='cup', link='link',
        grasp_position=np.array([0.7, 0.0, 0.8]),
        grasp_orientation=np.array([0.0, 0.0, 0.0, 1.0]),
        pregrasp_position=np.array([0.55, 0.0, 0.8]), score=0.0, held_by=held_by)


def test_unanswered_handover_detach_no_longer_freezes_both_arms():
    clock = _Clock()
    grasp = _backend(clock)
    cup = _candidate(held_by='right')
    grasp.attached['right'] = cup
    grasp.context['left'] = cup

    grasp._handover_transfer('left', cup)
    assert (grasp.state['left'], grasp.state['right']) == (grasp.ATTACH, grasp.DETACH)

    clock.t = 2.0
    grasp._check_link_watchdog()  # still within its time budget
    assert grasp.state['right'] == grasp.DETACH

    clock.t = 3.5
    grasp._check_link_watchdog()

    assert grasp.state['left'] == grasp.RELEASE_RETREAT
    assert grasp.state['right'] == grasp.RELEASE_RETREAT
    assert grasp.attached == {'left': None, 'right': None}
    for arm in ('left', 'right'):
        grasp.manager._command_gripper_fingers.assert_any_call(arm, 'open')
    # The attacher was asked to drop the object from both end-effectors.
    requests = [call.args[0] for call in grasp.detach_client.call_async.call_args_list]
    assert {r.link1_name for r in requests[1:]} == {'ee_left', 'ee_right'}


def test_a_late_answer_after_the_watchdog_recovered_is_ignored():
    clock = _Clock()
    grasp = _backend(clock)
    cup = _candidate(held_by='right')
    grasp.attached['right'] = cup
    grasp.context['left'] = cup
    grasp._handover_transfer('left', cup)
    late_callback = grasp.detach_client.call_async.return_value.add_done_callback.call_args.args[0]

    clock.t = 3.5
    grasp._check_link_watchdog()
    grasp.attach_client.call_async.reset_mock()

    late_callback(SimpleNamespace(result=lambda: SimpleNamespace(success=True, message='')))

    grasp.attach_client.call_async.assert_not_called()
    assert grasp.state['left'] == grasp.RELEASE_RETREAT


def test_a_normal_answer_within_the_budget_still_works():
    clock = _Clock()
    grasp = _backend(clock)
    cup = _candidate(held_by='right')
    grasp.attached['right'] = cup
    grasp.context['left'] = cup
    grasp._handover_transfer('left', cup)
    callback = grasp.detach_client.call_async.return_value.add_done_callback.call_args.args[0]

    clock.t = 0.5
    callback(SimpleNamespace(result=lambda: SimpleNamespace(success=True, message='')))

    assert grasp.attached['right'] is None
    grasp.attach_client.call_async.assert_called_once()
    clock.t = 3.4  # 0.5 + 3.0 budget of the SECOND call has not elapsed yet
    grasp._check_link_watchdog()
    assert grasp.state['left'] == grasp.ATTACH


def test_a_failed_close_opens_the_receivers_fingers_before_backing_out():
    clock = _Clock()
    grasp = _backend(clock)
    cup = _candidate(held_by='right')
    grasp.context['left'] = cup
    grasp.state['left'] = grasp.CLOSE
    grasp._phase_start = {'left': 0.0, 'right': 0.0}
    grasp._logged_state = {'left': grasp.CLOSE, 'right': grasp.IDLE}
    grasp._phase_metrics = lambda *_: []
    grasp._insertion_axis = lambda _c: np.array([1.0, 0.0, 0.0])
    grasp._glog = MagicMock()

    grasp._initiate_retreat('left', 'test', cause='TEST')

    grasp.manager._command_gripper_fingers.assert_called_with('left', 'open')
    assert grasp.state['left'] == grasp.ABORT_RETREAT


def test_a_failed_approach_still_leaves_the_fingers_alone():
    clock = _Clock()
    grasp = _backend(clock)
    grasp.context['left'] = _candidate()
    grasp.state['left'] = grasp.FINAL_APPROACH
    grasp._phase_start = {'left': 0.0, 'right': 0.0}
    grasp._logged_state = {'left': grasp.FINAL_APPROACH, 'right': grasp.IDLE}
    grasp._phase_metrics = lambda *_: []
    grasp._insertion_axis = lambda _c: np.array([1.0, 0.0, 0.0])
    grasp._glog = MagicMock()

    grasp._initiate_retreat('left', 'test', cause='TEST')

    grasp.manager._command_gripper_fingers.assert_not_called()


def test_failed_re_attach_releases_the_giver_instead_of_parking_it_in_hold():
    clock = _Clock()
    grasp = _backend(clock)
    cup = _candidate(held_by='right')
    grasp.state['right'] = grasp.DETACH
    grasp.state['left'] = grasp.ATTACH
    grasp.context['left'] = cup
    grasp._phase_start = {'left': 0.0, 'right': 0.0}
    grasp._logged_state = {'left': grasp.ATTACH, 'right': grasp.DETACH}
    grasp._phase_metrics = lambda *_: []
    grasp._insertion_axis = lambda _c: np.array([1.0, 0.0, 0.0])
    grasp._glog = MagicMock()

    grasp._handover_reattach_giver('right', 'left', cup)
    callback = grasp.attach_client.call_async.return_value.add_done_callback.call_args.args[0]
    callback(SimpleNamespace(result=lambda: SimpleNamespace(success=False, message='no')))

    assert grasp.state['right'] == grasp.RELEASE_RETREAT
    assert grasp.attached['right'] is None
    grasp.manager._command_gripper_fingers.assert_any_call('right', 'open')
