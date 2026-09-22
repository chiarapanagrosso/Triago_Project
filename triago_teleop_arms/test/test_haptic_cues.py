"""Tests for the Haption ownership/cue bridge and the grasp-ready cues."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from triago_teleop_arms.grasp_module_manager import GraspModuleManager
from triago_teleop_arms.haptic_cues import HapticCueBridge


def _bridge(active_arm='right'):
    manager = MagicMock()
    manager.param.side_effect = {
        'haption.cues.enabled': True,
        'haption.autonomous_topic': 'own',
        'haption.cue_topic': 'cue',
    }.__getitem__
    manager.active_arm = active_arm
    manager.motion_owner = {'left': 'teleop', 'right': 'teleop'}
    published = {'own': [], 'cue': []}
    pubs = {'own': MagicMock(), 'cue': MagicMock()}
    pubs['own'].publish.side_effect = lambda m: published['own'].append(m.data)
    pubs['cue'].publish.side_effect = lambda m: published['cue'].append(m.data)
    manager.create_publisher.side_effect = lambda _type, topic, _depth: pubs[topic]
    return HapticCueBridge(manager), manager, published


def test_ownership_follows_the_active_arm_only():
    bridge, manager, published = _bridge('right')

    manager.motion_owner['left'] = 'grasp_module'  # other arm: irrelevant
    bridge.tick(0.0)
    assert published['own'] == [False]

    manager.motion_owner['right'] = 'grasp_module'
    bridge.tick(0.01)
    assert published['own'] == [False, True]

    manager.motion_owner['right'] = 'teleop'
    bridge.tick(0.02)
    assert published['own'] == [False, True, False]


def test_ownership_is_republished_as_a_heartbeat_but_not_every_tick():
    bridge, manager, published = _bridge()
    manager.motion_owner['right'] = 'grasp_module'
    for step in range(30):
        bridge.tick(step * 0.01)
    # 0.3 s of ticks: on change, then roughly every 0.1 s.
    assert 3 <= len(published['own']) <= 4
    assert all(published['own'])


def test_cues_are_only_sent_for_the_active_arm():
    bridge, _manager, published = _bridge('right')
    bridge.cue('left', 'ready')
    bridge.cue('right', 'ready')
    bridge.cue('right', 'lost')
    assert published['cue'] == ['ready', 'lost']


def _grasp(bridge_manager):
    grasp = GraspModuleManager.__new__(GraspModuleManager)
    grasp.manager = bridge_manager
    grasp.continuous_feasible = {'left': False, 'right': False}
    grasp.log_period = 0.5
    grasp._last_ready_log = {'left': -1e9, 'right': -1e9}
    grasp._ready_summary = {'left': '', 'right': ''}
    grasp.grasp_position_threshold_enter = grasp.grasp_position_threshold_stay = 0.04
    grasp.grasp_orientation_threshold_enter = grasp.grasp_orientation_threshold_stay = 0.15
    return grasp


def test_grasp_ready_gained_and_lost_send_cues():
    bridge, manager, published = _bridge('right')
    manager.now_seconds.return_value = 0.0
    grasp = _grasp(manager)
    manager.haptic_cues = bridge
    result = {'object_id': 'cup', 'position_error': 0.01, 'orientation_error': 0.01,
              'object_position': np.zeros(3)}
    ee = np.zeros(3)
    q = np.array([0.0, 0.0, 0.0, 1.0])

    grasp.continuous_feasible['right'] = True  # ready reached
    grasp._note_readiness('right', False, result, None, ee, q)
    grasp.continuous_feasible['right'] = False  # left the threshold, button not pressed
    grasp._note_readiness('right', True, result, None, ee, q)
    grasp._note_readiness('right', False, result, None, ee, q)  # still not ready: no cue

    assert published['cue'] == ['ready', 'lost']


def test_leaving_every_object_while_ready_is_a_lost_cue():
    bridge, manager, published = _bridge('right')
    manager.now_seconds.return_value = 0.0
    grasp = _grasp(manager)
    manager.haptic_cues = bridge
    grasp._note_readiness('right', True, None, None, np.zeros(3), np.array([0, 0, 0, 1.0]))
    assert published['cue'] == ['lost']


def test_grasp_module_without_a_cue_bridge_is_silent():
    manager = SimpleNamespace(get_logger=lambda: MagicMock(), active_arm='right',
                              now_seconds=lambda: 0.0)
    grasp = _grasp(manager)
    grasp._haptic_cue('right', 'ready')  # must not raise
