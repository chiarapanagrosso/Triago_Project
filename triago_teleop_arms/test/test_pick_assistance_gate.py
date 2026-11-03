"""The assistance covers only the approach to the pick."""
from unittest.mock import MagicMock

from triago_cbf_msgs.msg import GraspStateUpdate
from triago_teleop_arms.pick_assistance_gate import PickAssistanceGate


def _gate(arm='left'):
    gate = PickAssistanceGate.__new__(PickAssistanceGate)
    gate.assisted_arm = arm
    gate._object_was_held = False
    gate._current = None
    gate._pub = MagicMock()
    gate.get_logger = MagicMock()
    return gate


def _send(gate, arm, phase):
    msg = GraspStateUpdate()
    msg.arm = arm
    msg.grasp_phase = phase
    gate._grasp_state_callback(msg)


def _values(gate):
    return [call.args[0].data for call in gate._pub.publish.call_args_list]


def test_assistance_stops_when_the_grasp_module_takes_the_arm():
    gate = _gate()
    gate._publish('left')
    _send(gate, 'left', GraspStateUpdate.APPROACHING)
    assert _values(gate) == ['left', 'none']


def test_an_abandoned_grasp_gives_the_assistance_back():
    gate = _gate()
    gate._publish('left')
    _send(gate, 'left', GraspStateUpdate.APPROACHING)
    _send(gate, 'left', GraspStateUpdate.RELEASED)          # retreated, nothing was attached
    assert _values(gate) == ['left', 'none', 'left']


def test_once_the_object_was_held_it_stays_unassisted():
    gate = _gate()
    gate._publish('left')
    _send(gate, 'left', GraspStateUpdate.APPROACHING)
    _send(gate, 'left', GraspStateUpdate.ATTACHED)
    _send(gate, 'left', GraspStateUpdate.HOLDING)
    _send(gate, 'left', GraspStateUpdate.RELEASED)          # handed over / placed
    _send(gate, 'left', GraspStateUpdate.IDLE)
    assert _values(gate) == ['left', 'none']


def test_the_other_arm_is_ignored():
    gate = _gate()
    gate._publish('left')
    _send(gate, 'right', GraspStateUpdate.ATTACHED)
    _send(gate, 'right', GraspStateUpdate.APPROACHING)
    assert _values(gate) == ['left']
