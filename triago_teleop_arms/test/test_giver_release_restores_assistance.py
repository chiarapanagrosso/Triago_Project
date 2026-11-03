"""A giver release before the handover starts hands the assistance back to the giver."""
import pytest
from triago_cbf_msgs.msg import GraspStateUpdate

from triago_teleop_arms.handover_task_coordinator import HandoverTaskCoordinator


def _coordinator(state, left_skill_active=False):
    node = HandoverTaskCoordinator.__new__(HandoverTaskCoordinator)
    node.giver_arm = 'right'
    node.state = state
    node._left_skill_active = left_skill_active
    node.published = []
    node._publish_assistance_arm = node.published.append
    node._abort = lambda reason: node.published.append('abort')
    return node


def _released():
    msg = GraspStateUpdate()
    msg.arm = 'right'
    msg.grasp_phase = GraspStateUpdate.RELEASED
    return msg


@pytest.mark.parametrize('state', [
    HandoverTaskCoordinator.RIGHT_GRASP_TRANSACTION,
    HandoverTaskCoordinator.WAIT_RIGHT_LIFT_COMPLETE,
    HandoverTaskCoordinator.LEFT_HANDOVER_ARMED,
])
def test_release_before_handover_restores_giver_assistance(state):
    node = _coordinator(state)
    node._on_giver_event(_released())
    assert node.published == ['right']
    assert node.state == HandoverTaskCoordinator.RESET


def test_release_with_left_skill_active_still_aborts():
    node = _coordinator(HandoverTaskCoordinator.LEFT_HANDOVER_ASSISTED, left_skill_active=True)
    node._on_giver_event(_released())
    assert node.published == ['abort']
