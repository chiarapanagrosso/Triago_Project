"""The reference marker stays on screen when the arm is not arbitrated."""
from types import SimpleNamespace
from unittest.mock import MagicMock

from builtin_interfaces.msg import Time
from visualization_msgs.msg import Marker

from shared_autonomy_arbitrator.arbitrator_node import SharedAutonomyArbitrator


class _Node(SharedAutonomyArbitrator):
    def __init__(self, active_arm):
        self.active_arm = active_arm
        self._marker_decim = 1
        self.rviz_gripper_alpha = 0.9
        self.pub_markers = {'right': MagicMock(), 'left': MagicMock()}
        self.pub_blended = {'right': MagicMock(), 'left': MagicMock()}
        self.gating_debug_enabled = False
        self.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=Time))


def _ctx(arm='right'):
    pose = SimpleNamespace(
        position=SimpleNamespace(x=0.4, y=-0.2, z=0.9),
        orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0))
    return SimpleNamespace(arm=arm, human_target=SimpleNamespace(pose=pose),
                           marker_tick=0, marker_shown=False)


def _published(node, arm):
    return node.pub_markers[arm].publish.call_args[0][0].markers


def test_operated_arm_gets_a_fixed_green_gripper_at_the_target():
    node, ctx = _Node('right'), _ctx()
    node._publish_pass_through_marker(ctx)
    markers = _published(node, 'right')
    grippers = [m for m in markers if m.action == Marker.ADD]
    assert len(grippers) == 3
    assert all((m.color.r, m.color.g, m.color.b) == (0.0, 1.0, 0.0) for m in grippers)
    assert any(m.id == 20 and m.action == Marker.DELETE for m in markers)
    assert ctx.marker_shown


def test_other_arm_marker_is_cleared_once():
    node, ctx = _Node('left'), _ctx('right')
    node._publish_pass_through_marker(ctx)
    node.pub_markers['right'].publish.assert_not_called()
    ctx.marker_shown = True
    node._publish_pass_through_marker(ctx)
    assert _published(node, 'right')[0].action == Marker.DELETEALL
    node._publish_pass_through_marker(ctx)
    assert node.pub_markers['right'].publish.call_count == 1


def test_pass_through_publishes_marker_with_the_target():
    node, ctx = _Node('right'), _ctx()
    node._publish_pass_through(ctx)
    node.pub_blended['right'].publish.assert_called_once_with(ctx.human_target)
    node.pub_markers['right'].publish.assert_called_once()
