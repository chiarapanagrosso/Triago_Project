"""Contracts for device-independent operator arm selection."""

from types import SimpleNamespace

from triago_teleop_arms.strategies.haption_strategy_base import (
    HaptionStrategyBase,
)
from triago_teleop_arms.strategies.joypad_strategy import JoypadStrategy


class _Publisher:
    def __init__(self):
        self.messages = []

    def publish(self, msg):
        self.messages.append(msg.data)


class _Manager:
    mode_left = 'TELEOP'
    mode_right = 'TELEOP'

    def __init__(self):
        self.active_arm_updates = []
        self.velocity_updates = []

    def set_active_arm(self, arm, *, source):
        self.active_arm_updates.append((arm, source))

    def set_teleop_velocity(self, arm, *velocity):
        self.velocity_updates.append((arm, velocity))

    def request_gripper(self, arm, action, *, source):
        del arm, action, source


def _joypad_strategy(manager):
    strategy = JoypadStrategy()
    strategy.manager = manager
    strategy.max_vel = 0.2
    strategy.deadzone = 0.05
    strategy.axes = [1, 0, 4]
    strategy.left_enable_button = 4
    strategy.right_enable_button = 5
    strategy.left_rotation_axis = 2
    strategy.right_rotation_axis = 5
    strategy.open_button = 0
    strategy.close_button = 2
    return strategy


def _joy(left=False, right=False):
    buttons = [0] * 6
    buttons[4] = int(left)
    buttons[5] = int(right)
    return SimpleNamespace(axes=[0.0] * 6, buttons=buttons)


def test_joypad_single_arm_enable_updates_generic_selection():
    manager = _Manager()
    strategy = _joypad_strategy(manager)

    strategy.joy_cb(_joy(left=True))
    strategy.joy_cb(_joy(right=True))

    assert manager.active_arm_updates == [
        ('left', 'joypad'),
        ('right', 'joypad'),
    ]


def test_joypad_dual_arm_enable_preserves_previous_selection():
    manager = _Manager()
    strategy = _joypad_strategy(manager)

    strategy.joy_cb(_joy(left=True, right=True))

    assert manager.active_arm_updates == []
    assert {arm for arm, _ in manager.velocity_updates} == {'left', 'right'}


def test_haption_publishes_generic_and_legacy_selection_together():
    manager = _Manager()
    legacy_publisher = _Publisher()
    strategy = HaptionStrategyBase()
    strategy.manager = manager
    strategy.pub_active_arm = legacy_publisher
    strategy.active_arm = 'left'

    strategy._publish_active_arm()

    assert legacy_publisher.messages == ['left']
    assert manager.active_arm_updates == [('left', 'haption')]
