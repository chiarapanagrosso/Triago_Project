"""Shared Haption Virtuose device wiring and configurable frame conversion."""

import numpy as np
from geometry_msgs.msg import Pose, Twist
from scipy.spatial.transform import Rotation as R
from std_msgs.msg import Bool, Int8MultiArray, String

from .base_strategy import InputStrategy


class HaptionStrategyBase(InputStrategy):
    """Subscribe to a Haption interface and expose normalized device events."""

    def __init__(self):
        self.buttons = []
        self.previous_buttons = []
        # Last ACCEPTED (debounced) value per button index, and the timestamp
        # before which further transitions of that button are ignored as
        # noise. See button_debounce_s in init_strategy.
        self._stable_buttons = []
        self._debounce_until = {}
        self.click_timers = {}
        self.active_arm = 'right'
        self.v_cmd = np.zeros(3)
        self.w_cmd = np.zeros(3)
        self.gripper_closed = {'left': False, 'right': False}
        self.target_initialized = False
        self.ref_pos = np.zeros(3)
        self.ref_rot = R.identity()

    def _declare(self, name, default):
        self.manager.declare_parameter(name, default)
        return self.manager.param(name)

    def init_strategy(self, manager):
        self.manager = manager
        velocity_topic = self._declare('haption.velocity_topic', 'virtuose/velocity')
        pose_topic = self._declare('haption.pose_topic', 'virtuose/pose')
        buttons_topic = self._declare('haption.buttons_topic', 'virtuose/buttons')
        feedback_enabled_topic = self._declare('haption.feedback_enabled_topic', 'virtuose/feedback_enabled')
        joystick_mode_topic = self._declare('haption.joystick_mode_topic', 'virtuose/joystick_mode_active')
        deadman_topic = self._declare('haption.deadman_topic', 'virtuose/deadman')
        self.require_deadman = bool(self._declare('haption.require_deadman', True))
        self.deadman_timeout_s = float(self._declare('haption.deadman_timeout_s', 0.2))
        self.deadman_pressed = False
        self.deadman_received = False
        self.deadman_stamp = None
        active_arm_topic = self._declare('haption.active_arm_topic', 'virtuose/active_arm')
        self.double_click_timeout = float(self._declare('haption.double_click_timeout_s', 0.3))
        # Refractory window after each ACCEPTED press/release: any further
        # transition of the same button within this window is treated as
        # contact bounce / message noise, not a real click. Must stay well
        # below double_click_timeout so genuine double-clicks are unaffected
        # -- this only filters transitions far faster than a human can
        # physically repeat, which is exactly what causes gripper-toggle vs
        # arm-switch to be misread on a shared button.
        self.button_debounce_s = float(self._declare('haption.button_debounce_s', 0.03))
        self.active_arm = self._declare('haption.initial_active_arm', 'right')
        self.linear_scale = float(self._declare('haption.linear_scale', 1.0))
        self.angular_scale = float(self._declare('haption.angular_scale', 1.0))
        matrix = np.asarray(self._declare('haption.master_to_robot_rotation', [-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0]), dtype=float)
        if matrix.size != 9:
            raise ValueError('haption.master_to_robot_rotation must contain 9 values.')
        self.rotation = matrix.reshape(3, 3)
        self.max_linear_speed = float(self._declare('haption.max_linear_speed_mps', 0.0))
        self.max_angular_speed = float(self._declare('haption.max_angular_speed_radps', 0.0))
        self.clutch_button = int(self._declare('haption.buttons.clutch', 1))
        self.gripper_button = int(self._declare('haption.buttons.gripper', 0))
        self.arm_switch_button = int(self._declare('haption.buttons.arm_switch', 0))
        self.sub_velocity = manager.create_subscription(Twist, velocity_topic, self.velocity_callback, 10)
        self.sub_pose = manager.create_subscription(Pose, pose_topic, self.pose_callback, 10)
        self.sub_buttons = manager.create_subscription(Int8MultiArray, buttons_topic, self._button_callback, 10)
        self.sub_deadman = manager.create_subscription(Bool, deadman_topic, self._deadman_callback, 10)
        self.deadman_watchdog = manager.create_timer(0.05, self._deadman_watchdog_callback)
        self.pub_active_arm = manager.create_publisher(String, active_arm_topic, 10)
        # Keep the Virtuose-specific topic above for force-manager and legacy
        # consumers, while exposing the same selection on the generic contract.
        self.manager.set_active_arm(self.active_arm, source='haption')
        self.pub_feedback_enabled = manager.create_publisher(Bool, feedback_enabled_topic, 10)
        self.pub_joystick_mode = manager.create_publisher(Bool, joystick_mode_topic, 10)
        self.feedback_enabled = True
        self.joystick_mode_active = False
        self.feedback_state_timer = manager.create_timer(0.1, self._publish_feedback_state)
        self._publish_feedback_state()
        manager.get_logger().info(f'Haption device ready on {velocity_topic}; active arm: {self.active_arm}.')

    def _deadman_callback(self, msg):
        was_pressed = self.deadman_pressed
        self.deadman_pressed = bool(msg.data)
        self.deadman_received = True
        self.deadman_stamp = self.manager.get_clock().now()
        if self.deadman_pressed and not was_pressed:
            self.on_deadman_active()
        elif not self.deadman_pressed and was_pressed:
            self.on_deadman_inactive()

    def set_feedback_enabled(self, enabled):
        self.feedback_enabled = bool(enabled)
        self._publish_feedback_state()

    def set_joystick_mode_active(self, active):
        self.joystick_mode_active = bool(active)
        self._publish_feedback_state()

    def _publish_feedback_state(self):
        self.pub_feedback_enabled.publish(Bool(data=self.feedback_enabled))
        self.pub_joystick_mode.publish(Bool(data=self.joystick_mode_active))

    def _deadman_watchdog_callback(self):
        if self.require_deadman and not self.motion_is_enabled():
            self.on_deadman_inactive()

    def motion_is_enabled(self):
        """Return true only while a fresh physical deadman signal is pressed."""
        if not self.require_deadman:
            return True
        if not self.deadman_received or self.deadman_stamp is None:
            return False
        age = (self.manager.get_clock().now() - self.deadman_stamp).nanoseconds * 1e-9
        return self.deadman_pressed and age <= self.deadman_timeout_s

    def on_deadman_inactive(self):
        """Hook for strategies that use the physical deadman signal."""

    def on_deadman_active(self):
        """Hook for strategies that resume control after a deadman press."""

    @staticmethod
    def _limit(vector, maximum):
        magnitude = np.linalg.norm(vector)
        return vector * maximum / magnitude if maximum > 0.0 and magnitude > maximum else vector

    def velocity_callback(self, msg):
        master_linear = np.array([msg.linear.x, msg.linear.y, msg.linear.z]) * self.linear_scale
        master_angular = np.array([msg.angular.x, msg.angular.y, msg.angular.z]) * self.angular_scale
        self.v_cmd = self._limit(self.rotation @ master_linear, self.max_linear_speed)
        self.w_cmd = self._limit(self.rotation @ master_angular, self.max_angular_speed)

    def pose_callback(self, msg):
        del msg

    def _button_callback(self, msg):
        if not self.buttons:
            self.buttons = list(msg.data)
            self.previous_buttons = list(msg.data)
            self._stable_buttons = list(msg.data)
            self._publish_active_arm()
            return
        self.previous_buttons, self.buttons = self.buttons, list(msg.data)
        now_s = self.manager.get_clock().now().nanoseconds * 1e-9
        for index, value in enumerate(self.buttons):
            stable = self._stable_buttons[index] if index < len(self._stable_buttons) else 0
            if value == stable:
                continue
            if now_s < self._debounce_until.get(index, 0.0):
                # Contact bounce / message noise: a transition faster than a
                # human can physically repeat a click. Ignore it -- do not
                # fire a press/release event and do not advance the stable
                # state, so the debounce window is judged against the last
                # REAL transition, not this spurious one.
                continue
            while len(self._stable_buttons) <= index:
                self._stable_buttons.append(0)
            self._stable_buttons[index] = value
            self._debounce_until[index] = now_s + self.button_debounce_s
            if value:
                self.on_button_pressed(index)
                if index in self.click_timers:
                    self.manager.destroy_timer(self.click_timers.pop(index))
                    self.on_button_double_click(index)
                    self._publish_active_arm()
                else:
                    self.click_timers[index] = self.manager.create_timer(
                        self.double_click_timeout, lambda button=index: self._single_click_timeout(button))
            else:
                self.on_button_released(index)

    def _single_click_timeout(self, index):
        if index in self.click_timers:
            self.manager.destroy_timer(self.click_timers.pop(index))
        self.on_button_single_click(index)

    def toggle_arm(self):
        if self.manager.motion_owner.get(self.active_arm) == 'grasp_module':
            self.manager.get_logger().warn(
                f'[HAPTION] Ignoring arm-switch: grasp_module has authority of {self.active_arm}.')
            return
        self.manager.set_teleop_velocity(self.active_arm, 0.0, 0.0, 0.0)
        self.active_arm = 'left' if self.active_arm == 'right' else 'right'
        self._publish_active_arm()
        self.manager.get_logger().info(f'Haption now controls the {self.active_arm} arm.')

    def _publish_active_arm(self):
        """Publish both the legacy Haption and generic arm contracts."""
        self.pub_active_arm.publish(String(data=self.active_arm))
        self.manager.set_active_arm(self.active_arm, source='haption')

    def on_button_pressed(self, index):
        del index

    def on_button_released(self, index):
        del index

    def on_button_single_click(self, index):
        del index

    def on_button_double_click(self, index):
        del index
