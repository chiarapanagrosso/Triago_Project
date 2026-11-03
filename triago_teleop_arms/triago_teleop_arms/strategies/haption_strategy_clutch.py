"""
Haption Clutch Teleoperation Strategy - Velocity control with clutch engagement.

This strategy provides clutch-based teleoperation, where the operator can disengage
the clutch to reposition their hand without affecting the robot.
Equivalent to teleop_triago_clutch.py from haption_teleoperation package.
"""
from geometry_msgs.msg import Twist
from .haption_strategy_base import HaptionStrategyBase


class HaptionStrategyClutch(HaptionStrategyBase):
    """
    Clutch-based teleoperation using Haption Virtuose 6D device.

    Behavior:
    - Subscribes to virtuose/velocity (Twist messages from haption_interface)
    - Subscribes to virtuose/button (Bool messages for clutch engagement)
    - Integrates velocities only when clutch is NOT engaged
    - When clutch is engaged: robot freezes in place, user can reposition hand freely
    - Velocities already in Triago frame (server-side transformation)
    """

    def init_strategy(self, manager):
        """
        Initialize clutch teleoperation strategy.

        Args:
            manager: TargetManager reference
        """
        super().init_strategy(manager)

        # Clutch state
        self.clutch_engaged = False

        # Soft-start after clutch release: the physical handle is often still
        # moving from the reposition gesture at the exact instant the button
        # comes up, and that residual device velocity has no relationship to
        # intended robot motion. Applying it as a raw step input excites a
        # ring in W_sync's spring-damper (observed on hardware: sharp force/
        # velocity bursts immediately after clutch release, see
        # haption_force_manager/CONTEXT.md). Ramp v_cmd/w_cmd linearly from 0
        # to their real value over this duration instead of jumping straight
        # to whatever the device happens to read right then. Only the
        # RELEASE is ramped -- engagement still halts instantly (0.0 above),
        # since an immediate stop is the safe/expected clutch behavior and a
        # ramped stop would let the robot keep drifting after the button is
        # already pressed.
        self.release_ramp_duration_s = float(
            self._declare('haption.clutch.release_ramp_duration_s', 0.2))
        self._release_ramp_start = None

        self.manager.get_logger().info(
            "\n✓ HAPTION CLUTCH & REMAP ACTIVE\n"
            f"  Button {self.clutch_button}: Hold to Clutch (Freeze robot)\n"
            f"  Button {self.gripper_button}: Press to toggle gripper, "
            f"double-press to Switch Arm (Right <-> Left)\n"
        )

    # def button_callback(self, msg: Bool):
    #     """
    #     Callback for clutch button state.

    #     Args:
    #         msg: std_msgs.msg.Bool (True = clutch engaged, False = clutch released)
    #     """
    #     if msg.data != self.clutch_engaged:
    #         self.clutch_engaged = msg.data
    #         if self.clutch_engaged:
    #             self.manager.get_logger().info(
    #                 "🔒 CLUTCH ENGAGED - Robot frozen. Reposition your hand freely."
    #             )
    #         else:
    #             self.manager.get_logger().info(
    #                 "🔓 CLUTCH RELEASED - Teleoperation tracking resumed."
    #             )

    def velocity_callback(self, msg: Twist):
        """
        Callback for Haption velocity commands.

        Args:
            msg: geometry_msgs.msg.Twist
        """
        super().velocity_callback(msg)

        # Initialize reference position on first velocity message
        if not self.target_initialized:
            self.target_initialized = self.initialize_reference()

        if self.target_initialized:
            if not self.motion_is_enabled():
                self.manager.set_teleop_velocity(self.active_arm, 0.0, 0.0, 0.0)
            elif not self.clutch_engaged:
                ramp_scale = self._release_ramp_scale()
                # Pass actual velocities to let TargetManager integrate the movement
                self.manager.set_teleop_velocity(
                    self.active_arm,
                    self.v_cmd[0] * ramp_scale, self.v_cmd[1] * ramp_scale, self.v_cmd[2] * ramp_scale,
                    self.w_cmd[0] * ramp_scale, self.w_cmd[1] * ramp_scale, self.w_cmd[2] * ramp_scale
                )
            else:
                # Continuously enforce zero velocity while the clutch is held down
                self.manager.set_teleop_velocity(self.active_arm, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def on_button_pressed(self, button_index: int):
        if button_index == self.clutch_button:
            # --- CLUTCH ENGAGED ---
            self.clutch_engaged = True
            self.set_feedback_enabled(False)

            # Instantly halt the active arm
            self.manager.set_teleop_velocity(self.active_arm, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            self.manager.get_logger().info("🔒 CLUTCH ENGAGED - Robot frozen.")

    def on_deadman_inactive(self):
        self.manager.set_teleop_velocity(self.active_arm, 0.0, 0.0, 0.0)

    def on_button_released(self, button_index: int):
        if button_index == self.clutch_button:
            # --- CLUTCH RELEASED ---
            self.clutch_engaged = False
            self.set_feedback_enabled(True)
            # Start the soft-start ramp (see init_strategy) rather than
            # applying whatever velocity the device happens to report on
            # this exact tick.
            self._release_ramp_start = self.manager.get_clock().now()
            self.manager.get_logger().info("🔓 CLUTCH RELEASED - Tracking resumed.")

    def _release_ramp_scale(self):
        """Linear 0->1 ramp over release_ramp_duration_s since the last
        clutch release; 1.0 once the ramp has elapsed or none is active."""
        start_s = (None if self._release_ramp_start is None
                   else self._release_ramp_start.nanoseconds * 1e-9)
        # The ramp also restarts when an autonomous component (grasp module)
        # hands the arm back, so the velocity the handle reports at that
        # instant (it was parked/held) is not applied as a step.
        resumed_s = getattr(self.manager, 'teleop_resume_time', {}).get(self.active_arm)
        if resumed_s is not None and (start_s is None or resumed_s > start_s):
            start_s = resumed_s
        if start_s is None:
            return 1.0
        elapsed_s = self.manager.get_clock().now().nanoseconds * 1e-9 - start_s
        if elapsed_s >= self.release_ramp_duration_s:
            self._release_ramp_start = None
            return 1.0
        return max(0.0, elapsed_s / self.release_ramp_duration_s)

    def on_button_single_click(self, button_index: int):
        if button_index == self.gripper_button:
            if self.manager.motion_owner.get(self.active_arm) == 'grasp_module':
                self.manager.get_logger().warn(
                    f'[{self.active_arm.upper()} GRIPPER] Ignored: grasp_module '
                    'has authority of the arm.')
                return
            # Query the ACTUAL gripper state instead of a locally-cached toggle,
            # so a failed grasp attempt (fingers never closed) doesn't leave the
            # next button press sending 'open' for a gripper that's still open.
            is_closed = self.manager.is_gripper_closed(self.active_arm)
            action = 'open' if is_closed else 'close'
            self.gripper_closed[self.active_arm] = not is_closed
            self.manager.request_gripper(self.active_arm, action, source='haption_clutch')
            self.manager.get_logger().info(f"[{self.active_arm.upper()} GRIPPER] Commanded to: {action.upper()}")

    def on_button_double_click(self, button_index: int):
        if button_index == self.arm_switch_button:
            # Switch Arm Command
            # 1. Halt the current arm before abandoning control of it
            self.toggle_arm()

    def initialize_reference(self):
        """
        Initialize the reference position/orientation from TargetManager's current state.
        """
        if self.manager.is_initialized:
            if self.active_arm == 'right':
                self.ref_pos = self.manager.p_curr_right.copy()
                self.ref_rot = self.ref_rot.from_quat(self.manager.q_curr_right)
            elif self.active_arm == 'left':
                self.ref_pos = self.manager.p_curr_left.copy()
                self.ref_rot = self.ref_rot.from_quat(self.manager.q_curr_left)

            self.manager.get_logger().info(
                f"[HAPTION CLUTCH] Reference initialized at position: {self.ref_pos}"
            )
            return True
        else:
            self.manager.get_logger().warn(
                "[HAPTION CLUTCH] Waiting for TargetManager to provide initial robot pose..."
            )
            return False

