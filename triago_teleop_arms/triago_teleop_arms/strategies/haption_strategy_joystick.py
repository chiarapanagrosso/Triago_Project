"""
Haption Joystick Teleoperation Strategy - Absolute Rate Control with Haptic Spring.

Upon initialization, this strategy immediately commands a restoring force 
to pull and hold the Virtuose device at its absolute neutral center [0, 0, 0].
Displacements from this fixed center generate proportional velocity commands 
for the TRIAGo arm.
"""

import numpy as np
from scipy.spatial.transform import Rotation as R
from geometry_msgs.msg import Twist, Pose, Wrench
from .haption_strategy_base import HaptionStrategyBase


class HaptionStrategyJoystick(HaptionStrategyBase):
    """
    Joystick (Rate-Control) teleoperation with absolute active force feedback.
    
    Behavior:
    - Defines an absolute neutral frame (origin) upon startup.
    - Immediately applies a restoring Wrench to hold the device at the origin.
    - Generates robot velocity commands based on operator displacement.
    """
    
    def init_strategy(self, manager):
        """
        Initialize joystick teleoperation strategy and force publisher.
        
        Args:
            manager: TargetManager reference (must be a ROS2 Node)
        """
        super().init_strategy(manager)
        
        self.spring_engaged = True
        self.has_received_pose = False
        self.last_homing_status_time = 0.0
        self.homing_announced = False
        # Homing is device initialization only: do not command the QP yet.
        self.manager.set_target_publishing(False)
        self.set_joystick_mode_active(True)

        # --- Homing State Parameters ---
        self.is_homed = False
        self.homing_tol_pos = float(self._declare('haption.joystick.homing_position_tolerance_m', 0.02))
        self.homing_tol_ang = float(self._declare('haption.joystick.homing_orientation_tolerance_rad', 0.08))
        self.require_homing_orientation = bool(
            self._declare('haption.joystick.require_homing_orientation', False))
        
        # Teleoperation Kinematic Gains (Displacement -> Velocity)
        self.deadband_linear = float(self._declare('haption.joystick.linear_deadband_m', 0.02))
        self.deadband_angular = float(self._declare('haption.joystick.angular_deadband_rad', 0.15))
        self.gain_vel_linear = float(self._declare('haption.joystick.linear_gain', 2.5))
        self.gain_vel_angular = float(self._declare('haption.joystick.angular_gain', 1.5))
        
        # Haptic Spring Stiffness Parameters (Displacement -> Force)
        self.stiffness_linear = float(self._declare('haption.joystick.linear_stiffness_n_per_m', 30.0))
        self.stiffness_angular = float(self._declare('haption.joystick.angular_stiffness_nm_per_rad', 0.8))

        # Haptic Damping Parameters (Velocity -> Opposing Force)
        self.damping_linear = float(self._declare('haption.joystick.linear_damping_ns_per_m', 3.0))
        self.damping_angular = float(self._declare('haption.joystick.angular_damping_nms_per_rad', 0.012))
        self.max_force = float(self._declare('haption.joystick.max_force_n', 0.0))
        self.max_torque = float(self._declare('haption.joystick.max_torque_nm', 0.0))
        
        # Haption Velocity state variables
        self.current_lin_vel = np.zeros(3)
        self.current_ang_vel = np.zeros(3)
        
        # Define the absolute neutral center of the Virtuose workspace
        self.neutral_pos = np.asarray(self._declare('haption.joystick.neutral_position_m', [0.5, -0.03, -0.03]), dtype=float)
        self.neutral_rot = R.from_quat(self._declare('haption.joystick.neutral_orientation_xyzw', [0.0, 0.7071068, 0.0, 0.7071068]))

        # --- Cached pose: seeded to neutral so the first homing force is well-defined
        #     even before the first pose message arrives.
        self._cached_pos = self.neutral_pos.copy()
        self._cached_rot = self.neutral_rot
        
        # ROS 2 Publisher for Force Feedback
        self.force_pub = self.manager.create_publisher(
            Wrench, 
            self._declare('haption.joystick.force_topic', 'virtuose/joystick_force_cmd'),
            10
        )

        # --- Homing timer: starts immediately at 50 Hz.
        #     Publishes the restoring spring force until is_homed flips to True,
        #     then cancels itself so pose_callback owns the force loop.
        self._homing_timer = self.manager.create_timer(1.0 / float(self._declare('haption.joystick.homing_rate_hz', 50.0)), self._homing_loop)
        
        self.manager.get_logger().info(
            "\n🕹️ HAPTION ABSOLUTE JOYSTICK ACTIVE\n"
            "  Behavior: Device is being pulled to its neutral position.\n"
            "  Teleoperation will start once homing is complete.\n"
            f"  Button {self.clutch_button}: Stop/Resume force feedback (Emergency Release)\n"
        )

    # ------------------------------------------------------------------
    # HOMING LOOP (timer-driven, 50 Hz)
    # ------------------------------------------------------------------

    def _homing_loop(self):
        """
        Timer callback active only during the homing phase.
        Publishes the restoring spring-damper wrench based on the latest cached
        pose, checks the homing condition, and cancels itself once is_homed is True.
        """
        if self.is_homed:
            return

        # The Virtuose cannot apply haptic force until its physical deadman is
        # held. Do not claim to home, or publish QP targets, before then.
        if not self.motion_is_enabled():
            self.manager.set_target_publishing(False)
            self._publish_zero_wrench()
            return

        # The cached neutral state is only a safe placeholder, not a measurement.
        if not self.has_received_pose:
            self._publish_zero_wrench()
            return

        if not self.spring_engaged:
            self._publish_zero_wrench()
            return

        delta_p = self._cached_pos - self.neutral_pos
        dist_p  = np.linalg.norm(delta_p)

        delta_R = self._cached_rot * self.neutral_rot.inv()
        rot_vec = delta_R.as_rotvec()
        angle   = np.linalg.norm(rot_vec)

        # Spring-damper restoring force
        f_cmd   = (-self.stiffness_linear * delta_p) - (self.damping_linear * self.current_lin_vel)
        tau_cmd = np.zeros(3)
        if angle > 1e-4:
            axis    = rot_vec / angle
            tau_cmd = -self.stiffness_angular * angle * axis
        tau_cmd -= self.damping_angular * self.current_ang_vel

        self._publish_wrench(f_cmd, tau_cmd)

        # Enforce zero velocity while homing
        self.manager.set_teleop_velocity(self.active_arm, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        # Check tolerance
        orientation_ready = not self.require_homing_orientation or angle < self.homing_tol_ang
        if dist_p < self.homing_tol_pos and orientation_ready:
            self.is_homed = True
            self.manager.set_target_publishing(True)
            if not self.homing_announced:
                self.homing_announced = True
                self.manager.get_logger().info('Device homed. Joystick teleoperation active.')
        else:
            now = self.manager.get_clock().now().nanoseconds * 1e-9
            if now - self.last_homing_status_time >= 1.0:
                self.last_homing_status_time = now
                self.manager.get_logger().info(
                    f'Homing: position error={dist_p:.3f} m, orientation error={angle:.3f} rad.')

    # ------------------------------------------------------------------
    # BUTTON HANDLERS
    # ------------------------------------------------------------------

    def on_button_pressed(self, button_index: int):
        """Handle Virtuose button events."""
        if button_index == self.clutch_button:
            self.spring_engaged = False
            # Repositioning the handle must never move the robot reference.
            # Require a fresh neutral check when the centering spring returns.
            self.is_homed = False
            self.homing_announced = False
            self.manager.set_target_publishing(False)
            self.manager.get_logger().info('Haptic spring temporarily released.')
            if not self.spring_engaged:
                self.manager.set_teleop_velocity(self.active_arm, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                self._publish_zero_wrench()

    def on_deadman_inactive(self):
        """Suppress targets and require a fresh deadman-held homing cycle."""
        self.manager.set_teleop_velocity(self.active_arm, 0.0, 0.0, 0.0)
        self.manager.set_target_publishing(False)
        self.is_homed = False
        self.homing_announced = False

    def on_deadman_active(self):
        # _homing_loop resumes spring-centering and enables targets only after
        # the handle reaches neutral again.
        self.manager.set_target_publishing(False)

    def on_button_released(self, button_index: int):
        """Triggered precisely once when a physical button is let go."""
        if button_index == self.clutch_button:
            self.spring_engaged = True
            self.manager.get_logger().info('Haptic spring re-engaged; waiting for neutral before resuming targets.')

    def on_button_single_click(self, button_index: int):
        if button_index == self.gripper_button:
            # Query the ACTUAL gripper state instead of a locally-cached toggle,
            # so a failed grasp attempt (fingers never closed) doesn't leave the
            # next button press sending 'open' for a gripper that's still open.
            is_closed = self.manager.is_gripper_closed(self.active_arm)
            action = 'open' if is_closed else 'close'
            self.gripper_closed[self.active_arm] = not is_closed
            self.manager.request_gripper(self.active_arm, action, source='haption_joystick')
            self.manager.get_logger().info(f"[{self.active_arm.upper()} GRIPPER] Commanded to: {action.upper()}")

    def on_button_double_click(self, button_index: int):
        if button_index == self.arm_switch_button:
            self.toggle_arm()

    # ------------------------------------------------------------------
    # HELPERS
    # ------------------------------------------------------------------

    def _publish_zero_wrench(self):
        """Helper to immediately stop force feedback."""
        self.force_pub.publish(Wrench())

    @staticmethod
    def _limit(vector, maximum):
        magnitude = np.linalg.norm(vector)
        return vector * maximum / magnitude if maximum > 0.0 and magnitude > maximum else vector

    def _publish_wrench(self, force, torque):
        wrench = Wrench()
        wrench.force.x, wrench.force.y, wrench.force.z = self._limit(force, self.max_force)
        wrench.torque.x, wrench.torque.y, wrench.torque.z = self._limit(torque, self.max_torque)
        self.force_pub.publish(wrench)

    # ------------------------------------------------------------------
    # CALLBACKS
    # ------------------------------------------------------------------

    def pose_callback(self, msg: Pose):
        """
        Always caches the latest pose.
        Once homing is complete, computes the spring-damper force and the
        velocity command and forwards them to the robot.
        """
        super().pose_callback(msg)

        # Always refresh the cached pose so _homing_loop has fresh data
        self._cached_pos = np.array([msg.position.x, msg.position.y, msg.position.z])
        self._cached_rot = R.from_quat([
            msg.orientation.x, msg.orientation.y,
            msg.orientation.z, msg.orientation.w
        ])
        self.has_received_pose = True

        if not self.target_initialized:
            self.target_initialized = self.initialize_reference()

        # While homing or spring disengaged: the timer / button handler takes care
        # of force and zero-velocity; nothing left to do here.
        if not self.is_homed or not self.spring_engaged:
            return

        # --- KINEMATIC DISPLACEMENT ---
        delta_p = self._cached_pos - self.neutral_pos
        dist_p  = np.linalg.norm(delta_p)

        delta_R = self._cached_rot * self.neutral_rot.inv()
        rot_vec = delta_R.as_rotvec()
        angle   = np.linalg.norm(rot_vec)

        # --- HAPTIC FORCE (spring-damper, master frame) ---
        f_cmd   = (-self.stiffness_linear * delta_p) - (self.damping_linear * self.current_lin_vel)
        tau_cmd = np.zeros(3)
        if angle > 1e-4:
            axis    = rot_vec / angle
            tau_cmd = -self.stiffness_angular * angle * axis
        tau_cmd -= self.damping_angular * self.current_ang_vel

        self._publish_wrench(f_cmd, tau_cmd)

        # Released-handle motion is only the spring returning home, never a QP target.
        if not self.motion_is_enabled():
            return

        # --- ROBOT VELOCITY COMMAND (master frame) ---
        v_cmd_master = np.zeros(3)
        if dist_p > self.deadband_linear:
            v_cmd_master = self.gain_vel_linear * (delta_p - self.deadband_linear * (delta_p / dist_p))

        w_cmd_master = np.zeros(3)
        if angle > self.deadband_angular:
            axis         = rot_vec / angle
            w_cmd_master = self.gain_vel_angular * (angle - self.deadband_angular) * axis

        # --- FRAME TRANSFORMATION (Master -> TIAGo) ---
        # 180-degree Z-axis rotation: X_t = -X_m | Y_t = -Y_m | Z_t = Z_m
        v_cmd_tiago = self._limit(self.rotation @ v_cmd_master, self.max_linear_speed)
        w_cmd_tiago = self._limit(self.rotation @ w_cmd_master, self.max_angular_speed)

        self.manager.set_teleop_velocity(
            self.active_arm,
            v_cmd_tiago[0], v_cmd_tiago[1], v_cmd_tiago[2],
            w_cmd_tiago[0], w_cmd_tiago[1], w_cmd_tiago[2]
        )

    def velocity_callback(self, msg: Twist):
        self.current_lin_vel = np.array([msg.linear.x, msg.linear.y, msg.linear.z])
        self.current_ang_vel = np.array([msg.angular.x, msg.angular.y, msg.angular.z])

    def initialize_reference(self):
        """
        Initialize the reference position/orientation from TargetManager's current state.
        """
        if self.manager.is_initialized:
            if self.active_arm == 'right':
                self.ref_pos = self.manager.p_curr_right.copy()
                self.ref_rot = self.ref_rot.from_quat(self.manager.q_curr_right.copy())
            elif self.active_arm == 'left':
                self.ref_pos = self.manager.p_curr_left.copy()
                self.ref_rot = self.ref_rot.from_quat(self.manager.q_curr_left.copy())
            self.manager.get_logger().info(
                f"[HAPTION JOYSTICK] Reference initialized at position: {self.ref_pos}"
            )
            return True
        else:
            self.manager.get_logger().warn(
                "[HAPTION JOYSTICK] Waiting for TargetManager to provide initial robot pose..."
            )
            return False
