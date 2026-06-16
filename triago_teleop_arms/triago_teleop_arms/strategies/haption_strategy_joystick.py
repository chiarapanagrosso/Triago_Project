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

        # --- Homing State Parameters ---
        self.is_homed = False
        self.homing_tol_pos = 0.02  # 2 cm tolerance to engage
        self.homing_tol_ang = 0.08  # ~4.5 degrees tolerance to engage
        
        # Teleoperation Kinematic Gains (Displacement -> Velocity)
        self.deadband_linear  = 0.02   # meters
        self.deadband_angular = 0.15   # radians
        self.gain_vel_linear  = 2.5
        self.gain_vel_angular = 1.5
        
        # Haptic Spring Stiffness Parameters (Displacement -> Force)
        self.stiffness_linear  = 30.0  # N/m
        self.stiffness_angular = 0.8   # Nm/rad

        # Haptic Damping Parameters (Velocity -> Opposing Force)
        self.damping_linear  = 3.0    # N*s/m
        self.damping_angular = 0.012  # Nm*s/rad
        
        # Haption Velocity state variables
        self.current_lin_vel = np.zeros(3)
        self.current_ang_vel = np.zeros(3)
        
        # Define the absolute neutral center of the Virtuose workspace
        self.neutral_pos = np.array([0.5, -0.03, -0.03])
        self.neutral_rot = R.from_euler('y', 90.0, degrees=True)

        # --- Cached pose: seeded to neutral so the first homing force is well-defined
        #     even before the first pose message arrives.
        self._cached_pos = self.neutral_pos.copy()
        self._cached_rot = R.from_euler('y', 90.0, degrees=True)
        
        # ROS 2 Publisher for Force Feedback
        self.force_pub = self.manager.create_publisher(
            Wrench, 
            '/virtuose/force_cmd', 
            10
        )

        # --- Homing timer: starts immediately at 50 Hz.
        #     Publishes the restoring spring force until is_homed flips to True,
        #     then cancels itself so pose_callback owns the force loop.
        self._homing_timer = self.manager.create_timer(0.02, self._homing_loop)
        
        self.manager.get_logger().info(
            "\n🕹️ HAPTION ABSOLUTE JOYSTICK ACTIVE\n"
            "  Behavior: Device is being pulled to its neutral position.\n"
            "  Teleoperation will start once homing is complete.\n"
            "  Button 0: Stop/Resume force feedback (Emergency Release)\n"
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
            self._homing_timer.cancel()
            self.manager.get_logger().info(
                "✅ Device homed. Teleoperation active."
            )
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

        wrench_msg = Wrench()
        wrench_msg.force.x  = f_cmd[0];   wrench_msg.force.y  = f_cmd[1];   wrench_msg.force.z  = f_cmd[2]
        wrench_msg.torque.x = tau_cmd[0]; wrench_msg.torque.y = tau_cmd[1]; wrench_msg.torque.z = tau_cmd[2]
        self.force_pub.publish(wrench_msg)

        # Enforce zero velocity while homing
        self.manager.set_teleop_velocity(self.active_arm, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        # Check tolerance
        if dist_p < self.homing_tol_pos and angle < self.homing_tol_ang:
            self.is_homed = True  # timer will cancel itself on next tick

    # ------------------------------------------------------------------
    # BUTTON HANDLERS
    # ------------------------------------------------------------------

    def on_button_pressed(self, button_index: int):
        """Handle Virtuose button events."""
        if button_index == 0:
            self.spring_engaged = not self.spring_engaged
            if not self.spring_engaged:
                self.manager.get_logger().info("⚠️ Haptic spring DISENGAGED.")
                self.manager.set_teleop_velocity(self.active_arm, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                self._publish_zero_wrench()

    def on_button_released(self, button_index: int):
        """Triggered precisely once when a physical button is let go."""
        if button_index == 0:
            self.spring_engaged = not self.spring_engaged
            if self.spring_engaged:
                self.manager.get_logger().info("🔒 Haptic spring RE-ENGAGED. Returning to center.")

    def on_button_single_click(self, button_index: int):
        if button_index == 1:
            current_state = self.gripper_closed[self.active_arm]
            self.gripper_closed[self.active_arm] = not current_state
            action = 'close' if self.gripper_closed[self.active_arm] else 'open'
            self.manager.move_gripper(self.active_arm, action)
            self.manager.get_logger().info(f"[{self.active_arm.upper()} GRIPPER] Commanded to: {action.upper()}")

    def on_button_double_click(self, button_index: int):
        if button_index == 1:
            self.manager.set_teleop_velocity(self.active_arm, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            self.active_arm = 'left' if self.active_arm == 'right' else 'right'
            self.manager.get_logger().info(f"🔄 Switched control to: {self.active_arm.upper()} ARM")

    # ------------------------------------------------------------------
    # HELPERS
    # ------------------------------------------------------------------

    def _publish_zero_wrench(self):
        """Helper to immediately stop force feedback."""
        self.force_pub.publish(Wrench())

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

        if not self.target_initialized:
            self.initialize_reference()
            self.target_initialized = True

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

        wrench_msg = Wrench()
        wrench_msg.force.x  = f_cmd[0];   wrench_msg.force.y  = f_cmd[1];   wrench_msg.force.z  = f_cmd[2]
        wrench_msg.torque.x = tau_cmd[0]; wrench_msg.torque.y = tau_cmd[1]; wrench_msg.torque.z = tau_cmd[2]
        self.force_pub.publish(wrench_msg)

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
        v_cmd_tiago = np.array([-v_cmd_master[0], -v_cmd_master[1],  v_cmd_master[2]])
        w_cmd_tiago = np.array([-w_cmd_master[0], -w_cmd_master[1],  w_cmd_master[2]])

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
        else:
            self.manager.get_logger().warn(
                "[HAPTION JOYSTICK] Waiting for TargetManager to provide initial robot pose..."
            )