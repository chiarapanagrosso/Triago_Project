"""
Haption Direct Teleoperation Strategy - Direct velocity control.

This strategy integrates Haption velocities directly to command the TRIAGo arms.
User moves the Haption device and the robot arm follows in real-time.
Equivalent to teleop_triago.py from haption_teleoperation package.
"""

import numpy as np
from scipy.spatial.transform import Rotation as R
from geometry_msgs.msg import Twist, Pose
from .haption_strategy_base import HaptionStrategyBase


class HaptionStrategyDirect(HaptionStrategyBase):
    """
    Direct teleoperation using Haption Virtuose 6D device.
    
    Behavior:
    - Subscribes to virtuose/velocity (Twist messages from haption_interface)
    - Velocities already in Triago frame (server-side transformation)
    - Integrates velocities to generate target positions
    - Sends target commands to TargetManager
    - No clutch or hold mechanism
    """
    
    def init_strategy(self, manager):
        """
        Initialize direct teleoperation strategy.
        
        Args:
            manager: TargetManager reference
        """
        super().init_strategy(manager)
        
        # Initialize target position to current robot pose on first valid message
        self.target_initialized = False
        self.active_arm = 'right'
        
        self.manager.get_logger().info(
            "\n✓ HAPTION DIRECT TELEOPERATION ACTIVE\n"
            "  Mode: Direct velocity integration\n"
            "  Behavior: Robot follows your hand movements in real-time\n"
            "  No clutch engaged - continuous tracking\n"
        )
    
    def velocity_callback(self, msg: Twist):
        """
        Callback for Haption velocity commands.
        
        Args:
            msg: geometry_msgs.msg.Twist
        """
        super().velocity_callback(msg)
        
        # Initialize reference position on first velocity message
        # (ensures robot is in known state before accepting commands)
        if not self.target_initialized:
            self.initialize_reference()
            self.target_initialized = True
        if self.target_initialized:
            self.manager.set_teleop_velocity(
                self.active_arm,
                self.v_cmd[0], self.v_cmd[1], self.v_cmd[2],
                self.w_cmd[0], self.w_cmd[1], self.w_cmd[2]
            )

    def on_button_pressed(self, button_index: int):            
        if button_index == 1:  
            # --- SWITCH ARM ---
            # Critical Safety: Halt the currently active arm before abandoning control of it
            self.manager.set_teleop_velocity(self.active_arm, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            
            # Toggle the string identifier
            self.active_arm = 'left' if self.active_arm == 'right' else 'right'
            self.manager.get_logger().info(f"🔄 Switched control to: {self.active_arm.upper()} ARM")
    
    def pose_callback(self, msg: Pose):
        """
        Callback for Haption pose (used for reference initialization).
        
        Args:
            msg: geometry_msgs.msg.Pose
        """
        # If we haven't yet obtained the robot reference pose, try from here
        # (though typically TargetManager will provide this via /qp_debug/ee_real)
        if not self.target_initialized:
            pass  # Wait for first velocity message to sync properly
    
    def initialize_reference(self):
        """
        Initialize the reference position/orientation from TargetManager's current state.
        This ensures the integration starts from the actual robot position.
        """
        if self.manager.p_curr_right is not None and self.manager.q_curr_right is not None:
            self.ref_pos = self.manager.p_curr_right.copy()
            self.ref_rot = R.from_quat(self.manager.q_curr_right)
            
            self.manager.get_logger().info(
                f"[HAPTION DIRECT] Reference initialized at position: {self.ref_pos}"
            )
        else:
            self.manager.get_logger().warn(
                "[HAPTION DIRECT] Waiting for TargetManager to provide initial robot pose..."
            )
    
