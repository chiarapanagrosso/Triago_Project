"""
Base class for Haption teleoperation strategies.
Provides common coordinate transformation logic and state management.
"""

from abc import abstractmethod
from geometry_msgs.msg import Twist, Pose
from std_msgs.msg import Int8MultiArray, String
import numpy as np
from scipy.spatial.transform import Rotation as R
from .base_strategy import InputStrategy


class HaptionStrategyBase(InputStrategy):
    """
    Abstract base class for Haption Virtuose 6D teleoperation strategies.
    
    Handles:
    - Haption coordinate frame transformation (180° Z-axis rotation)
    - Velocity/pose subscription and state management
    - Common parameters and initialization
    """
    
    def __init__(self):
        super().__init__()
        
        # State Variables
        self.target_initialized = False
        self.ref_pos = np.zeros(3)
        self.ref_rot = R.identity()
        
        self.buttons = []
        self.prev_buttons = []

        # Temporal Multiplexing State
        self.double_click_timeout = 0.3  # Seconds (300ms)
        self.click_timers = {}           # Dictionary to hold ROS 2 Timers

        self.p_cmd = np.zeros(3)
        self.q_cmd = np.array([0.0, 0.0, 0.0, 1.0])
        self.v_cmd = np.zeros(3)
        self.w_cmd = np.zeros(3)

        self.gripper_closed = {'right': False, 'left': False}
        
        # Parameters
        self.freq = 150.0  # Hz
        self.dt = 1.0 / self.freq
        
        # Scaling factors for coordinate transformation
        self.K_trans = 1.0  # Translational scale factor
        self.K_rot = 1.0    # Rotational scale factor
        
        # Task dimension: 6.0 = Full 6D control | 5.0 = Free rotation around approach axis
        self.task_dim = 6.0

        # Start with right arm control by default
        self.active_arm = 'right'
        
        # ROS 2 Subscribers (will be created in init_strategy)
        self.sub_velocity = None
        self.sub_pose = None
        self.sub_buttons = None
    
    def init_strategy(self, manager):
        """
        Initialize the strategy with reference to the TargetManager.
        
        Args:
            manager: Reference to TargetManager node
        """
        self.manager = manager
        
        # Subscribe to Haption topics from virtuose_server_node
        self.sub_velocity = self.manager.create_subscription(
            Twist, '/virtuose/velocity', self.velocity_callback, 10
        )
        self.sub_pose = self.manager.create_subscription(
            Pose, '/virtuose/pose', self.pose_callback, 10
        )

        self.sub_buttons = self.manager.create_subscription(
            Int8MultiArray, '/virtuose/buttons', self._button_callback, 10
        )

        self.pub_active_arm = self.manager.create_publisher(
            String, '/virtuose/active_arm', 10
        )
        
        self.manager.get_logger().info(
            "\n[HAPTION STRATEGY INITIALIZED]\n"
            "  Subscribing to: virtuose/velocity (Twist)\n"
            "  Subscribing to: virtuose/pose (Pose)\n"
            "  Subscribing to: virtuose/buttons (Int8MultiArray)\n"
            "  Coordinate frame: 180° Z-axis rotation applied\n"
            "  Controlling: RIGHT Arm\n"
        )
    
    def velocity_callback(self, msg: Twist):
        """
        Callback for Haption velocity commands (Twist messages).
        Stores velocity command (already in Triago frame from server observation_frame).
        """
        # Haption Base (X: back, Y: right) -> TRIAGo Base (X: forward, Y: left)
        # We invert X and Y to mathematically achieve the 180-deg Z-axis flip.
        self.v_cmd[0] = -msg.linear.x * self.K_trans
        self.v_cmd[1] = -msg.linear.y * self.K_trans
        self.v_cmd[2] = msg.linear.z * self.K_trans
        
        self.w_cmd[0] = -msg.angular.x * self.K_rot
        self.w_cmd[1] = -msg.angular.y * self.K_rot
        self.w_cmd[2] = msg.angular.z * self.K_rot
    
    def pose_callback(self, msg: Pose):
        """
        Callback for Haption pose (used for reference/initialization).
        
        Args:
            msg: geometry_msgs.msg.Pose with position and orientation
        """
        # Store current pose for reference (used by subclasses)
        # This is called at 150 Hz from the haption interface
        pass

    def _button_callback(self, msg: Int8MultiArray):
        """Tracks button arrays and detects physical presses/releases."""
        # Initialize arrays on first message
        if not self.buttons:
            self.buttons = list(msg.data)
            self.prev_buttons = list(msg.data)
            self.pub_active_arm.publish(String(data=self.active_arm))
            return
            
        self.prev_buttons = self.buttons.copy()
        self.buttons = list(msg.data)
        
        # Evaluate state changes for the available buttons
        for i in range(len(self.buttons)):
            if self.buttons[i] == 1 and self.prev_buttons[i] == 0:
                self.on_button_pressed(i)
                # Check for Double Click
                if i in self.click_timers:
                    # Timer exists! This is the second tap. Cancel timer and fire double click.
                    self.manager.destroy_timer(self.click_timers[i])
                    del self.click_timers[i]
                    self.on_button_double_click(i)
                    self.pub_active_arm.publish(String(data=self.active_arm))
                else:
                    # First tap. Start a timer. 
                    # Note: We must use a default argument (btn=i) to capture the loop variable safely in Python
                    timer = self.manager.create_timer(
                        self.double_click_timeout, 
                        lambda btn=i: self._single_click_timeout(btn)
                    )
                    self.click_timers[i] = timer

            elif self.buttons[i] == 0 and self.prev_buttons[i] == 1:
                self.on_button_released(i)

    def _single_click_timeout(self, button_index: int):
        """Called automatically by ROS 2 if the double-click timer expires."""
        # Clean up the expired timer
        if button_index in self.click_timers:
            self.manager.destroy_timer(self.click_timers[button_index])
            del self.click_timers[button_index]
        
        # Fire the single click event
        self.on_button_single_click(button_index)
    
    def transform_velocity_to_triago_frame(self):
        """
        Apply coordinate frame transformation to current velocity commands.
        
        Returns:
            tuple: (transformed_linear_velocity, transformed_angular_velocity) as numpy arrays
        """
        # Already applied in velocity_callback, but provided for clarity
        return self.v_cmd.copy(), self.w_cmd.copy()
    
    def get_logger(self):
        """Proxy logger calls to the manager node."""
        return self.manager.get_logger()
    
    # def on_velocity_updated(self):
    #     """Triggered when new, transformed velocities are available in self.v_cmd and self.w_cmd."""
    #     pass
        
    # def on_pose_updated(self):
    #     """Triggered when a new, transformed pose is available in self.p_cmd and self.q_cmd."""
    #     pass
        
    def on_button_pressed(self, button_index: int):
        """Triggered precisely once when a physical button is pushed down."""
        pass
        
    def on_button_released(self, button_index: int):
        """Triggered precisely once when a physical button is let go."""
        pass
    
    def on_button_single_click(self, button_index: int): 
        """Triggered if a button is pressed and released without a second press within the double-click timeout."""
        pass
    def on_button_double_click(self, button_index: int): 
        """Triggered if a button is pressed and released twice within the double-click timeout."""
        pass