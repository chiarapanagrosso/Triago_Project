import time
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
from .strategies.base_strategy import InputStrategy
from .strategies.joypad_strategy import JoypadStrategy
from .strategies.rviz_strategy import RVizStrategy
from .strategies.keyboard_strategy import KeyboardStrategy

class TargetManager(Node):
    def __init__(self):
        super().__init__('target_manager_node')
        
        # Publishers for QP controller
        self.pub_right = self.create_publisher(Float64MultiArray, '/qp/target_state/right', 10)
        self.pub_left = self.create_publisher(Float64MultiArray, '/qp/target_state/left', 10)
        # Publisher for Gripper Contrrollers
        self.pub_gripper_left = self.create_publisher(
            JointTrajectory, '/gripper_left_controller/joint_trajectory', 10)
        self.pub_gripper_right = self.create_publisher(
            JointTrajectory, '/gripper_right_controller/joint_trajectory', 10)
        # Subscriber for EE Pose
        self.sub_current_poses = self.create_subscription(Float64MultiArray,'/qp_debug/ee_real', self.init_pose_callback, 10)

        # Current State (Position: 3D, Orientation: 3D (RPY) -> Total 6D)
        self.p_curr_right = None
        self.v_curr_right = None
        self.rpy_curr_right = None
        self.w_curr_right = None
        self.p_curr_left = None
        self.v_curr_left = None
        self.rpy_curr_left = None
        self.w_curr_left = None
        self.is_initialized = False

        # Gripper limits (Standard for Tiago parallel gripper: 0.0 is closed, 0.045 is open)
        # [!] You might need to tune the 'open' value based on your specific gripper model
        self.gripper_open_pos = 0.08 
        self.gripper_closed_pos = 0.0

        # JoyPad Teleop Mode  
        self.mode_right = 'TELEOP' 
        self.p_start_right = np.zeros(3)
        self.p_goal_right = np.zeros(3)
        self.rpy_start_right = np.zeros(3)
        self.rpy_goal_right = np.zeros(3)
        self.traj_start_time_right = 0.0
        
        self.mode_left = 'TELEOP'
        self.p_start_left = np.zeros(3)
        self.p_goal_left = np.zeros(3)
        self.rpy_start_left = np.zeros(3)
        self.rpy_goal_left = np.zeros(3)
        self.traj_start_time_left = 0.0

        self.traj_duration = 2.0  
        self.dt = 0.01 # 100Hz

        self.strategies = []
        self.timer = self.create_timer(self.dt, self.control_loop)

    def init_pose_callback(self, msg):
        """
        Initializes the targets to the exact current position and orientation of the end-effectors.
        This prevents the QP controller from generating huge initial errors.
        """
        if not self.is_initialized:

            # Deep copy to prevent memory aliasing (chasing bug)
            self.p_curr_right = np.array([msg.data[0], msg.data[1], msg.data[2]])
            self.rpy_curr_right = np.array([msg.data[3], msg.data[4], msg.data[5]])
            self.v_curr_right = np.zeros(3)
            self.w_curr_right = np.zeros(3)
            
            self.p_curr_left = np.array([msg.data[12], msg.data[13], msg.data[14]])
            self.rpy_curr_left = np.array([msg.data[15], msg.data[16], msg.data[17]])
            self.v_curr_left = np.zeros(3)
            self.w_curr_left = np.zeros(3)

            self.is_initialized = True
            self.get_logger().info("Successfully initialized targets to current robot poses!")

    def add_strategy(self, strategy: InputStrategy):
        strategy.init_strategy(self)
        self.strategies.append(strategy)

    def set_teleop_velocity(self, arm: str, vx: float, vy: float, vz: float, wx: float = 0.0, wy: float = 0.0, wz: float = 0.0):
        if arm == 'right':
            self.mode_right = 'TELEOP'
            self.v_curr_right = np.array([vx, vy, vz])
            self.w_curr_right = np.array([wx, wy, wz])
        if arm == 'left':
            self.mode_left = 'TELEOP'
            self.v_curr_left = np.array([vx, vy, vz])
            self.w_curr_left = np.array([wx, wy, wz])

    def set_goal_pose(self, arm: str, x: float, y: float, z: float, rpy_r: float = None, rpy_p: float = None, rpy_y: float = None):
        now = time.time()
        if arm == 'right':
            self.mode_right = 'MIN_JERK'
            self.p_start_right = np.copy(self.p_curr_right)
            self.p_goal_right = np.array([x, y, z])
            self.rpy_start_right = np.copy(self.rpy_curr_right)
            # if rpy isn't provided, keep the current one
            self.rpy_goal_right = np.array([rpy_r if rpy_r is not None else self.rpy_curr_right[0],
                                            rpy_p if rpy_p is not None else self.rpy_curr_right[1],
                                            rpy_y if rpy_y is not None else self.rpy_curr_right[2]])
            self.traj_start_time_right = now
        if arm == 'left':
            self.mode_left = 'MIN_JERK'
            self.p_start_left = np.copy(self.p_curr_left)
            self.p_goal_left = np.array([x, y, z])
            self.rpy_start_left = np.copy(self.rpy_curr_left)
            # if rpy isn't provided, keep the current one
            self.rpy_goal_left = np.array([rpy_r if rpy_r is not None else self.rpy_curr_left[0],
                                           rpy_p if rpy_p is not None else self.rpy_curr_left[1],
                                           rpy_y if rpy_y is not None else self.rpy_curr_left[2]])
            self.traj_start_time_left = now

    def compute_min_jerk(self, p0, pf, t, T):
        if t <= 0: return p0, np.zeros(3)
        if t >= T: return pf, np.zeros(3)
        tau = t / T
        tau2, tau3, tau4, tau5 = tau**2, tau**3, tau**4, tau**5
        pos = p0 + (pf - p0) * (10*tau3 - 15*tau4 + 6*tau5)
        vel = (pf - p0) / T * (30*tau2 - 60*tau3 + 30*tau4)
        return pos, vel

    def integrate_angular_velocity(self, rpy, w, dt):
        roll, pitch, yaw = rpy
        wx, wy, wz = w
        
        sr = np.sin(roll)
        cr = np.cos(roll)
        tp = np.tan(pitch)
        cp = np.cos(pitch)
        
        if abs(cp) < 1e-4:
            cp = np.sign(cp) * 1e-4
            
        roll_dot  = wx + sr * tp * wy + cr * tp * wz
        pitch_dot =      cr * wy      - sr * wz
        yaw_dot   =      (sr / cp) * wy + (cr / cp) * wz
        
        return rpy + np.array([roll_dot, pitch_dot, yaw_dot]) * dt

    def euler_to_quaternion(self, rpy):
        roll, pitch, yaw = rpy
        cr = np.cos(roll * 0.5)
        sr = np.sin(roll * 0.5)
        cp = np.cos(pitch * 0.5)
        sp = np.sin(pitch * 0.5)
        cy = np.cos(yaw * 0.5)
        sy = np.sin(yaw * 0.5)

        w = cr * cp * cy + sr * sp * sy
        x = sr * cp * cy - cr * sp * sy
        y = cr * sp * cy + sr * cp * sy
        z = cr * cp * sy - sr * sp * cy

        return np.array([x, y, z, w])

    def control_loop(self):
        if not self.is_initialized:
            return
        now = time.time()

        # Right Arm Logic
        if self.mode_right == 'TELEOP':
            self.p_curr_right += self.v_curr_right * self.dt
            self.rpy_curr_right = self.integrate_angular_velocity(self.rpy_curr_right, self.w_curr_right, self.dt)
        elif self.mode_right == 'MIN_JERK':
            t = now - self.traj_start_time_right
            p, v = self.compute_min_jerk(self.p_start_right, self.p_goal_right, t, self.traj_duration)
            rpy, w = self.compute_min_jerk(self.rpy_start_right, self.rpy_goal_right, t, self.traj_duration)
            self.p_curr_right = p
            self.v_curr_right = v
            self.rpy_curr_right = rpy
            self.w_curr_right = w

        msg_right = Float64MultiArray()
        
        q_des_r = self.euler_to_quaternion(self.rpy_curr_right)
        msg_right.data = self.p_curr_right.tolist() + q_des_r.tolist() + self.v_curr_right.tolist() + self.w_curr_right.tolist()
        self.pub_right.publish(msg_right)

        # Left Arm Logic
        if self.mode_left == 'TELEOP':
            self.p_curr_left += self.v_curr_left * self.dt
            self.rpy_curr_left = self.integrate_angular_velocity(self.rpy_curr_left, self.w_curr_left, self.dt)
        elif self.mode_left == 'MIN_JERK':
            t = now - self.traj_start_time_left
            p, v = self.compute_min_jerk(self.p_start_left, self.p_goal_left, t, self.traj_duration)
            rpy, w = self.compute_min_jerk(self.rpy_start_left, self.rpy_goal_left, t, self.traj_duration)
            self.p_curr_left = p
            self.v_curr_left = v
            self.rpy_curr_left = rpy
            self.w_curr_left = w

        msg_left = Float64MultiArray()
        
        q_des_l = self.euler_to_quaternion(self.rpy_curr_left)
        msg_left.data = self.p_curr_left.tolist() + q_des_l.tolist() + self.v_curr_left.tolist() + self.w_curr_left.tolist()
        self.pub_left.publish(msg_left)

    def move_gripper(self, side: str, action: str):
        """
        Sends a JointTrajectory message to open or close the specified gripper.
        """
        msg = JointTrajectory()
        # msg.header.stamp = self.get_clock().now().to_msg()
        
        # [!] Replace these strings with the exact names from 'ros2 param get'
        if side == 'left':
            msg.joint_names = ['gripper_left_finger_joint']
        else:
            msg.joint_names = ['gripper_right_finger_joint']

        point = JointTrajectoryPoint()
        
        # Determine the target position
        target_pos = self.gripper_open_pos if action == 'open' else self.gripper_closed_pos
        
        # Apply the position to both fingers
        point.positions = [float(target_pos)]
        
        # Time to reach the target (e.g., 0.5 seconds for a smooth movement)
        point.time_from_start = Duration(sec=1, nanosec=000000000) 
        
        msg.points = [point]

        # Publish to the correct controller
        if side == 'left':
            self.pub_gripper_left.publish(msg)
        else:
            self.pub_gripper_right.publish(msg)

def main(args=None):
        rclpy.init(args=args)
        manager = TargetManager()

        manager.declare_parameter('strategy', 'rviz')
        selected_strategy = manager.get_parameter('strategy').get_parameter_value().string_value.lower()
        
        if selected_strategy == 'joypad':
            manager.add_strategy(JoypadStrategy())
        elif selected_strategy == 'keyboard':
            manager.add_strategy(KeyboardStrategy())
        elif selected_strategy == 'rviz':
            manager.add_strategy(RVizStrategy())
        else:
            manager.get_logger().error(f"Strategy '{selected_strategy}' not recognized. Using Keyboards as default.")
            manager.add_strategy(RVizStrategy())

        manager.get_logger().info(f"Teleoperarion Started with Strategy: {selected_strategy.upper()}")
        
        rclpy.spin(manager)
        manager.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()