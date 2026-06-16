import time
import numpy as np
import rclpy
from rclpy.node import Node
from triago_qp_msgs.msg import QpState, QpTarget
from visualization_msgs.msg import MarkerArray, Marker
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
from .strategies.base_strategy import InputStrategy
from .strategies.joypad_strategy import JoypadStrategy
from .strategies.rviz_strategy import RVizStrategy
from .strategies.keyboard_strategy import KeyboardStrategy
from triago_teleop_arms.strategies import HaptionStrategyFactory

class TargetManager(Node):
    def __init__(self):
        super().__init__('target_manager_node')
        
        # Publishers for QP controller
        self.pub_right = self.create_publisher(QpTarget, '/qp/target_state/right', 10)
        self.pub_left = self.create_publisher(QpTarget, '/qp/target_state/left', 10)
        # Publisher for Gripper Contrrollers
        self.pub_gripper_left = self.create_publisher(
            JointTrajectory, '/gripper_left_controller/joint_trajectory', 10)
        self.pub_gripper_right = self.create_publisher(
            JointTrajectory, '/gripper_right_controller/joint_trajectory', 10)
        

        self.pub_marker_right = self.create_publisher(MarkerArray, '/visualization_marker/right_array', 10)
        self.pub_marker_left = self.create_publisher(MarkerArray, '/visualization_marker/left_array', 10)
        # Subscriber for EE Pose
        self.sub_current_poses = self.create_subscription(QpState,'/qp_debug/ee_real', self.real_pose_callback, 10)

        # Current State (Position: 3D, Orientation: 3D (RPY) -> Total 6D)
        self.p_curr_right = None
        self.v_curr_right = None
        self.q_curr_right = None
        self.w_curr_right = None
        self.p_curr_left = None
        self.v_curr_left = None
        self.q_curr_left = None
        self.w_curr_left = None

        # Physical State Tracking for Admittance/Coupling
        self.p_real_right = None
        self.q_real_right = None
        self.p_real_left = None
        self.q_real_left = None
        
        # Coupling Tolerances (5 cm and ~8.5 degrees)
        self.max_spring_dist = 0.1
        self.max_spring_angle = 0.15

        self.is_initialized = False

        # Gripper limits (Standard for Tiago parallel gripper: 0.0 is closed, 0.045 is open)
        # [!] You might need to tune the 'open' value based on your specific gripper model
        self.gripper_open_pos = 0.08 
        self.gripper_closed_pos = 0.0

        # JoyPad Teleop Mode  
        self.mode_right = 'TELEOP' 
        self.p_start_right = np.zeros(3)
        self.p_goal_right = np.zeros(3)
        self.q_start_right = np.array([0.0, 0.0, 0.0, 1.0])
        self.q_goal_right = np.array([0.0, 0.0, 0.0, 1.0])
        self.traj_start_time_right = 0.0
        
        self.mode_left = 'TELEOP'
        self.p_start_left = np.zeros(3)
        self.p_goal_left = np.zeros(3)
        self.q_start_left = np.array([0.0, 0.0, 0.0, 1.0])
        self.q_goal_left = np.array([0.0, 0.0, 0.0, 1.0])
        self.traj_start_time_left = 0.0

        self.traj_duration = 2.0  
        self.dt = 0.01 # 100Hz

        self.windup_right = False
        self.windup_left = False
        self.stress_right = 0.0
        self.stress_left = 0.0

        self.strategies = []
        self.timer = self.create_timer(self.dt, self.control_loop)
    
    def publish_marker(self, position, ns: str, marker_id: int, r: float, g: float, b: float, a: float = 0.8, scale: float = 0.05):
        """
        Publishes a spherical marker to RViz.
        """
        msg = Marker()
        # [!] Change "world" to "base_footprint" or "base_link" if your TF tree requires it
        msg.header.frame_id = "base_footprint"
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.ns = ns
        msg.id = marker_id
        msg.type = Marker.SPHERE
        msg.action = Marker.ADD

        msg.pose.position.x = float(position[0])
        msg.pose.position.y = float(position[1])
        msg.pose.position.z = float(position[2])
        msg.pose.orientation.w = 1.0 

        msg.scale.x = scale
        msg.scale.y = scale
        msg.scale.z = scale

        msg.color.r = r
        msg.color.g = g
        msg.color.b = b
        msg.color.a = a

        return msg
    
    def rotate_vector(self, v, q):
        """
        Rotates a 3D vector by a quaternion [x,y,z,w]
        """
        q_vec = q[:3]
        q_w = q[3]
        cross1 = np.cross(q_vec, v)
        cross2 = np.cross(q_vec, cross1)
        return v + 2.0 * q_w * cross1 + 2.0 * cross2
    
    def create_gripper_marker_array(self, position, orientation, ns: str, r: float, g: float, b: float, a: float = 0.8):
        """
        Builds a composite MarkerArray mimicking a 2-finger gripper to visualize both position and orientation.
        """
        marker_array = MarkerArray()
        now = self.get_clock().now().to_msg()

        # Define the local dimensions and offsets of the gripper parts. 
        # Assumes target 'position' is exactly between the fingertips (grasp center) 
        # and the gripper body extends negatively along the local Z axis.
        parts = [
            # Tuple: (Local Pos [x,y,z], Size [x,y,z], id)
            (np.array([-0.05, 0.0, 0.0]), np.array([0.04, 0.09, 0.04]), 0), # Base (Tool changer area)
            (np.array([-0.003, 0.04, 0.0]), np.array([0.06, 0.01, 0.02]), 1), # Left Finger
            (np.array([-0.003, -0.04, 0.0]), np.array([0.06, 0.01, 0.02]), 2) # Right Finger
        ]

        for local_pos, size, part_id in parts:
            msg = Marker()
            msg.header.frame_id = "base_footprint" 
            msg.header.stamp = now
            msg.ns = ns
            msg.id = part_id
            msg.type = Marker.CUBE
            msg.action = Marker.ADD

            # Rotate local offset into global frame based on current target orientation
            global_pos = position + self.rotate_vector(local_pos, orientation)

            msg.pose.position.x = float(global_pos[0])
            msg.pose.position.y = float(global_pos[1])
            msg.pose.position.z = float(global_pos[2])
            
            # The orientation of the blocks matches the target orientation
            msg.pose.orientation.x = float(orientation[0])
            msg.pose.orientation.y = float(orientation[1])
            msg.pose.orientation.z = float(orientation[2])
            msg.pose.orientation.w = float(orientation[3])

            msg.scale.x = float(size[0])
            msg.scale.y = float(size[1])
            msg.scale.z = float(size[2])

            msg.color.r = r
            msg.color.g = g
            msg.color.b = b
            msg.color.a = a

            marker_array.markers.append(msg)

        return marker_array
    

    def real_pose_callback(self, msg):
        """
        Continuously tracks the real EE pose and initializes targets on the first pass.
        """
        self.p_real_right = np.array([msg.ee_pose_right.position.x, msg.ee_pose_right.position.y, msg.ee_pose_right.position.z])
        self.q_real_right = np.array([msg.ee_pose_right.orientation.x, msg.ee_pose_right.orientation.y, msg.ee_pose_right.orientation.z, msg.ee_pose_right.orientation.w])
        
        self.p_real_left = np.array([msg.ee_pose_left.position.x, msg.ee_pose_left.position.y, msg.ee_pose_left.position.z])
        self.q_real_left = np.array([msg.ee_pose_left.orientation.x, msg.ee_pose_left.orientation.y, msg.ee_pose_left.orientation.z, msg.ee_pose_left.orientation.w])
        
        if not self.is_initialized:

            # Deep copy to prevent memory aliasing (chasing bug)
            self.p_curr_right = np.array([msg.ee_pose_right.position.x, msg.ee_pose_right.position.y, msg.ee_pose_right.position.z])

            self.q_curr_right = np.array([msg.ee_pose_right.orientation.x, msg.ee_pose_right.orientation.y, msg.ee_pose_right.orientation.z, msg.ee_pose_right.orientation.w])
            self.v_curr_right = np.zeros(3)
            self.w_curr_right = np.zeros(3)
            
            self.p_curr_left = np.array([msg.ee_pose_left.position.x, msg.ee_pose_left.position.y, msg.ee_pose_left.position.z])
            self.q_curr_left = np.array([msg.ee_pose_left.orientation.x, msg.ee_pose_left.orientation.y, msg.ee_pose_left.orientation.z, msg.ee_pose_left.orientation.w])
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

    def is_windup_safe(self, p_tgt, q_tgt, p_real, q_real):
        """Evaluates Euclidean and Geodesic distances to authorize virtual target integration."""
        if p_real is None or q_real is None:
            return False # Safety default
            
        # 1. Translational Error (L2 Norm)
        e_p = np.linalg.norm(p_tgt - p_real)
        
        # 2. Rotational Error (Geodesic distance on S3)
        # Clip dot product to [-1, 1] to prevent NaN in arccos due to numerical precision
        dot_prod = np.clip(np.abs(np.dot(q_tgt, q_real)), 0.0, 1.0)
        e_R = 2.0 * np.arccos(dot_prod)
        
        stress_p = np.clip(e_p / self.max_spring_dist, 0.0, 1.0)
        stress_R = np.clip(e_R / self.max_spring_angle, 0.0, 1.0)
        
        # Return the highest stress factor
        return (e_p < self.max_spring_dist) and (e_R < self.max_spring_angle), float(max(stress_p, stress_R))
    
    def assemble_and_normalize(qx, qy, qz, qw):
            q_goal = np.array([
                qx,qy,qz,qw
            ]) 
            norm = np.linalg.norm(q_goal)
            if norm < 1e-6:
                return np.array([0.0, 0.0, 0.0, 1.0]) # Safe fallback
            return q_goal / norm
    
    def set_goal_pose(self, arm: str, x: float, y: float, z: float, qx: float = None, qy: float = None, qz: float = None, qw: float = None):
        now = time.time()
        
        # Helper to safely assemble and normalize goal quaternions
        def assemble_and_normalize(q_curr):
            q_goal = np.array([
                qx if qx is not None else q_curr[0],
                qy if qy is not None else q_curr[1],
                qz if qz is not None else q_curr[2],
                qw if qw is not None else q_curr[3]
            ])
            norm = np.linalg.norm(q_goal)
            if norm < 1e-6:
                return np.array([0.0, 0.0, 0.0, 1.0]) # Safe fallback
            return q_goal / norm

        if arm == 'right':
            self.mode_right = 'MIN_JERK'
            self.p_start_right = np.copy(self.p_curr_right)
            self.p_goal_right = np.array([x, y, z])
            self.q_start_right = np.copy(self.q_curr_right)
            self.q_goal_right = assemble_and_normalize(self.q_curr_right)
            self.traj_start_time_right = now
            
        if arm == 'left':
            self.mode_left = 'MIN_JERK'
            self.p_start_left = np.copy(self.p_curr_left)
            self.p_goal_left = np.array([x, y, z])
            self.q_start_left = np.copy(self.q_curr_left)
            self.q_goal_left = assemble_and_normalize(self.q_curr_left)
            self.traj_start_time_left = now

            
    def compute_min_jerk(self, p0, pf, t, T):
        if t <= 0: return p0, np.zeros(3)
        if t >= T: return pf, np.zeros(3)
        tau = t / T
        tau2, tau3, tau4, tau5 = tau**2, tau**3, tau**4, tau**5
        pos = p0 + (pf - p0) * (10*tau3 - 15*tau4 + 6*tau5)
        vel = (pf - p0) / T * (30*tau2 - 60*tau3 + 30*tau4)
        return pos, vel
    
    def quaternion_multiply(self, q1, q0):
        """
        Multiplies two quaternions q1 * q0 following Hamilton convention.
        Assumes layout is [x, y, z, w].
        """
        x1, y1, z1, w1 = q1
        x0, y0, z0, w0 = q0
        return np.array([
            w1*x0 + x1*w0 + y1*z0 - z1*y0,
            w1*y0 - x1*z0 + y1*w0 + z1*x0,
            w1*z0 + x1*y0 - y1*x0 + z1*w0,
            w1*w0 - x1*x0 - y1*y0 - z1*z0
        ], dtype=np.float64)

    def integrate_angular_velocity(self, q, w, dt):
        """
        Integrates angular velocity [wx, wy, wz] into quaternion q.
        Formula: q_next = q_curr + 0.5 * dt * (omega \otimes q_curr)
        """
        wx, wy, wz = w
        # Form pure quaternion from angular velocity [x, y, z, w]
        w_quat = np.array([wx, wy, wz, 0.0])
        
        q_dot = 0.5 * self.quaternion_multiply(w_quat, q)
        q_next = q + q_dot * dt
        return q_next / np.linalg.norm(q_next)  # Normalize to prevent drift
    
    
    def slerp(self, q0, q1, tau):
        """ Spherical Linear Interpolation for quaternions. """
        q0 = q0 / np.linalg.norm(q0)
        q1 = q1 / np.linalg.norm(q1)
        
        dot = np.dot(q0, q1)
        
        # If dot is negative, Slerp will take the long way around. 
        # Flip one quaternion to take the shortest path.
        if dot < 0.0:
            q1 = -q1
            dot = -dot
            
        # If quaternions are extremely close, linearly interpolate to avoid division by zero
        if dot > 0.9995:
            q_res = q0 + tau * (q1 - q0)
            return q_res / np.linalg.norm(q_res)
            
        theta_0 = np.arccos(dot)
        theta = theta_0 * tau
        sin_theta = np.sin(theta)
        sin_theta_0 = np.sin(theta_0)
        
        s0 = np.cos(theta) - dot * sin_theta / sin_theta_0
        s1 = sin_theta / sin_theta_0
        
        return (s0 * q0) + (s1 * q1)

    def compute_orientation_min_jerk(self, q0, qf, t, T):
        """ Minimum jerk trajectory for Quaternions using SLERP and derivative formulation. """
        if t <= 0: return q0, np.zeros(3)
        if t >= T: return qf, np.zeros(3)
        
        tau = t / T
        # S(t) is the min-jerk polynomial scaling factor [0, 1]
        s_t = 10*tau**3 - 15*tau**4 + 6*tau**5
        # s_dot is the time-derivative of S(t)
        s_dot = (1.0 / T) * (30*tau**2 - 60*tau**3 + 30*tau**4)
        
        q_curr = self.slerp(q0, qf, s_t)
        
        # Calculate relative rotation from q0 to qf to find total angular displacement vector
        q0_inv = np.array([-q0[0], -q0[1], -q0[2], q0[3]])
        
        # Take dot product to ensure shortest path before difference calculation
        qf_corrected = -qf if np.dot(q0, qf) < 0 else qf
        q_rel = self.quaternion_multiply(qf_corrected, q0_inv)
        
        # Extract axis-angle from relative quaternion
        angle = 2 * np.arccos(np.clip(q_rel[3], -1.0, 1.0))
        axis = q_rel[:3]
        sin_half_angle = np.linalg.norm(axis)
        
        if sin_half_angle > 1e-6:
            axis = axis / sin_half_angle
        else:
            axis = np.zeros(3)
            
        # The angular velocity is the total angular displacement scaled by the min-jerk velocity
        total_angular_displacement = axis * angle
        w_curr = total_angular_displacement * s_dot
        
        return q_curr, w_curr

    def control_loop(self):
        if not self.is_initialized:
            return
        now = time.time()

        self.windup_right, self.stress_right = self.is_windup_safe(self.p_curr_right, self.q_curr_right, self.p_real_right, self.q_real_right)
        self.windup_left, self.stress_left = self.is_windup_safe(self.p_curr_left, self.q_curr_left, self.p_real_left, self.q_real_left)
        # Right Arm Logic
        if self.mode_right == 'TELEOP':
            # if self.windup_right:
                self.p_curr_right += self.v_curr_right * self.dt
                self.q_curr_right = self.integrate_angular_velocity(self.q_curr_right, self.w_curr_right, self.dt)
            # else:
                # self.v_curr_right = np.zeros(3)
                # self.w_curr_right = np.zeros(3)
        elif self.mode_right == 'MIN_JERK':
            t = now - self.traj_start_time_right
            p, v = self.compute_min_jerk(self.p_start_right, self.p_goal_right, t, self.traj_duration)
            q, w = self.compute_orientation_min_jerk(self.q_start_right, self.q_goal_right, t, self.traj_duration)
            self.p_curr_right = p
            self.v_curr_right = v
            self.q_curr_right = q
            self.w_curr_right = w

        # Left Arm Logic
        if self.mode_left == 'TELEOP':
            # if self.windup_left:
                self.p_curr_left += self.v_curr_left * self.dt
                self.q_curr_left = self.integrate_angular_velocity(self.q_curr_left, self.w_curr_left, self.dt)
            # else:
                # self.v_curr_left = np.zeros(3)
                # self.w_curr_left = np.zeros(3)
        elif self.mode_left == 'MIN_JERK':
            t = now - self.traj_start_time_left
            p, v = self.compute_min_jerk(self.p_start_left, self.p_goal_left, t, self.traj_duration)
            q, w = self.compute_orientation_min_jerk(self.q_start_left, self.q_goal_left, t, self.traj_duration)
            self.p_curr_left = p
            self.v_curr_left = v
            self.q_curr_left = q
            self.w_curr_left = w

        
        msg_right = QpTarget()
        
        msg_right.pose.position.x = self.p_curr_right[0]
        msg_right.pose.position.y = self.p_curr_right[1]
        msg_right.pose.position.z = self.p_curr_right[2]
        msg_right.pose.orientation.x = self.q_curr_right[0]
        msg_right.pose.orientation.y = self.q_curr_right[1]
        msg_right.pose.orientation.z = self.q_curr_right[2]
        msg_right.pose.orientation.w = self.q_curr_right[3]
        msg_right.twist.linear.x = self.v_curr_right[0]
        msg_right.twist.linear.y = self.v_curr_right[1]
        msg_right.twist.linear.z = self.v_curr_right[2]
        msg_right.twist.angular.x = self.w_curr_right[0]
        msg_right.twist.angular.y = self.w_curr_right[1]
        msg_right.twist.angular.z = self.w_curr_right[2]


        msg_left = QpTarget()

        msg_left.pose.position.x = self.p_curr_left[0]
        msg_left.pose.position.y = self.p_curr_left[1]
        msg_left.pose.position.z = self.p_curr_left[2]
        msg_left.pose.orientation.x = self.q_curr_left[0]
        msg_left.pose.orientation.y = self.q_curr_left[1]
        msg_left.pose.orientation.z = self.q_curr_left[2]
        msg_left.pose.orientation.w = self.q_curr_left[3]
        msg_left.twist.linear.x = self.v_curr_left[0]
        msg_left.twist.linear.y = self.v_curr_left[1]
        msg_left.twist.linear.z = self.v_curr_left[2]
        msg_left.twist.angular.x = self.w_curr_left[0]
        msg_left.twist.angular.y = self.w_curr_left[1]
        msg_left.twist.angular.z = self.w_curr_left[2]

        self.pub_right.publish(msg_right)
        self.pub_left.publish(msg_left)
        
        marker_msg_right = self.create_gripper_marker_array(self.p_curr_right, self.q_curr_right, "right_gripper_target", r=self.stress_right, g=1.0 - self.stress_right, b=0.0)
        self.pub_marker_right.publish(marker_msg_right)
        marker_msg_left = self.create_gripper_marker_array(self.p_curr_left, self.q_curr_left, "left_gripper_target", r=self.stress_left, g=1.0 - self.stress_left, b=0.0)
        self.pub_marker_left.publish(marker_msg_left)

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
        elif selected_strategy == 'haption_clutch':
            manager.add_strategy(HaptionStrategyFactory.create_strategy('clutch'))
        elif selected_strategy == 'haption_direct':
            manager.add_strategy(HaptionStrategyFactory.create_strategy('direct'))
        elif selected_strategy == 'haption_joystick':
            manager.add_strategy(HaptionStrategyFactory.create_strategy('joystick'))
        else:
            manager.get_logger().error(f"Strategy '{selected_strategy}' not recognized. Using Keyboards as default.")
            manager.add_strategy(RVizStrategy())

        manager.get_logger().info(f"Teleoperarion Started with Strategy: {selected_strategy.upper()}")
        
        rclpy.spin(manager)
        manager.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()