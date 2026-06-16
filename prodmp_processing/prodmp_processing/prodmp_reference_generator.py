#!/usr/bin/env python3

"""
prodmp_reference_generator.py

This ROS 2 node acts as the autonomous trajectory generator. It loads the 
learned ProDMP model (.npz) extracted from human demonstrations, integrates 
the dynamical system in real-time, and publishes the desired position and 
velocity to the QP controller. The orientation is maintained constant.

It dynamically loads configuration parameters from the shared YAML file 
within the prodmp_processing package.
"""

import rclpy
from rclpy.node import Node
import numpy as np
import os
import yaml
import math

from ament_index_python.packages import get_package_share_directory

# Assuming the messages are generated in this package
from triago_qp_msgs.msg import QpTarget, QpState
from visualization_msgs.msg import Marker



class ProDMPReferenceGenerator(Node):
    def __init__(self):
        super().__init__('prodmp_reference_generator')
        
        # 1. Parameter Management (Matching OfflineExtractorNode structure)
        self.load_yaml_parameters()
        
        # 2. Load ProDMP Model
        npz_path = os.path.join(self.data_dir, self.filename_val + ".npz")
        self.load_prodmp_model(npz_path)

        # 3. State Variables
        self.initialized = False
        self.start_pos = np.zeros(3)
        self.start_quat = np.array([0.0, 0.0, 0.0, 1.0]) # x, y, z, w
        self.current_pos = np.zeros(3)
        self.current_vel = np.zeros(3)
        
        # DMP Integration Variables
        self.t = 0.0
        self.s = 1.0 # Canonical phase variable starts at 1
        
        # 4. ROS 2 Communication
        self.pub_right = self.create_publisher(QpTarget, '/qp/target_state/left', 10)
        self.sub_ee = self.create_subscription(
            QpState, '/qp_debug/ee_real', self.ee_callback, 10)
        self.marker_pub = self.create_publisher(Marker, '/rviz/prodmp_target_marker', 1)

        # 5. Timer for Control Loop
        self.timer = self.create_timer(self.dt_val, self.timer_callback)
        self.get_logger().info("ProDMP Reference Generator initialized. Waiting for EE state...")

    @staticmethod
    def compute_rotation_matrix(n_d: np.ndarray, n: np.ndarray) -> np.ndarray:
        """ Rodrigues' rotation to align current direction to desired direction """
        dot_prod = np.clip(np.dot(n_d, n), -1.0, 1.0)
        theta = np.arccos(dot_prod)
        if np.isclose(theta, 0.0): return np.eye(3)
        if np.isclose(theta, np.pi): return -np.eye(3)
        k = np.cross(n_d, n)
        k_norm = np.linalg.norm(k)
        if k_norm < 1e-6: return np.eye(3)
        k = k / k_norm
        S_k = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        return np.eye(3) + np.sin(theta) * S_k + (1 - np.cos(theta)) * np.dot(S_k, S_k)


    def load_yaml_parameters(self):
        """
        Dynamically loads configuration from prodmp_params.yaml.
        Falls back to default parameters if YAML or specific keys are missing.
        """
        package_share_dir = get_package_share_directory('prodmp_processing')
        default_yaml_path = os.path.join(package_share_dir, 'config', 'prodmp_params.yaml')
        
        default_params = {}
        if os.path.exists(default_yaml_path):
            with open(default_yaml_path, 'r') as file:
                yaml_content = yaml.safe_load(file)
                try:
                    # Note: We look under the specific node name, or fallback to the offline one 
                    # if you prefer to share the exact same block in YAML.
                    # Ideally, your YAML should have a 'prodmp_reference_generator' block.
                    if 'prodmp_reference_generator' in yaml_content:
                        default_params = yaml_content['prodmp_reference_generator']['ros__parameters']
                    elif 'prodmp_offline_extractor' in yaml_content:
                        default_params = yaml_content['prodmp_offline_extractor']['ros__parameters']
                        self.get_logger().info("Using offline extractor params for reference generator.")
                        
                    self.get_logger().info(f"Loaded defaults from {default_yaml_path}")
                except KeyError:
                    self.get_logger().warn("YAML found, but missing node parameters. Using hardcoded defaults.")
        else:
            self.get_logger().warn(f"Config file not found at {default_yaml_path}. Using hardcoded defaults.")

        # Declare parameters with fallbacks from YAML
        self.declare_parameter('data_dir', default_params.get('data_dir', '/tmp/prodmp_data'))
        # Using output_filename to match your YAML, but keeping the internal variable name consistent
        self.declare_parameter('output_filename', default_params.get('output_filename', 'prodmp_extracted_data'))
        self.declare_parameter('alpha_z', default_params.get('alpha_z', 25.0))
        self.declare_parameter('alpha_s', default_params.get('alpha_s', 5.0))
        self.declare_parameter('dt', default_params.get('dt', 0.01))
        self.declare_parameter('num_basis', default_params.get('num_basis', 50))
        self.declare_parameter('basis_width', default_params.get('basis_width', 1.0))
        
        # Fetch the final values
        self.data_dir = self.get_parameter('data_dir').get_parameter_value().string_value
        self.filename_val = self.get_parameter('output_filename').get_parameter_value().string_value
        self.alpha_z = self.get_parameter('alpha_z').get_parameter_value().double_value
        self.alpha_s = self.get_parameter('alpha_s').get_parameter_value().double_value
        self.dt_val = self.get_parameter('dt').get_parameter_value().double_value
        self.num_basis = self.get_parameter('num_basis').get_parameter_value().integer_value
        self.overlap = self.get_parameter('basis_width').get_parameter_value().double_value
        
        # Derived parameter (critically damped system)
        self.beta_z = self.alpha_z / 4.0


    def load_prodmp_model(self, file_path: str):
        """
        Loads the extracted weights and dynamical system parameters.
        """
        try:
            if not os.path.exists(file_path):
                self.get_logger().error(f"File {file_path} not found. Cannot proceed without weights.")
                raise FileNotFoundError(f"Missing ProDMP weights file: {file_path}")
            
            data = np.load(file_path)
            self.mu_w = data['mu_w']
            self.tau = 2*float(data['tau_avg'])
            self.y0_nom = data['y0_nom']
            self.g_nom = data['g_nom']

            # Calculate RBF Centers (c) and Variances (h) based on the YAML parameters
            self.c = np.exp(-self.alpha_s * np.linspace(0, 1, self.num_basis))
            self.h = np.ones(self.num_basis) * self.num_basis / (self.overlap * self.c**2)
            
            self.get_logger().info(f"Successfully loaded ProDMP model from {file_path}")
            self.get_logger().info(f"Model properties: tau={self.tau:.2f}s, goal={self.g_nom}, start={self.y0_nom}, num_basis={self.num_basis}")
            
        except Exception as e:
            self.get_logger().error(f"Failed to load ProDMP: {str(e)}")
            raise e

    def ee_callback(self, msg: QpState):
        """
        Captures the initial state of the robot to anchor the start of the DMP.
        """
        if not self.initialized:
            self.start_pos = np.array([msg.ee_pose_left.position.x, msg.ee_pose_left.position.y, msg.ee_pose_left.position.z])
            self.start_quat = np.array([msg.ee_pose_left.orientation.x, msg.ee_pose_left.orientation.y, msg.ee_pose_left.orientation.z, msg.ee_pose_left.orientation.w])
            
            self.current_goal = np.array([0.4, 0.7,1.0]) # Define current goal (for now same as nominal, but can be updated)

            direction_nom = self.g_nom - self.y0_nom
            direction_curr = self.current_goal - self.start_pos
            
            self.gamma = np.linalg.norm(direction_curr) / np.linalg.norm(direction_nom)
            self.R = self.compute_rotation_matrix(direction_curr / np.linalg.norm(direction_curr), 
                                                 direction_nom / np.linalg.norm(direction_nom))
            
            # Initialize integration state
            self.current_pos = np.copy(self.start_pos)
            self.current_vel = np.zeros(3)
            
            self.initialized = True
            self.get_logger().info("Initial EE State Captured. Starting ProDMP execution.")

    def compute_forcing_term(self, s: float) -> np.ndarray:
        """
        Computes the nonlinear forcing term f(s) using Radial Basis Functions.
        """
        psi = np.exp(-self.h * (s - self.c)**2)
        sum_psi = np.sum(psi)
        if sum_psi < 1e-6:
            return np.zeros(3)
        
        # Spatial scaling term (Goal - Start)
        scaling = self.gamma * self.R 
        
        # Calculate f(s) for x, y, z
        f = np.zeros(3)
        for i in range(3):
                f[i] = (np.dot(psi, self.mu_w[i, :])) / sum_psi
        f_scaled = np.dot(scaling, f)
        return f_scaled

    def timer_callback(self):
        """
        Real-time control loop: integrates the canonical dynamical system and publishes targets.
        """
        if not self.initialized:
            return

        # 1. Update Canonical System (Time-decaying phase variable)
        self.s = np.exp(-(self.alpha_s / self.tau) * self.t)
        
        # 2. Evaluate Forcing Term
        f = self.compute_forcing_term(self.s)

        # 3. Integrate Transformation System (Euler Integration)
        accel = (self.alpha_z * (self.beta_z * (self.current_goal - self.current_pos) - self.current_vel) + f) / self.tau
        
        self.current_vel += accel * self.dt_val
        self.current_pos += (self.current_vel / self.tau) * self.dt_val
        
        # Advance time (allow system to settle after tau is reached)
        if self.t < self.tau * 2.0: 
            self.t += self.dt_val

        # 4. Publish Target Message
        self.publish_target()
        self.publish_marker()

    def publish_target(self):
        msg = QpTarget()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_footprint"
        
        msg.pose.position.x = float(self.current_pos[0])
        msg.pose.position.y = float(self.current_pos[1])
        msg.pose.position.z = float(self.current_pos[2])
        
        msg.pose.orientation.x = float(self.start_quat[0])
        msg.pose.orientation.y = float(self.start_quat[1])
        msg.pose.orientation.z = float(self.start_quat[2])
        msg.pose.orientation.w = float(self.start_quat[3])
        
        msg.twist.linear.x = float(self.current_vel[0])
        msg.twist.linear.y = float(self.current_vel[1])
        msg.twist.linear.z = float(self.current_vel[2])
        
        msg.twist.angular.x = 0.0
        msg.twist.angular.y = 0.0
        msg.twist.angular.z = 0.0
        
        msg.duration = self.tau
        self.pub_right.publish(msg)

    def publish_marker(self):
        marker = Marker()
        marker.header.frame_id = "base_link"
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "prodmp_target"
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = float(self.current_pos[0])
        marker.pose.position.y = float(self.current_pos[1])
        marker.pose.position.z = float(self.current_pos[2])
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.05
        marker.scale.y = 0.05
        marker.scale.z = 0.05
        marker.color.a = 1.0
        marker.color.r = 0.0
        marker.color.g = 0.5
        marker.color.b = 1.0 
        self.marker_pub.publish(marker)


def main(args=None):
    rclpy.init(args=args)
    node = ProDMPReferenceGenerator()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()