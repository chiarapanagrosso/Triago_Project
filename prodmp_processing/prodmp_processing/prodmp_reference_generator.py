#!/usr/bin/env python3

"""
prodmp_reference_generator.py

ROS 2 node that generates the autonomous Cartesian reference for one arm by
integrating a learned ProDMP in real time and publishing position/velocity
targets to the QP controller. Orientation is held constant.

This node delegates ALL ProDMP mathematics to ``prodmp_core.ProDMP`` so that the
basis functions, phase multiplier, spatial scaling and integration are guaranteed
to be identical to those used during offline training (prodmp_extractor) and
offline validation. This fixes the previous inconsistencies where the runtime
used a different RBF width, dropped the phase multiplier, doubled tau, and applied
the spatial rotation/scaling in the wrong convention.

Implementation follows Cai & Liu (2023):
  * f(s) = gamma R f_d(s)  (Eq. 5), gamma = ||g - x0|| / ||g_d - x0_d|| (Eq. 6),
    R rotates the nominal direction onto the current one.
  * tau^2 y_ddot = K (g - y) - D tau y_dot + f(s)  (Eq. 4).
"""

import os

import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node

from triago_qp_msgs.msg import QpState, QpTarget
from visualization_msgs.msg import Marker

try:
    from prodmp_processing.prodmp_core import ProDMP, ProDMPConfig, required_settle_time
except ImportError:  # pragma: no cover - standalone execution fallback
    from prodmp_core import ProDMP, ProDMPConfig, required_settle_time


class ProDMPReferenceGenerator(Node):
    def __init__(self):
        super().__init__('prodmp_reference_generator')

        self.load_yaml_parameters()

        # Load the learned model and build the ProDMP core with the SAME parameters.
        npz_path = os.path.join(self.data_dir, f"{self.filename_val}_{self.arm}.npz")
        self.load_prodmp_model(npz_path)
        self.core = ProDMP(ProDMPConfig(
            alpha_z=self.alpha_z, alpha_s=self.alpha_s,
            num_basis=self.num_basis, basis_width=self.overlap, dt=self.dt_val))

        # Integration state
        self.initialized = False
        self.start_pos = np.zeros(3)
        self.start_quat = np.array([0.0, 0.0, 0.0, 1.0])
        self.current_pos = np.zeros(3)
        self.current_vel = np.zeros(3)
        self.gamma = 1.0
        self.R = np.eye(3)
        self.tau = float(self.tau_avg)   # temporal scaling (no spurious doubling)
        self.settle_time = (self.settle_time_param if self.settle_time_param >= 0.0
                            else required_settle_time(self.alpha_s, self.tau, self.s_floor))
        self.t = 0.0

        # ROS interfaces. Topics depend on the configured arm so a second instance
        # can drive the other arm by simply changing the 'arm' parameter.
        ee_field = f"ee_pose_{self.arm}"
        self._ee_field = ee_field
        target_topic = f"/qp/target_state/{self.arm}"
        self.target_pub = self.create_publisher(QpTarget, target_topic, 10)
        self.marker_pub = self.create_publisher(Marker, f"/rviz/prodmp_target_marker_{self.arm}", 1)
        self.sub_ee = self.create_subscription(QpState, '/qp_debug/ee_real', self.ee_callback, 10)

        self.timer = self.create_timer(self.dt_val, self.timer_callback)
        self.get_logger().info(
            f"ProDMP reference generator ready for arm '{self.arm}' "
            f"(tau={self.tau:.2f}s, num_basis={self.num_basis}, publishing on {target_topic}). "
            f"Waiting for EE state on /qp_debug/ee_real ...")

    # ------------------------------------------------------------ parameters ---
    def load_yaml_parameters(self):
        """Load configuration from prodmp_params.yaml with hardcoded fallbacks."""
        default_params = {}
        try:
            package_share_dir = get_package_share_directory('prodmp_processing')
            default_yaml_path = os.path.join(package_share_dir, 'config', 'prodmp_params.yaml')
            if os.path.exists(default_yaml_path):
                with open(default_yaml_path, 'r') as file:
                    yaml_content = yaml.safe_load(file)
                if 'prodmp_reference_generator' in yaml_content:
                    default_params = yaml_content['prodmp_reference_generator']['ros__parameters']
                elif 'prodmp_offline_extractor' in yaml_content:
                    default_params = yaml_content['prodmp_offline_extractor']['ros__parameters']
        except Exception as exc:  # pragma: no cover
            self.get_logger().warn(f"Could not read YAML defaults: {exc}. Using hardcoded defaults.")

        self.declare_parameter('data_dir', default_params.get('data_dir', '/tmp/prodmp_data'))
        self.declare_parameter('output_filename', default_params.get('output_filename', 'prodmp_extracted_data'))
        # Defaults below match the cross-validated selection in
        # scripts/tune_prodmp_params.py / config/prodmp_params.yaml.
        self.declare_parameter('alpha_z', float(default_params.get('alpha_z', 30.0)))
        self.declare_parameter('alpha_s', float(default_params.get('alpha_s', 3.0)))
        self.declare_parameter('dt', float(default_params.get('dt', 0.01)))
        self.declare_parameter('num_basis', int(default_params.get('num_basis', 30)))
        self.declare_parameter('basis_width', float(default_params.get('basis_width', 1.0)))
        # Which arm this instance drives and where its reference is published.
        self.declare_parameter('arm', 'left')
        # Target goal for generalisation. Empty -> reproduce the trained nominal goal.
        self.declare_parameter('goal', [0.0, 0.0, 0.0])
        self.declare_parameter('use_nominal_goal', True)
        # If True, also scale time by gamma (paper sets tau = gamma); default keeps
        # the trained duration so the nominal task is reproduced exactly.
        self.declare_parameter('temporal_scaling_with_gamma', False)
        # Seconds to keep integrating after tau so the attractor settles on the goal.
        # -1 (default) auto-computes the minimum settle needed for the canonical
        # phase to decay below 's_floor' via prodmp_core.required_settle_time(),
        # which guarantees the goal-side covariance/forcing has actually vanished
        # regardless of alpha_s/tau, instead of relying on a fixed guess.
        self.declare_parameter('settle_time', float(default_params.get('settle_time', -1.0)))
        self.declare_parameter('s_floor', float(default_params.get('s_floor', 1e-4)))

        gp = self.get_parameter
        self.data_dir = gp('data_dir').get_parameter_value().string_value
        self.filename_val = gp('output_filename').get_parameter_value().string_value
        self.alpha_z = gp('alpha_z').get_parameter_value().double_value
        self.alpha_s = gp('alpha_s').get_parameter_value().double_value
        self.dt_val = gp('dt').get_parameter_value().double_value
        self.num_basis = gp('num_basis').get_parameter_value().integer_value
        self.overlap = gp('basis_width').get_parameter_value().double_value
        self.arm = gp('arm').get_parameter_value().string_value
        self.goal_param = np.array(gp('goal').get_parameter_value().double_array_value, dtype=float)
        self.use_nominal_goal = gp('use_nominal_goal').get_parameter_value().bool_value
        self.temporal_scaling_with_gamma = gp('temporal_scaling_with_gamma').get_parameter_value().bool_value
        self.settle_time_param = gp('settle_time').get_parameter_value().double_value
        self.s_floor = gp('s_floor').get_parameter_value().double_value
        self.beta_z = self.alpha_z / 4.0

        if self.arm not in ('left', 'right', 'head'):
            self.get_logger().warn(f"Unexpected arm '{self.arm}'; expected left/right/head.")

    def load_prodmp_model(self, file_path: str):
        if not os.path.exists(file_path):
            self.get_logger().error(f"ProDMP model not found at {file_path}.")
            raise FileNotFoundError(f"Missing ProDMP weights file: {file_path}")
        data = np.load(file_path)
        self.mu_w = data['mu_w']
        self.tau_avg = float(data['tau_avg'])     # use the trained duration directly
        self.y0_nom = data['y0_nom']
        self.g_nom = data['g_nom']
        self.get_logger().info(
            f"Loaded ProDMP model from {file_path}: tau_avg={self.tau_avg:.2f}s, "
            f"start={np.round(self.y0_nom, 3)}, goal={np.round(self.g_nom, 3)}")

    # --------------------------------------------------------------- runtime ---
    def ee_callback(self, msg: QpState):
        """Capture the initial EE pose for the configured arm to anchor the DMP."""
        if self.initialized:
            return
        pose = getattr(msg, self._ee_field)
        self.start_pos = np.array([pose.position.x, pose.position.y, pose.position.z])
        self.start_quat = np.array([pose.orientation.x, pose.orientation.y,
                                    pose.orientation.z, pose.orientation.w])

        # Choose the goal: trained nominal goal, or a user/perception-provided one.
        if self.use_nominal_goal or self.goal_param.shape[0] != 3 or np.allclose(self.goal_param, 0.0):
            self.current_goal = np.array(self.g_nom, dtype=float)
        else:
            self.current_goal = self.goal_param.copy()

        # Spatial generalisation (paper Eq. 5/6) computed by the shared core, so the
        # rotation direction (nominal -> current) and the relative magnitude gamma
        # are guaranteed consistent with training.
        self.gamma, self.R = self.core.spatial_scaling(
            self.start_pos, self.current_goal, self.y0_nom, self.g_nom)

        self.tau = self.gamma * self.tau_avg if self.temporal_scaling_with_gamma else self.tau_avg

        self.settle_time = (self.settle_time_param if self.settle_time_param >= 0.0
                            else required_settle_time(self.alpha_s, self.tau, self.s_floor))

        self.current_pos = np.copy(self.start_pos)
        self.current_vel = np.zeros(3)
        self.t = 0.0
        self.initialized = True
        self.get_logger().info(
            f"EE captured for arm '{self.arm}'. gamma={self.gamma:.3f}, goal={np.round(self.current_goal, 3)}, "
            f"tau={self.tau:.2f}s, settle_time={self.settle_time:.2f}s. Starting ProDMP execution.")

    def timer_callback(self):
        if not self.initialized:
            return

        # Phase (Eq. 3) and forcing term (Eq. 5/8) via the shared core.
        s = float(np.exp(-(self.alpha_s / self.tau) * self.t))
        f_d = self.core.basis(np.array([s]))[0] @ self.mu_w.T   # nominal-frame forcing (3,)
        f_real = self.gamma * (self.R @ f_d)

        # Transformation system (Eq. 4), integrated consistently with prodmp_core.rollout.
        K_gain = self.alpha_z * self.beta_z
        D_gain = self.alpha_z
        yddot = (K_gain * (self.current_goal - self.current_pos)
                 - D_gain * self.tau * self.current_vel + f_real) / (self.tau ** 2)
        self.current_vel = self.current_vel + yddot * self.dt_val
        self.current_pos = self.current_pos + self.current_vel * self.dt_val

        if self.t < self.tau + self.settle_time:
            self.t += self.dt_val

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
        self.target_pub.publish(msg)

    def publish_marker(self):
        marker = Marker()
        marker.header.frame_id = "base_footprint"
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = f"prodmp_target_{self.arm}"
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = float(self.current_pos[0])
        marker.pose.position.y = float(self.current_pos[1])
        marker.pose.position.z = float(self.current_pos[2])
        marker.pose.orientation.w = 1.0
        marker.scale.x = marker.scale.y = marker.scale.z = 0.05
        marker.color.a = 1.0
        marker.color.r = 0.0
        marker.color.g = 0.5
        marker.color.b = 1.0
        self.marker_pub.publish(marker)


def main(args=None):
    rclpy.init(args=args)
    node = ProDMPReferenceGenerator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
