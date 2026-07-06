#!/usr/bin/env python3

"""
arbitrator_node.py

ROS 2 node implementing the adaptive authority allocation (shared autonomy
arbitration) from the paper. Blends the ProDMP autonomous reference with the
human operator's twist command using a confidence-based weighting scheme.

Arbitration law:
  1. Find closest point j* on ProDMP mean trajectory to current EE position.
  2. Robot confidence: C_R = -log(trace(Sigma_j*)).
  3. Mahalanobis distance: M_D(t) = sqrt((x_r - mu_t[j*])^T Sigma_t[j*]^{-1} (x_r - mu_t[j*])).
  4. Running average: M_Da(t) = (M_Da(t-1) * (T_f - 1) + M_D(t)) / T_f.
  5. Human confidence: C_H = exp(-M_Da(t) / q).
  6. Scale C_R to [-10, 10] -> C_Rs, scale C_H to [0, 0.5] -> C_Hs.
  7. alpha(t) = 0.5 * 1/(1 + exp(-C_Rs)) + C_Hs.
  8. Blend: v_cmd = alpha * v_prodmp + (1 - alpha) * v_human.
"""
from __future__ import annotations

import os

import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node

from geometry_msgs.msg import TwistStamped
from std_msgs.msg import Float64, String
from triago_qp_msgs.msg import QpState, QpTarget

try:
    from prodmp_processing.prodmp_core import ProDMP, ProDMPConfig, required_settle_time
except ImportError:  # pragma: no cover - standalone execution fallback
    from prodmp_core import ProDMP, ProDMPConfig, required_settle_time


class SharedAutonomyArbitrator(Node):
    """Arbitrates between ProDMP autonomous reference and human operator input."""

    def __init__(self):
        super().__init__('prodmp_arbitrator')

        self._load_yaml_parameters()

        # ------------------------------------------------------------------
        # Load ProDMP model and precompute trajectory distribution
        # ------------------------------------------------------------------
        npz_path = os.path.join(
            self.data_dir, self.arm,
            f"{self.output_filename}_{self.arm}.npz")
        self._load_model(npz_path)

        self.core = ProDMP(ProDMPConfig(
            alpha_z=self.alpha_z,
            alpha_s=self.alpha_s,
            num_basis=self.num_basis,
            basis_width=self.basis_width,
            dt=self.dt))

        # Precompute mean trajectory and covariance along the trajectory
        settle = required_settle_time(self.alpha_s, self.tau_avg, 1e-4)
        n_steps = int((self.tau_avg + settle) / self.dt) + 1
        _, self.mu_t, self.sigma_t = self.core.trajectory_distribution(
            self.mu_w, self.sigma_w, self.y0_nom, self.g_nom,
            self.tau_avg, n_steps=n_steps)
        # mu_t: (N, 3), sigma_t: (N, 3, 3)

        self.get_logger().info(
            f"Precomputed trajectory distribution: {self.mu_t.shape[0]} points, "
            f"tau_avg={self.tau_avg:.2f}s")

        # ------------------------------------------------------------------
        # State variables
        # ------------------------------------------------------------------
        self.ee_position = None  # Current EE position (3,)
        self.human_twist = np.zeros(3)  # Latest human linear velocity command
        self.human_stamp = None  # Time of last human input
        self.prodmp_target = None  # Latest QpTarget from reference generator
        self.active_arm = None  # Currently active arm from virtuose
        self.M_Da = 0.0  # Running average of Mahalanobis distance
        self.alpha = 1.0  # Authority weight (1 = full autonomy)

        # ------------------------------------------------------------------
        # ROS interfaces
        # ------------------------------------------------------------------
        # Subscribers
        self.sub_ee = self.create_subscription(
            QpState, '/qp_debug/ee_real', self._ee_callback, 10)
        self.sub_human = self.create_subscription(
            TwistStamped, 'haption/twist_cmd', self._human_callback, 10)
        self.sub_prodmp = self.create_subscription(
            QpTarget, f'/qp/target_state/{self.arm}', self._prodmp_callback, 10)
        self.sub_active_arm = self.create_subscription(
            String, 'virtuose/active_arm', self._active_arm_callback, 10)

        # Publishers
        self.pub_blended = self.create_publisher(
            QpTarget, f'/qp/blended_target/{self.arm}', 10)
        self.pub_alpha = self.create_publisher(Float64, '/arbitrator/alpha', 10)
        self.pub_C_R = self.create_publisher(Float64, '/arbitrator/C_R', 10)
        self.pub_C_H = self.create_publisher(Float64, '/arbitrator/C_H', 10)

        # Timer at the configured rate
        timer_period = 1.0 / self.rate_hz
        self.timer = self.create_timer(timer_period, self._timer_callback)

        self.get_logger().info(
            f"Shared autonomy arbitrator ready for arm '{self.arm}' at "
            f"{self.rate_hz:.0f} Hz. q={self.q}, T_f={self.T_f}, "
            f"C_R bounds=[{self.C_R_min}, {self.C_R_max}]")

    # ------------------------------------------------------------------
    # Parameter loading
    # ------------------------------------------------------------------
    def _load_yaml_parameters(self):
        """Load configuration from prodmp_params.yaml (prodmp_arbitrator section)."""
        default_params = {}
        try:
            package_share_dir = get_package_share_directory('prodmp_processing')
            yaml_path = os.path.join(package_share_dir, 'config', 'prodmp_params.yaml')
            if os.path.exists(yaml_path):
                with open(yaml_path, 'r') as f:
                    yaml_content = yaml.safe_load(f)
                if 'prodmp_arbitrator' in yaml_content:
                    default_params = yaml_content['prodmp_arbitrator']['ros__parameters']
                elif 'prodmp_reference_generator' in yaml_content:
                    # Fallback to reference generator params for shared params
                    default_params = yaml_content['prodmp_reference_generator']['ros__parameters']
        except Exception as exc:  # pragma: no cover
            self.get_logger().warn(
                f"Could not read YAML defaults: {exc}. Using hardcoded defaults.")

        # Shared ProDMP parameters (same as reference generator)
        self.declare_parameter('data_dir', default_params.get('data_dir', '/tmp/prodmp_data'))
        self.declare_parameter('output_filename', default_params.get('output_filename', 'prodmp_extracted_data'))
        self.declare_parameter('alpha_z', float(default_params.get('alpha_z', 30.0)))
        self.declare_parameter('alpha_s', float(default_params.get('alpha_s', 4.0)))
        self.declare_parameter('num_basis', int(default_params.get('num_basis', 700)))
        self.declare_parameter('basis_width', float(default_params.get('basis_width', 1.0)))
        self.declare_parameter('dt', float(default_params.get('dt', 0.1)))
        self.declare_parameter('arm', default_params.get('arm', 'right'))

        # Arbitrator-specific parameters
        self.declare_parameter('rate_hz', float(default_params.get('rate_hz', 200.0)))
        self.declare_parameter('human_input_timeout_s', float(default_params.get('human_input_timeout_s', 0.2)))
        self.declare_parameter('q', float(default_params.get('q', 15.0)))
        self.declare_parameter('T_f', int(default_params.get('T_f', 20)))
        self.declare_parameter('C_R_min', float(default_params.get('C_R_min', -5.0)))
        self.declare_parameter('C_R_max', float(default_params.get('C_R_max', 5.0)))

        gp = self.get_parameter
        self.data_dir = os.path.expanduser(gp('data_dir').get_parameter_value().string_value)
        self.output_filename = gp('output_filename').get_parameter_value().string_value
        self.alpha_z = gp('alpha_z').get_parameter_value().double_value
        self.alpha_s = gp('alpha_s').get_parameter_value().double_value
        self.num_basis = gp('num_basis').get_parameter_value().integer_value
        self.basis_width = gp('basis_width').get_parameter_value().double_value
        self.dt = gp('dt').get_parameter_value().double_value
        self.arm = gp('arm').get_parameter_value().string_value
        self.rate_hz = gp('rate_hz').get_parameter_value().double_value
        self.human_input_timeout_s = gp('human_input_timeout_s').get_parameter_value().double_value
        self.q = gp('q').get_parameter_value().double_value
        self.T_f = gp('T_f').get_parameter_value().integer_value
        self.C_R_min = gp('C_R_min').get_parameter_value().double_value
        self.C_R_max = gp('C_R_max').get_parameter_value().double_value

    def _load_model(self, file_path: str):
        """Load the ProDMP .npz model file."""
        if not os.path.exists(file_path):
            self.get_logger().error(f"ProDMP model not found at {file_path}.")
            raise FileNotFoundError(f"Missing ProDMP weights file: {file_path}")
        data = np.load(file_path)
        self.mu_w = data['mu_w']  # (3, num_basis)
        self.sigma_w = data['sigma_w'] if 'sigma_w' in data.files else None
        self.tau_avg = float(data['tau_avg'])
        self.y0_nom = data['y0_nom']
        self.g_nom = data['g_nom']

        if self.sigma_w is None:
            self.get_logger().error(
                "Model does not contain sigma_w. Arbitrator requires covariance.")
            raise ValueError("sigma_w missing from model - cannot compute arbitration.")

        self.get_logger().info(
            f"Loaded ProDMP model from {file_path}: tau_avg={self.tau_avg:.2f}s, "
            f"mu_w shape={self.mu_w.shape}, sigma_w shape={self.sigma_w.shape}")

    # ------------------------------------------------------------------
    # Subscriber callbacks
    # ------------------------------------------------------------------
    def _ee_callback(self, msg: QpState):
        """Update current end-effector position from QpState."""
        ee_field = f"ee_pose_{self.arm}"
        pose = getattr(msg, ee_field)
        self.ee_position = np.array([
            pose.position.x, pose.position.y, pose.position.z])

    def _human_callback(self, msg: TwistStamped):
        """Update human twist command."""
        self.human_twist = np.array([
            msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z])
        self.human_stamp = self.get_clock().now()

    def _prodmp_callback(self, msg: QpTarget):
        """Store the latest ProDMP reference target."""
        self.prodmp_target = msg

    def _active_arm_callback(self, msg: String):
        """Track which arm the operator is currently controlling."""
        self.active_arm = msg.data

    # ------------------------------------------------------------------
    # Arbitration logic
    # ------------------------------------------------------------------
    def _is_human_input_active(self) -> bool:
        """Check if human input is recent enough to be considered active."""
        if self.human_stamp is None:
            return False
        elapsed = (self.get_clock().now() - self.human_stamp).nanoseconds * 1e-9
        return elapsed < self.human_input_timeout_s

    def _find_nearest_point(self, x_r: np.ndarray) -> int:
        """Find the index of the closest point on the mean trajectory to x_r."""
        diffs = self.mu_t - x_r[None, :]  # (N, 3)
        dists_sq = np.sum(diffs ** 2, axis=1)  # (N,)
        return int(np.argmin(dists_sq))

    def _compute_robot_confidence(self, j_star: int) -> float:
        """C_R = -log(trace(Sigma_j*))"""
        trace_val = np.trace(self.sigma_t[j_star])
        # Clamp to avoid log(0)
        trace_val = max(trace_val, 1e-20)
        return -np.log(trace_val)

    def _compute_mahalanobis_distance(self, x_r: np.ndarray, j_star: int) -> float:
        """M_D = sqrt((x_r - mu_j*)^T Sigma_j*^{-1} (x_r - mu_j*))"""
        diff = x_r - self.mu_t[j_star]  # (3,)
        sigma_j = self.sigma_t[j_star]  # (3, 3)
        # Regularize for inversion stability
        sigma_reg = sigma_j + 1e-10 * np.eye(3)
        try:
            sigma_inv = np.linalg.inv(sigma_reg)
        except np.linalg.LinAlgError:
            # Fallback: use pseudo-inverse
            sigma_inv = np.linalg.pinv(sigma_reg)
        m_d_sq = float(diff @ sigma_inv @ diff)
        return np.sqrt(max(m_d_sq, 0.0))

    def _scale_C_R(self, C_R: float) -> float:
        """Scale C_R from [C_R_min, C_R_max] to [-10, 10]."""
        # Linear mapping
        if self.C_R_max <= self.C_R_min:
            return 0.0
        normalized = (C_R - self.C_R_min) / (self.C_R_max - self.C_R_min)
        # Clamp to [0, 1] before scaling
        normalized = max(0.0, min(1.0, normalized))
        return normalized * 20.0 - 10.0  # Map [0,1] -> [-10, 10]

    def _scale_C_H(self, C_H: float) -> float:
        """Scale C_H from [0, 1] to [0, 0.5]."""
        return max(0.0, min(0.5, C_H * 0.5))

    def _compute_alpha(self, C_Rs: float, C_Hs: float) -> float:
        """alpha(t) = 0.5 * 1/(1 + exp(-C_Rs)) + C_Hs"""
        sigmoid = 1.0 / (1.0 + np.exp(-C_Rs))
        return 0.5 * sigmoid + C_Hs

    def _timer_callback(self):
        """Main arbitration loop running at rate_hz."""
        # Need EE position and ProDMP target to operate
        if self.ee_position is None or self.prodmp_target is None:
            return

        # Only blend when active arm matches configured arm
        if self.active_arm is not None and self.active_arm != self.arm:
            # Not our arm - pass through ProDMP target unmodified
            self.pub_blended.publish(self.prodmp_target)
            return

        x_r = self.ee_position

        # Step 1: Find closest point on mean trajectory
        j_star = self._find_nearest_point(x_r)

        # Step 2: Robot confidence
        C_R = self._compute_robot_confidence(j_star)

        # Check if human input is active
        human_active = self._is_human_input_active()

        if human_active:
            # Step 3: Mahalanobis distance
            M_D = self._compute_mahalanobis_distance(x_r, j_star)

            # Step 4: Running average
            self.M_Da = (self.M_Da * (self.T_f - 1) + M_D) / self.T_f

            # Step 5: Human confidence
            C_H = np.exp(-self.M_Da / self.q)

            # Step 6: Scale C_R and C_H
            C_Rs = self._scale_C_R(C_R)
            C_Hs = self._scale_C_H(C_H)

            # Step 7: Compute alpha
            self.alpha = self._compute_alpha(C_Rs, C_Hs)
        else:
            # No human input - fall back to pure autonomy
            self.alpha = 1.0
            self.M_Da = 0.0
            C_H = 0.0

        # Step 8: Blend velocities
        # ProDMP velocity from the reference generator target
        v_prodmp = np.array([
            self.prodmp_target.twist.linear.x,
            self.prodmp_target.twist.linear.y,
            self.prodmp_target.twist.linear.z])

        v_human = self.human_twist if human_active else np.zeros(3)

        v_cmd = self.alpha * v_prodmp + (1.0 - self.alpha) * v_human

        # Publish blended target
        blended_msg = QpTarget()
        blended_msg.header.stamp = self.get_clock().now().to_msg()
        blended_msg.header.frame_id = "base_footprint"
        # Use ProDMP pose as the position reference (blending is on velocity)
        blended_msg.pose = self.prodmp_target.pose
        blended_msg.twist.linear.x = float(v_cmd[0])
        blended_msg.twist.linear.y = float(v_cmd[1])
        blended_msg.twist.linear.z = float(v_cmd[2])
        # Pass through angular velocity from ProDMP target
        blended_msg.twist.angular.x = self.prodmp_target.twist.angular.x
        blended_msg.twist.angular.y = self.prodmp_target.twist.angular.y
        blended_msg.twist.angular.z = self.prodmp_target.twist.angular.z
        blended_msg.duration = self.prodmp_target.duration
        self.pub_blended.publish(blended_msg)

        # Publish debug topics
        alpha_msg = Float64()
        alpha_msg.data = float(self.alpha)
        self.pub_alpha.publish(alpha_msg)

        cr_msg = Float64()
        cr_msg.data = float(C_R)
        self.pub_C_R.publish(cr_msg)

        ch_msg = Float64()
        ch_msg.data = float(C_H)
        self.pub_C_H.publish(ch_msg)


def main(args=None):
    rclpy.init(args=args)
    node = SharedAutonomyArbitrator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
