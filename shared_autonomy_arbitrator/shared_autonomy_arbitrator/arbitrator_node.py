#!/usr/bin/env python3

"""
arbitrator_node.py

ROS 2 node implementing the adaptive authority allocation (shared autonomy
arbitration) from the paper, extended to run TWO PARALLEL arbitration
channels: one for linear/position motion and one for angular/orientation
motion. Both channels share a single nearest-point search on the learned
ProDMP trajectory distribution, but otherwise compute independent robot/human
confidences, Mahalanobis distances and authority weights (alpha), and blend
the ProDMP-vs-human command separately for linear and angular velocity.

This node lives in its own package (shared_autonomy_arbitrator), separate from
prodmp_processing, which stays dedicated to offline extraction and online
reference generation. This node depends on prodmp_processing only as a
LIBRARY (prodmp_core.ProDMP for the trajectory-distribution math, and the
quaternion helpers in prodmp_extractor), via a normal Python import - it does
NOT read prodmp_processing's config/prodmp_params.yaml. All parameters for
this node come from this package's own config/arbitrator_params.yaml,
declared as standard ROS 2 parameters and loaded the standard way (via a
--params-file on the launch Node(), see launch/arbitrator.launch.py), not by
manually parsing YAML in Python.

Arbitration law (applied identically to each channel, linear and angular):
  1. Find closest point j* on the mean trajectory. j* is found ONCE using a
     COMBINED position+orientation distance metric (see _find_nearest_point),
     so both channels index into the SAME phase-aligned point of the learned
     distribution.
  2. Robot confidence: C_R = -log(trace(Sigma_j*)).
  3. Mahalanobis distance: M_D(t) = sqrt((x_r - mu_t[j*])^T Sigma_t[j*]^{-1} (x_r - mu_t[j*])).
  4. Running average: M_Da(t) = (M_Da(t-1) * (T_f - 1) + M_D(t)) / T_f.
  5. Human confidence: C_H = exp(-M_Da(t) / q).
  6. Scale C_R to [-10, 10] -> C_Rs, scale C_H to [0, 0.5] -> C_Hs.
  7. alpha(t) = 0.5 * 1/(1 + exp(-C_Rs)) + C_Hs.
  8. Blend: v_cmd = alpha * v_prodmp + (1 - alpha) * v_human.

Linear channel operates on Cartesian position/velocity (meters). Angular
channel operates on rotation vectors (radians) relative to the model's
reference quaternion q0_nom, using the SAME ProDMP core/basis/phase as
position (a parallel 3-DOF system - see prodmp_reference_generator.py for the
same pattern used during rollout).

If the loaded model has no orientation data (has_orientation == False), the
angular channel degrades gracefully: alpha_ang is pinned to 1.0 (full ProDMP
autonomy on orientation, i.e. orientation held constant, matching the
previous behavior), and C_R_ang/C_H_ang are reported as 0.0.

Angular velocity source: prodmp_reference_generator.py publishes a genuine
spatial angular velocity on QpTarget.twist.angular (converted from its
internal rotation-vector-rate state via the SO(3) right Jacobian; see
prodmp_extractor.rotvec_rate_to_angular_velocity). This node reads that field
directly as v_prodmp_angular for the angular blend.

Topic wiring (shared-autonomy architecture):
  * ee_state_topic       (/qp_debug/ee_real, QpState)     -- current EE pose,
        used ONLY for the nearest-point search / Mahalanobis distance, NOT
        for the blended command itself.
  * human_target_topic   (/teleop/target_state/<arm>, QpTarget) -- the
        operator's full desired target (pose + twist), written by
        target_manager when running in teleop.mode='shared'. This REPLACES
        the old TwistStamped-only human_twist_topic: the operator's target
        now carries pose too, not just a velocity command, so both the
        position/orientation AND the linear/angular velocity are blended.
  * prodmp_target_topic  (/prodmp/target_state/<arm>, QpTarget) -- the raw
        ProDMP autonomous reference, written by prodmp_reference_generator.py
        (which no longer writes /qp/target_state/<arm> directly either).
  * blended_target_topic (/qp/target_state/<arm>, QpTarget) -- the FINAL
        blended command. The QP controller always listens on this topic
        regardless of mode, so this is the only node allowed to publish here
        while teleop.mode='shared' is active.

Pose blending: alpha weights the SAME way on pose as on velocity, so that
authority is consistent between the attractor target and its feedforward
velocity (blending velocity alone while always feeding the QP the ProDMP pose
would silently keep full positional authority with the robot regardless of
alpha). Position is linearly interpolated, orientation is spherically
interpolated (slerp), both using the per-channel alpha:
  p_cmd = alpha_lin * p_prodmp + (1 - alpha_lin) * p_human
  q_cmd = slerp(q_prodmp, q_human, 1 - alpha_ang)   (t=0 -> q_prodmp, t=1 -> q_human)
"""
from __future__ import annotations

import os

import numpy as np
import rclpy
from rclpy.node import Node

from std_msgs.msg import Float64, String
from triago_qp_msgs.msg import QpState, QpTarget

from prodmp_processing.prodmp_core import ProDMP, ProDMPConfig, required_settle_time
from prodmp_processing.prodmp_extractor import _quat_conjugate, _quat_multiply, _quat_to_rotvec


class SharedAutonomyArbitrator(Node):
    """Arbitrates between ProDMP autonomous reference and human operator input.

    Runs two parallel arbitration channels (linear/position and
    angular/orientation) that share a single combined nearest-point search
    but otherwise compute independent confidences and authority weights.
    """

    def __init__(self):
        super().__init__('shared_autonomy_arbitrator')

        self._declare_and_read_parameters()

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

        # Precompute mean trajectory and covariance along the trajectory.
        # n_steps is shared between the position and orientation
        # distributions so j* found on one is guaranteed to index validly
        # (and at the same point in time/phase) into the other.
        settle = required_settle_time(self.alpha_s, self.tau_avg, 1e-4)
        n_steps = int((self.tau_avg + settle) / self.dt) + 1
        _, self.mu_t, self.sigma_t = self.core.trajectory_distribution(
            self.mu_w, self.sigma_w, self.y0_nom, self.g_nom,
            self.tau_avg, n_steps=n_steps)
        # mu_t: (N, 3), sigma_t: (N, 3, 3)

        if self.has_orientation:
            _, self.mu_t_ori, self.sigma_t_ori = self.core.trajectory_distribution(
                self.mu_w_ori, self.sigma_w_ori, np.zeros(3), self.g_ori_nom,
                self.tau_avg, n_steps=n_steps)
            # mu_t_ori: (N, 3) rotation vectors relative to q0_nom, sigma_t_ori: (N, 3, 3)
        else:
            self.mu_t_ori = None
            self.sigma_t_ori = None

        self.get_logger().info(
            f"Precomputed trajectory distribution: {self.mu_t.shape[0]} points, "
            f"tau_avg={self.tau_avg:.2f}s, has_orientation={self.has_orientation}")

        # ------------------------------------------------------------------
        # State variables
        # ------------------------------------------------------------------
        self.ee_position = None  # Current EE position (3,)
        self.ee_rotvec = None  # Current EE rotation vector relative to q0_nom (3,)
        self.human_target = None  # Latest QpTarget from teleop (pose + twist)
        self.human_stamp = None  # Time of last human input
        self.prodmp_target = None  # Latest QpTarget from reference generator
        self.active_arm = None  # Currently active arm from virtuose

        # Linear channel state
        self.M_Da_lin = 0.0  # Running average of linear Mahalanobis distance
        self.alpha_lin = 1.0  # Linear authority weight (1 = full autonomy)

        # Angular channel state
        self.M_Da_ang = 0.0  # Running average of angular Mahalanobis distance
        self.alpha_ang = 1.0  # Angular authority weight (1 = full autonomy)

        # ------------------------------------------------------------------
        # ROS interfaces
        # ------------------------------------------------------------------
        # Subscribers
        self.sub_ee = self.create_subscription(
            QpState, self.ee_state_topic, self._ee_callback, 10)
        self.sub_human = self.create_subscription(
            QpTarget, self.human_target_topic, self._human_callback, 10)
        self.sub_prodmp = self.create_subscription(
            QpTarget, self.prodmp_target_topic, self._prodmp_callback, 10)
        self.sub_active_arm = self.create_subscription(
            String, self.active_arm_topic, self._active_arm_callback, 10)

        # Publishers
        self.pub_blended = self.create_publisher(QpTarget, self.blended_target_topic, 10)
        self.pub_alpha_lin = self.create_publisher(Float64, '/arbitrator/alpha_lin', 10)
        self.pub_alpha_ang = self.create_publisher(Float64, '/arbitrator/alpha_ang', 10)
        self.pub_C_R_lin = self.create_publisher(Float64, '/arbitrator/C_R_lin', 10)
        self.pub_C_H_lin = self.create_publisher(Float64, '/arbitrator/C_H_lin', 10)
        self.pub_C_R_ang = self.create_publisher(Float64, '/arbitrator/C_R_ang', 10)
        self.pub_C_H_ang = self.create_publisher(Float64, '/arbitrator/C_H_ang', 10)

        # Timer at the configured rate
        timer_period = 1.0 / self.rate_hz
        self.timer = self.create_timer(timer_period, self._timer_callback)

        self.get_logger().info(
            f"Shared autonomy arbitrator ready for arm '{self.arm}' at "
            f"{self.rate_hz:.0f} Hz. q_lin={self.q_lin}, q_ang={self.q_ang}, "
            f"T_f={self.T_f}, C_R_lin bounds=[{self.C_R_lin_min}, {self.C_R_lin_max}], "
            f"C_R_ang bounds=[{self.C_R_ang_min}, {self.C_R_ang_max}], "
            f"orientation_weight={self.orientation_weight}")

    # ------------------------------------------------------------------
    # Parameter loading
    # ------------------------------------------------------------------
    def _declare_and_read_parameters(self):
        """Declare and read all ROS 2 parameters for this node.

        Defaults here are only a last-resort fallback for running the node
        without a --params-file; in normal use, launch/arbitrator.launch.py
        loads config/arbitrator_params.yaml via the standard ROS 2
        parameters=[...] mechanism, so no manual YAML parsing is needed here
        (unlike prodmp_processing's nodes, which merge YAML anchors shared
        across multiple node sections in a single file).
        """
        # ProDMP model parameters (must match the model that was actually
        # trained/extracted by prodmp_processing for this arm).
        self.declare_parameter('data_dir', '/tmp/prodmp_data')
        self.declare_parameter('output_filename', 'prodmp_extracted_data')
        self.declare_parameter('alpha_z', 30.0)
        self.declare_parameter('alpha_s', 4.0)
        self.declare_parameter('num_basis', 700)
        self.declare_parameter('basis_width', 1.0)
        self.declare_parameter('dt', 0.1)
        self.declare_parameter('arm', 'right')

        # Topics
        self.declare_parameter('ee_state_topic', '/qp_debug/ee_real')
        # Full desired target (pose + twist) from teleop, written by
        # target_manager in teleop.mode='shared'. '' -> derived below as
        # /teleop/target_state/<arm> (matches target_manager's
        # topics.teleop_target_{left,right} default).
        self.declare_parameter('human_target_topic', '')
        self.declare_parameter('active_arm_topic', 'virtuose/active_arm')
        # Raw ProDMP reference, written by prodmp_reference_generator.py.
        # '' -> derived below as /prodmp/target_state/<arm> (matches that
        # node's target_topic default -- NEVER /qp/target_state/<arm>).
        self.declare_parameter('prodmp_target_topic', '')
        # Final blended command. The QP controller ALWAYS listens on
        # /qp/target_state/<arm>, so this must resolve there in teleop.mode=
        # 'shared'. '' -> derived below as /qp/target_state/<arm>.
        self.declare_parameter('blended_target_topic', '')

        # Arbitrator-specific parameters
        self.declare_parameter('rate_hz', 200.0)
        self.declare_parameter('human_input_timeout_s', 0.2)
        self.declare_parameter('q_lin', 15.0)
        self.declare_parameter('q_ang', 15.0)
        self.declare_parameter('T_f', 20)
        self.declare_parameter('C_R_lin_min', -5.0)
        self.declare_parameter('C_R_lin_max', 5.0)
        self.declare_parameter('C_R_ang_min', -5.0)
        self.declare_parameter('C_R_ang_max', 5.0)
        # Relative weight of the orientation term in the combined nearest-point
        # search. Position distance is in meters^2, orientation (rotation
        # vector) distance is in radians^2; this scales the latter before
        # summing, since the two are not naturally on the same scale.
        self.declare_parameter('orientation_weight', 1.0)

        gp = self.get_parameter
        # expanduser() defensively: "-p data_dir:=~/foo" is NOT expanded by
        # bash (tilde expansion only applies at the start of a shell word),
        # so a literal "~" would otherwise reach os.path.join()/os.path.exists()
        # unexpanded and fail to find the trained model.
        self.data_dir = os.path.expanduser(gp('data_dir').get_parameter_value().string_value)
        self.output_filename = gp('output_filename').get_parameter_value().string_value
        self.alpha_z = gp('alpha_z').get_parameter_value().double_value
        self.alpha_s = gp('alpha_s').get_parameter_value().double_value
        self.num_basis = gp('num_basis').get_parameter_value().integer_value
        self.basis_width = gp('basis_width').get_parameter_value().double_value
        self.dt = gp('dt').get_parameter_value().double_value
        self.arm = gp('arm').get_parameter_value().string_value

        self.ee_state_topic = gp('ee_state_topic').get_parameter_value().string_value
        human_target_topic = gp('human_target_topic').get_parameter_value().string_value
        self.human_target_topic = human_target_topic or f'/teleop/target_state/{self.arm}'
        self.active_arm_topic = gp('active_arm_topic').get_parameter_value().string_value
        prodmp_target_topic = gp('prodmp_target_topic').get_parameter_value().string_value
        self.prodmp_target_topic = prodmp_target_topic or f'/prodmp/target_state/{self.arm}'
        blended_target_topic = gp('blended_target_topic').get_parameter_value().string_value
        self.blended_target_topic = blended_target_topic or f'/qp/target_state/{self.arm}'

        self.rate_hz = gp('rate_hz').get_parameter_value().double_value
        self.human_input_timeout_s = gp('human_input_timeout_s').get_parameter_value().double_value
        self.q_lin = gp('q_lin').get_parameter_value().double_value
        self.q_ang = gp('q_ang').get_parameter_value().double_value
        self.T_f = gp('T_f').get_parameter_value().integer_value
        self.C_R_lin_min = gp('C_R_lin_min').get_parameter_value().double_value
        self.C_R_lin_max = gp('C_R_lin_max').get_parameter_value().double_value
        self.C_R_ang_min = gp('C_R_ang_min').get_parameter_value().double_value
        self.C_R_ang_max = gp('C_R_ang_max').get_parameter_value().double_value
        self.orientation_weight = gp('orientation_weight').get_parameter_value().double_value

    def _load_model(self, file_path: str):
        """Load the ProDMP .npz model file (position, plus orientation if present)."""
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

        # Orientation DMP data (optional - mirrors prodmp_reference_generator.py's
        # load_prodmp_model). If absent, the angular channel degrades gracefully.
        self.has_orientation = ('mu_w_ori' in data.files and 'q0_nom' in data.files
                                and 'g_ori_nom' in data.files)
        if self.has_orientation:
            self.mu_w_ori = data['mu_w_ori']
            self.sigma_w_ori = data['sigma_w_ori'] if 'sigma_w_ori' in data.files else None
            self.q0_nom = data['q0_nom']
            self.g_ori_nom = data['g_ori_nom']
            if self.sigma_w_ori is None:
                self.get_logger().warn(
                    "Model has mu_w_ori but no sigma_w_ori - disabling angular channel.")
                self.has_orientation = False
                self.mu_w_ori = None
                self.sigma_w_ori = None
                self.q0_nom = None
                self.g_ori_nom = None
        else:
            self.mu_w_ori = None
            self.sigma_w_ori = None
            self.q0_nom = None
            self.g_ori_nom = None

        self.get_logger().info(
            f"Loaded ProDMP model from {file_path}: tau_avg={self.tau_avg:.2f}s, "
            f"mu_w shape={self.mu_w.shape}, sigma_w shape={self.sigma_w.shape}, "
            f"has_orientation={self.has_orientation}")

    # ------------------------------------------------------------------
    # Subscriber callbacks
    # ------------------------------------------------------------------
    def _ee_callback(self, msg: QpState):
        """Update current end-effector position (and rotation vector) from QpState."""
        ee_field = f"ee_pose_{self.arm}"
        pose = getattr(msg, ee_field)
        self.ee_position = np.array([
            pose.position.x, pose.position.y, pose.position.z])

        if self.has_orientation:
            q_current = np.array([
                pose.orientation.x, pose.orientation.y,
                pose.orientation.z, pose.orientation.w])
            q0_inv = _quat_conjugate(self.q0_nom)
            q_rel = _quat_multiply(q0_inv, q_current)
            self.ee_rotvec = _quat_to_rotvec(q_rel)

    def _human_callback(self, msg: QpTarget):
        """Store the latest full human-desired target (pose + twist)."""
        self.human_target = msg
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

    def _find_nearest_point(self, x_r: np.ndarray, rv_r: np.ndarray = None) -> int:
        """Find the index of the closest point on the mean trajectory to x_r.

        Combines position and orientation into a single distance metric,
        weighted by ``orientation_weight`` (position is meters, orientation
        is a rotation-vector in radians, so they are not naturally on the
        same scale). Falls back to position-only search if orientation data
        is unavailable.
        """
        diffs = self.mu_t - x_r[None, :]  # (N, 3)
        pos_dist_sq = np.sum(diffs ** 2, axis=1)  # (N,)

        if self.has_orientation and rv_r is not None:
            diffs_ori = self.mu_t_ori - rv_r[None, :]  # (N, 3)
            ori_dist_sq = np.sum(diffs_ori ** 2, axis=1)  # (N,)
            combined_dist_sq = pos_dist_sq + self.orientation_weight * ori_dist_sq
            return int(np.argmin(combined_dist_sq))

        return int(np.argmin(pos_dist_sq))

    def _compute_robot_confidence(self, sigma_j: np.ndarray) -> float:
        """C_R = -log(trace(Sigma_j*)). Generic over the 3x3 covariance passed in."""
        trace_val = np.trace(sigma_j)
        # Clamp to avoid log(0)
        trace_val = max(trace_val, 1e-20)
        return -np.log(trace_val)

    def _compute_mahalanobis_distance(self, x: np.ndarray, mu_j: np.ndarray,
                                      sigma_j: np.ndarray) -> float:
        """M_D = sqrt((x - mu_j*)^T Sigma_j*^{-1} (x - mu_j*)).

        Generic over position (meters) or rotation-vector (radians) inputs -
        caller supplies the matching mu_j/sigma_j slice.
        """
        diff = x - mu_j  # (3,)
        # Regularize for inversion stability
        sigma_reg = sigma_j + 1e-10 * np.eye(3)
        try:
            sigma_inv = np.linalg.inv(sigma_reg)
        except np.linalg.LinAlgError:
            # Fallback: use pseudo-inverse
            sigma_inv = np.linalg.pinv(sigma_reg)
        m_d_sq = float(diff @ sigma_inv @ diff)
        return np.sqrt(max(m_d_sq, 0.0))

    def _scale_C_R(self, C_R: float, C_R_min: float, C_R_max: float) -> float:
        """Scale C_R from [C_R_min, C_R_max] to [-10, 10]."""
        # Linear mapping
        if C_R_max <= C_R_min:
            return 0.0
        normalized = (C_R - C_R_min) / (C_R_max - C_R_min)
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

    @staticmethod
    def _slerp(q0: np.ndarray, q1: np.ndarray, ratio: float) -> np.ndarray:
        """Spherical linear interpolation between two (x, y, z, w) quaternions.

        ratio=0 -> q0, ratio=1 -> q1. Takes the shortest path (flips q1 if the
        dot product is negative) and falls back to linear interpolation +
        renormalisation when q0, q1 are nearly parallel to avoid division by
        a near-zero sin(theta).
        """
        n0, n1 = np.linalg.norm(q0), np.linalg.norm(q1)
        if n0 < 1e-9 or n1 < 1e-9:
            return q0
        q0n, q1n = q0 / n0, q1 / n1
        dot = np.dot(q0n, q1n)
        if dot < 0.0:
            q1n, dot = -q1n, -dot
        if dot > 0.9995:
            result = q0n + ratio * (q1n - q0n)
            return result / np.linalg.norm(result)
        theta = np.arccos(np.clip(dot, -1.0, 1.0))
        return (np.sin((1.0 - ratio) * theta) * q0n + np.sin(ratio * theta) * q1n) / np.sin(theta)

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
        rv_r = self.ee_rotvec if self.has_orientation else None

        # Step 1: Find closest point on mean trajectory using the COMBINED
        # position+orientation metric. Both channels use this SAME j_star.
        j_star = self._find_nearest_point(x_r, rv_r)

        # Check if human input is active (shared by both channels)
        human_active = self._is_human_input_active()

        # --------------------------------------------------------------
        # Linear (position) channel
        # --------------------------------------------------------------
        C_R_lin = self._compute_robot_confidence(self.sigma_t[j_star])

        if human_active:
            M_D_lin = self._compute_mahalanobis_distance(
                x_r, self.mu_t[j_star], self.sigma_t[j_star])
            self.M_Da_lin = (self.M_Da_lin * (self.T_f - 1) + M_D_lin) / self.T_f
            C_H_lin = np.exp(-self.M_Da_lin / self.q_lin)
            C_Rs_lin = self._scale_C_R(C_R_lin, self.C_R_lin_min, self.C_R_lin_max)
            C_Hs_lin = self._scale_C_H(C_H_lin)
            self.alpha_lin = self._compute_alpha(C_Rs_lin, C_Hs_lin)
        else:
            self.alpha_lin = 1.0
            self.M_Da_lin = 0.0
            C_H_lin = 0.0

        # --------------------------------------------------------------
        # Angular (orientation) channel - mirrors the linear channel exactly,
        # using the orientation trajectory distribution at the SAME j_star.
        # --------------------------------------------------------------
        if self.has_orientation:
            C_R_ang = self._compute_robot_confidence(self.sigma_t_ori[j_star])

            if human_active:
                M_D_ang = self._compute_mahalanobis_distance(
                    rv_r, self.mu_t_ori[j_star], self.sigma_t_ori[j_star])
                self.M_Da_ang = (self.M_Da_ang * (self.T_f - 1) + M_D_ang) / self.T_f
                C_H_ang = np.exp(-self.M_Da_ang / self.q_ang)
                C_Rs_ang = self._scale_C_R(C_R_ang, self.C_R_ang_min, self.C_R_ang_max)
                C_Hs_ang = self._scale_C_H(C_H_ang)
                self.alpha_ang = self._compute_alpha(C_Rs_ang, C_Hs_ang)
            else:
                self.alpha_ang = 1.0
                self.M_Da_ang = 0.0
                C_H_ang = 0.0
        else:
            # No orientation model - hold orientation at full ProDMP autonomy
            # (matches the previous "orientation held constant" behavior).
            C_R_ang = 0.0
            C_H_ang = 0.0
            self.alpha_ang = 1.0

        # --------------------------------------------------------------
        # Step 8: Blend linear and angular velocities AND pose SEPARATELY
        # (per-channel), using the SAME alpha_lin/alpha_ang as the twist
        # blend so authority over the attractor target and its feedforward
        # velocity stay consistent (see module docstring "Pose blending").
        # --------------------------------------------------------------
        v_prodmp_linear = np.array([
            self.prodmp_target.twist.linear.x,
            self.prodmp_target.twist.linear.y,
            self.prodmp_target.twist.linear.z])
        p_prodmp = np.array([
            self.prodmp_target.pose.position.x,
            self.prodmp_target.pose.position.y,
            self.prodmp_target.pose.position.z])
        q_prodmp = np.array([
            self.prodmp_target.pose.orientation.x,
            self.prodmp_target.pose.orientation.y,
            self.prodmp_target.pose.orientation.z,
            self.prodmp_target.pose.orientation.w])

        # prodmp_reference_generator.py publishes a genuine spatial angular
        # velocity here (converted from its internal rotation-vector rate via
        # the SO(3) right Jacobian), so this is a real ProDMP angular command.
        v_prodmp_angular = np.array([
            self.prodmp_target.twist.angular.x,
            self.prodmp_target.twist.angular.y,
            self.prodmp_target.twist.angular.z])

        if human_active and self.human_target is not None:
            v_human_linear = np.array([
                self.human_target.twist.linear.x,
                self.human_target.twist.linear.y,
                self.human_target.twist.linear.z])
            v_human_angular = np.array([
                self.human_target.twist.angular.x,
                self.human_target.twist.angular.y,
                self.human_target.twist.angular.z])
            p_human = np.array([
                self.human_target.pose.position.x,
                self.human_target.pose.position.y,
                self.human_target.pose.position.z])
            q_human = np.array([
                self.human_target.pose.orientation.x,
                self.human_target.pose.orientation.y,
                self.human_target.pose.orientation.z,
                self.human_target.pose.orientation.w])
        else:
            v_human_linear = np.zeros(3)
            v_human_angular = np.zeros(3)
            p_human = p_prodmp
            q_human = q_prodmp

        v_cmd_linear = self.alpha_lin * v_prodmp_linear + (1.0 - self.alpha_lin) * v_human_linear
        v_cmd_angular = self.alpha_ang * v_prodmp_angular + (1.0 - self.alpha_ang) * v_human_angular

        # Position: linear interpolation, weighted the same as the linear
        # velocity blend (alpha_lin=1 -> full ProDMP position authority).
        p_cmd = self.alpha_lin * p_prodmp + (1.0 - self.alpha_lin) * p_human
        # Orientation: spherical interpolation, weighted the same as the
        # angular velocity blend (alpha_ang=1 -> full ProDMP orientation
        # authority). _slerp's ratio t=0 returns q_prodmp, t=1 returns q_human.
        q_cmd = self._slerp(q_prodmp, q_human, 1.0 - self.alpha_ang)

        # Publish blended target
        blended_msg = QpTarget()
        blended_msg.header.stamp = self.get_clock().now().to_msg()
        blended_msg.header.frame_id = "base_footprint"
        blended_msg.pose.position.x = float(p_cmd[0])
        blended_msg.pose.position.y = float(p_cmd[1])
        blended_msg.pose.position.z = float(p_cmd[2])
        blended_msg.pose.orientation.x = float(q_cmd[0])
        blended_msg.pose.orientation.y = float(q_cmd[1])
        blended_msg.pose.orientation.z = float(q_cmd[2])
        blended_msg.pose.orientation.w = float(q_cmd[3])
        blended_msg.twist.linear.x = float(v_cmd_linear[0])
        blended_msg.twist.linear.y = float(v_cmd_linear[1])
        blended_msg.twist.linear.z = float(v_cmd_linear[2])
        blended_msg.twist.angular.x = float(v_cmd_angular[0])
        blended_msg.twist.angular.y = float(v_cmd_angular[1])
        blended_msg.twist.angular.z = float(v_cmd_angular[2])
        blended_msg.duration = self.prodmp_target.duration
        self.pub_blended.publish(blended_msg)

        # Publish debug topics
        self._publish_float(self.pub_alpha_lin, self.alpha_lin)
        self._publish_float(self.pub_alpha_ang, self.alpha_ang)
        self._publish_float(self.pub_C_R_lin, C_R_lin)
        self._publish_float(self.pub_C_H_lin, C_H_lin)
        self._publish_float(self.pub_C_R_ang, C_R_ang)
        self._publish_float(self.pub_C_H_ang, C_H_ang)

    @staticmethod
    def _publish_float(publisher, value: float):
        msg = Float64()
        msg.data = float(value)
        publisher.publish(msg)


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
