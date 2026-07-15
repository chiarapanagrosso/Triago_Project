#!/usr/bin/env python3

"""
prodmp_reference_generator.py

ROS 2 node that generates the autonomous Cartesian reference for one arm by
integrating a learned ProDMP in real time and publishing position/velocity
targets to the QP controller. If the loaded model has an orientation DMP
(mu_w_ori/q0_nom/g_ori_nom in the .npz), orientation is integrated as a
parallel 3-DOF system in rotation-vector space and published as a genuine
quaternion + angular velocity; otherwise orientation is held constant at the
captured start pose.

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

Orientation angular velocity: the orientation DMP integrates a rotation-vector
RATE (rv_dot), which is NOT itself an angular velocity - the exponential map
q(t) = q0 * exp(rv(t)) introduces the SO(3) right Jacobian between the two (see
prodmp_extractor.rotvec_rate_to_angular_velocity). QpTarget.twist.angular
publishes the resulting spatial angular velocity omega = R(t) @ J_r(rv) @
rv_dot, in the same fixed/world frame as the linear velocity.
"""

import os

import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, HistoryPolicy

from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA, Float64MultiArray
from triago_qp_msgs.msg import QpState, QpTarget
from visualization_msgs.msg import Marker, MarkerArray

try:
    from prodmp_processing.prodmp_core import ProDMP, ProDMPConfig, required_settle_time
except ImportError:  # pragma: no cover - standalone execution fallback
    from prodmp_core import ProDMP, ProDMPConfig, required_settle_time

try:
    from prodmp_processing.prodmp_extractor import (
        rotvec_to_quaternion, rotvec_rate_to_angular_velocity,
        _quat_conjugate, _quat_multiply, _quat_to_rotvec)
except ImportError:  # pragma: no cover - standalone execution fallback
    from prodmp_extractor import (
        rotvec_to_quaternion, rotvec_rate_to_angular_velocity,
        _quat_conjugate, _quat_multiply, _quat_to_rotvec)


class ProDMPReferenceGenerator(Node):
    def __init__(self):
        super().__init__('prodmp_reference_generator')

        self.load_yaml_parameters()

        # Load the learned model and build the ProDMP core with the SAME parameters.
        # Matches the per-arm subfolder layout written by extractor_node.py:
        # <data_dir>/<arm>/<output_filename>_<arm>.npz
        npz_path = os.path.join(self.data_dir, self.arm, f"{self.filename_val}_{self.arm}.npz")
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
        # Orientation DMP state (rotation-vector space)
        self.current_ori_rv = np.zeros(3)   # rotation vector relative to q0_nom
        self.current_ori_rv_dot = np.zeros(3)
        # Spatial/world-frame angular velocity (rad/s), derived from
        # current_ori_rv/current_ori_rv_dot via the SO(3) right Jacobian (see
        # prodmp_extractor.rotvec_rate_to_angular_velocity). A rotation-vector
        # RATE is not itself an angular velocity, so this conversion is
        # required before publishing on QpTarget.twist.angular.
        self.current_angular_vel = np.zeros(3)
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
        # Publishes on the INTERMEDIATE ProDMP topic, NOT directly on
        # /qp/target_state/<arm>. In the shared-autonomy architecture,
        # /qp/target_state/<arm> is reserved for whichever node feeds the QP
        # controller directly: target_manager in teleop.mode='pure', or
        # shared_autonomy_arbitrator's blended output in teleop.mode='shared'.
        # This node's raw autonomous reference is only an INPUT to the
        # arbitrator (see shared_autonomy_arbitrator's prodmp_target_topic
        # parameter, which must match target_topic below).
        target_topic = self.target_topic_param or f"/prodmp/target_state/{self.arm}"
        self.target_pub = self.create_publisher(QpTarget, target_topic, 10)
        self.marker_pub = self.create_publisher(Marker, f"/rviz/prodmp_target_marker_{self.arm}", 1)

        # Rich RViz visualisation (planned path, +/-2 sigma tube, start/goal, live
        # target, travelled path) published as a latched MarkerArray so a late
        # RViz still receives the static parts.
        latched = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.rviz_pub = self.create_publisher(
            MarkerArray, f"/rviz/prodmp_reference_{self.arm}", latched)

        # Generalization broadcast: once the motion is anchored (ee_callback),
        # publish the resolved start/goal/orientation-goal/tau that define the
        # goal-GENERALIZED trajectory this node rolls out (and shows in RViz),
        # on a LATCHED topic so a late-joining shared_autonomy_arbitrator still
        # receives it. The arbitrator rebuilds its own trajectory distribution
        # from these values instead of the raw offline nominal (y0_nom/g_nom),
        # so arbitration + haptic feedback + plotters all track the SAME
        # generalized trajectory the operator sees in RViz rather than the
        # offline-learned one (which ends at the trained goal, not the current
        # goal). Layout (11 floats):
        #   [0..2] start_pos (EE-anchored generalization start, base frame)
        #   [3..5] goal position (possibly perception/grasp-derived)
        #   [6..8] goal orientation as a rotation vector RELATIVE to q0_nom
        #          (0 when no orientation model / nominal orientation)
        #   [9]    tau (temporal scaling actually used for the rollout)
        #   [10]   has_orientation flag (1.0/0.0)
        self.generalization_pub = self.create_publisher(
            Float64MultiArray, f"/prodmp/generalization/{self.arm}", latched)
        self._static_markers = []      # planned path, tube, start, goal (built at init)
        self._travelled = []           # geometry_msgs/Point history of the live target
        self._marker_tick = 0
        # Per-arm colour so left/right are distinguishable in one RViz view.
        self._rgb = {'left': (0.10, 0.55, 1.0),
                     'right': (1.0, 0.45, 0.10)}.get(self.arm, (0.4, 0.9, 0.3))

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
        self.declare_parameter('num_basis', int(default_params.get('num_basis', 500)))
        self.declare_parameter('basis_width', float(default_params.get('basis_width', 1.0)))
        # Which arm this instance drives and where its reference is published.
        # NOTE: previously hardcoded to 'left' here, unlike every other parameter in
        # this function, so a YAML edit to arm: right had NO effect on this node
        # (it was always overridden back to 'left' at declare_parameter time,
        # unless a launch-file/CLI override was passed explicitly).
        self.declare_parameter('arm', default_params.get('arm', 'left'))
        # Where the raw ProDMP autonomous reference is published. Empty string
        # (default) derives "/prodmp/target_state/<arm>" below, matching
        # shared_autonomy_arbitrator's prodmp_target_topic default. This is
        # NEVER /qp/target_state/<arm> - see the comment at self.target_pub.
        self.declare_parameter('target_topic', default_params.get('target_topic', ''))
        # Target goal for generalisation. When use_nominal_goal is false, these
        # override the trained nominal goal with a user/perception-provided one.
        # goal_position: [x, y, z] in meters (base_footprint frame).
        # goal_orientation: [qx, qy, qz, qw] unit quaternion. The orientation DMP
        #   goal is recomputed as log(q0_nom_inv * goal_orientation) so the learned
        #   orientation shape is preserved while converging to the new target.
        self.declare_parameter('goal_position', [0.0, 0.0, 0.0])
        self.declare_parameter('goal_orientation', [0.0, 0.0, 0.0, 0.0])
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
        # RViz visualisation controls.
        self.declare_parameter('publish_rviz', True)
        self.declare_parameter('rviz_rate_hz', 20.0)      # marker-array publish rate
        self.declare_parameter('rviz_tube_samples', 30)   # spheres drawn along the tube
        self.declare_parameter('rviz_sigma_scale', 2.0)   # tube radius in sigmas (2 -> ~95%)

        gp = self.get_parameter
        # expanduser() defensively: a literal "~" (e.g. from a hand-edited YAML
        # value, or "-p data_dir:=~/foo" which bash itself would not expand
        # mid-word) would otherwise reach os.path.join()/os.path.exists()
        # unexpanded and fail to find the trained model.
        self.data_dir = os.path.expanduser(gp('data_dir').get_parameter_value().string_value)
        self.filename_val = gp('output_filename').get_parameter_value().string_value
        self.alpha_z = gp('alpha_z').get_parameter_value().double_value
        self.alpha_s = gp('alpha_s').get_parameter_value().double_value
        self.dt_val = gp('dt').get_parameter_value().double_value
        self.num_basis = gp('num_basis').get_parameter_value().integer_value
        self.overlap = gp('basis_width').get_parameter_value().double_value
        self.arm = gp('arm').get_parameter_value().string_value
        self.target_topic_param = gp('target_topic').get_parameter_value().string_value
        self.goal_position_param = np.array(
            gp('goal_position').get_parameter_value().double_array_value, dtype=float)
        self.goal_orientation_param = np.array(
            gp('goal_orientation').get_parameter_value().double_array_value, dtype=float)
        self.use_nominal_goal = gp('use_nominal_goal').get_parameter_value().bool_value
        self.temporal_scaling_with_gamma = gp('temporal_scaling_with_gamma').get_parameter_value().bool_value
        self.settle_time_param = gp('settle_time').get_parameter_value().double_value
        self.s_floor = gp('s_floor').get_parameter_value().double_value
        self.publish_rviz = gp('publish_rviz').get_parameter_value().bool_value
        self.rviz_rate_hz = gp('rviz_rate_hz').get_parameter_value().double_value
        self.rviz_tube_samples = gp('rviz_tube_samples').get_parameter_value().integer_value
        self.rviz_sigma_scale = gp('rviz_sigma_scale').get_parameter_value().double_value
        self.beta_z = self.alpha_z / 4.0

        if self.arm not in ('left', 'right', 'head'):
            self.get_logger().warn(f"Unexpected arm '{self.arm}'; expected left/right/head.")

    def load_prodmp_model(self, file_path: str):
        if not os.path.exists(file_path):
            self.get_logger().error(f"ProDMP model not found at {file_path}.")
            raise FileNotFoundError(f"Missing ProDMP weights file: {file_path}")
        data = np.load(file_path)
        self.mu_w = data['mu_w']
        self.sigma_w = data['sigma_w'] if 'sigma_w' in data.files else None
        self.tau_avg = float(data['tau_avg'])     # use the trained duration directly
        self.y0_nom = data['y0_nom']
        self.g_nom = data['g_nom']

        # Orientation DMP data (optional - not all models have it)
        self.has_orientation = ('mu_w_ori' in data.files and 'q0_nom' in data.files
                                and 'g_ori_nom' in data.files)
        if self.has_orientation:
            self.mu_w_ori = data['mu_w_ori']
            self.sigma_w_ori = data['sigma_w_ori'] if 'sigma_w_ori' in data.files else None
            self.q0_nom = data['q0_nom']
            self.g_ori_nom = data['g_ori_nom']
            ori_info = (f", orientation DMP loaded: q0_nom={np.round(self.q0_nom, 4)}, "
                        f"g_ori_nom norm={np.linalg.norm(self.g_ori_nom)*180.0/np.pi:.1f} deg")
        else:
            self.mu_w_ori = None
            self.sigma_w_ori = None
            self.q0_nom = None
            self.g_ori_nom = None
            ori_info = ", no orientation DMP"

        self.get_logger().info(
            f"Loaded ProDMP model from {file_path}: tau_avg={self.tau_avg:.2f}s, "
            f"start={np.round(self.y0_nom, 3)}, goal={np.round(self.g_nom, 3)}"
            f"{'' if self.sigma_w is not None else ' (no sigma_w -> no uncertainty tube)'}"
            f"{ori_info}")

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
        # Position goal
        if (self.use_nominal_goal
                or self.goal_position_param.shape[0] != 3
                or np.allclose(self.goal_position_param, 0.0)):
            self.current_goal = np.array(self.g_nom, dtype=float)
        else:
            self.current_goal = self.goal_position_param.copy()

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
        # Initialize orientation DMP state: rv=0 by construction (relative to q0_nom)
        self.current_ori_rv = np.zeros(3)
        self.current_ori_rv_dot = np.zeros(3)
        self.current_angular_vel = np.zeros(3)

        # Orientation goal: if a custom goal_orientation quaternion is provided
        # (and use_nominal_goal is false), recompute g_ori as log(q0_nom_inv * q_goal_new).
        # The forcing term f_ori(s) still encodes the learned shape; only the
        # attractor target changes, so the system converges to the new orientation.
        if self.has_orientation:
            if (not self.use_nominal_goal
                    and self.goal_orientation_param.shape[0] == 4
                    and not np.allclose(self.goal_orientation_param, 0.0)):
                # Normalize the provided quaternion defensively
                q_goal_new = self.goal_orientation_param.copy()
                q_goal_new = q_goal_new / (np.linalg.norm(q_goal_new) + 1e-12)
                # Compute new orientation goal in rotation-vector space relative to q0_nom
                q0_inv = _quat_conjugate(self.q0_nom)
                q_rel = _quat_multiply(q0_inv, q_goal_new)
                self.current_g_ori = _quat_to_rotvec(q_rel)
                self.get_logger().info(
                    f"Orientation goal overridden: q_goal={np.round(q_goal_new, 4)}, "
                    f"g_ori_new (rotvec)={np.round(self.current_g_ori, 4)} "
                    f"(norm={np.linalg.norm(self.current_g_ori)*180.0/np.pi:.1f} deg)")
            else:
                self.current_g_ori = np.array(self.g_ori_nom, dtype=float)
        else:
            self.current_g_ori = np.zeros(3)
        self.t = 0.0
        self.initialized = True
        if self.publish_rviz:
            self._build_static_markers()
            self._travelled = []
        # Broadcast the resolved generalization so the arbitrator can rebuild
        # the SAME generalized trajectory (see publisher declaration).
        self._publish_generalization()
        self.get_logger().info(
            f"EE captured for arm '{self.arm}'. gamma={self.gamma:.3f}, "
            f"goal_pos={np.round(self.current_goal, 3)}, "
            f"goal_ori_rv_norm={np.linalg.norm(self.current_g_ori)*180.0/np.pi:.1f} deg, "
            f"tau={self.tau:.2f}s, settle_time={self.settle_time:.2f}s. Starting ProDMP execution.")

    def _publish_generalization(self, preserve_state: bool = False):
        """Publish the goal-generalization parameters on the latched topic.

        These fully determine the generalized trajectory (together with the
        y0_nom/g_nom the arbitrator loads from the SAME .npz), so the arbitrator
        reconstructs an identical mu(s)/mu_dot(s)/Sigma(s) instead of the
        nominal offline trajectory.

        preserve_state (12th float): False (0.0) for a fresh skill
        (re)initialization -- the default, unchanged behavior, which resets
        the arbitrator's x_ref/q_ref/j_prev/alpha/M_Da. True (1.0) marks this
        broadcast as a LIVE RETARGET of a goal that is continuously tracking
        a moving anchor (see
        prodmp_reference_generator_with_arbitrator_phase.py's held_object
        goal source): the arbitrator rebuilds the trajectory TABLES (the mean
        path has moved) but preserves its arbitration state across the
        update instead of restarting it on every tracked-object pose change.
        See shared_autonomy_arbitrator/arbitrator_node.py's
        _generalization_callback/_rebuild_tables for the consuming side.
        """
        msg = Float64MultiArray()
        g_ori = self.current_g_ori if self.has_orientation else np.zeros(3)
        msg.data = [
            float(self.start_pos[0]), float(self.start_pos[1]), float(self.start_pos[2]),
            float(self.current_goal[0]), float(self.current_goal[1]), float(self.current_goal[2]),
            float(g_ori[0]), float(g_ori[1]), float(g_ori[2]),
            float(self.tau),
            1.0 if self.has_orientation else 0.0,
            1.0 if preserve_state else 0.0,
        ]
        self.generalization_pub.publish(msg)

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

        # Orientation DMP integration (same phase, same tau, no spatial scaling).
        # DMP dynamics: tau^2 * rv_ddot = K*(g_ori - rv) - D*tau*rv_dot + f_ori(s)
        if self.has_orientation:
            f_ori = self.core.basis(np.array([s]))[0] @ self.mu_w_ori.T  # (3,)
            rv_ddot = (K_gain * (self.current_g_ori - self.current_ori_rv)
                       - D_gain * self.tau * self.current_ori_rv_dot
                       + f_ori) / (self.tau ** 2)
            self.current_ori_rv_dot = self.current_ori_rv_dot + rv_ddot * self.dt_val
            self.current_ori_rv = self.current_ori_rv + self.current_ori_rv_dot * self.dt_val
            # Convert the rotation-vector RATE to a proper spatial angular
            # velocity via the SO(3) right Jacobian, so QpTarget.twist.angular
            # carries a physically meaningful command instead of always 0.
            self.current_angular_vel = rotvec_rate_to_angular_velocity(
                self.current_ori_rv, self.current_ori_rv_dot, self.q0_nom)

        if self.t < self.tau + self.settle_time:
            self.t += self.dt_val

        self.publish_target()
        self.publish_marker()
        if self.publish_rviz:
            self._travelled.append(Point(x=float(self.current_pos[0]),
                                         y=float(self.current_pos[1]),
                                         z=float(self.current_pos[2])))
            period = max(1, int(round((1.0 / max(self.rviz_rate_hz, 1e-3)) / self.dt_val)))
            self._marker_tick += 1
            if self._marker_tick % period == 0:
                self.publish_reference_markers()

    def publish_target(self):
        msg = QpTarget()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_footprint"
        msg.pose.position.x = float(self.current_pos[0])
        msg.pose.position.y = float(self.current_pos[1])
        msg.pose.position.z = float(self.current_pos[2])
        # Orientation: use DMP-generated quaternion if available, else hold initial.
        if self.has_orientation:
            q_out = rotvec_to_quaternion(self.current_ori_rv, self.q0_nom)
            msg.pose.orientation.x = float(q_out[0])
            msg.pose.orientation.y = float(q_out[1])
            msg.pose.orientation.z = float(q_out[2])
            msg.pose.orientation.w = float(q_out[3])
        else:
            msg.pose.orientation.x = float(self.start_quat[0])
            msg.pose.orientation.y = float(self.start_quat[1])
            msg.pose.orientation.z = float(self.start_quat[2])
            msg.pose.orientation.w = float(self.start_quat[3])
        msg.twist.linear.x = float(self.current_vel[0])
        msg.twist.linear.y = float(self.current_vel[1])
        msg.twist.linear.z = float(self.current_vel[2])
        # Angular velocity: the DMP-integrated spatial angular velocity if an
        # orientation model is loaded (see current_angular_vel in
        # timer_callback), else 0 (orientation held constant, no rotation).
        msg.twist.angular.x = float(self.current_angular_vel[0])
        msg.twist.angular.y = float(self.current_angular_vel[1])
        msg.twist.angular.z = float(self.current_angular_vel[2])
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

    # ------------------------------------------------------- RViz reference ---
    def _marker(self, marker_id: int, mtype: int, scale, rgba) -> Marker:
        """Create a Marker in the base frame with common fields filled in."""
        m = Marker()
        m.header.frame_id = "base_footprint"
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = f"prodmp_{self.arm}"
        m.id = int(marker_id)
        m.type = mtype
        m.action = Marker.ADD
        m.pose.orientation.w = 1.0
        sx, sy, sz = (scale, scale, scale) if np.isscalar(scale) else scale
        m.scale.x, m.scale.y, m.scale.z = float(sx), float(sy), float(sz)
        m.color = ColorRGBA(r=float(rgba[0]), g=float(rgba[1]),
                            b=float(rgba[2]), a=float(rgba[3]))
        return m

    def _build_static_markers(self):
        """Precompute planned mean path, +/-2 sigma tube and start/goal markers.

        Built once when the motion is anchored to the measured start pose. The
        planned path is the generalised mean rollout (applies gamma, R); the tube
        radius uses the learned nominal covariance (rotation-invariant trace),
        scaled by gamma to reflect the spatial generalisation.
        """
        self._static_markers = []
        r, g, b = self._rgb
        n_steps = int((self.tau + self.settle_time) / self.dt_val) + 1

        # Generalised mean trajectory (correct shape via rotation + scaling).
        _, pos_plan, _ = self.core.rollout(
            self.mu_w, self.tau, self.start_pos, self.current_goal,
            y0_d=self.y0_nom, g_d=self.g_nom, n_steps=n_steps)

        # Planned path as a thin line strip (downsampled for RViz).
        line = self._marker(0, Marker.LINE_STRIP, (0.006, 0.0, 0.0), (r, g, b, 0.9))
        step = max(1, len(pos_plan) // 200)
        line.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
                       for p in pos_plan[::step]]
        self._static_markers.append(line)

        # Start (hollow-ish) and goal markers.
        start = self._marker(1, Marker.SPHERE, 0.04, (1.0, 1.0, 1.0, 0.9))
        start.pose.position = Point(x=float(self.start_pos[0]),
                                    y=float(self.start_pos[1]),
                                    z=float(self.start_pos[2]))
        goal = self._marker(2, Marker.SPHERE, 0.06, (0.1, 0.9, 0.2, 0.95))
        goal.pose.position = Point(x=float(self.current_goal[0]),
                                   y=float(self.current_goal[1]),
                                   z=float(self.current_goal[2]))
        self._static_markers += [start, goal]

        # Orientation arrows along the planned path (if orientation DMP exists).
        # Each arrow shows the z-axis of the end-effector frame at that point,
        # giving a visual sense of how the tool orientation evolves along the motion.
        if self.has_orientation:
            n_arrows = min(15, max(5, len(pos_plan) // 20))
            arrow_idxs = np.linspace(0, len(pos_plan) - 1, n_arrows).astype(int)
            # Pre-rollout orientation along the planned path (same integration as timer_callback)
            ori_rvs = np.zeros((len(pos_plan), 3))
            rv = np.zeros(3)
            rv_dot = np.zeros(3)
            K_g = self.alpha_z * self.beta_z
            D_g = self.alpha_z
            for k in range(len(pos_plan)):
                ori_rvs[k] = rv
                t_k = k * self.dt_val
                s_k = float(np.exp(-(self.alpha_s / self.tau) * t_k))
                f_o = self.core.basis(np.array([s_k]))[0] @ self.mu_w_ori.T
                rv_dd = (K_g * (self.current_g_ori - rv)
                         - D_g * self.tau * rv_dot + f_o) / (self.tau ** 2)
                rv_dot = rv_dot + rv_dd * self.dt_val
                rv = rv + rv_dot * self.dt_val

            arrow_len = 0.08  # meters
            for j, idx in enumerate(arrow_idxs):
                q = rotvec_to_quaternion(ori_rvs[idx], self.q0_nom)
                arrow = self._marker(100 + j, Marker.ARROW, (0.008, 0.016, 0.0),
                                     (0.9, 0.2, 0.2, 0.9))
                arrow.pose.position = Point(x=float(pos_plan[idx][0]),
                                            y=float(pos_plan[idx][1]),
                                            z=float(pos_plan[idx][2]))
                # Arrow orientation = EE orientation (quaternion xyzw -> geometry_msgs xyzw)
                arrow.pose.orientation.x = float(q[0])
                arrow.pose.orientation.y = float(q[1])
                arrow.pose.orientation.z = float(q[2])
                arrow.pose.orientation.w = float(q[3])
                # Arrow length via scale.x
                arrow.scale.x = arrow_len
                self._static_markers.append(arrow)

        # +/-k sigma uncertainty tube: translucent spheres whose diameter tracks
        # the learned position std along the motion.
        if self.sigma_w is not None:
            try:
                _, _, sigma_t = self.core.trajectory_distribution(
                    self.mu_w, self.sigma_w, self.y0_nom, self.g_nom,
                    self.tau, n_steps=n_steps)
                rms = np.sqrt(np.clip(np.einsum('nii->n', sigma_t) / 3.0, 0.0, None))
                radius = self.rviz_sigma_scale * self.gamma * rms   # 2-sigma radius (m)
                k = max(2, int(self.rviz_tube_samples))
                idxs = np.linspace(0, len(pos_plan) - 1, k).astype(int)
                for j, i in enumerate(idxs):
                    d = float(max(2.0 * radius[i], 0.01))           # diameter, min for visibility
                    sph = self._marker(10 + j, Marker.SPHERE, d, (r, g, b, 0.15))
                    sph.pose.position = Point(x=float(pos_plan[i][0]),
                                              y=float(pos_plan[i][1]),
                                              z=float(pos_plan[i][2]))
                    self._static_markers.append(sph)
            except Exception as exc:                                # pragma: no cover
                self.get_logger().warn(f"Could not build uncertainty tube: {exc}")

    def publish_reference_markers(self):
        """Publish the full MarkerArray: static parts + live target + travelled path."""
        arr = MarkerArray()
        now = self.get_clock().now().to_msg()
        for m in self._static_markers:
            m.header.stamp = now
            arr.markers.append(m)

        r, g, b = self._rgb
        live = self._marker(3, Marker.SPHERE, 0.05, (r, g, b, 1.0))
        live.pose.position = Point(x=float(self.current_pos[0]),
                                   y=float(self.current_pos[1]),
                                   z=float(self.current_pos[2]))
        arr.markers.append(live)

        if len(self._travelled) >= 2:
            trail = self._marker(4, Marker.LINE_STRIP, (0.012, 0.0, 0.0), (1.0, 0.1, 0.6, 1.0))
            trail.points = list(self._travelled)
            arr.markers.append(trail)

        self.rviz_pub.publish(arr)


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
