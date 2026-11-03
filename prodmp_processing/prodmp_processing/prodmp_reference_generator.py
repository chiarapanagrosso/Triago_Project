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
import secrets

import numpy as np
import rclpy
import yaml
from scipy.spatial.transform import Rotation
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, HistoryPolicy

from geometry_msgs.msg import Point, Pose, PoseStamped
from std_msgs.msg import ColorRGBA
from triago_qp_msgs.msg import QpState
from triago_shared_autonomy_msgs.msg import ProDMPGeneralization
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
    # RViz opacity of the learned-trajectory line and of the uncertainty tube
    # (instance values come from the rviz_line_alpha / rviz_tube_alpha parameters;
    # these defaults also apply when a subclass is built without ROS in tests).
    rviz_line_alpha = 0.3
    rviz_tube_alpha = 0.05

    def __init__(self):
        super().__init__('prodmp_reference_generator')

        # A prodmp_learning model (learning.model_io.Model) when model_backend is
        # 'prodmp_learning'; None for the prodmp_processing .npz format.
        self.learning_model = None
        self.load_yaml_parameters()

        # Load the learned model and build the ProDMP core with the SAME parameters.
        # Matches the per-arm subfolder layout written by extractor_node.py:
        # <data_dir>/<arm>/<output_filename>_<arm>.npz
        npz_path = os.path.join(self.data_dir, self.arm, f"{self.filename_val}_{self.arm}.npz")
        if self.model_backend == 'prodmp_learning':
            self.load_learning_model(os.path.join(
                self.learning_model_dir, self.arm,
                f"{self.learning_model_filename}_{self.arm}.npz"))
        else:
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
        self.settle_time = (0.0 if self.learning_model is not None
                            else self.settle_time_param if self.settle_time_param >= 0.0
                            else required_settle_time(self.alpha_s, self.tau, self.s_floor))
        self.t = 0.0

        # ROS interfaces. Topics depend on the configured arm so a second instance
        # can drive the other arm by simply changing the 'arm' parameter.
        ee_field = f"ee_pose_{self.arm}"
        self._ee_field = ee_field
        # This node has NO QpTarget publisher. It used to publish its
        # clock-integrated rollout on /prodmp/target_state/<arm>, described as
        # an input to the arbitrator -- but the arbitrator never subscribed to
        # it (it has no prodmp_target_topic parameter and no such
        # subscription), so that topic fed nothing but RViz and the bag
        # recorder while claiming to be part of the control path.
        #
        # The ProDMP now reaches the arbitrator through exactly ONE channel:
        # /prodmp/generalization/<arm> (see self.generalization_pub below).
        # That message carries the generalization SPECIFICATION -- start, goal,
        # tau, orientation goal, frame, anchor -- from which the arbitrator
        # rebuilds the full trajectory distribution (mean path AND per-step
        # covariance) using the same .npz weights. A single QpTarget pose could
        # never replace it: the arbitrator needs the whole path to project j*
        # onto, and the covariance at every step for C_R/C_H.
        #
        # For the per-tick autonomous contribution, use
        # /arbitrator/guidance_target/<arm>: it is the same QpTarget type, it
        # is the look-ahead target that ACTUALLY blends, it is driven by the
        # geometric j* rather than this node's independent clock, and it is
        # already recorded. This node's own clock advances independently of
        # j*, so its integrated pose drifts out of sync with the blend as soon
        # as the operator pauses or moves at a different speed than the model.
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
        # on a LATCHED (TRANSIENT_LOCAL) topic so a late-joining
        # shared_autonomy_arbitrator still receives it. The arbitrator
        # reconstructs its own trajectory distribution from these values
        # instead of the raw offline nominal (y0_nom/g_nom), so arbitration +
        # haptic feedback + plotters all track the SAME generalized
        # trajectory the operator sees in RViz rather than the
        # offline-learned one (which ends at the trained goal, not the
        # current goal).
        #
        # Unified ProDMP generalization interface (triago-unified-prodmp-
        # generalization-migration-handoff): this is a typed
        # triago_shared_autonomy_msgs/ProDMPGeneralization message, the SAME
        # message type published by every arm's reference generator
        # regardless of trajectory-frame mode. The single arbitrator
        # subscribes with ONE subscription type / ONE callback per arm and
        # branches internally on trajectory_frame (see
        # shared_autonomy_arbitrator/arbitrator_node.py's
        # _generalization_callback). This REPLACES the previous untyped
        # Float64MultiArray broadcast (right) and the left-only typed
        # triago_cbf_msgs/ObjectRelativeProDMPInit contract -- both are
        # removed from the active control graph after this migration.
        # _generation_id increments only on a FRESH generalization (see
        # _publish_generalization/​_generalization_runtime_context below);
        # the arbitrator keys its dedup/staleness logic on
        # (arm, generation_id, header.stamp) rather than a floating-point
        # comparison over start/goal.
        #
        # Restart-safe generation identity (three-issue-fix handoff, Issue
        # 3): a plain per-process counter starting at 0 is only unique
        # WITHIN one process's lifetime. If this generator process is
        # restarted while the arbitrator keeps running, a bare counter would
        # replay generation_id=1 with a new header.stamp, which the
        # arbitrator (correctly, given ITS contract) treats as a CONFLICT
        # and rejects -- permanently blocking a fresh trajectory until the
        # arbitrator itself is also restarted or its dedup state is reset.
        # Fix: split the uint64 generation_id into a random 32-bit
        # process-session prefix (self._generation_session, drawn once at
        # startup) and a 32-bit per-process counter
        # (self._generation_counter). This keeps monotonic local ordering
        # AND makes the composite id collide across restarts only with
        # negligible probability, without changing the message definition
        # -- see _next_generation_id below and _publish_generalization's
        # use of it.
        self.generalization_pub = self.create_publisher(
            ProDMPGeneralization, f"/prodmp/generalization/{self.arm}", latched)
        self._generation_session = secrets.randbits(32)
        self._generation_counter = 0
        self._static_markers = []      # planned path, tube, start, goal (built at init)
        self._travelled = []           # geometry_msgs/Point history of the live target
        self._marker_tick = 0
        # Per-arm colour so left/right are distinguishable in one RViz view.
        self._rgb = {'left': (0.10, 0.55, 1.0),
                     'right': (1.0, 0.45, 0.10)}.get(self.arm, (0.4, 0.9, 0.3))

        self.sub_ee = self.create_subscription(QpState, '/qp_debug/ee_real', self.ee_callback, 10)
        # The arbitrator re-bases the path on the EE when it starts arbitrating
        # (the EE may have moved since the pose captured above).
        self.sub_reanchor = self.create_subscription(
            PoseStamped, f'/prodmp/reanchor/{self.arm}', self.reanchor_callback, 10)

        self.timer = self.create_timer(self.dt_val, self.timer_callback)
        self.get_logger().info(
            f"ProDMP reference generator ready for arm '{self.arm}' "
            f"(tau={self.tau:.2f}s, num_basis={self.num_basis}, publishing the "
            f"generalization on /prodmp/generalization/{self.arm}). "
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
        # Model format for THIS instance (Stage 9): 'prodmp_processing' (the
        # .npz written by extractor_node, default) or 'prodmp_learning' (a
        # model written by prodmp_learning's extract_model), loaded from
        # <learning_model_dir>/<arm>/<learning_model_filename>_<arm>.npz
        # ('' learning_model_dir -> data_dir). The arbitrator must load the SAME
        # model for this arm (its learning_model_arms parameter).
        self.declare_parameter('model_backend', 'prodmp_processing')
        self.declare_parameter('learning_model_dir', '')
        self.declare_parameter('learning_model_filename', 'prodmp_learning_model')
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
        # NOTE: the 'target_topic' parameter was REMOVED along with the
        # /prodmp/target_state/<arm> publisher it configured. Nothing in the
        # workspace subscribed to that topic; the ProDMP now reaches the
        # arbitrator only through /prodmp/generalization/<arm>. An override for
        # 'target_topic' left in an old YAML or launch file is simply ignored
        # (ROS 2 tolerates undeclared parameter overrides passed this way), so
        # a stale config cannot silently resurrect a dead publisher.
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
        self.declare_parameter('s_floor', float(default_params.get('s_floor', 2e-2)))
        # RViz visualisation controls.
        self.declare_parameter('publish_rviz', True)
        self.declare_parameter('rviz_rate_hz', 20.0)      # marker-array publish rate
        self.declare_parameter('rviz_tube_samples', 30)   # spheres drawn along the tube
        self.declare_parameter('rviz_sigma_scale', 2.0)   # tube radius in sigmas (2 -> ~95%)
        self.declare_parameter('rviz_line_alpha', ProDMPReferenceGenerator.rviz_line_alpha)
        self.declare_parameter('rviz_tube_alpha', ProDMPReferenceGenerator.rviz_tube_alpha)
        # Off for now: only the path line, start/goal and orientation arrows are drawn.
        self.declare_parameter('rviz_show_tube', False)
        # Orientation arrows drawn along the path (fewer = less clutter).
        self.declare_parameter('rviz_arrow_count', 6)

        # Explicit generalization frame/skill metadata (unified ProDMP
        # generalization migration, Section 8.2). This is a declarative,
        # deployment-level statement of what THIS node is expected to
        # publish -- used for validation/logging in
        # _generalization_runtime_context (which warns if a subclass tries
        # to publish a frame other than 'base' from the BASE implementation)
        # and echoed into every ProDMPGeneralization message's skill_name
        # field. The actual per-message trajectory_frame enum value is
        # always derived from this string, not read twice from two
        # different places.
        self.declare_parameter(
            'generalization.trajectory_frame',
            str(default_params.get('generalization.trajectory_frame', 'base')))
        self.declare_parameter(
            'generalization.skill_name',
            str(default_params.get('generalization.skill_name', '')))

        gp = self.get_parameter
        # expanduser() defensively: a literal "~" (e.g. from a hand-edited YAML
        # value, or "-p data_dir:=~/foo" which bash itself would not expand
        # mid-word) would otherwise reach os.path.join()/os.path.exists()
        # unexpanded and fail to find the trained model.
        self.data_dir = os.path.expanduser(gp('data_dir').get_parameter_value().string_value)
        self.filename_val = gp('output_filename').get_parameter_value().string_value
        self.model_backend = gp('model_backend').get_parameter_value().string_value.strip().lower()
        if self.model_backend not in ('prodmp_processing', 'prodmp_learning'):
            self.get_logger().warn(
                f"model_backend='{self.model_backend}' is not 'prodmp_processing' or "
                "'prodmp_learning'; using 'prodmp_processing'.")
            self.model_backend = 'prodmp_processing'
        self.learning_model_dir = os.path.expanduser(
            gp('learning_model_dir').get_parameter_value().string_value) or self.data_dir
        self.learning_model_filename = gp(
            'learning_model_filename').get_parameter_value().string_value
        self.alpha_z = gp('alpha_z').get_parameter_value().double_value
        self.alpha_s = gp('alpha_s').get_parameter_value().double_value
        self.dt_val = gp('dt').get_parameter_value().double_value
        self.num_basis = gp('num_basis').get_parameter_value().integer_value
        self.overlap = gp('basis_width').get_parameter_value().double_value
        self.arm = gp('arm').get_parameter_value().string_value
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
        self.rviz_line_alpha = min(1.0, max(0.0, gp('rviz_line_alpha').get_parameter_value().double_value))
        self.rviz_tube_alpha = min(1.0, max(0.0, gp('rviz_tube_alpha').get_parameter_value().double_value))
        self.rviz_show_tube = gp('rviz_show_tube').get_parameter_value().bool_value
        self.rviz_arrow_count = max(0, gp('rviz_arrow_count').get_parameter_value().integer_value)
        self.beta_z = self.alpha_z / 4.0

        self.generalization_trajectory_frame_param = str(
            gp('generalization.trajectory_frame').get_parameter_value().string_value
        ).strip().lower() or 'base'
        if self.generalization_trajectory_frame_param not in ('base', 'object'):
            self.get_logger().warn(
                f"generalization.trajectory_frame='{self.generalization_trajectory_frame_param}' "
                "is not one of ('base', 'object'); defaulting to 'base'.")
            self.generalization_trajectory_frame_param = 'base'
        self.generalization_skill_name_param = str(
            gp('generalization.skill_name').get_parameter_value().string_value)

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

    def load_learning_model(self, file_path: str):
        """Load a prodmp_learning model and expose it through the same
        attributes the rest of this node reads from a prodmp_processing model.

        `q0_nom` is the model's REFERENCE rotation (every orientation rotation
        vector is measured from it); the orientation path does not start at
        zero. The old-format weight arrays are not used for this backend."""
        if not os.path.exists(file_path):
            self.get_logger().error(f"prodmp_learning model not found at {file_path}.")
            raise FileNotFoundError(f"Missing prodmp_learning model file: {file_path}")
        from prodmp_learning.learning.model_io import load_model
        from prodmp_learning.online.tables import demonstrated_goal, demonstrated_start
        self.learning_model = load_model(file_path)
        model = self.learning_model
        start_position, _ = demonstrated_start(model)
        goal_position, goal_rotvec = demonstrated_goal(model)
        self.mu_w = model.mu
        self.sigma_w = model.sigma
        self.tau_avg = float(model.mean_duration)
        self.y0_nom = np.array(start_position, dtype=float)
        self.g_nom = np.array(goal_position, dtype=float)
        self.has_orientation = True
        self.mu_w_ori = None
        self.sigma_w_ori = None
        self.q0_nom = np.array(model.reference.as_quat(), dtype=float)
        self.g_ori_nom = np.array(goal_rotvec, dtype=float)
        self.get_logger().info(
            f"Loaded prodmp_learning model from {file_path}: {model.align_method} x "
            f"{model.fit_method}, tau={self.tau_avg:.2f}s, n_basis={model.n_basis}, "
            f"start={np.round(self.y0_nom, 3)}, goal={np.round(self.g_nom, 3)}")

    def _learning_reference_tables(self):
        """The generalized trajectory distribution of the loaded prodmp_learning
        model for the CURRENT start/goal/tau, on this node's dt grid (used for
        the RViz plan; the arbitrator builds the identical tables itself)."""
        from prodmp_learning.online.tables import build_reference_tables
        return build_reference_tables(
            self.learning_model, self.start_pos, self.current_goal, self.tau, self.dt_val,
            goal_orientation_rotvec=self.current_g_ori if self.has_orientation else None)

    def _learning_orientation_plan(self, tables) -> np.ndarray:
        rotations = (Rotation.from_quat(self.q0_nom)
                     * Rotation.from_rotvec(np.asarray(tables.mu_orientation)))
        return rotations.as_quat()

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
        if self.learning_model is not None:
            from prodmp_learning.core.spatial_scaling import scaling
            self.gamma, self.R = scaling(
                self.y0_nom, self.g_nom, self.start_pos, self.current_goal)
        else:
            self.gamma, self.R = self.core.spatial_scaling(
                self.start_pos, self.current_goal, self.y0_nom, self.g_nom)

        self.tau = self.gamma * self.tau_avg if self.temporal_scaling_with_gamma else self.tau_avg

        self.settle_time = (0.0 if self.learning_model is not None
                            else self.settle_time_param if self.settle_time_param >= 0.0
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

    def reanchor_callback(self, msg: PoseStamped):
        """Redraw the planned path from the pose the arbitrator now starts at.
        Display only: the arbitrator rebuilds its own tables."""
        if not self.initialized:
            return
        p = msg.pose.position
        o = msg.pose.orientation
        self.start_pos = np.array([p.x, p.y, p.z])
        self.start_quat = np.array([o.x, o.y, o.z, o.w])
        if self.publish_rviz:
            self._build_static_markers()
            self._travelled = []
        self.get_logger().info(
            f"Path start re-anchored to the EE: {np.round(self.start_pos, 3)}.")

    def _generalization_runtime_context(self) -> dict:
        """Return this generator's frame/metadata for the unified
        ProDMPGeneralization message (triago-unified-prodmp-generalization-
        migration-handoff, Section 5.2). The BASE implementation here is the
        right-arm/base-frame default: TRAJECTORY_FRAME_BASE, no object
        anchor. The held-object left-handover subclass
        (prodmp_reference_generator_with_arbitrator_phase.py) overrides this
        to return TRAJECTORY_FRAME_OBJECT plus the object_id/candidate_id/
        anchor_pose for its 'held_object' goal source, and otherwise defers
        to this base implementation (super()) for its 'scene_box' mode."""
        identity_pose = Pose()
        identity_pose.orientation.w = 1.0
        if self.generalization_trajectory_frame_param != 'base':
            self.get_logger().warn(
                f"generalization.trajectory_frame is configured as "
                f"'{self.generalization_trajectory_frame_param}', but the base "
                "ProDMPReferenceGenerator implementation always publishes "
                "TRAJECTORY_FRAME_BASE. A subclass overriding "
                "_generalization_runtime_context (e.g. the held_object goal "
                "source) is expected to publish 'object' instead -- this base "
                "call path never should.")
        skill_name = self.generalization_skill_name_param or f"{self.arm}_pick_top_down"
        return {
            "skill_name": skill_name,
            "trajectory_frame": ProDMPGeneralization.TRAJECTORY_FRAME_BASE,
            "anchor_id": "",
            "candidate_id": 0,
            "anchor_pose": identity_pose,
        }

    def _next_generation_id(self) -> int:
        """Return a restart-safe uint64 generation_id: the high 32 bits are
        this process's random session prefix (self._generation_session,
        drawn once at __init__ via secrets.randbits(32)), the low 32 bits
        are a per-process monotonic counter (self._generation_counter).
        This is the preferred fix for the three-issue-fix handoff's Issue
        3: a bare per-process counter starting at 0 collides with a
        pre-restart generator's identity of the same value, causing the
        arbitrator to reject a perfectly fresh post-restart generalization
        as a conflict. A restarted process draws a NEW random session
        prefix, so its first fresh generalization gets a composite id the
        arbitrator has never seen and is accepted -- while ordering WITHIN
        one process session remains strictly monotonic (unchanged local
        behavior). Supports > 4 billion generations per process session
        before raising; shared unchanged by the held-object subclass, which
        calls this via the inherited _publish_generalization rather than
        reimplementing generation_id assignment."""
        self._generation_counter += 1
        if self._generation_counter > 0xFFFFFFFF:
            raise OverflowError(
                "Per-process ProDMP generation counter exhausted "
                f"(arm='{self.arm}'); restart this node.")
        return (self._generation_session << 32) | self._generation_counter

    def _publish_generalization(self, preserve_state: bool = False):
        """Publish the unified ProDMPGeneralization message on the latched
        topic (triago-unified-prodmp-generalization-migration-handoff,
        Section 5.1/5.2). These fields fully determine the generalized
        trajectory (together with the y0_nom/g_nom the arbitrator loads from
        the SAME .npz), so the arbitrator reconstructs an identical
        mu(s)/mu_dot(s)/Sigma(s) instead of the nominal offline trajectory.

        preserve_state: False for a fresh skill (re)initialization -- the
        default, unchanged behavior, which resets the arbitrator's
        x_ref/q_ref/j_prev/alpha/M_Da for this arm's context. True marks this
        broadcast as an intentional new trajectory VERSION that must
        preserve arbitration state across the update (e.g. a live retarget
        of a continuously-tracked moving anchor) rather than a brand new
        skill instance. See shared_autonomy_arbitrator/arbitrator_node.py's
        _generalization_callback for the consuming side.

        _generation_id is incremented HERE, on every call to this method --
        i.e. once per fresh generalization, matching the "increment on
        fresh initialization" row of the migration handoff's Section 5.4
        lifecycle table. A caller that wants to republish the SAME
        generalization idempotently (e.g. a restarted arbitrator's
        TRANSIENT_LOCAL re-delivery) relies on the publisher's QoS to
        redeliver the LAST published message, not on this method being
        called again -- do not call this method to "resend" without an
        actual new resolution.
        """
        context = self._generalization_runtime_context()

        msg = ProDMPGeneralization()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_footprint"
        msg.arm = self.arm
        msg.skill_name = str(context["skill_name"])
        msg.generation_id = self._next_generation_id()
        msg.trajectory_frame = int(context["trajectory_frame"])

        msg.start_position = [
            float(self.start_pos[0]), float(self.start_pos[1]), float(self.start_pos[2])]
        msg.goal_position = [
            float(self.current_goal[0]), float(self.current_goal[1]), float(self.current_goal[2])]
        g_ori = self.current_g_ori if self.has_orientation else np.zeros(3)
        msg.goal_orientation_rotvec = [float(g_ori[0]), float(g_ori[1]), float(g_ori[2])]
        msg.tau = float(self.tau)
        msg.has_orientation = bool(self.has_orientation)
        msg.preserve_arbitration_state = bool(preserve_state)

        msg.anchor_id = str(context["anchor_id"])
        msg.candidate_id = int(context["candidate_id"])
        msg.anchor_pose = context["anchor_pose"]

        self.generalization_pub.publish(msg)

    def timer_callback(self):
        if not self.initialized:
            return
        if self.learning_model is not None:
            # This node's own clock-driven rollout feeds nothing in the control
            # path (see ARCH-02); a prodmp_learning model has no equivalent of
            # the per-tick transformation-system integration below. The RViz
            # plan is still republished at rviz_rate_hz: it is only ever sent
            # from this timer, so skipping it would leave RViz empty.
            if self.publish_rviz:
                period = max(1, int(round((1.0 / max(self.rviz_rate_hz, 1e-3)) / self.dt_val)))
                self._marker_tick += 1
                if self._marker_tick % period == 0:
                    self.publish_reference_markers()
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

        if self.publish_rviz:
            self.publish_marker()
            self._travelled.append(Point(x=float(self.current_pos[0]),
                                         y=float(self.current_pos[1]),
                                         z=float(self.current_pos[2])))
            period = max(1, int(round((1.0 / max(self.rviz_rate_hz, 1e-3)) / self.dt_val)))
            self._marker_tick += 1
            if self._marker_tick % period == 0:
                self.publish_reference_markers()

    # NOTE: publish_target() was REMOVED. It packed self.current_pos/
    # current_vel/current_ori_rv into a QpTarget on /prodmp/target_state/<arm>
    # every tick. Nothing in the workspace subscribed to that topic. The
    # integrated state it published is still computed (timer_callback) and is
    # still shown in RViz via publish_marker/publish_reference_markers, but it
    # is no longer broadcast as if it were a control input. The per-tick
    # autonomous contribution that actually blends is published by the
    # arbitrator on /arbitrator/guidance_target/<arm>.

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
        learning_tables = None
        if self.learning_model is not None:
            learning_tables = self._learning_reference_tables()
            pos_plan = learning_tables.mu_position
        else:
            _, pos_plan, _ = self.core.rollout(
                self.mu_w, self.tau, self.start_pos, self.current_goal,
                y0_d=self.y0_nom, g_d=self.g_nom, n_steps=n_steps)

        # Planned path as a thin line strip (downsampled for RViz).
        line = self._marker(0, Marker.LINE_STRIP, (0.006, 0.0, 0.0), (r, g, b, self.rviz_line_alpha))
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
            n_arrows = min(self.rviz_arrow_count, len(pos_plan))
            arrow_idxs = np.linspace(0, len(pos_plan) - 1, n_arrows).astype(int)
            # Pre-rollout orientation along the planned path (same integration as timer_callback)
            ori_rvs = np.zeros((len(pos_plan), 3))
            rv = np.zeros(3)
            rv_dot = np.zeros(3)
            K_g = self.alpha_z * self.beta_z
            D_g = self.alpha_z
            for k in range(0 if learning_tables is not None else len(pos_plan)):
                ori_rvs[k] = rv
                t_k = k * self.dt_val
                s_k = float(np.exp(-(self.alpha_s / self.tau) * t_k))
                f_o = self.core.basis(np.array([s_k]))[0] @ self.mu_w_ori.T
                rv_dd = (K_g * (self.current_g_ori - rv)
                         - D_g * self.tau * rv_dot + f_o) / (self.tau ** 2)
                rv_dot = rv_dot + rv_dd * self.dt_val
                rv = rv + rv_dot * self.dt_val
            if learning_tables is not None:
                ori_rvs = np.asarray(learning_tables.mu_orientation)

            arrow_len = 0.08  # meters
            for j, idx in enumerate(arrow_idxs):
                q = rotvec_to_quaternion(ori_rvs[idx], self.q0_nom)
                arrow = self._marker(100 + j, Marker.ARROW, (0.008, 0.016, 0.0),
                                     (0.9, 0.2, 0.2, self.rviz_line_alpha))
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
        if self.rviz_show_tube and self.sigma_w is not None:
            try:
                if learning_tables is not None:
                    sigma_t = learning_tables.sigma_position   # already generalized to this goal
                    gamma_scale = 1.0
                else:
                    _, _, sigma_t = self.core.trajectory_distribution(
                        self.mu_w, self.sigma_w, self.y0_nom, self.g_nom,
                        self.tau, n_steps=n_steps)
                    gamma_scale = self.gamma
                rms = np.sqrt(np.clip(np.einsum('nii->n', sigma_t) / 3.0, 0.0, None))
                radius = self.rviz_sigma_scale * gamma_scale * rms   # 2-sigma radius (m)
                k = max(2, int(self.rviz_tube_samples))
                idxs = np.linspace(0, len(pos_plan) - 1, k).astype(int)
                for j, i in enumerate(idxs):
                    d = float(max(2.0 * radius[i], 0.01))           # diameter, min for visibility
                    sph = self._marker(10 + j, Marker.SPHERE, d, (r, g, b, self.rviz_tube_alpha))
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
