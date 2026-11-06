#!/usr/bin/env python3

"""
prodmp_reference_generator.py

ROS 2 node that resolves the generalization of one arm's learned ProDMP
(start, goal, orientation goal, duration) and broadcasts it on
/prodmp/generalization/<arm>. The arbitrator rebuilds the trajectory
distribution from that message; this node draws the same plan in RViz.

The model is the .npz written by extract_model
(<model_dir>/<arm>/<model_filename>_<arm>.npz). Orientation is part of the
model: rotation vectors measured from the model's reference rotation q0_nom.

Spatial generalization follows Cai & Liu (2023): the learned shape is
rotated onto the new start-to-goal direction and scaled by
gamma = ||g - x0|| / ||g_d - x0_d|| (Eqs. 5-6, core/spatial_scaling.py).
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

from prodmp_processing.core.spatial_scaling import scaling
from prodmp_processing.learning.model_io import load_model
from prodmp_processing.online.quaternion import quat_conjugate, quat_multiply, quat_to_rotvec
from prodmp_processing.online.tables import (
    build_reference_tables, demonstrated_goal, demonstrated_start)


class ProDMPReferenceGenerator(Node):
    # RViz opacity of the learned-trajectory line and of the uncertainty tube
    # (instance values come from the rviz_line_alpha / rviz_tube_alpha parameters;
    # these defaults also apply when a subclass is built without ROS in tests).
    rviz_line_alpha = 0.3
    rviz_tube_alpha = 0.05

    def __init__(self):
        super().__init__('prodmp_reference_generator')

        self.model = None
        self.load_yaml_parameters()
        self.load_model(os.path.join(
            self.model_dir, self.arm, f"{self.model_filename}_{self.arm}.npz"))

        self.initialized = False
        self.start_pos = np.zeros(3)
        self.start_quat = np.array([0.0, 0.0, 0.0, 1.0])
        self.gamma = 1.0
        self.R = np.eye(3)
        self.tau = float(self.tau_avg)

        # Topics depend on the configured arm so a second instance can drive
        # the other arm by changing the 'arm' parameter.
        self._ee_field = f"ee_pose_{self.arm}"

        # Rich RViz visualisation (planned path, +/-2 sigma tube, start/goal,
        # orientation arrows) published as a latched MarkerArray so a late
        # RViz still receives it.
        latched = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.rviz_pub = self.create_publisher(
            MarkerArray, f"/rviz/prodmp_reference_{self.arm}", latched)

        # Generalization broadcast: once the motion is anchored (ee_callback),
        # publish the resolved start/goal/orientation-goal/tau on a LATCHED
        # (TRANSIENT_LOCAL) topic so a late-joining shared_autonomy_arbitrator
        # still receives it. The arbitrator rebuilds the generalized trajectory
        # distribution from these values (not the demonstrated start/goal), so
        # arbitration, haptic feedback and plotters all track the SAME
        # trajectory the operator sees in RViz. This node publishes no
        # QpTarget.
        #
        # Every arm's generator publishes the same ProDMPGeneralization type;
        # the arbitrator branches on trajectory_frame. generation_id changes
        # only on a FRESH generalization, and the arbitrator detects
        # duplicates on (arm, generation_id, header.stamp).
        #
        # generation_id is restart-safe: a random 32-bit session prefix
        # (self._generation_session, drawn at startup) plus a 32-bit counter
        # (self._generation_counter). A bare counter would replay
        # generation_id=1 after a generator restart, which the arbitrator
        # rejects as a conflict (see _next_generation_id).
        self.generalization_pub = self.create_publisher(
            ProDMPGeneralization, f"/prodmp/generalization/{self.arm}", latched)
        self._generation_session = secrets.randbits(32)
        self._generation_counter = 0
        self._static_markers = []      # planned path, tube, start, goal (built at init)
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
            f"(tau={self.tau:.2f}s, publishing the generalization on "
            f"/prodmp/generalization/{self.arm}). "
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
        except Exception as exc:  # pragma: no cover
            self.get_logger().warn(f"Could not read YAML defaults: {exc}. Using hardcoded defaults.")

        # The model is <model_dir>/<arm>/<model_filename>_<arm>.npz. The
        # arbitrator must load the SAME file for this arm.
        self.declare_parameter('model_dir', default_params.get('model_dir', '/tmp/prodmp_models'))
        self.declare_parameter('model_filename', default_params.get('model_filename', 'prodmp_model'))
        # Sampling period of the RViz plan and of this node's timer.
        self.declare_parameter('dt', float(default_params.get('dt', 0.01)))
        # Which arm this instance drives.
        self.declare_parameter('arm', default_params.get('arm', 'left'))
        # Target goal for generalisation. When use_nominal_goal is false, these
        # override the demonstrated goal with a user/perception-provided one.
        # goal_position: [x, y, z] in meters (base_footprint frame).
        # goal_orientation: [qx, qy, qz, qw] unit quaternion. The orientation
        #   goal becomes log(q0_nom_inv * goal_orientation), so the learned
        #   orientation shape is kept while converging to the new target.
        self.declare_parameter('goal_position', [0.0, 0.0, 0.0])
        self.declare_parameter('goal_orientation', [0.0, 0.0, 0.0, 0.0])
        self.declare_parameter('use_nominal_goal', True)
        # If True, also scale time by gamma (paper sets tau = gamma); default keeps
        # the demonstrated duration.
        self.declare_parameter('temporal_scaling_with_gamma', False)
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

        # Generalization frame/skill metadata this node is expected to
        # publish: checked in _generalization_runtime_context (which warns if
        # the BASE implementation is asked for a frame other than 'base') and
        # echoed into skill_name. The message's trajectory_frame enum is
        # always derived from this string.
        self.declare_parameter(
            'generalization.trajectory_frame',
            str(default_params.get('generalization.trajectory_frame', 'base')))
        self.declare_parameter(
            'generalization.skill_name',
            str(default_params.get('generalization.skill_name', '')))

        gp = self.get_parameter
        # expanduser() defensively: a literal "~" (e.g. from a hand-edited YAML
        # value, or "-p model_dir:=~/foo" which bash itself would not expand
        # mid-word) would otherwise reach os.path.join()/os.path.exists()
        # unexpanded and fail to find the model.
        self.model_dir = os.path.expanduser(gp('model_dir').get_parameter_value().string_value)
        self.model_filename = gp('model_filename').get_parameter_value().string_value
        self.dt_val = gp('dt').get_parameter_value().double_value
        self.arm = gp('arm').get_parameter_value().string_value
        self.goal_position_param = np.array(
            gp('goal_position').get_parameter_value().double_array_value, dtype=float)
        self.goal_orientation_param = np.array(
            gp('goal_orientation').get_parameter_value().double_array_value, dtype=float)
        self.use_nominal_goal = gp('use_nominal_goal').get_parameter_value().bool_value
        self.temporal_scaling_with_gamma = gp('temporal_scaling_with_gamma').get_parameter_value().bool_value
        self.publish_rviz = gp('publish_rviz').get_parameter_value().bool_value
        self.rviz_rate_hz = gp('rviz_rate_hz').get_parameter_value().double_value
        self.rviz_tube_samples = gp('rviz_tube_samples').get_parameter_value().integer_value
        self.rviz_sigma_scale = gp('rviz_sigma_scale').get_parameter_value().double_value
        self.rviz_line_alpha = min(1.0, max(0.0, gp('rviz_line_alpha').get_parameter_value().double_value))
        self.rviz_tube_alpha = min(1.0, max(0.0, gp('rviz_tube_alpha').get_parameter_value().double_value))
        self.rviz_show_tube = gp('rviz_show_tube').get_parameter_value().bool_value
        self.rviz_arrow_count = max(0, gp('rviz_arrow_count').get_parameter_value().integer_value)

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

    def load_model(self, file_path: str):
        """Load the learned model and its demonstrated start/goal.

        `q0_nom` is the model's REFERENCE rotation (every orientation rotation
        vector is measured from it); the orientation path does not start at
        zero."""
        if not os.path.exists(file_path):
            self.get_logger().error(f"ProDMP model not found at {file_path}.")
            raise FileNotFoundError(f"Missing ProDMP model file: {file_path}")
        self.model = load_model(file_path)
        model = self.model
        start_position, _ = demonstrated_start(model)
        goal_position, goal_rotvec = demonstrated_goal(model)
        self.sigma_w = model.sigma
        self.tau_avg = float(model.mean_duration)
        self.y0_nom = np.array(start_position, dtype=float)
        self.g_nom = np.array(goal_position, dtype=float)
        self.has_orientation = True
        self.q0_nom = np.array(model.reference.as_quat(), dtype=float)
        self.g_ori_nom = np.array(goal_rotvec, dtype=float)
        self.get_logger().info(
            f"Loaded ProDMP model from {file_path}: "
            f"tau={self.tau_avg:.2f}s, n_basis={model.n_basis}, "
            f"start={np.round(self.y0_nom, 3)}, goal={np.round(self.g_nom, 3)}")

    def _reference_tables(self):
        """The generalized trajectory distribution for the CURRENT
        start/goal/tau, on this node's dt grid (used for the RViz plan; the
        arbitrator builds the identical tables itself)."""
        return build_reference_tables(
            self.model, self.start_pos, self.current_goal, self.tau, self.dt_val,
            goal_orientation_rotvec=self.current_g_ori if self.has_orientation else None)

    def _orientation_plan(self, tables) -> np.ndarray:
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

        # Choose the goal: demonstrated goal, or a user/perception-provided one.
        if (self.use_nominal_goal
                or self.goal_position_param.shape[0] != 3
                or np.allclose(self.goal_position_param, 0.0)):
            self.current_goal = np.array(self.g_nom, dtype=float)
        else:
            self.current_goal = self.goal_position_param.copy()

        # Spatial generalisation (paper Eq. 5/6).
        self.gamma, self.R = scaling(self.y0_nom, self.g_nom, self.start_pos, self.current_goal)

        self.tau = self.gamma * self.tau_avg if self.temporal_scaling_with_gamma else self.tau_avg

        # Orientation goal: if a custom goal_orientation quaternion is provided
        # (and use_nominal_goal is false), recompute g_ori as log(q0_nom_inv * q_goal_new).
        # The learned orientation shape is kept; only the target changes.
        if self.has_orientation:
            if (not self.use_nominal_goal
                    and self.goal_orientation_param.shape[0] == 4
                    and not np.allclose(self.goal_orientation_param, 0.0)):
                # Normalize the provided quaternion defensively
                q_goal_new = self.goal_orientation_param.copy()
                q_goal_new = q_goal_new / (np.linalg.norm(q_goal_new) + 1e-12)
                # Compute new orientation goal in rotation-vector space relative to q0_nom
                q0_inv = quat_conjugate(self.q0_nom)
                q_rel = quat_multiply(q0_inv, q_goal_new)
                self.current_g_ori = quat_to_rotvec(q_rel)
                self.get_logger().info(
                    f"Orientation goal overridden: q_goal={np.round(q_goal_new, 4)}, "
                    f"g_ori_new (rotvec)={np.round(self.current_g_ori, 4)} "
                    f"(norm={np.linalg.norm(self.current_g_ori)*180.0/np.pi:.1f} deg)")
            else:
                self.current_g_ori = np.array(self.g_ori_nom, dtype=float)
        else:
            self.current_g_ori = np.zeros(3)
        self.initialized = True
        if self.publish_rviz:
            self._build_static_markers()
        # Broadcast the resolved generalization so the arbitrator can rebuild
        # the SAME generalized trajectory (see publisher declaration).
        self._publish_generalization()
        self.get_logger().info(
            f"EE captured for arm '{self.arm}'. gamma={self.gamma:.3f}, "
            f"goal_pos={np.round(self.current_goal, 3)}, "
            f"goal_ori_rv_norm={np.linalg.norm(self.current_g_ori)*180.0/np.pi:.1f} deg, "
            f"tau={self.tau:.2f}s.")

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
        self.get_logger().info(
            f"Path start re-anchored to the EE: {np.round(self.start_pos, 3)}.")

    def _generalization_runtime_context(self) -> dict:
        """Return this generator's frame/metadata for the
        ProDMPGeneralization message. This BASE implementation returns
        TRAJECTORY_FRAME_BASE with no object anchor. The held-object subclass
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
        A restarted process draws a new prefix, so its first generalization
        is never mistaken by the arbitrator for a conflicting redelivery of a
        pre-restart id. Raises after 2^32 generations per session. Also used
        by the held-object subclass via _publish_generalization."""
        self._generation_counter += 1
        if self._generation_counter > 0xFFFFFFFF:
            raise OverflowError(
                "Per-process ProDMP generation counter exhausted "
                f"(arm='{self.arm}'); restart this node.")
        return (self._generation_session << 32) | self._generation_counter

    def _publish_generalization(self, preserve_state: bool = False):
        """Publish the ProDMPGeneralization message on the latched topic.
        These fields fully determine the generalized trajectory (together
        with the model file the arbitrator loads for this arm), so the
        arbitrator reconstructs an identical mu(s)/Sigma(s) instead of the
        demonstrated trajectory.

        preserve_state: False for a fresh skill (re)initialization (the
        default), which resets the arbitrator's
        x_ref/q_ref/j_prev/alpha/M_Da for this arm's context. True marks this
        broadcast as an intentional new trajectory VERSION that must
        preserve arbitration state across the update rather than a brand new
        skill instance. See shared_autonomy_arbitrator/arbitrator_node.py's
        _generalization_callback for the consuming side.

        A new generation_id is drawn on every call, i.e. once per fresh
        generalization. Redelivery of the SAME generalization (e.g. to a
        restarted arbitrator) relies on the TRANSIENT_LOCAL QoS, so do not
        call this method to "resend" without a new resolution.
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
        """Republish the RViz plan at rviz_rate_hz. It is only ever sent from
        this timer, so skipping it would leave RViz empty."""
        if not self.initialized or not self.publish_rviz:
            return
        period = max(1, int(round((1.0 / max(self.rviz_rate_hz, 1e-3)) / self.dt_val)))
        self._marker_tick += 1
        if self._marker_tick % period == 0:
            self.publish_reference_markers()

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
        """Precompute the planned mean path, +/-2 sigma tube, start/goal and
        orientation markers from the generalized trajectory distribution.
        Built when the motion is anchored to the measured start pose."""
        self._static_markers = []
        r, g, b = self._rgb

        tables = self._reference_tables()
        pos_plan = tables.mu_position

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

        # Orientation arrows along the planned path: each shows the
        # end-effector frame at that point.
        if self.has_orientation:
            n_arrows = min(self.rviz_arrow_count, len(pos_plan))
            arrow_idxs = np.linspace(0, len(pos_plan) - 1, n_arrows).astype(int)
            quats = self._orientation_plan(tables)
            arrow_len = 0.08  # meters
            for j, idx in enumerate(arrow_idxs):
                q = quats[idx]
                arrow = self._marker(100 + j, Marker.ARROW, (0.008, 0.016, 0.0),
                                     (0.9, 0.2, 0.2, self.rviz_line_alpha))
                arrow.pose.position = Point(x=float(pos_plan[idx][0]),
                                            y=float(pos_plan[idx][1]),
                                            z=float(pos_plan[idx][2]))
                arrow.pose.orientation.x = float(q[0])
                arrow.pose.orientation.y = float(q[1])
                arrow.pose.orientation.z = float(q[2])
                arrow.pose.orientation.w = float(q[3])
                arrow.scale.x = arrow_len
                self._static_markers.append(arrow)

        # +/-k sigma uncertainty tube: translucent spheres whose diameter tracks
        # the learned position std along the motion.
        if self.rviz_show_tube and self.sigma_w is not None:
            try:
                rms = np.sqrt(np.clip(np.einsum('nii->n', tables.sigma_position) / 3.0, 0.0, None))
                radius = self.rviz_sigma_scale * rms   # 2-sigma radius (m)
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
        """Publish the static MarkerArray."""
        arr = MarkerArray()
        now = self.get_clock().now().to_msg()
        for m in self._static_markers:
            m.header.stamp = now
            arr.markers.append(m)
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
