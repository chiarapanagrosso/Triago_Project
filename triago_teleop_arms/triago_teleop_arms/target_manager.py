"""Target manager shared by all TRIAGo arm teleoperation input devices."""

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy)
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from triago_qp_msgs.msg import QpState, QpTarget, WorkspaceBoundaryEvent
from visualization_msgs.msg import Marker, MarkerArray

from .grasp_module_manager import GraspModuleManager
from .strategies import HaptionStrategyFactory
from .strategies.joypad_strategy import JoypadStrategy
from .strategies.keyboard_strategy import KeyboardStrategy
from .strategies.rviz_strategy import RVizStrategy
from .workspace_limiter import WorkspaceLimiter, WorkspaceRegion


class TargetManager(Node):
    """Convert a selected input strategy into left/right QP target messages.

    All robot-specific endpoints and limits live in ROS parameters.  Strategies
    use :meth:`param` so the parameter contract is declared in one place.
    """

    def __init__(self):
        super().__init__('target_manager')
        self._declare_parameters()

        # Device-independent operator intent.  TRANSIENT_LOCAL retains the
        # latest selection for late-starting arbitrator/visualization nodes.
        active_arm_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.pub_active_arm = self.create_publisher(
            String, self.param('teleop.active_arm_topic'), active_arm_qos)
        self.active_arm = None
        self.set_active_arm(
            self.param('teleop.initial_active_arm'), source='initialization')

        self.dt = 1.0 / float(self.param('control.rate_hz'))
        self.traj_duration = float(self.param('control.min_jerk_duration_s'))
        self.base_frame = self.param('visualization.frame_id')
        self.visualization_enabled = bool(self.param('visualization.enabled'))
        self.safety_policy = self.param('safety.target_policy')
        self.max_spring_dist = float(self.param('safety.max_position_error_m'))
        self.max_spring_angle = float(self.param('safety.max_orientation_error_rad'))

        self._setup_workspace_limiters()

        # --- PURE TELEOPERATION vs SHARED TELEOPERATION ---------------------
        # PURE  (default, unchanged behaviour): control_loop() writes directly
        #       to topics.qp_target_{left,right} (/qp/target_state/<arm>),
        #       exactly as before this toggle existed. The QP controller
        #       consumes the teleop target with no intermediary.
        # SHARED: control_loop() can no longer publish on /qp/target_state/<arm>
        #       (that topic is reserved for the shared_autonomy_arbitrator's
        #       final blended output). Instead it publishes the SAME QpTarget
        #       (full desired pose + twist) on the intermediate
        #       topics.teleop_target_{left,right} (/teleop/target_state/<arm>).
        #       The arbitrator subscribes there, computes the nearest point on
        #       the learned ProDMP trajectory, the robot/human confidences and
        #       the blended command, and publishes THAT on
        #       /qp/target_state/<arm> for the QP controller.
        self.teleop_mode = str(self.param('teleop.mode')).strip().lower()
        if self.teleop_mode not in ('pure', 'shared'):
            self.get_logger().warn(
                f"Unknown teleop.mode '{self.teleop_mode}'; expected 'pure' or "
                f"'shared'. Falling back to 'pure' (unchanged legacy behaviour).")
            self.teleop_mode = 'pure'

        if self.teleop_mode == 'shared':
            right_target_topic = self.param('topics.teleop_target_right')
            left_target_topic = self.param('topics.teleop_target_left')
        else:
            right_target_topic = self.param('topics.qp_target_right')
            left_target_topic = self.param('topics.qp_target_left')

        self.pub_right = self.create_publisher(QpTarget, right_target_topic, 10)
        self.pub_left = self.create_publisher(QpTarget, left_target_topic, 10)
        self.get_logger().info(
            f"Teleop mode: {self.teleop_mode.upper()}. Publishing right target on "
            f"'{right_target_topic}', left target on '{left_target_topic}'.")
        self.pub_gripper_left = self.create_publisher(
            JointTrajectory, self.param('grippers.left.command_topic'), 10)
        self.pub_gripper_right = self.create_publisher(
            JointTrajectory, self.param('grippers.right.command_topic'), 10)
        self.pub_marker_right = self.create_publisher(
            MarkerArray, self.param('topics.marker_right'), 10)
        self.pub_marker_left = self.create_publisher(
            MarkerArray, self.param('topics.marker_left'), 10)
        self.sub_current_poses = self.create_subscription(
            QpState, self.param('topics.qp_state'), self.real_pose_callback, 10)

        # --- SHARED-mode reference re-anchoring -----------------------------
        # When blending, the robot follows the arbitrator's command on
        # /qp/target_state/<arm>, NOT the operator's own integrated target. If
        # we kept integrating the twist on our OWN previous target, that target
        # would drift away from the reference the robot actually tracks (two
        # independent integrators). Instead we RE-ANCHOR the integration on the
        # last commanded pose so the operator always reacts to the CURRENT robot
        # reference:  p_target = p_cmd + v_user*dt,  q_target = dq(w_user)*q_cmd.
        # In haptic_only the arbitrator passes the operator's target straight
        # through, so p_cmd == our own last target and this reduces to plain
        # integration; until the first command arrives we also fall back to it.
        self._reanchor = (self.teleop_mode == 'shared'
                          and bool(self.param('teleop.reanchor_blended')))
        self._anchor_pos = {'left': None, 'right': None}
        self._anchor_quat = {'left': None, 'right': None}
        if self._reanchor:
            self.sub_cmd_right = self.create_subscription(
                QpTarget, self.param('topics.qp_target_right'),
                lambda m: self._command_pose_callback('right', m), 10)
            self.sub_cmd_left = self.create_subscription(
                QpTarget, self.param('topics.qp_target_left'),
                lambda m: self._command_pose_callback('left', m), 10)
            self.get_logger().info(
                "Shared mode: re-anchoring teleop targets on the blended command "
                "(/qp/target_state/<arm>).")

        self.p_curr_right = self.v_curr_right = None
        self.q_curr_right = self.w_curr_right = None
        self.p_curr_left = self.v_curr_left = None
        self.q_curr_left = self.w_curr_left = None
        self.p_real_right = self.q_real_right = None
        self.p_real_left = self.q_real_left = None
        self.is_initialized = False

        self.mode_right = self.mode_left = 'TELEOP'
        # Exactly one producer may update an arm target at a time.  The grasp
        # module claims an arm during its autonomous transaction; all input
        # strategies remain regular teleop producers.
        self.motion_owner = {'left': 'teleop', 'right': 'teleop'}
        self.motion_debug_enabled = bool(self.param('debug.motion.enabled'))
        self.motion_debug_period_s = max(
            0.1, float(self.param('debug.motion.period_s')))
        self._last_motion_debug = {'left': -float('inf'), 'right': -float('inf')}
        self.p_start_right = self.p_goal_right = np.zeros(3)
        self.p_start_left = self.p_goal_left = np.zeros(3)
        self.q_start_right = self.q_goal_right = np.array([0.0, 0.0, 0.0, 1.0])
        self.q_start_left = self.q_goal_left = np.array([0.0, 0.0, 0.0, 1.0])
        self.traj_start_time_right = self.traj_start_time_left = 0.0
        self.stress_right = self.stress_left = 0.0
        # Strategies may suppress QP output while a device is initializing.
        self.target_publishing_enabled = True
        self.traj_duration_right = self.traj_duration_left = self.traj_duration
        self.grasp_module = GraspModuleManager(self)
        self.timer = self.create_timer(self.dt, self.control_loop)

    def _declare_parameters(self):
        """Declare the complete public configuration contract and defaults."""
        defaults = {
            'strategy': 'haption_direct',
            'control.rate_hz': 100.0,
            'control.min_jerk_duration_s': 2.0,
            # Structured command-ownership diagnostics. Periodic snapshots are
            # emitted only while an autonomous component owns an arm.
            'debug.motion.enabled': True,
            'debug.motion.period_s': 0.5,
            # --- PURE vs SHARED teleoperation mode. ---------------------------
            # 'pure'   : unchanged legacy behaviour -- publish target_state
            #            directly on topics.qp_target_{left,right}.
            # 'shared' : publish on topics.teleop_target_{left,right} instead;
            #            the shared_autonomy_arbitrator reads that, blends it
            #            with the ProDMP autonomous reference, and publishes
            #            the final command on /qp/target_state/<arm>.
            'teleop.mode': 'pure',
            # Device-independent operator arm-selection contract. Input
            # strategies update this through set_active_arm().
            'teleop.active_arm_topic': '/teleop/active_arm',
            'teleop.initial_active_arm': 'right',
            # In teleop.mode='shared', RE-ANCHOR the teleop target on the
            # reference the robot actually follows (/qp/target_state/<arm>, the
            # blended policy when blending is active) instead of integrating the
            # operator's twist on our own previous target. This keeps the
            # operator's target from drifting away from the blended command the
            # robot tracks -- the operator reacts to the CURRENT robot reference,
            # not to an independently-drifting one. Ignored in 'pure' mode. Set
            # false to restore the old open-loop integration.
            'teleop.reanchor_blended': True,
            'topics.qp_state': 'qp_debug/ee_real',
            'topics.qp_target_left': 'qp/target_state/left',
            'topics.qp_target_right': 'qp/target_state/right',
            # Intermediate topic used only in teleop.mode='shared'; consumed by
            # shared_autonomy_arbitrator (arbitrator_params.yaml: human_target_topic).
            'topics.teleop_target_left': 'teleop/target_state/left',
            'topics.teleop_target_right': 'teleop/target_state/right',
            'topics.marker_left': 'visualization_marker/left_array',
            'topics.marker_right': 'visualization_marker/right_array',
            'grippers.left.command_topic': 'gripper_left_controller/joint_trajectory',
            'grippers.right.command_topic': 'gripper_right_controller/joint_trajectory',
            'grippers.left.joint_name': 'gripper_left_finger_joint',
            'grippers.right.joint_name': 'gripper_right_finger_joint',
            'grippers.left.open_position': 0.08,
            'grippers.right.open_position': 0.08,
            'grippers.left.closed_position': 0.045,
            'grippers.right.closed_position': 0.045,
            'grippers.command_duration_s': 1.0,
            # --- Dimension-based closure (simulation grasp module). ----------
            # When enabled, the grasp module closes the fingers to the MEASURED
            # object width instead of the single flat closed_position, so the
            # grip matches the real object size. The physical fingertip gap is
            # mapped to a finger joint value by a two-point linear calibration:
            #   joint = open_position   <-> fingertip gap = jaw_gap_open_m
            #   joint = closed_position <-> fingertip gap = jaw_gap_closed_m
            # CALIBRATE these gaps per gripper from the URDF/geometry; the
            # defaults below are placeholders for the TIAGo parallel gripper.
            'grippers.width_close.enabled': True,
            'grippers.left.jaw_gap_open_m': 0.09,
            'grippers.right.jaw_gap_open_m': 0.09,
            'grippers.left.jaw_gap_closed_m': 0.0,
            'grippers.right.jaw_gap_closed_m': 0.0,
            # Close this far past the object width (total) so the fingers press
            # firmly on the surface rather than resting exactly at it.
            'grippers.grasp_squeeze_m': 0.005,
            'grasp_module.enabled': False,
            'grasp_module.robot_model': 'triago',
            'grasp_module.model_states_topic': '/model_states',
            'grasp_module.attach_service': '/ATTACHLINK',
            'grasp_module.detach_service': '/DETACHLINK',
            'grasp_module.left.ee_link': 'gripper_left_base_link',
            'grasp_module.right.ee_link': 'gripper_right_base_link',
            # PRE-GRASP standoff distance. Now that GRASP READY is measured
            # against the pre-grasp pose (mirroring the reference), this is the
            # pose the operator commits from -- it must be a CLEAR hover point,
            # i.e. far enough back that the ~0.14 m gripper collision capsule does
            # not overlap the object (otherwise the still-active CBF fights the
            # operator trying to reach it). The reference's 0.05 m standoff works
            # only because its gripper is small; Triago's larger capsule needs a
            # deeper standoff.
            'grasp_module.pregrasp_distance_m': 0.18,
            # Distance the gripper backs straight out along its approach axis on
            # release/abort BEFORE the CBF gripper<->object collision pair is
            # restored. Must exceed the gripper collision-capsule forward extent
            # (plus the object radius + CBF safety margin), otherwise the pair is
            # restored while the capsule still overlaps the object and the CBF
            # barrier is born already-violated (QP infeasible / EMERGENCY STOP).
            # The pregrasp/GRASP-READY pose is NOT far enough for this.
            'grasp_module.release_retreat_distance_m': 0.22,
            # Small absolute offset above the object CENTER used only for
            # top-down grasp poses (cylinder top-down and box top-down faces).
            # Kept smaller than pregrasp_distance_m since the grasp pose for
            # top-down approaches is already shifted toward the top face.
            'grasp_module.top_down_pregrasp_distance_m': 0.18,
            # Short "break contact with the table" raise -- kept small so the arm
            # can actually reach it instead of stalling short and timing out.
            'grasp_module.lift_distance_m': 0.05,
            'grasp_module.table_normal': [0.0, 0.0, 1.0],
            # Transform from the Gazebo model origin to the QP base frame.
            # TRIAGo currently spawns with base_footprint coincident with its
            # Gazebo model origin, but keep the conversion configurable.
            'grasp_module.model_to_base_translation': [0.0, 0.0, 0.0],
            'grasp_module.model_to_base_rpy': [0.0, 0.0, 0.0],
            'grasp_module.position_tolerance_m': 0.015,
            'grasp_module.orientation_tolerance_rad': 0.10,
            'grasp_module.approach_duration_s': 2.0,
            # Slow enough that the QP tracks the insertion reference (a too-fast
            # reference's p_real lag was misread as a Gazebo contact).
            'grasp_module.final_approach_duration_s': 5.0,
            'grasp_module.lift_duration_s': 1.5,
            'grasp_module.retreat_duration_s': 2.0,
            # A retreat may outlive its interpolation duration while the QP
            # catches up. Never treat elapsed trajectory time as clearance.
            'grasp_module.retreat_timeout_s': 8.0,
            'grasp_module.retreat_position_tolerance_m': 0.02,
            'grasp_module.retreat_debug_period_s': 0.25,
            'grasp_module.timeout_scale': 1.0,
            'grasp_module.min_timeout_margin_s': 1.0,
            'grasp_module.pregrasp_timeout_s': 15.0,
            'grasp_module.final_approach_timeout_s': 30.0,
            'grasp_module.close_timeout_s': 5.0,
            # On lift timeout with the object attached, the grasp is treated as
            # successful (enter HOLD), so this deadline is just a short fallback.
            'grasp_module.lift_timeout_s': 5.0,
            'grasp_module.reference_frame': 'base_footprint',
            'grasp_module.visualization_topic': '/grasp_module/markers',
            'grasp_module.grasp_state_topic': '/grasp_module/grasp_state',
            # --- Continuous grasp manifold parameters. -----------------------
            # Pre-filter: only compute grasp poses for objects within this
            # radius of the EE (saves CPU by skipping distant objects).
            'grasp_module.manifold_activation_radius_m': 0.35,
            # Hysteresis thresholds for GRASP READY:
            # ENTER = must cross these to become feasible (tighter)
            # STAY = once feasible, remains so until these are exceeded (looser)
            # Values mirror the reference state machine (POS_ERR_ENTER/STAY,
            # ANG_ERR_ENTER/STAY). Measured against the PRE-GRASP (standoff) pose.
            'grasp_module.grasp_position_threshold_m': 0.04,
            'grasp_module.grasp_orientation_threshold_rad': 0.15,
            'grasp_module.grasp_position_threshold_stay_m': 0.06,
            'grasp_module.grasp_orientation_threshold_stay_rad': 0.22,
            # Decomposed alignment thresholds for GRASP READY.
            'grasp_module.axis_alignment_threshold_rad': 0.12,
            'grasp_module.axis_alignment_threshold_stay_rad': 0.20,
            'grasp_module.plane_perpendicularity_threshold_rad': 0.12,
            'grasp_module.plane_perpendicularity_threshold_stay_rad': 0.20,
            'grasp_module.centering_threshold_m': 0.015,
            'grasp_module.centering_threshold_stay_m': 0.025,
            'grasp_module.manifold_update_every_n_ticks': 10,
            'grasp_module.manifold_height_margin_m': 0.02,
            # Handover: max EE-to-grasp-point distance (m) at which pressing the
            # gripper button ARMS a handover of an object held by the other arm,
            # even before the tight GRASP READY threshold is met. This breaks the
            # deadlock where the CBF blocks the receiver from ever reaching GRASP
            # READY (its gripper cannot approach the held object / other gripper
            # until the handover collision pairs are relaxed on APPROACHING).
            'grasp_module.handover_trigger_radius_m': 0.30,
            # GRASP_ALIGN centering (before the straight-line insertion). The
            # gripper is first driven onto the object's approach axis at a small
            # standoff so the insertion is a pure straight push and the fingers
            # straddle the object instead of sweeping into its side.
            # Align tolerances mirror the reference (ALIGN_CENTERING_TOL,
            # ALIGN_ANG_TOL, ALIGN_TIMEOUT_S -- relaxed ~10% so an achievable
            # alignment does not time out and abort).
            'grasp_module.align_centering_tol_m': 0.025,
            'grasp_module.align_orientation_tol_rad': 0.143,
            'grasp_module.align_standoff_m': 0.03,
            'grasp_module.align_duration_s': 2.5,
            'grasp_module.align_timeout_s': 12.0,
            'grasp_module.world_sdf_path': '',
            'grasp_module.grasp_strategies_yaml': '',
            'grasp_module.registry_yaml': '',
            'grasp_module.scene_yaml': '',
            'safety.target_policy': 'disabled',
            'safety.max_position_error_m': 0.10,
            'safety.max_orientation_error_rad': 0.15,
            'visualization.enabled': True,
            'visualization.frame_id': 'base_footprint',
            'visualization.gripper_alpha': 0.8,
            'visualization.gripper_parts': [
                -0.05, 0.0, 0.0, 0.04, 0.09, 0.04,
                -0.003, 0.04, 0.0, 0.06, 0.01, 0.02,
                -0.003, -0.04, 0.0, 0.06, 0.01, 0.02,
            ],
            # --- Teleop workspace limiting (Requirement 2). ------------------
            # Master switch; false preserves the current unbounded behaviour.
            'workspace.enabled': False,
            # Frame the workspace is expressed in. MUST equal the QpTarget
            # publication frame (visualization.frame_id); validated at startup.
            'workspace.frame': 'base_footprint',
            # Shoulder (arm_*_1_link) centres -- ESTIMATED from the TIAGo
            # dual-arm mounting; calibrate via a TF lookup of arm_left_1_link /
            # arm_right_1_link relative to base_footprint before hardware use.
            'workspace.left.shoulder_xyz': [0.05, 0.20, 1.10],
            'workspace.right.shoulder_xyz': [0.05, -0.20, 1.10],
            # Reachable spherical shell per arm (m). reach_max kept below the
            # ~0.87 m full extension to avoid the near-singular shell; reach_min
            # keeps the end-effector off the torso.
            'workspace.left.reach_min_m': 0.20,
            'workspace.left.reach_max_m': 0.80,
            'workspace.right.reach_min_m': 0.20,
            'workspace.right.reach_max_m': 0.80,
            # Generous trimming box per arm (front/side half-space, floor and
            # overhead margins), expressed in workspace.frame.
            'workspace.left.box_min': [-0.10, -0.10, 0.40],
            'workspace.left.box_max': [0.85, 0.85, 1.70],
            'workspace.right.box_min': [-0.10, -0.85, 0.40],
            'workspace.right.box_max': [0.85, 0.10, 1.70],
            # Rising-edge boundary-hit event emission.
            'workspace.event.enabled': True,
            'workspace.event.topic': 'teleop/workspace_boundary_event',
            # Debounce (s) between events per arm.
            'workspace.event.min_interval_s': 0.30,
            # Minimum outward speed (m/s) for a clamp to count as a hit.
            'workspace.event.enter_speed_threshold_mps': 0.005,
            # The candidate must leave the boundary by this margin (m) to re-arm.
            'workspace.event.hysteresis_m': 0.01,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

    def _setup_workspace_limiters(self):
        """Build one :class:`WorkspaceLimiter` per arm from the workspace params.

        When ``workspace.enabled`` is false this preserves the current behaviour
        exactly: no limiters are constructed and clamping/event emission stay off.
        When enabled, it validates that ``workspace.frame`` matches the QpTarget
        publication frame (``visualization.frame_id``) and constructs a
        :class:`WorkspaceRegion` (which validates the reach/box geometry) plus a
        :class:`WorkspaceLimiter` for each arm. The limiters share the node clock
        via :meth:`now_seconds` so the event debounce uses ROS time.
        """
        self.workspace_enabled = bool(self.param('workspace.enabled'))
        self.workspace_event_enabled = bool(self.param('workspace.event.enabled'))
        self.workspace_frame = self.param('workspace.frame')
        self.workspace_limiters = {}
        # Latest ClampResult per arm, stashed by the TELEOP integration so the
        # boundary-event publisher (Task 5.2) can consume the rising-edge hit.
        self._last_clamp = {}
        # Boundary-hit event publisher (Requirement 4.1/4.2). Created only when
        # both workspace limiting and event emission are enabled; left as None
        # otherwise so that no publisher exists and no events can be sent
        # (Requirement 4.5).
        self.pub_boundary_event = None
        if not self.workspace_enabled:
            return

        # Requirement 2.4: the workspace frame must equal the QpTarget frame.
        if self.workspace_frame != self.base_frame:
            raise ValueError(
                "workspace.frame must equal the QpTarget publication frame "
                f"(visualization.frame_id); got workspace.frame="
                f"'{self.workspace_frame}' but visualization.frame_id="
                f"'{self.base_frame}'.")

        event_params = {
            'enter_speed_threshold_mps': float(
                self.param('workspace.event.enter_speed_threshold_mps')),
            'min_interval_s': float(self.param('workspace.event.min_interval_s')),
            'hysteresis_m': float(self.param('workspace.event.hysteresis_m')),
        }

        for arm in ('left', 'right'):
            # WorkspaceRegion's constructor validates reach/box (Requirement 2.5);
            # a misconfiguration raises ValueError and the node refuses to start.
            region = WorkspaceRegion(
                center=self.param(f'workspace.{arm}.shoulder_xyz'),
                reach_min_m=float(self.param(f'workspace.{arm}.reach_min_m')),
                reach_max_m=float(self.param(f'workspace.{arm}.reach_max_m')),
                box_min=self.param(f'workspace.{arm}.box_min'),
                box_max=self.param(f'workspace.{arm}.box_max'),
            )
            self.workspace_limiters[arm] = WorkspaceLimiter(
                arm, region, event_params, clock=self.now_seconds)

        # Requirement 4.1/4.2/4.5: only create the event publisher when event
        # emission is enabled. When disabled, clamping still happens (the
        # limiters above are built) but no publisher exists, so no
        # WorkspaceBoundaryEvent can ever be published.
        if self.workspace_event_enabled:
            self.pub_boundary_event = self.create_publisher(
                WorkspaceBoundaryEvent, self.param('workspace.event.topic'), 10)

        self.get_logger().info(
            f"Workspace limiting enabled in frame '{self.workspace_frame}' "
            f"for arms: {sorted(self.workspace_limiters)}.")

    def _publish_boundary_event(self, arm, result):
        """Publish a :class:`WorkspaceBoundaryEvent` for a rising-edge contact.

        Called from the TELEOP integration when ``result.boundary_hit`` is true.
        The event carries which arm was clamped, the outward boundary normal, the
        operator's outward speed (hit intensity) and the penetration distance,
        stamped in ``workspace.frame`` (Requirement 4.2). Guarded by the caller so
        it is never invoked when ``workspace.event.enabled`` is false and the
        publisher was not created (Requirement 4.5).
        """
        msg = WorkspaceBoundaryEvent()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.workspace_frame
        msg.arm = arm
        normal = result.normal
        msg.normal.x, msg.normal.y, msg.normal.z = (
            float(normal[0]), float(normal[1]), float(normal[2]))
        msg.outward_speed = float(result.outward_speed)
        msg.penetration = float(result.penetration)
        self.pub_boundary_event.publish(msg)

    def param(self, name):
        """Return a declared parameter value; strategies use this accessor."""
        return self.get_parameter(name).value

    def real_pose_callback(self, msg):
        self.p_real_right = np.array([msg.ee_pose_right.position.x, msg.ee_pose_right.position.y, msg.ee_pose_right.position.z])
        self.q_real_right = np.array([msg.ee_pose_right.orientation.x, msg.ee_pose_right.orientation.y, msg.ee_pose_right.orientation.z, msg.ee_pose_right.orientation.w])
        self.p_real_left = np.array([msg.ee_pose_left.position.x, msg.ee_pose_left.position.y, msg.ee_pose_left.position.z])
        self.q_real_left = np.array([msg.ee_pose_left.orientation.x, msg.ee_pose_left.orientation.y, msg.ee_pose_left.orientation.z, msg.ee_pose_left.orientation.w])
        if self.is_initialized:
            return
        self.p_curr_right, self.q_curr_right = self.p_real_right.copy(), self.q_real_right.copy()
        self.p_curr_left, self.q_curr_left = self.p_real_left.copy(), self.q_real_left.copy()
        if self.workspace_enabled:
            # Requirement 1.4: clamp the initial reference seed once so the
            # reference starts inside the region even when the real EE pose lies
            # outside it. Only the position is clamped; orientation is untouched.
            for arm in ('left', 'right'):
                limiter = self.workspace_limiters.get(arm)
                if limiter is not None:
                    setattr(self, f'p_curr_{arm}',
                            limiter.seed(getattr(self, f'p_curr_{arm}')))
        self.v_curr_right = self.w_curr_right = np.zeros(3)
        self.v_curr_left = self.w_curr_left = np.zeros(3)
        self.is_initialized = True
        self.get_logger().info('Targets initialized from the current robot poses.')

    def _command_pose_callback(self, arm, msg):
        """Cache the pose the robot is actually commanded to follow on
        /qp/target_state/<arm> (the blended policy output when blending is
        active). Used in shared mode to re-anchor the teleop integration so the
        operator's target tracks the reference the robot follows rather than
        drifting on an independent integrator (see __init__)."""
        self._anchor_pos[arm] = np.array([
            msg.pose.position.x, msg.pose.position.y, msg.pose.position.z])
        self._anchor_quat[arm] = np.array([
            msg.pose.orientation.x, msg.pose.orientation.y,
            msg.pose.orientation.z, msg.pose.orientation.w])

    def add_strategy(self, strategy):
        strategy.init_strategy(self)

    def set_target_publishing(self, enabled):
        """Enable or suppress QP target publication without changing state."""
        self.target_publishing_enabled = bool(enabled)

    def claim_motion(self, arm, owner):
        """Give an autonomous component exclusive control of one arm target."""
        if arm not in ('left', 'right'):
            self.get_logger().error(f"Unknown arm '{arm}'.")
            return False
        current_owner = self.motion_owner[arm]
        if current_owner not in ('teleop', owner):
            self.get_logger().warn(
                '[MOTION] event=claim_rejected arm=%s requested_owner=%s '
                'current_owner=%s' % (arm, owner, current_owner))
            return False
        self.motion_owner[arm] = owner
        self.get_logger().info(
            '[MOTION] event=owner_changed arm=%s previous_owner=%s owner=%s '
            'mode=%s target=%s actual=%s anchor=%s' % (
                arm, current_owner, owner, getattr(self, f'mode_{arm}'),
                self._format_vector(getattr(self, f'p_curr_{arm}')),
                self._format_vector(getattr(self, f'p_real_{arm}')),
                self._format_vector(self._anchor_pos[arm])))
        return True

    def release_motion(self, arm, owner):
        """Return an arm to teleop and seed its target from the achieved pose."""
        if arm not in ('left', 'right') or self.motion_owner[arm] != owner:
            current_owner = self.motion_owner.get(arm, '<invalid>')
            self.get_logger().warn(
                '[MOTION] event=release_rejected arm=%s requested_owner=%s '
                'current_owner=%s' % (arm, owner, current_owner))
            return False
        real_position = getattr(self, f'p_real_{arm}')
        real_orientation = getattr(self, f'q_real_{arm}')
        previous_target = getattr(self, f'p_curr_{arm}').copy()
        previous_anchor = (None if self._anchor_pos[arm] is None
                           else self._anchor_pos[arm].copy())
        if real_position is not None and real_orientation is not None:
            setattr(self, f'p_curr_{arm}', real_position.copy())
            setattr(self, f'q_curr_{arm}', real_orientation.copy())
            # The next TELEOP integration tick uses the blended-command anchor
            # in shared mode. Move that anchor to the achieved pose too; if it
            # retained the last pre-release command, _update_arm() would undo
            # this handback seed immediately and could command a visible snap.
            if self._reanchor:
                self._anchor_pos[arm] = real_position.copy()
                self._anchor_quat[arm] = real_orientation.copy()
        setattr(self, f'v_curr_{arm}', np.zeros(3))
        setattr(self, f'w_curr_{arm}', np.zeros(3))
        setattr(self, f'mode_{arm}', 'TELEOP')
        self.motion_owner[arm] = 'teleop'
        self.get_logger().info(
            '[MOTION] event=owner_changed arm=%s previous_owner=%s owner=teleop '
            'mode=TELEOP previous_target=%s actual=%s previous_anchor=%s '
            'handoff_anchor=%s' % (
                arm, owner, self._format_vector(previous_target),
                self._format_vector(real_position),
                self._format_vector(previous_anchor),
                self._format_vector(self._anchor_pos[arm])))
        return True

    def set_teleop_velocity(self, arm, vx, vy, vz, wx=0.0, wy=0.0, wz=0.0):
        if arm not in ('left', 'right'):
            self.get_logger().error(f"Unknown arm '{arm}'.")
            return False
        if self.motion_owner[arm] != 'teleop':
            return False
        setattr(self, f'mode_{arm}', 'TELEOP')
        setattr(self, f'v_curr_{arm}', np.array([vx, vy, vz], dtype=float))
        setattr(self, f'w_curr_{arm}', np.array([wx, wy, wz], dtype=float))
        return True

    def set_goal_pose(self, arm, x, y, z, qx=None, qy=None, qz=None, qw=None,
                      duration_s=None, source='teleop', profile='min_jerk'):
        if arm not in ('left', 'right') or not self.is_initialized:
            return False
        if self.motion_owner[arm] != source:
            return False
        q_curr = getattr(self, f'q_curr_{arm}')
        q_goal = np.array([qx if qx is not None else q_curr[0], qy if qy is not None else q_curr[1], qz if qz is not None else q_curr[2], qw if qw is not None else q_curr[3]])
        norm = np.linalg.norm(q_goal)
        if norm < 1e-6:
            self.get_logger().warn('Ignoring goal with a zero quaternion.')
            return False
        mode = 'LINEAR' if profile == 'linear' else 'MIN_JERK'
        setattr(self, f'mode_{arm}', mode)
        setattr(self, f'p_start_{arm}', getattr(self, f'p_curr_{arm}').copy())
        setattr(self, f'p_goal_{arm}', np.array([x, y, z], dtype=float))
        setattr(self, f'q_start_{arm}', q_curr.copy())
        setattr(self, f'q_goal_{arm}', q_goal / norm)
        setattr(self, f'traj_duration_{arm}', self.traj_duration if duration_s is None else float(duration_s))
        setattr(self, f'traj_start_time_{arm}', self.now_seconds())
        self.get_logger().info(
            '[MOTION] event=goal_accepted arm=%s owner=%s mode=%s profile=%s '
            'start=%s goal=%s duration_s=%.3f actual=%s' % (
                arm, source, mode, profile,
                self._format_vector(getattr(self, f'p_start_{arm}')),
                self._format_vector(getattr(self, f'p_goal_{arm}')),
                getattr(self, f'traj_duration_{arm}'),
                self._format_vector(getattr(self, f'p_real_{arm}'))))
        return True

    @staticmethod
    def _format_vector(value):
        """Compact, stable vector formatting for grep-friendly diagnostics."""
        if value is None:
            return 'none'
        array = np.asarray(value, dtype=float).reshape(-1)
        return '[' + ','.join(f'{item:.4f}' for item in array) + ']'

    def _log_motion_snapshot(self, arm, now):
        """Log autonomous target/actual progress at a bounded rate."""
        if not self.motion_debug_enabled or self.motion_owner[arm] == 'teleop':
            return
        if now - self._last_motion_debug[arm] < self.motion_debug_period_s:
            return
        self._last_motion_debug[arm] = now
        target = getattr(self, f'p_curr_{arm}')
        actual = getattr(self, f'p_real_{arm}')
        error = (float(np.linalg.norm(target - actual))
                 if target is not None and actual is not None else float('nan'))
        self.get_logger().info(
            '[MOTION] event=snapshot arm=%s owner=%s mode=%s target=%s actual=%s '
            'target_error_m=%.4f goal=%s anchor=%s commanded_twist=%s' % (
                arm, self.motion_owner[arm], getattr(self, f'mode_{arm}'),
                self._format_vector(target), self._format_vector(actual), error,
                self._format_vector(getattr(self, f'p_goal_{arm}')),
                self._format_vector(self._anchor_pos[arm]),
                self._format_vector(getattr(self, f'v_curr_{arm}'))))

    def set_active_arm(self, arm, *, source='teleop'):
        """Publish the device-independent operator arm selection."""
        value = str(arm).strip().lower()
        if value not in ('left', 'right'):
            self.get_logger().warn(
                f"Ignoring invalid active arm '{arm}' from {source}; expected "
                "'left' or 'right'.")
            return False

        previous = self.active_arm
        self.active_arm = value
        self.pub_active_arm.publish(String(data=value))
        if previous != value:
            self.get_logger().info(
                f"Operator active arm changed by {source}: "
                f"'{previous or '<unknown>'}' -> '{value}'.")
        return True

    def now_seconds(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def is_windup_safe(self, p_tgt, q_tgt, p_real, q_real):
        if p_real is None or q_real is None:
            return False, 1.0
        position_error = np.linalg.norm(p_tgt - p_real)
        rotation_error = 2.0 * np.arccos(np.clip(abs(np.dot(q_tgt, q_real)), 0.0, 1.0))
        stress = max(position_error / self.max_spring_dist, rotation_error / self.max_spring_angle)
        return position_error < self.max_spring_dist and rotation_error < self.max_spring_angle, float(np.clip(stress, 0.0, 1.0))

    @staticmethod
    def quaternion_multiply(q1, q0):
        x1, y1, z1, w1 = q1
        x0, y0, z0, w0 = q0
        return np.array([w1*x0 + x1*w0 + y1*z0 - z1*y0, w1*y0 - x1*z0 + y1*w0 + z1*x0, w1*z0 + x1*y0 - y1*x0, w1*w0 - x1*x0 - y1*y0 - z1*z0])

    def integrate_angular_velocity(self, q, w):
        q_next = q + 0.5 * self.quaternion_multiply(np.array([*w, 0.0]), q) * self.dt
        return q_next / np.linalg.norm(q_next)

    @staticmethod
    def compute_min_jerk(p0, pf, t, duration):
        if t <= 0.0:
            return p0, np.zeros(3)
        if t >= duration:
            return pf, np.zeros(3)
        tau = t / duration
        return p0 + (pf - p0) * (10*tau**3 - 15*tau**4 + 6*tau**5), (pf - p0) / duration * (30*tau**2 - 60*tau**3 + 30*tau**4)

    @staticmethod
    def compute_linear(p0, pf, t, duration):
        """Constant-velocity (linear) interpolation from p0 to pf over duration.

        Returns (position, velocity).  Velocity is constant and nonzero during
        [0, duration], zero outside.  This produces a straight-line motion at
        uniform speed — easier for the QP to track than min-jerk because there
        are no acceleration/deceleration phases that can cause overshoot.
        """
        if t <= 0.0:
            return p0.copy(), np.zeros(3)
        if t >= duration:
            return pf.copy(), np.zeros(3)
        ratio = t / duration
        velocity = (pf - p0) / duration
        return p0 + (pf - p0) * ratio, velocity

    @staticmethod
    def slerp(q0, q1, ratio):
        q0, q1 = q0 / np.linalg.norm(q0), q1 / np.linalg.norm(q1)
        dot = np.dot(q0, q1)
        if dot < 0.0:
            q1, dot = -q1, -dot
        if dot > 0.9995:
            result = q0 + ratio * (q1 - q0)
            return result / np.linalg.norm(result)
        theta = np.arccos(np.clip(dot, -1.0, 1.0))
        return (np.sin((1.0 - ratio) * theta) * q0 + np.sin(ratio * theta) * q1) / np.sin(theta)

    def _update_arm(self, arm, now):
        if getattr(self, f'mode_{arm}') == 'TELEOP':
            safe, stress = self.is_windup_safe(getattr(self, f'p_curr_{arm}'), getattr(self, f'q_curr_{arm}'), getattr(self, f'p_real_{arm}'), getattr(self, f'q_real_{arm}'))
            if self.safety_policy == 'hold' and not safe:
                self.set_teleop_velocity(arm, 0.0, 0.0, 0.0)
            else:
                # Base pose the operator's twist integrates ON TOP OF. In shared
                # mode we RE-ANCHOR on the reference the robot is actually
                # following (/qp/target_state/<arm> -- the blended policy when
                # blending is active), so the teleop target cannot drift away
                # from it. Falls back to our own previous target until the first
                # command arrives (and in pure mode, where _reanchor is False).
                if self._reanchor and self._anchor_pos[arm] is not None:
                    p_base = self._anchor_pos[arm]
                    q_base = self._anchor_quat[arm]
                else:
                    p_base = getattr(self, f'p_curr_{arm}')
                    q_base = getattr(self, f'q_curr_{arm}')
                limiter = (self.workspace_limiters.get(arm)
                           if self.workspace_enabled else None)
                if limiter is not None:
                    # Workspace clamp (position only, Requirements 1.1-1.3):
                    # integrate the candidate FROM p_base, project it back into
                    # the arm's reachable region, and publish the tangent
                    # (outward-normal-removed) velocity so the reference stops
                    # cleanly at the boundary (Requirement 3.3). The ClampResult
                    # is stashed so Task 5.2 can publish a WorkspaceBoundaryEvent.
                    v_curr = getattr(self, f'v_curr_{arm}')
                    p_next = p_base + v_curr * self.dt
                    result = limiter.project(p_next, v_curr)
                    setattr(self, f'p_curr_{arm}', result.position)
                    setattr(self, f'v_curr_{arm}', result.velocity)
                    self._last_clamp[arm] = result
                    # Requirement 4.1/4.5: on the rising edge of a contact,
                    # publish a WorkspaceBoundaryEvent -- but only when event
                    # emission is enabled (the publisher is None otherwise, so
                    # clamping still happens with no events published).
                    if result.boundary_hit and self.pub_boundary_event is not None:
                        self._publish_boundary_event(arm, result)
                else:
                    # Unbounded integration (workspace disabled), from p_base.
                    setattr(self, f'p_curr_{arm}',
                            p_base + getattr(self, f'v_curr_{arm}') * self.dt)
                setattr(self, f'q_curr_{arm}',
                        self.integrate_angular_velocity(q_base, getattr(self, f'w_curr_{arm}')))
            if arm == 'right':
                self.stress_right = stress
            else:
                self.stress_left = stress
        else:
            t = now - getattr(self, f'traj_start_time_{arm}')
            duration = getattr(self, f'traj_duration_{arm}')
            mode = getattr(self, f'mode_{arm}')
            if mode == 'LINEAR':
                p, v = self.compute_linear(getattr(self, f'p_start_{arm}'), getattr(self, f'p_goal_{arm}'), t, duration)
            else:
                p, v = self.compute_min_jerk(getattr(self, f'p_start_{arm}'), getattr(self, f'p_goal_{arm}'), t, duration)
            setattr(self, f'p_curr_{arm}', p)
            setattr(self, f'v_curr_{arm}', v)
            ratio = float(np.clip(t / duration, 0.0, 1.0))
            setattr(self, f'q_curr_{arm}', self.slerp(getattr(self, f'q_start_{arm}'), getattr(self, f'q_goal_{arm}'), ratio))
            setattr(self, f'w_curr_{arm}', np.zeros(3))

    def _target_message(self, arm):
        msg = QpTarget()
        # Stamp the header at publish time so cross-machine latency on the
        # docker->robot path can be measured with `ros2 topic delay`
        # (requires the two clocks to be synchronised; see latency_tools/).
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.base_frame
        p, q = getattr(self, f'p_curr_{arm}'), getattr(self, f'q_curr_{arm}')
        v, w = getattr(self, f'v_curr_{arm}'), getattr(self, f'w_curr_{arm}')
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = map(float, p)
        msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = map(float, q)
        msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z = map(float, v)
        msg.twist.angular.x, msg.twist.angular.y, msg.twist.angular.z = map(float, w)
        return msg

    def create_gripper_marker_array(self, position, orientation, namespace, stress):
        values = np.asarray(self.param('visualization.gripper_parts'), dtype=float).reshape(-1, 6)
        result, now = MarkerArray(), self.get_clock().now().to_msg()
        for marker_id, values_for_part in enumerate(values):
            offset, size = values_for_part[:3], values_for_part[3:]
            marker = Marker()
            marker.header.frame_id, marker.header.stamp = self.base_frame, now
            marker.ns, marker.id, marker.type, marker.action = namespace, marker_id, Marker.CUBE, Marker.ADD
            q_vec, q_w = orientation[:3], orientation[3]
            rotated = offset + 2.0 * q_w * np.cross(q_vec, offset) + 2.0 * np.cross(q_vec, np.cross(q_vec, offset))
            marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = map(float, position + rotated)
            marker.pose.orientation.x, marker.pose.orientation.y, marker.pose.orientation.z, marker.pose.orientation.w = map(float, orientation)
            marker.scale.x, marker.scale.y, marker.scale.z = map(float, size)
            marker.color.r, marker.color.g, marker.color.b = stress, 1.0 - stress, 0.0
            marker.color.a = float(self.param('visualization.gripper_alpha'))
            result.markers.append(marker)
        return result

    def control_loop(self):
        if not self.is_initialized or not self.target_publishing_enabled:
            return
        now = self.now_seconds()
        self.grasp_module.tick()
        for arm in ('right', 'left'):
            self._update_arm(arm, now)
            self._log_motion_snapshot(arm, now)
        self.pub_right.publish(self._target_message('right'))
        self.pub_left.publish(self._target_message('left'))
        if self.visualization_enabled:
            self.pub_marker_right.publish(self.create_gripper_marker_array(self.p_curr_right, self.q_curr_right, 'right_gripper_target', self.stress_right))
            self.pub_marker_left.publish(self.create_gripper_marker_array(self.p_curr_left, self.q_curr_left, 'left_gripper_target', self.stress_left))

    def request_gripper(self, side, action, source='unknown'):
        """Submit a generic open/close intent from any input peripheral."""
        return self.grasp_module.request_gripper(side, action, source)

    def is_gripper_closed(self, side):
        """Return the ACTUAL physical gripper state for the active backend.

        Input strategies (Haption, RViz, joypad, keyboard, ...) MUST call this
        before toggling their open/close intent, instead of maintaining a
        locally-cached flag. A flag that flips unconditionally on every button
        press desynchronizes from reality whenever a grasp/close attempt fails
        partway through (for example, a PREGRASP/FINAL_APPROACH timeout). The
        fingers never actually closed, so the next press must send 'close'
        again, not 'open'.
        """
        return self.grasp_module.is_gripper_closed(side)

    def _command_gripper_position(self, side, position, duration_s):
        """Publish a low-level finger trajectory to an arbitrary joint position.

        This is the single point through which any gripper setpoint reaches the
        controller; all grasp backends route their commands here.
        """
        if side not in ('left', 'right'):
            self.get_logger().error(f"Invalid gripper side: {side}.")
            return
        msg, point = JointTrajectory(), JointTrajectoryPoint()
        msg.joint_names = [self.param(f'grippers.{side}.joint_name')]
        point.positions = [float(position)]
        duration = float(duration_s)
        point.time_from_start = Duration(sec=int(duration), nanosec=int((duration % 1.0) * 1e9))
        msg.points = [point]
        (self.pub_gripper_left if side == 'left' else self.pub_gripper_right).publish(msg)

    def _command_gripper_fingers(self, side, action):
        """Publish a low-level finger trajectory; only the grasp module calls this."""
        if side not in ('left', 'right') or action not in ('open', 'close'):
            self.get_logger().error(f"Invalid gripper command: {side}/{action}.")
            return
        position_name = 'open_position' if action == 'open' else 'closed_position'
        self._command_gripper_position(
            side, self.param(f'grippers.{side}.{position_name}'),
            self.param('grippers.command_duration_s'))

    def _command_gripper_close_to_width(self, side, width_m):
        """Close the fingers onto an object of physical width ``width_m``.

        Maps the desired fingertip gap (object width minus the squeeze margin)
        to a finger joint value via the two-point calibration (open/closed) and
        publishes it. Falls back to the flat ``closed_position`` when the
        feature is disabled or the width is missing/invalid, so callers can
        always route closure through here.
        """
        if side not in ('left', 'right'):
            self.get_logger().error(f"Invalid gripper side: {side}.")
            return
        open_joint = float(self.param(f'grippers.{side}.open_position'))
        closed_joint = float(self.param(f'grippers.{side}.closed_position'))
        duration = self.param('grippers.command_duration_s')

        if (not bool(self.param('grippers.width_close.enabled'))
                or width_m is None
                or not np.isfinite(width_m)
                or width_m <= 0.0):
            # Dimension-based closure unavailable: fall back to the flat close.
            self._command_gripper_position(side, closed_joint, duration)
            return

        gap_open = float(self.param(f'grippers.{side}.jaw_gap_open_m'))
        gap_closed = float(self.param(f'grippers.{side}.jaw_gap_closed_m'))
        squeeze = float(self.param('grippers.grasp_squeeze_m'))

        # Target fingertip gap: close slightly past the object surface.
        target_gap = float(width_m) - squeeze

        denom = gap_open - gap_closed
        if abs(denom) < 1e-9:
            joint = closed_joint
        else:
            joint = closed_joint + (open_joint - closed_joint) * (
                (target_gap - gap_closed) / denom)

        # Clamp to the valid joint range (handle either joint ordering).
        low, high = (closed_joint, open_joint) if closed_joint <= open_joint else (
            open_joint, closed_joint)
        joint = max(low, min(high, joint))

        self._command_gripper_position(side, joint, duration)


def main(args=None):
    rclpy.init(args=args)
    manager = TargetManager()
    selected = str(manager.param('strategy')).lower()
    strategies = {
        'joypad': JoypadStrategy,
        'keyboard': KeyboardStrategy,
        'rviz': RVizStrategy,
        'haption_direct': lambda: HaptionStrategyFactory.create_strategy('direct'),
        'haption_clutch': lambda: HaptionStrategyFactory.create_strategy('clutch'),
        'haption_joystick': lambda: HaptionStrategyFactory.create_strategy('joystick'),
    }
    if selected not in strategies:
        manager.get_logger().error(f"Unknown strategy '{selected}'. Falling back to RViz.")
        selected = 'rviz'
    manager.add_strategy(strategies[selected]())
    manager.get_logger().info(f'Teleoperation started with strategy: {selected}.')
    try:
        rclpy.spin(manager)
    finally:
        manager.destroy_node()
        rclpy.shutdown()
