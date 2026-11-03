"""Target manager shared by all TRIAGo arm teleoperation input devices."""

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy)
from std_msgs.msg import ColorRGBA, String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from triago_qp_msgs.msg import QpState, QpTarget
from visualization_msgs.msg import Marker, MarkerArray

from .grasp_module_manager import GraspModuleManager
from .haptic_cues import HapticCueBridge
from .strategies import HaptionStrategyFactory
from .strategies.joypad_strategy import JoypadStrategy
from .strategies.keyboard_strategy import KeyboardStrategy
from .strategies.rviz_strategy import RVizStrategy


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
        self.safety_policy = self.param('safety.target_policy')
        self.max_spring_dist = float(self.param('safety.max_position_error_m'))
        self.max_spring_angle = float(self.param('safety.max_orientation_error_rad'))
        self.track_max_lead_m = float(self.param('grasp_module.track_max_lead_m'))
        self.track_max_lead_rad = float(self.param('grasp_module.track_max_lead_rad'))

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
        # PURE mode has no arbitrator, hence no reference marker: draw the
        # target the QP is tracking on the arbitrator's own RViz topics, so the
        # same displays show "what the QP follows" with or without assistance
        # (in SHARED mode the arbitrator publishes them instead).
        self.pub_ref_markers = {}
        self._ref_marker_shown = set()
        if self.teleop_mode == 'pure':
            self.pub_ref_markers = {
                arm: self.create_publisher(MarkerArray, f'/rviz/arbitrator_{arm}', 1)
                for arm in ('left', 'right')}
        self.get_logger().info(
            f"Teleop mode: {self.teleop_mode.upper()}. Publishing right target on "
            f"'{right_target_topic}', left target on '{left_target_topic}'.")
        self.pub_gripper_left = self.create_publisher(
            JointTrajectory, self.param('grippers.left.command_topic'), 10)
        self.pub_gripper_right = self.create_publisher(
            JointTrajectory, self.param('grippers.right.command_topic'), 10)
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
        # Time (s) at which each arm last went back to teleop, so input strategies
        # can soft-start the operator's velocity command (see release_motion).
        self.teleop_resume_time = {'left': None, 'right': None}
        self.motion_debug_enabled = bool(self.param('debug.motion.enabled'))
        self.motion_debug_period_s = max(
            0.1, float(self.param('debug.motion.period_s')))
        self._last_motion_debug = {'left': -float('inf'), 'right': -float('inf')}
        self.p_start_right = self.p_goal_right = np.zeros(3)
        self.p_start_left = self.p_goal_left = np.zeros(3)
        self.q_start_right = self.q_goal_right = np.array([0.0, 0.0, 0.0, 1.0])
        self.q_start_left = self.q_goal_left = np.array([0.0, 0.0, 0.0, 1.0])
        self.traj_start_time_right = self.traj_start_time_left = 0.0
        # (kp_lin, v_max_lin, kp_ang, w_max_ang) for mode_{arm} == 'TRACK',
        # set by set_goal_pose(profile='track'); unused defaults until then.
        self.track_gains_right = self.track_gains_left = (1.0, 0.1, 1.0, 0.6)
        self.stress_right = self.stress_left = 0.0
        # Strategies may suppress QP output while a device is initializing.
        self.target_publishing_enabled = True
        self.traj_duration_right = self.traj_duration_left = self.traj_duration
        self.grasp_module = GraspModuleManager(self)
        self.haptic_cues = HapticCueBridge(self)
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
            # Haption cues (see haptic_cues.py): ownership flag + grasp-ready
            # pulses for the force router of haption_force_manager.
            'haption.cues.enabled': True,
            'haption.autonomous_topic': 'virtuose/autonomous_motion',
            'haption.cue_topic': 'virtuose/haptic_cue',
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
            # against the pre-grasp pose, this is the pose the operator commits
            # from -- it must be a CLEAR hover point, i.e. far enough back that
            # the ~0.14 m gripper collision capsule does not overlap the object
            # (otherwise the still-active CBF fights the operator trying to
            # reach it).
            'grasp_module.pregrasp_distance_m': 0.18,
            # CBF-compatible PREGRASP standoff: the effective pregrasp/top-down
            # offset used at runtime is max(the configured *_pregrasp_distance_m
            # above, object_radius + gripper_capsule_reach_m + cbf_safety_margin_m
            # + pregrasp_clearance_slack_m), computed PER OBJECT from its actual
            # radius/half-height (see GraspModuleManager._min_pregrasp_standoff).
            # This guarantees the hover point clears the CBF's gripper<->object
            # barrier without a single flat number having to be conservative
            # enough for the largest object (and therefore too far for smaller
            # ones).
            #
            # gripper_capsule_reach_m: forward reach of the gripper's collision
            # capsule from the EE frame, along the approach axis.
            # Empirically calibrated: at 0.14, /grasp_module/error/<arm>
            # showed pos_error STALLED at 0.057m (ori_error kept decreasing --
            # the textbook signature of a real CBF barrier holding a hard
            # line, not a slow approach) while trying to reach the pregrasp
            # pose. Required reach = 0.14 + 0.057 = 0.197 -- matches the raw
            # capsule geometry in cbf_optimizer.cpp's CASE B (T_offset.z 0.11
            # + capsule_half_length 0.035 + radius 0.065 = 0.21) almost
            # exactly, confirming that derivation was right all along.
            'grasp_module.gripper_capsule_reach_m': 0.20,
            # Must match triago_cbf_constructor/include/triago_cbf_constructor/
            # cbf_optimizer.hpp's safety_margin_ (0.03m). Duplicated here because
            # the CBF constant isn't runtime-queryable from Python; keep in sync.
            'grasp_module.cbf_safety_margin_m': 0.03,
            # Extra lift of the TOP-DOWN pregrasp / GRASP-READY pose along the
            # table normal (up), on top of the standoff distance. Lateral
            # grasps are NOT lifted: their pregrasp stays at the height of
            # the grasp point so GRASP_ALIGN does not first drive the arm down.
            'grasp_module.pregrasp_height_offset_m': 0.05,
            # GRASP READY semaphore: blinking green sphere above the object.
            'visualization.grasp_ready_blink_hz': 2.0,
            'visualization.grasp_ready_sphere_diameter_m': 0.05,
            # Extra slack so the hover point sits clearly outside the barrier
            # instead of exactly on its boundary (tracking/estimation jitter).
            'grasp_module.pregrasp_clearance_slack_m': 0.02,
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
            # FINAL_APPROACH/LIFT position tolerance. Too tight a value makes
            # FINAL_APPROACH unable to succeed whenever a CBF pair besides the
            # (already-relaxed) gripper<->target-object one is active near the
            # grasp point (e.g. the table): the error plateaus just outside
            # the tolerance and every attempt times out. 0.015 hit exactly that
            # (observed live: a persistent ~0.022m error until timeout), so
            # 0.025 is the tightest value that stays above that plateau. Was
            # 0.035; go lower only together with a contact-based trigger.
            'grasp_module.position_tolerance_m': 0.025,
            'grasp_module.orientation_tolerance_rad': 0.10,
            'grasp_module.align_speed_mps': 0.15,
            # Slow enough that the QP tracks the insertion reference (a too-fast
            # reference's p_real lag was misread as a Gazebo contact).
            'grasp_module.final_approach_speed_mps': 0.06,
            # Velocity law for every autonomous phase (ALIGN, FINAL_APPROACH,
            # LIFT, retreats): v = v_max*tanh(kp*dist/v_max)
            # recomputed every tick from the REAL measured pose -- not a preplanned time-
            # parameterized carrot. This can't be outrun by CBF-throttled
            # tracking lag the way a fixed-duration trajectory can, and it
            # decelerates smoothly on its own as the error shrinks.
            'grasp_module.track_kp_lin': 1.5,
            'grasp_module.track_kp_ang': 1.5,
            'grasp_module.track_w_max_radps': 0.6,
            # Max distance/angle the TRACK target may lead the REAL pose. The
            # QP acts on (target - real), so some lead is required for the arm
            # to move at all; the cap keeps a CBF-blocked arm from being
            # outrun by a runaway target.
            'grasp_module.track_max_lead_m': 0.05,
            'grasp_module.track_max_lead_rad': 0.15,
            'grasp_module.lift_speed_mps': 0.08,
            # Speed cap of the release/abort/handover retreat (TRACK mode).
            'grasp_module.retreat_speed_mps': 0.10,
            # Hard cap on the release/abort/handover retreat: if the arm is not
            # within retreat_position_tolerance_m of the retreat target after
            # this long, the retreat is given up on and the CBF pairs are
            # restored / the arm handed back to teleop anyway, regardless of
            # measured position, so the operator is never left without an arm
            # indefinitely. A WARN is logged when this fires.
            #
            # A prior version tried alternative retreat directions (up,
            # sideways) once stalled, recomputed from wherever the arm had
            # reached, instead of giving up. That was reverted: during a
            # handover departure the CBF's giver<->receiver end-effector pair
            # is deliberately relaxed (see cbf_optimizer.cpp's
            # relaxHandoverContactPairs), so a direction chosen blind to the
            # other arm's position could walk the two grippers into each
            # other -- which is what happened live.
            'grasp_module.retreat_timeout_s': 5.0,
            'grasp_module.retreat_position_tolerance_m': 0.02,
            'grasp_module.retreat_debug_period_s': 0.25,
            # TEST MODE: when true, releasing a held object (simple release OR
            # handover departure) skips the backing-out retreat motion entirely
            # -- RELEASED is published (restoring the CBF collision pairs) and
            # the arm handed back to teleop immediately, right where it is.
            # This exists to observe whether the QP/CBF alone (with the target
            # reanchored to the achieved -- possibly still-close -- pose) drives
            # a clean separation on its own, without the retreat motion helping
            # it. Leave false for normal operation.
            'grasp_module.retreat_skip_motion': False,
            # Period (s) of the PROGRESS / READY log lines of the grasp machinery.
            'grasp_module.log_period_s': 0.5,
            'grasp_module.timeout_scale': 1.0,
            'grasp_module.min_timeout_margin_s': 1.0,
            'grasp_module.final_approach_timeout_s': 10.0,
            'grasp_module.close_timeout_s': 3.0,
            # On lift timeout with the object attached, the grasp is treated as
            # successful (enter HOLD), so this deadline is just a short fallback.
            'grasp_module.lift_timeout_s': 3.0,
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
            # Measured against the PRE-GRASP (standoff) pose.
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
            # Handover: where along a held cylinder the RECEIVER may grasp
            # (see handover_grasp_band.py).
            'grasp_module.handover_end_margin_fraction': 0.20,
            'grasp_module.handover_min_grip_separation_m': 0.05,
            'grasp_module.handover_mid_guard_m': 0.02,
            # CBF gripper capsule radius (cbf_optimizer.cpp): sizes the LIFT so
            # the other hand can grasp low (lift_clearance.py).
            'grasp_module.gripper_capsule_radius_m': 0.065,
            # Steadies the pre-grasp while the operator lines up with it: the
            # candidate's free parameters (cylinder yaw/height, box height)
            # only follow the EE once it moves more than candidate_leash_m,
            # and another candidate must beat the shown one by
            # candidate_switch_margin (combined pos + 0.1*ori error) to
            # replace it. 0 restores the old follow-the-EE behavior.
            'grasp_module.candidate_leash_m': 0.04,
            'grasp_module.candidate_switch_margin': 0.03,
            # The leash shrinks when the EE is misplaced with respect to the
            # shown pre-grasp: from the GRASP READY STAY thresholds (still
            # lining up) to these errors (clearly misplaced), where the pose
            # follows the raw EE.
            'grasp_module.candidate_leash_release_position_m': 0.12,
            'grasp_module.candidate_leash_release_orientation_rad': 0.6,
            # GRASP_ALIGN centering (before the straight-line insertion). The
            # gripper is first driven onto the object's approach axis at a small
            # standoff so the insertion is a pure straight push and the fingers
            # straddle the object instead of sweeping into its side.
            # Align tolerances are relaxed so an achievable alignment does not
            # time out and abort.
            'grasp_module.align_centering_tol_m': 0.025,
            'grasp_module.align_orientation_tol_rad': 0.143,
            'grasp_module.align_standoff_m': 0.03,
            'grasp_module.align_timeout_s': 5.0,
            'grasp_module.world_sdf_path': '',
            'grasp_module.grasp_strategies_yaml': '',
            'grasp_module.registry_yaml': '',
            'grasp_module.scene_yaml': '',
            'safety.target_policy': 'disabled',
            'safety.max_position_error_m': 0.10,
            'safety.max_orientation_error_rad': 0.15,
            'visualization.frame_id': 'base_footprint',
            'visualization.gripper_parts': [
                -0.05, 0.0, 0.0, 0.04, 0.09, 0.04,
                -0.003, 0.04, 0.0, 0.06, 0.01, 0.02,
                -0.003, -0.04, 0.0, 0.06, 0.01, 0.02,
            ],
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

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
        if current_owner == 'teleop' and owner != 'teleop':
            # Reseed the target from the measured pose before autonomy takes
            # over: it is not guaranteed the arm is actually AT the last
            # teleop reference the moment an autonomous action (grasp
            # request, handover, ...) claims it -- CBF interference or
            # operator lag can leave p_curr stale. Starting the autonomous
            # motion from p_real instead avoids inheriting that drift as a
            # silent jump once TRACK motion begins.
            real_position = getattr(self, f'p_real_{arm}')
            real_orientation = getattr(self, f'q_real_{arm}')
            if real_position is not None and real_orientation is not None:
                setattr(self, f'p_curr_{arm}', real_position.copy())
                setattr(self, f'q_curr_{arm}', real_orientation.copy())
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
        self.teleop_resume_time[arm] = self.now_seconds()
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
                      duration_s=None, source='teleop', profile='min_jerk',
                      kp_lin=None, v_max_lin=None, kp_ang=None, w_max_ang=None):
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
        if profile == 'track':
            mode = 'TRACK'
        elif profile == 'linear':
            mode = 'LINEAR'
        else:
            mode = 'MIN_JERK'
        setattr(self, f'mode_{arm}', mode)
        setattr(self, f'p_start_{arm}', getattr(self, f'p_curr_{arm}').copy())
        setattr(self, f'p_goal_{arm}', np.array([x, y, z], dtype=float))
        setattr(self, f'q_start_{arm}', q_curr.copy())
        setattr(self, f'q_goal_{arm}', q_goal / norm)
        setattr(self, f'traj_duration_{arm}', self.traj_duration if duration_s is None else float(duration_s))
        setattr(self, f'traj_start_time_{arm}', self.now_seconds())
        if mode == 'TRACK':
            # Caller (grasp module) supplies phase-specific gains/speed caps;
            # fall back to the current per-arm gains if it doesn't.
            prev = getattr(self, f'track_gains_{arm}')
            setattr(self, f'track_gains_{arm}', (
                float(kp_lin) if kp_lin is not None else prev[0],
                float(v_max_lin) if v_max_lin is not None else prev[1],
                float(kp_ang) if kp_ang is not None else prev[2],
                float(w_max_ang) if w_max_ang is not None else prev[3]))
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
        # Hamilton product q1 (x) q0, xyzw layout. The z-component was
        # missing its +z1*w0 term (verified against the standard Hamilton
        # product formula) -- this silently corrupted the z-axis component of
        # integrate_angular_velocity's TELEOP integration and would have done
        # the same to compute_track_velocity's orientation-error rotation
        # vector had it gone in uncorrected.
        x1, y1, z1, w1 = q1
        x0, y0, z0, w0 = q0
        return np.array([w1*x0 + x1*w0 + y1*z0 - z1*y0, w1*y0 - x1*z0 + y1*w0 + z1*x0, w1*z0 + x1*y0 - y1*x0 + z1*w0, w1*w0 - x1*x0 - y1*y0 - z1*z0])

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
    def _quat_conjugate(q):
        return np.array([-q[0], -q[1], -q[2], q[3]])

    @classmethod
    def _quat_to_rotvec(cls, q):
        """Axis-angle rotation vector (angle in radians) for a unit quaternion."""
        x, y, z, w = q
        if w < 0.0:  # shortest-path: force the equivalent w >= 0 representation
            x, y, z, w = -x, -y, -z, -w
        axis = np.array([x, y, z])
        n = np.linalg.norm(axis)
        if n < 1e-9:
            return np.zeros(3)
        angle = 2.0 * np.arctan2(n, w)
        return axis / n * angle

    @classmethod
    def compute_track_velocity(cls, p_real, p_goal, q_real, q_goal,
                                kp_lin, v_max_lin, kp_ang, w_max_ang):
        """Error-driven linear/angular velocity toward a FIXED goal pose.

        v = v_max * tanh(kp * dist / v_max) along the error direction:
        near-linear for small errors
        (smooth deceleration into the goal) and smoothly saturating to v_max
        for large ones (no hard-clipping discontinuity). Driven off the REAL
        measured pose every tick, so it can't run ahead of what the controller
        is actually achieving the way a time-parameterized carrot can.
        """
        error_lin = p_goal - p_real
        dist = float(np.linalg.norm(error_lin))
        if dist > 1e-5 and v_max_lin > 0.0:
            v = (error_lin / dist) * v_max_lin * np.tanh(kp_lin * dist / v_max_lin)
        else:
            v = np.zeros(3)

        rotvec = cls._quat_to_rotvec(
            cls.quaternion_multiply(q_goal, cls._quat_conjugate(q_real)))
        ang_dist = float(np.linalg.norm(rotvec))
        if ang_dist > 1e-5 and w_max_ang > 0.0:
            w = (rotvec / ang_dist) * w_max_ang * np.tanh(kp_ang * ang_dist / w_max_ang)
        else:
            w = np.zeros(3)

        return v, w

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
                setattr(self, f'p_curr_{arm}',
                        p_base + getattr(self, f'v_curr_{arm}') * self.dt)
                setattr(self, f'q_curr_{arm}',
                        self.integrate_angular_velocity(q_base, getattr(self, f'w_curr_{arm}')))
            if arm == 'right':
                self.stress_right = stress
            else:
                self.stress_left = stress
        elif getattr(self, f'mode_{arm}') == 'TRACK':
            p_real = getattr(self, f'p_real_{arm}')
            q_real = getattr(self, f'q_real_{arm}')
            if p_real is None or q_real is None:
                # No pose feedback yet: hold still rather than dead-reckon.
                setattr(self, f'v_curr_{arm}', np.zeros(3))
                setattr(self, f'w_curr_{arm}', np.zeros(3))
                return
            kp_lin, v_max_lin, kp_ang, w_max_ang = getattr(self, f'track_gains_{arm}')
            v, w = self.compute_track_velocity(
                p_real, getattr(self, f'p_goal_{arm}'),
                q_real, getattr(self, f'q_goal_{arm}'),
                kp_lin, v_max_lin, kp_ang, w_max_ang)
            setattr(self, f'v_curr_{arm}', v)
            setattr(self, f'w_curr_{arm}', w)
            # Integrate the published target on ITS OWN previous value (like
            # TELEOP) so it leads the real pose -- the QP needs a position
            # error to act on; a target re-anchored on p_real each tick leads
            # by only v*dt and the arm never starts moving. The velocity is
            # still driven by the REAL error, and the lead is capped so a
            # CBF-throttled arm can't be outrun by a runaway target.
            p_goal = getattr(self, f'p_goal_{arm}')
            p_new = getattr(self, f'p_curr_{arm}') + v * self.dt
            lead = p_new - p_real
            lead_norm = float(np.linalg.norm(lead))
            if lead_norm > self.track_max_lead_m:
                p_new = p_real + lead / lead_norm * self.track_max_lead_m
            if np.dot(p_goal - p_new, p_goal - p_real) < 0.0:
                p_new = p_goal.copy()  # never lead past the goal
            setattr(self, f'p_curr_{arm}', p_new)

            q_new = self.integrate_angular_velocity(getattr(self, f'q_curr_{arm}'), w)
            rotvec = self._quat_to_rotvec(
                self.quaternion_multiply(q_new, self._quat_conjugate(q_real)))
            lead_ang = float(np.linalg.norm(rotvec))
            if lead_ang > self.track_max_lead_rad:
                rotvec = rotvec / lead_ang * self.track_max_lead_rad
                half = 0.5 * self.track_max_lead_rad
                q_lead = np.array([*(rotvec / self.track_max_lead_rad * np.sin(half)), np.cos(half)])
                q_new = self.quaternion_multiply(q_lead, q_real)
                q_new = q_new / np.linalg.norm(q_new)
            setattr(self, f'q_curr_{arm}', q_new)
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

    # Same gripper silhouette as the arbitrator's x_ref marker.
    _GRIPPER_PARTS = (
        ((-0.05, 0.0, 0.0), (0.04, 0.09, 0.04)),
        ((-0.003, 0.04, 0.0), (0.06, 0.01, 0.02)),
        ((-0.003, -0.04, 0.0), (0.06, 0.01, 0.02)),
    )

    def _publish_reference_markers(self, arm, msg):
        """Gripper marker at the pure teleop target (green = full teleoperation)."""
        p, q = msg.pose.position, msg.pose.orientation
        q_vec = np.array([q.x, q.y, q.z])
        p_vec = np.array([p.x, p.y, p.z])
        markers = []
        for i, (offset_values, size) in enumerate(self._GRIPPER_PARTS):
            offset = np.asarray(offset_values, dtype=float)
            pos = (p_vec + offset + 2.0 * q.w * np.cross(q_vec, offset)
                   + 2.0 * np.cross(q_vec, np.cross(q_vec, offset)))
            m = Marker()
            m.header.frame_id = self.base_frame
            m.header.stamp = msg.header.stamp
            m.ns = f'arbitrator_{arm}'
            m.id = i
            m.type = Marker.CUBE
            m.action = Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, pos)
            m.pose.orientation = q
            m.scale.x, m.scale.y, m.scale.z = map(float, size)
            m.color = ColorRGBA(r=0.0, g=1.0, b=0.0, a=0.95)
            markers.append(m)
        self.pub_ref_markers[arm].publish(MarkerArray(markers=markers))

    def _update_reference_markers(self, arm, msg):
        """Show the reference marker only for the arm being teleoperated; clear
        the other arm's marker once, when it stops being the active one."""
        if arm == self.active_arm:
            self._publish_reference_markers(arm, msg)
            self._ref_marker_shown.add(arm)
        elif arm in self._ref_marker_shown:
            clear = Marker()
            clear.action = Marker.DELETEALL
            self.pub_ref_markers[arm].publish(MarkerArray(markers=[clear]))
            self._ref_marker_shown.discard(arm)

    def control_loop(self):
        if not self.is_initialized or not self.target_publishing_enabled:
            return
        now = self.now_seconds()
        self.grasp_module.tick()
        self.haptic_cues.tick(now)
        for arm in ('right', 'left'):
            self._update_arm(arm, now)
            self._log_motion_snapshot(arm, now)
        for arm, pub in (('right', self.pub_right), ('left', self.pub_left)):
            msg = self._target_message(arm)
            pub.publish(msg)
            if self.pub_ref_markers:
                self._update_reference_markers(arm, msg)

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
