#!/usr/bin/env python3

"""
arbitrator_node.py

Shared-autonomy arbitration (adaptive authority allocation) for the TRIAGo
teleoperation stack.

--------------------------------------------------------------------------
ONE NODE, TWO ARM CONTEXTS
--------------------------------------------------------------------------
This node owns both arms' final QP command outputs. Each arm has its own
ArmContext (model, generalized trajectory tables, arbitration state), but the
blending law runs for AT MOST ONE arm per tick, selected by two signals:

  * task_assistance_arm (assistance_arm_topic, default
    '/handover/assistance_arm', owned by handover_task_coordinator): which arm
    the current task phase allows to receive assistance -- right, left or
    none.
  * active_arm (active_arm_topic, default '/teleop/active_arm'): which arm
    the operator is currently controlling.

Blending for arm X runs only when task_assistance_arm == active_arm == X.
Every other combination is PASS-THROUGH: the operator's teleop target is
republished unchanged on /qp/target_state/<arm>. An arm is never left silent,
and never blended without both signals agreeing.

Per tick, at rate_hz, for the blending arm only:

  1. user_twist -- target_manager (teleop.mode='shared', with reanchor)
     integrates the operator's twist on top of the command this node
     publishes, so the twist on /teleop/target_state/<arm> is the operator's
     velocity evaluated on the CURRENT reference.

  2. x_near -- the pose on the desired path (the mean of the learned ProDMP
     distribution, generalized to the live start/goal) nearest to x_ref.

  3. assistive_twist -- linear channel: a path follower paced by the
     operator's own speed (path_following_assist.py, holonomic analogue of
     the paper's Eq. 7): |v_auto| <= |user|, direction = path tangent tilted
     toward the path by the normal error, along-path drive faded out at the
     path ends. An object-frame arm adds the bounded velocity of the target
     point so the reference keeps up with a moving object. Angular channel: a
     spring toward a look-ahead sample on the path. In the terminal grasp
     basin the command sample is latched to the final ProDMP pose. Angular
     error uses the shortest quaternion path on SO(3), never
     rotation-vector subtraction.

  4. alpha -- from the robot confidence C_R = -log(trace(Sigma_j*)) and the
     human confidence C_H = exp(-M_Da/q), both at the same nearest point j*,
     with M_Da the Mahalanobis distance of x_ref from N(mu_t[j*], Sigma_t[j*]).
     Both read the eigenvalue-floored covariance (sigma_floor_m /
     sigma_floor_rad; C_H via _regularize_covariance, C_R via _floored_trace):
     otherwise the two terms describe different covariances, and C_R diverges
     at the start, where every demonstration coincides and trace(Sigma) = 0.
         C_Rs  = scale(C_R) in [-gain, +gain]   (gain = c_r_sigmoid_gain_*,
                 default 10, the paper's [-10, 10])
         C_Hs  = 0.5 * (1 - C_H)                (0 on-path, 0.5 off-path)
         alpha = min(0.5 * sigmoid(C_Rs) + C_Hs, alpha_max)
     alpha depends on the two confidences only, so it stays continuous through
     pauses and clutching; the assistance stops with the operator because the
     automation is gated on the operator's motion (step 5).
     Departures from the paper:
       * scale() is MEDIAN-centred (_scale_C_R_median), not centred on the
         midpoint of [C_R_min, C_R_max]. C_R is right-skewed along a
         trajectory, so a midpoint centre would pin the robot term near 0.
       * alpha_max < 1 caps robot authority so the operator always keeps
         (1 - alpha_max). Default 1.0 = no cap, as in the paper.

  5. Blend and integrate (the assistive twist is zero while the operator is
     idle, so an idle operator's reference stays put):
         v_blend = (1 - alpha) * user_twist + alpha * assistive_twist
         x_ref  += v_blend * dt
     The QP receives x_ref + v_blend.

A LINEAR channel (position, m) and an ANGULAR channel (rotation vector, rad)
run this law independently. They share one nearest-point search (combined
position + orientation metric) so both index the same phase. Without an
orientation model the angular channel passes the operator's command through
(alpha_ang = 0). Tuning parameters are shared by both arms
(arbitrator_params.yaml); the model, the trajectory tables and the runtime
state (x_ref, j_prev, M_Da, alpha, C_R bounds) are per arm.

--------------------------------------------------------------------------
GUIDANCE MODE (parameter 'guidance_mode', set from the launch file)
--------------------------------------------------------------------------
  * 'blending_only'       : the QP follows the blended reference.
  * 'haptic_only'         : x_ref integrates the operator's twist only; the
        arbitration feeds the haptic guidance, not the QP.
  * 'haptic_and_blending' : the QP follows the blended reference and the
        operator feels the guidance.
Only 'blending_only' and 'haptic_and_blending' forward the blend to the QP.

--------------------------------------------------------------------------
GENERALIZATION: TWO TRAJECTORY FRAMES, ONE INTERFACE
--------------------------------------------------------------------------
Both arms' reference generators publish
triago_shared_autonomy_msgs/ProDMPGeneralization on
/prodmp/generalization/<arm> (callback: _generalization_callback). Its
trajectory_frame field selects how this node stores and evaluates the path:

  * BASE frame (the picking/giving arm): the path is the trajectory
    generalized to the live start and goal, rebuilt for every new
    generation_id (_reconstruct_generalized_tables ->
    _install_base_frame_tables).
  * OBJECT frame (the receiving arm): the ProDMP is generalized once per
    skill activation, against the held-object pose carried in the message
    (anchor_pose/anchor_id/candidate_id). The base-frame trajectory is
    reconstructed with the same helper, rotated into the held-object frame
    and cached there (_install_object_frame_tables). Object motion never
    triggers a rebuild: each tick the current reference is transformed into
    the object frame, j* and the confidences are evaluated there, and the
    target is transformed back to base_footprint
    (_run_object_frame_arbitration) -- a few 3x3 rotations per tick.

Duplicates are detected on (arm, generation_id, header.stamp), not by
comparing start/goal values. generation_id is restart-safe: each generator
combines a random 32-bit session prefix with a 32-bit counter
(prodmp_reference_generator.py, _next_generation_id).

trajectory_frame is checked against the two message constants before
anything else; any other value is rejected (logged as an error) before
reconstruction or any state change. A valid frame that does not match the
deployment expectation (right_trajectory_frame / left_trajectory_frame) is
rejected too. An update for one arm never touches the other arm's context.

Calibration and diagnostics get their covariances through
_confidence_covariances(ctx): sigma_t/sigma_t_ori for a base-frame context,
sigma_t_object/sigma_t_ori_object for an object-frame one (where
_install_object_frame_tables sets ctx.sigma_t to None).

--------------------------------------------------------------------------
HAPTIC GUIDANCE PUBLISHERS (read by haption_force_manager), PER ARM
--------------------------------------------------------------------------
The guidance comes from the same computation as the blending above, not a
second policy.

  * /arbitrator/guidance_geometry/<arm>         (GuidanceGeometry)
        One path sample with its tangent and covariance, in base_footprint,
        taken at the phase j* of the reference x_ref sent to the QP. The
        `guidance_renderer` parameter chooses the sample (and the message
        names the renderer):
          impedance    -> the look-ahead sample j_target (the one the angular
                          assistance uses) + its covariance, from which the
                          renderer derives a per-axis stiffness scale.
          vector_field -> the sample j* + tangent + covariance; the tube law
                          runs in haption_force_manager.
  * /arbitrator/<arm>/alpha_lin, /arbitrator/<arm>/alpha_ang  (Float64)
  * /arbitrator/<arm>/j_star                                  (Float64)
        Per-arm diagnostics.

Unqualified topics (/arbitrator/alpha_lin, /arbitrator/j_star,
/arbitrator/C_R_lin, ...) mirror whichever arm is blending this tick (at most
one). The experiment bag recording and live_plotter_arbitration read them.

Nothing is published on an arm's guidance topic (_run_arbitration_for_arm
returns early) when:
  * its trajectory tables are not ready (pass-through still runs);
  * it is not the assisted arm (task/active mismatch);
  * grasp autonomy is running on it (haption_force_manager treats the stale
    topic as sync-only feedback).
Without an orientation model the message carries has_orientation=false, so
the angular guidance is explicitly zero.

--------------------------------------------------------------------------
TOPIC WIRING
--------------------------------------------------------------------------
  * ee_state_topic       (/qp_debug/ee_real, QpState) -- one subscription;
        updates both arms' ee_position/ee_quaternion.
  * human_target_topic   (/teleop/target_state/<arm>, QpTarget) -- one per arm.
  * generalization_topic (/prodmp/generalization/<arm>, ProDMPGeneralization,
        TRANSIENT_LOCAL) -- one per arm, both frames. A base-frame arm
        rebuilds its tables for every new generation_id; an object-frame arm
        builds them once per skill activation (plus the one-time rebuild
        from the EE on the first assisted tick, _rebase_path_on_ee).
  * held_object_pose/twist/valid/id/owner_topic (/handover/held_object_*)
        -- update every object-frame context's live anchor each tick (never
        rebuild a table).
  * left_skill_ready_topic (/handover/left_skill_ready, HandoverSkillReady,
        TRANSIENT_LOCAL) -- published when an object-frame context's tables
        are built or invalidated, so handover_task_coordinator gates
        assistance_arm on actual readiness.
  * blended_target_topic (/qp/target_state/<arm>, QpTarget) -- one per arm;
        this node is the only publisher on both while teleop.mode='shared'.
  * assistance_arm_topic (/handover/assistance_arm, String, TRANSIENT_LOCAL)
        -- the task-phase assistance selector.
  * active_arm_topic     (/teleop/active_arm, String) -- the operator's arm.
"""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import rclpy
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, HistoryPolicy
from rclpy.time import Time
from scipy.spatial.transform import Rotation

from geometry_msgs.msg import Point
from std_msgs.msg import Bool, ColorRGBA, Float64, Float64MultiArray, String
from geometry_msgs.msg import PoseStamped, TwistStamped
from triago_qp_msgs.msg import GuidanceGeometry, QpState, QpTarget
from triago_cbf_msgs.msg import GraspStateUpdate, HandoverSkillReady
from triago_shared_autonomy_msgs.msg import ProDMPGeneralization
from visualization_msgs.msg import Marker, MarkerArray

from prodmp_processing.prodmp_core import ProDMP, ProDMPConfig, required_settle_time
from prodmp_processing.prodmp_extractor import (
    _quat_conjugate, _quat_multiply, _quat_to_rotvec,
    rotvec_to_quaternion)

from shared_autonomy_arbitrator import reference_debug_layout
from shared_autonomy_arbitrator.path_following_assist import (
    PathFollowingParams, path_following_velocity)
from shared_autonomy_arbitrator.path_geometry import (
    arc_length_lookahead_index, trajectory_angular_tangent_and_speed,
    trajectory_tangent_and_speed)


# Valid values for the guidance_mode parameter (see module docstring).
_BLENDING_MODES = ('blending_only', 'haptic_and_blending')
_ALL_MODES = ('haptic_only',) + _BLENDING_MODES

_VALID_ASSISTANCE_VALUES = ('right', 'left', 'none')


@dataclass
class _ReconstructedTables:
    """A ProDMP generalization reconstructed in the BASE frame.

    Returned by _reconstruct_generalized_tables; consumed by either
    _install_base_frame_tables (as-is) or _install_object_frame_tables
    (rotated into the held-object frame first). Never stored on an
    ArmContext, so a base-frame reconstruction cannot leak into a context
    expecting object-frame tables, or vice versa."""

    mu_pos: np.ndarray
    sigma_pos: np.ndarray
    mu_ori: Optional[np.ndarray]
    sigma_ori: Optional[np.ndarray]
    start_position: np.ndarray
    goal_position: np.ndarray
    goal_orientation_rotvec: np.ndarray
    tau: float
    has_orientation: bool
    # Length excluding the settle tail, computed once from the integrated path
    # before its final sample is pinned to the goal. Both installers copy it
    # (a rigid transform preserves segment lengths), never recompute it.
    n_active: int


@dataclass
class ArmContext:
    """All per-arm state.

    Model fields are populated once at startup by _load_model_for_arm and
    never mutated afterward. Generalized-trajectory and arbitration fields
    are rebuilt/updated exclusively by callbacks/loops that operate on THIS
    context -- a left-arm generalization update, grasp event, or blending
    tick must never touch the right context's fields, and vice versa.
    """

    arm: str

    # --- Model (loaded once, read-only afterward) ------------------------
    mu_w: np.ndarray
    sigma_w: np.ndarray
    tau_avg: float
    y0_nom: np.ndarray
    g_nom: np.ndarray
    has_orientation: bool
    mu_w_ori: Optional[np.ndarray] = None
    sigma_w_ori: Optional[np.ndarray] = None
    q0_nom: Optional[np.ndarray] = None
    g_ori_nom: Optional[np.ndarray] = None
    # A prodmp_learning model (learning.model_io.Model) when this arm loads one
    # (see the learning_model_arms parameter); None for the prodmp_processing
    # .npz format. When set, mu_w/sigma_w above hold its joint weights for
    # information only and q0_nom is the model's REFERENCE rotation, so
    # q_target = q0_nom * exp(rotvec) holds unchanged.
    learning_model: Optional[object] = None

    # --- Trajectory frame -------------------------------------------------
    # "base": tables (mu_t/sigma_t/...) in base_footprint, rebuilt on every
    #         generalization on /prodmp/generalization/<arm>.
    # "object": tables relative to the held object's frame, built once per
    #         skill activation and cached; held-object motion updates only
    #         the live anchor fields below, never mu_t_object/sigma_t_object.
    trajectory_frame: str = "base"

    # --- Generalized trajectory, BASE FRAME (trajectory_frame == "base") --
    mu_t: Optional[np.ndarray] = None
    sigma_t: Optional[np.ndarray] = None
    mu_t_ori: Optional[np.ndarray] = None
    sigma_t_ori: Optional[np.ndarray] = None
    tables_ready: bool = False
    gen_start: Optional[np.ndarray] = None
    current_goal: Optional[np.ndarray] = None
    current_g_ori: Optional[np.ndarray] = None
    gen_tau: float = 0.0
    n_traj: int = 0
    n_active: int = 0        # effective length excluding the settle tail

    # --- Duplicate detection for incoming generalizations, keyed on
    # (arm, generation_id, header stamp), for both frames: the same
    # generation_id redelivered (e.g. the latched message after an
    # arbitrator restart) is ignored; the same generation_id with different
    # content is a conflict, logged as an error and never accepted. -------
    last_generation_id: Optional[int] = None
    last_generation_stamp_ns: Optional[int] = None
    last_skill_name: str = ""

    # --- Generalized trajectory, OBJECT FRAME (trajectory_frame ==
    # "object"; built once per activation, never rebuilt by held-object
    # pose/twist updates) ------------------------------------------------
    mu_t_object: Optional[np.ndarray] = None
    sigma_t_object: Optional[np.ndarray] = None
    mu_t_ori_object: Optional[np.ndarray] = None
    sigma_t_ori_object: Optional[np.ndarray] = None
    q0_object: Optional[np.ndarray] = None
    object_id: str = ""
    candidate_id: Optional[int] = None
    # The held-object pose ACTIVE AT GENERATION TIME (the anchor used to
    # convert the one-shot base-frame trajectory into the object frame).
    # Fixed for the lifetime of one activation; distinct from the LIVE
    # object_position/object_orientation below, which update every tick.
    anchor_object_position: Optional[np.ndarray] = None
    anchor_object_orientation: Optional[np.ndarray] = None
    skill_ready: bool = False

    # --- Live held-object state (trajectory_frame == "object"; written by
    # the held_object_* subscriptions every tick, never triggers a
    # trajectory rebuild) ------------------------------------------------
    object_position: Optional[np.ndarray] = None
    object_orientation: Optional[np.ndarray] = None
    object_linear_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    object_angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    object_pose_stamp: Optional[Time] = None
    object_twist_stamp: Optional[Time] = None
    object_valid: bool = False
    object_owner: str = ""
    # Previous tick's live object pose, used only for the large-jump/
    # excessive-speed checks in _validate_live_anchor.
    _prev_object_position: Optional[np.ndarray] = None
    _prev_object_orientation: Optional[np.ndarray] = None
    _prev_object_stamp: Optional[Time] = None

    # --- Teleop / robot state --------------------------------------------
    ee_position: Optional[np.ndarray] = None
    ee_quaternion: Optional[np.ndarray] = None
    human_target: Optional[QpTarget] = None
    human_stamp: Optional[object] = None
    grasp_active: bool = False

    # --- Arbitration state (x_ref is the QP reference THIS context owns) -
    x_ref: Optional[np.ndarray] = None
    q_ref: Optional[np.ndarray] = None
    j_prev: Optional[int] = None
    # Once the blended reference enters the terminal grasp basin, keep the
    # commanded look-ahead at the exact final ProDMP sample. The nearest
    # phase may still move backward (phase_forward_only=false), but small
    # final alignment corrections must not replay earlier position and
    # wrist-orientation samples. Reset at skill lifecycle boundaries.
    terminal_target_locked: bool = False
    # True until the first tick this arm arbitrates, and again after every
    # tick it does not (pass-through, grasp, inactive arm...). While not
    # arbitrating the QP follows the operator, so x_ref/the path start go
    # stale; _reanchor_to_ee re-bases both on the real EE when arbitration
    # (re)starts.
    needs_reanchor: bool = True
    # Last accepted base-frame ProDMPGeneralization, kept to rebuild the
    # tables from a new start pose (goal, tau and orientation goal unchanged).
    last_generalization: Optional[ProDMPGeneralization] = None
    # True once the path has been anchored on the EE for the first time. From
    # then on the path is NEVER rebuilt from the EE again -- a release (e.g. a
    # single Haption press instead of the double press that switches hand),
    # an abandoned grasp or any other pass-through period only reseeds x_ref,
    # the learned path stays the one first identified. Cleared when a new
    # generalization (new generation_id) installs a new path.
    path_committed: bool = False
    M_Da_lin: float = 0.0
    M_Da_ang: float = 0.0
    alpha_lin: float = 0.0
    alpha_ang: float = 0.0
    # Shadow reference: the operator's twist integrated ALONE from the same
    # seed as x_ref (what plain teleoperation would have commanded). Purely
    # diagnostic -- published on reference_debug, never used by the law.
    x_user: Optional[np.ndarray] = None

    # Last geometry actually published for the haptic renderer and when (node
    # clock, seconds): the speed limiter of _limit_geometry_speed interpolates
    # from it. None until the first publication.
    guidance_geometry_out: Optional[tuple] = None
    guidance_geometry_out_time: float = 0.0
    # Per-arm calibrated C_R scaling bounds. Seeded from the shared
    # C_R_*_min/max parameters, then recalibrated per rebuild if
    # auto_calibrate_cr_bounds is set; one arm's rebuild never touches the
    # other arm's bounds.
    c_r_lin_min: float = -10.0
    c_r_lin_max: float = 10.0
    c_r_ang_min: float = -10.0
    c_r_ang_max: float = 10.0
    # Median C_R over the same active range, used to center the C_Rs
    # sigmoid on what's TYPICAL for this trajectory instead of the
    # geometric midpoint of [c_r_*_min, c_r_*_max] (see _scale_C_R_median).
    c_r_lin_med: float = 0.0
    c_r_ang_med: float = 0.0

    # Bookkeeping (per-arm throttling/dedupe).
    marker_tick: int = 0
    # True while this arm's reference marker is on screen, so the other arm's
    # marker is cleared exactly once when it stops being the operated one.
    marker_shown: bool = False
    j_log_counter: int = 0
    warned_no_tables: bool = False


class SharedAutonomyArbitrator(Node):
    """Own both arms' QP command outputs from one process.

    One ArmContext per configured arm; the blending law runs for at most one
    arm per tick (task_assistance_arm and active_arm must agree), every
    other arm is pass-through. See the module docstring.
    """

    def __init__(self):
        super().__init__('shared_autonomy_arbitrator')

        self._declare_and_read_parameters()

        # q_lin / q_ang can be changed while running (ros2 param set), so the
        # scale of C_H = exp(-M_Da / q) can be swept against the live plotter.
        self.add_on_set_parameters_callback(self._on_set_parameters)

        self.core = ProDMP(ProDMPConfig(
            alpha_z=self.alpha_z,
            alpha_s=self.alpha_s,
            num_basis=self.num_basis,
            basis_width=self.basis_width,
            dt=self.dt))

        self._dt_loop = 1.0 / self.rate_hz

        # --- Task-assistance / operator-active-arm gating --------------------
        self.task_assistance_arm = self.initial_assistance_arm
        self.active_arm: Optional[str] = None
        self._gate_decision: dict[str, Optional[str]] = {
            arm: None for arm in self.arms}
        self._last_gate_debug: dict[str, float] = {
            arm: -float('inf') for arm in self.arms}

        # --- Build one ArmContext per configured arm, load its model ---------
        self.contexts: dict[str, ArmContext] = {}
        for arm in self.arms:
            self.contexts[arm] = self._load_model_for_arm(arm)

        # --- Per-arm ROS interfaces -------------------------------------------
        gen_qos = QoSProfile(
            depth=1, history=HistoryPolicy.KEEP_LAST,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)

        self.pub_blended: dict[str, object] = {}
        self.pub_guidance_geometry: dict[str, object] = {}
        self.pub_alpha_lin_per_arm: dict[str, object] = {}
        self.pub_alpha_ang_per_arm: dict[str, object] = {}
        self.pub_j_star_per_arm: dict[str, object] = {}
        self.pub_markers: dict[str, object] = {}
        self.pub_reference_debug: dict[str, object] = {}

        for arm in self.arms:
            self.create_subscription(
                QpTarget, f'/teleop/target_state/{arm}',
                (lambda msg, a=arm: self._human_callback(a, msg)), 10)

            # One subscription per arm for both frames; the message's
            # trajectory_frame (validated in _generalization_callback) selects
            # base-frame or object-frame tables.
            self.create_subscription(
                ProDMPGeneralization, f'/prodmp/generalization/{arm}',
                (lambda msg, a=arm: self._generalization_callback(a, msg)), gen_qos)

            self.pub_blended[arm] = self.create_publisher(
                QpTarget, f'/qp/target_state/{arm}', 10)
            self.pub_guidance_geometry[arm] = self.create_publisher(
                GuidanceGeometry, f'/arbitrator/guidance_geometry/{arm}', 10)
            # Per-arm alpha/j_star topics, so the two contexts never
            # overwrite each other.
            self.pub_alpha_lin_per_arm[arm] = self.create_publisher(
                Float64, f'/arbitrator/{arm}/alpha_lin', 10)
            self.pub_alpha_ang_per_arm[arm] = self.create_publisher(
                Float64, f'/arbitrator/{arm}/alpha_ang', 10)
            self.pub_j_star_per_arm[arm] = self.create_publisher(
                Float64, f'/arbitrator/{arm}/j_star', 10)
            self.pub_markers[arm] = self.create_publisher(
                MarkerArray, f'/rviz/arbitrator_{arm}', 1)
            self.pub_reference_debug[arm] = self.create_publisher(
                Float64MultiArray, reference_debug_layout.topic(arm), 10)

        # --- Shared (single) subscriptions ------------------------------------
        self.sub_ee = self.create_subscription(
            QpState, self.ee_state_topic, self._ee_callback, 10)
        active_arm_qos = QoSProfile(
            depth=1, history=HistoryPolicy.KEEP_LAST,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.sub_active_arm = self.create_subscription(
            String, self.active_arm_topic, self._active_arm_callback,
            active_arm_qos)
        # Task-lifecycle assistance selector (handover_task_coordinator.py).
        # TRANSIENT_LOCAL so a late-joining arbitrator still receives the
        # coordinator's last published selection instead of defaulting to
        # initial_assistance_arm indefinitely.
        assistance_qos = QoSProfile(
            depth=1, history=HistoryPolicy.KEEP_LAST,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.sub_assistance_arm = self.create_subscription(
            String, self.assistance_arm_topic, self._assistance_arm_callback,
            assistance_qos)
        # Grasp state: routed to the matching arm's context by msg.arm.
        self.sub_grasp_state = self.create_subscription(
            GraspStateUpdate, '/grasp_module/grasp_state',
            self._grasp_state_callback, 10)

        # --- Held-object tracking: one set of subscriptions (one physical
        # object) updating every object-frame context's live anchor. The
        # callbacks only write the cache; tables are built once per
        # activation in _generalization_callback. No-ops when no arm uses
        # the object frame.
        self.object_frame_arms = [
            arm for arm in self.arms if self.contexts[arm].trajectory_frame == 'object']
        self.sub_held_object_pose = self.create_subscription(
            PoseStamped, self.held_object_pose_topic, self._held_object_pose_callback, 10)
        self.sub_held_object_twist = self.create_subscription(
            TwistStamped, self.held_object_twist_topic, self._held_object_twist_callback, 10)
        self.sub_held_object_valid = self.create_subscription(
            Bool, self.held_object_valid_topic, self._held_object_valid_callback, 10)
        self.sub_held_object_id = self.create_subscription(
            String, self.held_object_id_topic, self._held_object_id_callback, 10)
        self.sub_held_object_owner = self.create_subscription(
            String, self.held_object_owner_topic, self._held_object_owner_callback, 10)

        # Readiness handshake: one topic shared by every object-frame arm; each ready message identifies its own
        # arm/object_id/candidate_id so the coordinator can match it against
        # the activation it is currently waiting on.
        self.pub_skill_ready = self.create_publisher(
            HandoverSkillReady, self.left_skill_ready_topic, gen_qos)
        # Tells each arm's reference generator that the path now starts at the
        # EE pose arbitration began from (RViz plan follows the real start).
        self.pub_reanchor = {
            arm: self.create_publisher(
                PoseStamped, f'/prodmp/reanchor/{arm}', gen_qos)
            for arm in self.arms}

        # --- Unqualified diagnostics: mirror whichever arm is blending this
        # tick. Read by the experiment bag recording and
        # live_plotter_arbitration.
        self.pub_alpha_lin = self.create_publisher(Float64, '/arbitrator/alpha_lin', 10)
        self.pub_alpha_ang = self.create_publisher(Float64, '/arbitrator/alpha_ang', 10)
        self.pub_C_R_lin = self.create_publisher(Float64, '/arbitrator/C_R_lin', 10)
        self.pub_C_H_lin = self.create_publisher(Float64, '/arbitrator/C_H_lin', 10)
        self.pub_C_R_ang = self.create_publisher(Float64, '/arbitrator/C_R_ang', 10)
        self.pub_C_H_ang = self.create_publisher(Float64, '/arbitrator/C_H_ang', 10)
        self.pub_C_Rs_lin = self.create_publisher(Float64, '/arbitrator/C_Rs_lin', 10)
        self.pub_C_Rs_ang = self.create_publisher(Float64, '/arbitrator/C_Rs_ang', 10)
        self.pub_C_Hs_lin = self.create_publisher(Float64, '/arbitrator/C_Hs_lin', 10)
        self.pub_C_Hs_ang = self.create_publisher(Float64, '/arbitrator/C_Hs_ang', 10)
        self.pub_j_star = self.create_publisher(Float64, '/arbitrator/j_star', 10)
        self.pub_conf_debug_lin = self.create_publisher(
            Float64MultiArray, '/arbitrator/confidence_debug_lin', 10)
        self.pub_conf_debug_ang = self.create_publisher(
            Float64MultiArray, '/arbitrator/confidence_debug_ang', 10)

        self._marker_decim = max(1, int(round(self.rate_hz / max(self.rviz_marker_hz, 1e-3))))

        self.timer = self.create_timer(self._dt_loop, self._timer_callback)

        self.get_logger().info(
            f"Single shared-autonomy arbitrator ready for arms={self.arms} at "
            f"{self.rate_hz:.0f} Hz. mode='{self.guidance_mode}', "
            f"initial_assistance_arm='{self.initial_assistance_arm}', "
            f"assistance_arm_topic='{self.assistance_arm_topic}'. Publishing "
            f"/qp/target_state/<arm> for every configured arm on every tick "
            f"(pass-through until that arm is task-selected, operator-active, "
            f"and its trajectory tables are ready).")

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------
    def _declare_and_read_parameters(self):
        """Declare and read the ROS 2 parameters (see arbitrator_params.yaml).

        Model-loading and confidence/spring/covariance-mapping parameters
        are shared by both arm contexts.
        """
        # Path start further than this from the EE when arbitration (re)starts
        # triggers a rebuild of the path from the EE (_reanchor_to_ee).
        self.reanchor_tolerance_m = 1e-3

        # ProDMP model. alpha_z/alpha_s/num_basis/basis_width MUST match the
        # values used at extraction for each arm (model files are per arm,
        # <data_dir>/<arm>/...).
        # dt is NOT an extraction parameter: the basis and mu_w/sigma_w do not
        # depend on it. It is the rollout sampling period of the tube tables
        # (n_steps = int((tau+settle)/dt)+1).
        # Every parameter counted in TRAJECTORY SAMPLES scales inversely with
        # dt -- lookahead_steps, nearest_search_window,
        # policy_field.tangent_half_window and settle_motion_tol_m (a
        # per-sample motion); _validate_dt_coupled_params() warns if they look
        # inconsistent with dt.
        self.declare_parameter('data_dir', '/tmp/prodmp_data')
        self.declare_parameter('output_filename', 'prodmp_extracted_data')
        # Arms whose model is a prodmp_learning model instead of a
        # prodmp_processing .npz. Loaded from
        # <learning_model_dir>/<arm>/<learning_model_filename>_<arm>.npz
        # ('' learning_model_dir -> data_dir).
        self.declare_parameter('learning_model_arms', [''])
        self.declare_parameter('learning_model_dir', '')
        self.declare_parameter('learning_model_filename', 'prodmp_learning_model')
        self.declare_parameter('alpha_z', 30.0)
        self.declare_parameter('alpha_s', 4.0)
        self.declare_parameter('num_basis', 80)
        self.declare_parameter('basis_width', 1.0)
        # Defaults track config/arbitrator_params.yaml.
        self.declare_parameter('dt', 0.01)

        # Which arms this single node owns a context for. Order does not
        # matter; both are processed every tick regardless of order.
        self.declare_parameter('arms', ['right', 'left'])
        # Which arm the task coordinator selects at STARTUP, before its
        # first publish is received (typically 'right': the giver's pick
        # approach is assisted first in the handover task).
        self.declare_parameter('initial_assistance_arm', 'right')
        self.declare_parameter('assistance_arm_topic', '/handover/assistance_arm')

        # --- Per-arm trajectory frame, "base" or "object" (see ArmContext.
        # trajectory_frame and the module docstring). Arms not listed default
        # to "base".
        self.declare_parameter('right_trajectory_frame', 'base')
        self.declare_parameter('left_trajectory_frame', 'object')
        # Readiness handshake: published once this arm's
        # object-relative tables are built and cached, consumed by
        # handover_task_coordinator to gate the LEFT_HANDOVER_PREPARING ->
        # LEFT_HANDOVER_ASSISTED transition instead of assuming readiness
        # immediately after activation.
        self.declare_parameter('left_skill_ready_topic', '/handover/left_skill_ready')

        # --- Object-tracking safety parameters ---------------------------------
        # Topics the object-frame arm context(s) subscribe to for the live
        # held-object anchor (held_object_tracker.py's publishers).
        self.declare_parameter('held_object_pose_topic', '/handover/held_object_pose')
        self.declare_parameter('held_object_twist_topic', '/handover/held_object_twist')
        self.declare_parameter('held_object_valid_topic', '/handover/held_object_valid')
        self.declare_parameter('held_object_id_topic', '/handover/held_object_id')
        self.declare_parameter('held_object_owner_topic', '/handover/held_object_owner')
        # Staleness guards: an object-frame arm falls back to alpha=0
        # pass-through (never regenerates its trajectory) if the anchor pose/
        # twist has not been refreshed within these windows.
        self.declare_parameter('object_pose_timeout_s', 0.3)
        self.declare_parameter('object_twist_timeout_s', 0.3)
        # Large single-tick discontinuity guards: a jump beyond these
        # bounds invalidates the left skill package (requires a NEW
        # HandoverSkillActivation plus a fresh ProDMPGeneralization
        # generation_id) rather than attempting to regenerate the trajectory
        # in response -- see _validate_live_anchor.
        self.declare_parameter('max_object_pose_jump_m', 0.15)
        self.declare_parameter('max_object_rotation_jump_rad', 0.7854)  # ~45 deg
        # Tracking-speed guard: above this speed the anchor is considered
        # too fast to track reliably; assistance is smoothly reduced
        # (alpha scaled toward 0) rather than cut immediately.
        self.declare_parameter('max_trackable_object_linear_speed_mps', 1.0)
        self.declare_parameter('max_trackable_object_angular_speed_radps', 3.0)
        # Bounded anchor-motion feedforward: the object's
        # tracked linear/angular velocity contributes a feedforward term to
        # the object-frame arm's assistive twist so the assist anticipates a
        # continuously-moving anchor instead of only chasing its current
        # retargeted position. Clipped to these limits regardless of the
        # tracker's raw estimate.
        self.declare_parameter('object_feedforward_enabled', True)
        self.declare_parameter('max_object_feedforward_linear_mps', 0.5)
        self.declare_parameter('max_object_feedforward_angular_radps', 1.5)

        # Shared topics.
        self.declare_parameter('ee_state_topic', '/qp_debug/ee_real')
        self.declare_parameter('active_arm_topic', '/teleop/active_arm')

        # Behaviour.
        self.declare_parameter('rate_hz', 200.0)
        self.declare_parameter('human_input_timeout_s', 0.2)
        # Grep-friendly decision/command diagnostics. Decision changes log
        # immediately; snapshots are rate bounded per arm.
        self.declare_parameter('debug.gating.enabled', True)
        self.declare_parameter('debug.gating.period_s', 0.5)
        # Minimum device speed [m/s or rad/s, either channel] to count as
        # active (_is_human_input_active). Below it the operator is idle and
        # the automation is gated off, so the assistance stops when the
        # operator stops. Releasing the device sends an exact zero twist
        # (haption_strategy_*.py). Measured still-hand noise on the device:
        # ~0.0005 m/s linear, ~0.007 rad/s angular.
        self.declare_parameter('human_velocity_deadband', 0.001)

        # Confidence / arbitration tuning (independent per channel, shared
        # across both arm contexts).
        self.declare_parameter('q_lin', 3.0)
        self.declare_parameter('q_ang', 3.0)
        self.declare_parameter('T_f', 200)
        # Steepness of the C_Rs sigmoid: C_Rs is scaled onto [-gain, +gain]
        # before sigmoid(C_Rs) (_scale_C_R_median). 10.0 = the paper's range.
        # Lower (e.g. 3-5) gives a more graded response along the trajectory;
        # the median C_R_med still sets where the 50% point sits.
        self.declare_parameter('c_r_sigmoid_gain_lin', 10.0)
        self.declare_parameter('c_r_sigmoid_gain_ang', 10.0)
        # Manual C_R bounds, used ONLY when auto_calibrate_cr_bounds is
        # false. They bound the RAW C_R = -log(trace Sigma), which for a real
        # tube is strongly positive (about 5..12 on the right-arm model), so
        # [-10, 10] does not bracket it, and C_R_med stays 0 (only
        # _calibrate_cr_bounds sets it). _warn_cr_bounds reports the measured
        # range at startup. Prefer auto_calibrate_cr_bounds.
        self.declare_parameter('C_R_lin_min', -10.0)
        self.declare_parameter('C_R_lin_max', 10.0)
        self.declare_parameter('C_R_ang_min', -10.0)
        self.declare_parameter('C_R_ang_max', 10.0)
        # If true, ignore C_R_*_min/max and set them per arm, every time that
        # arm's tables are (re)built, to the trajectory's own min/max of
        # C_R = -log(trace Sigma).
        self.declare_parameter('auto_calibrate_cr_bounds', True)
        # Percentile used to clip the C_R auto-calibration bounds
        # (_cr_calibration_bounds) within the reachable range (ctx.n_active);
        # 0.0 = strict min/max. Clipping is not needed: C_R diverges right
        # after the start, where all demos agree and trace(Sigma) -> 0, but
        # _floored_trace already removes that peak at its cause. Clipping as
        # well would also clamp the bottom of the range, pinning C_Rs at -10
        # exactly where the tube is widest. Use 5.0 only without the
        # flooring. p must be in [0, 49].
        self.declare_parameter('cr_calibration_percentile', 0.0)
        # Weight of the orientation term (radians^2) added to the position term
        # (meters^2) in the nearest-point search: dist = pos_dist_sq +
        # orientation_weight * ori_dist_sq.
        # 0.0 = position-only projection; the orientation at that index then
        # drives the orientation spring. Position (m^2, ~1e-3) and orientation
        # (rad^2, up to several) differ in scale by ~1000x, so a weight of 1.0
        # lets orientation dominate and j* jumps back to the start when the
        # wrist lags. Only set it > 0 (small, e.g. 1e-3) if the position path
        # self-intersects and orientation must disambiguate.
        self.declare_parameter('orientation_weight', 0.0)
        # Covariance floor for the human-confidence Mahalanobis distance: the
        # minimum EIGENVALUE (per-axis variance, in the demonstrations' own
        # principal directions) the metric will trust. _regularize_covariance
        # eigen-decomposes Sigma_j and clamps each eigenvalue individually to
        # at least floor^2, i.e. Sigma_eff = V @ diag(max(lambda_i, floor^2))
        # @ V^T -- NOT an additive Sigma + floor^2*I, which would shift every
        # eigenvalue and wash the tube's anisotropic shape toward isotropic.
        # Axes above the floor are untouched; only near-singular ones are
        # floored.
        #
        # This is a numerical/physical noise floor (it keeps Sigma^-1 finite
        # on near-zero eigenvalues, e.g. at t=0 where all demonstrations
        # coincide), not "the smallest error a human can hold": a large floor
        # ignores every real tracking error up to its own size. Keep it well
        # below any deviation the confidence law should register. The
        # defaults are a first guess at tremor/measurement noise, not yet
        # validated on hardware.
        self.declare_parameter('sigma_floor_m', 0.002)          # ~2 mm
        self.declare_parameter('sigma_floor_rad', 0.0349)       # ~2 deg

        # Path-following automation for the BASE-FRAME linear channel
        # (path_following_assist.py; paper Eq. 7 analogue). The automation's
        # speed is the operator's own; it only chooses the direction.
        # Largest approach angle to the path tangent [deg]; the direction is
        # tilted toward the path by psi_max * tanh(|e_normal| / lambda_m).
        self.declare_parameter('path_following.psi_max_deg', 60.0)
        # Normal error [m] at which the approach angle reaches ~76 % of
        # psi_max. It is also the distance over which the along-path drive
        # fades out before a path end.
        self.declare_parameter('path_following.lambda_m', 0.05)
        # |cos| between operator push and path tangent above which the sense
        # of travel along the path is fully trusted.
        self.declare_parameter('path_following.sense_cos0', 0.3)
        # Half-window (trajectory samples) of the tangent finite difference.
        self.declare_parameter('path_following.tangent_half_window', 20)  # 0.2 s at dt=0.01

        # Assistive spring gain [1/s] of both angular channels:
        # assistive_twist = gain * Log(R_target R_ref^T). Both linear channels
        # use path_following.*. Constant gain (alpha already modulates how
        # much of it enters the blend).
        self.declare_parameter('spring_gain_ang', 3.0)
        # Look-ahead, in trajectory samples (dt apart), added to the nearest
        # index j* to get the spring TARGET mu_t[j* + lookahead_steps]. > 0 gives
        # the assist a forward (along-path) component so it helps you progress
        # toward the goal instead of only correcting cross-track error. 0
        # restores the pure nearest-point (cross-track-only) spring. Larger =
        # stronger/farther-ahead forward pull (more autonomy on progress).
        self.declare_parameter('lookahead_steps', 30)      # 0.3 s at dt=0.01
        # Minimum look-ahead in METRES of path length. The spring/guidance
        # target is mu_t[max(j* + lookahead_steps, first sample this far
        # along the path)]. A pure sample look-ahead spans only ~4 mm at the
        # median on the shipped right-arm model (the demonstrated motion
        # starts at rest), so guidance had almost no forward component
        # there. Also sets the steady forward pull of the haptic impedance
        # renderer (stiffness * this distance, up to its error/force caps).
        # 0 disables it (sample look-ahead only).
        self.declare_parameter('lookahead_distance_m', 0.0)
        # Half-width (in trajectory samples) of the windowed nearest-point
        # search around the previous index. Restricting the search keeps j* from
        # teleporting to a far part of the path (notably the start), which would
        # otherwise let the look-ahead spring drag x_ref backward. Large enough
        # to cover the operator's per-tick progress; the first search after a
        # (re)seed is global regardless.
        self.declare_parameter('nearest_search_window', 200)  # 2.0 s at dt=0.01
        # Per-sample motion below this [m] marks the trajectory as SETTLED. The
        # active trajectory ends at the last sample moving more than this; the
        # converged settle tail beyond it is excluded from the nearest-point
        # search (it is a large cluster of near-identical goal points that makes
        # the search degenerate and causes j* to run away to an extreme).
        self.declare_parameter('settle_motion_tol_m', 1e-5)   # 1 mm/s at dt=0.01
        # If true, clamp j* monotone non-decreasing (never rewinds). Hard
        # guarantee that the assist target only ever moves forward along the
        # path. Default false: j* may follow the operator locally backward
        # within the window (the windowed search already prevents jump-backs to
        # the start), which feels less like the assist fighting a deliberate
        # retreat.
        self.declare_parameter('phase_forward_only', False)
        # Bidirectional phase is useful when an operator deliberately retreats,
        # but it is undesirable once they are refining the terminal grasp.  The
        # terminal target latch decouples those two concerns: j* remains a local
        # geometric projection while the commanded spring target stays at the
        # exact final ProDMP sample inside a hysteretic goal basin.
        self.declare_parameter('terminal_target_lock_enabled', True)
        self.declare_parameter('terminal_target_lock_radius_m', 0.05)
        self.declare_parameter('terminal_target_unlock_radius_m', 0.10)

        # Maximum robot authority in [0, 1]. alpha is capped at this so the
        # operator always keeps (1 - alpha_max) authority. 1.0 = no cap (the
        # paper's law); < 1 stops the low-covariance start/goal regions from
        # saturating alpha to 1 and locking the operator out.
        self.declare_parameter('alpha_max', 1.0)

        # Guidance mode (see module docstring). Set from the launch file.
        self.declare_parameter('guidance_mode', 'blending_only')

        # --- Haptic guidance geometry (consumed by haption_force_manager) ---
        # Which renderer the geometry is prepared for -- the single place
        # where the renderer is chosen (set by the launch argument
        # guidance_renderer): 'impedance' (look-ahead sample j_target of j*)
        # or 'vector_field' (sample j* + tangent). Both use the phase j* of
        # x_ref, the reference sent to the QP.
        self.declare_parameter('guidance_renderer', 'impedance')
        # Speed limit of the PUBLISHED path sample [m/s, rad/s]. j* jumps when
        # the path folds back close to the reference (two branches at nearly
        # the same distance). The jump is real geometry, so j* (the paper's
        # exact argmin) and the blending keep it; only the haptic geometry
        # morphs toward the new sample at no more than this speed. Set above
        # the sample's speed in normal tracking (99.9th percentile 0.14 m/s /
        # 0.62 rad/s on recorded runs), so it only acts on jumps. 0 disables.
        self.declare_parameter('guidance_point_max_speed_mps', 0.15)
        self.declare_parameter('guidance_point_max_speed_radps', 0.8)
        # vector_field: half-width (trajectory samples) of the window used to
        # estimate the local tangent (the free direction along the path).
        self.declare_parameter('policy_field.tangent_half_window', 20)  # 0.2 s at dt=0.01
        # Minimum window-averaged speed the path TANGENT is trusted at (see
        # trajectory_tangent_and_speed/trajectory_angular_tangent_and_
        # speed's min_speed docstring): below it the tangent is treated as
        # unknown (zero) rather than a noise-dominated unit vector: rollouts
        # start and settle at rest, so near the start/goal a few microns of
        # noise would define a meaningless direction. The tube is free where
        # the tangent is unknown. First-guess thresholds, not validated on
        # hardware: 5 mm/s translation, ~3 deg/s rotation.
        self.declare_parameter('policy_field.tangent_min_speed_lin_mps', 0.005)
        self.declare_parameter('policy_field.tangent_min_speed_ang_radps', 0.05)

        # RViz debug-marker publish rate [Hz] for x_ref / x_near / assist arrow.
        self.declare_parameter('rviz_marker_hz', 20.0)
        # Opacity of the x_ref gripper (kept above the gold grasp-pose grippers,
        # 0.7) and of the cyan look-ahead arrow (as faint as the learned line).
        self.declare_parameter('rviz_gripper_alpha', 0.95)
        self.declare_parameter('rviz_arrow_alpha', 0.3)
        # False in pure teleoperation (condition C): no learned look-ahead
        # arrow, only the x_ref gripper.
        self.declare_parameter('rviz_guidance_arrow', True)

        gp = self.get_parameter
        self.data_dir = os.path.expanduser(
            gp('data_dir').get_parameter_value().string_value)
        self.output_filename = gp('output_filename').get_parameter_value().string_value
        self.learning_model_arms = [
            a for a in gp('learning_model_arms').get_parameter_value().string_array_value if a]
        self.learning_model_dir = os.path.expanduser(
            gp('learning_model_dir').get_parameter_value().string_value) or self.data_dir
        self.learning_model_filename = gp(
            'learning_model_filename').get_parameter_value().string_value
        self.alpha_z = gp('alpha_z').get_parameter_value().double_value
        self.alpha_s = gp('alpha_s').get_parameter_value().double_value
        self.num_basis = gp('num_basis').get_parameter_value().integer_value
        self.basis_width = gp('basis_width').get_parameter_value().double_value
        self.dt = gp('dt').get_parameter_value().double_value

        arms_value = list(gp('arms').get_parameter_value().string_array_value)
        self.arms = arms_value if arms_value else ['right', 'left']
        self.initial_assistance_arm = str(
            gp('initial_assistance_arm').get_parameter_value().string_value)
        if self.initial_assistance_arm not in _VALID_ASSISTANCE_VALUES:
            self.get_logger().warn(
                f"initial_assistance_arm='{self.initial_assistance_arm}' is not one of "
                f"{_VALID_ASSISTANCE_VALUES}; defaulting to 'none'.")
            self.initial_assistance_arm = 'none'
        self.assistance_arm_topic = str(
            gp('assistance_arm_topic').get_parameter_value().string_value)

        # --- Per-arm trajectory frame: the message declares the REQUESTED
        # frame, this setting what the deployment permits. A mismatch is
        # rejected (logged as an error, not installed) -- see
        # _generalization_callback.
        self.expected_trajectory_frame_by_arm = {
            'right': str(gp('right_trajectory_frame').get_parameter_value().string_value)
                     .strip().lower() or 'base',
            'left': str(gp('left_trajectory_frame').get_parameter_value().string_value)
                    .strip().lower() or 'object',
        }
        for arm, frame in self.expected_trajectory_frame_by_arm.items():
            if frame not in ('base', 'object'):
                self.get_logger().warn(
                    f"trajectory_frame '{frame}' for arm '{arm}' is not one of "
                    "('base', 'object'); defaulting to 'base'.")
                self.expected_trajectory_frame_by_arm[arm] = 'base'
        self.left_skill_ready_topic = str(
            gp('left_skill_ready_topic').get_parameter_value().string_value)

        # --- Object-tracking safety parameters ---------------------------------
        self.held_object_pose_topic = str(
            gp('held_object_pose_topic').get_parameter_value().string_value)
        self.held_object_twist_topic = str(
            gp('held_object_twist_topic').get_parameter_value().string_value)
        self.held_object_valid_topic = str(
            gp('held_object_valid_topic').get_parameter_value().string_value)
        self.held_object_id_topic = str(
            gp('held_object_id_topic').get_parameter_value().string_value)
        self.held_object_owner_topic = str(
            gp('held_object_owner_topic').get_parameter_value().string_value)
        self.object_pose_timeout_s = float(
            gp('object_pose_timeout_s').get_parameter_value().double_value)
        self.object_twist_timeout_s = float(
            gp('object_twist_timeout_s').get_parameter_value().double_value)
        self.max_object_pose_jump_m = float(
            gp('max_object_pose_jump_m').get_parameter_value().double_value)
        self.max_object_rotation_jump_rad = float(
            gp('max_object_rotation_jump_rad').get_parameter_value().double_value)
        self.max_trackable_object_linear_speed_mps = float(
            gp('max_trackable_object_linear_speed_mps').get_parameter_value().double_value)
        self.max_trackable_object_angular_speed_radps = float(
            gp('max_trackable_object_angular_speed_radps').get_parameter_value().double_value)
        self.object_feedforward_enabled = bool(
            gp('object_feedforward_enabled').get_parameter_value().bool_value)
        self.max_object_feedforward_linear_mps = float(
            gp('max_object_feedforward_linear_mps').get_parameter_value().double_value)
        self.max_object_feedforward_angular_radps = float(
            gp('max_object_feedforward_angular_radps').get_parameter_value().double_value)

        self.ee_state_topic = gp('ee_state_topic').get_parameter_value().string_value
        self.active_arm_topic = gp('active_arm_topic').get_parameter_value().string_value

        self.rate_hz = gp('rate_hz').get_parameter_value().double_value
        self.human_input_timeout_s = gp('human_input_timeout_s').get_parameter_value().double_value
        self.human_velocity_deadband = gp('human_velocity_deadband').get_parameter_value().double_value
        self.gating_debug_enabled = bool(
            gp('debug.gating.enabled').get_parameter_value().bool_value)
        self.gating_debug_period_s = max(
            0.1, gp('debug.gating.period_s').get_parameter_value().double_value)

        self.q_lin = gp('q_lin').get_parameter_value().double_value
        self.q_ang = gp('q_ang').get_parameter_value().double_value
        self.T_f = gp('T_f').get_parameter_value().integer_value
        self.c_r_sigmoid_gain_lin = gp('c_r_sigmoid_gain_lin').get_parameter_value().double_value
        self.c_r_sigmoid_gain_ang = gp('c_r_sigmoid_gain_ang').get_parameter_value().double_value
        self._c_r_lin_min_default = gp('C_R_lin_min').get_parameter_value().double_value
        self._c_r_lin_max_default = gp('C_R_lin_max').get_parameter_value().double_value
        self._c_r_ang_min_default = gp('C_R_ang_min').get_parameter_value().double_value
        self._c_r_ang_max_default = gp('C_R_ang_max').get_parameter_value().double_value
        self.auto_calibrate_cr_bounds = gp('auto_calibrate_cr_bounds').get_parameter_value().bool_value
        self.cr_calibration_percentile = float(max(0.0, min(49.0,
            gp('cr_calibration_percentile').get_parameter_value().double_value)))
        self.orientation_weight = gp('orientation_weight').get_parameter_value().double_value
        self.sigma_floor_m = float(max(0.0, gp('sigma_floor_m').get_parameter_value().double_value))
        self.sigma_floor_rad = float(max(0.0, gp('sigma_floor_rad').get_parameter_value().double_value))

        self.spring_gain_ang = float(gp('spring_gain_ang').get_parameter_value().double_value)
        self.lookahead_steps = max(0, int(gp('lookahead_steps').get_parameter_value().integer_value))
        self.lookahead_distance_m = max(
            0.0, float(gp('lookahead_distance_m').get_parameter_value().double_value))
        # Per-arm cache of (trajectory, cumulative arc length) so the arc
        # table is rebuilt only when new tables are installed.
        self._arc_length_cache: dict = {}
        self.nearest_search_window = max(1, int(
            gp('nearest_search_window').get_parameter_value().integer_value))
        self.settle_motion_tol_m = float(
            gp('settle_motion_tol_m').get_parameter_value().double_value)
        self.phase_forward_only = gp('phase_forward_only').get_parameter_value().bool_value
        self.terminal_target_lock_enabled = gp(
            'terminal_target_lock_enabled').get_parameter_value().bool_value
        self.terminal_target_lock_radius_m = float(max(
            0.0, gp('terminal_target_lock_radius_m').get_parameter_value().double_value))
        self.terminal_target_unlock_radius_m = float(max(
            self.terminal_target_lock_radius_m,
            gp('terminal_target_unlock_radius_m').get_parameter_value().double_value))
        self.alpha_max = float(max(0.0, min(1.0,
            gp('alpha_max').get_parameter_value().double_value)))

        self.rviz_marker_hz = gp('rviz_marker_hz').get_parameter_value().double_value
        self.rviz_gripper_alpha = float(min(1.0, max(0.0,
            gp('rviz_gripper_alpha').get_parameter_value().double_value)))
        self.rviz_arrow_alpha = float(min(1.0, max(0.0,
            gp('rviz_arrow_alpha').get_parameter_value().double_value)))
        self.rviz_guidance_arrow = bool(
            gp('rviz_guidance_arrow').get_parameter_value().bool_value)

        self.guidance_renderer = str(
            gp('guidance_renderer').get_parameter_value().string_value).strip().lower()
        if self.guidance_renderer not in ('impedance', 'vector_field'):
            raise ValueError(
                "guidance_renderer must be 'impedance' or 'vector_field', "
                f"got '{self.guidance_renderer}'")

        self.guidance_point_max_speed_mps = max(0.0, float(
            gp('guidance_point_max_speed_mps').get_parameter_value().double_value))
        self.guidance_point_max_speed_radps = max(0.0, float(
            gp('guidance_point_max_speed_radps').get_parameter_value().double_value))

        self.guidance_mode = str(
            gp('guidance_mode').get_parameter_value().string_value).strip().lower()
        if self.guidance_mode not in _ALL_MODES:
            self.get_logger().warn(
                f"Unknown guidance_mode '{self.guidance_mode}'; expected one of "
                f"{_ALL_MODES}. Falling back to 'blending_only'.")
            self.guidance_mode = 'blending_only'

        # --- Path-following automation (base-frame linear channel) -----------
        self.path_following_params = PathFollowingParams(
            psi_max=float(np.radians(min(89.0, max(
                0.0, gp('path_following.psi_max_deg').get_parameter_value().double_value)))),
            lambda_m=max(1e-3, float(
                gp('path_following.lambda_m').get_parameter_value().double_value)),
            sense_cos0=max(1e-3, float(
                gp('path_following.sense_cos0').get_parameter_value().double_value)))
        self.path_tangent_half_window = max(1, int(
            gp('path_following.tangent_half_window').get_parameter_value().integer_value))

        # --- Haptic trajectory-flow policy field ------------------------------
        self.policy_tangent_half_window = int(
            gp('policy_field.tangent_half_window').get_parameter_value().integer_value)
        if self.policy_tangent_half_window < 1:
            self.get_logger().warn(
                f"policy_field.tangent_half_window={self.policy_tangent_half_window} "
                "must be >= 1; clamping to 1.")
            self.policy_tangent_half_window = 1
        self.policy_tangent_min_speed_lin = max(0.0, float(
            gp('policy_field.tangent_min_speed_lin_mps').get_parameter_value().double_value))
        self.policy_tangent_min_speed_ang = max(0.0, float(
            gp('policy_field.tangent_min_speed_ang_radps').get_parameter_value().double_value))

        self._validate_dt_coupled_params()

    def _on_set_parameters(self, params):
        """Live-tunable parameters: q_lin, q_ang (must stay > 0)."""
        updates = {}
        for p in params:
            if p.name in ('q_lin', 'q_ang'):
                if not isinstance(p.value, (int, float)) or isinstance(p.value, bool) \
                        or not p.value > 0.0:
                    return SetParametersResult(
                        successful=False, reason=f"{p.name} must be a number > 0")
                updates[p.name] = float(p.value)
        for name, value in updates.items():
            setattr(self, name, value)
            self.get_logger().info(f"{name} set to {value:g}")
        return SetParametersResult(successful=True)

    def _validate_dt_coupled_params(self):
        """Warn when a parameter expressed in TRAJECTORY SAMPLES has not been
        rescaled to match dt.

        The tube tables have n_steps = int((tau + settle)/dt) + 1 samples, so
        halving dt doubles the samples describing the same motion. These
        parameters count (or are per-) samples and must scale inversely with
        dt to keep their physical meaning:

            lookahead_steps              * dt = look-ahead horizon      [s]
            nearest_search_window        * dt = search half-width       [s]
            policy_field.tangent_half_window * dt = tangent window      [s]
            path_following.tangent_half_window * dt = tangent window    [s]
            settle_motion_tol_m          / dt = settle speed threshold  [m/s]

        Getting this wrong fails silently (e.g. an unscaled
        settle_motion_tol_m cuts the end off the active trajectory). The
        bounds are deliberately wide: they flag a missed rescale (off by the
        dt ratio, typically 10x), not a tuning choice. Warn-only."""
        dt = self.dt
        if not (dt > 0.0):
            self.get_logger().error(f"dt={dt} is not positive; tube tables cannot be built.")
            return
        checks = (
            # (label, physical value, unit, sane lo, sane hi, how to fix)
            ("lookahead_steps", self.lookahead_steps * dt, "s look-ahead horizon",
             0.05, 2.0, "lookahead_steps"),
            ("nearest_search_window", self.nearest_search_window * dt, "s search half-width",
             0.2, 10.0, "nearest_search_window"),
            ("policy_field.tangent_half_window", self.policy_tangent_half_window * dt,
             "s tangent window", 0.02, 1.0, "policy_field.tangent_half_window"),
            ("path_following.tangent_half_window", self.path_tangent_half_window * dt,
             "s tangent window", 0.02, 1.0, "path_following.tangent_half_window"),
            ("settle_motion_tol_m", self.settle_motion_tol_m / dt,
             "m/s settle speed threshold", 1e-5, 5e-3, "settle_motion_tol_m"),
        )
        summary = ", ".join(f"{name}->{value:.4g} {unit}"
                            for name, value, unit, _, _, _ in checks)
        self.get_logger().info(f"[dt coupling] dt={dt}: {summary}")
        for name, value, unit, lo, hi, fix in checks:
            if lo <= value <= hi:
                continue
            direction = "too small" if value < lo else "too large"
            self.get_logger().warn(
                f"[dt coupling] {name} gives {value:.4g} {unit}, which is {direction} "
                f"(expected roughly {lo:g}..{hi:g}). This usually means dt was changed "
                f"without rescaling {fix} -- every sample-indexed parameter must scale "
                f"inversely with dt. See arbitrator_params.yaml's dt block.")

    # ------------------------------------------------------------------
    # Model loading (per arm)
    # ------------------------------------------------------------------
    def _load_model_for_arm(self, arm: str) -> ArmContext:
        """Load <data_dir>/<arm>/<output_filename>_<arm>.npz and return a
        freshly populated ArmContext for it. Called once per arm at startup.
        Arms listed in learning_model_arms load a prodmp_learning model
        instead (_load_learning_model_for_arm)."""
        if arm in self.learning_model_arms:
            return self._load_learning_model_for_arm(arm)
        npz_path = os.path.join(self.data_dir, arm, f"{self.output_filename}_{arm}.npz")
        if not os.path.exists(npz_path):
            self.get_logger().error(f"ProDMP model not found at {npz_path}.")
            raise FileNotFoundError(f"Missing ProDMP weights file: {npz_path}")
        data = np.load(npz_path)
        mu_w = data['mu_w']
        sigma_w = data['sigma_w'] if 'sigma_w' in data.files else None
        if sigma_w is None:
            self.get_logger().error(
                f"Model for arm '{arm}' does not contain sigma_w. Arbitrator requires covariance.")
            raise ValueError(f"sigma_w missing from model for arm '{arm}' - cannot compute arbitration.")
        tau_avg = float(data['tau_avg'])
        y0_nom = data['y0_nom']
        g_nom = data['g_nom']

        has_orientation = ('mu_w_ori' in data.files and 'q0_nom' in data.files
                          and 'g_ori_nom' in data.files)
        mu_w_ori = sigma_w_ori = q0_nom = g_ori_nom = None
        if has_orientation:
            mu_w_ori = data['mu_w_ori']
            sigma_w_ori = data['sigma_w_ori'] if 'sigma_w_ori' in data.files else None
            q0_nom = data['q0_nom']
            g_ori_nom = data['g_ori_nom']
            if sigma_w_ori is None:
                self.get_logger().warn(
                    f"Model for arm '{arm}' has mu_w_ori but no sigma_w_ori - "
                    "disabling angular channel for this arm.")
                has_orientation = False
                mu_w_ori = sigma_w_ori = q0_nom = g_ori_nom = None

        self.get_logger().info(
            f"Loaded ProDMP model for arm '{arm}' from {npz_path}: tau_avg={tau_avg:.2f}s, "
            f"mu_w shape={mu_w.shape}, has_orientation={has_orientation}, "
            f"trajectory_frame='{self.expected_trajectory_frame_by_arm.get(arm, 'base')}'")

        trajectory_frame = self.expected_trajectory_frame_by_arm.get(arm, 'base')

        return ArmContext(
            arm=arm,
            mu_w=mu_w, sigma_w=sigma_w, tau_avg=tau_avg, y0_nom=y0_nom, g_nom=g_nom,
            has_orientation=has_orientation,
            mu_w_ori=mu_w_ori, sigma_w_ori=sigma_w_ori, q0_nom=q0_nom, g_ori_nom=g_ori_nom,
            trajectory_frame=trajectory_frame,
            gen_start=np.array(y0_nom, dtype=float),
            current_goal=np.array(g_nom, dtype=float),
            current_g_ori=(np.array(g_ori_nom, dtype=float) if has_orientation else np.zeros(3)),
            gen_tau=tau_avg,
            c_r_lin_min=self._c_r_lin_min_default, c_r_lin_max=self._c_r_lin_max_default,
            c_r_ang_min=self._c_r_ang_min_default, c_r_ang_max=self._c_r_ang_max_default,
        )

    def _load_learning_model_for_arm(self, arm: str) -> ArmContext:
        """Load a prodmp_learning model into an ArmContext.

        The arbitrator's only dependence on the model is the table
        reconstruction in _reconstruct_generalized_tables, plus the nominal
        start/goal/orientation reference carried here. `q0_nom` is set to the
        model's REFERENCE rotation: every orientation rotation vector in this
        model is measured from it, and the arbitrator already forms the target
        as q0_nom * exp(rotvec), so nothing else changes. Unlike the
        prodmp_processing models, the orientation path does NOT start at
        rotation-vector zero; its start is the model's demonstrated start.
        """
        try:
            from prodmp_processing.learning.model_io import load_model
            from prodmp_processing.online.tables import demonstrated_goal, demonstrated_start
        except ImportError as error:
            self.get_logger().error(
                f"Arm '{arm}' is configured for a prodmp_learning model but the "
                f"package cannot be imported: {error}")
            raise
        path = os.path.join(
            self.learning_model_dir, arm, f"{self.learning_model_filename}_{arm}.npz")
        if not os.path.exists(path):
            self.get_logger().error(f"prodmp_learning model not found at {path}.")
            raise FileNotFoundError(f"Missing prodmp_learning model file: {path}")
        model = load_model(path)
        start_position, _ = demonstrated_start(model)
        goal_position, goal_rotvec = demonstrated_goal(model)
        trajectory_frame = self.expected_trajectory_frame_by_arm.get(arm, 'base')
        self.get_logger().info(
            f"Loaded prodmp_learning model for arm '{arm}' from {path}: "
            f"{model.align_method} x {model.fit_method}, tau={model.mean_duration:.2f}s, "
            f"n_basis={model.n_basis}, trajectory_frame='{trajectory_frame}'")
        return ArmContext(
            arm=arm,
            mu_w=model.mu, sigma_w=model.sigma, tau_avg=float(model.mean_duration),
            y0_nom=np.array(start_position, dtype=float), g_nom=np.array(goal_position, dtype=float),
            has_orientation=True,
            q0_nom=np.array(model.reference.as_quat(), dtype=float),
            g_ori_nom=np.array(goal_rotvec, dtype=float),
            learning_model=model,
            trajectory_frame=trajectory_frame,
            gen_start=np.array(start_position, dtype=float),
            current_goal=np.array(goal_position, dtype=float),
            current_g_ori=np.array(goal_rotvec, dtype=float),
            gen_tau=float(model.mean_duration),
            c_r_lin_min=self._c_r_lin_min_default, c_r_lin_max=self._c_r_lin_max_default,
            c_r_ang_min=self._c_r_ang_min_default, c_r_ang_max=self._c_r_ang_max_default,
        )

    @staticmethod
    def _cr_active_range_indices(n_active, n_traj):
        """Return (start, end) slicing sigma_t/cr to the part of the
        trajectory the runtime j* search can reach, for calibration and
        diagnostics:
          * end = ctx.n_active, the same settle-tail-excluded bound the
            nearest-point search and look-ahead are capped at (computed in
            _reconstruct_generalized_tables from where per-sample motion
            drops below settle_motion_tol_m, not from tau/dt). A larger
            window would set c_r_*_max from samples j* can never reach, so
            C_Rs would never approach +10.
          * start = 1 (skip sample 0) when more than one sample exists:
            position_basis() starts from P[0] = 0, so Sigma_t[0] is exactly
            zero and C_R[0] = -log(1e-20) ~= 46 is an artifact of t=0. Left
            in, it stretches the range and pins C_Rs near -10."""
        end = max(1, min(int(n_active), int(n_traj)))
        start = 1 if end > 1 else 0
        return start, end

    @staticmethod
    def _floored_trace(sigma, sigma_floor: float):
        """trace() of the EIGENVALUE-FLOORED covariance, for one (3,3) or a
        batch (n,3,3).

        C_R uses the same floored covariance as M_D (_regularize_covariance).
        Where every demonstration starts from the same point the covariance
        is exactly zero and the raw -log(trace) diverges, which would
        stretch the C_R range and pin C_Rs near its floor. Flooring bounds
        C_R at -log(3*floor^2).
        """
        sigma = np.asarray(sigma, dtype=float)
        floor_var = max(sigma_floor ** 2, 0.0)
        if floor_var <= 0.0:
            return np.trace(sigma, axis1=-2, axis2=-1)
        eig = np.linalg.eigvalsh(0.5 * (sigma + np.swapaxes(sigma, -1, -2)))
        return np.clip(eig, floor_var, None).sum(axis=-1)

    @classmethod
    def _cr_raw_values(cls, sigma_t, n_active, sigma_floor: float = 0.0):
        """1-D array of every C_R = -log(trace Sigma) sample over the active,
        runtime-reachable, artifact-excluded range (see
        _cr_active_range_indices). Shared helper for both the raw min/median/
        max diagnostic and the percentile-based calibration bounds below, so
        they are always computed over the IDENTICAL sample set."""
        start, end = cls._cr_active_range_indices(n_active, sigma_t.shape[0])
        sigma_active = sigma_t[start:end]
        traces = np.clip(cls._floored_trace(sigma_active, sigma_floor), 1e-20, None)
        return -np.log(traces)

    @classmethod
    def _cr_median(cls, sigma_t, n_active, sigma_floor: float = 0.0) -> float:
        """Median C_R over the same active, runtime-reachable,
        artifact-excluded range used by _cr_calibration_bounds (see
        _cr_active_range_indices), so the median-centering point and the
        [lo, hi] scaling bounds are always computed over the IDENTICAL
        sample set."""
        return float(np.median(cls._cr_raw_values(sigma_t, n_active, sigma_floor)))

    @classmethod
    def _cr_stats(cls, sigma_t, n_active, sigma_floor: float = 0.0):
        """(lo, median, hi) -- the RAW min/median/max of C_R over the active,
        runtime-reachable, artifact-excluded range. Used only for the
        diagnostic [C_R range] log (_report_confidence_range); calibration
        itself uses _cr_calibration_bounds below, which may clip these same
        raw extremes via percentiles."""
        cr = cls._cr_raw_values(sigma_t, n_active, sigma_floor)
        return float(np.min(cr)), float(np.median(cr)), float(np.max(cr))

    @classmethod
    def _cr_calibration_bounds(cls, sigma_t, n_active, percentile: float = 0.0,
                               sigma_floor: float = 0.0):
        """Return (lo, hi) calibration bounds for scaling C_R into [-10, 10].

        percentile == 0.0 (default): strict min/max over the reachable
            range; a single extreme sample sets the bound for the whole
            trajectory.
        percentile == p in (0, 50): the p-th and (100-p)-th percentiles. The
            extreme p% on each side clamp to +-gain in _scale_C_R_median,
            and the middle (100 - 2p)% spread over the full range. Not needed
            with eigenvalue flooring (_floored_trace), which removes the
            divergent start at its cause.
        Values outside [0, 49] are clamped (50 would collapse lo/hi)."""
        cr = cls._cr_raw_values(sigma_t, n_active, sigma_floor)
        p = float(np.clip(percentile, 0.0, 49.0))
        if p <= 0.0:
            lo, hi = float(np.min(cr)), float(np.max(cr))
        else:
            lo, hi = float(np.percentile(cr, p)), float(np.percentile(cr, 100.0 - p))
        if hi - lo < 1e-6:
            hi = lo + 1e-6
        return lo, hi

    def _confidence_covariances(self, ctx: ArmContext):
        """Return (sigma_lin, sigma_ang) for this context's installed
        trajectory, selected by ctx.trajectory_frame: ctx.sigma_t/sigma_t_ori
        for a base-frame context, ctx.sigma_t_object/sigma_t_ori_object for an
        object-frame one (whose base-frame arrays are None). trace(Sigma) is
        invariant under the base->object rotation, so either gives the same
        calibration."""
        if ctx.trajectory_frame == 'object':
            return ctx.sigma_t_object, ctx.sigma_t_ori_object
        if ctx.trajectory_frame == 'base':
            return ctx.sigma_t, ctx.sigma_t_ori
        raise ValueError(
            f"Unsupported trajectory_frame '{ctx.trajectory_frame}' for arm '{ctx.arm}'")

    def _calibrate_cr_bounds(self, ctx: ArmContext):
        """Set this context's C_R scaling bounds and median to its own
        trajectory's C_R range over ctx.n_active (_cr_active_range_indices),
        optionally percentile-clipped (_cr_calibration_bounds). Runs every
        time this arm's tables are (re)built, after ctx.n_active is set.
        Never touches another context's bounds."""
        sigma_lin, sigma_ang = self._confidence_covariances(ctx)
        if sigma_lin is None:
            raise RuntimeError(
                f"[{ctx.arm}] Cannot calibrate confidence bounds: linear "
                f"covariance for trajectory_frame='{ctx.trajectory_frame}' is "
                "not installed.")
        ctx.c_r_lin_min, ctx.c_r_lin_max = self._cr_calibration_bounds(
            sigma_lin, ctx.n_active, self.cr_calibration_percentile,
            self.sigma_floor_m)
        ctx.c_r_lin_med = self._cr_median(sigma_lin, ctx.n_active,
                                          self.sigma_floor_m)
        if ctx.has_orientation and sigma_ang is not None:
            ctx.c_r_ang_min, ctx.c_r_ang_max = self._cr_calibration_bounds(
                sigma_ang, ctx.n_active, self.cr_calibration_percentile,
                self.sigma_floor_rad)
            ctx.c_r_ang_med = self._cr_median(sigma_ang, ctx.n_active,
                                              self.sigma_floor_rad)
        self.get_logger().info(
            f"[C_R auto-calibrate:{ctx.arm}] (trajectory_frame="
            f"'{ctx.trajectory_frame}') linear bounds set to "
            f"[{ctx.c_r_lin_min:.2f}, {ctx.c_r_lin_max:.2f}] (median="
            f"{ctx.c_r_lin_med:.2f}), angular [{ctx.c_r_ang_min:.2f}, "
            f"{ctx.c_r_ang_max:.2f}] (median={ctx.c_r_ang_med:.2f}) "
            f"(n_active={ctx.n_active}, percentile={self.cr_calibration_percentile:.1f} "
            f"-- 0.0 means strict min/max; the same runtime-reachable bound "
            f"j*/lookahead are capped at). C_Rs is now centered on the median, "
            f"not the [min, max] midpoint -- see _scale_C_R_median.")

    def _report_confidence_range(self, ctx: ArmContext):
        """Log the min/median/max of C_R over the same range and covariance
        arrays _calibrate_cr_bounds uses, and warn when the configured bounds
        fail to bracket it (=> alpha saturated)."""
        sigma_lin, sigma_ang = self._confidence_covariances(ctx)
        if sigma_lin is None:
            self.get_logger().warn(
                f"[C_R range:{ctx.arm}] Cannot report confidence range: linear "
                f"covariance for trajectory_frame='{ctx.trajectory_frame}' is "
                "not installed.")
            return
        lo, med, hi = self._cr_stats(sigma_lin, ctx.n_active, self.sigma_floor_m)
        self.get_logger().info(
            f"[C_R range:{ctx.arm}] linear: min={lo:.2f}, median={med:.2f}, max={hi:.2f} "
            f"| configured bounds=[{ctx.c_r_lin_min}, {ctx.c_r_lin_max}] "
            f"centre={ctx.c_r_lin_med}")
        self._warn_cr_bounds(ctx, 'linear', lo, med, hi,
                             ctx.c_r_lin_min, ctx.c_r_lin_max, ctx.c_r_lin_med,
                             'C_R_lin_min/max')
        if ctx.has_orientation and sigma_ang is not None:
            loa, meda, hia = self._cr_stats(sigma_ang, ctx.n_active, self.sigma_floor_rad)
            self.get_logger().info(
                f"[C_R range:{ctx.arm}] angular: min={loa:.2f}, median={meda:.2f}, max={hia:.2f} "
                f"| configured bounds=[{ctx.c_r_ang_min}, {ctx.c_r_ang_max}] "
                f"centre={ctx.c_r_ang_med}")
            self._warn_cr_bounds(ctx, 'angular', loa, meda, hia,
                                 ctx.c_r_ang_min, ctx.c_r_ang_max, ctx.c_r_ang_med,
                                 'C_R_ang_min/max')

    def _warn_cr_bounds(self, ctx: ArmContext, label: str,
                        lo: float, med: float, hi: float,
                        cfg_min: float, cfg_max: float, cfg_med: float,
                        param_names: str):
        """Warn when the configured C_R bounds cannot produce a graded C_Rs
        for THIS model. Applied to both channels.

        Two distinct failures, both of which pin the robot term:

        1. NO OVERLAP -- the configured [min, max] and the model's real
           [lo, hi] are disjoint, so _scale_C_R_median clamps every sample
           to one rail.

        2. CENTRE OUTSIDE THE RANGE -- the sigmoid's 50% point (C_R_med)
           lies below lo or above hi. This is the failure the overlap test
           misses, and the default when auto_calibrate_cr_bounds is false:
           only _calibrate_cr_bounds assigns c_r_*_med, so it stays 0.0.
           C_R = -log(trace) is strongly positive (~5..12 on the right-arm
           model), so a centre of 0.0 sits below the whole range and the
           robot term saturates near 0.5 everywhere."""
        if cfg_max <= lo or cfg_min >= hi:
            self.get_logger().warn(
                f"[C_R range:{ctx.arm}] {label} bounds do NOT overlap the real C_R "
                f"range -> the robot term is pinned. Set {param_names} to about "
                f"[{lo:.1f}, {hi:.1f}] (centre {med:.1f}), or enable "
                f"auto_calibrate_cr_bounds.")
        elif not (lo <= cfg_med <= hi):
            self.get_logger().warn(
                f"[C_R range:{ctx.arm}] {label} sigmoid centre C_R_med={cfg_med:.2f} "
                f"lies OUTSIDE the model's real C_R range [{lo:.2f}, {hi:.2f}] -> the "
                f"robot term saturates {'high' if cfg_med < lo else 'low'} for the "
                f"whole trajectory. This is the expected result of running with "
                f"auto_calibrate_cr_bounds:=false, which never assigns a centre. "
                f"Enable auto_calibrate_cr_bounds, or set {param_names} to about "
                f"[{lo:.1f}, {hi:.1f}] and accept the midpoint centre.")

    # ------------------------------------------------------------------
    # Generalization ingestion: one validated callback for every arm,
    # branching on msg.trajectory_frame to the base-frame or object-frame
    # installer, both fed by the same reconstruction helper.
    # ------------------------------------------------------------------
    def _generalization_callback(self, arm: str, msg: ProDMPGeneralization):
        """Validate, dedupe, reconstruct, and install ONE arm's ProDMP
        generalization. Operates EXCLUSIVELY on that arm's ArmContext; never
        touches another arm's context.

        Duplicates: a redelivery of the SAME
        (arm, generation_id, header.stamp) -- e.g. a restarted arbitrator
        re-receiving the TRANSIENT_LOCAL latch -- is ignored. The SAME
        generation_id arriving again with a DIFFERENT header.stamp is a
        CONFLICT: logged as an error and rejected (never installed), since a
        generation_id is meant to be a stable, one-time identity."""
        ctx = self.contexts.get(arm)
        if ctx is None:
            self.get_logger().warn(
                f"Ignoring ProDMPGeneralization for arm '{arm}': no ArmContext "
                "configured for this arm.")
            return
        if msg.arm != arm:
            self.get_logger().warn(
                f"[{arm}] Ignoring ProDMPGeneralization: message's own arm field "
                f"('{msg.arm}') does not match the subscription's expected arm "
                f"('{arm}').")
            return
        if not (msg.tau > 1e-6):
            self.get_logger().warn(
                f"[{arm}] Ignoring ProDMPGeneralization with non-positive tau "
                f"({msg.tau}).")
            return

        stamp_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
        generation_id = int(msg.generation_id)
        if ctx.last_generation_id is not None and generation_id == ctx.last_generation_id:
            if stamp_ns == ctx.last_generation_stamp_ns:
                # Identical redelivery of the SAME generation (e.g. a
                # restarted arbitrator's TRANSIENT_LOCAL re-receive) --
                # ignore, do not reinstall/reset anything.
                return
            self.get_logger().error(
                f"[{arm}] Conflicting ProDMPGeneralization: generation_id={generation_id} "
                f"was already received with a different header.stamp (previous "
                f"stamp_ns={ctx.last_generation_stamp_ns}, new stamp_ns={stamp_ns}). "
                "Rejecting -- a generation_id must be a stable, one-time identity.")
            return

        # trajectory_frame is a uint8: any value other than the two message
        # constants is rejected, never treated as 'base'. Checked before
        # reconstruction, installation and the duplicate-detection update,
        # so a rejected message never changes control state.
        frame_value = int(msg.trajectory_frame)
        if frame_value == ProDMPGeneralization.TRAJECTORY_FRAME_BASE:
            msg_frame = 'base'
        elif frame_value == ProDMPGeneralization.TRAJECTORY_FRAME_OBJECT:
            msg_frame = 'object'
        else:
            self.get_logger().error(
                f"[{arm}] Rejecting ProDMPGeneralization: unsupported "
                f"trajectory_frame={frame_value}; expected "
                f"{ProDMPGeneralization.TRAJECTORY_FRAME_BASE} (BASE) or "
                f"{ProDMPGeneralization.TRAJECTORY_FRAME_OBJECT} (OBJECT). "
                "Not installed; existing tables and generation identity left "
                "unchanged.")
            return

        expected_frame = self.expected_trajectory_frame_by_arm.get(arm, 'base')
        if msg_frame != expected_frame:
            self.get_logger().error(
                f"[{arm}] Rejecting ProDMPGeneralization: message requests "
                f"trajectory_frame='{msg_frame}' but this deployment expects "
                f"'{expected_frame}' for arm '{arm}' (see "
                f"{'right' if arm == 'right' else 'left'}_trajectory_frame in "
                "arbitrator_params.yaml). Not installed.")
            return

        tables = self._reconstruct_generalized_tables(ctx, msg)

        if msg_frame == 'object':
            installed = self._install_object_frame_tables(ctx, msg, tables)
        else:
            installed = self._install_base_frame_tables(ctx, msg, tables)
        if not installed:
            return

        ctx.last_generation_id = generation_id
        ctx.last_generation_stamp_ns = stamp_ns
        ctx.last_skill_name = str(msg.skill_name)

    def _reconstruct_generalized_tables(self, ctx: ArmContext, msg: ProDMPGeneralization):
        """Reconstruct the generalized ProDMP trajectory distribution in the
        BASE frame from msg's specification, with the same math for every
        arm. Installs nothing on ctx: the caller's installer uses the arrays
        as-is (base frame) or rotates them into the object frame."""
        start_pos = np.array(msg.start_position, dtype=float)
        goal_pos = np.array(msg.goal_position, dtype=float)
        g_ori = np.array(msg.goal_orientation_rotvec, dtype=float)
        tau = float(msg.tau)
        has_orientation = bool(msg.has_orientation) and ctx.has_orientation

        if ctx.learning_model is not None:
            return self._reconstruct_learning_tables(ctx, start_pos, goal_pos, g_ori, tau,
                                                     has_orientation)

        # prodmp_core.required_settle_time owns s_floor, so this rollout has
        # the same length as the reference generator's.
        settle = required_settle_time(self.alpha_s, tau)
        n_steps = int((tau + settle) / self.dt) + 1

        _, mu_pos, sigma_pos = self.core.generalized_trajectory_distribution(
            ctx.mu_w, ctx.sigma_w, start_pos, goal_pos,
            ctx.y0_nom, ctx.g_nom, tau, n_steps=n_steps)

        if has_orientation:
            _, mu_ori, sigma_ori = self.core.trajectory_distribution(
                ctx.mu_w_ori, ctx.sigma_w_ori, np.zeros(3), g_ori,
                tau, n_steps=n_steps)
        else:
            mu_ori = None
            sigma_ori = None

        # n_active is derived from the INTEGRATED path, BEFORE the goal pin
        # below: the pin introduces a final sub-millimetre step that would
        # otherwise register as "still moving" and silently defeat the
        # settle-tail exclusion (settle_motion_tol_m is 1e-5 m, the pin is
        # ~2.8e-4 m). Segment lengths are invariant under the rigid transform
        # _install_object_frame_tables applies, so this single computation is
        # exactly equivalent for both frames.
        seg = np.linalg.norm(np.diff(mu_pos, axis=0), axis=1)
        moving = np.where(seg > self.settle_motion_tol_m)[0]
        n_active = int(moving[-1]) + 2 if moving.size else len(mu_pos)
        n_active = max(2, min(len(mu_pos), n_active))

        # The transformation system is a critically damped spring to the goal
        # plus a forcing term that vanishes with the phase, so lim y(t) = g
        # exactly; mu_pos[-1] is only a truncated Euler estimate of that limit
        # (~0.3 mm short on the deployed models). _select_command_target_index
        # latches the commanded pose to trajectory[-1] near the goal, so the
        # final sample is set to the analytic limit: terminal accuracy does
        # not depend on s_floor, tau or dt.
        # sigma_pos[-1] is NOT pinned: the spread at the goal is real data.
        mu_pos = np.array(mu_pos, dtype=float, copy=True)
        mu_pos[-1] = goal_pos
        if has_orientation:
            mu_ori = np.array(mu_ori, dtype=float, copy=True)
            mu_ori[-1] = g_ori

        return _ReconstructedTables(
            mu_pos=mu_pos, sigma_pos=sigma_pos, mu_ori=mu_ori, sigma_ori=sigma_ori,
            start_position=start_pos, goal_position=goal_pos,
            goal_orientation_rotvec=g_ori, tau=tau, has_orientation=has_orientation,
            n_active=n_active)

    def _reconstruct_learning_tables(self, ctx: ArmContext, start_pos, goal_pos, g_ori, tau,
                                     has_orientation):
        """_reconstruct_generalized_tables for a prodmp_learning model: mean
        and per-sample 3x3 covariances from the joint 6-DoF distribution
        (prodmp_processing.online.tables), on this node's own dt grid. The final
        samples are pinned to the goal exactly as for the other backend."""
        from prodmp_processing.online.tables import build_reference_tables
        built = build_reference_tables(
            ctx.learning_model, start_pos, goal_pos, tau, self.dt,
            goal_orientation_rotvec=g_ori if has_orientation else None,
            settle_motion_tol_m=self.settle_motion_tol_m)
        mu_pos = np.array(built.mu_position, dtype=float, copy=True)
        mu_pos[-1] = goal_pos
        mu_ori = sigma_ori = None
        if has_orientation:
            mu_ori = np.array(built.mu_orientation, dtype=float, copy=True)
            mu_ori[-1] = g_ori
            sigma_ori = built.sigma_orientation
        return _ReconstructedTables(
            mu_pos=mu_pos, sigma_pos=built.sigma_position, mu_ori=mu_ori, sigma_ori=sigma_ori,
            start_position=start_pos, goal_position=goal_pos,
            goal_orientation_rotvec=g_ori, tau=float(tau), has_orientation=has_orientation,
            n_active=built.n_active)

    def _install_base_frame_tables(self, ctx: ArmContext, msg: ProDMPGeneralization,
                                   tables: "_ReconstructedTables") -> bool:
        """Install a BASE-FRAME reconstruction as ctx's trajectory tables
        (ctx.mu_t/sigma_t/mu_t_ori/sigma_t_ori) and clear any object-frame
        arrays, so no stale table stays readable. Never publishes
        HandoverSkillReady (object frame only)."""
        ctx.last_generalization = msg
        ctx.path_committed = False
        ctx.mu_t = tables.mu_pos
        ctx.sigma_t = tables.sigma_pos
        ctx.mu_t_ori = tables.mu_ori
        ctx.sigma_t_ori = tables.sigma_ori
        ctx.has_orientation = tables.has_orientation

        ctx.gen_start = tables.start_position
        ctx.current_goal = tables.goal_position
        ctx.current_g_ori = tables.goal_orientation_rotvec if tables.has_orientation else np.zeros(3)
        ctx.gen_tau = tables.tau
        ctx.n_traj = ctx.mu_t.shape[0]

        # Computed before the goal pin; recomputing it from ctx.mu_t would
        # see the pin's ~0.3 mm step as motion and lose the settle-tail bound.
        ctx.n_active = max(2, min(ctx.n_traj, tables.n_active))

        # Clear any stale object-frame arrays.
        ctx.mu_t_object = None
        ctx.sigma_t_object = None
        ctx.mu_t_ori_object = None
        ctx.sigma_t_ori_object = None

        preserve_state = bool(msg.preserve_arbitration_state)
        if preserve_state:
            if ctx.j_prev is not None:
                ctx.j_prev = max(0, min(ctx.n_active - 1, ctx.j_prev))
        else:
            ctx.M_Da_lin = 0.0
            ctx.M_Da_ang = 0.0
            ctx.alpha_lin = 0.0
            ctx.alpha_ang = 0.0
            ctx.x_ref = None
            ctx.q_ref = None
            ctx.j_prev = None
            ctx.terminal_target_locked = False
        ctx.tables_ready = True

        if self.auto_calibrate_cr_bounds:
            self._calibrate_cr_bounds(ctx)

        self.get_logger().info(
            f"[{ctx.arm}] Installed BASE-FRAME generalized trajectory "
            f"(generation_id={msg.generation_id}, skill='{msg.skill_name}'): "
            f"{ctx.n_traj} points (active={ctx.n_active}, settle tail="
            f"{ctx.n_traj - ctx.n_active} excluded from search), tau={tables.tau:.2f}s, "
            f"start={np.round(tables.start_position, 3)}, "
            f"goal={np.round(tables.goal_position, 3)}, "
            f"preserve_arbitration_state={preserve_state}. Arbitration now tracks "
            "the goal-generalized path.")
        self._report_confidence_range(ctx)
        return True

    def _install_object_frame_tables(self, ctx: ArmContext, msg: ProDMPGeneralization,
                                     tables: "_ReconstructedTables") -> bool:
        """Validate the object-frame fields, then rigidly rotate the
        reconstructed base-frame distribution into the held-object frame
        active at generation time and cache it there:
            mu_object   = R_anchor^T @ (mu_base - p_anchor)
            sigma_object[j] = R_anchor^T @ sigma_base[j] @ R_anchor
        The base-frame arrays from `tables` are NOT retained as the
        authoritative trajectory for this context -- only the object-relative
        result is cached. Publishes the readiness handshake
        (HandoverSkillReady) on success; returns False (without installing
        anything) if validation fails."""
        if not msg.anchor_id:
            self.get_logger().error(
                f"[{ctx.arm}] Rejecting ProDMPGeneralization (trajectory_frame=OBJECT) "
                "with empty anchor_id.")
            return False

        anchor_orientation = np.array([
            msg.anchor_pose.orientation.x, msg.anchor_pose.orientation.y,
            msg.anchor_pose.orientation.z, msg.anchor_pose.orientation.w])
        anchor_norm = float(np.linalg.norm(anchor_orientation))
        if anchor_norm < 1e-6:
            self.get_logger().error(
                f"[{ctx.arm}] Rejecting ProDMPGeneralization (trajectory_frame=OBJECT): "
                "anchor_pose quaternion is invalid (near-zero norm).")
            return False
        anchor_orientation = anchor_orientation / anchor_norm
        anchor_position = np.array([
            msg.anchor_pose.position.x, msg.anchor_pose.position.y,
            msg.anchor_pose.position.z])

        R_anchor = Rotation.from_quat(anchor_orientation)
        R_anchor_inv = R_anchor.inv()
        mu_object = R_anchor_inv.apply(tables.mu_pos - anchor_position[None, :])
        R_mat_inv = R_anchor_inv.as_matrix()
        sigma_object = np.einsum('ij,njk,kl->nil', R_mat_inv, tables.sigma_pos, R_mat_inv.T)

        ctx.last_generalization = msg
        ctx.path_committed = False
        ctx.gen_start = tables.start_position
        ctx.mu_t_object = mu_object
        ctx.sigma_t_object = sigma_object

        if tables.has_orientation:
            # Orientation anchor:
            #   q0_object = inverse(q_object_at_generation) * q0_nom_base
            # The rotation-vector tables are reused unchanged, as long as every
            # conversion back to a base-frame target uses the CURRENT object
            # orientation with this q0_object (_run_object_frame_arbitration).
            ctx.q0_object = _quat_multiply(_quat_conjugate(anchor_orientation), ctx.q0_nom)
            ctx.mu_t_ori_object = tables.mu_ori
            ctx.sigma_t_ori_object = tables.sigma_ori
        else:
            ctx.q0_object = None
            ctx.mu_t_ori_object = None
            ctx.sigma_t_ori_object = None

        ctx.has_orientation = tables.has_orientation
        ctx.anchor_object_position = anchor_position.copy()
        ctx.anchor_object_orientation = anchor_orientation.copy()
        ctx.gen_tau = tables.tau
        ctx.n_traj = ctx.mu_t_object.shape[0]

        # A rigid transform preserves segment lengths, so n_active is the
        # base-frame value (see _ReconstructedTables.n_active).
        ctx.n_active = max(2, min(ctx.n_traj, tables.n_active))

        # Clear any stale base-frame arrays.
        ctx.mu_t = None
        ctx.sigma_t = None
        ctx.mu_t_ori = None
        ctx.sigma_t_ori = None

        preserve_state = bool(msg.preserve_arbitration_state)
        if preserve_state:
            if ctx.j_prev is not None:
                ctx.j_prev = max(0, min(ctx.n_active - 1, ctx.j_prev))
        else:
            ctx.M_Da_lin = 0.0
            ctx.M_Da_ang = 0.0
            ctx.alpha_lin = 0.0
            ctx.alpha_ang = 0.0
            ctx.x_ref = None
            ctx.q_ref = None
            ctx.j_prev = None
            ctx.terminal_target_locked = False
        ctx.tables_ready = True

        ctx.object_id = str(msg.anchor_id)
        ctx.candidate_id = int(msg.candidate_id)
        ctx.skill_ready = True

        if self.auto_calibrate_cr_bounds:
            # trace(Sigma) is invariant under rotation: same C_R bounds as in
            # the base frame.
            self._calibrate_cr_bounds(ctx)

        self.get_logger().info(
            f"[{ctx.arm}] Installed OBJECT-RELATIVE trajectory tables "
            f"(generation_id={msg.generation_id}, skill='{msg.skill_name}'): "
            f"object='{ctx.object_id}', candidate_id={ctx.candidate_id}, "
            f"tau={tables.tau:.2f}s, anchor_position={np.round(anchor_position, 3)}, "
            f"preserve_arbitration_state={preserve_state}. Held-object motion will "
            "NOT rebuild these tables again for this activation.")
        self._report_confidence_range(ctx)

        self._publish_skill_ready(ctx)
        return True

    def _invalidate_object_relative_skill(self, ctx: ArmContext, reason: str) -> None:
        """Invalidate ctx's cached object-relative skill package instead of
        regenerating the trajectory (e.g. after a large object jump). Requires a NEW
        HandoverSkillActivation plus a fresh ProDMPGeneralization
        generation_id before this arm can arbitrate again; degrades to
        pass-through in the meantime."""
        if not ctx.tables_ready:
            return
        self.get_logger().error(
            f"[{ctx.arm}] Invalidating object-relative skill package: {reason}. "
            "A new HandoverSkillActivation plus a fresh ProDMPGeneralization "
            "generation_id is required before this arm can arbitrate again.")
        ctx.tables_ready = False
        ctx.skill_ready = False
        ctx.mu_t_object = None
        ctx.sigma_t_object = None
        ctx.mu_t_ori_object = None
        ctx.sigma_t_ori_object = None
        ctx.x_ref = None
        ctx.q_ref = None
        ctx.j_prev = None
        ctx.terminal_target_locked = False
        self._publish_skill_ready(ctx)

    def _publish_skill_ready(self, ctx: ArmContext) -> None:
        """Publish the readiness handshake for ctx's
        CURRENT object_id/candidate_id and ready state."""
        msg = HandoverSkillReady()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.arm = ctx.arm
        msg.object_id = ctx.object_id
        msg.candidate_id = int(ctx.candidate_id) if ctx.candidate_id is not None else 0
        msg.ready = bool(ctx.skill_ready and ctx.tables_ready)
        self.pub_skill_ready.publish(msg)

    # ------------------------------------------------------------------
    # Subscriber callbacks
    # ------------------------------------------------------------------
    def _ee_callback(self, msg: QpState):
        """Single subscription; updates both arm contexts' EE pose from the
        corresponding fields of the same message."""
        for arm, ctx in self.contexts.items():
            pose = getattr(msg, f"ee_pose_{arm}", None)
            if pose is None:
                continue
            ctx.ee_position = np.array([pose.position.x, pose.position.y, pose.position.z])
            ctx.ee_quaternion = np.array([
                pose.orientation.x, pose.orientation.y,
                pose.orientation.z, pose.orientation.w])

    def _human_callback(self, arm: str, msg: QpTarget):
        ctx = self.contexts[arm]
        ctx.human_target = msg
        ctx.human_stamp = self.get_clock().now()

    def _active_arm_callback(self, msg: String):
        value = str(msg.data).strip().lower()
        if value not in ('left', 'right'):
            self.get_logger().warn(
                f"Ignoring invalid active arm '{msg.data}'; expected 'left' or "
                "'right'.")
            return
        previous = self.active_arm
        self.active_arm = value
        if previous != self.active_arm:
            self.get_logger().info(
                '[ARBITRATOR_GATE] event=active_arm_changed previous=%s active=%s '
                'task_assistance=%s' % (
                    previous or 'none', self.active_arm,
                    self.task_assistance_arm))

    def _assistance_arm_callback(self, msg: String):
        value = str(msg.data).strip().lower()
        if value not in _VALID_ASSISTANCE_VALUES:
            self.get_logger().warn(
                f"Ignoring unknown assistance_arm value '{msg.data}'; expected one of "
                f"{_VALID_ASSISTANCE_VALUES}.")
            return
        if value != self.task_assistance_arm:
            self.get_logger().info(
                '[ARBITRATOR_GATE] event=task_assistance_changed previous=%s '
                'task_assistance=%s active=%s' % (
                    self.task_assistance_arm, value,
                    self.active_arm or 'none'))
        self.task_assistance_arm = value

    def _grasp_state_callback(self, msg: GraspStateUpdate):
        """Track the grasp module state for the matching arm's context ONLY.
        When APPROACHING or ATTACHED the arbitrator passes through the
        teleop target without blending for that arm, since the grasp runs in
        full autonomy. A grasp event for one arm never affects the other."""
        ctx = self.contexts.get(msg.arm)
        if ctx is None:
            return
        was_active = ctx.grasp_active
        ctx.grasp_active = msg.grasp_phase in (
            GraspStateUpdate.APPROACHING, GraspStateUpdate.ATTACHED)
        if ctx.grasp_active and not was_active:
            self.get_logger().info(
                '[ARBITRATOR_GATE] event=grasp_ownership_changed arm=%s '
                'grasp_active=true phase=%d object=%s action=pass_through' % (
                    msg.arm, msg.grasp_phase, msg.object_id))
        elif not ctx.grasp_active and was_active:
            # Grasp finished/released: reseed x_ref from where the arm ended up
            # so we resume blending from the current position, not from where we
            # left off before the grasp. Only THIS context is reseeded.
            ctx.x_ref = None
            ctx.q_ref = None
            ctx.j_prev = None
            ctx.terminal_target_locked = False
            self.get_logger().info(
                '[ARBITRATOR_GATE] event=grasp_ownership_changed arm=%s '
                'grasp_active=false phase=%d object=%s '
                'action=reseed_reference_from_ee' % (
                    msg.arm, msg.grasp_phase, msg.object_id))

    # ------------------------------------------------------------------
    # Held-object tracking. These callbacks only update the live anchor of
    # every object-frame context; they never rebuild a trajectory table
    # (_install_object_frame_tables does, once). A large single-tick jump
    # invalidates the skill package instead of regenerating it.
    # ------------------------------------------------------------------
    def _held_object_pose_callback(self, msg: PoseStamped) -> None:
        position = np.array([
            msg.pose.position.x, msg.pose.position.y, msg.pose.position.z])
        orientation = np.array([
            msg.pose.orientation.x, msg.pose.orientation.y,
            msg.pose.orientation.z, msg.pose.orientation.w])
        now = self.get_clock().now()
        for arm in self.object_frame_arms:
            ctx = self.contexts[arm]
            self._check_object_pose_jump(ctx, position, orientation, now)
            ctx.object_position = position
            ctx.object_orientation = orientation
            ctx.object_pose_stamp = now

    def _held_object_twist_callback(self, msg: TwistStamped) -> None:
        linear = np.array([msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z])
        angular = np.array([msg.twist.angular.x, msg.twist.angular.y, msg.twist.angular.z])
        now = self.get_clock().now()
        for arm in self.object_frame_arms:
            ctx = self.contexts[arm]
            ctx.object_linear_velocity = linear
            ctx.object_angular_velocity = angular
            ctx.object_twist_stamp = now

    def _held_object_valid_callback(self, msg: Bool) -> None:
        for arm in self.object_frame_arms:
            self.contexts[arm].object_valid = bool(msg.data)

    def _held_object_id_callback(self, msg: String) -> None:
        for arm in self.object_frame_arms:
            ctx = self.contexts[arm]
            if ctx.tables_ready and ctx.object_id and msg.data and msg.data != ctx.object_id:
                self._invalidate_object_relative_skill(
                    ctx, f"held-object tracker now reports a different object_id "
                    f"('{msg.data}' != this skill's '{ctx.object_id}')")

    def _held_object_owner_callback(self, msg: String) -> None:
        for arm in self.object_frame_arms:
            self.contexts[arm].object_owner = str(msg.data)

    def _check_object_pose_jump(self, ctx: ArmContext, position: np.ndarray,
                                orientation: np.ndarray, now) -> None:
        """Large single-tick discontinuity guard: invalidate
        the skill package rather than attempt to regenerate the trajectory in
        response to a teleport-sized jump in the tracked object pose."""
        if ctx._prev_object_position is None or ctx._prev_object_stamp is None:
            ctx._prev_object_position = position.copy()
            ctx._prev_object_orientation = orientation.copy()
            ctx._prev_object_stamp = now
            return
        translation_jump = float(np.linalg.norm(position - ctx._prev_object_position))
        rotation_jump = float((
            Rotation.from_quat(ctx._prev_object_orientation).inv()
            * Rotation.from_quat(orientation)).magnitude())
        if ctx.tables_ready and (
                translation_jump > self.max_object_pose_jump_m
                or rotation_jump > self.max_object_rotation_jump_rad):
            self._invalidate_object_relative_skill(
                ctx, f"held-object pose jumped {translation_jump*1000:.1f}mm / "
                f"{np.degrees(rotation_jump):.1f}deg in one tick (limits: "
                f"{self.max_object_pose_jump_m*1000:.0f}mm / "
                f"{np.degrees(self.max_object_rotation_jump_rad):.0f}deg)")
        ctx._prev_object_position = position.copy()
        ctx._prev_object_orientation = orientation.copy()
        ctx._prev_object_stamp = now

    def _validate_live_anchor(self, ctx: ArmContext) -> bool:
        """True iff ctx's live held-object anchor is currently trustworthy
        enough to arbitrate in the object frame. Checks
        validity, object identity/ownership, and pose/twist freshness. Does
        NOT check tracking speed (that degrades assistance smoothly instead
        of gating outright -- see _object_feedforward and alpha scaling in
        _run_object_frame_arbitration)."""
        if not ctx.object_valid:
            return False
        if ctx.object_id and ctx.object_id != '' and ctx.object_owner:
            # object_owner is expected to be the GIVER arm (the arm that
            # currently holds/owns the object being handed over), never the
            # receiver context's own arm.
            if ctx.object_owner == ctx.arm:
                return False
        if ctx.object_position is None or ctx.object_orientation is None:
            return False
        if ctx.object_pose_stamp is None:
            return False
        now = self.get_clock().now()
        pose_age = (now - ctx.object_pose_stamp).nanoseconds * 1e-9
        if pose_age > self.object_pose_timeout_s:
            return False
        return True

    # ------------------------------------------------------------------
    # Arbitration helpers (all operate on an explicit ArmContext)
    # ------------------------------------------------------------------
    def _is_human_input_active(self, ctx: ArmContext) -> bool:
        """True iff ctx's latest human target is recent AND commands
        non-trivial velocity. target_manager publishes zero-velocity targets
        at its control rate when the device is idle; those must NOT engage
        assistance."""
        if ctx.human_stamp is None or ctx.human_target is None:
            return False
        elapsed = (self.get_clock().now() - ctx.human_stamp).nanoseconds * 1e-9
        if elapsed > self.human_input_timeout_s:
            return False
        v_lin = np.array([
            ctx.human_target.twist.linear.x,
            ctx.human_target.twist.linear.y,
            ctx.human_target.twist.linear.z])
        v_ang = np.array([
            ctx.human_target.twist.angular.x,
            ctx.human_target.twist.angular.y,
            ctx.human_target.twist.angular.z])
        return (float(np.linalg.norm(v_lin)) > self.human_velocity_deadband
                or float(np.linalg.norm(v_ang)) > self.human_velocity_deadband)

    def _find_nearest_point(self, ctx: ArmContext, x_r: np.ndarray,
                            rv_r: np.ndarray = None,
                            mu_t: Optional[np.ndarray] = None,
                            mu_t_ori: Optional[np.ndarray] = None) -> int:
        """Windowed nearest-point projection of x_r onto a mean path.

        mu_t/mu_t_ori default to the base-frame tables ctx.mu_t/ctx.mu_t_ori;
        _run_object_frame_arbitration passes the object-frame tables instead.
        x_r/rv_r must be in the same frame as the tables passed.

        The search is restricted to +/- nearest_search_window indices around the
        PREVIOUS index, so j* tracks the operator LOCALLY and can never teleport
        to a far part of the path (e.g. the trajectory start). The first search
        after a (re)seed (ctx.j_prev is None) is global. With
        phase_forward_only, j* is additionally clamped non-decreasing. Combines
        position (m^2) and orientation (rad^2, weighted by orientation_weight)."""
        if mu_t is None:
            mu_t = ctx.mu_t
        if mu_t_ori is None:
            mu_t_ori = ctx.mu_t_ori
        if ctx.j_prev is None:
            lo, hi = 0, ctx.n_active
        else:
            w = self.nearest_search_window
            lo = max(0, ctx.j_prev - w)
            hi = min(ctx.n_active, ctx.j_prev + w + 1)
        pos_dist_sq = np.sum((mu_t[lo:hi] - x_r[None, :]) ** 2, axis=1)
        if ctx.has_orientation and rv_r is not None and mu_t_ori is not None:
            ori_dist_sq = np.sum((mu_t_ori[lo:hi] - rv_r[None, :]) ** 2, axis=1)
            j = lo + int(np.argmin(pos_dist_sq + self.orientation_weight * ori_dist_sq))
        else:
            j = lo + int(np.argmin(pos_dist_sq))
        if self.phase_forward_only and ctx.j_prev is not None:
            j = max(j, ctx.j_prev)
        ctx.j_prev = j
        return j

    def _cumulative_arc_length(self, arm: str, trajectory: np.ndarray) -> np.ndarray:
        cached = self._arc_length_cache.get(arm)
        if cached is None or cached[0] is not trajectory:
            steps = np.linalg.norm(np.diff(np.asarray(trajectory, dtype=float), axis=0), axis=1)
            cached = (trajectory, np.concatenate(([0.0], np.cumsum(steps))))
            self._arc_length_cache[arm] = cached
        return cached[1]

    def _select_command_target_index(self, ctx: ArmContext, j_star: int,
                                     query_position: np.ndarray,
                                     trajectory: np.ndarray) -> int:
        """Select the spring-command index without making phase irreversible.

        ``j_star`` remains the bidirectional geometric projection used for
        confidence and diagnostics. Ordinarily its look-ahead target is
        restricted to the active (non-settled) portion of the rollout. Once
        that target reaches the active endpoint *and* the reference is inside
        the terminal basin, latch the command to the exact final rollout sample
        (including its final orientation). A small grasp-pose correction can
        then move ``j_star`` backward without replaying the demonstrated motion.

        The larger unlock radius preserves deliberate retreat: leaving the
        terminal basin by a meaningful distance releases the latch and resumes
        normal bidirectional look-ahead.
        """
        active_endpoint = ctx.n_active - 1
        ordinary_target = min(j_star + self.lookahead_steps, active_endpoint)
        if self.lookahead_distance_m > 0.0:
            ordinary_target = max(ordinary_target, arc_length_lookahead_index(
                self._cumulative_arc_length(ctx.arm, trajectory), j_star,
                self.lookahead_distance_m, active_endpoint))
        if not self.terminal_target_lock_enabled:
            ctx.terminal_target_locked = False
            return ordinary_target

        terminal_endpoint = len(trajectory) - 1
        distance_to_goal = float(np.linalg.norm(
            np.asarray(query_position) - trajectory[terminal_endpoint]))

        if ctx.terminal_target_locked:
            if distance_to_goal <= self.terminal_target_unlock_radius_m:
                return terminal_endpoint
            ctx.terminal_target_locked = False
            self.get_logger().info(
                f"[{ctx.arm}] Terminal command target unlocked after retreating "
                f"{distance_to_goal:.3f} m from the learned goal.")

        if (ordinary_target == active_endpoint
                and distance_to_goal <= self.terminal_target_lock_radius_m):
            ctx.terminal_target_locked = True
            self.get_logger().info(
                f"[{ctx.arm}] Terminal command target locked at the exact ProDMP "
                "goal; local grasp corrections may move j* backward without "
                "rewinding the commanded position or orientation.")
            return terminal_endpoint

        return ordinary_target

    # ------------------------------------------------------------------
    # Haptic guidance geometry (GuidanceGeometry, one message per arm)
    # ------------------------------------------------------------------
    # A gap longer than this between two publications restarts the limiter: the
    # first geometry after a gap (inactive arm, grasp, ...) is published as is.
    _GEOMETRY_LIMITER_RESET_S = 0.25

    def _limit_geometry_speed(self, ctx: ArmContext, now_s: float, position,
                              quaternion, tangent, tangent_ang, cov_lin, cov_ang):
        """Bound the speed of the published path sample (both renderers).

        The published sample moves toward the target sample at no more than
        guidance_point_max_speed_mps (position) and _radps (orientation); the
        tangents and covariances morph by the same fraction, so the geometry
        stays self-consistent. While the target moves slower than the limit
        (normal tracking) it is published unchanged. See
        guidance_point_max_speed_mps for why this is on the haptic side only."""
        target = (np.asarray(position, dtype=float),
                  np.asarray(quaternion, dtype=float),
                  np.asarray(tangent, dtype=float),
                  np.asarray(tangent_ang, dtype=float),
                  np.asarray(cov_lin, dtype=float),
                  None if cov_ang is None else np.asarray(cov_ang, dtype=float))
        previous = ctx.guidance_geometry_out
        dt = now_s - ctx.guidance_geometry_out_time
        out = target
        if (previous is not None and 0.0 < dt <= self._GEOMETRY_LIMITER_RESET_S
                and (self.guidance_point_max_speed_mps > 0.0
                     or self.guidance_point_max_speed_radps > 0.0)):
            fraction = 1.0
            distance = float(np.linalg.norm(target[0] - previous[0]))
            step = self.guidance_point_max_speed_mps * dt
            if step > 0.0 and distance > step:
                fraction = min(fraction, step / distance)
            q_prev = Rotation.from_quat(previous[1])
            q_target = Rotation.from_quat(target[1])
            angle = float((q_target * q_prev.inv()).magnitude())
            step = self.guidance_point_max_speed_radps * dt
            if step > 0.0 and angle > step:
                fraction = min(fraction, step / angle)
            if fraction < 1.0:
                out = self._interpolate_geometry(previous, target, fraction,
                                                 q_prev, q_target)
        ctx.guidance_geometry_out = out
        ctx.guidance_geometry_out_time = now_s
        return out

    @staticmethod
    def _interpolate_geometry(previous, target, fraction, q_prev, q_target):
        """Geometry a fraction of the way from ``previous`` to ``target``."""
        def lerp(a, b):
            return a + fraction * (b - a)

        def unit_lerp(a, b):
            # Directions are unit vectors; zero means "unknown" and is not
            # blended with a direction.
            if np.linalg.norm(a) < 0.5 or np.linalg.norm(b) < 0.5:
                return b
            blended = lerp(a, b)
            norm = float(np.linalg.norm(blended))
            return blended / norm if norm > 1e-9 else b

        relative = (q_target * q_prev.inv()).as_rotvec()
        quaternion = (Rotation.from_rotvec(fraction * relative) * q_prev).as_quat()
        cov_ang = (target[5] if previous[5] is None or target[5] is None
                   else lerp(previous[5], target[5]))
        return (lerp(previous[0], target[0]), quaternion,
                unit_lerp(previous[2], target[2]), unit_lerp(previous[3], target[3]),
                lerp(previous[4], target[4]), cov_ang)

    def _publish_guidance_geometry(
            self, ctx: ArmContext, renderer: int, position, quaternion,
            tangent, tangent_ang, cov_lin, cov_ang) -> None:
        """Publish ONE path sample with its tangents and covariances on
        /arbitrator/guidance_geometry/<arm>, in base_footprint. ``cov_ang``
        None means "no orientation channel" (has_orientation=false). Reached
        only after every early-return gate (task assistance, active arm,
        tables ready, grasp autonomy) has passed, so the topic goes stale
        under exactly those conditions and haption_force_manager degrades to
        sync-only feedback."""
        now = self.get_clock().now()
        (position, quaternion, tangent, tangent_ang, cov_lin, cov_ang) = \
            self._limit_geometry_speed(
                ctx, now.nanoseconds * 1e-9, position, quaternion, tangent,
                tangent_ang, cov_lin, cov_ang)
        msg = GuidanceGeometry()
        msg.header.stamp = now.to_msg()
        msg.header.frame_id = 'base_footprint'
        msg.renderer = int(renderer)
        msg.has_orientation = cov_ang is not None
        msg.point.position.x = float(position[0])
        msg.point.position.y = float(position[1])
        msg.point.position.z = float(position[2])
        msg.point.orientation.x = float(quaternion[0])
        msg.point.orientation.y = float(quaternion[1])
        msg.point.orientation.z = float(quaternion[2])
        msg.point.orientation.w = float(quaternion[3])
        msg.tangent.x, msg.tangent.y, msg.tangent.z = (float(v) for v in tangent)
        msg.tangent_ang.x, msg.tangent_ang.y, msg.tangent_ang.z = (
            float(v) for v in tangent_ang)
        msg.cov_lin = [float(v) for v in np.asarray(cov_lin, dtype=float).reshape(9)]
        msg.cov_ang = [float(v) for v in (
            np.zeros(9) if cov_ang is None else np.asarray(cov_ang, dtype=float).reshape(9))]
        self.pub_guidance_geometry[ctx.arm].publish(msg)

    def _publish_impedance_geometry(
            self, ctx: ArmContext, j_target,
            target_position_base: Optional[np.ndarray] = None,
            q_target_base: Optional[np.ndarray] = None,
            sigma_lin_base: Optional[np.ndarray] = None,
            sigma_ang_base: Optional[np.ndarray] = None) -> None:
        """Impedance renderer: publish the SAME look-ahead sample this node
        already uses internally for blending THIS arm (j_target), with its
        covariance, for haption_force_manager's explicit W_guide term.

        The *_base arguments let the object-frame path pass its target and
        covariance already transformed to base_footprint. When omitted they
        default to ctx.mu_t/ctx.sigma_t at j_target."""
        if target_position_base is None:
            target_position_base = ctx.mu_t[j_target]
        if sigma_lin_base is None:
            sigma_lin_base = ctx.sigma_t[j_target]

        if q_target_base is not None:
            q_target = q_target_base
        elif ctx.has_orientation and ctx.mu_t_ori is not None:
            q_target = rotvec_to_quaternion(ctx.mu_t_ori[j_target], ctx.q0_nom)
        else:
            q_target = ctx.q_ref

        if sigma_ang_base is not None:
            cov_ang = sigma_ang_base
        elif ctx.has_orientation and ctx.sigma_t_ori is not None:
            cov_ang = ctx.sigma_t_ori[j_target]
        else:
            cov_ang = None
        self._publish_guidance_geometry(
            ctx, GuidanceGeometry.RENDERER_IMPEDANCE, target_position_base,
            q_target, np.zeros(3), np.zeros(3), sigma_lin_base, cov_ang)

    def _publish_tube_geometry(
            self, ctx: ArmContext, j_star: int, R_BO: Optional[Rotation] = None,
            p_BO: Optional[np.ndarray] = None) -> None:
        """Vector_field renderer: publish the path sample at the phase j* of
        the reference sent to the QP (the same phase the impedance renderer
        and the blending use) with the local tangents and covariances. The
        tube law itself is evaluated in haption_force_manager.

        Base-frame arm: ``R_BO``/``p_BO`` are None. Object-frame arm: the
        tables and the tangents are in the object frame and the result is
        rotated into base_footprint (position, tangents, covariances,
        orientation)."""
        object_frame = R_BO is not None
        if object_frame:
            mu, sigma = ctx.mu_t_object, ctx.sigma_t_object
            mu_ori, sigma_ori, q0 = ctx.mu_t_ori_object, ctx.sigma_t_ori_object, ctx.q0_object
        else:
            mu, sigma = ctx.mu_t, ctx.sigma_t
            mu_ori, sigma_ori, q0 = ctx.mu_t_ori, ctx.sigma_t_ori, ctx.q0_nom

        j = int(j_star)
        tangent, _ = trajectory_tangent_and_speed(
            mu, j, self.dt, self.policy_tangent_half_window, ctx.n_active,
            min_speed=self.policy_tangent_min_speed_lin)
        position = mu[j]
        cov_lin = sigma[j]

        has_orientation = (
            ctx.has_orientation and mu_ori is not None
            and sigma_ori is not None and q0 is not None)
        if has_orientation:
            tangent_ang, _ = trajectory_angular_tangent_and_speed(
                mu_ori, q0, j, self.dt, self.policy_tangent_half_window,
                ctx.n_active, min_speed=self.policy_tangent_min_speed_ang)
            quaternion = rotvec_to_quaternion(mu_ori[j], q0)
            cov_ang = sigma_ori[j]
        else:
            tangent_ang = np.zeros(3)
            quaternion = np.array([0.0, 0.0, 0.0, 1.0])
            cov_ang = None

        if object_frame:
            R = R_BO.as_matrix()
            position = R_BO.apply(position) + p_BO
            tangent = R_BO.apply(tangent)
            cov_lin = R @ cov_lin @ R.T
            if has_orientation:
                tangent_ang = R_BO.apply(tangent_ang)
                quaternion = _quat_multiply(ctx.object_orientation, quaternion)
                # cov_ang stays in the frame of its reference orientation,
                # as for the base-frame arm.
        self._publish_guidance_geometry(
            ctx, GuidanceGeometry.RENDERER_VECTOR_FIELD, position, quaternion,
            tangent, tangent_ang, cov_lin, cov_ang)

    def _publish_guidance_geometry_base(self, ctx: ArmContext, j_star, j_target) -> None:
        """Base-frame arm: publish the geometry the configured renderer needs,
        from the phase j* (vector_field) or its look-ahead j_target (impedance)."""
        if self.guidance_renderer == 'vector_field':
            self._publish_tube_geometry(ctx, j_star)
        else:
            self._publish_impedance_geometry(ctx, j_target)

    def _publish_guidance_geometry_object(
            self, ctx: ArmContext, j_star, j_target, R_BO: Rotation, p_BO: np.ndarray,
            target_base, q_target_base, sigma_lin_base, sigma_ang_base) -> None:
        """Object-frame arm: same as the base-frame method, in base_footprint."""
        if self.guidance_renderer == 'vector_field':
            self._publish_tube_geometry(ctx, j_star, R_BO, p_BO)
        else:
            self._publish_impedance_geometry(
                ctx, j_target, target_position_base=target_base,
                q_target_base=q_target_base, sigma_lin_base=sigma_lin_base,
                sigma_ang_base=sigma_ang_base)

    @staticmethod
    def _compute_robot_confidence(sigma_j: np.ndarray,
                                  sigma_floor: float = 0.0) -> float:
        """C_R = -log(trace(Sigma_j*)), on the EIGENVALUE-FLOORED covariance.

        Uses the same sigma_floor as the Mahalanobis distance so both
        confidence terms see the same regularized covariance (see
        _floored_trace)."""
        return -np.log(max(
            float(SharedAutonomyArbitrator._floored_trace(sigma_j, sigma_floor)),
            1e-20))

    @staticmethod
    def _regularize_covariance(sigma_j: np.ndarray, sigma_floor: float) -> np.ndarray:
        """Eigenvalue-clamped regularization: Sigma_eff = V @ diag(max(lambda_i,
        floor^2)) @ V^T, where (lambda_i, V) is Sigma_j's eigendecomposition.

        NOT additive (Sigma_j + floor^2*I), which would shift every
        eigenvalue and pull the tube's anisotropic shape toward isotropic.
        Only eigenvalues below the floor are changed. floor_var is a noise
        floor that keeps Sigma^-1 finite, not an acceptable tracking error
        (see sigma_floor_m/_rad)."""
        floor_var = max(sigma_floor ** 2, 1e-12)
        sigma_sym = 0.5 * (sigma_j + sigma_j.T)  # guard against float roundoff asymmetry
        eigvals, eigvecs = np.linalg.eigh(sigma_sym)
        clamped = np.clip(eigvals, floor_var, None)
        return eigvecs @ np.diag(clamped) @ eigvecs.T

    @classmethod
    def _compute_mahalanobis_distance(cls, x, mu_j, sigma_j, sigma_floor=0.0) -> float:
        """M_D = sqrt((x - mu_j)^T Sigma_eff^{-1} (x - mu_j)).

        Sigma_eff is Sigma_j with each eigenvalue floored
        (_regularize_covariance), so a razor-thin distribution (start and
        goal, where all demos agree) does not blow M_D up on a tiny,
        unavoidable deviation.
        """
        diff = x - mu_j
        sigma_reg = cls._regularize_covariance(sigma_j, sigma_floor)
        try:
            sigma_inv = np.linalg.inv(sigma_reg)
        except np.linalg.LinAlgError:
            sigma_inv = np.linalg.pinv(sigma_reg)
        return float(np.sqrt(max(float(diff @ sigma_inv @ diff), 0.0)))

    @staticmethod
    def _scale_C_R_median(C_R: float, C_R_min: float, C_R_max: float,
                          C_R_med: float, gain: float = 10.0) -> float:
        """Piecewise-linear map of C_R onto [-gain, +gain]: C_R_med -> 0 (the
        sigmoid's 50% point), C_R_min -> -gain, C_R_max -> +gain.

        The only C_R -> C_Rs mapping in the node (called by _run_channel).
        Centred on the trajectory's median C_R rather than the midpoint of
        [C_R_min, C_R_max]: C_R is right-skewed (a small tight-covariance
        tail pulls C_R_max up), so a midpoint centre would put the 50% point
        at a tube width most of the trajectory never reaches and pin
        sigmoid(C_Rs) near 0. With the median, about half the trajectory
        lies on each side. The two segments have different slopes because of
        the same skew.

        gain sets the steepness independently of the centre: 10 (the
        paper's scale) saturates within roughly the middle ~40% of each
        segment; 3-5 gives a more graded response (c_r_sigmoid_gain_*)."""
        if C_R >= C_R_med:
            if C_R_max <= C_R_med:
                return gain
            normalized = min(1.0, (C_R - C_R_med) / (C_R_max - C_R_med))
            return normalized * gain
        if C_R_med <= C_R_min:
            return -gain
        normalized = min(1.0, (C_R_med - C_R) / (C_R_med - C_R_min))
        return -normalized * gain

    @staticmethod
    def _scale_C_H(C_H: float) -> float:
        """C_Hs = 0.5 * (1 - C_H): 0 for the highest human confidence (on-path),
        0.5 for the lowest (off-path), per the paper (Eq. 12)."""
        return max(0.0, min(0.5, 0.5 * (1.0 - C_H)))

    @staticmethod
    def _compute_alpha(C_Rs: float, C_Hs: float) -> float:
        """alpha = 0.5 * sigmoid(C_Rs) + C_Hs, UNCAPPED.

        The alpha_max cap is NOT applied here -- the single call site does
        `min(self._compute_alpha(...), self.alpha_max)`. Any new caller must
        apply the cap too, or the operator loses the (1 - alpha_max)
        authority the cap exists to guarantee."""
        return 0.5 * (1.0 / (1.0 + np.exp(-C_Rs))) + C_Hs

    @staticmethod
    def _integrate_quaternion(q: np.ndarray, omega: np.ndarray, dt: float) -> np.ndarray:
        """Integrate angular velocity omega (3,) over dt into quaternion q (xyzw)
        via the exponential map: q_new = dq * q."""
        angle = float(np.linalg.norm(omega)) * dt
        if angle < 1e-12:
            dq = np.array([*(omega * dt * 0.5), 1.0])
        else:
            axis = omega / (float(np.linalg.norm(omega)) + 1e-30)
            half = angle * 0.5
            s = np.sin(half)
            dq = np.array([axis[0] * s, axis[1] * s, axis[2] * s, np.cos(half)])
        q_new = _quat_multiply(dq, q)
        n = float(np.linalg.norm(q_new))
        return q_new / n if n > 1e-12 else q_new

    @staticmethod
    def _shortest_spatial_rotation_error(q_target: np.ndarray,
                                         q_current: np.ndarray) -> np.ndarray:
        """Shortest spatial rotation taking ``q_current`` to ``q_target``.

        Not a difference of rotation vectors: those jump at +/-pi and can
        request an almost-full revolution between two close orientations.
        Quaternion composition followed by the logarithm is sign-invariant
        and returns the geodesic error with magnitude <= pi. The spatial-frame
        convention matches ``_integrate_quaternion``'s left multiplication.
        """
        q_error = _quat_multiply(q_target, _quat_conjugate(q_current))
        norm = float(np.linalg.norm(q_error))
        if norm < 1e-12:
            return np.zeros(3)
        return Rotation.from_quat(q_error / norm).as_rotvec()

    @staticmethod
    def _ref_rotvec(ctx: ArmContext) -> np.ndarray:
        """Rotation vector of ctx's current reference orientation relative to
        ctx.q0_nom (matches the ctx.mu_t_ori convention)."""
        q_rel = _quat_multiply(_quat_conjugate(ctx.q0_nom), ctx.q_ref)
        return _quat_to_rotvec(q_rel)

    def _run_channel(self, x_r, mu_j, sigma_j, C_R_min, C_R_max, C_R_med, gain, q,
                     M_Da_prev, sigma_floor):
        """Run one arbitration channel: robot/human confidence -> alpha, plus a
        diagnostic decomposition. Returns
        (alpha, M_Da, C_R, C_H, C_Rs, C_Hs, diag), where C_Rs (scaled to
        [-gain, +gain]) and C_Hs (scaled to [0, 0.5]) are the values actually
        fed to the sigmoid/blend -- published for the plotter so the two
        confidences can be compared on their own consistent scales.

        C_R_med centres C_Rs's sigmoid on the trajectory's median C_R
        (_scale_C_R_median). Without auto_calibrate_cr_bounds it stays 0.0,
        below any real C_R range, and the robot term saturates
        (_warn_cr_bounds reports this). gain sets the sigmoid's steepness.

        sigma_floor is the minimum trusted covariance eigenvalue for the
        Mahalanobis distance (_regularize_covariance), so C_H does not
        collapse in the tight start/goal regions.

        M_D/M_Da are computed every call, also while the operator is idle:
        x_ref is frozen then, so the distance stays meaningful.

        alpha is a pure function of the confidences and is not zeroed while
        the operator is idle, so it stays continuous through pauses and
        clutching. 'If the operator stops, the assistance stops' is enforced
        by the callers, which zero the automation's twist while idle (the
        linear path follower is paced by the operator's speed and vanishes
        on its own)."""
        C_R = self._compute_robot_confidence(sigma_j, sigma_floor)
        C_Rs = self._scale_C_R_median(C_R, C_R_min, C_R_max, C_R_med, gain)
        M_D = self._compute_mahalanobis_distance(x_r, mu_j, sigma_j, sigma_floor)
        M_Da = (M_Da_prev * (self.T_f - 1) + M_D) / self.T_f
        C_H = float(np.exp(-M_Da / q))
        C_Hs = self._scale_C_H(C_H)
        alpha = min(self._compute_alpha(C_Rs, C_Hs), self.alpha_max)
        diag = self._build_confidence_diag(x_r, mu_j, sigma_j, M_D, M_Da, C_H)
        return alpha, M_Da, C_R, C_H, C_Rs, C_Hs, diag

    @staticmethod
    def _build_confidence_diag(x, mu, sigma, m_d, m_da, c_h):
        """11-float decomposition: [euclidean_err, M_D, M_Da, C_H, sigma_rms,
        err_xyz(3), std_xyz(3)] in the channel's native units."""
        err = np.asarray(x, dtype=float) - np.asarray(mu, dtype=float)
        std = np.sqrt(np.clip(np.diag(sigma), 0.0, None))
        sigma_rms = float(np.sqrt(max(float(np.trace(sigma)), 0.0) / 3.0))
        return [
            float(np.linalg.norm(err)), float(m_d), float(m_da), float(c_h),
            sigma_rms, float(err[0]), float(err[1]), float(err[2]),
            float(std[0]), float(std[1]), float(std[2])]

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def _timer_callback(self):
        """Process every configured arm each tick so every
        /qp/target_state/<arm> stays alive. Gating order: no teleop target,
        grasp, task selection, active arm, tables, EE pose (see the module
        docstring)."""
        for arm in self.arms:
            ctx = self.contexts[arm]

            # Nothing safe to publish before this arm's first teleop message.
            if ctx.human_target is None:
                self._set_gate_decision(ctx, 'no_human_target')
                continue

            # Grasp transaction owns this arm: pass through unconditionally,
            # regardless of task/active-arm gating (highest priority).
            if ctx.grasp_active:
                self._set_gate_decision(ctx, 'grasp_pass_through')
                self._publish_pass_through(ctx)
                continue

            # Task lifecycle does not currently permit assistance on this arm.
            if self.task_assistance_arm != arm:
                self._set_gate_decision(ctx, 'task_pass_through')
                self._publish_pass_through(ctx)
                continue

            # Operator is not controlling the task-selected arm. Strict
            # equality: before the first active_arm message (None) no arm
            # blends, so blending cannot start before the gate has published.
            if self.active_arm != arm:
                self._set_gate_decision(ctx, 'inactive_arm_pass_through')
                self._publish_pass_through(ctx)
                continue

            # No generalized trajectory installed yet for this arm.
            if not ctx.tables_ready:
                self._set_gate_decision(ctx, 'no_tables_pass_through')
                if not ctx.warned_no_tables:
                    if ctx.trajectory_frame == 'object':
                        source_hint = (
                            f"a HandoverSkillActivation + a one-shot "
                            f"ProDMPGeneralization(trajectory_frame=OBJECT) on "
                            f"/prodmp/generalization/{arm} (is the left "
                            f"prodmp_reference_generator and handover_task_coordinator "
                            f"running?)")
                    else:
                        source_hint = (
                            f"a ProDMPGeneralization(trajectory_frame=BASE) broadcast on "
                            f"/prodmp/generalization/{arm} (is prodmp_reference_generator "
                            f"running for this arm?)")
                    self.get_logger().warn(
                        f"[{arm}] Waiting for {source_hint} before arbitrating. "
                        f"Passing the operator's target straight through to "
                        f"the QP in the meantime.")
                    ctx.warned_no_tables = True
                self._publish_pass_through(ctx)
                continue

            # Need at least one EE pose to seed x_ref.
            if ctx.ee_position is None:
                self._set_gate_decision(ctx, 'no_ee_pass_through')
                self._publish_pass_through(ctx)
                continue

            self._set_gate_decision(ctx, 'arbitrating')
            if ctx.needs_reanchor:
                self._reanchor_to_ee(ctx)
                ctx.needs_reanchor = False
            self._log_gate_snapshot(ctx)
            self._run_arbitration_for_arm(ctx)

    def _reanchor_to_ee(self, ctx: ArmContext) -> None:
        """Start (or restart) arbitration from where the arm really is.

        Called on the first arbitrating tick after any period in which this
        arm was not arbitrated. Over such a period the QP follows the
        operator, so a retained x_ref (and the path start the reference
        generator captured when it launched) no longer match the EE. Here
        x_ref/q_ref are dropped (they reseed from the EE on this very tick).
        For both frames the path is rebuilt from the current EE (SAME goal,
        tau and orientation goal) only the FIRST time, so the assisted path
        starts at the EE and not at an earlier pose. Afterwards it is
        committed: restarts after a release or abandoned grasp keep the
        previously identified path and never recompute it from the hand."""
        ctx.x_ref = None
        ctx.q_ref = None
        ctx.j_prev = None
        ctx.M_Da_lin = 0.0
        ctx.M_Da_ang = 0.0
        ctx.alpha_lin = 0.0
        ctx.alpha_ang = 0.0
        ctx.terminal_target_locked = False

        if ctx.path_committed:
            return
        self._rebase_path_on_ee(ctx)
        ctx.path_committed = True

    def _rebase_path_on_ee(self, ctx: ArmContext) -> None:
        """Rebuild the path from the current EE (same goal, tau and
        orientation goal). Runs once per installed generalization.

        Object-frame arm: the generalization message is written at the object
        pose of its generation (the anchor), so the EE is first carried to that
        pose -- expressed in the CURRENT object frame, then mapped back with the
        anchor. The rebuilt path then starts at the EE relative to the object,
        exactly as the base-frame arm's path starts at the EE."""
        msg = ctx.last_generalization
        if msg is None or ctx.gen_start is None or ctx.ee_position is None:
            return
        start = np.asarray(ctx.ee_position, dtype=float)
        object_frame = ctx.trajectory_frame == 'object'
        if object_frame:
            if (ctx.object_position is None or ctx.object_orientation is None
                    or ctx.anchor_object_position is None
                    or ctx.anchor_object_orientation is None):
                return
            R_now = Rotation.from_quat(ctx.object_orientation)
            R_anchor = Rotation.from_quat(ctx.anchor_object_orientation)
            start = ctx.anchor_object_position + R_anchor.apply(
                R_now.inv().apply(start - ctx.object_position))
        offset = float(np.linalg.norm(start - ctx.gen_start))
        if offset <= self.reanchor_tolerance_m:
            return
        rebased = copy.copy(msg)
        rebased.start_position = [float(v) for v in start]
        rebased.preserve_arbitration_state = False
        tables = self._reconstruct_generalized_tables(ctx, rebased)
        install = (self._install_object_frame_tables if object_frame
                   else self._install_base_frame_tables)
        if not install(ctx, rebased, tables):
            return
        self.get_logger().info(
            f"[{ctx.arm}] Path re-anchored: it started {offset:.3f} m from the "
            f"current EE; rebuilt from start={np.round(start, 3)}.")
        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = 'base_footprint'
        pose.pose.position.x = float(start[0])
        pose.pose.position.y = float(start[1])
        pose.pose.position.z = float(start[2])
        if ctx.ee_quaternion is not None:
            pose.pose.orientation.x = float(ctx.ee_quaternion[0])
            pose.pose.orientation.y = float(ctx.ee_quaternion[1])
            pose.pose.orientation.z = float(ctx.ee_quaternion[2])
            pose.pose.orientation.w = float(ctx.ee_quaternion[3])
        else:
            pose.pose.orientation.w = 1.0
        self.pub_reanchor[ctx.arm].publish(pose)

    @staticmethod
    def _debug_vector(value) -> str:
        if value is None:
            return 'none'
        array = np.asarray(value, dtype=float).reshape(-1)
        return '[' + ','.join(f'{item:.4f}' for item in array) + ']'

    def _set_gate_decision(self, ctx: ArmContext, decision: str) -> None:
        """Log only routing changes; the 200 Hz timer stays readable."""
        previous = self._gate_decision.get(ctx.arm)
        self._gate_decision[ctx.arm] = decision
        if decision != 'arbitrating':
            ctx.needs_reanchor = True
        if not self.gating_debug_enabled or previous == decision:
            return
        self.get_logger().info(
            '[ARBITRATOR_GATE] event=decision_changed arm=%s previous=%s '
            'decision=%s guidance_mode=%s task_assistance=%s active_arm=%s '
            'grasp_active=%s tables_ready=%s' % (
                ctx.arm, previous or 'none', decision, self.guidance_mode,
                self.task_assistance_arm, self.active_arm or 'none',
                str(ctx.grasp_active).lower(), str(ctx.tables_ready).lower()))

    def _log_gate_snapshot(self, ctx: ArmContext) -> None:
        if not self.gating_debug_enabled:
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        if now - self._last_gate_debug[ctx.arm] < self.gating_debug_period_s:
            return
        self._last_gate_debug[ctx.arm] = now
        human_position = None
        human_twist = None
        if ctx.human_target is not None:
            pose = ctx.human_target.pose.position
            twist = ctx.human_target.twist.linear
            human_position = np.array([pose.x, pose.y, pose.z])
            human_twist = np.array([twist.x, twist.y, twist.z])
        self.get_logger().info(
            '[ARBITRATOR_GATE] event=snapshot arm=%s decision=%s '
            'guidance_mode=%s task_assistance=%s active_arm=%s '
            'human_target=%s ee=%s x_ref=%s human_twist=%s alpha_lin=%.4f' % (
                ctx.arm, self._gate_decision.get(ctx.arm, 'unknown'),
                self.guidance_mode, self.task_assistance_arm,
                self.active_arm or 'none', self._debug_vector(human_position),
                self._debug_vector(ctx.ee_position),
                self._debug_vector(ctx.x_ref),
                self._debug_vector(human_twist), ctx.alpha_lin))

    def _run_arbitration_for_arm(self, ctx: ArmContext):
        """Dispatch to the base-frame or object-frame arbitration. Keep this
        the only place that distinguishes the two: no frame-condition
        branches inside either implementation."""
        if ctx.trajectory_frame == 'object':
            self._run_object_frame_arbitration(ctx)
        else:
            self._run_base_frame_arbitration(ctx)

    def _publish_pass_through(self, ctx: ArmContext):
        """Republish ctx's latest human teleop target UNCHANGED on
        /qp/target_state/<arm>. Never resets x_ref/j_prev -- a transient
        gating mismatch (grasp active, task deselected, operator switched
        arms, tables not ready yet) must not discard arbitration state that
        may become relevant again moments later."""
        if ctx.human_target is not None:
            self._log_gate_snapshot(ctx)
            self.pub_blended[ctx.arm].publish(ctx.human_target)
            self._publish_pass_through_marker(ctx)

    def _publish_pass_through_marker(self, ctx: ArmContext) -> None:
        """Keep the reference marker on screen while the arm is NOT arbitrated.

        The QP then follows the operator's target (or the grasp module's, which
        reaches the QP through the same target), so that is the reference to
        draw: a gripper at the target, fixed green because nothing is blended
        (alpha = 0). Same namespace/ids as the blended marker, which it
        replaces; the look-ahead arrow only exists while blending, so it is
        removed. Only the operated arm is drawn -- the other arm's marker is
        cleared once, as target_manager does in pure teleoperation."""
        ctx.marker_tick += 1
        if ctx.marker_tick % self._marker_decim != 0:
            return
        if self.active_arm != ctx.arm:
            if ctx.marker_shown:
                clear = Marker()
                clear.action = Marker.DELETEALL
                self.pub_markers[ctx.arm].publish(MarkerArray(markers=[clear]))
                ctx.marker_shown = False
            return
        pose = ctx.human_target.pose
        position = np.array([pose.position.x, pose.position.y, pose.position.z])
        quaternion = np.array([pose.orientation.x, pose.orientation.y,
                               pose.orientation.z, pose.orientation.w])
        norm = float(np.linalg.norm(quaternion))
        quaternion = quaternion / norm if norm > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0])
        namespace = f"arbitrator_{ctx.arm}"
        stamp = self.get_clock().now().to_msg()
        r, g, b = self._authority_rgb(0.0)
        markers = self._gripper_markers(
            position, quaternion, id_offset=0,
            rgba=(r, g, b, self.rviz_gripper_alpha),
            frame_id="base_footprint", namespace=namespace, stamp=stamp)
        arrow = Marker()
        arrow.header.frame_id = "base_footprint"
        arrow.header.stamp = stamp
        arrow.ns = namespace
        arrow.id = 20
        arrow.action = Marker.DELETE
        markers.append(arrow)
        self.pub_markers[ctx.arm].publish(MarkerArray(markers=markers))
        ctx.marker_shown = True

    def _run_base_frame_arbitration(self, ctx: ArmContext):
        """Run the full confidence-weighted blending law for a BASE-FRAME
        context (ctx.trajectory_frame == 'base') and publish the result on
        /qp/target_state/<ctx.arm>, plus the haptic guidance geometry and
        diagnostics (per-arm and unqualified topics)."""
        # Seed x_ref from the current EE on the first valid tick for this arm.
        if ctx.x_ref is None:
            ctx.x_ref = ctx.ee_position.copy()
            ctx.x_user = ctx.x_ref.copy()
            ctx.q_ref = (ctx.ee_quaternion.copy()
                        if ctx.ee_quaternion is not None
                        else np.array([0.0, 0.0, 0.0, 1.0]))
            self.get_logger().info(f"[{ctx.arm}] x_ref seeded from the current EE pose.")

        human_active = self._is_human_input_active(ctx)

        # ---- user_twist: the operator's velocity on the current reference ---
        if human_active:
            t = ctx.human_target.twist
            user_lin = np.array([t.linear.x, t.linear.y, t.linear.z])
            user_ang = np.array([t.angular.x, t.angular.y, t.angular.z])
        else:
            user_lin = np.zeros(3)
            user_ang = np.zeros(3)

        # ---- nearest point x_near on the desired path, from x_ref -----------
        rv_ref = self._ref_rotvec(ctx) if ctx.has_orientation else None
        j_star = self._find_nearest_point(ctx, ctx.x_ref, rv_ref)

        ctx.j_log_counter += 1
        if ctx.j_log_counter % 200 == 0:
            self.get_logger().info(
                f"[{ctx.arm}][j* TRACK] j*={j_star}/{ctx.n_active-1} (active), "
                f"x_ref={np.round(ctx.x_ref, 3)}")

        j_target = self._select_command_target_index(
            ctx, j_star, ctx.x_ref, ctx.mu_t)

        # ---- LINEAR channel -------------------------------------------------
        (alpha_lin, ctx.M_Da_lin, C_R_lin, C_H_lin, C_Rs_lin, C_Hs_lin,
         diag_lin) = self._run_channel(
            ctx.x_ref, ctx.mu_t[j_star], ctx.sigma_t[j_star],
            ctx.c_r_lin_min, ctx.c_r_lin_max, ctx.c_r_lin_med,
            self.c_r_sigmoid_gain_lin, self.q_lin,
            ctx.M_Da_lin, self.sigma_floor_m)
        ctx.alpha_lin = alpha_lin
        # Automation = path follower paced by the operator's own speed (paper
        # Eq. 7 analogue). The look-ahead target only feeds the angular spring
        # and the haptic guidance pose, not the linear blend.
        tangent, _ = trajectory_tangent_and_speed(
            ctx.mu_t, j_star, self.dt, self.path_tangent_half_window, ctx.n_active)
        arc = self._cumulative_arc_length(ctx.arm, ctx.mu_t)
        assist_lin = path_following_velocity(
            user_lin, ctx.x_ref, ctx.mu_t[j_star], tangent, self.path_following_params,
            arc_at_nearest=float(arc[j_star]),
            path_length=float(arc[ctx.n_active - 1]))
        v_blend_lin = (1.0 - alpha_lin) * user_lin + alpha_lin * assist_lin

        # ---- ANGULAR channel ------------------------------------------------
        if ctx.has_orientation:
            (alpha_ang, ctx.M_Da_ang, C_R_ang, C_H_ang, C_Rs_ang, C_Hs_ang,
             diag_ang) = self._run_channel(
                rv_ref, ctx.mu_t_ori[j_star], ctx.sigma_t_ori[j_star],
                ctx.c_r_ang_min, ctx.c_r_ang_max, ctx.c_r_ang_med,
                self.c_r_sigmoid_gain_ang, self.q_ang,
                ctx.M_Da_ang, self.sigma_floor_rad)
            ctx.alpha_ang = alpha_ang
            q_target = rotvec_to_quaternion(ctx.mu_t_ori[j_target], ctx.q0_nom)
            assist_ang = self.spring_gain_ang * self._shortest_spatial_rotation_error(
                q_target, ctx.q_ref)
            if not human_active:        # the spring is not paced by the operator
                assist_ang = np.zeros(3)
            v_blend_ang = (1.0 - alpha_ang) * user_ang + alpha_ang * assist_ang
        else:
            ctx.alpha_ang = 0.0
            C_R_ang = 0.0
            C_H_ang = 0.0
            C_Rs_ang = 0.0
            C_Hs_ang = 0.0
            diag_ang = [0.0] * 11
            v_blend_ang = user_ang
            assist_ang = np.zeros(3)

        if self.guidance_mode in _BLENDING_MODES:
            v_ref_lin = v_blend_lin
            v_ref_ang = v_blend_ang
        else:
            v_ref_lin = user_lin
            v_ref_ang = user_ang

        ctx.x_ref = ctx.x_ref + v_ref_lin * self._dt_loop
        ctx.q_ref = self._integrate_quaternion(ctx.q_ref, v_ref_ang, self._dt_loop)
        self._publish_reference(ctx, v_ref_lin, v_ref_ang)
        self._publish_reference_debug(
            ctx, ctx.mu_t[j_star], ctx.sigma_t[j_star], user_lin, v_ref_lin,
            assist_lin, human_active)

        self._publish_guidance_geometry_base(ctx, j_star, j_target)

        # ---- diagnostics: per-arm topics, plus the unqualified topics that
        # mirror the blending arm (at most one, by the gating) -------------
        self._publish_float(self.pub_alpha_lin_per_arm[ctx.arm], ctx.alpha_lin)
        self._publish_float(self.pub_alpha_ang_per_arm[ctx.arm], ctx.alpha_ang)
        self._publish_float(self.pub_j_star_per_arm[ctx.arm], float(j_star))

        self._publish_float(self.pub_alpha_lin, ctx.alpha_lin)
        self._publish_float(self.pub_alpha_ang, ctx.alpha_ang)
        self._publish_float(self.pub_C_R_lin, C_R_lin)
        self._publish_float(self.pub_C_H_lin, C_H_lin)
        self._publish_float(self.pub_C_R_ang, C_R_ang)
        self._publish_float(self.pub_C_H_ang, C_H_ang)
        self._publish_float(self.pub_C_Rs_lin, C_Rs_lin)
        self._publish_float(self.pub_C_Rs_ang, C_Rs_ang)
        self._publish_float(self.pub_C_Hs_lin, C_Hs_lin)
        self._publish_float(self.pub_C_Hs_ang, C_Hs_ang)
        self._publish_float(self.pub_j_star, float(j_star))
        self._publish_float_array(self.pub_conf_debug_lin, diag_lin)
        self._publish_float_array(self.pub_conf_debug_ang, diag_ang)

        # RViz debug markers (throttled per arm).
        ctx.marker_tick += 1
        if ctx.marker_tick % self._marker_decim == 0:
            self._publish_debug_markers(ctx, ctx.mu_t[j_target])

    # ------------------------------------------------------------------
    # OBJECT-FRAME arbitration
    # ------------------------------------------------------------------
    def _run_object_frame_arbitration(self, ctx: ArmContext):
        """Run the confidence-weighted blending law for an OBJECT-FRAME
        context (ctx.trajectory_frame == 'object') and publish the result on
        /qp/target_state/<ctx.arm>. x_ref/q_ref remain BASE-FRAME quantities
        throughout (they are what is published to the QP); every tick:

          1. Validate the live held-object anchor. On failure, degrade to
             alpha=0 pass-through with no stale guidance -- never block,
             never regenerate the trajectory.
          2. Transform the current base-frame reference into the object
             frame.
          3. Compute phase (j*) and confidence there, against the cached
             object-relative tables.
          4. Transform the selected look-ahead target back to base.
          5. Compute the assistance in the base frame: the same path
             follower as the base-frame arm plus the bounded anchor-motion
             feedforward (linear), the look-ahead spring plus the anchor
             angular feedforward (angular).
          6. Blend and integrate exactly like the base-frame path."""
        if ctx.x_ref is None:
            ctx.x_ref = ctx.ee_position.copy()
            ctx.x_user = ctx.x_ref.copy()
            ctx.q_ref = (ctx.ee_quaternion.copy()
                        if ctx.ee_quaternion is not None
                        else np.array([0.0, 0.0, 0.0, 1.0]))
            self.get_logger().info(
                f"[{ctx.arm}] x_ref seeded from the current EE pose (object-frame arbitration).")

        # ---- 1: validate the live anchor -------------------------------------
        if not self._validate_live_anchor(ctx):
            ctx.alpha_lin = 0.0
            ctx.alpha_ang = 0.0
            self._publish_pass_through(ctx)
            self._publish_float(self.pub_alpha_lin_per_arm[ctx.arm], 0.0)
            self._publish_float(self.pub_alpha_ang_per_arm[ctx.arm], 0.0)
            return

        human_active = self._is_human_input_active(ctx)
        if human_active:
            t = ctx.human_target.twist
            user_lin = np.array([t.linear.x, t.linear.y, t.linear.z])
            user_ang = np.array([t.angular.x, t.angular.y, t.angular.z])
        else:
            user_lin = np.zeros(3)
            user_ang = np.zeros(3)

        R_BO = Rotation.from_quat(ctx.object_orientation)
        p_BO = ctx.object_position

        # ---- 2: transform the reference into the object frame ---------------
        x_ref_object = R_BO.inv().apply(ctx.x_ref - p_BO)
        rv_ref_object = None
        if ctx.has_orientation and ctx.q0_object is not None:
            # q_ref_object = inverse(q_base_object_live) * q_ref_base, then its
            # rotation vector relative to q0_object (the ctx.mu_t_ori_object
            # convention, see _install_object_frame_tables).
            q_ref_object = _quat_multiply(_quat_conjugate(ctx.object_orientation), ctx.q_ref)
            q_rel = _quat_multiply(_quat_conjugate(ctx.q0_object), q_ref_object)
            rv_ref_object = _quat_to_rotvec(q_rel)

        # ---- 3: phase + confidence search in the OBJECT frame ---------------
        j_star = self._find_nearest_point(
            ctx, x_ref_object, rv_ref_object,
            mu_t=ctx.mu_t_object, mu_t_ori=ctx.mu_t_ori_object)

        ctx.j_log_counter += 1
        if ctx.j_log_counter % 200 == 0:
            self.get_logger().info(
                f"[{ctx.arm}][j* TRACK][object-frame] j*={j_star}/{ctx.n_active-1} (active), "
                f"x_ref_object={np.round(x_ref_object, 3)}")

        j_target = self._select_command_target_index(
            ctx, j_star, x_ref_object, ctx.mu_t_object)

        # ---- 4: transform the selected target back to base ------------------
        target_object = ctx.mu_t_object[j_target]
        target_base = p_BO + R_BO.apply(target_object)
        near_object = ctx.mu_t_object[j_star]
        near_base = p_BO + R_BO.apply(near_object)

        if ctx.has_orientation and ctx.mu_t_ori_object is not None and ctx.q0_object is not None:
            q_target_object = rotvec_to_quaternion(ctx.mu_t_ori_object[j_target], ctx.q0_object)
            q_target_base = _quat_multiply(ctx.object_orientation, q_target_object)
        else:
            q_target_base = ctx.q_ref

        # ---- 5: assistance computed in the BASE frame ------------------------
        sigma_lin_object = ctx.sigma_t_object[j_star]
        sigma_lin_base = R_BO.as_matrix() @ sigma_lin_object @ R_BO.as_matrix().T

        (alpha_lin, ctx.M_Da_lin, C_R_lin, C_H_lin, C_Rs_lin, C_Hs_lin,
         diag_lin) = self._run_channel(
            x_ref_object, near_object, sigma_lin_object,
            ctx.c_r_lin_min, ctx.c_r_lin_max, ctx.c_r_lin_med,
            self.c_r_sigmoid_gain_lin, self.q_lin,
            ctx.M_Da_lin, self.sigma_floor_m)
        alpha_lin = self._scale_alpha_for_tracking_speed(alpha_lin, ctx, linear=True)
        ctx.alpha_lin = alpha_lin

        # Same path follower as the base-frame arm, on the object-frame
        # tables: a rigid change of frame preserves distances, arc length and
        # angles, so the tangent is simply rotated to base. The bounded
        # velocity of the target point lets the reference keep up with a
        # moving object.
        tangent_object, _ = trajectory_tangent_and_speed(
            ctx.mu_t_object, j_star, self.dt, self.path_tangent_half_window, ctx.n_active)
        arc = self._cumulative_arc_length(ctx.arm, ctx.mu_t_object)
        path_follow_base = path_following_velocity(
            user_lin, ctx.x_ref, near_base, R_BO.apply(tangent_object),
            self.path_following_params,
            arc_at_nearest=float(arc[j_star]),
            path_length=float(arc[ctx.n_active - 1]))
        anchor_feedforward_linear = self._object_feedforward_linear(ctx, target_base, p_BO)
        assist_lin = path_follow_base + anchor_feedforward_linear
        if not human_active:            # the feedforward is not paced by the operator
            assist_lin = np.zeros(3)
        v_blend_lin = (1.0 - alpha_lin) * user_lin + alpha_lin * assist_lin

        if ctx.has_orientation and rv_ref_object is not None and ctx.mu_t_ori_object is not None:
            sigma_ang_object = ctx.sigma_t_ori_object[j_star]
            sigma_ang_base = R_BO.as_matrix() @ sigma_ang_object @ R_BO.as_matrix().T
            (alpha_ang, ctx.M_Da_ang, C_R_ang, C_H_ang, C_Rs_ang, C_Hs_ang,
             diag_ang) = self._run_channel(
                rv_ref_object, ctx.mu_t_ori_object[j_star], sigma_ang_object,
                ctx.c_r_ang_min, ctx.c_r_ang_max, ctx.c_r_ang_med,
                self.c_r_sigmoid_gain_ang, self.q_ang,
                ctx.M_Da_ang, self.sigma_floor_rad)
            alpha_ang = self._scale_alpha_for_tracking_speed(alpha_ang, ctx, linear=False)
            ctx.alpha_ang = alpha_ang

            # Correct orientation along the shortest SO(3) path in the BASE
            # frame. Subtracting object-frame rotation vectors can cross their
            # +/-pi branch and request a full wrist roll.
            relative_omega_base = (
                self.spring_gain_ang
                * self._shortest_spatial_rotation_error(q_target_base, ctx.q_ref))
            anchor_feedforward_angular = self._object_feedforward_angular(ctx)
            assist_ang = relative_omega_base + anchor_feedforward_angular
            if not human_active:        # the spring is not paced by the operator
                assist_ang = np.zeros(3)
            v_blend_ang = (1.0 - alpha_ang) * user_ang + alpha_ang * assist_ang
        else:
            ctx.alpha_ang = 0.0
            C_R_ang = C_H_ang = C_Rs_ang = C_Hs_ang = 0.0
            diag_ang = [0.0] * 11
            sigma_ang_base = None
            v_blend_ang = user_ang
            assist_ang = np.zeros(3)

        if self.guidance_mode in _BLENDING_MODES:
            v_ref_lin = v_blend_lin
            v_ref_ang = v_blend_ang
        else:
            v_ref_lin = user_lin
            v_ref_ang = user_ang

        # ---- 6: blend and integrate in the BASE frame ------------------------
        ctx.x_ref = ctx.x_ref + v_ref_lin * self._dt_loop
        ctx.q_ref = self._integrate_quaternion(ctx.q_ref, v_ref_ang, self._dt_loop)
        self._publish_reference(ctx, v_ref_lin, v_ref_ang)
        self._publish_reference_debug(
            ctx, near_base, sigma_lin_base, user_lin, v_ref_lin, assist_lin,
            human_active)

        # ---- Guidance target / covariance / RViz, published in base_footprint.
        # As for the base-frame arm, the impedance covariance is the one of the
        # look-ahead sample j_target; the position covariance is rotated into
        # base, the rotation-vector covariance is used as it is (it is
        # expressed in the frame of its reference orientation for both arms).
        R_mat = R_BO.as_matrix()
        sigma_lin_target_base = R_mat @ ctx.sigma_t_object[j_target] @ R_mat.T
        sigma_ang_target = (ctx.sigma_t_ori_object[j_target]
                            if sigma_ang_base is not None else None)
        self._publish_guidance_geometry_object(
            ctx, j_star, j_target, R_BO, p_BO, target_base, q_target_base,
            sigma_lin_target_base, sigma_ang_target)

        self._publish_float(self.pub_alpha_lin_per_arm[ctx.arm], ctx.alpha_lin)
        self._publish_float(self.pub_alpha_ang_per_arm[ctx.arm], ctx.alpha_ang)
        self._publish_float(self.pub_j_star_per_arm[ctx.arm], float(j_star))

        self._publish_float(self.pub_alpha_lin, ctx.alpha_lin)
        self._publish_float(self.pub_alpha_ang, ctx.alpha_ang)
        self._publish_float(self.pub_C_R_lin, C_R_lin)
        self._publish_float(self.pub_C_H_lin, C_H_lin)
        self._publish_float(self.pub_C_R_ang, C_R_ang)
        self._publish_float(self.pub_C_H_ang, C_H_ang)
        self._publish_float(self.pub_C_Rs_lin, C_Rs_lin)
        self._publish_float(self.pub_C_Rs_ang, C_Rs_ang)
        self._publish_float(self.pub_C_Hs_lin, C_Hs_lin)
        self._publish_float(self.pub_C_Hs_ang, C_Hs_ang)
        self._publish_float(self.pub_j_star, float(j_star))
        self._publish_float_array(self.pub_conf_debug_lin, diag_lin)
        self._publish_float_array(self.pub_conf_debug_ang, diag_ang)

        # RViz debug markers, with the target already in base_footprint.
        ctx.marker_tick += 1
        if ctx.marker_tick % self._marker_decim == 0:
            self._publish_debug_markers(ctx, target_base)

    def _object_feedforward_linear(self, ctx: ArmContext, target_base: np.ndarray,
                                   p_BO: np.ndarray) -> np.ndarray:
        """Bounded object-anchor linear feedforward:
            v_target = v_object + omega_object x offset
        where offset is the vector from the object's tracked origin to the
        selected base-frame target. Returns zero if
        object_feedforward_enabled is false or the object's twist estimate
        is stale (a stale twist must not inject a stale feedforward)."""
        if not self.object_feedforward_enabled:
            return np.zeros(3)
        if ctx.object_twist_stamp is None:
            return np.zeros(3)
        age = (self.get_clock().now() - ctx.object_twist_stamp).nanoseconds * 1e-9
        if age > self.object_twist_timeout_s:
            return np.zeros(3)
        offset_base = target_base - p_BO
        feedforward = ctx.object_linear_velocity + np.cross(
            ctx.object_angular_velocity, offset_base)
        speed = float(np.linalg.norm(feedforward))
        if speed > self.max_object_feedforward_linear_mps and speed > 1e-9:
            feedforward = feedforward * (self.max_object_feedforward_linear_mps / speed)
        return feedforward

    def _object_feedforward_angular(self, ctx: ArmContext) -> np.ndarray:
        """Bounded object-anchor angular feedforward:
        the object's own tracked angular velocity, clipped. Same staleness
        guard as the linear feedforward."""
        if not self.object_feedforward_enabled:
            return np.zeros(3)
        if ctx.object_twist_stamp is None:
            return np.zeros(3)
        age = (self.get_clock().now() - ctx.object_twist_stamp).nanoseconds * 1e-9
        if age > self.object_twist_timeout_s:
            return np.zeros(3)
        omega = ctx.object_angular_velocity.copy()
        speed = float(np.linalg.norm(omega))
        if speed > self.max_object_feedforward_angular_radps and speed > 1e-9:
            omega = omega * (self.max_object_feedforward_angular_radps / speed)
        return omega

    def _scale_alpha_for_tracking_speed(self, alpha: float, ctx: ArmContext,
                                        linear: bool) -> float:
        """Smoothly reduce authority as the tracked object's speed approaches
        (and exceeds) the configured trackable-speed limit, rather than
        gating outright like the validity/staleness checks in
        _validate_live_anchor. Scales linearly to zero at 2x the limit;
        unaffected (scale=1) at or below the limit."""
        speed = (float(np.linalg.norm(ctx.object_linear_velocity)) if linear
                else float(np.linalg.norm(ctx.object_angular_velocity)))
        limit = (self.max_trackable_object_linear_speed_mps if linear
                else self.max_trackable_object_angular_speed_radps)
        if limit <= 1e-9 or speed <= limit:
            return alpha
        scale = max(0.0, 1.0 - (speed - limit) / limit)
        return alpha * scale

    # Gripper cuboid offsets/sizes matching target_manager's visualization.
    _GRIPPER_PARTS = (
        ((-0.05, 0.0, 0.0), (0.04, 0.09, 0.04)),
        ((-0.003, 0.04, 0.0), (0.06, 0.01, 0.02)),
        ((-0.003, -0.04, 0.0), (0.06, 0.01, 0.02)),
    )

    @staticmethod
    def _authority_rgb(alpha: float):
        """Traffic-light colour of the authority weight: green (alpha = 0, full
        teleoperation) -> yellow (0.5) -> red (alpha = 1, full autonomy).
        Interpolating green->red directly in RGB passes through a muddy olive;
        going through yellow keeps every intermediate value legible."""
        a = min(1.0, max(0.0, float(alpha)))
        return (min(1.0, 2.0 * a), min(1.0, 2.0 * (1.0 - a)), 0.0)

    def _publish_debug_markers(self, ctx: ArmContext, x_target):
        """Publish RViz markers for ctx's arbitration state:
          * Gripper at x_ref (the reference the QP tracks), the only marker
            that follows x_ref, coloured by the authority weight: green =
            alpha 0 (teleoperation), red = alpha 1 (full autonomy). The weight
            shown is the larger of the linear and angular alphas. When the
            reference is NOT blended (guidance_mode 'haptic_only') it stays
            green: the authority is then computed but does not move the robot.
          * Cyan arrow from x_ref to x_target (the look-ahead guidance target
            that the haptic renderer pulls toward).
        Published on /rviz/arbitrator_<arm>."""
        stamp = self.get_clock().now().to_msg()
        frame_id = "base_footprint"
        namespace = f"arbitrator_{ctx.arm}"
        markers = []

        q_ref = np.asarray(ctx.q_ref, dtype=float)
        q_ref /= max(float(np.linalg.norm(q_ref)), 1e-12)
        authority = (max(ctx.alpha_lin, ctx.alpha_ang)
                     if self.guidance_mode in _BLENDING_MODES else 0.0)
        r, g, b = self._authority_rgb(authority)
        markers += self._gripper_markers(
            ctx.x_ref, q_ref, id_offset=0,
            rgba=(r, g, b, self.rviz_gripper_alpha),
            frame_id=frame_id, namespace=namespace, stamp=stamp)

        arrow = Marker()
        arrow.header.frame_id = frame_id
        arrow.header.stamp = stamp
        arrow.ns = namespace
        arrow.id = 20
        arrow.type = Marker.ARROW
        arrow.action = Marker.ADD if self.rviz_guidance_arrow else Marker.DELETE
        arrow.pose.orientation.w = 1.0
        arrow.points = [
            Point(x=float(ctx.x_ref[0]), y=float(ctx.x_ref[1]), z=float(ctx.x_ref[2])),
            Point(x=float(x_target[0]), y=float(x_target[1]), z=float(x_target[2])),
        ]
        arrow.scale.x = 0.008
        arrow.scale.y = 0.02
        arrow.scale.z = 0.03
        arrow.color = ColorRGBA(r=0.0, g=0.9, b=1.0, a=self.rviz_arrow_alpha)
        markers.append(arrow)

        self.pub_markers[ctx.arm].publish(MarkerArray(markers=markers))
        ctx.marker_shown = True

    def _gripper_markers(self, position, quaternion_xyzw, id_offset, rgba,
                         frame_id, namespace, stamp):
        """Build three CUBE markers forming a gripper shape at the given pose."""
        q = quaternion_xyzw
        q_vec, q_w = q[:3], q[3]
        markers = []
        for i, (offset_values, size) in enumerate(self._GRIPPER_PARTS):
            offset = np.asarray(offset_values, dtype=float)
            rotated = (
                offset
                + 2.0 * q_w * np.cross(q_vec, offset)
                + 2.0 * np.cross(q_vec, np.cross(q_vec, offset))
            )
            pos = np.asarray(position, dtype=float) + rotated
            m = Marker()
            m.header.frame_id = frame_id
            m.header.stamp = stamp
            m.ns = namespace
            m.id = id_offset + i
            m.type = Marker.CUBE
            m.action = Marker.ADD
            m.pose.position.x = float(pos[0])
            m.pose.position.y = float(pos[1])
            m.pose.position.z = float(pos[2])
            m.pose.orientation.x = float(q[0])
            m.pose.orientation.y = float(q[1])
            m.pose.orientation.z = float(q[2])
            m.pose.orientation.w = float(q[3])
            m.scale.x = float(size[0])
            m.scale.y = float(size[1])
            m.scale.z = float(size[2])
            m.color = ColorRGBA(r=float(rgba[0]), g=float(rgba[1]),
                                b=float(rgba[2]), a=float(rgba[3]))
            markers.append(m)
        return markers

    def _publish_reference(self, ctx: ArmContext, v_lin, v_ang):
        msg = QpTarget()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_footprint"
        msg.pose.position.x = float(ctx.x_ref[0])
        msg.pose.position.y = float(ctx.x_ref[1])
        msg.pose.position.z = float(ctx.x_ref[2])
        msg.pose.orientation.x = float(ctx.q_ref[0])
        msg.pose.orientation.y = float(ctx.q_ref[1])
        msg.pose.orientation.z = float(ctx.q_ref[2])
        msg.pose.orientation.w = float(ctx.q_ref[3])
        msg.twist.linear.x = float(v_lin[0])
        msg.twist.linear.y = float(v_lin[1])
        msg.twist.linear.z = float(v_lin[2])
        msg.twist.angular.x = float(v_ang[0])
        msg.twist.angular.y = float(v_ang[1])
        msg.twist.angular.z = float(v_ang[2])
        msg.duration = ctx.gen_tau
        self.pub_blended[ctx.arm].publish(msg)

    def _publish_reference_debug(self, ctx: ArmContext, x_near, sigma_near, v_user,
                                 v_blend, v_assist, human_active: bool):
        """Publish the blended-vs-plain-teleoperation comparison for the live
        plotter (layout in reference_debug_layout.py). Call AFTER x_ref has
        been advanced for this tick; advances the shadow reference x_user with
        the operator's twist alone."""
        if ctx.x_user is None:      # x_ref has already advanced by v_blend this tick
            ctx.x_user = ctx.x_ref - np.asarray(v_blend, dtype=float) * self._dt_loop
        ctx.x_user = ctx.x_user + np.asarray(v_user, dtype=float) * self._dt_loop
        self._publish_float_array(
            self.pub_reference_debug[ctx.arm],
            reference_debug_layout.pack(
                x_ref=ctx.x_ref, x_user=ctx.x_user, x_near=x_near,
                sigma_near=np.sqrt(np.clip(np.diag(sigma_near), 0.0, None)),
                v_user=v_user, v_blend=v_blend, v_assist=v_assist,
                human_active=float(bool(human_active))))

    @staticmethod
    def _publish_float(publisher, value: float):
        msg = Float64()
        msg.data = float(value)
        publisher.publish(msg)

    @staticmethod
    def _publish_float_array(publisher, values):
        msg = Float64MultiArray()
        msg.data = [float(v) for v in values]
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
