#!/usr/bin/env python3

"""
arbitrator_node.py

ROS 2 node implementing the shared-autonomy arbitration (adaptive authority
allocation) for the TRIAGo teleoperation stack.

--------------------------------------------------------------------------
SINGLE-ARBITRATOR, DUAL-ARM-CONTEXT ARCHITECTURE
--------------------------------------------------------------------------
This node owns BOTH the left and right final QP command outputs. It
maintains independent state and ProDMP data for each arm in an ArmContext
(see below), but the confidence-weighted shared-autonomy blending law runs
for AT MOST ONE arm per tick, selected by two independent signals:

  * task_assistance_arm  (owned by triago_teleop_arms/handover_task_
    coordinator.py, received on assistance_arm_topic, default
    '/handover/assistance_arm'): which arm the CURRENT TASK PHASE allows to
    receive assistance -- right, left, or none. This is the task-lifecycle
    source of truth (e.g. right during pick approach, left only after the
    right arm's LIFT has completed and the held-object tracker is valid).
  * active_arm (teleoperation input strategy, active_arm_topic, default
    '/teleop/active_arm'): which arm the OPERATOR is currently controlling.

Blending for arm X only runs when task_assistance_arm == active_arm == X.
Every other combination (including "the operator switched to the
task-selected arm before the skill is ready", or "the task has not yet
selected this arm") degrades to PASS-THROUGH: the operator's teleop target
is republished on /qp/target_state/<arm> unchanged. This is a hard safety
property: never leave an arm silent, and never blend without BOTH signals
agreeing.

Per tick, at rate_hz, for the currently blending arm ONLY:

  1. user_twist -- the operator, through the teleoperation device, imposes a
     desired pose ON TOP OF the current reference; target_manager (running in
     teleop.mode='shared' with reanchor) re-anchors that integration on the
     command this node publishes, so the twist it publishes on
     /teleop/target_state/<arm> IS the operator's velocity evaluated on the
     CURRENT reference. We read it directly as user_twist.

  2. x_near -- from x_ref we find the nearest pose on the desired path (the
     mean of the learned ProDMP trajectory distribution, generalized to the
     live start/goal, see the generalization dependency below).

  3. assistive_twist -- a spring toward a look-ahead sample on the desired
     path. In the terminal grasp basin that command sample is latched to the
     exact final ProDMP position/orientation, while the diagnostic nearest
     phase may remain bidirectional. Angular error uses the shortest
     quaternion path on SO(3), never principal-rotation-vector subtraction.

  4. alpha -- the arbitration weight, computed from the robot confidence
     C_R = -log(trace(Sigma_j*)) and the human confidence
     C_H = exp(-M_Da/q) evaluated at the SAME nearest point j* and with the
     Mahalanobis distance of x_ref relative to N(mu_t[j*], Sigma_t[j*]).
     BOTH confidences read the EIGENVALUE-FLOORED covariance (sigma_floor_m
     / sigma_floor_rad): C_H via _regularize_covariance, C_R via
     _floored_trace. Without that, the two terms describe different
     covariances at the same point, and C_R diverges outright at the start,
     where every demonstration coincides and trace(Sigma) is exactly 0.
     Structurally as in the paper, with two deliberate departures:
         C_Rs   = scale(C_R) in [-gain, +gain]   (gain = c_r_sigmoid_gain_*,
                  default 10 to match the paper's [-10, 10])
         C_Hs   = 0.5 * (1 - C_H)          (0 when on-path, 0.5 when off-path)
         alpha  = min(0.5 * sigmoid(C_Rs) + C_Hs, alpha_max)

     Departure 1 -- scale() is MEDIAN-CENTRED (_scale_C_R_median), not
     centred on the geometric midpoint of [C_R_min, C_R_max] as a plain
     linear map would be. C_R is right-skewed along a trajectory, so a
     midpoint centre puts the sigmoid's 50% point at a tighter tube width
     than most of the path ever reaches, pinning the robot term near 0.
     Departure 2 -- alpha_max caps robot authority so the operator always
     retains (1 - alpha_max); the paper has no such cap.

  5. Blend and integrate:
         v_blend = (1 - alpha) * user_twist + alpha * assistive_twist
         x_ref  += v_blend * dt
     The QP receives x_ref + v_blend.

Two parallel channels run this law independently: a LINEAR (position/Cartesian
velocity, meters) channel and an ANGULAR (orientation/rotation-vector,
radians) channel. They share ONE nearest-point search (combined position +
orientation metric) so both index the same phase-aligned point of the learned
distribution, then compute their own confidences / alpha / spring / blend.
If the model has no orientation data, the angular channel degrades to a pure
pass-through of the operator's angular command (alpha_ang = 0).

Confidence-tuning, spring, nearest-point-search and covariance-mapping
PARAMETERS are shared across both arm contexts (see arbitrator_params.yaml);
only the LEARNED MODEL, the live generalized trajectory tables, and the
runtime arbitration state (x_ref, j_prev, M_Da, alpha, calibrated C_R
bounds) are per-arm. Per-arm tuning blocks may be added later if the two
learned skills demonstrably need different confidence/spring tuning -- do
not add this speculatively.

--------------------------------------------------------------------------
GUIDANCE MODE (parameter 'guidance_mode', set from the launch file)
--------------------------------------------------------------------------
Three ways to run the architecture:
  * 'blending_only'       : the QP follows the BLENDED reference (x_ref
        integrates v_blend). No haptic feedback to the operator. THIS IS THE
        MODE THIS REFACTOR TARGETS AND VALIDATES.
  * 'haptic_only'         : x_ref integrates the operator's twist ONLY (pure
        teleoperation reference), the QP follows that. The arbitrator would be
        used only to render feedback to the operator. (Haptic feedback layer
        is intentionally NOT wired up yet in this refactor.)
  * 'haptic_and_blending' : the QP follows the blended reference AND the
        operator feels the guidance. (Haptic feedback layer to be added.)

Only 'blending_only' and 'haptic_and_blending' forward the blend to the QP.
Applied identically to both arm contexts (shared parameter).

--------------------------------------------------------------------------
GENERALIZATION DEPENDENCY: HYBRID-FRAME PER ARM ("Option A"), UNIFIED
INTERFACE (triago-unified-prodmp-generalization-migration-handoff)
--------------------------------------------------------------------------
Both arms' reference generators publish the SAME typed message,
triago_shared_autonomy_msgs/ProDMPGeneralization, on
/prodmp/generalization/<arm> (one subscription type, one validated callback
per arm: _generalization_callback). The message's trajectory_frame field
(TRAJECTORY_FRAME_BASE / TRAJECTORY_FRAME_OBJECT) tells this node which
ArmContext representation to build/install -- the ROS INTERFACE is uniform;
only the internal STORAGE/EVALUATION representation differs per arm, per the
"Option A hybrid-frame shared autonomy" implementation brief:

  * RIGHT ("base"): unchanged behavior. The desired path (mu_t / Sigma_t) is
    the trajectory GENERALIZED to the live start and the actual goal, and is
    rebuilt EVERY TIME a new generation_id arrives on
    /prodmp/generalization/right (see _generalization_callback ->
    _reconstruct_generalized_tables -> _install_base_frame_tables). Every
    such rebuild is a FRESH ProDMP generalization call.
  * LEFT ("object"): the left ProDMP is generalized EXACTLY ONCE per skill
    activation (one generation_id), against the held-object pose observed at
    that moment (carried in the SAME message's anchor_pose/anchor_id/
    candidate_id fields, only populated when trajectory_frame ==
    TRAJECTORY_FRAME_OBJECT). This node reconstructs that ONE base-frame
    trajectory with the SAME shared helper as the right arm
    (_reconstruct_generalized_tables), then rigidly rotates it into the
    held-object frame and caches it there
    (_install_object_frame_tables -> mu_t_object / sigma_t_object /
    mu_t_ori_object / sigma_t_ori_object). Ordinary held-object motion
    afterward NEVER triggers another ProDMP generalization or
    trajectory-table rebuild -- the arbitrator instead transforms its
    CURRENT reference into the object frame every tick, searches
    j*/confidence there, and transforms the selected target back into
    base_footprint for blending and QP publication (see
    _run_object_frame_arbitration). This is the central point of Option A:
    normal object motion is O(1) per tick (a few 3x3 rotations), never
    O(trajectory length) (a full generalized_trajectory_distribution call).

Deduplication/staleness is keyed on (arm, generation_id, header.stamp)
rather than a floating-point comparison over start/goal (see
ArmContext.last_generation_id/last_generation_stamp_ns and
_generalization_callback's duplicate-ignore / conflict-reject rules).
generation_id itself is restart-safe: each generator process draws a random
32-bit session prefix at startup and composites it with a 32-bit per-process
counter (see prodmp_reference_generator.py's _next_generation_id), so a
restarted generator's first fresh generalization is never mistaken for a
conflicting redelivery of a pre-restart identity.

msg.trajectory_frame is a uint8 and is validated STRICTLY against the two
declared message constants (TRAJECTORY_FRAME_BASE / TRAJECTORY_FRAME_OBJECT)
BEFORE any other frame-related decision: any other numeric value (a
malformed publisher, an interface-version mismatch, or a future enum
extension this node doesn't know about) is rejected outright (logged as an
error) rather than silently falling back to 'base' -- this rejection happens
before reconstruction and before any state mutation, including the dedup
fields above. Only once the value is one of the two known constants does
self.expected_trajectory_frame_by_arm (see below) get consulted.

A generalization update for one arm NEVER touches the other arm's context,
in either representation. This unified interface REPLACES the earlier
asymmetric contracts: the untyped Float64MultiArray broadcast (used only by
the right/base arm) and the left-only typed
triago_cbf_msgs/ObjectRelativeProDMPInit message on a separate topic
(/prodmp/object_relative_init/left) -- both removed from the active control
graph. self.expected_trajectory_frame_by_arm (from
right_trajectory_frame/left_trajectory_frame YAML parameters) is the
DEPLOYMENT-level expectation of which frame each arm should use; a
VALID (enum-wise) generalization message whose trajectory_frame does not
match is likewise rejected (logged as an error, not installed) rather than
silently reinterpreted.

Confidence calibration/diagnostics (_calibrate_cr_bounds/
_report_confidence_range) resolve their covariance arrays via
_confidence_covariances(ctx), which selects sigma_t/sigma_t_ori for a
"base" context or sigma_t_object/sigma_t_ori_object for an "object"
context -- never assume ctx.sigma_t is populated, since
_install_object_frame_tables explicitly clears it to None.

--------------------------------------------------------------------------
HAPTIC GUIDANCE PUBLISHERS (consumed by haption_force_manager), PER ARM
--------------------------------------------------------------------------
This node also publishes the explicit-guidance contract that
haption_force_manager's ClutchSharedAutonomyStrategy subscribes to for its
optional W_guide term (F axis), for EACH arm context. This is NOT a second
policy: it publishes the SAME j_target look-ahead point, mu_t[j_target] /
assist_lin / assist_ang, that this node already computes for its own
blending above -- the haptic renderer and the blending logic are driven
from one source of truth.

  * /arbitrator/guidance_target/<arm>            (QpTarget)
  * /arbitrator/<arm>/guidance_stiffness_scale_lin  (Vector3, per-axis, [0,1])
  * /arbitrator/<arm>/guidance_stiffness_scale_ang  (Vector3, per-axis, [0,1])
        Per-axis covariance-derived stiffness scale at j_target:
            scale_i = clamp(sigma_ref^2 / (sigma_ref^2 + variance_i), 0, 1)
        (sigma_ref set by guidance_stiffness_sigma_ref_m/_rad parameters).
        Small variance (demos agreed) -> scale near 1 (firm guidance);
        large variance (demos varied) -> scale near 0 (compliant).
  * /arbitrator/<arm>/alpha_lin, /arbitrator/<arm>/alpha_ang  (Float64)
  * /arbitrator/<arm>/j_star                                  (Float64)
        Per-arm diagnostics (single-arbitrator refactor, Section 6.7/10.6):
        each arm's phase/authority is published on its OWN topic so a
        consumer never has to guess which arm a legacy global value came
        from.

Legacy UNQUALIFIED topics (/arbitrator/alpha_lin, /arbitrator/alpha_ang,
/arbitrator/j_star, /arbitrator/C_R_lin, etc.) are retained for backward
compatibility with existing live_plotter_*.py tooling: they mirror whichever
arm is CURRENTLY BLENDING this tick (there is always at most one, by the
task_assistance_arm/active_arm gating above), so they remain well-defined
without needing to merge two arms' values. New dual-arm-aware tooling must
use the per-arm topics instead.

Startup / invalid-state behaviour (per arm context, enforced by
_run_arbitration_for_arm's early-returns, which occur BEFORE
_publish_guidance_target is called):
  * Before that arm's trajectory tables are ready: nothing is published for
    that arm's guidance contract (pass-through still runs on the QP topic).
  * When this arm is not the effective assisted arm (task/active mismatch):
    nothing is published (no stale nonzero guidance for an inactive arm).
  * During grasp autonomy on this arm: nothing is published (the guidance
    topic goes stale; haption_force_manager already treats stale guidance
    input safely by degrading to sync-only feedback).
  * When no orientation model is loaded: the angular assist is explicitly
    zero and the angular stiffness scale is explicitly zero (not simply
    "whatever was last published"), so a haptic renderer with
    enable_torque=true still receives a well-defined (zero) angular signal.

--------------------------------------------------------------------------
TOPIC WIRING
--------------------------------------------------------------------------
  * ee_state_topic       (/qp_debug/ee_real, QpState)  -- ONE subscription,
        shared by both contexts; updates ctx.ee_position/ee_quaternion for
        BOTH arms from the corresponding message fields every callback.
  * human_target_topic   (/teleop/target_state/<arm>, QpTarget) -- one
        subscription PER ARM, routed to that arm's context.
  * generalization_topic (/prodmp/generalization/<arm>,
        triago_shared_autonomy_msgs/ProDMPGeneralization, TRANSIENT_LOCAL)
        -- ONE subscription type/callback per arm, for EVERY arm regardless
        of trajectory_frame (see _generalization_callback). For a
        BASE-FRAME arm (trajectory_frame == 'base'), every new generation_id
        rebuilds that context's base-frame trajectory tables. For an
        OBJECT-FRAME arm (trajectory_frame == 'object'), the (typically
        single) generation_id per skill activation builds/caches that
        context's object-relative trajectory tables EXACTLY ONCE; ordinary
        held-object motion afterward does NOT republish a new generation_id.
  * held_object_pose/twist/valid/id/owner_topic (/handover/held_object_*)
        -- subscribed once, update EVERY object-frame context's live anchor
        cache fields every tick (O(1); never rebuild a trajectory table).
  * left_skill_ready_topic (/handover/left_skill_ready, HandoverSkillReady,
        TRANSIENT_LOCAL) -- published once an object-frame context's tables
        are built/invalidated, so handover_task_coordinator can gate
        assistance_arm on actual readiness instead of assuming it.
  * blended_target_topic (/qp/target_state/<arm>, QpTarget) -- one publisher
        per arm; this node is the SOLE publisher on both topics while
        teleop.mode='shared' is active, for BOTH arms, at all times.
  * assistance_arm_topic (/handover/assistance_arm, String, TRANSIENT_LOCAL)
        -- the task-lifecycle assistance selector (see module docstring).
  * active_arm_topic     (/teleop/active_arm, String) -- the device-independent
        runtime gate (see module docstring). Kept as a single subscription;
        NOT the task-phase source of truth.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, HistoryPolicy
from rclpy.time import Time
from scipy.spatial.transform import Rotation

from geometry_msgs.msg import Point, Vector3
from std_msgs.msg import Bool, ColorRGBA, Float64, Float64MultiArray, String
from geometry_msgs.msg import PoseStamped, TwistStamped
from triago_qp_msgs.msg import QpState, QpTarget
from triago_cbf_msgs.msg import GraspStateUpdate, HandoverSkillReady
from triago_shared_autonomy_msgs.msg import ProDMPGeneralization
from visualization_msgs.msg import Marker, MarkerArray

from prodmp_processing.prodmp_core import ProDMP, ProDMPConfig, required_settle_time
from prodmp_processing.prodmp_extractor import (
    _quat_conjugate, _quat_multiply, _quat_to_rotvec,
    rotvec_to_quaternion)

from shared_autonomy_arbitrator.policy_field import (
    compute_tunnel_field, normal_error, trajectory_tangent_and_speed)


# Valid values for the guidance_mode parameter (see module docstring).
_BLENDING_MODES = ('blending_only', 'haptic_and_blending')
_ALL_MODES = ('haptic_only',) + _BLENDING_MODES

_VALID_ASSISTANCE_VALUES = ('right', 'left', 'none')


@dataclass
class _ReconstructedTables:
    """Temporary result of reconstructing a ProDMP generalization in the
    BASE frame (triago-unified-prodmp-generalization-migration-handoff,
    Section 6.3). Returned by _reconstruct_generalized_tables; consumed by
    EITHER _install_base_frame_tables (used as-is) or
    _install_object_frame_tables (rotated into the held-object frame before
    being cached on the ArmContext). Never stored directly on an ArmContext
    itself -- it is intentionally ephemeral, so a bug can't accidentally let
    a base-frame reconstruction leak into a context expecting object-frame
    tables, or vice versa."""

    mu_pos: np.ndarray
    sigma_pos: np.ndarray
    mu_ori: Optional[np.ndarray]
    sigma_ori: Optional[np.ndarray]
    start_position: np.ndarray
    goal_position: np.ndarray
    goal_orientation_rotvec: np.ndarray
    tau: float
    has_orientation: bool
    # Settle-tail-excluded bound, computed ONCE in _reconstruct_generalized_tables from the
    # integrated path before its final sample is pinned to the goal. Both
    # installers copy it rather than recomputing: they used to derive it
    # independently from mu_pos and from its rigid-transformed object-frame
    # counterpart, which are mathematically identical (rotation and
    # translation preserve segment lengths) but were never cross-checked.
    n_active: int


@dataclass
class ArmContext:
    """All per-arm state for the single-arbitrator dual-arm refactor.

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

    # --- Trajectory-frame mode (Option A hybrid-frame brief, Section 2) --
    # "base": this context's trajectory tables (mu_t/sigma_t/...) are
    #         expressed in base_footprint, rebuilt on every generalization
    #         broadcast on /prodmp/generalization/<arm> -- the right arm's
    #         unchanged behavior.
    # "object": this context's trajectory tables are expressed relative to
    #         a held object's frame, built ONCE per skill activation from a
    #         ProDMPGeneralization message (trajectory_frame ==
    #         TRAJECTORY_FRAME_OBJECT) and cached; ordinary held-object
    #         motion updates ONLY the live anchor pose fields below, never
    #         mu_t_object/sigma_t_object themselves -- the left arm under
    #         Option A.
    trajectory_frame: str = "base"

    # --- Generalized trajectory, BASE FRAME (rebuilt on this arm's
    # /prodmp/generalization/<arm> broadcast; trajectory_frame == "base"
    # only -- right arm) -------------------------------------------------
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

    # --- Unified ProDMP generalization dedup/staleness identity (triago-
    # unified-prodmp-generalization-migration-handoff, Section 6.6). Keyed
    # on (arm, generation_id, header stamp) instead of a floating-point
    # allclose comparison over start/goal: a redelivery of the SAME
    # generation_id (e.g. a restarted arbitrator re-receiving the
    # TRANSIENT_LOCAL latch) is ignored; the SAME generation_id arriving
    # again with DIFFERENT content is a conflict (logged as an error, never
    # silently accepted). Shared identity fields for EITHER trajectory_frame
    # representation. ------------------------------------------------------
    last_generation_id: Optional[int] = None
    last_generation_stamp_ns: Optional[int] = None
    last_skill_name: str = ""

    # --- Generalized trajectory, OBJECT FRAME (built ONCE per activation
    # from a ProDMPGeneralization message with trajectory_frame ==
    # TRAJECTORY_FRAME_OBJECT; trajectory_frame == "object" only -- left arm
    # under Option A). Never rebuilt in response to held-object pose/twist
    # updates -- see _generalization_callback/_install_object_frame_tables
    # vs. _held_object_pose_callback below. ------------------------------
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

    # --- Live held-object tracking state (trajectory_frame == "object"
    # only; updated by the held_object_pose/twist/valid/id/owner
    # subscriptions EVERY tick -- see Section 5.1/11 of the brief. These
    # updates are O(1) cache writes; they never trigger a trajectory
    # rebuild.) ------------------------------------------------------------
    object_position: Optional[np.ndarray] = None
    object_orientation: Optional[np.ndarray] = None
    object_linear_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    object_angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    object_pose_stamp: Optional[Time] = None
    object_twist_stamp: Optional[Time] = None
    object_valid: bool = False
    object_owner: str = ""
    # Previous tick's live object pose, used only for the large-jump/
    # excessive-speed safety checks in _validate_live_anchor (Section 11);
    # never used for any trajectory or arbitration math.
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
    # commanded look-ahead at the exact final ProDMP sample.  The geometric
    # nearest phase may still move backward (when phase_forward_only=false),
    # but small final alignment corrections must not replay earlier position
    # and wrist-orientation samples.  Reset at skill lifecycle boundaries.
    terminal_target_locked: bool = False
    M_Da_lin: float = 0.0
    M_Da_ang: float = 0.0
    alpha_lin: float = 0.0
    alpha_ang: float = 0.0

    # --- Haptic trajectory-flow policy-field phase state (TRIAGo Trajectory-
    # Flow Policy-Field Guidance handoff, Section 5/6.2). Deliberately a
    # SEPARATE phase from j_prev: j_prev tracks x_ref (which integrates
    # v_blend under blending_only/haptic_and_blending, or the raw operator
    # twist under haptic_only), so reusing it for the haptic policy would
    # make the EXPLICIT haptic field depend on whether upstream reference
    # blending (B) is enabled -- violating the handoff's required
    # independence of the policy field from blending. policy_j_prev is
    # driven EXCLUSIVELY by the raw operator target
    # (ctx.human_target.pose.position) and the learned trajectory -- see
    # _find_policy_nearest_point. Reset alongside j_prev at every site that
    # invalidates/rebuilds this context's trajectory tables or restarts its
    # skill (see _install_base_frame_tables, _install_object_frame_tables,
    # _invalidate_object_relative_skill, and the grasp-release reseed in
    # _grasp_state_callback) -- NOT merely because one timer tick happened
    # to be pass-through.
    policy_j_prev: Optional[int] = None
    # Last-published policy field, in base_footprint, for diagnostics/tests.
    # Not consumed by any arbitration math -- purely a cache of what was
    # last sent on /arbitrator/policy_field/<arm>.
    policy_field_linear_base: np.ndarray = field(default_factory=lambda: np.zeros(3))
    policy_field_angular_base: np.ndarray = field(default_factory=lambda: np.zeros(3))

    # Per-arm calibrated C_R scaling bounds. Seeded from the shared
    # C_R_*_min/max parameters, then independently recalibrated per rebuild
    # if auto_calibrate_cr_bounds is set -- a left-arm rebuild must NEVER
    # overwrite the right arm's calibrated bounds (this was the risk the
    # handoff's "state contamination" row calls out, generalized to bounds).
    c_r_lin_min: float = -10.0
    c_r_lin_max: float = 10.0
    c_r_ang_min: float = -10.0
    c_r_ang_max: float = 10.0
    # Median C_R over the same active range, used to center the C_Rs
    # sigmoid on what's TYPICAL for this trajectory instead of the
    # geometric midpoint of [c_r_*_min, c_r_*_max] (see _scale_C_R_median).
    c_r_lin_med: float = 0.0
    c_r_ang_med: float = 0.0

    # Bookkeeping (per-arm throttling/dedupe, previously node-level statics).
    marker_tick: int = 0
    j_log_counter: int = 0
    warned_no_tables: bool = False


class SharedAutonomyArbitrator(Node):
    """Own both left and right QP command outputs from one process.

    Maintains one ArmContext per configured arm (see module docstring). Runs
    the confidence-weighted blending law for at most one arm per tick,
    selected by task_assistance_arm (task lifecycle) AND active_arm
    (teleoperation runtime gate) agreeing; every other arm/combination is
    pass-through. See the module docstring for the full law and the three
    guidance modes.
    """

    def __init__(self):
        super().__init__('shared_autonomy_arbitrator')

        self._declare_and_read_parameters()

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
        self.pub_guidance_target: dict[str, object] = {}
        self.pub_policy_field: dict[str, object] = {}
        self.pub_guidance_scale_lin: dict[str, object] = {}
        self.pub_guidance_scale_ang: dict[str, object] = {}
        self.pub_alpha_lin_per_arm: dict[str, object] = {}
        self.pub_alpha_ang_per_arm: dict[str, object] = {}
        self.pub_j_star_per_arm: dict[str, object] = {}
        self.pub_markers: dict[str, object] = {}

        for arm in self.arms:
            self.create_subscription(
                QpTarget, f'/teleop/target_state/{arm}',
                (lambda msg, a=arm: self._human_callback(a, msg)), 10)

            # Unified ProDMP generalization interface: ONE subscription type
            # (ProDMPGeneralization) for EVERY arm, regardless of
            # trajectory_frame. The message's own trajectory_frame field
            # (validated against self.expected_trajectory_frame_by_arm in
            # _generalization_callback) determines whether this arm's
            # base-frame or object-frame tables get built/installed.
            self.create_subscription(
                ProDMPGeneralization, f'/prodmp/generalization/{arm}',
                (lambda msg, a=arm: self._generalization_callback(a, msg)), gen_qos)

            self.pub_blended[arm] = self.create_publisher(
                QpTarget, f'/qp/target_state/{arm}', 10)
            self.pub_guidance_target[arm] = self.create_publisher(
                QpTarget, f'/arbitrator/guidance_target/{arm}', 10)
            # Dedicated trajectory-flow haptic policy field (TRIAGo
            # Trajectory-Flow Policy-Field Guidance handoff, Section 6.4):
            # a SEPARATE topic/contract from guidance_target above -- see
            # _publish_policy_field. TwistStamped is already imported/used
            # elsewhere in this module (held-object twist subscriptions), so
            # no new geometry-message dependency is introduced.
            self.pub_policy_field[arm] = self.create_publisher(
                TwistStamped, f'/arbitrator/policy_field/{arm}', 10)
            # Per-arm stiffness-scale/alpha/j_star topics (handoff Section
            # 6.7/10.6/11): each arm context owns its own topic exclusively,
            # so two contexts inside this single process cannot clobber each
            # other -- and neither can a future second arbitrator process if
            # one is ever run again.
            self.pub_guidance_scale_lin[arm] = self.create_publisher(
                Vector3, f'/arbitrator/{arm}/guidance_stiffness_scale_lin', 10)
            self.pub_guidance_scale_ang[arm] = self.create_publisher(
                Vector3, f'/arbitrator/{arm}/guidance_stiffness_scale_ang', 10)
            self.pub_alpha_lin_per_arm[arm] = self.create_publisher(
                Float64, f'/arbitrator/{arm}/alpha_lin', 10)
            self.pub_alpha_ang_per_arm[arm] = self.create_publisher(
                Float64, f'/arbitrator/{arm}/alpha_ang', 10)
            self.pub_j_star_per_arm[arm] = self.create_publisher(
                Float64, f'/arbitrator/{arm}/j_star', 10)
            self.pub_markers[arm] = self.create_publisher(
                MarkerArray, f'/rviz/arbitrator_{arm}', 1)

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

        # --- Held-object tracking (Option A hybrid-frame, brief Section
        # 5.1/11). Single set of subscriptions (there is one physical held
        # object being tracked); every object-frame ArmContext's live
        # anchor fields are updated from the SAME messages. These callbacks
        # are O(1) cache writes ONLY -- they must never rebuild a trajectory
        # table (that only happens once per activation, in
        # _generalization_callback -> _install_object_frame_tables). If no
        # arm is configured with trajectory_frame == 'object', these
        # subscriptions are harmless no-ops (the callbacks simply have no
        # context to update).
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

        # Readiness handshake publisher (brief Section 9): one topic shared
        # by every object-frame arm; each ready message identifies its own
        # arm/object_id/candidate_id so the coordinator can match it against
        # the activation it is currently waiting on.
        self.pub_skill_ready = self.create_publisher(
            HandoverSkillReady, self.left_skill_ready_topic, gen_qos)

        # --- Legacy unqualified diagnostics (mirror whichever arm is
        # currently blending -- see module docstring "HAPTIC GUIDANCE
        # PUBLISHERS"). Kept for existing single-arm live_plotter_*.py
        # tooling; new dual-arm-aware code must use the per-arm topics above.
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
        are SHARED across both arm contexts (Section 6.3: "remain shared
        unless per-arm tuning is intentionally added later"). Only the
        'arms' list and the two task/gating topics are new relative to the
        single-arm version of this node.
        """
        # ProDMP model. alpha_z/alpha_s/num_basis/basis_width MUST match the
        # values used at extraction for EACH arm; arm-specific model FILES are
        # still per-arm via <data_dir>/<arm>/... .
        # dt is the EXCEPTION and is NOT an extraction parameter: the basis
        # centres depend only on num_basis/alpha_s, and mu_w/sigma_w are
        # dt-independent, so the model can be resampled at any density without
        # re-extracting. dt is purely the ROLLOUT SAMPLING PERIOD -- it sets
        # how finely the tube tables are discretised (n_steps =
        # int((tau+settle)/dt)+1) and therefore how long each tube sample is
        # held by the rate_hz loop. See arbitrator_params.yaml's dt block.
        # WARNING: every parameter expressed in TRAJECTORY SAMPLES scales
        # INVERSELY with dt -- lookahead_steps, nearest_search_window,
        # policy_field.tangent_half_window, and settle_motion_tol_m (a
        # PER-SAMPLE motion threshold). _validate_dt_coupled_params() below
        # warns if they look inconsistent with dt.
        self.declare_parameter('data_dir', '/tmp/prodmp_data')
        self.declare_parameter('output_filename', 'prodmp_extracted_data')
        self.declare_parameter('alpha_z', 30.0)
        self.declare_parameter('alpha_s', 4.0)
        self.declare_parameter('num_basis', 80)
        self.declare_parameter('basis_width', 1.0)
        # Defaults below track config/arbitrator_params.yaml so that running
        # this node WITHOUT the params file behaves like the shipped config.
        self.declare_parameter('dt', 0.01)

        # Which arms this single node owns a context for. Order does not
        # matter; both are processed every tick regardless of order.
        self.declare_parameter('arms', ['right', 'left'])
        # Which arm the task coordinator selects at STARTUP, before its
        # first publish is received (typically 'right': the giver's pick
        # approach is assisted first in the handover task).
        self.declare_parameter('initial_assistance_arm', 'right')
        self.declare_parameter('assistance_arm_topic', '/handover/assistance_arm')

        # --- Option A hybrid-frame: per-arm trajectory-frame mode -------------
        # Which representation each arm's context uses (see ArmContext.
        # trajectory_frame and the module docstring's "GENERALIZATION
        # DEPENDENCY" section). "base" rebuilds trajectory tables on every
        # ProDMPGeneralization(trajectory_frame=TRAJECTORY_FRAME_BASE)
        # received on /prodmp/generalization/<arm> (right, unchanged);
        # "object" builds them ONCE per skill activation from a
        # ProDMPGeneralization(trajectory_frame=TRAJECTORY_FRAME_OBJECT)
        # message on the SAME topic and caches them in the held-object frame
        # (left). Arms not present in either dict below default to "base"
        # (safe fallback matching pre-Option-A behavior).
        self.declare_parameter('right_trajectory_frame', 'base')
        self.declare_parameter('left_trajectory_frame', 'object')
        # NOTE: left_object_relative_init_topic REMOVED (unified ProDMP
        # generalization migration): every arm's generalization -- base or
        # object frame -- now arrives on the SAME /prodmp/generalization/
        # <arm> topic with the SAME message type; there is no separate
        # one-shot init topic any more.
        # Readiness handshake (brief Section 9): published once this arm's
        # object-relative tables are built and cached, consumed by
        # handover_task_coordinator to gate the LEFT_HANDOVER_PREPARING ->
        # LEFT_HANDOVER_ASSISTED transition instead of assuming readiness
        # immediately after activation.
        self.declare_parameter('left_skill_ready_topic', '/handover/left_skill_ready')

        # --- Object-tracking safety parameters (brief Section 11) -------------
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
        # (alpha scaled toward 0) rather than cut immediately, per Section 11.
        self.declare_parameter('max_trackable_object_linear_speed_mps', 1.0)
        self.declare_parameter('max_trackable_object_angular_speed_radps', 3.0)
        # Bounded anchor-motion feedforward (Section 7.5): the object's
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
        # Minimum device speed [m/s or rad/s] to be considered "active". Below
        # it the operator is idle: alpha=0 and user_twist=0, so v_blend=0 and
        # x_ref freezes -- if the operator stops, the assistance stops.
        #
        # "Not touching the device" publishes an EXACT hardcoded zero twist
        # (every Haption strategy's on_deadman_inactive/clutch-engaged/homing
        # path calls set_teleop_velocity(arm, 0,0,0[,0,0,0]) -- see
        # haption_strategy_*.py), so this only needs to filter genuine
        # hand-tremor/device noise while the operator IS holding the handle,
        # not guard against a noisy "idle" signal. The OLD default (0.005)
        # was tuned too high: holding the handle perfectly still logged twist
        # norms of ~0.00047 m/s (linear) / ~0.0067 rad/s (angular) on real
        # hardware, which the old threshold could still classify as "idle"
        # (alpha forced to 0) even at a high-confidence, on-path point where
        # the full C_R/C_H law would otherwise pull the reference toward the
        # target as expected. Lowered to sit below that measured linear noise
        # floor while staying well above the exact 0.0 "not touching" signal.
        self.declare_parameter('human_velocity_deadband', 0.001)

        # Confidence / arbitration tuning (independent per channel, shared
        # across both arm contexts).
        self.declare_parameter('q_lin', 3.0)
        self.declare_parameter('q_ang', 3.0)
        self.declare_parameter('T_f', 200)
        # Steepness of the C_Rs sigmoid: C_Rs is scaled onto [-gain, +gain]
        # before sigmoid(C_Rs) (see _scale_C_R_median), so gain directly sets
        # how quickly the robot-confidence term saturates as C_R moves away
        # from the trajectory's median. DEFAULT 10.0 matches the original
        # paper-derived steepness (saturates within roughly +-40% of the
        # calibrated range around the median). Lower it (e.g. 3.0-5.0) for a
        # more GRADED response across the full trajectory instead of a near-
        # binary on/off transition -- the median-centering (C_R_med) still
        # decides WHERE the 50% point sits; this decides how sharply it
        # transitions on either side of that point.
        self.declare_parameter('c_r_sigmoid_gain_lin', 10.0)
        self.declare_parameter('c_r_sigmoid_gain_ang', 10.0)
        # Manual C_R bounds, used ONLY when auto_calibrate_cr_bounds is
        # false. These are bounds on the RAW C_R = -log(trace Sigma), which
        # for a real tube (trace far below 1 m^2 / rad^2) is strongly
        # POSITIVE -- roughly 5..12 on the trained right-arm model. A
        # symmetric-about-zero range like [-10, 10] therefore does NOT
        # bracket the data sensibly, and the sigmoid centre C_R_med stays at
        # its 0.0 initialiser because only _calibrate_cr_bounds ever assigns
        # it. _warn_cr_bounds reports both failures at startup with the
        # measured range to copy in. Prefer auto_calibrate_cr_bounds.
        self.declare_parameter('C_R_lin_min', -10.0)
        self.declare_parameter('C_R_lin_max', 10.0)
        self.declare_parameter('C_R_ang_min', -10.0)
        self.declare_parameter('C_R_ang_max', 10.0)
        # If true, IGNORE the C_R_*_min/max above and set them online, PER
        # ARM CONTEXT, every time that context's trajectory tables are
        # (re)built, to the actual per-trajectory min/max of
        # C_R = -log(trace Sigma). See ArmContext.c_r_lin_min etc.
        self.declare_parameter('auto_calibrate_cr_bounds', True)
        # Percentile used to clip the C_R auto-calibration bounds (see
        # _cr_calibration_bounds), instead of the strict min/max, within the
        # runtime-reachable range (ctx.n_active).
        # DEFAULT 0.0 (strict min/max), because the problem this clipping
        #   existed to solve is now solved at its source by flooring.
        #   History: C_R is NOT monotonic along the trajectory -- it peaks
        #   right after the start, where all demos agree so trace(Sigma)
        #   collapses toward 0 and -log diverges (46.05 on the trained
        #   right-arm model), dips through the middle of the motion, then
        #   climbs again toward the goal without recovering that peak.
        #   Under strict min/max that divergent head set c_r_lin_max for
        #   the WHOLE trajectory, so even the goal region only reached
        #   C_Rs~=4 instead of +10. percentile=5.0 was the workaround: drop
        #   the top and bottom 5% of samples BY RANK.
        #
        #   _cr_raw_values now floors the covariance first (see
        #   _floored_trace), which removes the same head BY CAUSE -- a tube
        #   narrower than the physical noise floor is reported AS the noise
        #   floor -- capping C_R at 11.33 where the raw value reached
        #   46.05. Measured on that model: the degenerate head is 101 of
        #   2432 active samples (4.15%), and percentile=5.0 happened to
        #   land at 11.25, within 0.08 of the floored ceiling. The two
        #   agreed only by coincidence of magnitude; a model whose
        #   degenerate head exceeds 5% would leak singular values into the
        #   bound and collapse the scale again.
        #
        #   Keeping BOTH is the configuration to avoid: the clipping also
        #   clamped the bottom 5%, manufacturing a hard floor on C_Rs
        #   exactly where the tube is widest and the operator should have
        #   the most freedom. Measured over a full traversal, dropping it
        #   took C_Rs pinned at the -10 rail from 17.6% of the run to 1.5%.
        #   Set back to 5.0 only if the flooring is reverted.
        #   p must be in [0, 49].
        self.declare_parameter('cr_calibration_percentile', 0.0)
        # Weight of the orientation term (radians^2) added to the position term
        # (meters^2) in the nearest-point search: dist = pos_dist_sq +
        # orientation_weight * ori_dist_sq.
        # DEFAULT 0.0 (position-only). "Nearest point on the path" is a
        # geometric position projection; the orientation at that index is then
        # used for the orientation spring. A non-zero weight is DANGEROUS
        # because position (m^2, ~1e-3) and orientation (rad^2, up to several)
        # are on wildly different scales: with weight=1.0 the orientation term
        # dominates by ~1000x, so the search minimises orientation distance and
        # ignores position -- when the operator moves position toward the goal
        # but keeps the wrist near the start orientation, the best orientation
        # match is at a LOW index and j* races to the start (the reported jump).
        # Only set >0 (small, e.g. 1e-3) if the position path self-intersects
        # and you need orientation to disambiguate.
        self.declare_parameter('orientation_weight', 0.0)
        # Covariance floor for the human-confidence Mahalanobis distance: the
        # minimum EIGENVALUE (per-axis variance, in the demonstrations' own
        # principal directions) the metric will trust. _regularize_covariance
        # eigen-decomposes Sigma_j and clamps each eigenvalue individually to
        # at least floor^2, i.e. Sigma_eff = V @ diag(max(lambda_i, floor^2))
        # @ V^T -- NOT an additive Sigma + floor^2*I. This is deliberate: an
        # additive floor shifts EVERY eigenvalue (even large, well-estimated
        # ones) and washes the demonstrations' real anisotropic shape toward
        # isotropic as floor dominates; eigenvalue clamping leaves any axis
        # ABOVE the floor completely untouched, so a genuinely tight-in-X,
        # wide-in-Y tube stays tight-in-X, wide-in-Y after regularization --
        # only axes that are near-singular get floored.
        #
        # This is now a PURE NUMERICAL/PHYSICAL NOISE FLOOR (guards Sigma^-1
        # against exploding on an exactly- or near-zero eigenvalue, e.g. the
        # t=0 artifact where position_basis() integrates from a zero initial
        # condition), NOT a statement about "the smallest tracking error a
        # human can reasonably hold" -- that was the OLD (~1cm/~10deg)
        # rationale, and it backfired: a floor that big neglects any real
        # tracking error up to its own size, in every direction, everywhere
        # the true tube happens to be tighter than the floor. Keep this well
        # below any deviation magnitude you actually want the confidence law
        # to register. Defaults below are a first-pass guess at a genuine
        # tremor/measurement-noise floor (an order of magnitude under the
        # old values) -- validate against real noise-floor measurements the
        # same way human_velocity_deadband's value was empirically re-tuned,
        # rather than treating these as final.
        self.declare_parameter('sigma_floor_m', 0.002)          # ~2 mm
        self.declare_parameter('sigma_floor_rad', 0.0349)       # ~2 deg

        # Assistive spring gains [1/s]: assistive_twist = gain * (x_target - x_ref).
        # Simplest choice: one constant gain per channel (alpha already
        # modulates how much of it enters the blend).
        self.declare_parameter('spring_gain_lin', 3.0)
        self.declare_parameter('spring_gain_ang', 3.0)
        # Look-ahead, in trajectory samples (dt apart), added to the nearest
        # index j* to get the spring TARGET mu_t[j* + lookahead_steps]. > 0 gives
        # the assist a forward (along-path) component so it helps you progress
        # toward the goal instead of only correcting cross-track error. 0
        # restores the pure nearest-point (cross-track-only) spring. Larger =
        # stronger/farther-ahead forward pull (more autonomy on progress).
        self.declare_parameter('lookahead_steps', 30)      # 0.3 s at dt=0.01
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
        # operator always keeps (1 - alpha_max) authority. Prevents the
        # low-covariance start/goal regions from saturating alpha to 1 and
        # locking the operator out. Set 1.0 to disable the cap -- note that
        # 1.0 leaves the operator with NO guaranteed authority, so the
        # DEFAULT is the shipped 0.8 rather than the disabled value.
        self.declare_parameter('alpha_max', 0.8)

        # Guidance mode (see module docstring). Set from the launch file.
        self.declare_parameter('guidance_mode', 'blending_only')

        # --- Haptic tunnel policy field. Computed from the RAW operator
        # target pose+twist (never ctx.x_ref) and published on
        # /arbitrator/policy_field/<arm> for haption_force_manager's
        # "vector_field" renderer -- see _publish_policy_field and
        # policy_field.py's compute_tunnel_field. Independent of
        # guidance_mode/blending: always computed from the raw operator
        # input, so it satisfies W_guide^CF == W_guide^CFB by construction.
        #
        # Anisotropic tunnel feel: FREE along the trajectory's twist
        # direction at j* (the current nearest point, NOT j*+lookahead),
        # RESISTIVE perpendicular (lateral walls) and backward. The
        # wall/damping/centering stiffness lives HERE (these gains); the
        # renderer's linear_field_gain is now just a unitless master trim
        # (default 1.0), and the renderer's max_force_n is the operative
        # force cap.
        self.declare_parameter('policy_field.tangent_half_window', 20)  # 0.2 s at dt=0.01
        # Resist LATERAL operator velocity (the tunnel walls) [N per m/s,
        # before the renderer's linear_field_gain trim]. This is the primary
        # "tunnelized" knob -- raise it for firmer walls.
        self.declare_parameter('policy_field.lateral_damping_gain', 40.0)
        # Resist BACKWARD operator velocity (motion against the twist at j*)
        # [N per m/s]. Forward motion is always free regardless of this gain.
        self.declare_parameter('policy_field.backward_damping_gain', 40.0)
        # The tunnel is PURE DAMPING now -- there is no centering position
        # spring (a position spring rendered on the haptic device was the
        # oscillation source). The walls resist ONLY outward/backward motion;
        # returning is always free; at steady state the field is zero, so
        # W_sync dominates by construction. See compute_tunnel_field.
        #
        # Confidence-scale the walls with a FLOOR: conf_factor =
        # confidence_floor + (1 - confidence_floor) * robot_confidence. So a
        # low-confidence region makes the walls SOFTER (down to
        # confidence_floor of full strength) but never zero -- they stay
        # feelable. Set confidence_floor = 1.0 to disable confidence scaling
        # entirely (walls always full strength).
        self.declare_parameter('policy_field.confidence_floor', 0.3)
        # Safety cap on the field vector magnitude before the renderer [same
        # units as the gains above]. Set generously above the renderer's
        # max_force_n so the renderer's cap is the operative limit; this only
        # guards against pathological extremes.
        self.declare_parameter('policy_field.max_field_magnitude', 20.0)
        # For object-frame trajectories (left arm): when true, resist the
        # operator's motion RELATIVE TO THE HELD OBJECT (subtract the
        # object's tracked linear velocity before decomposing), so moving
        # along with a translating object feels free. Off by default. The
        # autonomous blending path's object-motion feedforward
        # (object_feedforward_enabled) is a separate mechanism, unaffected
        # either way.
        self.declare_parameter('policy_field.include_anchor_feedforward', False)
        # Initial implementation is linear only: the angular policy field is
        # always zero for now (an angular tunnel would resist wrist rotation
        # not concordant with the trajectory's angular twist at j* -- a
        # follow-up).
        self.declare_parameter('policy_field.angular_enabled', False)
        self.declare_parameter('policy_field.max_angular_speed_radps', 0.0)

        # RViz debug-marker publish rate [Hz] for x_ref / x_near / assist arrow.
        self.declare_parameter('rviz_marker_hz', 20.0)

        # --- Haptic guidance covariance-to-stiffness mapping ---
        # Per-axis stiffness scale published on
        # /arbitrator/<arm>/guidance_stiffness_scale_lin / _ang, consumed by
        # haption_force_manager's GuidanceFeedbackComponent:
        #   scale_i = clamp(sigma_ref_sq / (sigma_ref_sq + variance_i), 0, 1)
        # Small variance_i (tight covariance, demos agreed) -> scale near 1
        # (firm guidance); large variance_i (demos varied) -> scale near 0
        # (compliant, let the operator roam). sigma_ref is the reference std
        # [m or rad] at which the scale crosses 0.5 -- i.e. the "typical"
        # spread you consider the boundary between firm and compliant
        # guidance. This is the SAME mapping documented in
        # haption_force_manager/CONTEXT.md; do not invent a second one.
        self.declare_parameter('guidance_stiffness_sigma_ref_m', 0.02)
        self.declare_parameter('guidance_stiffness_sigma_ref_rad', 0.2618)  # ~15 deg

        gp = self.get_parameter
        self.data_dir = os.path.expanduser(
            gp('data_dir').get_parameter_value().string_value)
        self.output_filename = gp('output_filename').get_parameter_value().string_value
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

        # --- Option A hybrid-frame: per-arm trajectory-frame mode -------------
        # DEPLOYMENT-level expectation of which trajectory_frame each arm's
        # generalization messages should carry (renamed from
        # trajectory_frame_by_arm -- unified ProDMP generalization migration,
        # Section 8.1): the message declares the REQUESTED frame; this YAML
        # setting declares what THIS deployment permits. A mismatch is
        # rejected (logged as an error, not installed) rather than silently
        # reinterpreted -- see _generalization_callback.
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

        self.spring_gain_lin = float(gp('spring_gain_lin').get_parameter_value().double_value)
        self.spring_gain_ang = float(gp('spring_gain_ang').get_parameter_value().double_value)
        self.lookahead_steps = max(0, int(gp('lookahead_steps').get_parameter_value().integer_value))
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

        self.guidance_stiffness_sigma_ref_m = float(max(1e-9, gp(
            'guidance_stiffness_sigma_ref_m').get_parameter_value().double_value))
        self.guidance_stiffness_sigma_ref_rad = float(max(1e-9, gp(
            'guidance_stiffness_sigma_ref_rad').get_parameter_value().double_value))

        self.guidance_mode = str(
            gp('guidance_mode').get_parameter_value().string_value).strip().lower()
        if self.guidance_mode not in _ALL_MODES:
            self.get_logger().warn(
                f"Unknown guidance_mode '{self.guidance_mode}'; expected one of "
                f"{_ALL_MODES}. Falling back to 'blending_only'.")
            self.guidance_mode = 'blending_only'

        # --- Haptic trajectory-flow policy field ------------------------------
        self.policy_tangent_half_window = int(
            gp('policy_field.tangent_half_window').get_parameter_value().integer_value)
        if self.policy_tangent_half_window < 1:
            self.get_logger().warn(
                f"policy_field.tangent_half_window={self.policy_tangent_half_window} "
                "must be >= 1; clamping to 1.")
            self.policy_tangent_half_window = 1
        self.policy_lateral_damping_gain = max(0.0, float(
            gp('policy_field.lateral_damping_gain').get_parameter_value().double_value))
        self.policy_backward_damping_gain = max(0.0, float(
            gp('policy_field.backward_damping_gain').get_parameter_value().double_value))
        self.policy_confidence_floor = float(max(0.0, min(1.0,
            gp('policy_field.confidence_floor').get_parameter_value().double_value)))
        self.policy_max_field_magnitude = max(0.0, float(
            gp('policy_field.max_field_magnitude').get_parameter_value().double_value))
        self.policy_include_anchor_feedforward = bool(
            gp('policy_field.include_anchor_feedforward').get_parameter_value().bool_value)
        self.policy_angular_enabled = bool(
            gp('policy_field.angular_enabled').get_parameter_value().bool_value)
        self.policy_max_angular_speed_radps = max(0.0, float(
            gp('policy_field.max_angular_speed_radps').get_parameter_value().double_value))

        self._validate_dt_coupled_params()

    def _validate_dt_coupled_params(self):
        """Warn when a parameter expressed in TRAJECTORY SAMPLES has not been
        rescaled to match dt.

        dt is the rollout sampling period: the tube tables are built with
        n_steps = int((tau + settle)/dt) + 1 samples, so HALVING dt doubles
        the number of samples describing the same physical motion. Four
        parameters are counts of (or per-) those samples, and every one of
        them therefore has to move INVERSELY with dt to keep its physical
        meaning fixed:

            lookahead_steps              * dt = look-ahead horizon      [s]
            nearest_search_window        * dt = search half-width       [s]
            policy_field.tangent_half_window * dt = tangent window      [s]
            settle_motion_tol_m          / dt = settle speed threshold  [m/s]

        None of this is enforced by ROS parameter typing, and getting it
        wrong FAILS SILENTLY. The concrete case that motivated this check:
        dt was lowered 0.1 -> 0.01 while settle_motion_tol_m was left at
        1e-4. Per-sample motion shrinks tenfold with dt, so the unchanged
        threshold now marked the trajectory "converged" ten times too early
        and n_active collapsed from 2432 samples (33.2% of the rollout) to
        1626 (22.2%) -- a third of the reference silently amputated, with no
        error anywhere. Restoring 1e-5 restored n_active.

        Bounds below are deliberately wide: this flags a MISSED RESCALE
        (which is off by the dt ratio, typically 10x), not a tuning choice.
        Warn-only -- never block startup on a heuristic."""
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
        freshly populated ArmContext for it. Called once per arm at startup."""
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

    @staticmethod
    def _cr_active_range_indices(n_active, n_traj):
        """Return (start, end) slicing sigma_t/cr down to the trajectory
        portion that is representative of real robot confidence AND actually
        reachable by the runtime j* search, for both calibration and
        diagnostics:
          * end = ctx.n_active, i.e. THE SAME settle-tail-excluded bound the
            runtime nearest-point search/lookahead are hard-capped at (see
            _rebuild_tables/_build_object_relative_tables, which compute it
            from where the trajectory's per-sample motion drops below
            settle_motion_tol_m -- NOT from tau/dt). Calibrating from a
            DIFFERENT, larger window (this method previously recomputed
            end = int(tau/dt), independent of ctx.n_active) sets
            c_r_lin/ang_max from C_R values at indices j* can NEVER reach at
            runtime. Verified on the trained right-arm model: tau/dt gives
            n_active=317 vs. the real runtime-reachable ctx.n_active=246;
            C_R keeps climbing all the way to the tau boundary, so the
            unreachable tail [246, 317) supplied the single highest C_R
            used for c_r_lin_max. Even at j* = ctx.n_active - 1 (the best
            case reachable at runtime) C_Rs then never gets anywhere near
            +10 -- the reported "C_Rs never passes ~5" symptom. This is a
            DIFFERENT defect from the settle-tail-vs-t=0 asymmetry described
            below; both happened to push C_Rs in the same (deflated)
            direction, which is why the first fix alone did not resolve it.
          * start = 1 (skips sample index 0), when more than one active
            sample exists. position_basis() integrates the forcing-response
            basis P(t) from the exact zero initial condition (P[0] = 0 by
            construction, for EVERY model), so Sigma_t[0] = P[0] @ Sigma_w @
            P[0]^T is EXACTLY zero (floored to the 1e-20 clip), giving
            C_R[0] = -log(1e-20) ~= 46 -- a numerical artifact of t=0, not a
            genuinely "confident" point. Left in, it inflates the calibrated
            range far beyond the trajectory's real C_R spread, which crushes
            every real in-motion sample toward the bottom of [-10, 10] and
            pins C_Rs near -10 for almost the entire trajectory -- the
            originally reported "C_R always at -10" symptom."""
        end = max(1, min(int(n_active), int(n_traj)))
        start = 1 if end > 1 else 0
        return start, end

    @staticmethod
    def _floored_trace(sigma, sigma_floor: float):
        """trace() of the EIGENVALUE-FLOORED covariance, for one (3,3) or a
        batch (n,3,3).

        C_R = -log(trace Sigma) previously used the RAW trace, while M_D used
        the floored covariance (_regularize_covariance). That inconsistency
        mattered: where every demonstration starts from the same point the
        covariance is EXACTLY zero, so the raw -log(trace) diverges. On the
        trained right-arm model that put C_R's maximum at 69.08 against a
        median of 7.70, leaving the median at 3.6% of the min-max range and
        pinning the scaled C_Rs near its floor for essentially the whole
        trajectory. Flooring here (with the same sigma_floor M_D already
        uses) bounds C_R at -log(3*floor^2) and restores a usable range.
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

        percentile == 0.0 (default): strict min/max over the active,
            runtime-reachable range -- every sample maps to a distinct point
            in [-10, 10], but a SINGLE extreme sample (e.g. a genuine but
            transient tight-covariance point right after the start) sets the
            ceiling/floor for the entire trajectory, compressing everything
            else toward the middle/bottom of the scale.
        percentile == p in (0, 50): use the p-th and (100-p)-th percentiles
            of the C_R distribution instead of the strict min/max. The most
            extreme p% of samples on EACH side no longer stretch the scale --
            they simply CLAMP to +-gain in _scale_C_R_median (correct
            semantically: "at least as confident/unconfident as the bulk of
            the trajectory gets"), while the middle (100 - 2p)% of samples
            -- the bulk of the motion -- get spread across the FULL
            [-gain, +gain] range instead of a compressed sliver of it.
            NOTE the shipped default is now 0.0: the divergent head this
            clipping existed to suppress is removed at its source by
            eigenvalue flooring (_floored_trace). See cr_calibration_percentile's
            parameter doc for the concrete right-arm-model numbers that
            motivated this (median C_Rs was stuck around +4 near the goal
            under strict min/max, because one early-trajectory sample right
            after the start set a ceiling the goal region could never reach).
        Values outside [0, 49] are clamped defensively (50 would collapse
        lo/hi to the same point)."""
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
        """Return (sigma_lin, sigma_ang) -- the covariance tables
        AUTHORITATIVE for this context's currently-installed trajectory,
        selected by ctx.trajectory_frame rather than assuming the base-frame
        arrays (three-issue-fix handoff, Issue 1). A base-frame context's
        real tables live in ctx.sigma_t/ctx.sigma_t_ori; an object-frame
        context's real tables live in ctx.sigma_t_object/sigma_t_ori_object
        -- the base-frame arrays are explicitly cleared to None by
        _install_object_frame_tables, so reading ctx.sigma_t for an
        object-frame context always fails. trace(Sigma) is invariant under
        the rigid rotation used to convert base->object (see
        _install_object_frame_tables' docstring), so calibrating from
        either representation is numerically equivalent -- this helper only
        ensures we read the array that actually holds data."""
        if ctx.trajectory_frame == 'object':
            return ctx.sigma_t_object, ctx.sigma_t_ori_object
        if ctx.trajectory_frame == 'base':
            return ctx.sigma_t, ctx.sigma_t_ori
        raise ValueError(
            f"Unsupported trajectory_frame '{ctx.trajectory_frame}' for arm '{ctx.arm}'")

    def _calibrate_cr_bounds(self, ctx: ArmContext):
        """Set THIS CONTEXT's C_R scaling bounds to its own trajectory's
        robot-confidence range, restricted to ctx.n_active -- the SAME bound
        the runtime j* search/lookahead can actually reach (see
        _cr_active_range_indices) -- and, if cr_calibration_percentile > 0,
        clipped via percentiles so a single extreme sample cannot set the
        bound for the whole trajectory (see _cr_calibration_bounds). Runs
        every time this arm's tables are (re)built, AFTER ctx.n_active has
        already been computed by the caller. Never touches another
        context's bounds. Set auto_calibrate_cr_bounds:=false to keep the
        manually configured C_R_*_min/max instead. Uses
        _confidence_covariances to resolve the arrays authoritative for
        ctx.trajectory_frame (base vs. object) instead of assuming
        ctx.sigma_t/sigma_t_ori -- see _confidence_covariances' docstring
        (Issue 1 of the three-issue-fix handoff)."""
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
        """Log the min/median/max of C_R over the SAME active,
        runtime-reachable, artifact-excluded range used by
        _calibrate_cr_bounds (see _cr_active_range_indices), and flag when
        the configured bounds fail to bracket it (=> alpha saturated).
        Sharing that range with calibration (rather than scanning the raw
        trajectory, or a tau/dt-derived window that may exceed ctx.n_active,
        here) avoids this diagnostic reporting a misleading min/max that
        calibration itself no longer uses. Uses _confidence_covariances so
        this diagnostic always reads the SAME arrays _calibrate_cr_bounds
        used, rather than the base-frame arrays directly -- otherwise the
        two could silently disagree for an object-frame context (Issue 1 of
        the three-issue-fix handoff)."""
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
        for THIS model. Applied identically to both channels -- the angular
        channel previously logged its range but was never checked.

        Two distinct failures, both of which pin the robot term:

        1. NO OVERLAP -- the configured [min, max] and the model's real
           [lo, hi] are disjoint, so _scale_C_R_median clamps every sample
           to one rail.

        2. CENTRE OUTSIDE THE RANGE -- the sigmoid's 50% point (C_R_med)
           lies below lo or above hi. This is the failure the overlap test
           MISSES, and it is the default when auto_calibrate_cr_bounds is
           false: ArmContext.c_r_*_med is only ever assigned by
           _calibrate_cr_bounds, so it keeps its 0.0 initialiser. A real
           trace(Sigma) in m^2 is far below 1, so C_R = -log(trace) is
           strongly POSITIVE (~5..12 on the trained right-arm model) and a
           centre of 0.0 sits below the entire range -- every sample maps to
           C_Rs >= 0 and the robot term saturates near its 0.5 ceiling for
           the whole trajectory, i.e. maximum assistance everywhere, with no
           overlap warning to say so."""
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
    # Unified ProDMP generalization ingestion (triago-unified-prodmp-
    # generalization-migration-handoff, Section 6.2-6.6). ONE validated
    # callback for EVERY arm; branches on msg.trajectory_frame to install
    # either base-frame or object-frame tables via the two dedicated
    # installers below, both fed by the SAME reconstruction helper.
    # ------------------------------------------------------------------
    def _generalization_callback(self, arm: str, msg: ProDMPGeneralization):
        """Validate, dedupe, reconstruct, and install ONE arm's ProDMP
        generalization. Operates EXCLUSIVELY on that arm's ArmContext; never
        touches another arm's context.

        Dedup/staleness (Section 6.6): a redelivery of the SAME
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

        # Strict trajectory_frame enum validation (three-issue-fix handoff,
        # Issue 2): trajectory_frame is a uint8, so any value other than the
        # two declared message constants (e.g. 2, 255 -- a malformed
        # publisher, interface-version mismatch, memory corruption, or a
        # future enum extension this arbitrator doesn't know about yet)
        # must be REJECTED explicitly rather than silently falling back to
        # 'base'. This check runs BEFORE _reconstruct_generalized_tables,
        # before either installer, and before the dedup
        # (last_generation_id/last_generation_stamp_ns) state update below
        # -- a rejected message must never mutate active control state.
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
        BASE frame from msg's specification, using the SAME core math for
        every arm regardless of trajectory_frame (Section 6.3/9 non-goal:
        "Do not change the ProDMP extraction/DBA/covariance/rollout
        mathematics"). Returns a small namespace of the reconstructed
        arrays; does NOT install anything onto ctx -- that is the caller's
        job (_install_base_frame_tables / _install_object_frame_tables),
        which decide whether these base-frame arrays are the final result
        (right) or must still be rotated into the object frame (left)."""
        start_pos = np.array(msg.start_position, dtype=float)
        goal_pos = np.array(msg.goal_position, dtype=float)
        g_ori = np.array(msg.goal_orientation_rotvec, dtype=float)
        tau = float(msg.tau)
        has_orientation = bool(msg.has_orientation) and ctx.has_orientation

        # No s_floor literal here: prodmp_core.required_settle_time owns the
        # canonical value. This used to hardcode 1e-4 alongside an independent
        # 1e-4 in prodmp_params.yaml, so editing the YAML would desynchronise
        # this rollout's length from the reference generator's.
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
        # EXACTLY. Converging on the goal is the defining property of the
        # primitive, not an approximation of it. mu_pos[-1] is merely a
        # semi-implicit Euler ESTIMATE of that limit, truncated at t = tau,
        # and on the deployed models it sits 0.281 mm (right) / 0.353 mm
        # (left) short of g.
        #
        # That mattered because _select_command_target_index latches the
        # COMMANDED pose to trajectory[-1] once the reference is inside
        # terminal_target_lock_radius_m. The integration's truncation error
        # therefore became the robot's terminal command error, and it scaled
        # with s_floor, tau and dt -- integration settings silently deciding
        # where the arm finishes. Writing the known analytic limit into the
        # final sample removes that coupling: terminal accuracy is exact and
        # independent of how long or how finely the rollout was integrated.
        #
        # sigma_pos[-1] is deliberately NOT pinned: the spread at the goal is a
        # real measurement of how much the demonstrations disagreed there, and
        # nothing latches onto it the way the position is latched.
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

    def _install_base_frame_tables(self, ctx: ArmContext, msg: ProDMPGeneralization,
                                   tables: "_ReconstructedTables") -> bool:
        """Install a BASE-FRAME reconstruction directly as ctx's authoritative
        trajectory tables (ctx.mu_t/sigma_t/mu_t_ori/sigma_t_ori) -- the
        right arm's unchanged behavior. Clears stale object-frame tables if
        this context previously held any (defensive; a context should not
        flip trajectory_frame at runtime, but never leave stale arrays
        readable if it somehow did). Never publishes HandoverSkillReady --
        that handshake is object-frame-specific."""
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

        # Computed in _reconstruct_generalized_tables from the integrated path before its
        # sample was pinned to the goal; recomputing it here from ctx.mu_t would
        # see the pin's ~0.28 mm step as motion and lose the settle-tail bound.
        ctx.n_active = max(2, min(ctx.n_traj, tables.n_active))

        # Clear any stale object-frame arrays (defensive -- see docstring).
        ctx.mu_t_object = None
        ctx.sigma_t_object = None
        ctx.mu_t_ori_object = None
        ctx.sigma_t_ori_object = None

        preserve_state = bool(msg.preserve_arbitration_state)
        if preserve_state:
            if ctx.j_prev is not None:
                ctx.j_prev = max(0, min(ctx.n_active - 1, ctx.j_prev))
            if ctx.policy_j_prev is not None:
                ctx.policy_j_prev = max(0, min(ctx.n_active - 1, ctx.policy_j_prev))
        else:
            ctx.M_Da_lin = 0.0
            ctx.M_Da_ang = 0.0
            ctx.alpha_lin = 0.0
            ctx.alpha_ang = 0.0
            ctx.x_ref = None
            ctx.q_ref = None
            ctx.j_prev = None
            ctx.terminal_target_locked = False
            # New ProDMP generalization installed (TRIAGo Trajectory-Flow
            # Policy-Field Guidance handoff, Section 6.2): the haptic
            # policy-field phase must restart from a global search too --
            # the trajectory it was tracking no longer exists.
            ctx.policy_j_prev = None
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
        active at generation time and cache it there (Option A brief,
        Section 5.2):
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

        ctx.mu_t_object = mu_object
        ctx.sigma_t_object = sigma_object

        if tables.has_orientation:
            # Orientation anchor conversion (brief Section 5.3):
            #   q0_object = inverse(q_object_at_generation) * q0_nom_base
            # The rotation-vector mean/covariance tables can be reused
            # numerically unchanged as long as every later conversion to a
            # base-frame target uses the CURRENT live object orientation
            # together with this q0_object (see
            # _run_object_frame_arbitration).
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

        # Same value as the base-frame install: the object-frame tables are a
        # rigid transform of mu_pos, which preserves segment lengths exactly, so
        # recomputing here could only ever reproduce tables.n_active -- or, after
        # the goal pin, get it wrong. See _ReconstructedTables.n_active.
        ctx.n_active = max(2, min(ctx.n_traj, tables.n_active))

        # Clear any stale base-frame arrays (defensive; see
        # _install_base_frame_tables' docstring for the symmetric case).
        ctx.mu_t = None
        ctx.sigma_t = None
        ctx.mu_t_ori = None
        ctx.sigma_t_ori = None

        preserve_state = bool(msg.preserve_arbitration_state)
        if preserve_state:
            if ctx.j_prev is not None:
                ctx.j_prev = max(0, min(ctx.n_active - 1, ctx.j_prev))
            if ctx.policy_j_prev is not None:
                ctx.policy_j_prev = max(0, min(ctx.n_active - 1, ctx.policy_j_prev))
        else:
            ctx.M_Da_lin = 0.0
            ctx.M_Da_ang = 0.0
            ctx.alpha_lin = 0.0
            ctx.alpha_ang = 0.0
            ctx.x_ref = None
            ctx.q_ref = None
            ctx.j_prev = None
            ctx.terminal_target_locked = False
            # New skill activation (TRIAGo Trajectory-Flow Policy-Field
            # Guidance handoff, Section 6.2): the haptic policy-field phase
            # must restart too -- see the symmetric reset in
            # _install_base_frame_tables.
            ctx.policy_j_prev = None
        ctx.tables_ready = True

        ctx.object_id = str(msg.anchor_id)
        ctx.candidate_id = int(msg.candidate_id)
        ctx.skill_ready = True

        if self.auto_calibrate_cr_bounds:
            # trace(Sigma) is invariant under rotation, so calibrating from
            # the object-frame covariance gives IDENTICAL C_R bounds to
            # calibrating from the base-frame covariance (brief Section
            # 5.2: "Because covariance trace is invariant under rotation,
            # the robot-confidence scale is unchanged by the conversion").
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
        """Invalidate ctx's cached object-relative skill package (brief
        Section 11: "Do not regenerate the trajectory in response to a
        large jump. Treat it as a skill invalidation."). Requires a NEW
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
        # Skill invalidated (TRIAGo Trajectory-Flow Policy-Field Guidance
        # handoff, Section 6.2): the haptic policy-field phase is meaningless
        # once the trajectory it was tracking is gone.
        ctx.policy_j_prev = None
        self._publish_skill_ready(ctx)

    def _publish_skill_ready(self, ctx: ArmContext) -> None:
        """Publish the readiness handshake (brief Section 9) for ctx's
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
        """Single subscription; updates BOTH arm contexts' EE pose from the
        corresponding fields of the SAME message (Section 6.1: 'Continue
        using the single /qp_debug/ee_real QpState subscription, but update
        both ArmContext EE poses from the corresponding fields')."""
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
            # New handover activation effectively replaces the previous
            # skill's tracking context here too (TRIAGo Trajectory-Flow
            # Policy-Field Guidance handoff, Section 6.2) -- the haptic
            # policy-field phase must restart alongside the blending phase.
            ctx.policy_j_prev = None
            self.get_logger().info(
                '[ARBITRATOR_GATE] event=grasp_ownership_changed arm=%s '
                'grasp_active=false phase=%d object=%s '
                'action=reseed_reference_from_ee' % (
                    msg.arm, msg.grasp_phase, msg.object_id))

    # ------------------------------------------------------------------
    # Held-object tracking (Option A hybrid-frame, brief Section 5.1/11).
    # These callbacks are O(1) cache writes ONLY -- they update the live
    # anchor fields of every trajectory_frame == 'object' context, but they
    # NEVER rebuild a trajectory table (that happens exactly once, in
    # _install_object_frame_tables). A large single-tick jump or excessive
    # speed invalidates the skill package instead of regenerating it.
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
        """Large single-tick discontinuity guard (brief Section 11): invalidate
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
        enough to arbitrate in the object frame (brief Section 7.1). Checks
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

        mu_t/mu_t_ori default to ctx.mu_t/ctx.mu_t_ori (the base-frame
        tables) when not given explicitly, preserving the original
        single-representation call sites unchanged. The object-frame
        arbitration path (_run_object_frame_arbitration) passes
        ctx.mu_t_object/ctx.mu_t_ori_object instead, so the SAME windowed
        search logic runs in either frame -- x_r/rv_r must already be
        expressed in the SAME frame as whichever mu_t/mu_t_ori is passed.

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

    def _select_command_target_index(self, ctx: ArmContext, j_star: int,
                                     query_position: np.ndarray,
                                     trajectory: np.ndarray) -> int:
        """Select the spring-command index without making phase irreversible.

        ``j_star`` remains the bidirectional geometric projection used for
        confidence and diagnostics.  Ordinarily its look-ahead target is
        restricted to the active (non-settled) portion of the rollout.  Once
        that target reaches the active endpoint *and* the reference is inside
        the terminal basin, latch the command to the exact final rollout sample
        (including its final orientation).  A small grasp-pose correction can
        then move ``j_star`` backward without replaying the demonstrated motion.

        The larger unlock radius preserves deliberate retreat: leaving the
        terminal basin by a meaningful distance releases the latch and resumes
        normal bidirectional look-ahead.
        """
        active_endpoint = ctx.n_active - 1
        ordinary_target = min(j_star + self.lookahead_steps, active_endpoint)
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

    def _find_policy_nearest_point(self, ctx: ArmContext, query_position: np.ndarray,
                                   trajectory: np.ndarray) -> int:
        """Windowed nearest-point search for the HAPTIC POLICY-FIELD phase
        (TRIAGo Trajectory-Flow Policy-Field Guidance handoff, Section 6.5).

        Deliberately a SEPARATE search from _find_nearest_point / ctx.j_prev:
        this method uses and updates ONLY ctx.policy_j_prev, and NEVER reads
        or writes ctx.j_prev -- the two phases must stay independent so the
        explicit haptic policy field never depends on whether upstream
        reference blending (B) is enabled (see ArmContext.policy_j_prev's
        docstring). `query_position` must be the RAW operator target
        (ctx.human_target's position, transformed into whichever frame
        `trajectory` is expressed in for the object-frame case) -- never
        ctx.x_ref.

        Position-only for this initial implementation (handoff: "initially
        use position only") -- no orientation term, unlike
        _find_nearest_point's optional orientation_weight blending. Still
        respects nearest_search_window and phase_forward_only, and is
        restricted to ctx.n_active, mirroring _find_nearest_point's
        windowing/settle-tail-exclusion behavior exactly."""
        if ctx.policy_j_prev is None:
            lo, hi = 0, ctx.n_active
        else:
            w = self.nearest_search_window
            lo = max(0, ctx.policy_j_prev - w)
            hi = min(ctx.n_active, ctx.policy_j_prev + w + 1)
        pos_dist_sq = np.sum((trajectory[lo:hi] - query_position[None, :]) ** 2, axis=1)
        j = lo + int(np.argmin(pos_dist_sq))
        if self.phase_forward_only and ctx.policy_j_prev is not None:
            j = max(j, ctx.policy_j_prev)
        ctx.policy_j_prev = j
        return j

    def _robot_confidence_scalar(self, sigma: np.ndarray, c_r_min: float,
                                 c_r_max: float, c_r_med: float,
                                 gain: float, sigma_floor: float) -> float:
        """Scalar robot confidence in [0, 1] from a covariance matrix, for
        scaling the haptic policy field's normal-recovery term (handoff
        Section 6.6). Returns a single scalar sigmoid(C_Rs) in [0, 1] rather
        than feeding alpha/M_Da/authority state -- this must NOT update
        M_Da_lin/alpha_lin/M_Da_ang/alpha_ang or any other arbitration
        state; it is a PURE function of `sigma` and the calibrated bounds.

        THIS IS THE SAME LAW AS THE BLENDING C_Rs, deliberately unified: the
        same C_R = -log(trace Sigma) on the same EIGENVALUE-FLOORED
        covariance (_floored_trace), the same calibrated bounds, the same
        MEDIAN-CENTRED mapping (_scale_C_R_median) and the same configured
        gain. The only difference is what the result is used for -- this
        returns sigmoid(C_Rs) as a bare [0, 1] scalar for the haptic wall,
        where the blend uses 0.5*sigmoid(C_Rs) as one of alphas two terms.
        Keep them unified: change the blending laws C_R definition, bounds,
        centring or gain and this path follows automatically, as it should.

        Two independent reasons forced the unification:

        1. BASIS. _cr_calibration_bounds derives (c_r_min, c_r_max,
           c_r_med) from FLOORED traces, so a raw trace here would be
           scored against a scale calibrated on a different distribution.

        2. CENTRING. This path used to call a separate _scale_C_R helper
           (since REMOVED, as this was its only caller) which centred the
           sigmoid on the geometric MIDPOINT of [min, max] with a hardcoded
           +-10 span, ignoring c_r_sigmoid_gain_lin/_ang entirely. C_R is
           right-skewed along a trajectory, so the midpoint sits at a
           tighter tube width than most of the path ever reaches and the
           walls stayed near their confidence_floor for the bulk of the
           motion. Measured over the full right-arm traversal with the
           calibrated triple (5.41, 7.70, 11.33): the midpoint version left
           the walls at the 0.3 floor for 67.6% of the traversal, the
           median-centred one for 57.0%, mean |change| 0.074 in
           robot_confidence with a worst case of 0.47. Firmer walls now
           arrive EARLIER, at a wider tube -- the intended reading of "the
           demonstrations agree enough here to push back".

        Using a single scalar (rather than elementwise scaling per axis, as
        _covariance_to_stiffness_scale does for the impedance renderer)
        avoids rotating the intended tangent-plus-normal field direction --
        see the handoffs rationale for why elementwise scaling is
        inappropriate here."""
        c_r = -np.log(max(
            float(SharedAutonomyArbitrator._floored_trace(sigma, sigma_floor)),
            1e-20))
        c_r_scaled = self._scale_C_R_median(c_r, c_r_min, c_r_max, c_r_med, gain)
        return float(1.0 / (1.0 + np.exp(-c_r_scaled)))

    @staticmethod
    def _covariance_to_stiffness_scale(sigma_j: np.ndarray, sigma_ref: float) -> np.ndarray:
        """Per-axis covariance -> guidance stiffness scale in [0, 1]:
            scale_i = clamp(sigma_ref^2 / (sigma_ref^2 + variance_i), 0, 1)
        variance_i is the i-th diagonal of sigma_j (per-axis variance, NOT
        the full covariance -- the scale is applied element-wise downstream
        by GuidanceFeedbackComponent, matching this per-axis convention).
        Small variance -> scale near 1 (firm guidance); large variance ->
        scale near 0 (compliant). See the guidance_stiffness_sigma_ref_m/_rad
        parameter docs above for sigma_ref's meaning. This is the single
        canonical mapping (see haption_force_manager/CONTEXT.md) -- do not
        reimplement a different formula elsewhere."""
        variance = np.clip(np.diag(sigma_j), 0.0, None)
        sigma_ref_sq = sigma_ref * sigma_ref
        scale = sigma_ref_sq / (sigma_ref_sq + variance)
        return np.clip(scale, 0.0, 1.0)

    def _publish_guidance_target(self, ctx: ArmContext, j_target, assist_lin, assist_ang,
                                 target_position_base: Optional[np.ndarray] = None,
                                 q_target_base: Optional[np.ndarray] = None,
                                 sigma_lin_base: Optional[np.ndarray] = None,
                                 sigma_ang_base: Optional[np.ndarray] = None):
        """Publish the SAME look-ahead target and assistive twist this node
        already uses internally for blending THIS arm, plus the per-axis
        covariance stiffness scales, for haption_force_manager's explicit
        W_guide term. See module docstring "HAPTIC GUIDANCE PUBLISHERS".

        target_position_base/q_target_base/sigma_lin_base/sigma_ang_base let
        the OBJECT-FRAME arbitration path (_run_object_frame_arbitration)
        pass its already-base-frame-transformed target/covariance (Option A
        brief, Section 8: "The left guidance target must be published in
        base_footprint, even though the stored trajectory is
        object-relative"). When omitted (the base-frame call sites,
        unchanged), they default to ctx.mu_t/ctx.sigma_t indexed at
        j_target, exactly as before this refactor."""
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

        msg = QpTarget()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_footprint"
        msg.pose.position.x = float(target_position_base[0])
        msg.pose.position.y = float(target_position_base[1])
        msg.pose.position.z = float(target_position_base[2])
        msg.pose.orientation.x = float(q_target[0])
        msg.pose.orientation.y = float(q_target[1])
        msg.pose.orientation.z = float(q_target[2])
        msg.pose.orientation.w = float(q_target[3])
        msg.twist.linear.x = float(assist_lin[0])
        msg.twist.linear.y = float(assist_lin[1])
        msg.twist.linear.z = float(assist_lin[2])
        msg.twist.angular.x = float(assist_ang[0])
        msg.twist.angular.y = float(assist_ang[1])
        msg.twist.angular.z = float(assist_ang[2])
        msg.duration = ctx.gen_tau
        self.pub_guidance_target[ctx.arm].publish(msg)

        scale_lin = self._covariance_to_stiffness_scale(
            sigma_lin_base, self.guidance_stiffness_sigma_ref_m)
        self._publish_vector3(self.pub_guidance_scale_lin[ctx.arm], scale_lin)

        if sigma_ang_base is not None:
            scale_ang = self._covariance_to_stiffness_scale(
                sigma_ang_base, self.guidance_stiffness_sigma_ref_rad)
        elif ctx.has_orientation and ctx.sigma_t_ori is not None:
            scale_ang = self._covariance_to_stiffness_scale(
                ctx.sigma_t_ori[j_target], self.guidance_stiffness_sigma_ref_rad)
        else:
            scale_ang = np.zeros(3)
        self._publish_vector3(self.pub_guidance_scale_ang[ctx.arm], scale_ang)

    @staticmethod
    def _publish_vector3(publisher, values):
        msg = Vector3()
        msg.x = float(values[0])
        msg.y = float(values[1])
        msg.z = float(values[2])
        publisher.publish(msg)

    def _publish_policy_field(self, ctx: ArmContext, linear_field_base: np.ndarray,
                              angular_field_base: np.ndarray) -> None:
        """Publish the dedicated haptic trajectory-flow policy field on
        /arbitrator/policy_field/<ctx.arm> (TRIAGo Trajectory-Flow
        Policy-Field Guidance handoff, Section 6.9). A SEPARATE contract
        from _publish_guidance_target: this topic carries ONLY the
        tangent-plus-normal policy field, in base_footprint, as a
        TwistStamped -- it must never be conflated with or replace
        guidance_target (which the impedance renderer still depends on for
        its pose+assistive-velocity semantics).

        Callers (_compute_and_publish_base_frame_policy_field /
        the object-frame equivalent) are themselves only reached once every
        _timer_callback early-return gate (task assistance, active arm,
        tables ready, grasp autonomy) has passed for this tick, so this
        topic simply goes stale under exactly the same conditions
        guidance_target already goes stale under -- haption_force_manager
        is expected to interpret a stale policy_field topic as sync-only
        feedback, mirroring its existing guidance_target staleness
        handling."""
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_footprint'
        msg.twist.linear.x = float(linear_field_base[0])
        msg.twist.linear.y = float(linear_field_base[1])
        msg.twist.linear.z = float(linear_field_base[2])
        msg.twist.angular.x = float(angular_field_base[0])
        msg.twist.angular.y = float(angular_field_base[1])
        msg.twist.angular.z = float(angular_field_base[2])
        self.pub_policy_field[ctx.arm].publish(msg)

    @staticmethod
    def _compute_robot_confidence(sigma_j: np.ndarray,
                                  sigma_floor: float = 0.0) -> float:
        """C_R = -log(trace(Sigma_j*)), on the EIGENVALUE-FLOORED covariance.

        Uses the same sigma_floor as the Mahalanobis distance so both
        confidence terms see the identical regularized covariance; see
        _floored_trace for why the unfloored version diverged."""
        return -np.log(max(
            float(SharedAutonomyArbitrator._floored_trace(sigma_j, sigma_floor)),
            1e-20))

    @staticmethod
    def _regularize_covariance(sigma_j: np.ndarray, sigma_floor: float) -> np.ndarray:
        """Eigenvalue-clamped regularization: Sigma_eff = V @ diag(max(lambda_i,
        floor^2)) @ V^T, where (lambda_i, V) is Sigma_j's eigendecomposition.

        Deliberately NOT additive (Sigma_j + floor^2*I): an additive floor
        shifts EVERY eigenvalue, including large well-estimated ones, pulling
        the whole covariance toward isotropic as the floor dominates -- so a
        tube that's genuinely tight in one axis and wide in another loses
        that real anisotropic shape once regularized. Clamping only touches
        eigenvalues that are BELOW the floor; any axis with more demonstrated
        variance than the floor passes through completely unchanged, so the
        demonstrations' real per-axis shape survives regularization. floor_var
        is a numerical/physical noise floor (guards Sigma^-1 against
        exploding on an exactly- or near-zero eigenvalue), not a statement
        about acceptable tracking error -- see sigma_floor_m/_rad's parameter
        docs."""
        floor_var = max(sigma_floor ** 2, 1e-12)
        sigma_sym = 0.5 * (sigma_j + sigma_j.T)  # guard against float roundoff asymmetry
        eigvals, eigvecs = np.linalg.eigh(sigma_sym)
        clamped = np.clip(eigvals, floor_var, None)
        return eigvecs @ np.diag(clamped) @ eigvecs.T

    @classmethod
    def _compute_mahalanobis_distance(cls, x, mu_j, sigma_j, sigma_floor=0.0) -> float:
        """M_D = sqrt((x - mu_j)^T Sigma_eff^{-1} (x - mu_j)).

        Sigma_eff is Sigma_j with each eigenvalue individually floored (see
        _regularize_covariance) so a razor-thin distribution (the start and
        goal, where all demos agree) does not make Sigma^{-1} explode and
        blow M_D up on a tiny, physically-unavoidable deviation -- while
        preserving any axis that's genuinely above the floor exactly as
        demonstrated.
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

        This is now the ONLY C_R -> C_Rs mapping in the node: both the
        blending law and the haptic policy field call it, so the two cannot
        drift apart again. It replaced a plain linear map that centred the
        sigmoid on the geometric midpoint of [C_R_min, C_R_max]; this
        centers it instead on what's TYPICAL
        for the trajectory (its median C_R). For a right-skewed C_R
        distribution (median closer to C_R_min than to C_R_max -- the
        common case, since only a small tight-covariance tail near the
        start/goal pulls C_R_max up), the geometric-midpoint version places
        the 50% point at a tighter tube width than most of the trajectory
        ever reaches, pinning sigmoid(C_Rs) near 0 for the bulk of the
        motion. Centering on the median instead guarantees the 50% point
        sits exactly at the trajectory's own typical tube width, so roughly
        half the trajectory contributes above 0.25*2=0.5 of the sigmoid
        term and half below, rather than nearly all of it saturating low.
        The two segments generally have different slopes (gain/(C_R_med -
        C_R_min) vs gain/(C_R_max - C_R_med)) precisely because of that same
        skew.

        gain sets the sigmoid's STEEPNESS independent of where its center
        sits: gain=10 (the default, matching the original paper-derived
        scale) saturates sigmoid(C_Rs) within roughly the middle ~40% of
        each segment; a smaller gain (e.g. 3-5) spreads the transition
        across a wider fraction of the calibrated range for a more GRADED,
        less binary response -- see c_r_sigmoid_gain_lin/_ang."""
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

        The old controller subtracted two principal rotation vectors.  Those
        coordinates jump at +/-pi and can therefore request an almost-full
        revolution for two physically close orientations.  Quaternion
        composition followed by the logarithm is sign-invariant and always
        returns the geodesic error with magnitude <= pi.  Its spatial-frame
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
                     M_Da_prev, human_active, sigma_floor):
        """Run one arbitration channel: robot/human confidence -> alpha, plus a
        diagnostic decomposition. Returns
        (alpha, M_Da, C_R, C_H, C_Rs, C_Hs, diag), where C_Rs (scaled to
        [-gain, +gain]) and C_Hs (scaled to [0, 0.5]) are the values actually
        fed to the sigmoid/blend -- published for the plotter so the two
        confidences can be compared on their own consistent scales.

        C_R_med centers C_Rs's sigmoid on the trajectory's OWN median C_R
        (see _scale_C_R_median) instead of the [C_R_min, C_R_max] midpoint.
        When auto_calibrate_cr_bounds is false NOTHING assigns it and it
        keeps ArmContext's 0.0 dataclass default, which is the midpoint of
        the default symmetric manual bounds [-10, 10] but lies BELOW the
        entire real C_R range of any actual model (C_R = -log(trace Sigma)
        with a trace far under 1 is strongly positive, ~5..12 on the trained
        right-arm model). Every sample then maps to C_Rs >= 0 and the robot
        term saturates near its ceiling for the whole trajectory --
        _warn_cr_bounds detects exactly this and logs the measured range to
        copy in. Prefer auto_calibrate_cr_bounds. gain sets the sigmoid's
        steepness (see _scale_C_R_median / c_r_sigmoid_gain_lin/_ang).

        sigma_floor is the minimum trusted covariance EIGENVALUE for the
        Mahalanobis distance (see _regularize_covariance), so C_H does not
        collapse in the tight-covariance start/goal regions while any axis
        genuinely above the floor keeps its real (possibly anisotropic)
        shape.

        M_D/M_Da are computed EVERY call, regardless of human_active: x_r,
        mu_j, sigma_j are always valid by the time this runs (x_ref is
        seeded and tables are ready before _run_channel is ever called), and
        the geometric distance between the reference and the trajectory mean
        doesn't stop being real just because the operator paused -- x_ref
        itself is frozen while idle (v_ref_lin=0), so M_D computed against
        it is exactly as meaningful as on the last active tick. This keeps
        M_Da's running average continuous across idle gaps (resuming right
        where it left off, instead of a fabricated "perfectly on-path"
        restart) and keeps confidence_debug's C_H/C_Hs honest during idle
        stretches instead of a misleading 0.0 sentinel. human_active still
        gates alpha itself -- an idle operator gets zero extra authority
        handed to the robot regardless of C_H/C_Hs, matching 'if the
        operator stops, the assistance stops'."""
        C_R = self._compute_robot_confidence(sigma_j, sigma_floor)
        C_Rs = self._scale_C_R_median(C_R, C_R_min, C_R_max, C_R_med, gain)
        M_D = self._compute_mahalanobis_distance(x_r, mu_j, sigma_j, sigma_floor)
        M_Da = (M_Da_prev * (self.T_f - 1) + M_D) / self.T_f
        C_H = float(np.exp(-M_Da / q))
        C_Hs = self._scale_C_H(C_H)
        if human_active:
            alpha = min(self._compute_alpha(C_Rs, C_Hs), self.alpha_max)
        else:
            alpha = 0.0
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
        """Always process every configured arm so every /qp/target_state/<arm>
        command path remains alive (Section 4.1 'Per-arm command ownership').
        See the module docstring's decision rule (Section 4.2) for the exact
        ladder implemented below."""
        for arm in self.arms:
            ctx = self.contexts[arm]

            # Nothing safe to publish before the first teleop message for
            # this arm has arrived (mirrors the original single-arm node's
            # startup gate, now evaluated per arm).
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

            # Operator is not currently controlling the task-selected arm.
            # STRICT equality (Option A brief, Section 10): before the first
            # active_arm message ever arrives (self.active_arm is None), NO
            # arm may blend -- this enforces the documented invariant
            # task_assistance_arm == active_arm == arm exactly, closing a
            # startup race where blending could begin before the teleoperation
            # active-arm gate had published anything at all.
            if self.active_arm != arm:
                self._set_gate_decision(ctx, 'inactive_arm_pass_through')
                self._publish_pass_through(ctx)
                continue

            # This arm's learned skill has not produced a generalized
            # trajectory yet (base frame) / has not yet received a skill
            # activation's one-shot init (object frame).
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
            self._log_gate_snapshot(ctx)
            self._run_arbitration_for_arm(ctx)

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
        """Dispatch to the frame-specific arbitration implementation (Option
        A hybrid-frame brief, Section 6): base-frame contexts (right) run
        the original single-representation law unchanged; object-frame
        contexts (left) run the per-tick object<->base transform law. Do NOT
        add frame-condition branches inside either implementation -- keep
        the two paths separate and let this dispatch be the only place that
        distinguishes them."""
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

    def _run_base_frame_arbitration(self, ctx: ArmContext):
        """Run the full confidence-weighted blending law for a BASE-FRAME
        context (ctx.trajectory_frame == 'base') and publish the result on
        /qp/target_state/<ctx.arm>, plus the haptic guidance contract and
        diagnostics (per-arm AND legacy-unqualified mirrors). This is the
        original single-representation arbitration law, UNCHANGED by the
        Option A hybrid-frame refactor (right arm)."""
        # Seed x_ref from the current EE on the first valid tick for this arm.
        if ctx.x_ref is None:
            ctx.x_ref = ctx.ee_position.copy()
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
            ctx.M_Da_lin, human_active, self.sigma_floor_m)
        ctx.alpha_lin = alpha_lin
        assist_lin = self.spring_gain_lin * (ctx.mu_t[j_target] - ctx.x_ref)
        v_blend_lin = (1.0 - alpha_lin) * user_lin + alpha_lin * assist_lin

        # ---- ANGULAR channel ------------------------------------------------
        if ctx.has_orientation:
            (alpha_ang, ctx.M_Da_ang, C_R_ang, C_H_ang, C_Rs_ang, C_Hs_ang,
             diag_ang) = self._run_channel(
                rv_ref, ctx.mu_t_ori[j_star], ctx.sigma_t_ori[j_star],
                ctx.c_r_ang_min, ctx.c_r_ang_max, ctx.c_r_ang_med,
                self.c_r_sigmoid_gain_ang, self.q_ang,
                ctx.M_Da_ang, human_active, self.sigma_floor_rad)
            ctx.alpha_ang = alpha_ang
            q_target = rotvec_to_quaternion(ctx.mu_t_ori[j_target], ctx.q0_nom)
            assist_ang = self.spring_gain_ang * self._shortest_spatial_rotation_error(
                q_target, ctx.q_ref)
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

        self._publish_guidance_target(ctx, j_target, assist_lin, assist_ang)
        self._compute_and_publish_base_frame_policy_field(ctx)

        # ---- diagnostics: per-arm topics ALWAYS, legacy unqualified topics
        # mirror whichever arm is CURRENTLY BLENDING (there is at most one,
        # by construction of the gating in _timer_callback). --------------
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
            if ctx.has_orientation and ctx.mu_t_ori is not None:
                q_target = rotvec_to_quaternion(ctx.mu_t_ori[j_target], ctx.q0_nom)
            else:
                q_target = ctx.q_ref
            self._publish_debug_markers(ctx, ctx.mu_t[j_star], ctx.mu_t[j_target], q_target)

    def _compute_and_publish_base_frame_policy_field(self, ctx: ArmContext) -> None:
        """Compute and publish the haptic TUNNEL policy field for a
        BASE-FRAME context. Called from _run_base_frame_arbitration ONLY,
        i.e. only once every early-return gate in _timer_callback (task
        assistance, active arm, tables ready, grasp autonomy) has already
        passed for this tick -- matching _publish_guidance_target's existing
        startup/invalid-state behavior: nothing is published for this arm on
        any tick where this method is not reached.

        Computed EXCLUSIVELY from ctx.human_target (the raw operator target
        pose+twist), never ctx.x_ref -- see policy_field.py's module
        docstring for why this independence from the blending phase matters.
        The tunnel is FREE along the trajectory's twist direction at the
        CURRENT nearest point j* (NOT j*+lookahead), and resistive
        perpendicular/backward (see compute_tunnel_field)."""
        if ctx.human_target is None:
            return
        operator_position_base = np.array([
            ctx.human_target.pose.position.x,
            ctx.human_target.pose.position.y,
            ctx.human_target.pose.position.z])
        operator_velocity_base = np.array([
            ctx.human_target.twist.linear.x,
            ctx.human_target.twist.linear.y,
            ctx.human_target.twist.linear.z])

        j_policy = self._find_policy_nearest_point(ctx, operator_position_base, ctx.mu_t)
        # Tangent at the CURRENT nearest point j* (the direction of the
        # trajectory's own twist here) -- deliberately NOT j*+lookahead: the
        # tunnel's "free" direction is where the trajectory is going right
        # now, not where the assistive spring pulls x_ref.
        tangent, _progress_speed = trajectory_tangent_and_speed(
            ctx.mu_t, j_policy, self.dt, self.policy_tangent_half_window, ctx.n_active)
        near_position = ctx.mu_t[j_policy]
        normal_displacement = normal_error(operator_position_base, near_position, tangent)

        # Confidence scales the wall strength (with a floor -- see
        # compute_tunnel_field); always computed now that the walls
        # themselves are confidence-modulated.
        robot_confidence = self._robot_confidence_scalar(
            ctx.sigma_t[j_policy], ctx.c_r_lin_min, ctx.c_r_lin_max,
            ctx.c_r_lin_med, self.c_r_sigmoid_gain_lin, self.sigma_floor_m)

        policy_linear_base = compute_tunnel_field(
            tangent=tangent,
            operator_velocity=operator_velocity_base,
            normal_displacement=normal_displacement,
            lateral_damping_gain=self.policy_lateral_damping_gain,
            backward_damping_gain=self.policy_backward_damping_gain,
            robot_confidence=robot_confidence,
            confidence_floor=self.policy_confidence_floor,
            max_field_magnitude=self.policy_max_field_magnitude)

        policy_angular_base = np.zeros(3)  # linear only for now

        ctx.policy_field_linear_base = policy_linear_base
        ctx.policy_field_angular_base = policy_angular_base
        self._publish_policy_field(ctx, policy_linear_base, policy_angular_base)

    # ------------------------------------------------------------------
    # Option A hybrid-frame: OBJECT-FRAME arbitration (brief Section 7)
    # ------------------------------------------------------------------
    def _run_object_frame_arbitration(self, ctx: ArmContext):
        """Run the confidence-weighted blending law for an OBJECT-FRAME
        context (ctx.trajectory_frame == 'object') and publish the result on
        /qp/target_state/<ctx.arm>. x_ref/q_ref remain BASE-FRAME quantities
        throughout (they are what is published to the QP); every tick:

          1. Validate the live held-object anchor (7.1). On failure, degrade
             to alpha=0 pass-through with no stale guidance -- never block,
             never regenerate the trajectory.
          2. Transform the current base-frame reference into the object
             frame (7.2).
          3. Compute phase (j*) and confidence THERE, against the cached
             object-relative tables (7.3).
          4. Transform the selected look-ahead target back to base (7.4).
          5. Compute the spring + bounded anchor-motion feedforward, in the
             base frame (7.5).
          6. Blend and integrate exactly like the base-frame path (7.6)."""
        if ctx.x_ref is None:
            ctx.x_ref = ctx.ee_position.copy()
            ctx.q_ref = (ctx.ee_quaternion.copy()
                        if ctx.ee_quaternion is not None
                        else np.array([0.0, 0.0, 0.0, 1.0]))
            self.get_logger().info(
                f"[{ctx.arm}] x_ref seeded from the current EE pose (object-frame arbitration).")

        # ---- 7.1: validate the live anchor -----------------------------------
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

        # ---- 7.2: transform the reference into the object frame -------------
        x_ref_object = R_BO.inv().apply(ctx.x_ref - p_BO)
        rv_ref_object = None
        if ctx.has_orientation and ctx.q0_object is not None:
            # q_ref_object = inverse(q_base_object_live) * q_ref_base, then its
            # rotation vector relative to q0_object (matches the
            # ctx.mu_t_ori_object convention -- see _build_object_relative_tables).
            q_ref_object = _quat_multiply(_quat_conjugate(ctx.object_orientation), ctx.q_ref)
            q_rel = _quat_multiply(_quat_conjugate(ctx.q0_object), q_ref_object)
            rv_ref_object = _quat_to_rotvec(q_rel)

        # ---- 7.3: phase + confidence search in the OBJECT frame -------------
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

        # ---- 7.4: transform the selected target back to base ----------------
        target_object = ctx.mu_t_object[j_target]
        target_base = p_BO + R_BO.apply(target_object)
        near_object = ctx.mu_t_object[j_star]
        near_base = p_BO + R_BO.apply(near_object)

        if ctx.has_orientation and ctx.mu_t_ori_object is not None and ctx.q0_object is not None:
            q_target_object = rotvec_to_quaternion(ctx.mu_t_ori_object[j_target], ctx.q0_object)
            q_target_base = _quat_multiply(ctx.object_orientation, q_target_object)
        else:
            q_target_base = ctx.q_ref

        # ---- 7.5: assistance computed in the BASE frame ----------------------
        sigma_lin_object = ctx.sigma_t_object[j_star]
        sigma_lin_base = R_BO.as_matrix() @ sigma_lin_object @ R_BO.as_matrix().T

        (alpha_lin, ctx.M_Da_lin, C_R_lin, C_H_lin, C_Rs_lin, C_Hs_lin,
         diag_lin) = self._run_channel(
            x_ref_object, near_object, sigma_lin_object,
            ctx.c_r_lin_min, ctx.c_r_lin_max, ctx.c_r_lin_med,
            self.c_r_sigmoid_gain_lin, self.q_lin,
            ctx.M_Da_lin, human_active, self.sigma_floor_m)
        alpha_lin = self._scale_alpha_for_tracking_speed(alpha_lin, ctx, linear=True)
        ctx.alpha_lin = alpha_lin

        spring_linear_base = self.spring_gain_lin * (target_base - ctx.x_ref)
        anchor_feedforward_linear = self._object_feedforward_linear(ctx, target_base, p_BO)
        assist_lin = spring_linear_base + anchor_feedforward_linear
        v_blend_lin = (1.0 - alpha_lin) * user_lin + alpha_lin * assist_lin

        if ctx.has_orientation and rv_ref_object is not None and ctx.mu_t_ori_object is not None:
            sigma_ang_object = ctx.sigma_t_ori_object[j_star]
            sigma_ang_base = R_BO.as_matrix() @ sigma_ang_object @ R_BO.as_matrix().T
            (alpha_ang, ctx.M_Da_ang, C_R_ang, C_H_ang, C_Rs_ang, C_Hs_ang,
             diag_ang) = self._run_channel(
                rv_ref_object, ctx.mu_t_ori_object[j_star], sigma_ang_object,
                ctx.c_r_ang_min, ctx.c_r_ang_max, ctx.c_r_ang_med,
                self.c_r_sigmoid_gain_ang, self.q_ang,
                ctx.M_Da_ang, human_active, self.sigma_floor_rad)
            alpha_ang = self._scale_alpha_for_tracking_speed(alpha_ang, ctx, linear=False)
            ctx.alpha_ang = alpha_ang

            # Correct orientation along the shortest SO(3) path in the BASE
            # frame.  Subtracting principal object-frame rotation vectors can
            # cross their +/-pi branch and request a full wrist roll.
            relative_omega_base = (
                self.spring_gain_ang
                * self._shortest_spatial_rotation_error(q_target_base, ctx.q_ref))
            anchor_feedforward_angular = self._object_feedforward_angular(ctx)
            assist_ang = relative_omega_base + anchor_feedforward_angular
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

        # ---- 7.6: blend and integrate in the BASE frame ----------------------
        ctx.x_ref = ctx.x_ref + v_ref_lin * self._dt_loop
        ctx.q_ref = self._integrate_quaternion(ctx.q_ref, v_ref_ang, self._dt_loop)
        self._publish_reference(ctx, v_ref_lin, v_ref_ang)

        # ---- Section 8: guidance target / covariance / RViz, all published
        # in base_footprint even though the stored trajectory is object-relative.
        self._publish_guidance_target(
            ctx, j_target, assist_lin, assist_ang,
            target_position_base=target_base, q_target_base=q_target_base,
            sigma_lin_base=sigma_lin_base, sigma_ang_base=sigma_ang_base)
        self._compute_and_publish_object_frame_policy_field(ctx, R_BO, p_BO)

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

        # RViz debug markers -- transform the object-relative near/target
        # points into base_footprint first (right markers are unaffected;
        # they are built directly in base frame by the base-frame path).
        ctx.marker_tick += 1
        if ctx.marker_tick % self._marker_decim == 0:
            self._publish_debug_markers(ctx, near_base, target_base, q_target_base)

    def _compute_and_publish_object_frame_policy_field(
            self, ctx: ArmContext, R_BO: Rotation, p_BO: np.ndarray) -> None:
        """Compute and publish the dedicated haptic trajectory-flow policy
        field for an OBJECT-FRAME context (TRIAGo Trajectory-Flow
        Policy-Field Guidance handoff, Section 6.8). Called from
        _run_object_frame_arbitration ONLY, AFTER the live-anchor validation
        early-return, so this method (and therefore
        /arbitrator/policy_field/<arm>) is never reached while the anchor is
        invalid -- matching _publish_guidance_target's existing behavior for
        this context.

        Mirrors _compute_and_publish_base_frame_policy_field's structure,
        but transforms the raw operator target pose AND velocity from base
        into the LIVE object frame first, computes the tunnel field entirely
        in object coordinates against ctx.mu_t_object/sigma_t_object, then
        rotates the resulting field vector back to base_footprint
        (R_BO.apply(...)) -- rotation-only, no anchor-position offset, since
        a field is a direction/velocity, not a point.

        policy_field.include_anchor_feedforward (default false): when true,
        the operator's tracked motion RELATIVE TO THE HELD OBJECT is used
        (the object's own linear velocity is subtracted before transforming
        into the object frame), so moving along with a translating object
        feels free rather than being resisted as lateral drift. The
        autonomous blending path's object-motion feedforward
        (object_feedforward_enabled) is a separate mechanism, unaffected
        either way. NOTE: the shipped position-and-orientation left model and
        this object-frame path still require a supervised live-hardware
        validation run."""
        if ctx.human_target is None:
            return
        operator_position_base = np.array([
            ctx.human_target.pose.position.x,
            ctx.human_target.pose.position.y,
            ctx.human_target.pose.position.z])
        operator_velocity_base = np.array([
            ctx.human_target.twist.linear.x,
            ctx.human_target.twist.linear.y,
            ctx.human_target.twist.linear.z])
        if self.policy_include_anchor_feedforward:
            operator_velocity_base = operator_velocity_base - ctx.object_linear_velocity

        operator_position_object = R_BO.inv().apply(operator_position_base - p_BO)
        operator_velocity_object = R_BO.inv().apply(operator_velocity_base)

        j_policy = self._find_policy_nearest_point(
            ctx, operator_position_object, ctx.mu_t_object)
        tangent, _progress_speed = trajectory_tangent_and_speed(
            ctx.mu_t_object, j_policy, self.dt, self.policy_tangent_half_window, ctx.n_active)
        near_position_object = ctx.mu_t_object[j_policy]
        normal_displacement_object = normal_error(
            operator_position_object, near_position_object, tangent)

        robot_confidence = self._robot_confidence_scalar(
            ctx.sigma_t_object[j_policy], ctx.c_r_lin_min, ctx.c_r_lin_max,
            ctx.c_r_lin_med, self.c_r_sigmoid_gain_lin, self.sigma_floor_m)

        policy_relative_object = compute_tunnel_field(
            tangent=tangent,
            operator_velocity=operator_velocity_object,
            normal_displacement=normal_displacement_object,
            lateral_damping_gain=self.policy_lateral_damping_gain,
            backward_damping_gain=self.policy_backward_damping_gain,
            robot_confidence=robot_confidence,
            confidence_floor=self.policy_confidence_floor,
            max_field_magnitude=self.policy_max_field_magnitude)

        policy_linear_base = R_BO.apply(policy_relative_object)
        policy_angular_base = np.zeros(3)  # linear only for now

        ctx.policy_field_linear_base = policy_linear_base
        ctx.policy_field_angular_base = policy_angular_base
        self._publish_policy_field(ctx, policy_linear_base, policy_angular_base)

    def _object_feedforward_linear(self, ctx: ArmContext, target_base: np.ndarray,
                                   p_BO: np.ndarray) -> np.ndarray:
        """Bounded object-anchor linear feedforward (brief Section 7.5):
            v_target = v_object + omega_object x offset
        where offset is the vector from the object's tracked origin to the
        selected base-frame target. Returns zero if
        object_feedforward_enabled is false or the object's twist estimate
        is stale (brief Section 11: a stale twist must not silently inject a
        stale feedforward)."""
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
        """Bounded object-anchor angular feedforward (brief Section 7.5):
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
        (and exceeds) the configured trackable-speed limit (brief Section 11:
        "velocity above tracking limit: smoothly reduce assistance"), rather
        than gating outright like the validity/staleness checks in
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

    def _publish_debug_markers(self, ctx: ArmContext, x_near, x_target, q_target):
        """Publish RViz markers for ctx's arbitration state:
          * Yellow translucent gripper at x_ref (the reference the QP tracks).
          * Blue translucent gripper at x_target (the look-ahead attractor on the
            learned trajectory that the assistive spring pulls toward).
          * Cyan arrow from x_ref to x_target (assist direction + magnitude).
        Published on /rviz/arbitrator_<arm>."""
        stamp = self.get_clock().now().to_msg()
        frame_id = "base_footprint"
        namespace = f"arbitrator_{ctx.arm}"
        markers = []

        q_ref = np.asarray(ctx.q_ref, dtype=float)
        q_ref /= max(float(np.linalg.norm(q_ref)), 1e-12)
        markers += self._gripper_markers(
            ctx.x_ref, q_ref, id_offset=0,
            rgba=(0.0, 1.0, 0.0, 0.65),
            frame_id=frame_id, namespace=namespace, stamp=stamp)

        q_tgt = np.asarray(q_target, dtype=float)
        q_tgt /= max(float(np.linalg.norm(q_tgt)), 1e-12)
        markers += self._gripper_markers(
            x_target, q_tgt, id_offset=10,
            rgba=(0.2, 0.4, 1.0, 0.65),
            frame_id=frame_id, namespace=namespace, stamp=stamp)

        arrow = Marker()
        arrow.header.frame_id = frame_id
        arrow.header.stamp = stamp
        arrow.ns = namespace
        arrow.id = 20
        arrow.type = Marker.ARROW
        arrow.action = Marker.ADD
        arrow.pose.orientation.w = 1.0
        arrow.points = [
            Point(x=float(ctx.x_ref[0]), y=float(ctx.x_ref[1]), z=float(ctx.x_ref[2])),
            Point(x=float(x_target[0]), y=float(x_target[1]), z=float(x_target[2])),
        ]
        arrow.scale.x = 0.008
        arrow.scale.y = 0.02
        arrow.scale.z = 0.03
        arrow.color = ColorRGBA(r=0.0, g=0.9, b=1.0, a=0.9)
        markers.append(arrow)

        self.pub_markers[ctx.arm].publish(MarkerArray(markers=markers))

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
