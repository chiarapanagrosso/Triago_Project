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
  * active_arm (Haption input strategy, active_arm_topic, default
    'virtuose/active_arm'): which arm the OPERATOR is currently controlling.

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

  3. assistive_twist -- a spring that pulls x_ref onto the desired path:
         assistive_twist = K * (x_near - x_ref)
     (full vector toward the nearest point; K = spring_gain_*).

  4. alpha -- the arbitration weight, computed from the robot confidence
     C_R = -log(trace(Sigma_j*)) and the human confidence
     C_H = exp(-M_Da/q) evaluated at the SAME nearest point j* and with the
     Mahalanobis distance of x_ref relative to N(mu_t[j*], Sigma_t[j*]).
     Unchanged from the paper:
         C_Rs   = scale(C_R) in [-10, 10]
         C_Hs   = 0.5 * (1 - C_H)          (0 when on-path, 0.5 when off-path)
         alpha  = 0.5 * sigmoid(C_Rs) + C_Hs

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
GENERALIZATION DEPENDENCY (kept, now per-arm)
--------------------------------------------------------------------------
The desired path (mu_t / Sigma_t) is NOT the raw offline nominal. It is the
trajectory GENERALIZED to the live start and the actual (possibly perception-
/grasp-derived) goal, broadcast by that arm's prodmp_reference_generator on
/prodmp/generalization/<arm> (latched). Each arm's context's arbitration
no-ops until ITS OWN broadcast arrives, then rebuilds that context's
mu_t/Sigma_t from it so arbitration tracks exactly the path shown in RViz. A
generalization update for one arm NEVER touches the other arm's context.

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
  * generalization_topic (/prodmp/generalization/<arm>, Float64MultiArray,
        LATCHED) -- one subscription per arm, rebuilds ONLY that context's
        generalized trajectory tables.
  * blended_target_topic (/qp/target_state/<arm>, QpTarget) -- one publisher
        per arm; this node is the SOLE publisher on both topics while
        teleop.mode='shared' is active, for BOTH arms, at all times.
  * assistance_arm_topic (/handover/assistance_arm, String, TRANSIENT_LOCAL)
        -- the task-lifecycle assistance selector (see module docstring).
  * active_arm_topic     (virtuose/active_arm, String) -- the Haption
        runtime gate (see module docstring). Kept as a single subscription;
        NOT the task-phase source of truth.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, HistoryPolicy

from geometry_msgs.msg import Point, Vector3
from std_msgs.msg import ColorRGBA, Float64, Float64MultiArray, String
from triago_qp_msgs.msg import QpState, QpTarget
from triago_cbf_msgs.msg import GraspStateUpdate
from visualization_msgs.msg import Marker, MarkerArray

from prodmp_processing.prodmp_core import ProDMP, ProDMPConfig, required_settle_time
from prodmp_processing.prodmp_extractor import (
    _quat_conjugate, _quat_multiply, _quat_to_rotvec,
    rotvec_rate_to_angular_velocity, rotvec_to_quaternion)


# Valid values for the guidance_mode parameter (see module docstring).
_BLENDING_MODES = ('blending_only', 'haptic_and_blending')
_ALL_MODES = ('haptic_only',) + _BLENDING_MODES

_VALID_ASSISTANCE_VALUES = ('right', 'left', 'none')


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

    # --- Generalized trajectory (rebuilt on this arm's broadcast) --------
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
    last_generalization: Optional[list] = None  # dedupe latched re-deliveries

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
    M_Da_lin: float = 0.0
    M_Da_ang: float = 0.0
    alpha_lin: float = 0.0
    alpha_ang: float = 0.0

    # Per-arm calibrated C_R scaling bounds. Seeded from the shared
    # C_R_*_min/max parameters, then independently recalibrated per rebuild
    # if auto_calibrate_cr_bounds is set -- a left-arm rebuild must NEVER
    # overwrite the right arm's calibrated bounds (this was the risk the
    # handoff's "state contamination" row calls out, generalized to bounds).
    c_r_lin_min: float = -10.0
    c_r_lin_max: float = 10.0
    c_r_ang_min: float = -10.0
    c_r_ang_max: float = 10.0

    # Bookkeeping (per-arm throttling/dedupe, previously node-level statics).
    marker_tick: int = 0
    j_log_counter: int = 0
    warned_no_tables: bool = False


class SharedAutonomyArbitrator(Node):
    """Own both left and right QP command outputs from one process.

    Maintains one ArmContext per configured arm (see module docstring). Runs
    the confidence-weighted blending law for at most one arm per tick,
    selected by task_assistance_arm (task lifecycle) AND active_arm
    (Haption runtime gate) agreeing; every other arm/combination is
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

        # --- Task-assistance / Haption-active-arm gating ---------------------
        self.task_assistance_arm = self.initial_assistance_arm
        self.active_arm: Optional[str] = None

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
            self.create_subscription(
                Float64MultiArray, f'/prodmp/generalization/{arm}',
                (lambda msg, a=arm: self._generalization_callback(a, msg)), gen_qos)

            self.pub_blended[arm] = self.create_publisher(
                QpTarget, f'/qp/target_state/{arm}', 10)
            self.pub_guidance_target[arm] = self.create_publisher(
                QpTarget, f'/arbitrator/guidance_target/{arm}', 10)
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
        self.sub_active_arm = self.create_subscription(
            String, self.active_arm_topic, self._active_arm_callback, 10)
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
        # ProDMP model (must match the trained/extracted model for EACH arm;
        # arm-specific model FILES are still per-arm via <data_dir>/<arm>/...).
        self.declare_parameter('data_dir', '/tmp/prodmp_data')
        self.declare_parameter('output_filename', 'prodmp_extracted_data')
        self.declare_parameter('alpha_z', 30.0)
        self.declare_parameter('alpha_s', 4.0)
        self.declare_parameter('num_basis', 700)
        self.declare_parameter('basis_width', 1.0)
        self.declare_parameter('dt', 0.1)

        # Which arms this single node owns a context for. Order does not
        # matter; both are processed every tick regardless of order.
        self.declare_parameter('arms', ['right', 'left'])
        # Which arm the task coordinator selects at STARTUP, before its
        # first publish is received (typically 'right': the giver's pick
        # approach is assisted first in the handover task).
        self.declare_parameter('initial_assistance_arm', 'right')
        self.declare_parameter('assistance_arm_topic', '/handover/assistance_arm')

        # Shared topics.
        self.declare_parameter('ee_state_topic', '/qp_debug/ee_real')
        self.declare_parameter('active_arm_topic', 'virtuose/active_arm')

        # Behaviour.
        self.declare_parameter('rate_hz', 200.0)
        self.declare_parameter('human_input_timeout_s', 0.2)
        # Minimum device speed [m/s or rad/s] to be considered "active". Below
        # it the operator is idle: alpha=0 and user_twist=0, so v_blend=0 and
        # x_ref freezes -- if the operator stops, the assistance stops.
        self.declare_parameter('human_velocity_deadband', 0.005)

        # Confidence / arbitration tuning (independent per channel, shared
        # across both arm contexts).
        self.declare_parameter('q_lin', 15.0)
        self.declare_parameter('q_ang', 15.0)
        self.declare_parameter('T_f', 20)
        self.declare_parameter('C_R_lin_min', -5.0)
        self.declare_parameter('C_R_lin_max', 5.0)
        self.declare_parameter('C_R_ang_min', -5.0)
        self.declare_parameter('C_R_ang_max', 5.0)
        # If true, IGNORE the C_R_*_min/max above and set them online, PER
        # ARM CONTEXT, every time that context's trajectory tables are
        # (re)built, to the actual per-trajectory min/max of
        # C_R = -log(trace Sigma). See ArmContext.c_r_lin_min etc.
        self.declare_parameter('auto_calibrate_cr_bounds', True)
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
        # minimum tube std the metric will trust. Sigma_eff = Sigma + floor^2*I,
        # so a razor-thin covariance at the start/goal cannot blow M_D up on a
        # tiny deviation and collapse C_H (which would spuriously saturate
        # alpha). sigma_floor_m in meters, sigma_floor_rad in radians.
        self.declare_parameter('sigma_floor_m', 0.01)          # ~1 cm
        self.declare_parameter('sigma_floor_rad', 0.1745)      # ~10 deg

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
        self.declare_parameter('lookahead_steps', 5)
        # Half-width (in trajectory samples) of the windowed nearest-point
        # search around the previous index. Restricting the search keeps j* from
        # teleporting to a far part of the path (notably the start), which would
        # otherwise let the look-ahead spring drag x_ref backward. Large enough
        # to cover the operator's per-tick progress; the first search after a
        # (re)seed is global regardless.
        self.declare_parameter('nearest_search_window', 20)
        # Per-sample motion below this [m] marks the trajectory as SETTLED. The
        # active trajectory ends at the last sample moving more than this; the
        # converged settle tail beyond it is excluded from the nearest-point
        # search (it is a large cluster of near-identical goal points that makes
        # the search degenerate and causes j* to run away to an extreme).
        self.declare_parameter('settle_motion_tol_m', 1e-4)
        # If true, clamp j* monotone non-decreasing (never rewinds). Hard
        # guarantee that the assist target only ever moves forward along the
        # path. Default false: j* may follow the operator locally backward
        # within the window (the windowed search already prevents jump-backs to
        # the start), which feels less like the assist fighting a deliberate
        # retreat.
        self.declare_parameter('phase_forward_only', False)

        # Maximum robot authority in [0, 1]. alpha is capped at this so the
        # operator always keeps (1 - alpha_max) authority. Prevents the
        # low-covariance start/goal regions from saturating alpha to 1 and
        # locking the operator out. Set 1.0 to disable the cap.
        self.declare_parameter('alpha_max', 1.0)

        # Guidance mode (see module docstring). Set from the launch file.
        self.declare_parameter('guidance_mode', 'blending_only')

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

        self.ee_state_topic = gp('ee_state_topic').get_parameter_value().string_value
        self.active_arm_topic = gp('active_arm_topic').get_parameter_value().string_value

        self.rate_hz = gp('rate_hz').get_parameter_value().double_value
        self.human_input_timeout_s = gp('human_input_timeout_s').get_parameter_value().double_value
        self.human_velocity_deadband = gp('human_velocity_deadband').get_parameter_value().double_value

        self.q_lin = gp('q_lin').get_parameter_value().double_value
        self.q_ang = gp('q_ang').get_parameter_value().double_value
        self.T_f = gp('T_f').get_parameter_value().integer_value
        self._c_r_lin_min_default = gp('C_R_lin_min').get_parameter_value().double_value
        self._c_r_lin_max_default = gp('C_R_lin_max').get_parameter_value().double_value
        self._c_r_ang_min_default = gp('C_R_ang_min').get_parameter_value().double_value
        self._c_r_ang_max_default = gp('C_R_ang_max').get_parameter_value().double_value
        self.auto_calibrate_cr_bounds = gp('auto_calibrate_cr_bounds').get_parameter_value().bool_value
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
            f"mu_w shape={mu_w.shape}, has_orientation={has_orientation}")

        return ArmContext(
            arm=arm,
            mu_w=mu_w, sigma_w=sigma_w, tau_avg=tau_avg, y0_nom=y0_nom, g_nom=g_nom,
            has_orientation=has_orientation,
            mu_w_ori=mu_w_ori, sigma_w_ori=sigma_w_ori, q0_nom=q0_nom, g_ori_nom=g_ori_nom,
            gen_start=np.array(y0_nom, dtype=float),
            current_goal=np.array(g_nom, dtype=float),
            current_g_ori=(np.array(g_ori_nom, dtype=float) if has_orientation else np.zeros(3)),
            gen_tau=tau_avg,
            c_r_lin_min=self._c_r_lin_min_default, c_r_lin_max=self._c_r_lin_max_default,
            c_r_ang_min=self._c_r_ang_min_default, c_r_ang_max=self._c_r_ang_max_default,
        )

    @staticmethod
    def _cr_min_max(sigma_t, tau, dt):
        """Return (lo, hi) of C_R = -log(trace Sigma) over the ACTIVE portion
        of the trajectory (excludes the settle tail beyond tau). The settle tail
        has near-zero covariance → extreme C_R → stretches the scale so the
        useful portion is compressed to the bottom. Capping at the tau-boundary
        keeps the range representative of the actual motion."""
        n_active = max(1, int(tau / dt))
        n_active = min(n_active, sigma_t.shape[0])
        sigma_active = sigma_t[:n_active]
        traces = np.clip(np.trace(sigma_active, axis1=1, axis2=2), 1e-20, None)
        cr = -np.log(traces)
        lo, hi = float(np.min(cr)), float(np.max(cr))
        if hi - lo < 1e-6:
            hi = lo + 1e-6
        return lo, hi

    def _calibrate_cr_bounds(self, ctx: ArmContext):
        """Set THIS CONTEXT's C_R scaling bounds to its own trajectory's
        actual robot-confidence range (active portion only). Runs every time
        this arm's tables are (re)built. Never touches another context's
        bounds. Set auto_calibrate_cr_bounds:=false to keep the manually
        configured C_R_*_min/max instead."""
        ctx.c_r_lin_min, ctx.c_r_lin_max = self._cr_min_max(ctx.sigma_t, ctx.gen_tau, self.dt)
        if ctx.has_orientation and ctx.sigma_t_ori is not None:
            ctx.c_r_ang_min, ctx.c_r_ang_max = self._cr_min_max(ctx.sigma_t_ori, ctx.gen_tau, self.dt)
        self.get_logger().info(
            f"[C_R auto-calibrate:{ctx.arm}] linear bounds set to "
            f"[{ctx.c_r_lin_min:.2f}, {ctx.c_r_lin_max:.2f}], angular "
            f"[{ctx.c_r_ang_min:.2f}, {ctx.c_r_ang_max:.2f}] (active portion "
            f"only, settle tail excluded).")

    def _report_confidence_range(self, ctx: ArmContext):
        """Log the min/median/max of C_R over ctx's trajectory and flag when
        the configured bounds fail to bracket it (=> alpha saturated)."""
        def _range(sigma_t):
            traces = np.clip(np.trace(sigma_t, axis1=1, axis2=2), 1e-20, None)
            cr = -np.log(traces)
            return float(np.min(cr)), float(np.median(cr)), float(np.max(cr))

        lo, med, hi = _range(ctx.sigma_t)
        self.get_logger().info(
            f"[C_R range:{ctx.arm}] linear: min={lo:.2f}, median={med:.2f}, max={hi:.2f} "
            f"| configured bounds=[{ctx.c_r_lin_min}, {ctx.c_r_lin_max}]")
        if ctx.c_r_lin_max <= lo or ctx.c_r_lin_min >= hi:
            self.get_logger().warn(
                f"[C_R range:{ctx.arm}] linear bounds do NOT overlap the real C_R range -> "
                f"alpha is pinned. Set C_R_lin_min/max to about [{lo:.1f}, {hi:.1f}].")
        if ctx.has_orientation and ctx.sigma_t_ori is not None:
            loa, meda, hia = _range(ctx.sigma_t_ori)
            self.get_logger().info(
                f"[C_R range:{ctx.arm}] angular: min={loa:.2f}, median={meda:.2f}, max={hia:.2f} "
                f"| configured bounds=[{ctx.c_r_ang_min}, {ctx.c_r_ang_max}]")

    # ------------------------------------------------------------------
    # Goal-generalization: (re)build one arm context's trajectory tables
    # ------------------------------------------------------------------
    def _generalization_callback(self, arm: str, msg: Float64MultiArray):
        """Rebuild arm's generalized trajectory tables from ITS OWN reference
        generator's broadcast. Layout (>=10 floats): start_pos(3), goal(3),
        g_ori_rotvec(3), tau(1), [has_orientation(1)], [preserve_state(1)].
        Identical consecutive broadcasts (comparing only the first 10 floats)
        are ignored so a latched re-delivery does not reset x_ref.

        preserve_state (12th float, optional, defaults to 0.0/False when
        absent for backward compatibility with senders that only publish the
        original 10/11-float layout): when 1.0, this broadcast is a LIVE
        RETARGET of a goal that is continuously tracking a moving anchor
        rather than a fresh skill (re)initialization. _rebuild_tables must
        NOT reset x_ref/q_ref/j_prev/alpha/M_Da in that case -- doing so on
        every tracked-object pose update would repeatedly restart
        arbitration state for a continuously-moving goal."""
        ctx = self.contexts[arm]
        data = list(msg.data)
        if len(data) < 10:
            self.get_logger().warn(
                f"[{arm}] Ignoring malformed generalization broadcast (len={len(data)}, "
                f"expected >= 10).")
            return
        if ctx.last_generalization is not None and np.allclose(
                np.array(data[:10]), np.array(ctx.last_generalization[:10]), atol=1e-9):
            return

        preserve_state = bool(len(data) > 11 and data[11] > 0.5)

        log_msg = (
            f"[{arm}][j* DEBUG] Generalization callback ACCEPTED (new data). "
            f"data[:10]={np.round(data[:10], 4)}. "
            f"preserve_state={preserve_state}. "
            f"Previous={'None' if ctx.last_generalization is None else np.round(ctx.last_generalization[:10], 4)}. "
            f"{'x_ref/_j_prev PRESERVED (live retarget).' if preserve_state else 'This will reset x_ref and _j_prev!'}"
        )
        if preserve_state:
            self.get_logger().info(log_msg)
        else:
            self.get_logger().error(log_msg)

        start_pos = np.array(data[0:3], dtype=float)
        goal_pos = np.array(data[3:6], dtype=float)
        g_ori = np.array(data[6:9], dtype=float)
        tau = float(data[9]) if data[9] > 1e-6 else float(ctx.tau_avg)

        ctx.last_generalization = data
        self._rebuild_tables(ctx, start_pos, goal_pos, g_ori, tau, preserve_state=preserve_state)

    def _rebuild_tables(self, ctx: ArmContext, start_pos, goal_pos, g_ori, tau,
                        preserve_state: bool = False):
        """(Re)build ctx.mu_t / ctx.sigma_t (and orientation equivalents) for
        the GENERALIZED trajectory, matching that arm's reference generator's
        rollout so arbitration tracks the same path drawn in RViz. Operates
        EXCLUSIVELY on ctx; never touches another arm's context.

        preserve_state=True skips resetting x_ref/q_ref/j_prev/alpha/M_Da:
        the trajectory TABLES are still rebuilt (the mean path itself has
        moved with the object), but arbitration continuity across the
        update is preserved -- the operator keeps their current authority
        state and j* keeps tracking locally."""
        settle = required_settle_time(self.alpha_s, tau, 1e-4)
        n_steps = int((tau + settle) / self.dt) + 1

        _, ctx.mu_t, ctx.sigma_t = self.core.generalized_trajectory_distribution(
            ctx.mu_w, ctx.sigma_w, start_pos, goal_pos,
            ctx.y0_nom, ctx.g_nom, tau, n_steps=n_steps)

        if ctx.has_orientation:
            _, ctx.mu_t_ori, ctx.sigma_t_ori = self.core.trajectory_distribution(
                ctx.mu_w_ori, ctx.sigma_w_ori, np.zeros(3), g_ori,
                tau, n_steps=n_steps)
        else:
            ctx.mu_t_ori = None
            ctx.sigma_t_ori = None

        ctx.gen_start = start_pos
        ctx.current_goal = goal_pos
        ctx.current_g_ori = g_ori if ctx.has_orientation else np.zeros(3)
        ctx.gen_tau = tau
        ctx.n_traj = ctx.mu_t.shape[0]

        seg = np.linalg.norm(np.diff(ctx.mu_t, axis=0), axis=1)  # (N-1,)
        moving = np.where(seg > self.settle_motion_tol_m)[0]
        ctx.n_active = int(moving[-1]) + 2 if moving.size else ctx.n_traj
        ctx.n_active = max(2, min(ctx.n_traj, ctx.n_active))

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
        ctx.tables_ready = True

        if self.auto_calibrate_cr_bounds:
            self._calibrate_cr_bounds(ctx)

        self.get_logger().info(
            f"[{ctx.arm}] Rebuilt GENERALIZED trajectory: {ctx.n_traj} points "
            f"(active={ctx.n_active}, settle tail={ctx.n_traj - ctx.n_active} "
            f"excluded from search), tau={tau:.2f}s, "
            f"start={np.round(start_pos, 3)}, goal={np.round(goal_pos, 3)}, "
            f"preserve_state={preserve_state}. Arbitration now tracks the "
            f"goal-generalized path.")
        self._report_confidence_range(ctx)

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
        self.active_arm = msg.data

    def _assistance_arm_callback(self, msg: String):
        value = str(msg.data).strip().lower()
        if value not in _VALID_ASSISTANCE_VALUES:
            self.get_logger().warn(
                f"Ignoring unknown assistance_arm value '{msg.data}'; expected one of "
                f"{_VALID_ASSISTANCE_VALUES}.")
            return
        if value != self.task_assistance_arm:
            self.get_logger().info(
                f"Task assistance arm changed: '{self.task_assistance_arm}' -> '{value}'.")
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
                f"Grasp active on '{msg.arm}' (phase={msg.grasp_phase}): "
                f"arbitration PAUSED for this arm, passing through to QP.")
        elif not ctx.grasp_active and was_active:
            # Grasp finished/released: reseed x_ref from where the arm ended up
            # so we resume blending from the current position, not from where we
            # left off before the grasp. Only THIS context is reseeded.
            ctx.x_ref = None
            ctx.q_ref = None
            ctx.j_prev = None
            self.get_logger().info(
                f"Grasp released on '{msg.arm}' (phase={msg.grasp_phase}): "
                f"arbitration RESUMED for this arm, x_ref will reseed from EE.")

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
                            rv_r: np.ndarray = None) -> int:
        """Windowed nearest-point projection of x_r onto ctx's mean path.

        The search is restricted to +/- nearest_search_window indices around the
        PREVIOUS index, so j* tracks the operator LOCALLY and can never teleport
        to a far part of the path (e.g. the trajectory start). The first search
        after a (re)seed (ctx.j_prev is None) is global. With
        phase_forward_only, j* is additionally clamped non-decreasing. Combines
        position (m^2) and orientation (rad^2, weighted by orientation_weight)."""
        if ctx.j_prev is None:
            lo, hi = 0, ctx.n_active
        else:
            w = self.nearest_search_window
            lo = max(0, ctx.j_prev - w)
            hi = min(ctx.n_active, ctx.j_prev + w + 1)
        pos_dist_sq = np.sum((ctx.mu_t[lo:hi] - x_r[None, :]) ** 2, axis=1)
        if ctx.has_orientation and rv_r is not None and ctx.mu_t_ori is not None:
            ori_dist_sq = np.sum((ctx.mu_t_ori[lo:hi] - rv_r[None, :]) ** 2, axis=1)
            j = lo + int(np.argmin(pos_dist_sq + self.orientation_weight * ori_dist_sq))
        else:
            j = lo + int(np.argmin(pos_dist_sq))
        if self.phase_forward_only and ctx.j_prev is not None:
            j = max(j, ctx.j_prev)
        ctx.j_prev = j
        return j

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

    def _publish_guidance_target(self, ctx: ArmContext, j_target, assist_lin, assist_ang):
        """Publish the SAME look-ahead target and assistive twist this node
        already uses internally for blending THIS arm, plus the per-axis
        covariance stiffness scales, for haption_force_manager's explicit
        W_guide term. See module docstring "HAPTIC GUIDANCE PUBLISHERS"."""
        if ctx.has_orientation and ctx.mu_t_ori is not None:
            q_target = rotvec_to_quaternion(ctx.mu_t_ori[j_target], ctx.q0_nom)
        else:
            q_target = ctx.q_ref

        msg = QpTarget()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_footprint"
        msg.pose.position.x = float(ctx.mu_t[j_target][0])
        msg.pose.position.y = float(ctx.mu_t[j_target][1])
        msg.pose.position.z = float(ctx.mu_t[j_target][2])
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
            ctx.sigma_t[j_target], self.guidance_stiffness_sigma_ref_m)
        self._publish_vector3(self.pub_guidance_scale_lin[ctx.arm], scale_lin)

        if ctx.has_orientation and ctx.sigma_t_ori is not None:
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

    @staticmethod
    def _compute_robot_confidence(sigma_j: np.ndarray) -> float:
        """C_R = -log(trace(Sigma_j*))."""
        return -np.log(max(float(np.trace(sigma_j)), 1e-20))

    @staticmethod
    def _compute_mahalanobis_distance(x, mu_j, sigma_j, sigma_floor=0.0) -> float:
        """M_D = sqrt((x - mu_j)^T Sigma_eff^{-1} (x - mu_j)).

        Sigma_eff = Sigma_j + sigma_floor^2 * I clamps the covariance to a
        minimum tube width so a razor-thin distribution (the start and goal,
        where all demos agree) does not make Sigma^{-1} explode and blow M_D up
        on a tiny, physically-unavoidable deviation. sigma_floor is the minimum
        std the metric will trust (meters for the linear channel, radians for
        the angular one). Also serves as the numerical inversion guard.
        """
        diff = x - mu_j
        floor_var = max(sigma_floor ** 2, 1e-12)
        sigma_reg = sigma_j + floor_var * np.eye(3)
        try:
            sigma_inv = np.linalg.inv(sigma_reg)
        except np.linalg.LinAlgError:
            sigma_inv = np.linalg.pinv(sigma_reg)
        return float(np.sqrt(max(float(diff @ sigma_inv @ diff), 0.0)))

    @staticmethod
    def _scale_C_R(C_R: float, C_R_min: float, C_R_max: float) -> float:
        """Linear map of C_R from [C_R_min, C_R_max] to [-10, 10]."""
        if C_R_max <= C_R_min:
            return 0.0
        normalized = max(0.0, min(1.0, (C_R - C_R_min) / (C_R_max - C_R_min)))
        return normalized * 20.0 - 10.0

    @staticmethod
    def _scale_C_H(C_H: float) -> float:
        """C_Hs = 0.5 * (1 - C_H): 0 for the highest human confidence (on-path),
        0.5 for the lowest (off-path), per the paper (Eq. 12)."""
        return max(0.0, min(0.5, 0.5 * (1.0 - C_H)))

    @staticmethod
    def _compute_alpha(C_Rs: float, C_Hs: float) -> float:
        """alpha = 0.5 * sigmoid(C_Rs) + C_Hs."""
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
    def _ref_rotvec(ctx: ArmContext) -> np.ndarray:
        """Rotation vector of ctx's current reference orientation relative to
        ctx.q0_nom (matches the ctx.mu_t_ori convention)."""
        q_rel = _quat_multiply(_quat_conjugate(ctx.q0_nom), ctx.q_ref)
        return _quat_to_rotvec(q_rel)

    def _run_channel(self, x_r, mu_j, sigma_j, C_R_min, C_R_max, q,
                     M_Da_prev, human_active, sigma_floor):
        """Run one arbitration channel: robot/human confidence -> alpha, plus a
        diagnostic decomposition. Returns
        (alpha, M_Da, C_R, C_H, C_Rs, C_Hs, diag), where C_Rs (scaled to
        [-10, 10]) and C_Hs (scaled to [0, 0.5]) are the values actually fed to
        the sigmoid/blend -- published for the plotter so the two confidences
        can be compared on their own consistent scales.

        sigma_floor is the minimum covariance std the Mahalanobis distance will
        trust (see _compute_mahalanobis_distance), so C_H does not collapse in
        the tight-covariance start/goal regions."""
        C_R = self._compute_robot_confidence(sigma_j)
        C_Rs = self._scale_C_R(C_R, C_R_min, C_R_max)
        if human_active:
            M_D = self._compute_mahalanobis_distance(x_r, mu_j, sigma_j, sigma_floor)
            M_Da = (M_Da_prev * (self.T_f - 1) + M_D) / self.T_f
            C_H = float(np.exp(-M_Da / q))
            C_Hs = self._scale_C_H(C_H)
            alpha = self._compute_alpha(C_Rs, C_Hs)
            alpha = min(alpha, self.alpha_max)
        else:
            M_D = 0.0
            M_Da = 0.0
            C_H = 0.0
            C_Hs = 0.0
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
                continue

            # Grasp transaction owns this arm: pass through unconditionally,
            # regardless of task/active-arm gating (highest priority).
            if ctx.grasp_active:
                self._publish_pass_through(ctx)
                continue

            # Task lifecycle does not currently permit assistance on this arm.
            if self.task_assistance_arm != arm:
                self._publish_pass_through(ctx)
                continue

            # Operator is not currently controlling the task-selected arm.
            # (None => active_arm topic not yet received; do not block.)
            if self.active_arm is not None and self.active_arm != arm:
                self._publish_pass_through(ctx)
                continue

            # This arm's learned skill has not produced a generalized
            # trajectory yet.
            if not ctx.tables_ready:
                if not ctx.warned_no_tables:
                    self.get_logger().warn(
                        f"[{arm}] Waiting for goal-generalization broadcast on "
                        f"/prodmp/generalization/{arm} before arbitrating (is "
                        f"prodmp_reference_generator running for this arm?). "
                        f"Passing the operator's target straight through to "
                        f"the QP in the meantime.")
                    ctx.warned_no_tables = True
                self._publish_pass_through(ctx)
                continue

            # Need at least one EE pose to seed x_ref.
            if ctx.ee_position is None:
                self._publish_pass_through(ctx)
                continue

            self._run_arbitration_for_arm(ctx)

    def _publish_pass_through(self, ctx: ArmContext):
        """Republish ctx's latest human teleop target UNCHANGED on
        /qp/target_state/<arm>. Never resets x_ref/j_prev -- a transient
        gating mismatch (grasp active, task deselected, operator switched
        arms, tables not ready yet) must not discard arbitration state that
        may become relevant again moments later."""
        if ctx.human_target is not None:
            self.pub_blended[ctx.arm].publish(ctx.human_target)

    def _run_arbitration_for_arm(self, ctx: ArmContext):
        """Run the full confidence-weighted blending law for ctx and publish
        the result on /qp/target_state/<ctx.arm>, plus the haptic guidance
        contract and diagnostics (per-arm AND legacy-unqualified mirrors)."""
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

        j_target = min(j_star + self.lookahead_steps, ctx.n_active - 1)

        # ---- LINEAR channel -------------------------------------------------
        (alpha_lin, ctx.M_Da_lin, C_R_lin, C_H_lin, C_Rs_lin, C_Hs_lin,
         diag_lin) = self._run_channel(
            ctx.x_ref, ctx.mu_t[j_star], ctx.sigma_t[j_star],
            ctx.c_r_lin_min, ctx.c_r_lin_max, self.q_lin,
            ctx.M_Da_lin, human_active, self.sigma_floor_m)
        ctx.alpha_lin = alpha_lin
        assist_lin = self.spring_gain_lin * (ctx.mu_t[j_target] - ctx.x_ref)
        v_blend_lin = (1.0 - alpha_lin) * user_lin + alpha_lin * assist_lin

        # ---- ANGULAR channel ------------------------------------------------
        if ctx.has_orientation:
            (alpha_ang, ctx.M_Da_ang, C_R_ang, C_H_ang, C_Rs_ang, C_Hs_ang,
             diag_ang) = self._run_channel(
                rv_ref, ctx.mu_t_ori[j_star], ctx.sigma_t_ori[j_star],
                ctx.c_r_ang_min, ctx.c_r_ang_max, self.q_ang,
                ctx.M_Da_ang, human_active, self.sigma_floor_rad)
            ctx.alpha_ang = alpha_ang
            rv_dot = self.spring_gain_ang * (ctx.mu_t_ori[j_target] - rv_ref)
            assist_ang = rotvec_rate_to_angular_velocity(rv_ref, rv_dot, ctx.q0_nom)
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
            rgba=(0.0, 1.0, 0.0, 0.45),
            frame_id=frame_id, namespace=namespace, stamp=stamp)

        q_tgt = np.asarray(q_target, dtype=float)
        q_tgt /= max(float(np.linalg.norm(q_tgt)), 1e-12)
        markers += self._gripper_markers(
            x_target, q_tgt, id_offset=10,
            rgba=(0.2, 0.4, 1.0, 0.45),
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
