#!/usr/bin/env python3

"""
arbitrator_node.py

ROS 2 node implementing the shared-autonomy arbitration (adaptive authority
allocation) for the TRIAGo teleoperation stack.

--------------------------------------------------------------------------
INTENDED ARCHITECTURE (this refactor)
--------------------------------------------------------------------------
The robot is controlled by a QP that tracks a position reference made of a
POSE + TWIST. This node maintains that reference, called x_ref, and is the
single source of truth for it. Per tick, at rate_hz:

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

--------------------------------------------------------------------------
GENERALIZATION DEPENDENCY (kept)
--------------------------------------------------------------------------
The desired path (mu_t / Sigma_t) is NOT the raw offline nominal. It is the
trajectory GENERALIZED to the live start and the actual (possibly perception-
/grasp-derived) goal, broadcast by prodmp_reference_generator on
/prodmp/generalization/<arm> (latched). The arbitration loop no-ops until that
one-shot broadcast arrives, then rebuilds mu_t/Sigma_t from it so arbitration
tracks exactly the path shown in RViz.

--------------------------------------------------------------------------
HAPTIC GUIDANCE PUBLISHERS (consumed by haption_force_manager)
--------------------------------------------------------------------------
This node also publishes the explicit-guidance contract that
haption_force_manager's ClutchSharedAutonomyStrategy subscribes to for its
optional W_guide term (F axis). This is NOT a second policy: it publishes
the SAME j_target look-ahead point, mu_t[j_target] / assist_lin / assist_ang,
that this node already computes for its own blending above -- the haptic
renderer and the blending logic are driven from one source of truth.

  * /arbitrator/guidance_target/<arm>            (QpTarget)
        pose  = mu_t[j_target] (position) + the look-ahead orientation
                (rotvec_to_quaternion(mu_t_ori[j_target], q0_nom) when an
                orientation model is loaded, else the current reference
                orientation with zero angular assist -- see below).
        twist = assist_lin (linear) / assist_ang (angular), the SAME
                assistive velocity used internally for v_blend.
        duration = gen_tau (current generalized trajectory duration).
  * /arbitrator/<arm>/guidance_stiffness_scale_lin  (Vector3, per-axis, [0,1])
  * /arbitrator/<arm>/guidance_stiffness_scale_ang  (Vector3, per-axis, [0,1])
        Per-axis covariance-derived stiffness scale at j_target:
            scale_i = clamp(sigma_ref^2 / (sigma_ref^2 + variance_i), 0, 1)
        Namespaced per arm (handoff Section 11 "Haptic metadata isolation")
        so two simultaneous arbitrator instances (left + right) cannot
        clobber each other's published value.
        (sigma_ref set by guidance_stiffness_sigma_ref_m/_rad parameters).
        Small variance (demos agreed) -> scale near 1 (firm guidance);
        large variance (demos varied) -> scale near 0 (compliant).

Startup / invalid-state behaviour (all three enforced by _timer_callback's
existing early-returns, which occur BEFORE _publish_guidance_target is
called):
  * Before the trajectory tables are ready (_tables_ready is False): nothing
    is published at all (function returns before reaching the publisher).
  * When this arm is not the active arm: nothing is published (no stale
    nonzero guidance for an inactive arm).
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
  * ee_state_topic       (/qp_debug/ee_real, QpState)  -- current EE pose,
        used ONLY to SEED x_ref the first time (and to reseed on a new
        generalization). It is NOT used for the nearest-point search or the
        confidence, which are evaluated on x_ref.
  * human_target_topic   (/teleop/target_state/<arm>, QpTarget) -- the
        operator's desired target (pose + twist) from target_manager in
        teleop.mode='shared'. Only the TWIST is consumed (as user_twist).
  * generalization_topic (/prodmp/generalization/<arm>, Float64MultiArray,
        LATCHED) -- resolved start/goal/orientation-goal/tau; rebuilds the
        generalized trajectory tables.
  * blended_target_topic (/qp/target_state/<arm>, QpTarget) -- the FINAL
        reference (x_ref + v_ref) the QP controller tracks. This node is the
        only publisher allowed here while teleop.mode='shared' is active.
"""
from __future__ import annotations

import os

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


class SharedAutonomyArbitrator(Node):
    """Blend the ProDMP path-following assistance with the operator's input.

    Maintains the QP reference x_ref (pose + twist), pulls it toward the
    nearest point on the learned path with a confidence-weighted spring, and
    publishes x_ref + v_blend for the QP. See the module docstring for the
    full law and the three guidance modes.
    """

    def __init__(self):
        super().__init__('shared_autonomy_arbitrator')

        self._declare_and_read_parameters()

        # ------------------------------------------------------------------
        # Load the ProDMP model and build the trajectory-distribution core.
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

        # ------------------------------------------------------------------
        # Trajectory distribution -- built LAZILY from the reference
        # generator's goal-generalization broadcast (NOT the offline nominal).
        # The arbitration loop no-ops until the first broadcast arrives.
        # ------------------------------------------------------------------
        self.mu_t = None
        self.sigma_t = None
        self.mu_t_ori = None
        self.sigma_t_ori = None
        self._n_traj = 0
        self._n_active = 0    # effective length excluding the settle tail
        self._tables_ready = False
        self._last_generalization = None  # dedupe latched re-deliveries

        # Generalized start/goal/tau currently in effect (default to nominal so
        # anything reading them before the first broadcast is still sane).
        self.gen_start = np.array(self.y0_nom, dtype=float)
        self.current_goal = np.array(self.g_nom, dtype=float)
        self.current_g_ori = (np.array(self.g_ori_nom, dtype=float)
                              if self.has_orientation else np.zeros(3))
        self.gen_tau = float(self.tau_avg)

        # ------------------------------------------------------------------
        # State
        # ------------------------------------------------------------------
        self.ee_position = None       # current EE position (3,), for seeding
        self.ee_quaternion = None     # current EE quaternion xyzw (4,)
        self.human_target = None      # latest QpTarget from teleop (pose+twist)
        self.human_stamp = None       # time of last human input
        self.active_arm = None        # currently active arm from virtuose

        # Grasp state: when the grasp module is active (APPROACHING or ATTACHED)
        # on this arm, the arbitrator PASSES THROUGH the teleop target unchanged
        # (no blending). The grasp state machine runs in full autonomy; the
        # blending must not interfere with its trajectory.
        self._grasp_active = False

        # The QP reference this node owns and integrates (x_ref).
        self._x_ref = None            # (3,) or None before seeding
        self._q_ref = None            # (4,) xyzw or None before seeding
        # Previous nearest-point index, anchoring the windowed search so j*
        # cannot teleport to a far part of the path. None -> next search global.
        self._j_prev = None

        # Running Mahalanobis averages and authority weights per channel.
        self.M_Da_lin = 0.0
        self.M_Da_ang = 0.0
        self.alpha_lin = 0.0
        self.alpha_ang = 0.0

        self._dt_loop = 1.0 / self.rate_hz

        # ------------------------------------------------------------------
        # ROS interfaces
        # ------------------------------------------------------------------
        self.sub_ee = self.create_subscription(
            QpState, self.ee_state_topic, self._ee_callback, 10)
        self.sub_human = self.create_subscription(
            QpTarget, self.human_target_topic, self._human_callback, 10)
        self.sub_active_arm = self.create_subscription(
            String, self.active_arm_topic, self._active_arm_callback, 10)
        # Grasp state: pass through when the grasp module is active on this arm.
        self.sub_grasp_state = self.create_subscription(
            GraspStateUpdate, '/grasp_module/grasp_state',
            self._grasp_state_callback, 10)
        # Latched (transient_local) so we still receive the last broadcast even
        # if we subscribe after the reference generator published it.
        gen_qos = QoSProfile(
            depth=1, history=HistoryPolicy.KEEP_LAST,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.sub_generalization = self.create_subscription(
            Float64MultiArray, self.generalization_topic,
            self._generalization_callback, gen_qos)

        # Final blended reference for the QP.
        self.pub_blended = self.create_publisher(
            QpTarget, self.blended_target_topic, 10)

        # Diagnostics (for the live plotters / validation). No haptic-feedback
        # publishers yet -- that layer is intentionally out of scope for now.
        # alpha_lin/alpha_ang are ALSO consumed by haption_force_manager's
        # ClutchSharedAutonomyStrategy as the optional authority-scaling input
        # (see handoff Section 11) -- namespaced per arm for the same reason
        # as guidance_stiffness_scale_lin/_ang above (two simultaneous
        # arbitrator instances must not clobber a shared topic). The
        # unqualified /arbitrator/alpha_lin/_ang topics are kept alive too
        # (published unchanged, for existing single-arm live_plotter_*.py
        # tooling) but MUST NOT be relied on by any new per-arm-aware
        # consumer.
        self.pub_alpha_lin = self.create_publisher(Float64, '/arbitrator/alpha_lin', 10)
        self.pub_alpha_ang = self.create_publisher(Float64, '/arbitrator/alpha_ang', 10)
        self.pub_alpha_lin_per_arm = self.create_publisher(
            Float64, f'/arbitrator/{self.arm}/alpha_lin', 10)
        self.pub_alpha_ang_per_arm = self.create_publisher(
            Float64, f'/arbitrator/{self.arm}/alpha_ang', 10)
        self.pub_C_R_lin = self.create_publisher(Float64, '/arbitrator/C_R_lin', 10)
        self.pub_C_H_lin = self.create_publisher(Float64, '/arbitrator/C_H_lin', 10)
        self.pub_C_R_ang = self.create_publisher(Float64, '/arbitrator/C_R_ang', 10)
        self.pub_C_H_ang = self.create_publisher(Float64, '/arbitrator/C_H_ang', 10)
        # SCALED confidences actually fed to alpha: C_Rs in [-10, 10], C_Hs in
        # [0, 0.5]. Published so the plotter can show robot vs human confidence
        # on their own consistent scales (the raw C_R / C_H above are on very
        # different scales, which the plotter groups awkwardly).
        self.pub_C_Rs_lin = self.create_publisher(Float64, '/arbitrator/C_Rs_lin', 10)
        self.pub_C_Rs_ang = self.create_publisher(Float64, '/arbitrator/C_Rs_ang', 10)
        self.pub_C_Hs_lin = self.create_publisher(Float64, '/arbitrator/C_Hs_lin', 10)
        self.pub_C_Hs_ang = self.create_publisher(Float64, '/arbitrator/C_Hs_ang', 10)
        self.pub_j_star = self.create_publisher(Float64, '/arbitrator/j_star', 10)
        self.pub_conf_debug_lin = self.create_publisher(
            Float64MultiArray, '/arbitrator/confidence_debug_lin', 10)
        self.pub_conf_debug_ang = self.create_publisher(
            Float64MultiArray, '/arbitrator/confidence_debug_ang', 10)

        # --- Haptic guidance publishers (consumed by haption_force_manager's
        # ClutchSharedAutonomyStrategy for the explicit W_guide term -- see
        # module docstring "HAPTIC GUIDANCE PUBLISHERS" below). These publish
        # the SAME look-ahead target and assistive twist this node already
        # uses internally for blending, so the haptic renderer and the
        # blending logic are driven from one source of truth (no second
        # ProDMP policy is computed here).
        self.pub_guidance_target = self.create_publisher(
            QpTarget, f'/arbitrator/guidance_target/{self.arm}', 10)
        # Per-arm stiffness-scale topics (handoff Section 11 "Haptic metadata
        # isolation"): with two arbitrator instances running simultaneously
        # (left + right), a SHARED, non-arm-namespaced topic here would let
        # either instance's per-tick publish clobber the other's, so
        # haption_force_manager could end up rendering one arm's guidance
        # stiffness using the OTHER arm's covariance. Namespaced per arm so
        # each instance owns its own topic exclusively.
        self.pub_guidance_scale_lin = self.create_publisher(
            Vector3, f'/arbitrator/{self.arm}/guidance_stiffness_scale_lin', 10)
        self.pub_guidance_scale_ang = self.create_publisher(
            Vector3, f'/arbitrator/{self.arm}/guidance_stiffness_scale_ang', 10)

        # RViz debug markers: the reference the QP actually tracks (x_ref) and
        # the nearest point on the learned path (x_near = mu_t[j*], the target
        # the assistive spring pulls toward), plus an arrow x_ref -> x_near
        # showing the assist direction/magnitude. Throttled to ~rviz_marker_hz.
        self.pub_markers = self.create_publisher(
            MarkerArray, f'/rviz/arbitrator_{self.arm}', 1)
        self._marker_decim = max(1, int(round(self.rate_hz / max(self.rviz_marker_hz, 1e-3))))
        self._marker_tick = 0

        self.timer = self.create_timer(self._dt_loop, self._timer_callback)

        self.get_logger().warn(
            f"[j* CONFIG] phase_forward_only={self.phase_forward_only}, "
            f"nearest_search_window={self.nearest_search_window}, "
            f"lookahead_steps={self.lookahead_steps}. If phase_forward_only is "
            f"False here, the running config is overriding the default -- that "
            f"is what allows j* to slide back toward the start.")

        self.get_logger().info(
            f"Shared autonomy arbitrator ready for arm '{self.arm}' at "
            f"{self.rate_hz:.0f} Hz. mode='{self.guidance_mode}', "
            f"spring_gain_lin={self.spring_gain_lin}, "
            f"spring_gain_ang={self.spring_gain_ang}, q_lin={self.q_lin}, "
            f"q_ang={self.q_ang}, T_f={self.T_f}, "
            f"has_orientation={self.has_orientation}. Waiting for the "
            f"generalization broadcast on {self.generalization_topic}.")

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------
    def _declare_and_read_parameters(self):
        """Declare and read the ROS 2 parameters (see arbitrator_params.yaml)."""
        # ProDMP model (must match the trained/extracted model for this arm).
        self.declare_parameter('data_dir', '/tmp/prodmp_data')
        self.declare_parameter('output_filename', 'prodmp_extracted_data')
        self.declare_parameter('alpha_z', 30.0)
        self.declare_parameter('alpha_s', 4.0)
        self.declare_parameter('num_basis', 700)
        self.declare_parameter('basis_width', 1.0)
        self.declare_parameter('dt', 0.1)
        self.declare_parameter('arm', 'right')

        # Topics ('' -> derived per-arm default below).
        self.declare_parameter('ee_state_topic', '/qp_debug/ee_real')
        self.declare_parameter('human_target_topic', '')
        self.declare_parameter('active_arm_topic', 'virtuose/active_arm')
        self.declare_parameter('blended_target_topic', '')
        self.declare_parameter('generalization_topic', '')

        # Behaviour.
        self.declare_parameter('rate_hz', 200.0)
        self.declare_parameter('human_input_timeout_s', 0.2)
        # Minimum device speed [m/s or rad/s] to be considered "active". Below
        # it the operator is idle: alpha=0 and user_twist=0, so v_blend=0 and
        # x_ref freezes -- if the operator stops, the assistance stops.
        self.declare_parameter('human_velocity_deadband', 0.005)

        # Confidence / arbitration tuning (independent per channel).
        self.declare_parameter('q_lin', 15.0)
        self.declare_parameter('q_ang', 15.0)
        self.declare_parameter('T_f', 20)
        self.declare_parameter('C_R_lin_min', -5.0)
        self.declare_parameter('C_R_lin_max', 5.0)
        self.declare_parameter('C_R_ang_min', -5.0)
        self.declare_parameter('C_R_ang_max', 5.0)
        # If true, IGNORE the C_R_*_min/max above and set them online, every
        # time the trajectory tables are (re)built, to the actual per-trajectory
        # min/max of C_R = -log(trace Sigma). This scales the robot confidence
        # onto the full [-10, 10] sigmoid input across the real covariance range
        # of the loaded model, so the operator gets low robot authority where
        # the covariance is high and full guidance where it is tight -- without
        # having to hand-tune bounds per model. Set false to use the manual
        # C_R_*_min/max above.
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
        # /arbitrator/guidance_stiffness_scale_lin / _ang, consumed by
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
        self.arm = gp('arm').get_parameter_value().string_value

        self.ee_state_topic = gp('ee_state_topic').get_parameter_value().string_value
        human_target_topic = gp('human_target_topic').get_parameter_value().string_value
        self.human_target_topic = human_target_topic or f'/teleop/target_state/{self.arm}'
        self.active_arm_topic = gp('active_arm_topic').get_parameter_value().string_value
        blended_target_topic = gp('blended_target_topic').get_parameter_value().string_value
        self.blended_target_topic = blended_target_topic or f'/qp/target_state/{self.arm}'
        gen_topic = gp('generalization_topic').get_parameter_value().string_value
        self.generalization_topic = gen_topic or f'/prodmp/generalization/{self.arm}'

        self.rate_hz = gp('rate_hz').get_parameter_value().double_value
        self.human_input_timeout_s = gp('human_input_timeout_s').get_parameter_value().double_value
        self.human_velocity_deadband = gp('human_velocity_deadband').get_parameter_value().double_value

        self.q_lin = gp('q_lin').get_parameter_value().double_value
        self.q_ang = gp('q_ang').get_parameter_value().double_value
        self.T_f = gp('T_f').get_parameter_value().integer_value
        self.C_R_lin_min = gp('C_R_lin_min').get_parameter_value().double_value
        self.C_R_lin_max = gp('C_R_lin_max').get_parameter_value().double_value
        self.C_R_ang_min = gp('C_R_ang_min').get_parameter_value().double_value
        self.C_R_ang_max = gp('C_R_ang_max').get_parameter_value().double_value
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

    def _load_model(self, file_path: str):
        """Load the ProDMP .npz model (position, plus orientation if present)."""
        if not os.path.exists(file_path):
            self.get_logger().error(f"ProDMP model not found at {file_path}.")
            raise FileNotFoundError(f"Missing ProDMP weights file: {file_path}")
        data = np.load(file_path)
        self.mu_w = data['mu_w']
        self.sigma_w = data['sigma_w'] if 'sigma_w' in data.files else None
        self.tau_avg = float(data['tau_avg'])
        self.y0_nom = data['y0_nom']
        self.g_nom = data['g_nom']

        if self.sigma_w is None:
            self.get_logger().error(
                "Model does not contain sigma_w. Arbitrator requires covariance.")
            raise ValueError("sigma_w missing from model - cannot compute arbitration.")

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
                self.mu_w_ori = self.sigma_w_ori = self.q0_nom = self.g_ori_nom = None
        else:
            self.mu_w_ori = self.sigma_w_ori = self.q0_nom = self.g_ori_nom = None

        self.get_logger().info(
            f"Loaded ProDMP model from {file_path}: tau_avg={self.tau_avg:.2f}s, "
            f"mu_w shape={self.mu_w.shape}, has_orientation={self.has_orientation}")

    @staticmethod
    def _cr_min_max(sigma_t, tau, dt):
        """Return (lo, hi) of C_R = -log(trace Sigma) over the ACTIVE portion
        of the trajectory (excludes the settle tail beyond tau). The settle tail
        has near-zero covariance → extreme C_R → stretches the scale so the
        useful portion is compressed to the bottom. Capping at the tau-boundary
        keeps the range representative of the actual motion."""
        # Number of samples up to tau (before the settle region).
        n_active = max(1, int(tau / dt))
        n_active = min(n_active, sigma_t.shape[0])
        sigma_active = sigma_t[:n_active]
        traces = np.clip(np.trace(sigma_active, axis1=1, axis2=2), 1e-20, None)
        cr = -np.log(traces)
        lo, hi = float(np.min(cr)), float(np.max(cr))
        if hi - lo < 1e-6:
            hi = lo + 1e-6
        return lo, hi

    def _calibrate_cr_bounds(self):
        """Set the C_R scaling bounds to the ACTUAL robot-confidence range of
        the current generalized trajectory (active portion only, excluding the
        settle tail), so C_R is scaled onto the full [-10, 10] sigmoid input
        across THIS path: the highest-covariance (least confident) point maps
        to ~0 robot authority (the operator roams freely there) and the tightest
        to the maximum. Runs every time the tables are (re)built -- i.e. online,
        on each new generalization -- so the authority always spans the
        covariance range of whatever model / goal is loaded. Set
        auto_calibrate_cr_bounds:=false to keep the manually configured
        C_R_*_min/max instead."""
        self.C_R_lin_min, self.C_R_lin_max = self._cr_min_max(
            self.sigma_t, self.gen_tau, self.dt)
        if self.has_orientation and self.sigma_t_ori is not None:
            self.C_R_ang_min, self.C_R_ang_max = self._cr_min_max(
                self.sigma_t_ori, self.gen_tau, self.dt)
        self.get_logger().info(
            f"[C_R auto-calibrate] linear bounds set to "
            f"[{self.C_R_lin_min:.2f}, {self.C_R_lin_max:.2f}], angular "
            f"[{self.C_R_ang_min:.2f}, {self.C_R_ang_max:.2f}] (active portion "
            f"only, settle tail excluded).")

    def _report_confidence_range(self):
        """Log the min/median/max of C_R over the trajectory and flag when the
        configured C_R_*_min/max bounds fail to bracket it (=> alpha saturated)."""
        def _range(sigma_t):
            traces = np.clip(np.trace(sigma_t, axis1=1, axis2=2), 1e-20, None)
            cr = -np.log(traces)
            return float(np.min(cr)), float(np.median(cr)), float(np.max(cr))

        lo, med, hi = _range(self.sigma_t)
        self.get_logger().info(
            f"[C_R range] linear: min={lo:.2f}, median={med:.2f}, max={hi:.2f} "
            f"| configured bounds=[{self.C_R_lin_min}, {self.C_R_lin_max}]")
        if self.C_R_lin_max <= lo or self.C_R_lin_min >= hi:
            self.get_logger().warn(
                "[C_R range] linear bounds do NOT overlap the real C_R range -> "
                f"alpha is pinned. Set C_R_lin_min/max to about [{lo:.1f}, {hi:.1f}].")
        if self.has_orientation and self.sigma_t_ori is not None:
            loa, meda, hia = _range(self.sigma_t_ori)
            self.get_logger().info(
                f"[C_R range] angular: min={loa:.2f}, median={meda:.2f}, max={hia:.2f} "
                f"| configured bounds=[{self.C_R_ang_min}, {self.C_R_ang_max}]")

    # ------------------------------------------------------------------
    # Goal-generalization: (re)build the trajectory tables
    # ------------------------------------------------------------------
    def _generalization_callback(self, msg: Float64MultiArray):
        """Rebuild the generalized trajectory tables from the reference
        generator's broadcast. Layout (>=10 floats): start_pos(3), goal(3),
        g_ori_rotvec(3), tau(1), [has_orientation(1)], [preserve_state(1)].
        Identical consecutive broadcasts (comparing only the first 10 floats)
        are ignored so a latched re-delivery does not reset x_ref.

        preserve_state (12th float, optional, defaults to 0.0/False when
        absent for backward compatibility with senders that only publish the
        original 10/11-float layout): when 1.0, this broadcast is a LIVE
        RETARGET of a goal that is continuously tracking a moving anchor (the
        handoff's Section 7 "minimum viable online-retargeting fallback" /
        Section 6's object-relative design's world-frame projection for
        haptic publishing) rather than a fresh skill (re)initialization.
        _rebuild_tables must NOT reset x_ref/q_ref/j_prev/alpha/M_Da in that
        case -- doing so on every tracked-object pose update would repeatedly
        restart arbitration state for a continuously-moving goal, which is
        explicitly called out as undesirable (see the handoff's discussion of
        the one-shot latched broadcast design not being suited to a
        continuously-updating goal without this preservation)."""
        data = list(msg.data)
        if len(data) < 10:
            self.get_logger().warn(
                f"Ignoring malformed generalization broadcast (len={len(data)}, "
                f"expected >= 10).")
            return
        if self._last_generalization is not None and np.allclose(
                np.array(data[:10]), np.array(self._last_generalization[:10]), atol=1e-9):
            self.get_logger().debug(
                "[j* DEBUG] Generalization re-delivery IGNORED (dedup passed).")
            return

        preserve_state = bool(len(data) > 11 and data[11] > 0.5)

        # self.get_logger().log(
        #     20 if preserve_state else 40,  # INFO for retargets, ERROR (as before) for fresh inits
        #     f"[j* DEBUG] Generalization callback ACCEPTED (new data). "
        #     f"data[:10]={np.round(data[:10], 4)}. preserve_state={preserve_state}. "
        #     f"Previous={'None' if self._last_generalization is None else np.round(self._last_generalization[:10], 4)}. "
        #     f"{'x_ref/_j_prev PRESERVED (live retarget).' if preserve_state else 'This will reset x_ref and _j_prev!'}")

        log_msg = (
            f"[j* DEBUG] Generalization callback ACCEPTED (new data). "
            f"data[:10]={np.round(data[:10], 4)}. "
            f"preserve_state={preserve_state}. "
            f"Previous={'None' if self._last_generalization is None else np.round(self._last_generalization[:10], 4)}. "
            f"{'x_ref/_j_prev PRESERVED (live retarget).' if preserve_state else 'This will reset x_ref and _j_prev!'}"
        )

        if preserve_state:
            self.get_logger().info(log_msg)
        else:
            self.get_logger().error(log_msg)

        start_pos = np.array(data[0:3], dtype=float)
        goal_pos = np.array(data[3:6], dtype=float)
        g_ori = np.array(data[6:9], dtype=float)
        tau = float(data[9]) if data[9] > 1e-6 else float(self.tau_avg)

        self._last_generalization = data
        self._rebuild_tables(start_pos, goal_pos, g_ori, tau, preserve_state=preserve_state)

    def _rebuild_tables(self, start_pos, goal_pos, g_ori, tau, preserve_state: bool = False):
        """(Re)build mu_t / Sigma_t (and orientation equivalents) for the
        GENERALIZED trajectory, matching the reference generator's rollout so
        arbitration tracks the same path drawn in RViz.

        preserve_state=True skips resetting x_ref/q_ref/_j_prev/alpha/M_Da
        (see _generalization_callback's docstring): the trajectory TABLES are
        still rebuilt (the mean path itself has moved with the object), but
        arbitration continuity across the update is preserved -- the operator
        keeps their current authority state and j* keeps tracking locally
        instead of forcing the next tick's nearest-point search to run
        globally from x_ref's last position (which, immediately after a
        moving-anchor retarget, is a perfectly valid thing to do a windowed
        search from -- no discontinuity is introduced by keeping _j_prev)."""
        settle = required_settle_time(self.alpha_s, tau, 1e-4)
        n_steps = int((tau + settle) / self.dt) + 1

        _, self.mu_t, self.sigma_t = self.core.generalized_trajectory_distribution(
            self.mu_w, self.sigma_w, start_pos, goal_pos,
            self.y0_nom, self.g_nom, tau, n_steps=n_steps)

        if self.has_orientation:
            # Orientation is re-targeted (goal only, no spatial scaling), exactly
            # as prodmp_reference_generator integrates it; start is rv=0 vs q0_nom.
            _, self.mu_t_ori, self.sigma_t_ori = self.core.trajectory_distribution(
                self.mu_w_ori, self.sigma_w_ori, np.zeros(3), g_ori,
                tau, n_steps=n_steps)
        else:
            self.mu_t_ori = None
            self.sigma_t_ori = None

        self.gen_start = start_pos
        self.current_goal = goal_pos
        self.current_g_ori = g_ori if self.has_orientation else np.zeros(3)
        self.gen_tau = tau
        self._n_traj = self.mu_t.shape[0]

        # Effective (active) trajectory length: EXCLUDE the settle tail. The
        # table spans tau + settle, and the settle region (typically hundreds of
        # points) all sit on the goal. Those near-identical points make the
        # nearest-point search DEGENERATE whenever x_ref is near the goal: many
        # points are ~equidistant, so argmin ties and j* slides to an extreme
        # (0 with phase_forward_only=false, or the last index otherwise) at the
        # full window rate -- the reported "jump". We find the last index where
        # the path is still meaningfully moving and search/target only within
        # [0, n_active); beyond it the trajectory has converged to the goal.
        seg = np.linalg.norm(np.diff(self.mu_t, axis=0), axis=1)  # (N-1,)
        moving = np.where(seg > self.settle_motion_tol_m)[0]
        # +2: include the first settled point (the goal itself) as the last
        # index, and guard the diff off-by-one.
        self._n_active = int(moving[-1]) + 2 if moving.size else self._n_traj
        self._n_active = max(2, min(self._n_traj, self._n_active))

        if preserve_state:
            # Clamp any now-out-of-range _j_prev (the active window may have
            # shrunk/grown) instead of resetting it to None -- keeps the
            # windowed search local on the next tick.
            if self._j_prev is not None:
                self._j_prev = max(0, min(self._n_active - 1, self._j_prev))
        else:
            # A new path to track -> reset arbitration state and reseed x_ref.
            self.M_Da_lin = 0.0
            self.M_Da_ang = 0.0
            self.alpha_lin = 0.0
            self.alpha_ang = 0.0
            self._x_ref = None
            self._q_ref = None
            self._j_prev = None
        self._tables_ready = True

        # Online (re)calibration of the C_R scaling bounds to this trajectory's
        # real robot-confidence range, before reporting, so the report reflects
        # the bounds actually in use.
        if self.auto_calibrate_cr_bounds:
            self._calibrate_cr_bounds()

        self.get_logger().info(
            f"Rebuilt GENERALIZED trajectory: {self._n_traj} points "
            f"(active={self._n_active}, settle tail={self._n_traj - self._n_active} "
            f"excluded from search), tau={tau:.2f}s, "
            f"start={np.round(start_pos, 3)}, goal={np.round(goal_pos, 3)}, "
            f"preserve_state={preserve_state}. Arbitration now tracks the "
            f"goal-generalized path.")
        self._report_confidence_range()

    # ------------------------------------------------------------------
    # Subscriber callbacks
    # ------------------------------------------------------------------
    def _ee_callback(self, msg: QpState):
        pose = getattr(msg, f"ee_pose_{self.arm}")
        self.ee_position = np.array([
            pose.position.x, pose.position.y, pose.position.z])
        self.ee_quaternion = np.array([
            pose.orientation.x, pose.orientation.y,
            pose.orientation.z, pose.orientation.w])

    def _human_callback(self, msg: QpTarget):
        self.human_target = msg
        self.human_stamp = self.get_clock().now()

    def _active_arm_callback(self, msg: String):
        self.active_arm = msg.data

    def _grasp_state_callback(self, msg: GraspStateUpdate):
        """Track the grasp module state for this arm. When APPROACHING or
        ATTACHED the arbitrator passes through the teleop target without
        blending, since the grasp runs in full autonomy."""
        if msg.arm != self.arm:
            return
        was_active = self._grasp_active
        self._grasp_active = msg.grasp_phase in (
            GraspStateUpdate.APPROACHING, GraspStateUpdate.ATTACHED)
        if self._grasp_active and not was_active:
            self.get_logger().info(
                f"Grasp active on '{self.arm}' (phase={msg.grasp_phase}): "
                f"arbitration PAUSED, passing through to QP.")
        elif not self._grasp_active and was_active:
            # Grasp finished/released: reseed x_ref from where the arm ended up
            # so we resume blending from the current position, not from where we
            # left off before the grasp.
            self._x_ref = None
            self._q_ref = None
            self._j_prev = None
            self.get_logger().info(
                f"Grasp released on '{self.arm}' (phase={msg.grasp_phase}): "
                f"arbitration RESUMED, x_ref will reseed from EE.")

    # ------------------------------------------------------------------
    # Arbitration helpers
    # ------------------------------------------------------------------
    def _is_human_input_active(self) -> bool:
        """True iff the latest human target is recent AND commands non-trivial
        velocity. target_manager publishes zero-velocity targets at its control
        rate when the device is idle; those must NOT engage assistance."""
        if self.human_stamp is None or self.human_target is None:
            return False
        elapsed = (self.get_clock().now() - self.human_stamp).nanoseconds * 1e-9
        if elapsed > self.human_input_timeout_s:
            return False
        v_lin = np.array([
            self.human_target.twist.linear.x,
            self.human_target.twist.linear.y,
            self.human_target.twist.linear.z])
        v_ang = np.array([
            self.human_target.twist.angular.x,
            self.human_target.twist.angular.y,
            self.human_target.twist.angular.z])
        return (float(np.linalg.norm(v_lin)) > self.human_velocity_deadband
                or float(np.linalg.norm(v_ang)) > self.human_velocity_deadband)

    def _find_nearest_point(self, x_r: np.ndarray, rv_r: np.ndarray = None) -> int:
        """Windowed nearest-point projection of x_r onto the mean path.

        The search is restricted to +/- nearest_search_window indices around the
        PREVIOUS index, so j* tracks the operator LOCALLY and can never teleport
        to a far part of the path (e.g. the trajectory start). A global argmin
        can jump to the start whenever x_ref happens to be geometrically closest
        to it, which then makes the look-ahead spring drag x_ref backward to the
        start -- the reported jump-back. The first search after a (re)seed
        (j_prev is None) is global, to acquire the operator's position on the
        path. With phase_forward_only, j* is additionally clamped
        non-decreasing. Combines position (m^2) and orientation (rad^2, weighted
        by orientation_weight)."""
        if self._j_prev is None:
            lo, hi = 0, self._n_active
            self.get_logger().warn(
                f"[j* DEBUG] Global search triggered (_j_prev is None). "
                f"x_ref={np.round(x_r, 4)}")
        else:
            w = self.nearest_search_window
            lo = max(0, self._j_prev - w)
            hi = min(self._n_active, self._j_prev + w + 1)
        pos_dist_sq = np.sum((self.mu_t[lo:hi] - x_r[None, :]) ** 2, axis=1)
        if self.has_orientation and rv_r is not None and self.mu_t_ori is not None:
            ori_dist_sq = np.sum((self.mu_t_ori[lo:hi] - rv_r[None, :]) ** 2, axis=1)
            j = lo + int(np.argmin(pos_dist_sq + self.orientation_weight * ori_dist_sq))
        else:
            j = lo + int(np.argmin(pos_dist_sq))
        if self.phase_forward_only and self._j_prev is not None:
            j = max(j, self._j_prev)
        # Debug: log EVERY single-tick j* change of >= 5 immediately (not
        # throttled), so the exact shape of the transition is captured. A single
        # big-delta line = a true one-tick teleport; many small-delta lines in a
        # burst = a fast-but-gradual slide. Also reports lo/hi so we can see the
        # search window that produced it.
        if self._j_prev is not None and abs(j - self._j_prev) >= 5:
            self.get_logger().warn(
                f"[j* DELTA] {self._j_prev} -> {j} (delta={j - self._j_prev}), "
                f"window=[{lo},{hi}), fwd_only={self.phase_forward_only}, "
                f"x_ref={np.round(x_r, 4)}")
        self._j_prev = j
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

    def _publish_guidance_target(self, j_target, assist_lin, assist_ang):
        """Publish the SAME look-ahead target and assistive twist this node
        already uses internally for blending, plus the per-axis covariance
        stiffness scales, for haption_force_manager's explicit W_guide term.
        See module docstring "HAPTIC GUIDANCE PUBLISHERS" for the full
        contract and the startup/invalid-state policy this method
        implements (Section 5.6 of the completion handoff)."""
        if self.has_orientation and self.mu_t_ori is not None:
            q_target = rotvec_to_quaternion(self.mu_t_ori[j_target], self.q0_nom)
        else:
            # No orientation model: publish the CURRENT reference orientation
            # (not a fabricated one) with zero angular assist -- see
            # _timer_callback's has_orientation=False branch, which already
            # sets assist_ang = zeros(3) for this case.
            q_target = self._q_ref

        msg = QpTarget()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_footprint"
        msg.pose.position.x = float(self.mu_t[j_target][0])
        msg.pose.position.y = float(self.mu_t[j_target][1])
        msg.pose.position.z = float(self.mu_t[j_target][2])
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
        msg.duration = self.gen_tau
        self.pub_guidance_target.publish(msg)

        scale_lin = self._covariance_to_stiffness_scale(
            self.sigma_t[j_target], self.guidance_stiffness_sigma_ref_m)
        self._publish_vector3(self.pub_guidance_scale_lin, scale_lin)

        if self.has_orientation and self.sigma_t_ori is not None:
            scale_ang = self._covariance_to_stiffness_scale(
                self.sigma_t_ori[j_target], self.guidance_stiffness_sigma_ref_rad)
        else:
            # No orientation model -> zero angular stiffness scale, per the
            # handoff's explicit startup/invalid-state policy (Section 5.6:
            # "When orientation modeling is unavailable: ... angular
            # stiffness scales set to zero.").
            scale_ang = np.zeros(3)
        self._publish_vector3(self.pub_guidance_scale_ang, scale_ang)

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

    def _ref_rotvec(self) -> np.ndarray:
        """Rotation vector of the current reference orientation relative to
        q0_nom (matches the mu_t_ori convention)."""
        q_rel = _quat_multiply(_quat_conjugate(self.q0_nom), self._q_ref)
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
            # Cap the robot authority so the operator ALWAYS keeps at least
            # (1 - alpha_max) authority to move and override. Without this,
            # low-covariance regions (the start and the goal, where all demos
            # agree) drive alpha -> 1: C_R is high AND the tight covariance
            # makes the Mahalanobis distance explode on any small deviation, so
            # both terms saturate, the operator is locked out and the spring
            # pins x_ref in place.
            alpha = min(alpha, self.alpha_max)
        else:
            # Idle: assistance off. alpha=0 hands the (zero) command back to the
            # operator; M_Da resets so re-engagement starts fresh. C_Hs=0 (human
            # not contributing); C_Rs still reflects the path point.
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
        # Need the EE pose at least once to seed x_ref.
        if self.ee_position is None:
            return
        # No generalized path yet (skill not active / reference not ready) ->
        # nothing to guide toward. THIS CHECK MUST PASS THROUGH THE HUMAN
        # TARGET RATHER THAN SILENTLY RETURNING (handoff Section 10.1: "the
        # pass-through check must occur before the current 'trajectory
        # tables ready' early return"). Silently returning here would leave
        # this arm with NO publisher on /qp/target_state/<arm> at all for as
        # long as the skill is inactive/not-yet-armed (e.g. the left arm
        # waiting for the right arm's post-lift HOLDING activation gate),
        # which is exactly the "left arm can lose its QP command path while
        # waiting for post-lift activation" failure the handoff calls out.
        # Once tables_ready, this arm's dedicated arbitrator instance is the
        # sole publisher on this topic in shared mode, so the pass-through
        # here is required to keep that contract honored at ALL times, not
        # only once a skill happens to be active.
        if not self._tables_ready:
            if not getattr(self, '_warned_no_tables', False):
                self.get_logger().warn(
                    f"Waiting for goal-generalization broadcast on "
                    f"{self.generalization_topic} before arbitrating "
                    f"(is prodmp_reference_generator running?). Passing the "
                    f"operator's target straight through to the QP in the "
                    f"meantime.")
                self._warned_no_tables = True
            if self.human_target is not None:
                self.pub_blended.publish(self.human_target)
            return
        # Dual-arm: if this is not the active arm, pass the operator's target
        # through. Do NOT reset x_ref: a brief glitch on the active_arm topic
        # should not reseed the reference from the EE (which causes the
        # reported jump-back to the start). x_ref simply stops being updated
        # until this arm becomes active again, then resumes from where it was.
        if self.active_arm is not None and self.active_arm != self.arm:
            if self.human_target is not None:
                self.pub_blended.publish(self.human_target)
            return

        # Grasp module active: pass through the teleop target directly to the QP
        # without any blending. The grasp state machine runs in full autonomy;
        # interfering with its trajectory (approach/insert/lift) would break it.
        if self._grasp_active:
            if self.human_target is not None:
                self.pub_blended.publish(self.human_target)
            return

        # Seed x_ref from the current EE on the first valid tick.
        if self._x_ref is None:
            self._x_ref = self.ee_position.copy()
            self._q_ref = (self.ee_quaternion.copy()
                           if self.ee_quaternion is not None
                           else np.array([0.0, 0.0, 0.0, 1.0]))
            self.get_logger().info("x_ref seeded from the current EE pose.")

        human_active = self._is_human_input_active()

        # ---- user_twist: the operator's velocity on the current reference ---
        if human_active:
            t = self.human_target.twist
            user_lin = np.array([t.linear.x, t.linear.y, t.linear.z])
            user_ang = np.array([t.angular.x, t.angular.y, t.angular.z])
        else:
            user_lin = np.zeros(3)
            user_ang = np.zeros(3)

        # ---- nearest point x_near on the desired path, from x_ref -----------
        rv_ref = self._ref_rotvec() if self.has_orientation else None
        j_star = self._find_nearest_point(self._x_ref, rv_ref)

        # Periodic j* log (every ~1 s at 200 Hz = every 200 ticks).
        if not hasattr(self, '_j_log_counter'):
            self._j_log_counter = 0
        self._j_log_counter += 1
        if self._j_log_counter % 200 == 0:
            self.get_logger().info(
                f"[j* TRACK] j*={j_star}/{self._n_active-1} (active), "
                f"x_ref={np.round(self._x_ref, 3)}")

        # ---- look-ahead target: nearest point PLUS a step further along the
        # path (j* + lookahead_steps, clamped to the end). The spring pulls
        # x_ref toward THIS point, not the nearest one, so the assist has a
        # forward (along-path) component and actively helps progress toward the
        # goal -- pulling toward the nearest point alone (lookahead_steps=0) is
        # purely cross-track and gives no forward help. The confidence/alpha
        # below still use the NEAREST point j*, since that is what measures how
        # well the operator is tracking the learned distribution right now.
        j_target = min(j_star + self.lookahead_steps, self._n_active - 1)

        # ---- LINEAR channel -------------------------------------------------
        (alpha_lin, self.M_Da_lin, C_R_lin, C_H_lin, C_Rs_lin, C_Hs_lin,
         diag_lin) = self._run_channel(
            self._x_ref, self.mu_t[j_star], self.sigma_t[j_star],
            self.C_R_lin_min, self.C_R_lin_max, self.q_lin,
            self.M_Da_lin, human_active, self.sigma_floor_m)
        self.alpha_lin = alpha_lin
        # assistive_twist = K * (x_lookahead - x_ref)
        assist_lin = self.spring_gain_lin * (self.mu_t[j_target] - self._x_ref)
        v_blend_lin = (1.0 - alpha_lin) * user_lin + alpha_lin * assist_lin

        # ---- ANGULAR channel ------------------------------------------------
        if self.has_orientation:
            (alpha_ang, self.M_Da_ang, C_R_ang, C_H_ang, C_Rs_ang, C_Hs_ang,
             diag_ang) = self._run_channel(
                rv_ref, self.mu_t_ori[j_star], self.sigma_t_ori[j_star],
                self.C_R_ang_min, self.C_R_ang_max, self.q_ang,
                self.M_Da_ang, human_active, self.sigma_floor_rad)
            self.alpha_ang = alpha_ang
            # Spring in rotation-vector space -> spatial angular velocity, toward
            # the look-ahead orientation on the path.
            rv_dot = self.spring_gain_ang * (self.mu_t_ori[j_target] - rv_ref)
            assist_ang = rotvec_rate_to_angular_velocity(rv_ref, rv_dot, self.q0_nom)
            v_blend_ang = (1.0 - alpha_ang) * user_ang + alpha_ang * assist_ang
        else:
            # No orientation model: pass the operator's angular command through.
            self.alpha_ang = 0.0
            C_R_ang = 0.0
            C_H_ang = 0.0
            C_Rs_ang = 0.0
            C_Hs_ang = 0.0
            diag_ang = [0.0] * 11
            v_blend_ang = user_ang
            # No orientation model: the guidance-target publisher (below) must
            # advertise zero angular assist and zero angular stiffness scale
            # (see module docstring "HAPTIC GUIDANCE PUBLISHERS", startup/
            # invalid-state behaviour: "When orientation modeling is
            # unavailable: publish the current reference orientation and zero
            # angular assist, with angular stiffness scales set to zero.").
            assist_ang = np.zeros(3)

        # ---- select the reference velocity per guidance_mode ----------------
        # blending_only / haptic_and_blending: x_ref integrates the blend.
        # haptic_only: x_ref integrates the operator's twist only.
        if self.guidance_mode in _BLENDING_MODES:
            v_ref_lin = v_blend_lin
            v_ref_ang = v_blend_ang
        else:
            v_ref_lin = user_lin
            v_ref_ang = user_ang

        # ---- integrate x_ref and publish x_ref + v_ref for the QP -----------
        self._x_ref = self._x_ref + v_ref_lin * self._dt_loop
        self._q_ref = self._integrate_quaternion(self._q_ref, v_ref_ang, self._dt_loop)
        self._publish_reference(v_ref_lin, v_ref_ang)

        # ---- haptic guidance target for haption_force_manager ---------------
        # Published every valid tick (i.e. tables ready, this arm active, no
        # grasp in progress -- all three early-returns above already exit
        # before reaching here, so nothing is published in those states,
        # satisfying the handoff's startup/invalid-state policy: "do not
        # publish arbitrary guidance" / "do not publish stale nonzero
        # guidance for the inactive arm" / "publish zero assistive twist
        # and/or allow the guidance topic to go stale" during grasp).
        self._publish_guidance_target(j_target, assist_lin, assist_ang)

        # ---- diagnostics ----------------------------------------------------
        self._publish_float(self.pub_alpha_lin, self.alpha_lin)
        self._publish_float(self.pub_alpha_ang, self.alpha_ang)
        self._publish_float(self.pub_alpha_lin_per_arm, self.alpha_lin)
        self._publish_float(self.pub_alpha_ang_per_arm, self.alpha_ang)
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

        # RViz debug markers (throttled): x_ref (QP-tracked reference) and
        # x_near (assist target), plus the assist arrow between them.
        self._marker_tick += 1
        if self._marker_tick % self._marker_decim == 0:
            # Orientation at the look-ahead target for the blue gripper marker.
            if self.has_orientation and self.mu_t_ori is not None:
                q_target = rotvec_to_quaternion(self.mu_t_ori[j_target], self.q0_nom)
            else:
                q_target = self._q_ref
            self._publish_debug_markers(self.mu_t[j_star], self.mu_t[j_target], q_target)

    # Gripper cuboid offsets/sizes matching target_manager's visualization.
    _GRIPPER_PARTS = (
        ((-0.05, 0.0, 0.0), (0.04, 0.09, 0.04)),
        ((-0.003, 0.04, 0.0), (0.06, 0.01, 0.02)),
        ((-0.003, -0.04, 0.0), (0.06, 0.01, 0.02)),
    )

    def _publish_debug_markers(self, x_near, x_target, q_target):
        """Publish RViz markers for the arbitration state:
          * Yellow translucent gripper at x_ref (the reference the QP tracks).
          * Blue translucent gripper at x_target (the look-ahead attractor on the
            learned trajectory that the assistive spring pulls toward).
          * Cyan arrow from x_ref to x_target (assist direction + magnitude).
        No DELETEALL: markers use fixed IDs and are overwritten each frame, which
        avoids the 'Multiple Markers with same ns/id' RViz warning that occurs
        when DELETEALL coexists with ADD markers in the same MarkerArray.
        Published on /rviz/arbitrator_<arm>."""
        stamp = self.get_clock().now().to_msg()
        frame_id = "base_footprint"
        namespace = f"arbitrator_{self.arm}"
        markers = []

        # --- x_ref gripper (yellow, IDs 0-2) ---------------------------------
        q_ref = np.asarray(self._q_ref, dtype=float)
        q_ref /= max(float(np.linalg.norm(q_ref)), 1e-12)
        markers += self._gripper_markers(
            self._x_ref, q_ref, id_offset=0,
            # rgba=(1.0, 0.85, 0.0, 0.35),
            rgba=(0.0, 1.0, 0.0, 0.45),
            frame_id=frame_id, namespace=namespace, stamp=stamp)

        # --- x_target gripper (blue, IDs 10-12) ------------------------------
        q_tgt = np.asarray(q_target, dtype=float)
        q_tgt /= max(float(np.linalg.norm(q_tgt)), 1e-12)
        markers += self._gripper_markers(
            x_target, q_tgt, id_offset=10,
            rgba=(0.2, 0.4, 1.0, 0.45),
            frame_id=frame_id, namespace=namespace, stamp=stamp)

        # --- Cyan arrow x_ref -> x_target (ID 20) ----------------------------
        arrow = Marker()
        arrow.header.frame_id = frame_id
        arrow.header.stamp = stamp
        arrow.ns = namespace
        arrow.id = 20
        arrow.type = Marker.ARROW
        arrow.action = Marker.ADD
        arrow.pose.orientation.w = 1.0
        arrow.points = [
            Point(x=float(self._x_ref[0]), y=float(self._x_ref[1]), z=float(self._x_ref[2])),
            Point(x=float(x_target[0]), y=float(x_target[1]), z=float(x_target[2])),
        ]
        arrow.scale.x = 0.008
        arrow.scale.y = 0.02
        arrow.scale.z = 0.03
        arrow.color = ColorRGBA(r=0.0, g=0.9, b=1.0, a=0.9)
        markers.append(arrow)

        self.pub_markers.publish(MarkerArray(markers=markers))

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

    def _publish_reference(self, v_lin, v_ang):
        msg = QpTarget()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_footprint"
        msg.pose.position.x = float(self._x_ref[0])
        msg.pose.position.y = float(self._x_ref[1])
        msg.pose.position.z = float(self._x_ref[2])
        msg.pose.orientation.x = float(self._q_ref[0])
        msg.pose.orientation.y = float(self._q_ref[1])
        msg.pose.orientation.z = float(self._q_ref[2])
        msg.pose.orientation.w = float(self._q_ref[3])
        msg.twist.linear.x = float(v_lin[0])
        msg.twist.linear.y = float(v_lin[1])
        msg.twist.linear.z = float(v_lin[2])
        msg.twist.angular.x = float(v_ang[0])
        msg.twist.angular.y = float(v_ang[1])
        msg.twist.angular.z = float(v_ang[2])
        msg.duration = self.gen_tau
        self.pub_blended.publish(msg)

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
