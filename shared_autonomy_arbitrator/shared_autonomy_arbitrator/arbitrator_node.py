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
  * [REMOVED] prodmp_target_topic -- the arbitrator no longer subscribes to
        the STREAMED ProDMP reference. Instead, v_prodmp is computed internally
        as a PHASE-TRIGGERED lookup: at each tick the arbitrator finds the
        point j* via the phase variable and reads the mean velocity
        mu_dot_t[j*] directly from its own precomputed trajectory
        distribution. This eliminates the clock desynchronisation problem
        where the reference generator would run ahead of (or behind) the
        human's actual progress along the task.
  * generalization_topic (/prodmp/generalization/<arm>, Float64MultiArray,
        LATCHED) -- the reference generator's resolved goal GENERALIZATION
        (start, goal, orientation goal, tau). The arbitrator's own trajectory
        distribution (mu_t/mu_dot_t/sigma_t) is rebuilt from this via the same
        gamma/R spatial scaling the reference generator uses, so arbitration +
        haptic feedback track the SAME generalized path shown in RViz. Without
        this the tables would be the raw offline nominal (trained start/goal),
        which pulls the handle to the OFFLINE goal even when the motion has
        been generalized to a different (e.g. perception/grasp-derived) goal.
        The arbitration loop no-ops until the first broadcast arrives.
  * blended_target_topic (/qp/target_state/<arm>, QpTarget) -- the FINAL
        blended command. The QP controller always listens on this topic
        regardless of mode, so this is the only node allowed to publish here
        while teleop.mode='shared' is active.

Pose generation: instead of interpolating the ProDMP and human target poses
(which are computed independently and may be far apart), the blended POSE is
obtained by INTEGRATING the blended velocity over time. This is more
physically consistent: the blended velocity v_cmd is the single source of
truth for authority allocation, and the pose published to the QP is just the
natural consequence of that velocity evolving over time.

  p_target(t+dt) = p_target(t) + v_cmd_linear * dt
  q_target(t+dt) = exp(v_cmd_angular * dt / 2) * q_target(t)

The integrator is seeded from the current EE pose the first time all inputs
are available. This matches how target_manager itself works (integrating
device velocity into the next target pose).

Phase-triggered ProDMP reference: instead of running an independent DMP
rollout on its own clock (which desynchronises from the human), the
arbitrator looks up v_prodmp = mu_dot_t[j*] from the precomputed mean
velocity distribution at the nearest trajectory point. The reference is
always contextually relevant to where the human actually is right now.
The prodmp_reference_generator node IS required at startup: it owns goal
selection (including any perception/grasp-derived goal) and broadcasts the
resolved generalization (see generalization_topic above) that the arbitrator
rebuilds its tables from. It is not in the per-tick streamed data path, but
the arbitrator will wait for its one-shot latched broadcast before arbitrating.
"""
from __future__ import annotations

import os

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, HistoryPolicy

from geometry_msgs.msg import Vector3
from std_msgs.msg import Float64, Float64MultiArray, String
from triago_qp_msgs.msg import QpState, QpTarget

from prodmp_processing.prodmp_core import ProDMP, ProDMPConfig, required_settle_time
from prodmp_processing.prodmp_extractor import (
    _quat_conjugate, _quat_multiply, _quat_to_rotvec,
    rotvec_rate_to_angular_velocity)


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

        # ------------------------------------------------------------------
        # Trajectory distribution: built LAZILY from the reference generator's
        # goal-GENERALIZATION broadcast, NOT from the raw offline nominal.
        # ------------------------------------------------------------------
        # Previously this precomputed mu_t/mu_dot_t/sigma_t directly from the
        # nominal (y0_nom, g_nom) loaded from the .npz. That is the offline
        # trajectory — it ends at the TRAINED goal and starts at the TRAINED
        # start, ignoring both the live EE anchor and any perception/grasp-
        # derived goal. The reference generator (prodmp_reference_generator),
        # however, generalizes the motion to the current EE start and the
        # actual goal (Eq. 5/6 spatial scaling) and publishes that on
        # /prodmp/generalization/<arm>. Using the nominal here made the haptic
        # guidance / blend pull toward the OFFLINE goal even though RViz showed
        # the generalized path to the real goal (the reported bug).
        #
        # So we now DEFER the table build until that broadcast arrives and then
        # reconstruct the SAME generalized trajectory the reference generator
        # rolls out. All tables/phase state live behind self._tables_ready and
        # are (re)built in _rebuild_tables(); the arbitration loop no-ops until
        # then.
        self.mu_t = None
        self.sigma_t = None
        self.mu_dot_t = None
        self.mu_t_ori = None
        self.sigma_t_ori = None
        self.mu_dot_t_ori = None
        self._n_traj = 0
        self._tables_ready = False
        # Generalized start/goal/tau in effect (set by _rebuild_tables). Default
        # to the nominal so any diagnostic reading them before the broadcast is
        # still sane.
        self.gen_start = np.array(self.y0_nom, dtype=float)
        self.current_goal = np.array(self.g_nom, dtype=float)
        self.current_g_ori = (np.array(self.g_ori_nom, dtype=float)
                              if self.has_orientation else np.zeros(3))
        self.gen_tau = float(self.tau_avg)
        self._last_generalization = None  # dedupe identical broadcasts

        # ------------------------------------------------------------------
        # State variables
        # ------------------------------------------------------------------
        self.ee_position = None  # Current EE position (3,)
        self.ee_quaternion = None  # Current EE quaternion xyzw (4,)
        self.ee_rotvec = None  # Current EE rotation vector relative to q0_nom (3,)
        self.human_target = None  # Latest QpTarget from teleop (pose + twist)
        self.human_stamp = None  # Time of last human input
        self.active_arm = None  # Currently active arm from virtuose

        # Linear channel state
        self.M_Da_lin = 0.0  # Running average of linear Mahalanobis distance
        self.alpha_lin = 1.0  # Linear authority weight (1 = full autonomy)

        # Angular channel state
        self.M_Da_ang = 0.0  # Running average of angular Mahalanobis distance
        self.alpha_ang = 1.0  # Angular authority weight (1 = full autonomy)

        # Phase / canonical / integrator state. These depend on the trajectory
        # tables (self._n_traj, self._arc_len) and on the generalized tau, so
        # they are fully (re)initialised by _reset_phase_state() every time the
        # generalized tables are (re)built from a generalization broadcast. The
        # defaults below only exist so the object is well-formed before the
        # first broadcast (the arbitration loop no-ops until _tables_ready).
        self._dt_loop = 1.0 / self.rate_hz  # Timer period [s]
        self.phase_idx = 0.0
        self._y0_capture = None
        self._d0_goal = None
        self._task_start_time = None  # set on first goal_distance evaluation
        self._arc_len = None
        self._arc_total = 1e-9
        self._arc_prev_idx = None
        self._phase_idx_max = 0
        self._canonical_s = 1.0
        self._canonical_e = np.zeros(3)
        self._canonical_tau_nominal = self.tau_avg * self.canonical_tau_inflation
        self._canonical_tau = self._canonical_tau_nominal
        self._canonical_tau_max = self._canonical_tau_nominal * max(
            1.0, self.canonical_tau_max_multiplier)
        self._canonical_j_last = 0
        self._integrated_pos = None   # (3,) or None before init
        self._integrated_quat = None  # (4,) xyzw or None before init
        self._v_prodmp_state = np.zeros(3)      # closed-loop DMP velocity state (linear)
        self._v_prodmp_ori_state = np.zeros(3)  # closed-loop DMP velocity state (orientation)

        # ------------------------------------------------------------------
        # ROS interfaces
        # ------------------------------------------------------------------
        # Subscribers
        self.sub_ee = self.create_subscription(
            QpState, self.ee_state_topic, self._ee_callback, 10)
        self.sub_human = self.create_subscription(
            QpTarget, self.human_target_topic, self._human_callback, 10)
        # NOTE: prodmp_target_topic subscription removed — v_prodmp is now
        # looked up directly from the precomputed trajectory velocity table
        # (phase-triggered reference). No independent reference generator
        # rollout is needed for the arbitration loop.
        self.sub_active_arm = self.create_subscription(
            String, self.active_arm_topic, self._active_arm_callback, 10)
        # Goal-generalization broadcast from prodmp_reference_generator. LATCHED
        # (transient_local) QoS so we still receive the last broadcast even if
        # the arbitrator subscribes after the reference generator has already
        # published it. Rebuilds the generalized trajectory tables on receipt.
        gen_qos = QoSProfile(
            depth=1, history=HistoryPolicy.KEEP_LAST,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.sub_generalization = self.create_subscription(
            Float64MultiArray, self.generalization_topic,
            self._generalization_callback, gen_qos)

        # Publishers
        self.pub_blended = self.create_publisher(QpTarget, self.blended_target_topic, 10)
        self.pub_alpha_lin = self.create_publisher(Float64, '/arbitrator/alpha_lin', 10)
        self.pub_alpha_ang = self.create_publisher(Float64, '/arbitrator/alpha_ang', 10)
        self.pub_C_R_lin = self.create_publisher(Float64, '/arbitrator/C_R_lin', 10)
        self.pub_C_H_lin = self.create_publisher(Float64, '/arbitrator/C_H_lin', 10)
        self.pub_C_R_ang = self.create_publisher(Float64, '/arbitrator/C_R_ang', 10)
        self.pub_C_H_ang = self.create_publisher(Float64, '/arbitrator/C_H_ang', 10)
        self.pub_j_star = self.create_publisher(Float64, '/arbitrator/j_star', 10)

        # --- Human-confidence DECOMPOSITION diagnostics --------------------
        # C_H = exp(-M_Da / q) collapses several very different situations into
        # one opaque number, so a low C_H alone can't tell you WHY it is low:
        # is the operator genuinely far off the path, or is the covariance tube
        # so tight (e.g. at the terminal phase, where all demos converge to the
        # goal) that even a few-mm offset explodes the Mahalanobis distance?
        # These two Float64MultiArray topics publish the full decomposition per
        # channel every tick so the confidence can be judged for reasonableness.
        # LAYOUT (11 floats), same for lin and ang (ang in rotation-vector rad):
        #   [0] euclidean_err   ||x_eval - mu||           (m / rad)
        #   [1] M_D             raw Mahalanobis distance   (unitless)
        #   [2] M_Da            T_f-smoothed Mahalanobis   (unitless)
        #   [3] C_H             exp(-M_Da / q)             (0..1)
        #   [4] sigma_rms       sqrt(trace(Sigma)/3)       (m / rad) tube "radius"
        #   [5..7] err_{x,y,z}  signed per-axis deviation  (m / rad)
        #   [8..10] std_{x,y,z} per-axis std sqrt(Sigma_ii)(m / rad)
        # With these you can read off, e.g., "err=2 cm but std=2 mm -> M_D~10 ->
        # C_H~0.5" and decide whether that tube width is realistic for a human.
        self.pub_conf_debug_lin = self.create_publisher(
            Float64MultiArray, '/arbitrator/confidence_debug_lin', 10)
        self.pub_conf_debug_ang = self.create_publisher(
            Float64MultiArray, '/arbitrator/confidence_debug_ang', 10)
        # Diagnostics for the 'canonical' phase_method (Eq. 13-14 adaptive
        # timing for recovery) — published every tick regardless of the
        # active phase_method (harmless/constant when a different method is
        # active) so tuning a run just means switching phase_method and
        # looking at the same two topics.
        self.pub_canonical_tau = self.create_publisher(Float64, '/arbitrator/canonical_tau', 10)
        self.pub_canonical_error_norm = self.create_publisher(
            Float64, '/arbitrator/canonical_error_norm', 10)
        # The canonical ODE's OWN phase value s in (0, 1] (self._canonical_s).
        # This is NOT the same thing as /arbitrator/j_star: j_star is a table
        # INDEX shared by every phase_method (goal_distance, tangent_projection,
        # arc_length, canonical alike), whereas canonical_phase_s is the raw
        # decaying state variable that the 'canonical' method's own ODE
        # integrates online (see _step_canonical_phase). Diagnosing the
        # idle-freeze / soft-slowdown / good-tracking regimes described in
        # that docstring requires looking at s(t) directly, not at j_star
        # (which is only a re-quantised/inverted view of s onto the
        # tau_avg-based lookup table). Published every tick, same as the
        # other two canonical diagnostics above (harmless/constant when a
        # different phase_method is active).
        self.pub_canonical_phase_s = self.create_publisher(
            Float64, '/arbitrator/canonical_phase_s', 10)

        # Phase-locked guidance target (mu(s), mu_dot(s)) + confidence->gain
        # scalars, consumed by the haption_force_manager trajectory_guidance
        # strategy to render the spring-damper pull on the handle.
        self.pub_guidance = self.create_publisher(QpTarget, self.guidance_target_topic, 10)
        # Blended reference (integrated blended pose + blended twist v_cmd),
        # published every tick for the 'blended_guidance' haptic support
        # strategy (and for plotting). Decoupled from the QP command topic so
        # the blend can be FELT even when it is not being sent to the robot.
        self.pub_blended_ref = self.create_publisher(
            QpTarget, self.blended_reference_topic, 10)
        self.pub_gain_lin = self.create_publisher(Float64, '/arbitrator/guidance_gain_lin', 10)
        self.pub_gain_ang = self.create_publisher(Float64, '/arbitrator/guidance_gain_ang', 10)
        # Per-axis position stiffness SCALE in [0,1] from the covariance at the
        # current phase point (x,y,z components). The haptic layer multiplies
        # its configured max stiffness by this per axis, so the guidance tube
        # is tight where the demonstrations agreed and compliant where they
        # varied. This is the covariance-dependent stiffness the operator wants.
        self.pub_stiffness_scale_lin = self.create_publisher(
            Vector3, '/arbitrator/guidance_stiffness_scale_lin', 10)
        # Per-axis ANGULAR stiffness scale in [0,1] from the orientation
        # covariance at the current phase, same idea as the linear one. Keeps
        # the torque soft where the demonstrated orientation varied, which
        # (together with angular damping) prevents the oscillation seen when a
        # uniformly-stiff orientation spring is driven by small twists.
        self.pub_stiffness_scale_ang = self.create_publisher(
            Vector3, '/arbitrator/guidance_stiffness_scale_ang', 10)

        # Active phase method, republished at 1 Hz so the live plotter can label
        # the progress plot with the behaviour actually in use.
        self.pub_phase_method = self.create_publisher(String, '/arbitrator/phase_method', 10)
        self._phase_method_timer = self.create_timer(1.0, self._publish_phase_method)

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
        # Minimum speed [m/s or rad/s] for the human command to be considered
        # "active". Below this, the operator is treated as idle (alpha=0, no
        # ProDMP engagement). Prevents the arm from drifting when target_manager
        # publishes zero-velocity QpTargets at its control rate while the
        # Haption is not being touched.
        self.declare_parameter('human_velocity_deadband', 0.005)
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

        # --- Phase coupling (progress variable) ---------------------------
        # The phase is a monotone progress index along the learned trajectory
        # that advances as the operator moves ALONG the path tangent. This
        # replaces the instantaneous (jumpy, non-monotone) nearest-point
        # search: the target point mu(s) and its velocity mu_dot(s) now evolve
        # smoothly with the operator's intent.
        #   phase_gain: scales the phase-advance rate. With arc-length
        #     normalisation ON it is dimensionless (1.0 => phase advances by the
        #     exact fraction of path length the operator traversed); with it OFF
        #     it has units of index/meter.
        #   phase_arclength_normalize: divide the tangential advance by the
        #     local spatial step ||mu[j+1]-mu[j]|| so phase tracks fraction of
        #     path traversed regardless of the trajectory's speed profile.
        self.declare_parameter('phase_gain', 1.0)
        self.declare_parameter('phase_arclength_normalize', True)

        # Phase estimation method:
        #   'goal_distance' (default): estimate progress from the CURRENT
        #       distance to the goal relative to the initial distance (Cai &
        #       Liu 2023, Eq. 3): time-to-go t = ||y_s - y_g|| / ||y_0 - y_g|| * T,
        #       progress = 1 - t/T, index = progress * T / dt. This maps the
        #       operator's spatial position directly to the trajectory point and
        #       is naturally robust to pauses (position unchanged -> phase held),
        #       unlike accumulating the tangential velocity.
        #   'tangent_projection': the previous method (advance a monotone phase
        #       by the human's tangential velocity).
        #   'arc_length': project the current EE onto the learned path and use
        #       the cumulative ARC LENGTH at that point as the progress. Handles
        #       curved reaches (that arc away from the goal before returning)
        #       correctly, since it measures distance ALONG the curve, not to
        #       the endpoint. Uses a local windowed nearest-point search
        #       (arc_search_window_idx) to stay smooth and avoid snapping across
        #       near-self-intersections.
        #   'canonical': roll out the phase using the DMP's OWN canonical decay
        #       equation s(t) = exp(-(alpha_s/tau) * t), integrated ONLINE
        #       tick-by-tick (not looked up from the precomputed table), with
        #       tau initialised to an INFLATED multiple of the nominal task
        #       duration (tau_avg) so the phase rolls out slower than the
        #       demonstrated execution by construction. The phase only
        #       integrates while the human is actively teleoperating (hard
        #       freeze when idle, same gate as the other methods), and while
        #       active, tau is additionally modulated online by the Eq. 13-14
        #       adaptive-timing-for-recovery law (see canonical_alpha_e/
        #       canonical_k_c/canonical_tau_inflation/
        #       canonical_tau_max_multiplier below): growing tracking error
        #       inflates tau further (slowing down for recovery), small error
        #       relaxes tau back toward the inflated nominal. See the
        #       _step_canonical_phase docstring for the full derivation.
        self.declare_parameter('phase_method', 'goal_distance')
        # Which signal the phase AND the human-confidence Mahalanobis are
        # evaluated on:
        #   'teleop_target' (default): the reference the operator is IMPOSING
        #       (/teleop/target_state/<arm>). This is the same signal the
        #       guidance spring anchors to and the blend acts on, so the phase,
        #       mu(s) and the feedback are all consistent. Crucially it removes
        #       the QP tracking lag from the guidance loop: evaluating the phase
        #       on the real EE closes the loop guidance->handle->EE through the
        #       controller's lag, which causes confusing/unstable feedback.
        #   'robot_ee': the real end-effector pose (/qp_debug/ee_real).
        self.declare_parameter('phase_source', 'teleop_target')
        # Half-width [indices] of the local search window for the 'arc_length'
        # projection. Larger tolerates faster motion / bigger per-tick jumps;
        # smaller is more robust to path self-proximity. The first tick uses a
        # global search to initialise.
        self.declare_parameter('arc_search_window_idx', 15)
        # If true, the phase index is clamped MONOTONE (non-decreasing): moving
        # backward HOLDS the phase at the furthest progress reached (the target
        # stays ahead and pulls you forward) instead of rewinding to follow you.
        # Applies to 'goal_distance' and 'arc_length' ('tangent_projection' is
        # always monotone by construction). Default false = phase follows you
        # back when you retreat.
        self.declare_parameter('phase_forward_only', False)

        # --- 'canonical' phase method: adaptive timing for recovery -------
        # Only used when phase_method == 'canonical'. Implements the paper's
        # Sec. III-C "Adaptive Timing for Recovery":
        #   e_dot = alpha_e * (x_actual - x_DMP - e)                  (Eq. 13)
        #   tau   = tau_nominal_inflated + k_c * ||e||^2              (Eq. 14)
        # x_actual is the operator's imposed target (same phase_source
        # signal used everywhere else - teleop_target or robot_ee) and x_DMP
        # is the DMP's mean output mu(s) at the CURRENT phase index. The raw
        # instantaneous error is deliberately NOT plugged into Eq. 14
        # directly - it is first passed through the first-order filter of
        # Eq. 13, which is what makes the resulting tau change smooth and
        # bounded rather than a jumpy, noise-sensitive reaction to every small
        # tracking blip.
        #
        # Multiplier applied to tau_avg (the nominal, demonstrated task
        # duration loaded from the model) to obtain the INFLATED nominal tau
        # the canonical phase starts from and relaxes back toward when
        # tracking is good. >1.0 = phase rolls out slower than the
        # demonstrations by construction, independent of any error coupling.
        self.declare_parameter('canonical_tau_inflation', 1.5)
        # Filter gain alpha_e [1/s] for the deviation state e (Eq. 13). Larger
        # -> e tracks the instantaneous deviation faster (less smoothing,
        # more responsive but jumpier tau); smaller -> e (and hence tau)
        # reacts more slowly/smoothly to deviation. Roughly a 1/alpha_e
        # second time constant.
        self.declare_parameter('canonical_alpha_e', 2.0)
        # Gain k_c relating squared filtered-error norm to extra tau (Eq. 14).
        # Larger -> the same tracking deviation produces a bigger slowdown.
        # Units are seconds per (position-error-units)^2, where the combined
        # ||e||^2 mixes meters^2 (position) and weighted radians^2
        # (orientation) - see canonical error norm construction in
        # _step_canonical_phase. Needs task-specific tuning.
        self.declare_parameter('canonical_k_c', 5.0)
        # Practical hard ceiling on tau for the canonical method, expressed as
        # a MULTIPLE of the already-inflated nominal tau (tau_nominal =
        # tau_avg * canonical_tau_inflation). Eq. 14 is unbounded above in the
        # paper - in theory a sustained large deviation self-limits the phase
        # asymptotically, but in practice an unbounded tau means a
        # permanently-parked large deviation (e.g. the operator drifts off
        # and stays there) would let the phase crawl at an imperceptibly slow
        # but never-quite-zero rate forever. Capping tau at a hard multiple
        # of the nominal makes the worst case "phase advances very slowly" a
        # bounded, predictable behaviour instead of an open-ended one.
        self.declare_parameter('canonical_tau_max_multiplier', 5.0)
        # NOTE: the orientation-weighting term needed to combine the position
        # error [m] and orientation (rotation-vector) error [rad] into the
        # single scalar ||e||^2 that drives the one shared tau REUSES
        # 'orientation_weight' above (the same role it already plays in
        # _find_nearest_point, scaling a radians^2 quantity before summing it
        # with a meters^2 quantity) rather than introducing a second,
        # redundant weight parameter to keep tuning.

        # --- Guidance / arbitration mode ----------------------------------
        # 'haptic_only'        : the QP just follows the human's target
        #                        (pass-through); guidance is felt ONLY through
        #                        the Haption handle via the guidance target +
        #                        confidence gain published below.
        # 'haptic_and_blending': ALSO apply the confidence-based velocity blend
        #                        to the QP command (the original behaviour),
        #                        on top of the haptic guidance.
        self.declare_parameter('guidance_mode', 'haptic_only')
        # Guidance target (phase-locked mu(s)/mu_dot(s)) consumed by the
        # haption_force_manager trajectory_guidance strategy. '' -> derived
        # below as /arbitrator/guidance_target/<arm>.
        self.declare_parameter('guidance_target_topic', '')
        # Blended reference (integrated pose from v_cmd + blended twist),
        # published EVERY tick for the haption_force_manager 'blended_guidance'
        # support strategy so the handle can be sprung toward the command the
        # arbitrator actually blends. This is the SAME command forwarded to the
        # QP when guidance_mode == 'haptic_and_blending'; publishing it on its
        # own topic lets the haptic layer render the blend regardless of mode
        # (so you can FEEL where the blend would send the arm before enabling
        # it on the QP). '' -> derived below as /arbitrator/blended_reference/<arm>.
        self.declare_parameter('blended_reference_topic', '')
        # Goal-generalization broadcast from prodmp_reference_generator (start,
        # goal, orientation goal, tau of the actually-generalized trajectory).
        # The arbitrator rebuilds its trajectory tables from this so arbitration
        # and haptic feedback track the SAME generalized path shown in RViz
        # (not the offline nominal). '' -> derived as /prodmp/generalization/<arm>.
        self.declare_parameter('generalization_topic', '')
        # Reference position std-dev [m] for the covariance->stiffness map
        # k_axis = sigma_ref^2 / (sigma_ref^2 + Var_axis(s)). At Var = sigma_ref^2
        # the per-axis stiffness scale is 0.5; Var << sigma_ref^2 -> ~1 (stiff),
        # Var >> sigma_ref^2 -> ~0 (compliant). Set this near the trajectory's
        # typical positional spread so the tube tightens where demos agreed.
        self.declare_parameter('stiffness_sigma_ref_m', 0.02)
        # Minimum per-axis stiffness scale in [0,1]. The covariance map is
        # remapped from [0,1] to [stiffness_scale_min, 1], so even at the
        # HIGHEST variance (lowest confidence) the guidance keeps a feelable
        # minimum pull toward the optimal trajectory instead of vanishing.
        # 0 => original behaviour (can decay to zero); 0.3 => always >= 30% of
        # the configured max stiffness.
        self.declare_parameter('stiffness_scale_min', 0.3)
        # Reference orientation std-dev [rad] for the ANGULAR covariance->
        # stiffness map (same form as the linear one, using the orientation
        # rotation-vector covariance).
        self.declare_parameter('stiffness_sigma_ref_rad', 0.2)
        # --- Autonomous term selection ---
        # 'path_following' (default): the autonomous velocity is a CROSS-TRACK
        #   spring toward the nearest point on the demonstrated path (a geometric
        #   guidance virtual fixture). The operator drives the motion ALONG the
        #   path; the autonomy only corrects the perpendicular deviation. j* is
        #   the nearest-point PROJECTION (the projection IS the phase), so the
        #   guidance and the confidence use one consistent index -- no phase /
        #   forcing-consistency ambiguity.
        # 'dmp_attractor': the previous closed-loop DMP point-attractor + forcing
        #   evaluated on the commanded reference (Option A).
        self.declare_parameter('autonomous_term', 'path_following')
        # Cross-track spring gain [1/s] for path_following: v_perp = K * e_perp,
        # where e_perp is the component of (mu[j*] - x) perpendicular to the path
        # tangent. CONSTANT (NOT covariance-scaled): the authority weight alpha
        # already modulates how much of this enters the blend.
        self.declare_parameter('path_following_gain', 3.0)
        # Orientation alignment gain [1/s] for path_following: drives toward the
        # path orientation mu_ori[j*] at the projected point.
        self.declare_parameter('path_following_gain_ang', 3.0)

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
        self.human_velocity_deadband = gp('human_velocity_deadband').get_parameter_value().double_value
        self.q_lin = gp('q_lin').get_parameter_value().double_value
        self.q_ang = gp('q_ang').get_parameter_value().double_value
        self.T_f = gp('T_f').get_parameter_value().integer_value
        self.C_R_lin_min = gp('C_R_lin_min').get_parameter_value().double_value
        self.C_R_lin_max = gp('C_R_lin_max').get_parameter_value().double_value
        self.C_R_ang_min = gp('C_R_ang_min').get_parameter_value().double_value
        self.C_R_ang_max = gp('C_R_ang_max').get_parameter_value().double_value
        self.orientation_weight = gp('orientation_weight').get_parameter_value().double_value

        self.phase_gain = gp('phase_gain').get_parameter_value().double_value
        self.phase_arclength_normalize = gp('phase_arclength_normalize').get_parameter_value().bool_value
        self.phase_method = str(gp('phase_method').get_parameter_value().string_value).strip().lower()
        if self.phase_method not in ('goal_distance', 'tangent_projection', 'arc_length', 'canonical'):
            self.get_logger().warn(
                f"Unknown phase_method '{self.phase_method}'; expected 'goal_distance', "
                f"'tangent_projection', 'arc_length' or 'canonical'. Falling back to "
                f"'goal_distance'.")
            self.phase_method = 'goal_distance'
        self.arc_search_window = int(gp('arc_search_window_idx').get_parameter_value().integer_value)
        self.phase_forward_only = gp('phase_forward_only').get_parameter_value().bool_value
        self.canonical_tau_inflation = gp('canonical_tau_inflation').get_parameter_value().double_value
        self.canonical_alpha_e = gp('canonical_alpha_e').get_parameter_value().double_value
        self.canonical_k_c = gp('canonical_k_c').get_parameter_value().double_value
        self.canonical_tau_max_multiplier = gp('canonical_tau_max_multiplier').get_parameter_value().double_value
        self.phase_source = str(gp('phase_source').get_parameter_value().string_value).strip().lower()
        if self.phase_source not in ('teleop_target', 'robot_ee'):
            self.get_logger().warn(
                f"Unknown phase_source '{self.phase_source}'; expected 'teleop_target' or "
                f"'robot_ee'. Falling back to 'teleop_target'.")
            self.phase_source = 'teleop_target'
        self.guidance_mode = str(gp('guidance_mode').get_parameter_value().string_value).strip().lower()
        if self.guidance_mode not in ('haptic_only', 'haptic_and_blending'):
            self.get_logger().warn(
                f"Unknown guidance_mode '{self.guidance_mode}'; expected 'haptic_only' or "
                f"'haptic_and_blending'. Falling back to 'haptic_only'.")
            self.guidance_mode = 'haptic_only'
        guidance_target_topic = gp('guidance_target_topic').get_parameter_value().string_value
        self.guidance_target_topic = guidance_target_topic or f'/arbitrator/guidance_target/{self.arm}'
        blended_reference_topic = gp('blended_reference_topic').get_parameter_value().string_value
        self.blended_reference_topic = (
            blended_reference_topic or f'/arbitrator/blended_reference/{self.arm}')
        gen_topic = gp('generalization_topic').get_parameter_value().string_value
        self.generalization_topic = (
            gen_topic or f'/prodmp/generalization/{self.arm}')
        self.stiffness_sigma_ref = gp('stiffness_sigma_ref_m').get_parameter_value().double_value
        self.stiffness_sigma_ref_ang = gp('stiffness_sigma_ref_rad').get_parameter_value().double_value
        self.stiffness_scale_min = float(max(0.0, min(1.0,
            gp('stiffness_scale_min').get_parameter_value().double_value)))
        self.autonomous_term = str(
            gp('autonomous_term').get_parameter_value().string_value).strip().lower()
        if self.autonomous_term not in ('path_following', 'dmp_attractor'):
            self.get_logger().warn(
                f"Unknown autonomous_term '{self.autonomous_term}'; expected "
                f"'path_following' or 'dmp_attractor'. Falling back to 'path_following'.")
            self.autonomous_term = 'path_following'
        self.path_following_gain = float(
            gp('path_following_gain').get_parameter_value().double_value)
        self.path_following_gain_ang = float(
            gp('path_following_gain_ang').get_parameter_value().double_value)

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

    def _report_confidence_range(self):
        """Log the min/median/max of C_R = -log(trace(Sigma)) over the whole
        trajectory, for both channels, and flag when the configured
        C_R_*_min/max bounds fail to bracket that range (=> gain saturated,
        no confidence modulation)."""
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
                "guidance gain is pinned (no modulation). Set C_R_lin_min/max to "
                f"about [{lo:.1f}, {hi:.1f}].")

        if self.has_orientation and self.sigma_t_ori is not None:
            loa, meda, hia = _range(self.sigma_t_ori)
            self.get_logger().info(
                f"[C_R range] angular: min={loa:.2f}, median={meda:.2f}, max={hia:.2f} "
                f"| configured bounds=[{self.C_R_ang_min}, {self.C_R_ang_max}]")
            if self.C_R_ang_max <= loa or self.C_R_ang_min >= hia:
                self.get_logger().warn(
                    "[C_R range] angular bounds do NOT overlap the real C_R range -> "
                    "guidance gain is pinned (no modulation). Set C_R_ang_min/max to "
                    f"about [{loa:.1f}, {hia:.1f}].")

    # ------------------------------------------------------------------
    # Goal-generalization: rebuild the trajectory tables from the broadcast
    # ------------------------------------------------------------------
    def _generalization_callback(self, msg: Float64MultiArray):
        """Rebuild the generalized trajectory tables from the reference
        generator's broadcast (see the publisher in prodmp_reference_generator).

        Layout (11 floats): start_pos(3), goal(3), g_ori_rotvec(3), tau(1),
        has_orientation(1). Identical consecutive broadcasts are ignored so a
        latched re-delivery does not reset the phase mid-run.
        """
        data = list(msg.data)
        if len(data) < 10:
            self.get_logger().warn(
                f"Ignoring malformed generalization broadcast (len={len(data)}, "
                f"expected >= 10).")
            return
        if self._last_generalization is not None and np.allclose(
                np.array(data[:10]), np.array(self._last_generalization[:10]), atol=1e-9):
            return  # unchanged (latched redelivery) — keep current phase state

        start_pos = np.array(data[0:3], dtype=float)
        goal_pos = np.array(data[3:6], dtype=float)
        g_ori = np.array(data[6:9], dtype=float)
        tau = float(data[9]) if data[9] > 1e-6 else float(self.tau_avg)

        self._last_generalization = data
        self._rebuild_tables(start_pos, goal_pos, g_ori, tau)

    def _rebuild_tables(self, start_pos: np.ndarray, goal_pos: np.ndarray,
                        g_ori: np.ndarray, tau: float):
        """(Re)build mu(s)/mu_dot(s)/Sigma(s) for the GENERALIZED trajectory.

        Position uses the gamma/R spatial generalization (Eq. 5/6) from the
        trained (y0_nom -> g_nom) onto the live (start_pos -> goal_pos), so the
        tables match exactly the rollout the reference generator integrates and
        draws in RViz. Orientation is NOT spatially scaled (same convention as
        the reference generator): it just re-targets the orientation goal g_ori.
        """
        settle = required_settle_time(self.alpha_s, tau, 1e-4)
        n_steps = int((tau + settle) / self.dt) + 1

        _, self.mu_t, self.sigma_t = self.core.generalized_trajectory_distribution(
            self.mu_w, self.sigma_w, start_pos, goal_pos,
            self.y0_nom, self.g_nom, tau, n_steps=n_steps)
        _, self.mu_dot_t, _ = self.core.generalized_velocity_distribution(
            self.mu_w, self.sigma_w, start_pos, goal_pos,
            self.y0_nom, self.g_nom, tau, n_steps=n_steps)

        if self.has_orientation:
            # Orientation: re-target the goal only (no spatial scaling), exactly
            # as prodmp_reference_generator integrates it. Start is rv=0 relative
            # to q0_nom in both nodes.
            _, self.mu_t_ori, self.sigma_t_ori = self.core.trajectory_distribution(
                self.mu_w_ori, self.sigma_w_ori, np.zeros(3), g_ori,
                tau, n_steps=n_steps)
            _, self.mu_dot_t_ori, _ = self.core.velocity_distribution(
                self.mu_w_ori, self.sigma_w_ori, np.zeros(3), g_ori,
                tau, n_steps=n_steps)
        else:
            self.mu_t_ori = None
            self.sigma_t_ori = None
            self.mu_dot_t_ori = None

        self.gen_start = start_pos
        self.current_goal = goal_pos
        self.current_g_ori = g_ori if self.has_orientation else np.zeros(3)
        self.gen_tau = tau
        self._n_traj = self.mu_t.shape[0]
        self._reset_phase_state()
        self._tables_ready = True

        self.get_logger().info(
            f"Rebuilt GENERALIZED trajectory: {self._n_traj} points, tau={tau:.2f}s, "
            f"start={np.round(start_pos, 3)}, goal={np.round(goal_pos, 3)}, "
            f"has_orientation={self.has_orientation}. Arbitration now tracks the "
            f"goal-generalized path (not the offline nominal).")
        self._report_confidence_range()

    def _reset_phase_state(self):
        """Reset all phase / canonical / integrator state to the start of a
        (re)generalized trajectory. Requires self._n_traj and self.gen_tau."""
        self.phase_idx = 0.0
        self._y0_capture = None
        self._d0_goal = None
        self._task_start_time = None  # "start of task" for the Eq. (4) t_elapsed
        seg_len = np.linalg.norm(np.diff(self.mu_t, axis=0), axis=1)  # (N-1,)
        self._arc_len = np.concatenate([[0.0], np.cumsum(seg_len)])   # (N,)
        self._arc_total = float(self._arc_len[-1]) if self._arc_len[-1] > 1e-9 else 1e-9
        self._arc_prev_idx = None
        self._phase_idx_max = 0
        self._canonical_s = 1.0
        self._canonical_e = np.zeros(3)
        self._canonical_tau_nominal = self.gen_tau * self.canonical_tau_inflation
        self._canonical_tau = self._canonical_tau_nominal
        self._canonical_tau_max = self._canonical_tau_nominal * max(
            1.0, self.canonical_tau_max_multiplier)
        self._canonical_j_last = 0
        # Re-seed the blended-reference integrator from the current EE on the
        # next tick (a new generalization means a new trajectory to shadow).
        self._integrated_pos = None
        self._integrated_quat = None
        self._v_prodmp_state = np.zeros(3)
        self._v_prodmp_ori_state = np.zeros(3)
        # Reset the linear/angular arbitration running state too.
        self.M_Da_lin = 0.0
        self.M_Da_ang = 0.0
        self.alpha_lin = 1.0
        self.alpha_ang = 1.0

    # ------------------------------------------------------------------
    # Subscriber callbacks
    # ------------------------------------------------------------------
    def _ee_callback(self, msg: QpState):
        """Update current end-effector position (and rotation vector) from QpState."""
        ee_field = f"ee_pose_{self.arm}"
        pose = getattr(msg, ee_field)
        self.ee_position = np.array([
            pose.position.x, pose.position.y, pose.position.z])
        self.ee_quaternion = np.array([
            pose.orientation.x, pose.orientation.y,
            pose.orientation.z, pose.orientation.w])

        if self.has_orientation:
            q0_inv = _quat_conjugate(self.q0_nom)
            q_rel = _quat_multiply(q0_inv, self.ee_quaternion)
            self.ee_rotvec = _quat_to_rotvec(q_rel)

    def _human_callback(self, msg: QpTarget):
        """Store the latest full human-desired target (pose + twist)."""
        self.human_target = msg
        self.human_stamp = self.get_clock().now()

    def _active_arm_callback(self, msg: String):
        """Track which arm the operator is currently controlling."""
        self.active_arm = msg.data

    # ------------------------------------------------------------------
    # Arbitration logic
    # ------------------------------------------------------------------
    def _is_human_input_active(self) -> bool:
        """Check if human input is recent AND non-zero.

        target_manager publishes QpTarget at its control rate (100 Hz) even
        when the operator is not moving — the twist is just zero. We must
        distinguish "messages arriving with zero velocity" (human idle, do NOT
        engage ProDMP guidance) from "messages with non-zero velocity" (human
        actively teleoperating, engage arbitration).
        """
        if self.human_stamp is None or self.human_target is None:
            return False
        elapsed = (self.get_clock().now() - self.human_stamp).nanoseconds * 1e-9
        if elapsed > self.human_input_timeout_s:
            return False
        # Check if the human is actually commanding non-trivial velocity.
        # A small threshold avoids treating sensor noise as intentional motion.
        v_lin = np.array([
            self.human_target.twist.linear.x,
            self.human_target.twist.linear.y,
            self.human_target.twist.linear.z])
        v_ang = np.array([
            self.human_target.twist.angular.x,
            self.human_target.twist.angular.y,
            self.human_target.twist.angular.z])
        speed_lin = np.linalg.norm(v_lin)
        speed_ang = np.linalg.norm(v_ang)
        return speed_lin > self.human_velocity_deadband or speed_ang > self.human_velocity_deadband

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
        """Scale human confidence C_H in [0, 1] to C_Hs in [0, 0.5].

        Per the paper (Eq. 12): C_Hs = 0 for the HIGHEST human confidence and
        0.5 for the LOWEST. C_H = exp(-M_Da/q) is high (->1) when the operator
        is ON the path and low (->0) when off it, so C_Hs must DECREASE with
        C_H: C_Hs = 0.5 * (1 - C_H).

        (The previous 0.5 * C_H was inverted: it made C_Hs -> 0.5 when the
        operator was on-path, so alpha = 0.5*sigmoid(C_Rs) + C_Hs spiked to ~1
        the instant the handle was touched -- handing the robot full authority
        exactly when the operator was performing well, which then dragged the
        blended reference off along the pure ProDMP forcing while the operator
        had ~no authority to correct it.)
        """
        return max(0.0, min(0.5, 0.5 * (1.0 - C_H)))

    def _compute_alpha(self, C_Rs: float, C_Hs: float) -> float:
        """alpha(t) = 0.5 * 1/(1 + exp(-C_Rs)) + C_Hs"""
        sigmoid = 1.0 / (1.0 + np.exp(-C_Rs))
        return 0.5 * sigmoid + C_Hs

    @staticmethod
    def _integrate_quaternion(q: np.ndarray, omega: np.ndarray, dt: float) -> np.ndarray:
        """Integrate angular velocity omega (3,) over dt into quaternion q (xyzw).

        Uses the exponential map: q_new = dq * q, where
          dq = [sin(angle/2) * axis, cos(angle/2)]  with angle = ||omega|| * dt.

        Falls back to first-order Taylor expansion when angle is near zero to
        avoid division by a tiny norm.
        """
        angle = np.linalg.norm(omega) * dt
        if angle < 1e-12:
            # First-order: dq ≈ [omega * dt / 2, 1]
            dq = np.array([*(omega * dt * 0.5), 1.0])
        else:
            axis = omega / np.linalg.norm(omega)
            half_angle = angle * 0.5
            dq = np.array([
                axis[0] * np.sin(half_angle),
                axis[1] * np.sin(half_angle),
                axis[2] * np.sin(half_angle),
                np.cos(half_angle)])
        # Hamilton product dq * q (both in xyzw convention)
        q_new = _quat_multiply(dq, q)
        # Renormalise to prevent drift
        n = np.linalg.norm(q_new)
        if n > 1e-12:
            q_new /= n
        return q_new

    def _compute_phase_index(self, x_r: np.ndarray, v_human_linear: np.ndarray,
                             human_active: bool, rv_r: np.ndarray = None) -> int:
        """Return the trajectory index j_star for the current phase.

        'goal_distance' (real-time assistive-control DMP paper, Eq. 3):
        synchronise the DMP phase to the OPERATOR by estimating task progress
        from the spatial distance still to cover, relative to the initial
        distance,
            t_togo   = T * ||x - g|| / ||x0 - g||,                        (3)
            progress = 1 - t_togo / T,   index = progress * T / dt.
        This advances only as the operator moves toward the goal and FREEZES on
        a pause (distance unchanged) -- the pause-robust, human-synchronised
        behaviour the paper targets -- and never runs ahead of the operator. x
        is the operator's imposed pose (x_eval, honouring phase_source), g is the
        CURRENT generalized goal, x0 is the captured start, T is gen_tau.
        NOTE: the paper's Eq. (4) canonical form exp(-alpha_s*T*t_togo /
        (t_togo + t_elapsed)) is deliberately NOT used for this index: with
        alpha_s*T large it compresses to ~0 for almost the whole reach (pinning
        the index at the start and making the guidance spring fight forward
        motion) and is directionally opposite to the table's canonical order.

        'tangent_projection': advance a monotone phase by the human's
        tangential velocity (the previous method).

        'canonical': roll out the DMP's own canonical decay ODE online (see
        _step_canonical_phase), gated hard by human_active and with tau
        modulated by the Eq. 13-14 adaptive-timing-for-recovery law. Bypasses
        the shared forward-only/arc-window bookkeeping below because it is a
        genuinely different kind of phase variable (a decaying ODE state, not
        a position-derived index) — see _step_canonical_phase for its own
        (still monotone-by-construction, since s only decays) handling.
        """
        if self.phase_method == 'canonical':
            return self._step_canonical_phase(x_r, rv_r, human_active)

        if self.phase_method == 'tangent_projection':
            self._advance_phase(v_human_linear, human_active)
            return max(0, min(self._n_traj - 1, int(round(self.phase_idx))))

        if self.phase_method == 'arc_length':
            # Project the EE onto the path via a LOCAL windowed nearest-point
            # search (global on the first tick), then use that index (its
            # cumulative arc length is the progress). Windowing keeps the
            # projection smooth and avoids snapping across path self-proximity.
            if self._arc_prev_idx is None:
                lo, hi = 0, self._n_traj - 1
            else:
                w = max(1, self.arc_search_window)
                lo = max(0, self._arc_prev_idx - w)
                hi = min(self._n_traj - 1, self._arc_prev_idx + w)
            diffs = self.mu_t[lo:hi + 1] - x_r[None, :]
            j = lo + int(np.argmin(np.sum(diffs ** 2, axis=1)))
        else:
            # goal_distance: canonical-phase ESTIMATION (per the real-time
            # assistive-control DMP paper). Rather than integrating the
            # canonical ODE on wall-time (which keeps advancing when the
            # operator pauses and desynchronises the DMP from the human), the
            # phase is estimated from the operator's spatial progress toward the
            # goal, regularised by the elapsed task time, in two steps:
            #
            #   (3) time-to-go:   t_togo = T * ||x - g|| / ||x0 - g||
            #   (4) phase estimate:
            #        phase_est = exp( -alpha_s * T * t_togo / (t_togo + t_elapsed) )
            #
            # where T is the DMP's trained time constant (gen_tau, i.e. the
            # generalized tau), x is the operator's imposed pose (x_eval, so it
            # respects phase_source), g is the CURRENT (generalized) goal, x0 is
            # the captured start pose, and t_elapsed is the wall time since this
            # task/trajectory started. phase_est lies in (0, 1]: ~0 at the start
            # of the reach and -> 1 as the operator reaches the goal, so it is
            # used directly as normalised progress onto the trajectory table.
            if self._y0_capture is None:
                self._y0_capture = x_r.copy()
                self._d0_goal = float(np.linalg.norm(self._y0_capture - self.current_goal))
                # "Start of the task" (kept for a possible Eq. (4) forcing-
                # retrieval use; NOT used for the index, see note below). Reset
                # by _reset_phase_state on a new generalization broadcast.
                self._task_start_time = self.get_clock().now()
            d0 = self._d0_goal if (self._d0_goal is not None and self._d0_goal > 1e-6) else 1e-6
            d_now = float(np.linalg.norm(x_r - self.current_goal))
            dist_ratio = max(0.0, min(1.0, d_now / d0))   # 1 at start, 0 at goal
            # Eq. (3): time-to-go = T * ||x - g|| / ||x0 - g||   (T = gen_tau);
            # T at the start, 0 at the goal.
            t_togo = self.gen_tau * dist_ratio
            # Progress in [0, 1] used DIRECTLY as the normalised index onto the
            # trajectory table: 0 at the start, 1 at the goal. This advances
            # only as the operator moves toward the goal and FREEZES on a pause
            # (distance unchanged) -- the pause-robust, human-synchronised
            # behaviour the paper targets -- and never runs ahead of the human.
            #
            # NOTE: the paper's Eq. (4) canonical form
            #   phase = exp(-alpha_s * T * t_togo / (t_togo + t_elapsed))
            # is intentionally NOT used to build this index. With alpha_s*T
            # large it collapses to ~0 for almost the whole reach (it only rises
            # in the final few % before the goal), which pins the index at the
            # start and makes the guidance spring fight the operator's forward
            # motion. It is also directionally opposite to the table's canonical
            # ordering, so it has no smooth monotone mapping onto the forward-
            # ordered trajectory. The spatial time-to-go (Eq. 3) is the actual
            # human-synchronisation signal and is already pause-robust.
            progress = 1.0 - (t_togo / self.gen_tau)      # == 1 - dist_ratio
            j = int(round(progress * (self.gen_tau / self.dt)))

        j = max(0, min(self._n_traj - 1, j))
        # Optional forward-only clamp: retreating HOLDS the phase at the
        # furthest progress instead of rewinding to follow the operator back.
        if self.phase_forward_only:
            j = max(j, self._phase_idx_max)
        self._phase_idx_max = max(self._phase_idx_max, j)
        # Anchor the arc-length window to the actually-returned index so the
        # local search stays centred on the reported phase.
        self._arc_prev_idx = j
        return j

    def _nearest_point_index(self, x_r: np.ndarray) -> int:
        """Nearest-point projection of x_r onto the mean path -> table index.

        Local windowed search (global on the first tick) reusing the same
        arc_search_window / forward-only handling as the 'arc_length' phase
        method, but callable directly. For path_following this projection IS the
        phase: mu_t[j*] is the closest path point to x_r, so (mu_t[j*] - x_r) is
        (up to discretisation) perpendicular to the path -- the cross-track
        error. The SAME index also feeds the confidence, so guidance and
        authority stay consistent by construction.
        """
        if self._arc_prev_idx is None:
            lo, hi = 0, self._n_traj - 1
        else:
            w = max(1, self.arc_search_window)
            lo = max(0, self._arc_prev_idx - w)
            hi = min(self._n_traj - 1, self._arc_prev_idx + w)
        diffs = self.mu_t[lo:hi + 1] - x_r[None, :]
        j = lo + int(np.argmin(np.sum(diffs ** 2, axis=1)))
        # Optional monotone (forward-only) clamp, shared with the phase methods.
        if self.phase_forward_only:
            j = max(j, self._phase_idx_max)
        self._phase_idx_max = max(self._phase_idx_max, j)
        self._arc_prev_idx = j
        return j

    def _advance_phase(self, v_human_linear: np.ndarray, human_active: bool):
        """Advance the monotone progress phase by the human's tangential motion.

        The phase is a continuous index into the trajectory arrays. At the
        current index j we take the local tangent t_hat = normalize(mu[j+1]-mu[j])
        and the local spatial step ds_local = ||mu[j+1]-mu[j]||. The phase
        advances by the human's velocity component ALONG that tangent:

            without normalisation: d(phase) = phase_gain * <v_human, t_hat> * dt
            with    normalisation: d(phase) = phase_gain * <v_human, t_hat> / ds_local * dt

        Strictly forward: the tangential component is clamped at >= 0, so the
        phase never rewinds (per the chosen 'test strictly forward' setting).
        Phase holds when the human is idle.
        """
        if not human_active:
            return
        j = int(round(self.phase_idx))
        j = max(0, min(self._n_traj - 2, j))  # need j+1 for the tangent
        seg = self.mu_t[j + 1] - self.mu_t[j]
        ds_local = float(np.linalg.norm(seg))
        if ds_local < 1e-9:
            return  # degenerate (stationary segment) — don't advance
        t_hat = seg / ds_local
        v_tan = float(np.dot(v_human_linear, t_hat))
        v_tan = max(0.0, v_tan)  # strictly forward
        if self.phase_arclength_normalize:
            d_phase = self.phase_gain * (v_tan / ds_local) * self._dt_loop
        else:
            d_phase = self.phase_gain * v_tan * self._dt_loop
        self.phase_idx = min(float(self._n_traj - 1), self.phase_idx + d_phase)

    def _step_canonical_phase(self, x_r: np.ndarray, rv_r: np.ndarray,
                              human_active: bool) -> int:
        """Roll out the canonical phase ODE online and return the shared j_star.

        This is the SIMPLEST possible phase law requested: the phase is just
        the DMP's own canonical decay equation s(t) = exp(-(alpha_s/tau) * t),
        integrated tick-by-tick in REAL TIME (as opposed to every other
        phase_method here, which derives a table index j from the operator's
        CURRENT POSITION each tick). tau starts INFLATED relative to the
        nominal demonstrated duration (tau_avg * canonical_tau_inflation), so
        by construction the canonical clock runs slower than the
        demonstrations even with perfect tracking - the operator gets more
        real time per unit of task progress than the demos took.

        Two independent gating mechanisms are layered on top of that base
        rollout, per the user's explicit design split:
          1. HARD FREEZE (idle gate): while the human is not actively
             teleoperating (human_active is False), ds is EXACTLY zero - we
             skip the integration step entirely and re-return the last held
             index. This is "deliberately not moving": no decay, no error
             filtering, nothing advances. This mirrors the hard idle gate
             already used by every other phase_method via human_active.
          2. SOFT ADAPTIVE SLOWDOWN (Eq. 13-14, "Adaptive Timing for
             Recovery"): while the human IS active but tracking the DMP
             poorly (large sustained deviation between what they are
             imposing and what the DMP currently prescribes), tau is
             inflated FURTHER, slowing the canonical clock down (more real
             time per unit phase) to give recovery time; when tracking is
             good, tau relaxes back down toward the inflated nominal and the
             phase resumes its normal (still inflated-vs-demo) pace.
        These are deliberately different mechanisms: (1) is a binary
        stop/go switch on teleoperation itself, (2) is a continuous law on
        tracking QUALITY while teleoperating. A parked-but-technically-moving
        operator who tracks badly is handled by (2), not by (1).

        Table-index mapping: mu_t/sigma_t/mu_dot_t (and the orientation
        equivalents) were precomputed over nominal time using tau_avg (see
        __init__: `self.core.trajectory_distribution(..., self.tau_avg, ...)`,
        so table row j corresponds to nominal elapsed time j*dt and nominal
        phase s_table(j) = exp(-(alpha_s/tau_avg) * j*dt). Rather than
        precomputing a SECOND table at the inflated/modulated tau (which
        would also have to be rebuilt every tick as tau changes), we invert
        the table's own phase formula: given our online s, the equivalent
        nominal-time table row is
            t_equiv = -(tau_avg / alpha_s) * ln(s)   =>   j = round(t_equiv / dt).
        Since s only decreases (tau_eff > 0 always), j is monotone
        non-decreasing by construction - no separate forward-only clamp is
        needed for this method.
        """
        if not human_active:
            # Hard freeze: ds = 0 exactly. Do not touch s, e or tau - simply
            # re-report the index we were already sitting at.
            return self._canonical_j_last

        # --- Eq. 13: filtered tracking-error state -------------------------
        # x_DMP is the DMP's mean output at the phase index we are CURRENTLY
        # sitting at (i.e. computed from last tick's s, before this tick's
        # advance) - not a future/target index, per the paper's causal
        # feedback law.
        j_now = self._canonical_j_last
        x_dmp_pos = self.mu_t[j_now]
        err_pos = x_r - x_dmp_pos  # meters

        if self.has_orientation and rv_r is not None and self.mu_t_ori is not None:
            x_dmp_ori = self.mu_t_ori[j_now]
            err_ori = rv_r - x_dmp_ori  # radians
            # Combine position [m] and orientation [rad] deviation into ONE
            # error vector so a SINGLE tau results (the user's requirement
            # that the phase stay unique, not split per channel). The two
            # quantities are not on the same physical scale, so we pre-scale
            # the orientation part by sqrt(orientation_weight) BEFORE
            # concatenating: squaring this combined vector later then gives
            # ||e||^2 = ||e_pos||^2 + orientation_weight * ||e_ori||^2,
            # exactly mirroring the existing pos_dist_sq + orientation_weight
            # * ori_dist_sq pattern used in _find_nearest_point, rather than
            # inventing a new/inconsistent weighting convention.
            raw_err = np.concatenate([err_pos, np.sqrt(self.orientation_weight) * err_ori])
        else:
            raw_err = err_pos

        if self._canonical_e.shape != raw_err.shape:
            # Defensive resize (e.g. has_orientation state changed at
            # runtime, which shouldn't happen, but avoids a hard crash).
            self._canonical_e = np.zeros_like(raw_err)

        # Exact solution of e_dot = alpha_e * (raw_err - e) over one tick,
        # treating raw_err as constant across dt_loop (standard first-order
        # low-pass discretisation). Using the exact exponential update
        # instead of a forward-Euler step keeps the filter stable even if
        # alpha_e * dt_loop is not small, and is why the raw instantaneous
        # error never reaches Eq. 14 directly - only this smoothed e does.
        decay = float(np.exp(-self.canonical_alpha_e * self._dt_loop))
        self._canonical_e = raw_err + (self._canonical_e - raw_err) * decay

        # --- Eq. 14: error-coupled tau, with a practical safety cap --------
        err_norm_sq = float(np.dot(self._canonical_e, self._canonical_e))
        tau_eff = self._canonical_tau_nominal + self.canonical_k_c * err_norm_sq
        # Eq. 14 is unbounded above in the paper (the authors rely on the
        # closed-loop dynamics to self-limit asymptotically). In practice a
        # sustained large/parked deviation would otherwise leave the phase
        # crawling at an imperceptibly slow but never-quite-zero rate
        # forever, which is operationally indistinguishable from a stall but
        # without ever giving up on "recovery". Capping tau at a configured
        # multiple of the inflated nominal turns that into a bounded,
        # predictable worst case instead.
        tau_eff = min(tau_eff, self._canonical_tau_max)
        self._canonical_tau = tau_eff

        # --- canonical decay step, integrated ONLINE (not table lookup) ----
        # Exact exponential step of s_dot = -(alpha_s/tau_eff) * s over dt_loop
        # (tau_eff treated as constant across the tick), rather than a
        # forward-Euler step, so the roll-out stays numerically well-behaved
        # regardless of loop rate.
        if self.alpha_s <= 1e-9 or tau_eff <= 1e-9:
            # Degenerate configuration (alpha_s misconfigured to ~0, or tau_eff
            # collapsed to ~0) - the canonical ODE has no well-defined decay
            # rate. Rather than divide by ~0 below, hold the phase where it is
            # this tick; this can only happen with a misconfigured alpha_s
            # (dt/tau parameters are validated elsewhere), not in normal use.
            return self._canonical_j_last

        self._canonical_s = self._canonical_s * float(
            np.exp(-(self.alpha_s / tau_eff) * self._dt_loop))
        s_safe = max(self._canonical_s, 1e-12)  # guard log(0) below

        # Invert the PRECOMPUTED table's own (tau_avg-based) phase formula to
        # find which table row currently has this canonical phase value.
        t_equiv = -(self.tau_avg / self.alpha_s) * float(np.log(s_safe))
        j = int(round(t_equiv / self.dt)) if self.dt > 1e-12 else 0
        j = max(0, min(self._n_traj - 1, j))

        self._canonical_j_last = j
        self._phase_idx_max = max(self._phase_idx_max, j)
        return j

    @staticmethod
    def _normalize_confidence(C_R: float, C_R_min: float, C_R_max: float) -> float:
        """Linear map of robot confidence C_R to a guidance gain in [0, 1].

        High C_R (low trajectory variance -> robot confident) -> gain near 1
        (firm haptic pull); low C_R (high variance) -> gain near 0 (soft/free).
        """
        if C_R_max <= C_R_min:
            return 0.0
        g = (C_R - C_R_min) / (C_R_max - C_R_min)
        return float(max(0.0, min(1.0, g)))

    @staticmethod
    def _rotvec_to_quat(rv: np.ndarray) -> np.ndarray:
        """Rotation vector (3,) -> unit quaternion (x, y, z, w)."""
        angle = float(np.linalg.norm(rv))
        if angle < 1e-12:
            return np.array([0.0, 0.0, 0.0, 1.0])
        axis = rv / angle
        half = angle * 0.5
        s = np.sin(half)
        return np.array([axis[0] * s, axis[1] * s, axis[2] * s, np.cos(half)])

    def _guidance_quaternion(self, j_star: int) -> np.ndarray:
        """Absolute orientation target at phase j_star, as a quaternion (xyzw).

        mu_t_ori[j] is a rotation vector RELATIVE to the model reference q0_nom
        (same convention as _ee_callback: q_rel = q0_nom^-1 * q_current, so
        q_absolute = q0_nom * exp(rv)). Falls back to the current EE orientation
        (or identity) when no orientation model is available.
        """
        if self.has_orientation and self.mu_t_ori is not None:
            q_rel = self._rotvec_to_quat(self.mu_t_ori[j_star])
            return _quat_multiply(self.q0_nom, q_rel)
        if self.ee_quaternion is not None:
            return self.ee_quaternion
        return np.array([0.0, 0.0, 0.0, 1.0])

    def _timer_callback(self):
        """Main arbitration loop running at rate_hz."""
        # Need EE position to compute the phase and the Mahalanobis distance.
        # v_prodmp comes from the precomputed trajectory velocity table at j*.
        if self.ee_position is None:
            return
        # The trajectory tables are built lazily from the reference generator's
        # goal-generalization broadcast (see _generalization_callback). Until
        # that arrives, we have no generalized reference to guide toward, so we
        # do NOT emit guidance/blend (which would otherwise fall back to the
        # wrong offline nominal). Log once so a missing broadcast is visible.
        if not self._tables_ready:
            if not getattr(self, '_warned_no_tables', False):
                self.get_logger().warn(
                    f"Waiting for goal-generalization broadcast on "
                    f"{self.generalization_topic} before arbitrating "
                    f"(is prodmp_reference_generator running?).")
                self._warned_no_tables = True
            return

        # Only blend when active arm matches configured arm
        if self.active_arm is not None and self.active_arm != self.arm:
            # Not our arm — pass through the human's target unmodified.
            if self.human_target is not None:
                self.pub_blended.publish(self.human_target)
            return

        # Check if human input is active (shared by both channels)
        human_active = self._is_human_input_active()

        # Extract the human's commanded velocity up front — it drives BOTH the
        # phase advance and (later) the velocity blend.
        if human_active and self.human_target is not None:
            v_human_linear = np.array([
                self.human_target.twist.linear.x,
                self.human_target.twist.linear.y,
                self.human_target.twist.linear.z])
            v_human_angular = np.array([
                self.human_target.twist.angular.x,
                self.human_target.twist.angular.y,
                self.human_target.twist.angular.z])
        else:
            v_human_linear = np.zeros(3)
            v_human_angular = np.zeros(3)

        # Evaluation pose: the phase AND the human-confidence Mahalanobis are
        # computed on the REFERENCE the operator is imposing (the teleop target)
        # when phase_source == 'teleop_target', so they stay consistent with the
        # guidance spring / blend and do NOT close the loop through the QP's
        # tracking lag (which is what destabilised EE-based phase). Falls back to
        # the real EE if no teleop target has arrived yet, or if 'robot_ee'.
        if self.phase_source == 'teleop_target' and self.human_target is not None:
            hp = self.human_target.pose.position
            x_eval = np.array([hp.x, hp.y, hp.z])
            if self.has_orientation:
                hq = self.human_target.pose.orientation
                q_rel = _quat_multiply(
                    _quat_conjugate(self.q0_nom), np.array([hq.x, hq.y, hq.z, hq.w]))
                rv_eval = _quat_to_rotvec(q_rel)
            else:
                rv_eval = None
        else:
            x_eval = self.ee_position
            rv_eval = self.ee_rotvec if self.has_orientation else None

        # Step 1: Determine the shared trajectory point j_star.
        #  * path_following: j_star is the NEAREST-POINT projection of the
        #    evaluated pose onto the path. For path following the projection IS
        #    the phase, so the cross-track guidance AND the confidence use one
        #    consistent index -- there is no phase_method / forcing-consistency
        #    ambiguity to resolve. (This is *why* a projection is used rather
        #    than goal_distance: goal_distance returns a point by distance-to-
        #    goal, which is NOT the nearest point, so mu[j*] - x would not be a
        #    pure cross-track vector and the spring would fight forward motion.)
        #  * dmp_attractor: j_star from the configured phase_method.
        if self.autonomous_term == 'path_following':
            j_star = self._nearest_point_index(x_eval)
        else:
            j_star = self._compute_phase_index(
                x_eval, v_human_linear, human_active, rv_eval)

        # --------------------------------------------------------------
        # Linear (position) channel
        # --------------------------------------------------------------
        C_R_lin = self._compute_robot_confidence(self.sigma_t[j_star])

        M_D_lin = 0.0
        if human_active:
            M_D_lin = self._compute_mahalanobis_distance(
                x_eval, self.mu_t[j_star], self.sigma_t[j_star])
            self.M_Da_lin = (self.M_Da_lin * (self.T_f - 1) + M_D_lin) / self.T_f
            C_H_lin = np.exp(-self.M_Da_lin / self.q_lin)
            C_Rs_lin = self._scale_C_R(C_R_lin, self.C_R_lin_min, self.C_R_lin_max)
            C_Hs_lin = self._scale_C_H(C_H_lin)
            self.alpha_lin = self._compute_alpha(C_Rs_lin, C_Hs_lin)
        else:
            # No human input → alpha=0 means blended output IS the human's
            # desired target (pose+twist) passed through unmodified. No ProDMP
            # contribution, so the arm only moves if the operator commands it.
            self.alpha_lin = 0.0
            self.M_Da_lin = 0.0
            C_H_lin = 0.0

        # Decomposed confidence diagnostics for the linear channel (published
        # below). Uses x_eval — the exact signal fed into the Mahalanobis —
        # against the mean/covariance at the current phase j*.
        diag_lin = self._build_confidence_diag(
            x_eval, self.mu_t[j_star], self.sigma_t[j_star],
            M_D_lin, self.M_Da_lin, C_H_lin)

        # --------------------------------------------------------------
        # Angular (orientation) channel - mirrors the linear channel exactly,
        # using the orientation trajectory distribution at the SAME j_star.
        # --------------------------------------------------------------
        M_D_ang = 0.0
        if self.has_orientation:
            C_R_ang = self._compute_robot_confidence(self.sigma_t_ori[j_star])

            if human_active:
                M_D_ang = self._compute_mahalanobis_distance(
                    rv_eval, self.mu_t_ori[j_star], self.sigma_t_ori[j_star])
                self.M_Da_ang = (self.M_Da_ang * (self.T_f - 1) + M_D_ang) / self.T_f
                C_H_ang = np.exp(-self.M_Da_ang / self.q_ang)
                C_Rs_ang = self._scale_C_R(C_R_ang, self.C_R_ang_min, self.C_R_ang_max)
                C_Hs_ang = self._scale_C_H(C_H_ang)
                self.alpha_ang = self._compute_alpha(C_Rs_ang, C_Hs_ang)
            else:
                self.alpha_ang = 0.0
                self.M_Da_ang = 0.0
                C_H_ang = 0.0
            diag_ang = self._build_confidence_diag(
                rv_eval, self.mu_t_ori[j_star], self.sigma_t_ori[j_star],
                M_D_ang, self.M_Da_ang, C_H_ang)
        else:
            # No orientation model — no ProDMP orientation guidance available.
            # alpha_ang = 0 always → human angular command passed through unmodified.
            C_R_ang = 0.0
            C_H_ang = 0.0
            self.alpha_ang = 0.0
            diag_ang = [0.0] * 11

        # --------------------------------------------------------------
        # Step 8: Compute the autonomous velocity v_prodmp, then blend and
        # INTEGRATE to get the target pose. The autonomous term is selected by
        # autonomous_term: 'path_following' (cross-track spring, default) or
        # 'dmp_attractor' (closed-loop DMP on the commanded reference).
        # --------------------------------------------------------------
        # Seed the reference integrator from the current EE on the first valid
        # tick (both terms integrate the blended command into it below).
        if self._integrated_pos is None:
            self._integrated_pos = self.ee_position.copy()
            self._integrated_quat = (self.ee_quaternion.copy()
                                     if self.ee_quaternion is not None
                                     else np.array([0.0, 0.0, 0.0, 1.0]))
            self.get_logger().info("Velocity integrator seeded from current EE state.")

        if self.autonomous_term == 'path_following':
            # ----------------------------------------------------------
            # PATH-FOLLOWING: a CROSS-TRACK spring toward the nearest point on
            # the demonstrated path. The operator drives the motion ALONG the
            # path (v_human); the autonomy only corrects the perpendicular
            # (cross-track) deviation. No phase clock and no forcing replay --
            # j_star is the nearest-point projection, so this is inherently
            # consistent. The gain is CONSTANT (alpha already modulates how much
            # of it enters the blend).
            # ----------------------------------------------------------
            _e_lin = self.mu_t[j_star] - x_eval  # toward the nearest path point
            # Remove the along-path (tangent) component so the autonomy never
            # pushes/pulls ALONG the path -- the operator owns forward progress.
            if j_star < self._n_traj - 1:
                _seg = self.mu_t[j_star + 1] - self.mu_t[j_star]
            else:
                _seg = self.mu_t[j_star] - self.mu_t[j_star - 1]
            _seg_norm = float(np.linalg.norm(_seg))
            if _seg_norm > 1e-9:
                _t_hat = _seg / _seg_norm
                _e_perp = _e_lin - float(np.dot(_e_lin, _t_hat)) * _t_hat
            else:
                _e_perp = _e_lin
            v_prodmp_linear = self.path_following_gain * _e_perp

            # Orientation: align toward the path orientation at the projected
            # point (rotation has no along/cross split). Convert the rotvec-space
            # correction rate to a spatial angular velocity at the operator's
            # current orientation.
            if self.has_orientation and self.mu_t_ori is not None and rv_eval is not None:
                _e_ori = self.mu_t_ori[j_star] - rv_eval  # rotvec-space error
                _rv_dot = self.path_following_gain_ang * _e_ori
                v_prodmp_angular = rotvec_rate_to_angular_velocity(
                    rv_eval, _rv_dot, self.q0_nom)
            else:
                v_prodmp_angular = np.zeros(3)
        else:
            # ----------------------------------------------------------
            # DMP ATTRACTOR (Option A): closed-loop DMP transformation system on
            # the COMMANDED BLENDED REFERENCE x_ref (the pose this node drives):
            #   tau^2 * v_dot = K*(g - x_ref) - D*tau*v_dmp + f_real(s)
            # Elastic term pulls x_ref to the goal, forcing adds the learned
            # shape, damping on the DMP's OWN velocity state keeps it stable.
            # ----------------------------------------------------------
            x_ref = self._integrated_pos
            if self.has_orientation:
                rv_ref = _quat_to_rotvec(
                    _quat_multiply(_quat_conjugate(self.q0_nom), self._integrated_quat))
            else:
                rv_ref = None

            _s = float(np.exp(-(self.alpha_s / self.gen_tau) * j_star * self.dt))
            _psi = self.core.basis(np.array([_s]))[0]  # (num_basis,)

            _f_d_pos = _psi @ self.mu_w.T  # (3,) raw forcing per dim
            _gamma, _R = ProDMP.spatial_scaling(
                self.gen_start, self.current_goal, self.y0_nom, self.g_nom)
            _f_real_pos = _gamma * (_R @ _f_d_pos)  # (3,)

            _K = self.alpha_z * self.core.cfg.beta_z
            _D = self.alpha_z
            _tau = self.gen_tau

            _v_dot_lin = (_K * (self.current_goal - x_ref)
                          - _D * _tau * self._v_prodmp_state
                          + _f_real_pos) / (_tau ** 2)
            self._v_prodmp_state += _v_dot_lin * self._dt_loop
            v_prodmp_linear = self._v_prodmp_state.copy()

            if self.has_orientation and self.mu_w_ori is not None and rv_ref is not None:
                _f_d_ori = _psi @ self.mu_w_ori.T  # (3,)
                _v_dot_ori = (_K * (self.current_g_ori - rv_ref)
                              - _D * _tau * self._v_prodmp_ori_state
                              + _f_d_ori) / (_tau ** 2)
                self._v_prodmp_ori_state += _v_dot_ori * self._dt_loop
                v_prodmp_angular = rotvec_rate_to_angular_velocity(
                    rv_ref, self._v_prodmp_ori_state, self.q0_nom)
            else:
                v_prodmp_angular = np.zeros(3)

        v_cmd_linear = self.alpha_lin * v_prodmp_linear + (1.0 - self.alpha_lin) * v_human_linear
        v_cmd_angular = self.alpha_ang * v_prodmp_angular + (1.0 - self.alpha_ang) * v_human_angular

        # --------------------------------------------------------------
        # Publish the phase-locked GUIDANCE TARGET for the haptic layer.
        # This is mu(s)/mu_dot(s) at the current phase index, plus a
        # confidence->gain scalar per channel (LINEAR mapping of C_R to
        # [0, 1]). The haption_force_manager trajectory_guidance strategy
        # multiplies its configured max stiffness by this gain, so the pull
        # onto the path is firm in low-variance (confident) regions and soft
        # where the demos disagreed. This is published in BOTH guidance modes.
        # --------------------------------------------------------------
        gain_lin = self._normalize_confidence(C_R_lin, self.C_R_lin_min, self.C_R_lin_max)
        gain_ang = (self._normalize_confidence(C_R_ang, self.C_R_ang_min, self.C_R_ang_max)
                    if self.has_orientation else 0.0)

        mu_pos = self.mu_t[j_star]
        q_guid = self._guidance_quaternion(j_star)
        guidance_msg = QpTarget()
        guidance_msg.header.stamp = self.get_clock().now().to_msg()
        guidance_msg.header.frame_id = "base_footprint"
        guidance_msg.pose.position.x = float(mu_pos[0])
        guidance_msg.pose.position.y = float(mu_pos[1])
        guidance_msg.pose.position.z = float(mu_pos[2])
        guidance_msg.pose.orientation.x = float(q_guid[0])
        guidance_msg.pose.orientation.y = float(q_guid[1])
        guidance_msg.pose.orientation.z = float(q_guid[2])
        guidance_msg.pose.orientation.w = float(q_guid[3])
        guidance_msg.twist.linear.x = float(v_prodmp_linear[0])
        guidance_msg.twist.linear.y = float(v_prodmp_linear[1])
        guidance_msg.twist.linear.z = float(v_prodmp_linear[2])
        guidance_msg.twist.angular.x = float(v_prodmp_angular[0])
        guidance_msg.twist.angular.y = float(v_prodmp_angular[1])
        guidance_msg.twist.angular.z = float(v_prodmp_angular[2])
        guidance_msg.duration = self.gen_tau
        self.pub_guidance.publish(guidance_msg)
        self._publish_float(self.pub_gain_lin, gain_lin)
        self._publish_float(self.pub_gain_ang, gain_ang)

        # Per-axis position stiffness scale from the covariance diagonal at j*.
        #   k_axis = sigma_ref^2 / (sigma_ref^2 + Var_axis)  in (0, 1]
        # Low variance -> ~1 (stiff, guide firmly); high variance -> ~0 (soft,
        # let the operator roam). Smooth and bounded, no min/max tuning needed.
        sref2 = self.stiffness_sigma_ref ** 2
        var_diag = np.clip(np.diag(self.sigma_t[j_star]), 0.0, None)
        k_scale = sref2 / (sref2 + var_diag)  # (3,), each in (0,1]
        # Floor so the lowest-confidence regions still give a feelable minimum
        # pull: remap [0,1] -> [stiffness_scale_min, 1].
        k_scale = self.stiffness_scale_min + (1.0 - self.stiffness_scale_min) * k_scale
        stiffness_msg = Vector3()
        stiffness_msg.x = float(k_scale[0])
        stiffness_msg.y = float(k_scale[1])
        stiffness_msg.z = float(k_scale[2])
        self.pub_stiffness_scale_lin.publish(stiffness_msg)

        # Per-axis angular stiffness scale from the orientation covariance.
        if self.has_orientation and self.sigma_t_ori is not None:
            var_diag_ori = np.clip(np.diag(self.sigma_t_ori[j_star]), 0.0, None)
            sref2_ori = self.stiffness_sigma_ref_ang ** 2
            k_scale_ang = sref2_ori / (sref2_ori + var_diag_ori)
            k_scale_ang = self.stiffness_scale_min + (1.0 - self.stiffness_scale_min) * k_scale_ang
        else:
            k_scale_ang = np.zeros(3)
        stiffness_ang_msg = Vector3()
        stiffness_ang_msg.x = float(k_scale_ang[0])
        stiffness_ang_msg.y = float(k_scale_ang[1])
        stiffness_ang_msg.z = float(k_scale_ang[2])
        self.pub_stiffness_scale_ang.publish(stiffness_ang_msg)

        # --------------------------------------------------------------
        # Blended reference (integrated blended velocity -> shadow target pose).
        # This runs in EVERY mode: the blended velocity v_cmd is integrated into
        # a shadow pose seeded once from the current EE, and published on
        # /arbitrator/blended_reference/<arm> so the 'blended_guidance' haptic
        # strategy can spring the handle toward it. Whether this same command is
        # ALSO forwarded to the QP is gated by guidance_mode below, so the blend
        # can be felt (haptic support) without necessarily driving the robot.
        # --------------------------------------------------------------
        # (The reference integrator was already seeded from the current EE
        # before the DMP block, so x_ref could close the attractor loop this
        # tick. Here we just advance it with the blended command.)
        self._integrated_pos = self._integrated_pos + v_cmd_linear * self._dt_loop
        self._integrated_quat = self._integrate_quaternion(
            self._integrated_quat, v_cmd_angular, self._dt_loop)

        blended_msg = QpTarget()
        blended_msg.header.stamp = self.get_clock().now().to_msg()
        blended_msg.header.frame_id = "base_footprint"
        blended_msg.pose.position.x = float(self._integrated_pos[0])
        blended_msg.pose.position.y = float(self._integrated_pos[1])
        blended_msg.pose.position.z = float(self._integrated_pos[2])
        blended_msg.pose.orientation.x = float(self._integrated_quat[0])
        blended_msg.pose.orientation.y = float(self._integrated_quat[1])
        blended_msg.pose.orientation.z = float(self._integrated_quat[2])
        blended_msg.pose.orientation.w = float(self._integrated_quat[3])
        blended_msg.twist.linear.x = float(v_cmd_linear[0])
        blended_msg.twist.linear.y = float(v_cmd_linear[1])
        blended_msg.twist.linear.z = float(v_cmd_linear[2])
        blended_msg.twist.angular.x = float(v_cmd_angular[0])
        blended_msg.twist.angular.y = float(v_cmd_angular[1])
        blended_msg.twist.angular.z = float(v_cmd_angular[2])
        blended_msg.duration = self.gen_tau
        # Always publish the blended reference for the haptic support layer.
        self.pub_blended_ref.publish(blended_msg)

        # --------------------------------------------------------------
        # QP command output.
        #  * haptic_and_blending: forward the blended command to the QP (the
        #                         actual input blending).
        #  * haptic_only        : the QP follows the human's raw target
        #                         (pass-through); the blend is computed and
        #                         published as the blended reference (so it can
        #                         be FELT via 'blended_guidance') but is NEVER
        #                         sent to the robot.
        # --------------------------------------------------------------
        if self.guidance_mode == 'haptic_and_blending':
            self.pub_blended.publish(blended_msg)
        elif self.human_target is not None:
            self.pub_blended.publish(self.human_target)

        # Publish debug topics
        self._publish_float(self.pub_alpha_lin, self.alpha_lin)
        self._publish_float(self.pub_alpha_ang, self.alpha_ang)
        self._publish_float(self.pub_C_R_lin, C_R_lin)
        self._publish_float(self.pub_C_H_lin, C_H_lin)
        self._publish_float(self.pub_C_R_ang, C_R_ang)
        self._publish_float(self.pub_C_H_ang, C_H_ang)
        self._publish_float(self.pub_j_star, float(j_star))
        # Canonical phase diagnostics (see _step_canonical_phase). Reports
        # the last computed tau/||e|| regardless of phase_method, which for
        # any non-'canonical' method just holds at the initial (uninflated-
        # coupling) values since _step_canonical_phase is never called.
        self._publish_float(self.pub_canonical_tau, self._canonical_tau)
        self._publish_float(
            self.pub_canonical_error_norm, float(np.linalg.norm(self._canonical_e)))
        self._publish_float(self.pub_canonical_phase_s, float(self._canonical_s))

        # Human-confidence decomposition (see publisher declaration for the
        # 11-float layout). Lets the confidence be diagnosed for reasonableness.
        self._publish_float_array(self.pub_conf_debug_lin, diag_lin)
        self._publish_float_array(self.pub_conf_debug_ang, diag_ang)

    def _build_confidence_diag(self, x, mu, sigma, m_d, m_da, c_h):
        """Decompose the human-confidence computation into a diagnostic vector.

        Returns the 11-float layout documented at the pub_conf_debug_lin
        publisher declaration: [euclidean_err, M_D, M_Da, C_H, sigma_rms,
        err_x, err_y, err_z, std_x, std_y, std_z]. All spatial quantities are
        in the channel's native units (meters for linear, radians for the
        angular rotation-vector channel).

        This makes explicit WHY C_H has its value: comparing the raw Euclidean
        deviation (euclidean_err / err_*) against the tube width (sigma_rms /
        std_*) shows whether a low C_H is due to the operator being genuinely
        off-path or to an over-tight covariance amplifying a small offset.
        """
        err = np.asarray(x, dtype=float) - np.asarray(mu, dtype=float)
        eucl = float(np.linalg.norm(err))
        var_diag = np.clip(np.diag(sigma), 0.0, None)
        std = np.sqrt(var_diag)
        sigma_rms = float(np.sqrt(max(float(np.trace(sigma)), 0.0) / 3.0))
        return [
            eucl, float(m_d), float(m_da), float(c_h), sigma_rms,
            float(err[0]), float(err[1]), float(err[2]),
            float(std[0]), float(std[1]), float(std[2])]

    def _publish_phase_method(self):
        msg = String()
        msg.data = self.phase_method
        self.pub_phase_method.publish(msg)

    @staticmethod
    def _publish_float_array(publisher, values):
        msg = Float64MultiArray()
        msg.data = [float(v) for v in values]
        publisher.publish(msg)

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
