#!/usr/bin/env python3

"""
live_plotter_canonical_phase.py

Diagnostic plotter for the 'canonical' phase_method's Eq. 13-14 "Adaptive
Timing for Recovery" law implemented in arbitrator_node.py's
_step_canonical_phase. The user's explicit requirement was: "I want to see:
the error / tau against the error / canonical phase evolution in time" -
this plotter renders exactly those three views in one figure:

  Panel 1 (top-left)   : THE ERROR over time - filtered tracking-error norm
      ||e|| (/arbitrator/canonical_error_norm) vs elapsed time.
  Panel 2 (top-right)  : TAU AGAINST THE ERROR - a functional-map plot of
      tau (/arbitrator/canonical_tau, Y) vs error norm
      (/arbitrator/canonical_error_norm, X), paired once per animation frame
      by sampling the latest value of each topic (see CanonicalPhaseCollector
      .sample(), which mirrors live_plotter_confidence_stiffness.py's
      sample() pattern exactly). This is meant to visually reveal the Eq. 14
      relationship tau = tau_nominal_inflated + k_c * ||e||^2 as the operator
      experiences varying tracking error live.
  Panel 3 (bottom, full width) : CANONICAL PHASE EVOLUTION IN TIME - the raw
      canonical ODE phase value s (/arbitrator/canonical_phase_s, NOT the
      shared table index j_star - see arbitrator_node.py's new publisher for
      why these are different) vs elapsed time. Should show s decaying
      smoothly from ~1 toward 0 during good tracking, visibly flattening
      (near-zero slope) during idle "hard freeze" periods, and an
      intermediate slowdown-but-not-zero during poor-tracking-but-active
      periods (tau inflated per Eq. 14).

Design note (functional-map style for Panel 2, tau vs error): consistent
with live_plotter_confidence_stiffness.py's redesign from a raw scatter into
a sorted-by-x "functional map" line (see that file's "Design note"
docstring), Panel 2 also sorts the buffered (error, tau) history by the
error-norm X value each frame before drawing the line. Two reasons this is
the right call here specifically, not just "for consistency": (1) Eq. 14
makes tau an exact, noise-free function of the (filtered) error norm at any
given instant - sorting by X does not distort anything, it just avoids a
zig-zagging line when the operator's error oscillates up and down over time
(which it will, in normal recovery behaviour) instead of monotonically
rising once, and (2) the parabola shape (tau = tau_nominal + k_c * x^2) is
exactly what the user wants to be able to visually confirm/tune k_c and
tau_nominal against, which reads far more clearly as a clean sorted curve
than as a temporally-connected zig-zag. A small marker still shows the
CURRENT (latest, time-ordered) operating point on top of the sorted line, so
"what is happening right now" is never lost - same as the reference plotter.

Design note (Panel 3, regime visualisation without a new topic): the task
asked whether overlaying idle-vs-active shading using a human-activity
signal would help readability, and whether to check if arbitrator_node.py
already publishes one. It does NOT currently publish a human_active/
is_teleoperating boolean on any topic (only phase_method, canonical_tau,
canonical_error_norm, canonical_phase_s, j_star, alpha_lin/ang, etc. are
published) - see arbitrator_node.py's __init__ publisher list. Adding a new
topic just for this plotter felt out of scope for "add a plotter", so this
plotter does NOT introduce one. Instead, Panel 3 colours a scatter overlay
on the phase-vs-time line by the LOCAL slope ds/dt estimated directly from
consecutive (t, s) samples already being plotted. This is a reasonable
proxy because the three regimes the user wants to see are, by construction
(see _step_canonical_phase docstrings), exactly slope regimes: slope ~ 0
during the hard idle freeze, an intermediate (less negative) slope during
active-but-poor-tracking (tau inflated), and the steepest (most negative)
slope during active-and-good-tracking. No new ROS interface is required to
show this - it falls directly out of already-published data. If
arbitrator_node.py is later extended to publish an explicit human_active
topic, swapping this slope-based proxy for real background shading keyed on
that boolean would be a small, isolated change to this file's update()
function.

Node vs. script: this file is a proper ROS 2 node using DECLARED PARAMETERS
(max_points) rather than argparse, and has a launch entry
(launch/live_plotter_canonical_phase.launch.py) - see the "Node vs. script"
note in live_plotter_confidence_stiffness.py for the reasoning that applies
identically here. There is no scripts/ copy of this file (see that same
note, and the Task 1 write-up): new plotters in this package are introduced
directly as proper nodes going forward, not as argparse scripts.

Usage:
  ros2 run shared_autonomy_arbitrator live_plotter_canonical_phase
  ros2 run shared_autonomy_arbitrator live_plotter_canonical_phase \\
      --ros-args -p max_points:=800
  ros2 launch shared_autonomy_arbitrator live_plotter_canonical_phase.launch.py
"""
from __future__ import annotations

import threading
from collections import deque

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.gridspec import GridSpec

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, String


class CanonicalPhaseCollector(Node):
    """Subscribes to the canonical phase_method's diagnostic topics
    (canonical_error_norm, canonical_tau, canonical_phase_s, phase_method)
    and stores the time-series / paired-sample history the animation loop
    needs for the three panels described in the module docstring.
    """

    def __init__(self):
        super().__init__('canonical_phase_plotter_node')

        self._declare_and_read_parameters()

        # Latest scalar values, kept independently since the three source
        # topics are published back-to-back in the same tick but arrive as
        # SEPARATE messages (no synchronised/paired message type) - see
        # sample() below for how Panel 2's pairing is done.
        self.latest_error_norm = 0.0
        self.latest_tau = 0.0
        self.latest_phase_s = 1.0
        self.phase_method = "?"  # from /arbitrator/phase_method, for the title

        self.start_time = self.get_clock().now().nanoseconds / 1e9

        # Panel 1: error norm vs time.
        self.time_error = deque(maxlen=self.max_points)
        self.error_hist = deque(maxlen=self.max_points)

        # Panel 2: paired (error_norm, tau) operating points, appended once
        # per animation frame by sample() - mirrors
        # live_plotter_confidence_stiffness.py's PhaseStiffnessCollector
        # .sample() pattern exactly (see that file for the rationale: the
        # two source values arrive independently, so pairing happens by
        # taking "whatever the latest of each is" once per frame, not by
        # trying to correlate message timestamps).
        self.hist_err_tau = deque(maxlen=self.max_points)

        # Panel 3: canonical phase s vs time.
        self.time_phase = deque(maxlen=self.max_points)
        self.phase_hist = deque(maxlen=self.max_points)

        self.create_subscription(
            Float64, '/arbitrator/canonical_error_norm', self._error_cb, 10)
        self.create_subscription(
            Float64, '/arbitrator/canonical_tau', self._tau_cb, 10)
        self.create_subscription(
            Float64, '/arbitrator/canonical_phase_s', self._phase_cb, 10)
        self.create_subscription(
            String, '/arbitrator/phase_method', self._phase_method_cb, 10)

        self.get_logger().info(
            f"Canonical phase (Eq. 13-14 adaptive timing) live plotter collector "
            f"initialized. max_points={self.max_points}")

    # ------------------------------------------------------------------
    # Parameter loading
    # ------------------------------------------------------------------
    def _declare_and_read_parameters(self):
        """Declare and read ROS 2 parameters, mirroring the
        declare_parameter/get_parameter style established by
        arbitrator_node.py's _declare_and_read_parameters (and reused by
        live_plotter_confidence_stiffness.py) rather than argparse."""
        # Sliding-window length (in samples) kept for every history buffer.
        self.declare_parameter('max_points', 600)

        gp = self.get_parameter
        self.max_points = int(gp('max_points').get_parameter_value().integer_value)

    # ------------------------------------------------------------------
    # Subscriber callbacks
    # ------------------------------------------------------------------
    def _error_cb(self, msg: Float64):
        self.latest_error_norm = msg.data
        t = (self.get_clock().now().nanoseconds / 1e9) - self.start_time
        self.time_error.append(t)
        self.error_hist.append(msg.data)

    def _tau_cb(self, msg: Float64):
        self.latest_tau = msg.data

    def _phase_cb(self, msg: Float64):
        self.latest_phase_s = msg.data
        t = (self.get_clock().now().nanoseconds / 1e9) - self.start_time
        self.time_phase.append(t)
        self.phase_hist.append(msg.data)

    def _phase_method_cb(self, msg: String):
        self.phase_method = msg.data

    def sample(self):
        """Append one paired (error_norm, tau) operating point, called once
        per animation frame - see the hist_err_tau docstring above for why
        pairing happens here rather than in the individual callbacks."""
        self.hist_err_tau.append((self.latest_error_norm, self.latest_tau))


def _slope_regime_colors(t: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Estimate the local slope ds/dt at each sample and return an array of
    slope magnitudes suitable for colouring a scatter overlay.

    This is the slope-based proxy for the idle / slowed / good-tracking
    regimes described in the module docstring's "Panel 3" design note - it
    does not require any new topic, only the already-plotted (t, s) pairs.
    Returns |ds/dt| (always >= 0, since s is monotone non-increasing by
    construction) - near 0 means "frozen" (idle hard-freeze or a fully
    relaxed, error-free hold), larger means "actively decaying".
    """
    if len(t) < 2:
        return np.zeros(len(t))
    dt = np.diff(t)
    dt[dt < 1e-6] = 1e-6  # guard against duplicate timestamps
    ds = np.diff(s)
    slope = np.abs(ds / dt)
    # Pad to match length (first sample has no backward difference).
    return np.concatenate([[slope[0] if len(slope) else 0.0], slope])


def main(args=None):
    rclpy.init(args=args)
    ros_node = CanonicalPhaseCollector()

    spin_thread = threading.Thread(target=rclpy.spin, args=(ros_node,), daemon=True)
    spin_thread.start()

    fig = plt.figure(figsize=(13, 8), constrained_layout=True)
    fig.canvas.manager.set_window_title(
        "Shared Autonomy - Canonical Phase / Adaptive Tau Diagnostics")
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.0])

    # ------------------------------------------------------------------
    # Panel 1: THE ERROR over time.
    # ------------------------------------------------------------------
    ax_error = fig.add_subplot(gs[0, 0])
    ax_error.set_title('Filtered tracking error  ||e||  (Eq. 13)', fontsize=10)
    ax_error.set_xlabel('Time (s)')
    ax_error.set_ylabel('||e||  (mixed position/orientation units)')
    ax_error.grid(True, linestyle='--', alpha=0.5)
    line_error, = ax_error.plot([], [], color='firebrick', linewidth=1.6,
                                label='||e|| (canonical_error_norm)')
    ax_error.legend(loc='upper right', fontsize=8)

    # ------------------------------------------------------------------
    # Panel 2: TAU AGAINST THE ERROR (functional map, Eq. 14).
    # ------------------------------------------------------------------
    ax_tau_err = fig.add_subplot(gs[0, 1])
    ax_tau_err.set_title('tau vs ||e||  (Eq. 14 functional map)', fontsize=10)
    ax_tau_err.set_xlabel('||e||  (canonical_error_norm)')
    ax_tau_err.set_ylabel('tau  [s]  (canonical_tau)')
    ax_tau_err.grid(True, linestyle='--', alpha=0.5)
    line_tau_err, = ax_tau_err.plot([], [], '-', color='darkorange', linewidth=1.6,
                                    marker='o', markersize=3, alpha=0.85,
                                    label='tau(||e||), sorted by ||e||')
    cur_tau_err, = ax_tau_err.plot([], [], 'o', ms=12, mfc='darkorange', mec='k',
                                   mew=1.2, label='current')
    ax_tau_err.legend(loc='upper left', fontsize=8)

    # ------------------------------------------------------------------
    # Panel 3: CANONICAL PHASE EVOLUTION IN TIME (with slope-regime colouring).
    # ------------------------------------------------------------------
    ax_phase = fig.add_subplot(gs[1, :])
    ax_phase.set_title(
        'Canonical phase  s(t)  (waiting for /arbitrator/phase_method ...)', fontsize=10)
    ax_phase.set_xlabel('Time (s)')
    ax_phase.set_ylabel('Canonical phase  s  in (0, 1]')
    ax_phase.set_ylim(-0.02, 1.05)
    ax_phase.grid(True, linestyle='--', alpha=0.5)
    line_phase, = ax_phase.plot([], [], color='purple', linewidth=1.3, alpha=0.6,
                                label='s (canonical_phase_s)', zorder=1)
    # Scatter overlay coloured by local |ds/dt| - the slope-based proxy for
    # the idle-freeze / soft-slowdown / good-tracking regimes (see the
    # module docstring's Panel 3 design note). Colour map chosen so DARK =
    # near-zero slope (frozen/idle) and BRIGHT = fast decay (good tracking),
    # which reads intuitively as "dark and flat = stalled".
    scatter_phase = ax_phase.scatter([], [], c=[], cmap='viridis', s=14,
                                     vmin=0.0, vmax=1.0, zorder=2)
    cbar = fig.colorbar(scatter_phase, ax=ax_phase, pad=0.01)
    cbar.set_label('|ds/dt|  (proxy for tracking/idle regime)', fontsize=8)
    ax_phase.legend(loc='upper right', fontsize=8)

    # ------------------------------------------------------------------
    # Animation update function
    # ------------------------------------------------------------------
    def update(_frame):
        ros_node.sample()

        # Panel 1
        t_err = list(ros_node.time_error)
        if len(t_err) >= 2:
            err = list(ros_node.error_hist)
            line_error.set_data(t_err, err)
            x_min, x_max = t_err[0], t_err[-1]
            pad = (x_max - x_min) * 0.05 if x_max > x_min else 1.0
            ax_error.set_xlim(x_min, x_max + pad)
            ax_error.relim()
            ax_error.autoscale_view(scalex=False, scaley=True)
            ax_error.set_title(
                f'Filtered tracking error  ||e||  (Eq. 13)  -  now={err[-1]:.4f}',
                fontsize=10)

        # Panel 2: sorted-by-error functional map, see module docstring.
        pair_hist = list(ros_node.hist_err_tau)
        if len(pair_hist) >= 2:
            arr = np.array(pair_hist, dtype=float)  # (M, 2): [err, tau]
            order = np.argsort(arr[:, 0], kind='stable')
            err_sorted = arr[order, 0]
            tau_sorted = arr[order, 1]
            line_tau_err.set_data(err_sorted, tau_sorted)
            cur_tau_err.set_data([arr[-1, 0]], [arr[-1, 1]])
            x_min, x_max = float(err_sorted.min()), float(err_sorted.max())
            pad = (x_max - x_min) * 0.05 if x_max > x_min else 1.0
            ax_tau_err.set_xlim(max(0.0, x_min - pad), x_max + pad)
            y_min, y_max = float(tau_sorted.min()), float(tau_sorted.max())
            ypad = (y_max - y_min) * 0.1 if y_max > y_min else 1.0
            ax_tau_err.set_ylim(y_min - ypad, y_max + ypad)
            ax_tau_err.set_title(
                f'tau vs ||e||  (Eq. 14 functional map)  -  '
                f'now: ||e||={arr[-1, 0]:.4f}, tau={arr[-1, 1]:.3f}s',
                fontsize=10)

        # Panel 3: canonical phase vs time, with slope-based regime colouring.
        t_ph = list(ros_node.time_phase)
        if len(t_ph) >= 2:
            s_hist = list(ros_node.phase_hist)
            line_phase.set_data(t_ph, s_hist)
            t_arr = np.array(t_ph)
            s_arr = np.array(s_hist)
            slopes = _slope_regime_colors(t_arr, s_arr)
            # Normalise colour scale to the observed slope range each frame
            # so the mapping stays informative regardless of tau/dt scale.
            vmax = float(slopes.max()) if slopes.max() > 1e-9 else 1.0
            scatter_phase.set_offsets(np.column_stack([t_arr, s_arr]))
            scatter_phase.set_array(slopes)
            scatter_phase.set_clim(0.0, vmax)
            x_min, x_max = t_ph[0], t_ph[-1]
            pad = (x_max - x_min) * 0.05 if x_max > x_min else 1.0
            ax_phase.set_xlim(x_min, x_max + pad)
            ax_phase.set_title(
                f"Canonical phase  s(t)  [{ros_node.phase_method}]  -  "
                f"s={s_hist[-1]:.4f}  |  |ds/dt|={slopes[-1]:.4f}",
                fontsize=10)

    ani = FuncAnimation(  # noqa: F841 - keep a reference alive
        fig, update, interval=50, blit=False, cache_frame_data=False)

    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        ros_node.get_logger().info('Shutting down canonical phase plotter...')
        ros_node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
