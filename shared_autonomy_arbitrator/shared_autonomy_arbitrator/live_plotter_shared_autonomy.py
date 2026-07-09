#!/usr/bin/env python3

"""
live_plotter_shared_autonomy.py

Unified live plotter for the shared autonomy arbitrator.  Displays the learned
ProDMP trajectory distribution, the current EE position and the nearest aligned
point (j*), together with the confidence time-series and authority allocation
bars for both position and orientation channels.

Layout (GridSpec 4 rows):
  Row 1 (3 subplots): Learned trajectory per dimension (X, Y, Z) vs phase s,
         with mean, +/-2sigma envelope, and three per-dimension markers:
           - RED dot    : the reference/target position currently commanded
                          on /qp/target_state/<arm> (QpTarget) -- i.e. what
                          the arm is being told to do right now.
           - GREEN dot  : the actual end-effector position from
                          /qp_debug/ee_real (QpState) -- i.e. where the arm
                          physically is right now. Comparing red vs green at
                          a glance shows tracking error.
           - VIOLET dot : the point ON the learned mean trajectory itself,
                          (s_jstar, mu_t[j_star, d]), at the current estimated
                          phase j* (from /arbitrator/j_star). This is "what
                          the model believes the trajectory looks like right
                          here", distinct from either the target or the real
                          EE. A faint light-gray vertical guideline at s_jstar
                          is also drawn purely as a cross-subplot alignment
                          aid (no data value of its own -- the violet dot's
                          x-coordinate already carries that information).
  Row 2 (1 subplot) : Tangent-projection PROGRESS PHASE over time
         (j*/N, monotone) - shows how the phase advances as the operator moves.
  Row 3 (2 subplots): Confidence time series (C_R robot / C_H human, for the
         linear and angular channels), with the current values in the titles.
  Row 4 (2 subplots): Authority allocation bars (alpha_lin, alpha_ang).

Usage:
  python3 live_plotter_shared_autonomy.py --arm right --data-dir ~/prodmp_data
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
from collections import deque

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.gridspec import GridSpec

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, String
from triago_qp_msgs.msg import QpState, QpTarget

from prodmp_processing.prodmp_core import ProDMP, ProDMPConfig, required_settle_time


# ---------------------------------------------------------------------------
# ROS 2 data collector node
# ---------------------------------------------------------------------------

class SharedAutonomyDataCollector(Node):
    """ROS 2 node that subscribes to all relevant arbitrator debug topics
    and stores data in thread-safe deques for the matplotlib animation loop.
    """

    def __init__(self, arm: str, max_points: int):
        super().__init__('live_plotter_shared_autonomy_node')
        self.arm = arm
        self.max_points = max_points

        # Latest scalar values (no history needed for bars / markers)
        self.latest_j_star = 0.0
        self.latest_alpha_lin = 0.0
        self.latest_alpha_ang = 0.0
        self.latest_ee_pos = np.zeros(3)  # [x, y, z] - actual EE position (/qp_debug/ee_real)
        self.latest_target_pos = np.zeros(3)  # [x, y, z] - reference/target position
        # (/qp/target_state/<arm>), i.e. what the QP is currently being commanded
        # toward. This is DIFFERENT from latest_ee_pos: the target can be ahead of
        # (or behind) the real EE whenever the QP controller has residual tracking
        # lag, which is exactly the discrepancy Row 1's red-vs-green markers exist
        # to make visible.
        self.phase_method = "?"  # active phase behaviour, from /arbitrator/phase_method

        # Time-series deques for confidence plots
        self.time_lin = deque(maxlen=max_points)
        self.c_r_lin = deque(maxlen=max_points)
        self.c_h_lin = deque(maxlen=max_points)

        self.time_ang = deque(maxlen=max_points)
        self.c_r_ang = deque(maxlen=max_points)
        self.c_h_ang = deque(maxlen=max_points)

        # Phase (tangent-projection progress index) time-series
        self.time_phase = deque(maxlen=max_points)
        self.phase_hist = deque(maxlen=max_points)

        self.start_time = self.get_clock().now().nanoseconds / 1e9

        # Subscriptions
        self.create_subscription(
            Float64, '/arbitrator/j_star', self._j_star_cb, 10)
        self.create_subscription(
            Float64, '/arbitrator/alpha_lin', self._alpha_lin_cb, 10)
        self.create_subscription(
            Float64, '/arbitrator/alpha_ang', self._alpha_ang_cb, 10)
        self.create_subscription(
            Float64, '/arbitrator/C_R_lin', self._c_r_lin_cb, 10)
        self.create_subscription(
            Float64, '/arbitrator/C_H_lin', self._c_h_lin_cb, 10)
        self.create_subscription(
            Float64, '/arbitrator/C_R_ang', self._c_r_ang_cb, 10)
        self.create_subscription(
            Float64, '/arbitrator/C_H_ang', self._c_h_ang_cb, 10)
        self.create_subscription(
            QpState, '/qp_debug/ee_real', self._ee_cb, 10)
        # Reference/target pose currently being commanded to the QP controller.
        # Same topic/message convention used throughout this package (see
        # arbitrator_node.py's blended_target_topic, which defaults to exactly
        # this f'/qp/target_state/{self.arm}' string) -- QpTarget.pose.position
        # is the field we need, mirroring latest_ee_pos's use of QpState's
        # pose.position.
        self.create_subscription(
            QpTarget, f'/qp/target_state/{self.arm}', self._target_cb, 10)
        self.create_subscription(
            String, '/arbitrator/phase_method', self._phase_method_cb, 10)

        self.get_logger().info(
            f"Shared autonomy live plotter collector initialized (arm={arm}).")

    # --- Callbacks --------------------------------------------------------

    def _j_star_cb(self, msg: Float64):
        self.latest_j_star = msg.data
        t = (self.get_clock().now().nanoseconds / 1e9) - self.start_time
        self.time_phase.append(t)
        self.phase_hist.append(msg.data)

    def _alpha_lin_cb(self, msg: Float64):
        self.latest_alpha_lin = msg.data

    def _alpha_ang_cb(self, msg: Float64):
        self.latest_alpha_ang = msg.data

    def _c_r_lin_cb(self, msg: Float64):
        t = (self.get_clock().now().nanoseconds / 1e9) - self.start_time
        self.time_lin.append(t)
        self.c_r_lin.append(msg.data)

    def _c_h_lin_cb(self, msg: Float64):
        self.c_h_lin.append(msg.data)

    def _c_r_ang_cb(self, msg: Float64):
        t = (self.get_clock().now().nanoseconds / 1e9) - self.start_time
        self.time_ang.append(t)
        self.c_r_ang.append(msg.data)

    def _c_h_ang_cb(self, msg: Float64):
        self.c_h_ang.append(msg.data)

    def _ee_cb(self, msg: QpState):
        pose = getattr(msg, f'ee_pose_{self.arm}')
        self.latest_ee_pos = np.array([
            pose.position.x, pose.position.y, pose.position.z])

    def _target_cb(self, msg: QpTarget):
        self.latest_target_pos = np.array([
            msg.pose.position.x, msg.pose.position.y, msg.pose.position.z])

    def _phase_method_cb(self, msg: String):
        self.phase_method = msg.data


# ---------------------------------------------------------------------------
# Model loading (mirrors the arbitrator's _load_model + trajectory_distribution)
# ---------------------------------------------------------------------------

def load_trajectory_distribution(data_dir: str, arm: str, output_filename: str):
    """Load the ProDMP .npz model and compute mean trajectory + covariance.

    Returns (mu_t, sigma_t) where:
      mu_t:    (N, 3) mean position trajectory
      sigma_t: (N, 3, 3) covariance at each trajectory point
    """
    npz_path = os.path.join(data_dir, arm, f"{output_filename}_{arm}.npz")
    if not os.path.exists(npz_path):
        print(f"[ERROR] ProDMP model not found at {npz_path}", file=sys.stderr)
        sys.exit(1)

    data = np.load(npz_path)
    mu_w = data['mu_w']
    sigma_w = data['sigma_w']
    tau_avg = float(data['tau_avg'])
    y0_nom = data['y0_nom']
    g_nom = data['g_nom']

    # Use the same config defaults the arbitrator_node uses.
    # These come from the arbitrator_params.yaml defaults, but for the plotter
    # we hardcode the same values (they only affect the trajectory shape, which
    # must match what the arbitrator computed).
    config = ProDMPConfig(
        alpha_z=30.0,
        alpha_s=4.0,
        num_basis=int(mu_w.shape[1]),
        basis_width=1.0,
        dt=0.1)
    core = ProDMP(config)

    settle = required_settle_time(config.alpha_s, tau_avg, 1e-4)
    n_steps = int((tau_avg + settle) / config.dt) + 1
    _, mu_t, sigma_t = core.trajectory_distribution(
        mu_w, sigma_w, y0_nom, g_nom, tau_avg, n_steps=n_steps)

    return mu_t, sigma_t


# ---------------------------------------------------------------------------
# Matplotlib helpers
# ---------------------------------------------------------------------------

def _alpha_to_color(alpha: float):
    """Interpolate bar color: blue (alpha=0, human) to red (alpha=1, robot)."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    blue = np.array([0.10, 0.35, 0.95])
    red = np.array([0.95, 0.30, 0.10])
    return tuple((1.0 - alpha) * blue + alpha * red)


def _draw_alpha_bar(ax, alpha_val: float, title: str):
    """Redraw an authority-allocation bar on the given axes."""
    ax.cla()
    ax.set_ylim(0.0, 1.0)
    ax.set_xlim(-1.0, 1.0)
    ax.set_xticks([])
    ax.set_title(title, fontsize=9)
    ax.axhline(0.0, color='blue', linestyle='--', linewidth=0.8)
    ax.axhline(0.5, color='gray', linestyle=':', linewidth=0.8)
    ax.axhline(1.0, color='red', linestyle='--', linewidth=0.8)
    ax.text(-1.15, 0.0, "HUMAN", va='center', ha='right', fontsize=8, color='blue')
    ax.text(-1.15, 1.0, "ROBOT", va='center', ha='right', fontsize=8, color='red')
    val = float(np.clip(alpha_val, 0.0, 1.0))
    ax.bar([0.0], [val], width=0.6, color=_alpha_to_color(val))
    ax.text(0.0, val + 0.03, f"{val:.2f}", ha='center', fontsize=9)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Unified live plotter for shared autonomy arbitration.')
    parser.add_argument('--arm', type=str, default='right',
                        help="Which arm to visualize (default: right)")
    parser.add_argument('--data-dir', type=str, default='~/prodmp_data',
                        help="Root data directory for ProDMP models")
    parser.add_argument('--output-filename', type=str,
                        default='prodmp_extracted_data',
                        help="Base name of the .npz model file")
    parser.add_argument('--max-points', type=int, default=500,
                        help="Sliding window size for time-series plots")
    args = parser.parse_args()

    data_dir = os.path.expanduser(args.data_dir)

    # Load precomputed trajectory distribution
    print(f"Loading ProDMP model from {data_dir}/{args.arm}/ ...")
    mu_t, sigma_t = load_trajectory_distribution(
        data_dir, args.arm, args.output_filename)
    n_points = mu_t.shape[0]
    indices = np.arange(n_points)
    # Phase variable s = exp(-alpha_s * t / tau), decays from 1 to ~0.
    # This is the natural DMP coordinate: basis functions are defined over s.
    alpha_s = 4.0
    tau_avg_est = (n_points - 1) * 0.1  # approximate total time from dt=0.1
    t_axis = indices * 0.1
    s_axis = np.exp(-alpha_s * t_axis / tau_avg_est) if tau_avg_est > 0 else np.ones(n_points)

    # Compute per-dimension standard deviation from diagonal of sigma_t
    # sigma_t is (N, 3, 3); take sqrt of diagonal elements for each step.
    std_t = np.sqrt(np.array([
        [sigma_t[i, d, d] for d in range(3)] for i in range(n_points)]))
    # std_t: (N, 3)

    print(f"Trajectory loaded: {n_points} points, ~{t_axis[-1]:.1f}s, s: [{s_axis[0]:.3f}, {s_axis[-1]:.5f}].")

    # ------------------------------------------------------------------
    # ROS 2 setup
    # ------------------------------------------------------------------
    rclpy.init()
    ros_node = SharedAutonomyDataCollector(arm=args.arm, max_points=args.max_points)

    spin_thread = threading.Thread(target=rclpy.spin, args=(ros_node,), daemon=True)
    spin_thread.start()

    # ------------------------------------------------------------------
    # Matplotlib figure layout
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(14, 10), constrained_layout=True)
    fig.canvas.manager.set_window_title("Shared Autonomy - Unified Live Plotter")

    gs = GridSpec(4, 3, figure=fig, height_ratios=[2, 1.1, 1.3, 0.8])

    # Row 1: Trajectory per dimension (X, Y, Z)
    ax_traj = [fig.add_subplot(gs[0, col]) for col in range(3)]
    dim_labels = ['X', 'Y', 'Z']

    # Static trajectory elements (drawn once)
    traj_lines_mean = []
    # Three per-dimension marker sets, one per Row 1 subplot:
    #   traj_target_markers - RED dot   at the commanded reference/target
    #       position (/qp/target_state/<arm>), i.e. what the arm is being
    #       told to do right now.
    #   traj_ee_markers      - GREEN dot at the actual EE position
    #       (/qp_debug/ee_real), i.e. where the arm physically is right now.
    #       Red vs. green side by side makes tracking error/lag visible.
    #   traj_phase_markers   - VIOLET dot sitting ON the learned mean
    #       trajectory curve at (s_jstar, mu_t[j_star, d]) -- "what the model
    #       believes the trajectory looks like at the current phase j*",
    #       distinct from both the target and the real EE. Replaces the old
    #       full-height green vertical line: a point on the curve carries the
    #       same phase (x-coordinate) information without implying the mean
    #       trajectory value is somehow special across the whole y-range.
    traj_target_markers = []
    traj_ee_markers = []
    traj_phase_markers = []
    # Optional faint alignment guideline (not part of the data, no legend
    # entry) marking s_jstar across all three subplots at a glance, purely
    # because a single point can be harder to eyeball simultaneously across
    # three separate axes than a full vertical line was. Uses a neutral
    # low-alpha gray so it can't be confused with the removed green line or
    # with the new green EE marker.
    traj_phase_guidelines = []

    for d in range(3):
        ax = ax_traj[d]
        ax.set_title(f'Trajectory - {dim_labels[d]}', fontsize=10)
        ax.set_xlabel('Phase s')
        ax.set_ylabel(f'{dim_labels[d]} (m)')
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.invert_xaxis()  # s decays from 1→0, so left=start, right=end

        # Mean trajectory
        ax.plot(s_axis, mu_t[:, d], 'k-', linewidth=1.5, label='mean (mu_t)')

        # +/- 2 sigma envelope
        ax.fill_between(
            s_axis,
            mu_t[:, d] - 2.0 * std_t[:, d],
            mu_t[:, d] + 2.0 * std_t[:, d],
            alpha=0.25, color='steelblue', label='+/- 2 sigma')

        # Faint neutral-color alignment guideline at s_jstar (no legend entry
        # -- purely a visual aid to eyeball the same phase across all three
        # X/Y/Z subplots at once, now that the vertical line has been
        # replaced by a point marker on the curve).
        guideline = ax.axvline(0, color='lightgray', linewidth=1.0,
                               linestyle='-', alpha=0.6, zorder=1)
        traj_phase_guidelines.append(guideline)

        # RED dot: reference/target position currently commanded to the QP
        # (from /qp/target_state/<arm>).
        target_marker, = ax.plot([], [], 'ro', markersize=8, label='target position')
        traj_target_markers.append(target_marker)

        # GREEN dot: actual EE position (from /qp_debug/ee_real).
        ee_marker, = ax.plot([], [], 'go', markersize=8, label='actual EE position')
        traj_ee_markers.append(ee_marker)

        # VIOLET dot: point on the mean trajectory curve at the current
        # phase j*, i.e. (s_jstar, mu_t[j_star, d]).
        phase_marker, = ax.plot([], [], 'o', color='darkviolet', markersize=8,
                                markeredgecolor='black', markeredgewidth=0.5,
                                label='mean trajectory at current phase (j*)')
        traj_phase_markers.append(phase_marker)

        ax.legend(loc='upper right', fontsize=7)

    # Row 2: Tangent-projection progress phase over time (monotone)
    ax_phase = fig.add_subplot(gs[1, :])
    ax_phase.set_title('Progress Phase  (waiting for /arbitrator/phase_method ...)', fontsize=10)
    ax_phase.set_xlabel('Time (s)')
    ax_phase.set_ylabel('Progress  j*/N')
    ax_phase.set_ylim(-0.02, 1.02)
    ax_phase.grid(True, linestyle='--', alpha=0.5)
    ax_phase.axhline(1.0, color='gray', linestyle=':', linewidth=0.8)
    line_phase, = ax_phase.plot([], [], color='purple', linewidth=1.8,
                                label='progress fraction (j*/N)')
    ax_phase.legend(loc='upper left', fontsize=8)

    # Row 3: Confidence time series
    ax_conf_lin = fig.add_subplot(gs[2, 0:2])
    ax_conf_ang = fig.add_subplot(gs[2, 2])

    ax_conf_lin.set_title('Position Confidence  (C_R robot / C_H human)', fontsize=10)
    ax_conf_lin.set_xlabel('Time (s)')
    ax_conf_lin.set_ylabel('Confidence')
    ax_conf_lin.grid(True, linestyle='--', alpha=0.5)
    line_cr_lin, = ax_conf_lin.plot([], [], 'r-', linewidth=1.5, label='C_R_lin (robot)')
    line_ch_lin, = ax_conf_lin.plot([], [], 'b-', linewidth=1.5, label='C_H_lin (human)')
    ax_conf_lin.legend(loc='upper right', fontsize=8)

    ax_conf_ang.set_title('Orientation Confidence  (C_R / C_H)', fontsize=10)
    ax_conf_ang.set_xlabel('Time (s)')
    ax_conf_ang.set_ylabel('Confidence')
    ax_conf_ang.grid(True, linestyle='--', alpha=0.5)
    line_cr_ang, = ax_conf_ang.plot([], [], 'r-', linewidth=1.5, label='C_R_ang (robot)')
    line_ch_ang, = ax_conf_ang.plot([], [], 'b-', linewidth=1.5, label='C_H_ang (human)')
    ax_conf_ang.legend(loc='upper right', fontsize=8)

    # Row 4: Authority allocation bars
    ax_bar_lin = fig.add_subplot(gs[3, 0:2])
    ax_bar_ang = fig.add_subplot(gs[3, 2])

    # ------------------------------------------------------------------
    # Animation update function
    # ------------------------------------------------------------------
    def update(frame):
        j_star = int(np.clip(ros_node.latest_j_star, 0, n_points - 1))
        ee_pos = ros_node.latest_ee_pos.copy()
        target_pos = ros_node.latest_target_pos.copy()
        s_jstar = s_axis[j_star]  # Phase value at j*
        mu_jstar = mu_t[j_star]  # (3,) mean trajectory value at the current phase

        # Row 1: move the three per-dimension markers to their current values.
        #   - red   -> commanded target position (target_pos), any phase-s.
        #   - green -> actual EE position (ee_pos), any phase-s.
        #   - violet-> mean trajectory evaluated AT s_jstar (mu_jstar[d]),
        #              i.e. the point on the learned curve itself, not the
        #              target or the real EE.
        # All three are plotted at x=s_jstar so they line up vertically with
        # the (faint) alignment guideline for easy visual comparison.
        for d in range(3):
            traj_phase_guidelines[d].set_xdata([s_jstar, s_jstar])
            traj_target_markers[d].set_data([s_jstar], [target_pos[d]])
            traj_ee_markers[d].set_data([s_jstar], [ee_pos[d]])
            traj_phase_markers[d].set_data([s_jstar], [mu_jstar[d]])

        # Row 2: Tangent-projection progress phase over time (j*/N).
        # A monotone rising line means the phase advances smoothly as the
        # operator moves along the learned path; a flat segment means the
        # operator is idle or moving off-tangent (phase holds, strictly forward).
        t_ph = list(ros_node.time_phase)
        if len(t_ph) >= 2:
            denom = float(max(1, n_points - 1))
            ph = [v / denom for v in list(ros_node.phase_hist)]
            n_ph = min(len(t_ph), len(ph))
            line_phase.set_data(t_ph[:n_ph], ph[:n_ph])
            xmn, xmx = t_ph[0], t_ph[-1]
            padp = (xmx - xmn) * 0.05 if xmx > xmn else 1.0
            ax_phase.set_xlim(xmn, xmx + padp)
            cur_frac = ph[n_ph - 1] if n_ph > 0 else 0.0
            ax_phase.set_title(
                f"Progress Phase [{ros_node.phase_method}]  "
                f"-  j*={j_star}/{n_points - 1}  ({cur_frac * 100.0:.1f}%)",
                fontsize=10)

        # Row 3: Update confidence time-series (linear) + current values
        t_lin = list(ros_node.time_lin)
        if len(t_lin) >= 2:
            cr_lin = list(ros_node.c_r_lin)
            ch_lin = list(ros_node.c_h_lin)
            line_cr_lin.set_data(t_lin, cr_lin)
            n_ch = min(len(t_lin), len(ch_lin))
            line_ch_lin.set_data(t_lin[:n_ch], ch_lin[:n_ch])
            x_min, x_max = t_lin[0], t_lin[-1]
            pad = (x_max - x_min) * 0.05 if x_max > x_min else 1.0
            ax_conf_lin.set_xlim(x_min, x_max + pad)
            ax_conf_lin.relim()
            ax_conf_lin.autoscale_view(scalex=False, scaley=True)
            cr_now = cr_lin[-1] if cr_lin else 0.0
            ch_now = ch_lin[n_ch - 1] if n_ch > 0 else 0.0
            ax_conf_lin.set_title(
                f'Position Confidence  -  robot C_R={cr_now:.2f}  |  human C_H={ch_now:.2f}',
                fontsize=10)

        # Row 3: Update confidence time-series (angular) + current values
        t_ang = list(ros_node.time_ang)
        if len(t_ang) >= 2:
            cr_ang = list(ros_node.c_r_ang)
            ch_ang = list(ros_node.c_h_ang)
            line_cr_ang.set_data(t_ang, cr_ang)
            n_ch_a = min(len(t_ang), len(ch_ang))
            line_ch_ang.set_data(t_ang[:n_ch_a], ch_ang[:n_ch_a])
            x_min_a, x_max_a = t_ang[0], t_ang[-1]
            pad_a = (x_max_a - x_min_a) * 0.05 if x_max_a > x_min_a else 1.0
            ax_conf_ang.set_xlim(x_min_a, x_max_a + pad_a)
            ax_conf_ang.relim()
            ax_conf_ang.autoscale_view(scalex=False, scaley=True)
            cr_a_now = cr_ang[-1] if cr_ang else 0.0
            ch_a_now = ch_ang[n_ch_a - 1] if n_ch_a > 0 else 0.0
            ax_conf_ang.set_title(
                f'Orientation Confidence  -  C_R={cr_a_now:.2f}  |  C_H={ch_a_now:.2f}',
                fontsize=10)

        # Row 4: Authority bars
        _draw_alpha_bar(ax_bar_lin, ros_node.latest_alpha_lin,
                        'Authority Allocation (alpha_lin)')
        _draw_alpha_bar(ax_bar_ang, ros_node.latest_alpha_ang,
                        'Authority Allocation (alpha_ang)')

    # ------------------------------------------------------------------
    # Start animation
    # ------------------------------------------------------------------
    ani = FuncAnimation(  # noqa: F841 — must keep reference alive
        fig, update, interval=50, blit=False, cache_frame_data=False)

    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        ros_node.get_logger().info("Shutting down shared autonomy plotter...")
        ros_node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
