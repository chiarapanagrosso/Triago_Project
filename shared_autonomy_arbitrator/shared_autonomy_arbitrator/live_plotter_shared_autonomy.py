#!/usr/bin/env python3

"""
live_plotter_shared_autonomy.py

Unified live plotter for the shared autonomy arbitrator. Displays the
GOAL-GENERALIZED ProDMP trajectory distribution (position AND orientation), the
current commanded target / actual EE / model-at-phase markers, the confidence
time-series and the authority-allocation bars for both channels.

IMPORTANT: this plots the trajectory the system is ACTUALLY guiding on, i.e. the
one generalized to the live start pose and the current (perception/grasp-derived)
goal, NOT the raw offline-learned nominal. It reconstructs that trajectory the
same way arbitrator_node does, from the latched generalization broadcast on
/prodmp/generalization/<arm> (start, goal, orientation goal, tau) published by
prodmp_reference_generator. Until that broadcast arrives (the reference
generator must be running), the trajectory panels show a "waiting" placeholder.

Layout (GridSpec 4 rows):
  Row 1 (3 subplots): POSITION trajectory per axis (X, Y, Z) vs phase s, with
         mean mu(s), +/-2sigma envelope, and three per-axis markers:
           - RED dot    : commanded target position (/qp/target_state/<arm>)
           - GREEN dot  : actual EE position (/qp_debug/ee_real)
           - VIOLET dot : point on the mean trajectory at the current phase j*
  Row 2 (3 subplots): ORIENTATION trajectory per rotation axis (RX, RY, RZ) vs
         phase s, expressed as the rotation vector RELATIVE to the model
         reference q0_nom (radians), with mean, +/-2sigma envelope, and the
         same three markers (target / actual EE / mean-at-j*).
  Row 3 (2 subplots): SCALED confidence time series, grouped by type so each
         panel shares one scale: left = robot C_Rs (position + orientation,
         [-gain, +gain], gain = c_r_sigmoid_gain_lin/_ang, default 10); right =
         human C_Hs (position + orientation, [0, 0.5]).
         These are the values actually fed to the authority blend. Sampled at
         the plot rate (not the 200 Hz publish rate) to stay responsive.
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
from rclpy.qos import QoSProfile, DurabilityPolicy, HistoryPolicy
from std_msgs.msg import Float64, Float64MultiArray
from triago_qp_msgs.msg import QpState, QpTarget

from prodmp_processing.prodmp_core import ProDMP, ProDMPConfig, required_settle_time
from prodmp_processing.prodmp_extractor import (
    _quat_conjugate, _quat_multiply, _quat_to_rotvec)


# ProDMP config used to reconstruct the trajectory. MUST match the arbitrator's
# (arbitrator_params.yaml / prodmp_params.yaml) so this plotter's table is
# indexed identically to the arbitrator's j_star.
ALPHA_Z = 30.0
ALPHA_S = 4.0
BASIS_WIDTH = 1.0
DT = 0.1


# ---------------------------------------------------------------------------
# Model loading (raw params only; the generalized trajectory is rebuilt online
# from the generalization broadcast, mirroring arbitrator_node._rebuild_tables)
# ---------------------------------------------------------------------------

def load_model_params(data_dir: str, arm: str, output_filename: str) -> dict:
    """Load the ProDMP .npz model's raw parameters (position + orientation).

    Returns a dict with mu_w/sigma_w/y0_nom/g_nom/tau_avg (+ orientation
    mu_w_ori/sigma_w_ori/q0_nom/g_ori_nom when present). The actual trajectory
    is computed later, per generalization broadcast, so it matches the
    goal-generalized path the arbitrator guides on.
    """
    npz_path = os.path.join(data_dir, arm, f"{output_filename}_{arm}.npz")
    if not os.path.exists(npz_path):
        print(f"[ERROR] ProDMP model not found at {npz_path}", file=sys.stderr)
        sys.exit(1)

    data = np.load(npz_path)
    params = {
        'mu_w': data['mu_w'],
        'sigma_w': data['sigma_w'],
        'tau_avg': float(data['tau_avg']),
        'y0_nom': np.asarray(data['y0_nom'], dtype=float),
        'g_nom': np.asarray(data['g_nom'], dtype=float),
    }

    has_ori = ('mu_w_ori' in data.files and 'q0_nom' in data.files
               and 'g_ori_nom' in data.files)
    if has_ori:
        sigma_w_ori = data['sigma_w_ori'] if 'sigma_w_ori' in data.files else None
        if sigma_w_ori is None:
            has_ori = False
        else:
            params['mu_w_ori'] = data['mu_w_ori']
            params['sigma_w_ori'] = sigma_w_ori
            params['q0_nom'] = np.asarray(data['q0_nom'], dtype=float)
            params['g_ori_nom'] = np.asarray(data['g_ori_nom'], dtype=float)
    params['has_orientation'] = has_ori
    return params


# ---------------------------------------------------------------------------
# ROS 2 data collector node
# ---------------------------------------------------------------------------

class SharedAutonomyDataCollector(Node):
    """Subscribes to the arbitrator debug topics + the generalization broadcast,
    reconstructs the goal-generalized trajectory distribution, and exposes it
    (thread-safe) to the matplotlib animation loop.
    """

    def __init__(self, arm: str, max_points: int, params: dict):
        super().__init__('live_plotter_shared_autonomy_node')
        self.arm = arm
        self.max_points = max_points
        self.params = params
        self.has_orientation = params['has_orientation']

        self.core = ProDMP(ProDMPConfig(
            alpha_z=ALPHA_Z, alpha_s=ALPHA_S,
            num_basis=int(params['mu_w'].shape[1]),
            basis_width=BASIS_WIDTH, dt=DT))

        # Goal-generalized trajectory tables, rebuilt on each generalization
        # broadcast. Guarded by _lock; _version bumps so the plot can redraw.
        self._lock = threading.Lock()
        self._tables = None
        self._version = 0

        # Latest scalar values. Confidence is SAMPLED into history at the plot
        # rate (see sample_confidence), NOT appended per message, so the series
        # length is bounded by max_points regardless of the arbitrator's 200 Hz
        # publish rate -- this is the main lag fix.
        self.latest_j_star = 0.0
        self.latest_alpha_lin = 0.0
        self.latest_alpha_ang = 0.0
        self.latest_ee_pos = np.zeros(3)       # actual EE position
        self.latest_target_pos = np.zeros(3)   # commanded target position
        self.latest_ee_rv = np.zeros(3)        # actual EE orientation, rotvec rel q0_nom
        self.latest_target_rv = np.zeros(3)    # commanded target orientation, rotvec rel q0_nom

        # Latest SCALED confidences fed to alpha: C_Rs in [-gain, +gain]
        # (gain = c_r_sigmoid_gain_lin/_ang, default 10), C_Hs in
        # [0, 0.5]. Plotted grouped by confidence TYPE (robot vs human), each on
        # its own consistent scale, rather than mixing the very different raw
        # C_R / C_H scales in one axis.
        self.latest_c_rs_lin = 0.0
        self.latest_c_rs_ang = 0.0
        self.latest_c_hs_lin = 0.0
        self.latest_c_hs_ang = 0.0

        # Confidence history, appended by the animation loop (sample_confidence).
        self.time_hist = deque(maxlen=max_points)
        self.crs_lin_hist = deque(maxlen=max_points)
        self.crs_ang_hist = deque(maxlen=max_points)
        self.chs_lin_hist = deque(maxlen=max_points)
        self.chs_ang_hist = deque(maxlen=max_points)

        self.start_time = self.get_clock().now().nanoseconds / 1e9

        # Latched (transient_local) QoS to match the reference generator's
        # generalization publisher, so a late-joining plotter still receives it.
        gen_qos = QoSProfile(
            depth=1, history=HistoryPolicy.KEEP_LAST,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(
            Float64MultiArray, f'/prodmp/generalization/{arm}',
            self._generalization_cb, gen_qos)

        # Per-arm topics (single-arbitrator-dual-arm refactor): this plotter
        # already has its own 'arm' parameter, so it subscribes to THAT
        # arm's j_star/alpha instead of the legacy unqualified topics (which
        # mirror whichever arm is currently blending and could silently be
        # the OTHER arm if this plotter's target arm is not the assisted one).
        self.create_subscription(
            Float64, f'/arbitrator/{arm}/j_star', self._j_star_cb, 10)
        self.create_subscription(
            Float64, f'/arbitrator/{arm}/alpha_lin', self._alpha_lin_cb, 10)
        self.create_subscription(
            Float64, f'/arbitrator/{arm}/alpha_ang', self._alpha_ang_cb, 10)
        self.create_subscription(Float64, '/arbitrator/C_Rs_lin', self._c_rs_lin_cb, 10)
        self.create_subscription(Float64, '/arbitrator/C_Rs_ang', self._c_rs_ang_cb, 10)
        self.create_subscription(Float64, '/arbitrator/C_Hs_lin', self._c_hs_lin_cb, 10)
        self.create_subscription(Float64, '/arbitrator/C_Hs_ang', self._c_hs_ang_cb, 10)
        self.create_subscription(QpState, '/qp_debug/ee_real', self._ee_cb, 10)
        self.create_subscription(
            QpTarget, f'/qp/target_state/{self.arm}', self._target_cb, 10)

        self.get_logger().info(
            f"Shared autonomy live plotter collector initialized (arm={arm}, "
            f"has_orientation={self.has_orientation}). Waiting for "
            f"/prodmp/generalization/{arm} ...")

    # --- Generalized-trajectory reconstruction ----------------------------

    def _generalization_cb(self, msg: Float64MultiArray):
        """Rebuild the goal-generalized trajectory from the broadcast.

        Layout (>= 10 floats): start(3), goal(3), g_ori(3), tau(1)[, has_ori].
        """
        data = list(msg.data)
        if len(data) < 10:
            self.get_logger().warn(
                f"Ignoring malformed generalization broadcast (len={len(data)}).")
            return
        start = np.array(data[0:3], dtype=float)
        goal = np.array(data[3:6], dtype=float)
        g_ori = np.array(data[6:9], dtype=float)
        tau = float(data[9]) if data[9] > 1e-6 else self.params['tau_avg']
        self._rebuild_tables(start, goal, g_ori, tau)

    def _rebuild_tables(self, start: np.ndarray, goal: np.ndarray,
                        g_ori: np.ndarray, tau: float):
        """Compute the GENERALIZED mu(s)/sigma(s) for position (gamma/R spatial
        scaling) and orientation (re-targeted goal), matching arbitrator_node.
        """
        # Must match the arbitrator's rollout length exactly, or the j* index
        # this plots against refers to a different sample. Uses the canonical
        # default in prodmp_core rather than a local literal.
        settle = required_settle_time(ALPHA_S, tau)
        n_steps = int((tau + settle) / DT) + 1

        _, mu_t, sigma_t = self.core.generalized_trajectory_distribution(
            self.params['mu_w'], self.params['sigma_w'], start, goal,
            self.params['y0_nom'], self.params['g_nom'], tau, n_steps=n_steps)
        std_pos = np.sqrt(np.clip(
            np.stack([sigma_t[:, d, d] for d in range(3)], axis=1), 0.0, None))

        if self.has_orientation:
            _, mu_t_ori, sigma_t_ori = self.core.trajectory_distribution(
                self.params['mu_w_ori'], self.params['sigma_w_ori'],
                np.zeros(3), g_ori, tau, n_steps=n_steps)
            std_ori = np.sqrt(np.clip(
                np.stack([sigma_t_ori[:, d, d] for d in range(3)], axis=1), 0.0, None))
        else:
            mu_t_ori = None
            std_ori = None

        n = mu_t.shape[0]
        t_axis = np.arange(n) * DT
        # Canonical phase s = exp(-(alpha_s/tau) * t): 1 at start -> ~0 at goal,
        # same convention the arbitrator/table use.
        s_axis = np.exp(-(ALPHA_S / tau) * t_axis) if tau > 0 else np.ones(n)

        tables = {
            'mu_t': mu_t, 'std_pos': std_pos,
            'mu_t_ori': mu_t_ori, 'std_ori': std_ori,
            's_axis': s_axis, 'n': n, 'tau': tau,
            'start': start, 'goal': goal, 'g_ori': g_ori,
        }
        with self._lock:
            self._tables = tables
            self._version += 1
        self.get_logger().info(
            f"Rebuilt GENERALIZED trajectory for plot: n={n}, tau={tau:.2f}s, "
            f"goal={np.round(goal, 3)}, has_orientation={self.has_orientation}.")

    def get_tables(self):
        with self._lock:
            return self._tables, self._version

    # --- Orientation helper ----------------------------------------------

    def _to_rotvec(self, quat_xyzw: np.ndarray) -> np.ndarray:
        """Quaternion (xyzw) -> rotation vector RELATIVE to q0_nom (as the model
        and arbitrator express orientation)."""
        q_rel = _quat_multiply(_quat_conjugate(self.params['q0_nom']), quat_xyzw)
        return _quat_to_rotvec(q_rel)

    # --- Callbacks --------------------------------------------------------

    def _j_star_cb(self, msg: Float64):
        self.latest_j_star = msg.data

    def _alpha_lin_cb(self, msg: Float64):
        self.latest_alpha_lin = msg.data

    def _alpha_ang_cb(self, msg: Float64):
        self.latest_alpha_ang = msg.data

    def _c_rs_lin_cb(self, msg: Float64):
        self.latest_c_rs_lin = msg.data

    def _c_rs_ang_cb(self, msg: Float64):
        self.latest_c_rs_ang = msg.data

    def _c_hs_lin_cb(self, msg: Float64):
        self.latest_c_hs_lin = msg.data

    def _c_hs_ang_cb(self, msg: Float64):
        self.latest_c_hs_ang = msg.data

    def sample_confidence(self):
        """Append the current scaled confidences to the history, at the caller's
        (plot) rate. Called once per animation frame so history length tracks
        max_points regardless of the arbitrator's 200 Hz publish rate, and all
        four series share one aligned time base."""
        t = (self.get_clock().now().nanoseconds / 1e9) - self.start_time
        self.time_hist.append(t)
        self.crs_lin_hist.append(self.latest_c_rs_lin)
        self.crs_ang_hist.append(self.latest_c_rs_ang)
        self.chs_lin_hist.append(self.latest_c_hs_lin)
        self.chs_ang_hist.append(self.latest_c_hs_ang)

    def _ee_cb(self, msg: QpState):
        pose = getattr(msg, f'ee_pose_{self.arm}')
        self.latest_ee_pos = np.array([
            pose.position.x, pose.position.y, pose.position.z])
        if self.has_orientation:
            q = np.array([pose.orientation.x, pose.orientation.y,
                          pose.orientation.z, pose.orientation.w])
            self.latest_ee_rv = self._to_rotvec(q)

    def _target_cb(self, msg: QpTarget):
        self.latest_target_pos = np.array([
            msg.pose.position.x, msg.pose.position.y, msg.pose.position.z])
        if self.has_orientation:
            q = np.array([msg.pose.orientation.x, msg.pose.orientation.y,
                          msg.pose.orientation.z, msg.pose.orientation.w])
            self.latest_target_rv = self._to_rotvec(q)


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
        description='Unified live plotter for shared autonomy arbitration '
                    '(goal-generalized trajectory, position + orientation).')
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

    print(f"Loading ProDMP model params from {data_dir}/{args.arm}/ ...")
    params = load_model_params(data_dir, args.arm, args.output_filename)
    print(f"Model loaded (has_orientation={params['has_orientation']}). The "
          f"goal-generalized trajectory will be reconstructed from the latched "
          f"/prodmp/generalization/{args.arm} broadcast.")

    # ------------------------------------------------------------------
    # ROS 2 setup
    # ------------------------------------------------------------------
    rclpy.init()
    ros_node = SharedAutonomyDataCollector(
        arm=args.arm, max_points=args.max_points, params=params)

    spin_thread = threading.Thread(target=rclpy.spin, args=(ros_node,), daemon=True)
    spin_thread.start()

    # ------------------------------------------------------------------
    # Matplotlib figure layout
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(14, 11), constrained_layout=True)
    fig.canvas.manager.set_window_title(
        "Shared Autonomy - Goal-Generalized Trajectory Live Plotter")

    # 6 columns so the confidence/bar rows split into two EQUAL half-width
    # panels while the trajectory rows keep three (X/Y/Z) panels.
    gs = GridSpec(4, 6, figure=fig, height_ratios=[2, 2, 1.5, 0.8])

    ax_pos = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]),
              fig.add_subplot(gs[0, 4:6])]
    ax_ori = [fig.add_subplot(gs[1, 0:2]), fig.add_subplot(gs[1, 2:4]),
              fig.add_subplot(gs[1, 4:6])]
    # Confidence grouped by TYPE: one panel for robot C_Rs (position +
    # orientation), one for human C_Hs (position + orientation).
    ax_cr = fig.add_subplot(gs[2, 0:3])
    ax_ch = fig.add_subplot(gs[2, 3:6])
    ax_bar_lin = fig.add_subplot(gs[3, 0:3])
    ax_bar_ang = fig.add_subplot(gs[3, 3:6])

    pos_labels = ['X', 'Y', 'Z']
    ori_labels = ['RX', 'RY', 'RZ']

    # Placeholders shown until the first generalization broadcast arrives.
    for d in range(3):
        ax_pos[d].set_title(f'Position - {pos_labels[d]}', fontsize=10)
        ax_pos[d].text(0.5, 0.5,
                       f'waiting for\n/prodmp/generalization/{args.arm}',
                       ha='center', va='center', transform=ax_pos[d].transAxes,
                       fontsize=9, color='gray')
        ax_ori[d].set_title(f'Orientation - {ori_labels[d]}', fontsize=10)
        ax_ori[d].text(0.5, 0.5,
                       f'waiting for\n/prodmp/generalization/{args.arm}',
                       ha='center', va='center', transform=ax_ori[d].transAxes,
                       fontsize=9, color='gray')

    # Robot-confidence panel: C_Rs (position + orientation), scaled to [-10, 10].
    # Fixed y-limits (no per-frame autoscale -> less redraw work / less lag).
    ax_cr.set_title('Robot confidence  C_Rs  (scaled -> [-10, 10])', fontsize=10)
    ax_cr.set_xlabel('Time (s)')
    ax_cr.set_ylabel('C_Rs')
    ax_cr.set_ylim(-10.5, 10.5)
    ax_cr.axhline(0.0, color='gray', linestyle=':', linewidth=0.8)
    ax_cr.grid(True, linestyle='--', alpha=0.5)
    line_crs_lin, = ax_cr.plot([], [], '-', color='crimson', linewidth=1.5, label='position')
    line_crs_ang, = ax_cr.plot([], [], '-', color='darkorange', linewidth=1.5, label='orientation')
    ax_cr.legend(loc='upper right', fontsize=8)

    # Human-confidence panel: C_Hs (position + orientation), scaled to [0, 0.5].
    ax_ch.set_title('Human confidence  C_Hs  (scaled -> [0, 0.5])', fontsize=10)
    ax_ch.set_xlabel('Time (s)')
    ax_ch.set_ylabel('C_Hs')
    ax_ch.set_ylim(-0.02, 0.52)
    ax_ch.grid(True, linestyle='--', alpha=0.5)
    line_chs_lin, = ax_ch.plot([], [], '-', color='navy', linewidth=1.5, label='position')
    line_chs_ang, = ax_ch.plot([], [], '-', color='teal', linewidth=1.5, label='orientation')
    ax_ch.legend(loc='upper right', fontsize=8)

    # Mutable drawing state: marker handles + the trajectory version drawn.
    state = {
        'version': -1,
        'pos_target': [], 'pos_ee': [], 'pos_phase': [], 'pos_guide': [],
        'ori_target': [], 'ori_ee': [], 'ori_phase': [], 'ori_guide': [],
    }

    def _draw_trajectory_row(axes, labels, mu_t, std_t, s_axis, ylabel,
                             env_color, key_prefix):
        """(Re)draw one trajectory row (position or orientation): mean, +/-2σ
        envelope, alignment guideline, and the target/EE/phase markers. Stores
        the marker handles in ``state`` under ``<key_prefix>_*``."""
        state[f'{key_prefix}_target'] = []
        state[f'{key_prefix}_ee'] = []
        state[f'{key_prefix}_phase'] = []
        state[f'{key_prefix}_guide'] = []
        for d in range(3):
            ax = axes[d]
            ax.cla()
            ax.set_title(f'{ylabel} (goal-generalized) - {labels[d]}', fontsize=10)
            ax.set_xlabel('Phase s')
            ax.set_ylabel(f'{labels[d]} ({"m" if key_prefix == "pos" else "rad"})')
            ax.grid(True, linestyle='--', alpha=0.5)
            ax.invert_xaxis()  # s decays 1->0, so left=start, right=goal
            ax.plot(s_axis, mu_t[:, d], 'k-', linewidth=1.5, label='mean mu(s)')
            ax.fill_between(
                s_axis, mu_t[:, d] - 2.0 * std_t[:, d], mu_t[:, d] + 2.0 * std_t[:, d],
                alpha=0.25, color=env_color, label='+/- 2 sigma')
            guide = ax.axvline(0, color='lightgray', linewidth=1.0, alpha=0.6, zorder=1)
            state[f'{key_prefix}_guide'].append(guide)
            tm, = ax.plot([], [], 'ro', markersize=8, label='target')
            state[f'{key_prefix}_target'].append(tm)
            em, = ax.plot([], [], 'go', markersize=8, label='actual EE')
            state[f'{key_prefix}_ee'].append(em)
            pm, = ax.plot([], [], 'o', color='darkviolet', markersize=8,
                          markeredgecolor='black', markeredgewidth=0.5,
                          label='mean @ j*')
            state[f'{key_prefix}_phase'].append(pm)
            ax.legend(loc='upper right', fontsize=7)

    def _redraw_trajectories(tables):
        _draw_trajectory_row(
            ax_pos, pos_labels, tables['mu_t'], tables['std_pos'],
            tables['s_axis'], 'Position', 'steelblue', 'pos')
        if tables['mu_t_ori'] is not None:
            _draw_trajectory_row(
                ax_ori, ori_labels, tables['mu_t_ori'], tables['std_ori'],
                tables['s_axis'], 'Orientation', 'seagreen', 'ori')
        else:
            for d in range(3):
                ax_ori[d].cla()
                ax_ori[d].set_title(f'Orientation - {ori_labels[d]}', fontsize=9)
                ax_ori[d].text(0.5, 0.5, 'no orientation\nmodel in .npz',
                               ha='center', va='center',
                               transform=ax_ori[d].transAxes,
                               fontsize=9, color='gray')
            state['ori_target'] = []
            state['ori_ee'] = []
            state['ori_phase'] = []
            state['ori_guide'] = []

    # ------------------------------------------------------------------
    # Animation update
    # ------------------------------------------------------------------
    def update(frame):
        tables, version = ros_node.get_tables()

        if tables is not None:
            if version != state['version']:
                _redraw_trajectories(tables)
                state['version'] = version

            n = tables['n']
            s_axis = tables['s_axis']
            mu_t = tables['mu_t']
            mu_t_ori = tables['mu_t_ori']
            j = int(np.clip(ros_node.latest_j_star, 0, n - 1))
            s_j = s_axis[j]

            target_pos = ros_node.latest_target_pos
            ee_pos = ros_node.latest_ee_pos
            for d in range(3):
                state['pos_guide'][d].set_xdata([s_j, s_j])
                state['pos_target'][d].set_data([s_j], [target_pos[d]])
                state['pos_ee'][d].set_data([s_j], [ee_pos[d]])
                state['pos_phase'][d].set_data([s_j], [mu_t[j, d]])

            if mu_t_ori is not None and state['ori_phase']:
                target_rv = ros_node.latest_target_rv
                ee_rv = ros_node.latest_ee_rv
                for d in range(3):
                    state['ori_guide'][d].set_xdata([s_j, s_j])
                    state['ori_target'][d].set_data([s_j], [target_rv[d]])
                    state['ori_ee'][d].set_data([s_j], [ee_rv[d]])
                    state['ori_phase'][d].set_data([s_j], [mu_t_ori[j, d]])

        # Sample the scaled confidences into history at THIS (plot) rate, then
        # redraw. One aligned time base for all four series; fixed y-limits, so
        # only x is rescaled (rolling window).
        ros_node.sample_confidence()
        t_hist = list(ros_node.time_hist)
        if len(t_hist) >= 2:
            crs_lin = list(ros_node.crs_lin_hist)
            crs_ang = list(ros_node.crs_ang_hist)
            chs_lin = list(ros_node.chs_lin_hist)
            chs_ang = list(ros_node.chs_ang_hist)
            line_crs_lin.set_data(t_hist, crs_lin)
            line_crs_ang.set_data(t_hist, crs_ang)
            line_chs_lin.set_data(t_hist, chs_lin)
            line_chs_ang.set_data(t_hist, chs_ang)
            x_min, x_max = t_hist[0], t_hist[-1]
            pad = (x_max - x_min) * 0.05 if x_max > x_min else 1.0
            ax_cr.set_xlim(x_min, x_max + pad)
            ax_ch.set_xlim(x_min, x_max + pad)
            ax_cr.set_title(
                f'Robot confidence  C_Rs [-10,10]  -  pos={crs_lin[-1]:+.2f}  |  '
                f'ori={crs_ang[-1]:+.2f}', fontsize=10)
            ax_ch.set_title(
                f'Human confidence  C_Hs [0,0.5]  -  pos={chs_lin[-1]:.2f}  |  '
                f'ori={chs_ang[-1]:.2f}', fontsize=10)

        # Authority bars
        _draw_alpha_bar(ax_bar_lin, ros_node.latest_alpha_lin,
                        'Authority Allocation (alpha_lin)')
        _draw_alpha_bar(ax_bar_ang, ros_node.latest_alpha_ang,
                        'Authority Allocation (alpha_ang)')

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
