#!/usr/bin/env python3
"""Live plotter for shared-autonomy arbitration.

This plotter intentionally does NOT load the offline ProDMP ``.npz`` data.
Instead, it subscribes to the live RViz MarkerArray published by the ProDMP
reference generator on ``/rviz/prodmp_reference_<arm>`` and plots the LINE_STRIP
trajectory from that message.  That LINE_STRIP is the startup-generalized rollout
currently visualized in RViz, so this plotter stays consistent with the actual
reference being generated at runtime.
"""
from __future__ import annotations

import argparse
import threading
from collections import deque

import matplotlib.pyplot as plt
import numpy as np
import rclpy
from matplotlib.animation import FuncAnimation
from matplotlib.gridspec import GridSpec
from rclpy.node import Node
from std_msgs.msg import Float64, String
from triago_qp_msgs.msg import QpState, QpTarget
from visualization_msgs.msg import Marker, MarkerArray


class SharedAutonomyDataCollector(Node):
    """Collect live ROS data for the Matplotlib animation thread."""

    def __init__(self, arm: str, max_points: int):
        super().__init__('live_plotter_shared_autonomy_node')
        self.arm = arm
        self.max_points = max_points
        self.lock = threading.Lock()

        self.rollout_xyz = np.empty((0, 3), dtype=float)
        self.rollout_source_stamp = None
        self.latest_j_star = 0.0
        self.latest_alpha_lin = 0.0
        self.latest_alpha_ang = 0.0
        self.latest_ee_pos = np.zeros(3)
        self.latest_qp_target_pos = np.zeros(3)
        self.latest_prodmp_target_pos = np.zeros(3)
        self.have_ee = False
        self.have_qp_target = False
        self.have_prodmp_target = False
        self.phase_method = '?'

        self.time_lin = deque(maxlen=max_points)
        self.c_r_lin = deque(maxlen=max_points)
        self.c_h_lin = deque(maxlen=max_points)
        self.time_ang = deque(maxlen=max_points)
        self.c_r_ang = deque(maxlen=max_points)
        self.c_h_ang = deque(maxlen=max_points)
        self.time_phase = deque(maxlen=max_points)
        self.phase_hist = deque(maxlen=max_points)

        self.start_time = self.get_clock().now().nanoseconds / 1e9

        self.create_subscription(
            MarkerArray, f'/rviz/prodmp_reference_{self.arm}',
            self._rviz_reference_cb, 10)
        self.create_subscription(
            QpTarget, f'/prodmp/target_state/{self.arm}',
            self._prodmp_target_cb, 10)
        self.create_subscription(
            QpTarget, f'/qp/target_state/{self.arm}',
            self._qp_target_cb, 10)
        self.create_subscription(QpState, '/qp_debug/ee_real', self._ee_cb, 10)

        self.create_subscription(Float64, '/arbitrator/j_star', self._j_star_cb, 10)
        self.create_subscription(Float64, '/arbitrator/alpha_lin', self._alpha_lin_cb, 10)
        self.create_subscription(Float64, '/arbitrator/alpha_ang', self._alpha_ang_cb, 10)
        self.create_subscription(Float64, '/arbitrator/C_R_lin', self._c_r_lin_cb, 10)
        self.create_subscription(Float64, '/arbitrator/C_H_lin', self._c_h_lin_cb, 10)
        self.create_subscription(Float64, '/arbitrator/C_R_ang', self._c_r_ang_cb, 10)
        self.create_subscription(Float64, '/arbitrator/C_H_ang', self._c_h_ang_cb, 10)
        self.create_subscription(String, '/arbitrator/phase_method', self._phase_method_cb, 10)

        self.get_logger().info(
            f"Shared-autonomy live plotter initialized for arm='{self.arm}'. "
            f"Rollout source: /rviz/prodmp_reference_{self.arm}")

    def _now_rel(self) -> float:
        return (self.get_clock().now().nanoseconds / 1e9) - self.start_time

    @staticmethod
    def _extract_rollout_from_markers(msg: MarkerArray) -> np.ndarray | None:
        """Return the plotted ProDMP path from the RViz MarkerArray.

        The ProDMP reference generator publishes the generated rollout as a
        LINE_STRIP marker with id 0.  Fall back to the longest LINE_STRIP so the
        plotter remains robust if the marker id changes.
        """
        line_candidates = [m for m in msg.markers
                           if m.type == Marker.LINE_STRIP and len(m.points) >= 2]
        if not line_candidates:
            return None
        marker = next((m for m in line_candidates if m.id == 0), None)
        if marker is None:
            marker = max(line_candidates, key=lambda m: len(m.points))
        return np.asarray([[p.x, p.y, p.z] for p in marker.points], dtype=float)

    def _rviz_reference_cb(self, msg: MarkerArray):
        rollout = self._extract_rollout_from_markers(msg)
        if rollout is None:
            return
        with self.lock:
            self.rollout_xyz = rollout
            if msg.markers:
                self.rollout_source_stamp = msg.markers[0].header.stamp

    def _j_star_cb(self, msg: Float64):
        with self.lock:
            self.latest_j_star = float(msg.data)
            self.time_phase.append(self._now_rel())
            self.phase_hist.append(float(msg.data))

    def _alpha_lin_cb(self, msg: Float64):
        with self.lock:
            self.latest_alpha_lin = float(msg.data)

    def _alpha_ang_cb(self, msg: Float64):
        with self.lock:
            self.latest_alpha_ang = float(msg.data)

    def _c_r_lin_cb(self, msg: Float64):
        with self.lock:
            self.time_lin.append(self._now_rel())
            self.c_r_lin.append(float(msg.data))

    def _c_h_lin_cb(self, msg: Float64):
        with self.lock:
            self.c_h_lin.append(float(msg.data))

    def _c_r_ang_cb(self, msg: Float64):
        with self.lock:
            self.time_ang.append(self._now_rel())
            self.c_r_ang.append(float(msg.data))

    def _c_h_ang_cb(self, msg: Float64):
        with self.lock:
            self.c_h_ang.append(float(msg.data))

    def _ee_cb(self, msg: QpState):
        pose = getattr(msg, f'ee_pose_{self.arm}')
        with self.lock:
            self.latest_ee_pos = np.array(
                [pose.position.x, pose.position.y, pose.position.z], dtype=float)
            self.have_ee = True

    def _qp_target_cb(self, msg: QpTarget):
        with self.lock:
            self.latest_qp_target_pos = np.array(
                [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z], dtype=float)
            self.have_qp_target = True

    def _prodmp_target_cb(self, msg: QpTarget):
        with self.lock:
            self.latest_prodmp_target_pos = np.array(
                [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z], dtype=float)
            self.have_prodmp_target = True

    def _phase_method_cb(self, msg: String):
        with self.lock:
            self.phase_method = msg.data

    def snapshot(self) -> dict:
        with self.lock:
            return {
                'rollout_xyz': self.rollout_xyz.copy(),
                'latest_j_star': self.latest_j_star,
                'latest_alpha_lin': self.latest_alpha_lin,
                'latest_alpha_ang': self.latest_alpha_ang,
                'latest_ee_pos': self.latest_ee_pos.copy(),
                'latest_qp_target_pos': self.latest_qp_target_pos.copy(),
                'latest_prodmp_target_pos': self.latest_prodmp_target_pos.copy(),
                'have_ee': self.have_ee,
                'have_qp_target': self.have_qp_target,
                'have_prodmp_target': self.have_prodmp_target,
                'phase_method': self.phase_method,
                'time_lin': list(self.time_lin),
                'c_r_lin': list(self.c_r_lin),
                'c_h_lin': list(self.c_h_lin),
                'time_ang': list(self.time_ang),
                'c_r_ang': list(self.c_r_ang),
                'c_h_ang': list(self.c_h_ang),
                'time_phase': list(self.time_phase),
                'phase_hist': list(self.phase_hist),
            }


def _nearest_rollout_index(rollout_xyz: np.ndarray, point_xyz: np.ndarray) -> int | None:
    if rollout_xyz.size == 0:
        return None
    distances = np.linalg.norm(rollout_xyz - point_xyz.reshape(1, 3), axis=1)
    return int(np.argmin(distances))


def _alpha_to_color(alpha: float):
    alpha = float(np.clip(alpha, 0.0, 1.0))
    blue = np.array([0.10, 0.35, 0.95])
    red = np.array([0.95, 0.30, 0.10])
    return tuple((1.0 - alpha) * blue + alpha * red)


def _draw_alpha_bar(ax, alpha_val: float, title: str):
    ax.cla()
    ax.set_ylim(0.0, 1.0)
    ax.set_xlim(-1.0, 1.0)
    ax.set_xticks([])
    ax.set_title(title, fontsize=9)
    ax.axhline(0.0, color='blue', linestyle='--', linewidth=0.8)
    ax.axhline(0.5, color='gray', linestyle=':', linewidth=0.8)
    ax.axhline(1.0, color='red', linestyle='--', linewidth=0.8)
    ax.text(-1.15, 0.0, 'HUMAN', va='center', ha='right', fontsize=8, color='blue')
    ax.text(-1.15, 1.0, 'ROBOT', va='center', ha='right', fontsize=8, color='red')
    val = float(np.clip(alpha_val, 0.0, 1.0))
    ax.bar([0.0], [val], width=0.6, color=_alpha_to_color(val))
    ax.text(0.0, min(val + 0.03, 0.97), f'{val:.2f}', ha='center', fontsize=9)


def _plot_live_point(ax, rollout_xyz: np.ndarray, point_xyz: np.ndarray,
                     dim: int, label: str, color: str, marker: str):
    idx = _nearest_rollout_index(rollout_xyz, point_xyz)
    if idx is None:
        return
    ax.scatter([idx], [point_xyz[dim]], s=45, c=color, marker=marker,
               edgecolors='black', linewidths=0.5, label=label, zorder=5)


def main():
    parser = argparse.ArgumentParser(
        description='Live plotter for shared autonomy using the live RViz ProDMP rollout.')
    parser.add_argument('--arm', type=str, default='right',
                        help='Arm to visualize: left or right (default: right).')
    parser.add_argument('--max-points', type=int, default=500,
                        help='Sliding window size for time-series plots.')
    parser.add_argument('--interval-ms', type=int, default=200,
                        help='Matplotlib refresh interval in milliseconds.')
    args = parser.parse_args()

    rclpy.init()
    ros_node = SharedAutonomyDataCollector(arm=args.arm, max_points=args.max_points)
    spin_thread = threading.Thread(target=rclpy.spin, args=(ros_node,), daemon=True)
    spin_thread.start()

    fig = plt.figure(figsize=(14, 10), constrained_layout=True)
    try:
        fig.canvas.manager.set_window_title('Shared Autonomy - Live Rollout Plotter')
    except Exception:
        pass
    gs = GridSpec(4, 3, figure=fig, height_ratios=[2.0, 1.1, 1.3, 0.8])

    ax_traj = [fig.add_subplot(gs[0, col]) for col in range(3)]
    ax_phase = fig.add_subplot(gs[1, :])
    ax_conf_lin = fig.add_subplot(gs[2, 0:2])
    ax_conf_ang = fig.add_subplot(gs[2, 2])
    ax_alpha_lin = fig.add_subplot(gs[3, 0])
    ax_alpha_ang = fig.add_subplot(gs[3, 1])
    ax_legend = fig.add_subplot(gs[3, 2])
    ax_legend.axis('off')

    dim_labels = ['X', 'Y', 'Z']

    def update(_frame):
        snap = ros_node.snapshot()
        rollout = snap['rollout_xyz']
        n_rollout = int(rollout.shape[0])

        source = f'/rviz/prodmp_reference_{args.arm}'
        fig.suptitle(
            f"Shared autonomy live plotter | rollout source: {source} | "
            f"points={n_rollout} | phase_method={snap['phase_method']}",
            fontsize=11)

        x = np.arange(n_rollout)
        for dim, ax in enumerate(ax_traj):
            ax.cla()
            ax.set_title(f'Live generated rollout - {dim_labels[dim]}', fontsize=9)
            ax.set_xlabel('RViz rollout sample index')
            ax.set_ylabel(f'{dim_labels[dim]} [m]')
            ax.grid(True, alpha=0.3)

            if n_rollout >= 2:
                ax.plot(x, rollout[:, dim], color='black', linewidth=1.6,
                        label='RViz ProDMP rollout')

                # j* comes from the arbitrator phase estimator.  The RViz path may
                # be decimated, so clamp the marker to the available live path.
                j_idx = int(round(float(snap['latest_j_star'])))
                j_idx = max(0, min(n_rollout - 1, j_idx))
                ax.axvline(j_idx, color='violet', linestyle='--', linewidth=1.0,
                           alpha=0.65)
                ax.scatter([j_idx], [rollout[j_idx, dim]], s=55, c='violet',
                           edgecolors='black', linewidths=0.5,
                           label='j* on RViz rollout', zorder=6)

                if snap['have_prodmp_target']:
                    _plot_live_point(ax, rollout, snap['latest_prodmp_target_pos'],
                                     dim, 'current /prodmp target', 'orange', 'o')
                if snap['have_qp_target']:
                    _plot_live_point(ax, rollout, snap['latest_qp_target_pos'],
                                     dim, 'current /qp target', 'red', 's')
                if snap['have_ee']:
                    _plot_live_point(ax, rollout, snap['latest_ee_pos'],
                                     dim, 'actual EE', 'green', '^')
                ax.legend(loc='best', fontsize=7)
            else:
                ax.text(0.5, 0.5,
                        f'Waiting for MarkerArray on\n{source}',
                        ha='center', va='center', transform=ax.transAxes,
                        fontsize=10)

        ax_phase.cla()
        ax_phase.set_title('Arbitrator phase index j* over time', fontsize=9)
        ax_phase.set_xlabel('Time [s]')
        ax_phase.set_ylabel('j*')
        ax_phase.grid(True, alpha=0.3)
        if snap['time_phase']:
            ax_phase.plot(snap['time_phase'], snap['phase_hist'], color='purple', linewidth=1.5)
            ax_phase.text(0.01, 0.92, f"current j*={snap['latest_j_star']:.1f}",
                          transform=ax_phase.transAxes, fontsize=9)

        ax_conf_lin.cla()
        ax_conf_lin.set_title('Linear confidence', fontsize=9)
        ax_conf_lin.set_xlabel('Time [s]')
        ax_conf_lin.set_ylabel('Confidence')
        ax_conf_lin.set_ylim(-0.05, 1.05)
        ax_conf_lin.grid(True, alpha=0.3)
        n_lin = min(len(snap['time_lin']), len(snap['c_r_lin']), len(snap['c_h_lin']))
        if n_lin > 0:
            t = snap['time_lin'][-n_lin:]
            ax_conf_lin.plot(t, snap['c_r_lin'][-n_lin:], label='C_R lin', color='red')
            ax_conf_lin.plot(t, snap['c_h_lin'][-n_lin:], label='C_H lin', color='blue')
            ax_conf_lin.legend(loc='best', fontsize=8)

        ax_conf_ang.cla()
        ax_conf_ang.set_title('Angular confidence', fontsize=9)
        ax_conf_ang.set_xlabel('Time [s]')
        ax_conf_ang.set_ylim(-0.05, 1.05)
        ax_conf_ang.grid(True, alpha=0.3)
        n_ang = min(len(snap['time_ang']), len(snap['c_r_ang']), len(snap['c_h_ang']))
        if n_ang > 0:
            t = snap['time_ang'][-n_ang:]
            ax_conf_ang.plot(t, snap['c_r_ang'][-n_ang:], label='C_R ang', color='red')
            ax_conf_ang.plot(t, snap['c_h_ang'][-n_ang:], label='C_H ang', color='blue')
            ax_conf_ang.legend(loc='best', fontsize=8)

        _draw_alpha_bar(ax_alpha_lin, snap['latest_alpha_lin'], 'Authority alpha_lin')
        _draw_alpha_bar(ax_alpha_ang, snap['latest_alpha_ang'], 'Authority alpha_ang')

        ax_legend.cla()
        ax_legend.axis('off')
        legend_text = (
            'Trajectory source\n'
            f'  {source}\n\n'
            'Markers\n'
            '  violet: j* on displayed rollout\n'
            '  orange: current /prodmp target\n'
            '  red: current /qp blended target\n'
            '  green: measured EE\n\n'
            'No offline .npz data is loaded.'
        )
        ax_legend.text(0.0, 1.0, legend_text, va='top', fontsize=8)

    ani = FuncAnimation(fig, update, interval=args.interval_ms, cache_frame_data=False)

    try:
        plt.show()
    finally:
        ros_node.destroy_node()
        rclpy.shutdown()
        spin_thread.join(timeout=1.0)


if __name__ == '__main__':
    main()
