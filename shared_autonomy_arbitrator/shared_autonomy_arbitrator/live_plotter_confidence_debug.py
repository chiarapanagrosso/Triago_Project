#!/usr/bin/env python3

"""
live_plotter_confidence_debug.py

Diagnostic live plotter that DECOMPOSES the human-confidence computation so you
can judge whether C_H is reasonable, instead of staring at a single opaque
number.

The arbitrator computes:
    M_D  = sqrt((x - mu)^T Sigma^-1 (x - mu))     (Mahalanobis distance)
    M_Da = running_avg(M_D, T_f)                  (smoothed)
    C_H  = exp(-M_Da / q)                         (human confidence in [0,1])

A low C_H can mean two very different things:
  (a) the operator is genuinely far from the learned path (large Euclidean
      error), or
  (b) the covariance tube is very tight (e.g. at the terminal phase, where all
      demonstrations converge to the goal), so even a few-mm offset produces a
      huge Mahalanobis distance and collapses C_H.

This plotter subscribes to /arbitrator/confidence_debug_{lin,ang}
(Float64MultiArray, 11-float layout published by arbitrator_node.py) and shows:

  Row 1: M_D (raw) and M_Da (smoothed) over time  |  C_H over time.
  Row 2: Euclidean error vs tube width (sigma_rms) over time — THE key plot:
         "how far am I" (m/rad) vs "how wide is the learned tube" (m/rad).
         A large M_D with a small Euclidean error but a tiny tube = case (b).
  Row 3: Per-axis Mahalanobis contribution |err_i| / std_i over time (x/y/z),
         so you can see which axis is collapsing C_H, plus a text summary of
         the current decomposition.

Usage:
  ros2 run shared_autonomy_arbitrator live_plotter_confidence_debug
  ros2 run shared_autonomy_arbitrator live_plotter_confidence_debug \\
      --ros-args -p channel:=ang -p q_ang:=15.0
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
from std_msgs.msg import Float64, Float64MultiArray

# Bundle layout published by arbitrator_node.py on
# /arbitrator/confidence_debug_{lin,ang} (keep in sync with the publisher).
IDX_EUCL = 0
IDX_M_D = 1
IDX_M_DA = 2
IDX_C_H = 3
IDX_SIGMA_RMS = 4
IDX_ERR = slice(5, 8)
IDX_STD = slice(8, 11)


class ConfidenceDebugCollector(Node):
    """Subscribes to the confidence-decomposition topic for one channel."""

    def __init__(self):
        super().__init__('confidence_debug_plotter_node')
        self._declare_and_read_parameters()

        self.q = self.q_lin if self.channel == 'lin' else self.q_ang
        topic = (f'/arbitrator/confidence_debug_{self.channel}')

        self.times = deque(maxlen=self.max_points)
        self.eucl = deque(maxlen=self.max_points)
        self.m_d = deque(maxlen=self.max_points)
        self.m_da = deque(maxlen=self.max_points)
        self.c_h = deque(maxlen=self.max_points)
        self.sigma_rms = deque(maxlen=self.max_points)
        self.err = deque(maxlen=self.max_points)   # each (3,)
        self.std = deque(maxlen=self.max_points)    # each (3,)
        self.latest_j_star = 0.0

        self.start_time = self.get_clock().now().nanoseconds / 1e9

        self.create_subscription(Float64MultiArray, topic, self._debug_cb, 10)
        self.create_subscription(Float64, '/arbitrator/j_star', self._j_star_cb, 10)

        self.get_logger().info(
            f"Confidence-debug plotter listening on {topic} (channel={self.channel}, "
            f"q={self.q}).")

    def _declare_and_read_parameters(self):
        self.declare_parameter('channel', 'lin')        # 'lin' or 'ang'
        self.declare_parameter('q_lin', 15.0)
        self.declare_parameter('q_ang', 15.0)
        self.declare_parameter('max_points', 600)
        gp = self.get_parameter
        self.channel = str(gp('channel').get_parameter_value().string_value).strip().lower()
        if self.channel not in ('lin', 'ang'):
            self.get_logger().warn(f"Unknown channel '{self.channel}'; using 'lin'.")
            self.channel = 'lin'
        self.q_lin = gp('q_lin').get_parameter_value().double_value
        self.q_ang = gp('q_ang').get_parameter_value().double_value
        self.max_points = int(gp('max_points').get_parameter_value().integer_value)

    def _debug_cb(self, msg: Float64MultiArray):
        d = msg.data
        if len(d) < 11:
            return
        t = (self.get_clock().now().nanoseconds / 1e9) - self.start_time
        self.times.append(t)
        self.eucl.append(d[IDX_EUCL])
        self.m_d.append(d[IDX_M_D])
        self.m_da.append(d[IDX_M_DA])
        self.c_h.append(d[IDX_C_H])
        self.sigma_rms.append(d[IDX_SIGMA_RMS])
        self.err.append(np.array(d[IDX_ERR]))
        self.std.append(np.array(d[IDX_STD]))

    def _j_star_cb(self, msg: Float64):
        self.latest_j_star = msg.data


def main(args=None):
    rclpy.init(args=args)
    ros_node = ConfidenceDebugCollector()
    channel = ros_node.channel
    q = ros_node.q
    unit = 'm' if channel == 'lin' else 'rad'

    spin_thread = threading.Thread(target=rclpy.spin, args=(ros_node,), daemon=True)
    spin_thread.start()

    fig = plt.figure(figsize=(15, 10), constrained_layout=True)
    fig.canvas.manager.set_window_title(
        f"Human Confidence Debug ({channel})")
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.0, 1.0, 1.2])

    # Row 1: Mahalanobis + C_H
    ax_md = fig.add_subplot(gs[0, 0])
    ax_md.set_title('Mahalanobis distance', fontsize=10)
    ax_md.set_ylabel('M_D')
    ax_md.grid(True, linestyle='--', alpha=0.4)
    l_md, = ax_md.plot([], [], color='tab:orange', lw=1.2, alpha=0.7, label='M_D (raw)')
    l_mda, = ax_md.plot([], [], color='tab:red', lw=2.0, label='M_Da (smoothed)')
    ax_md.legend(loc='upper left', fontsize=8)

    ax_ch = fig.add_subplot(gs[0, 1])
    ax_ch.set_title('Human confidence C_H = exp(-M_Da / q)', fontsize=10)
    ax_ch.set_ylabel('C_H')
    ax_ch.set_ylim(-0.02, 1.02)
    ax_ch.grid(True, linestyle='--', alpha=0.4)
    ax_ch.axhline(1.0, color='green', ls=':', lw=0.8)
    ax_ch.axhline(0.5, color='gray', ls=':', lw=0.8)
    l_ch, = ax_ch.plot([], [], color='tab:blue', lw=2.0, label='C_H')
    ax_ch.legend(loc='upper right', fontsize=8)

    # Row 2: Euclidean error vs tube width
    ax_err = fig.add_subplot(gs[1, 0])
    ax_err.set_title(f'Deviation vs tube width ({unit})', fontsize=10)
    ax_err.set_ylabel(unit)
    ax_err.grid(True, linestyle='--', alpha=0.4)
    l_eucl, = ax_err.plot([], [], color='tab:purple', lw=2.0, label=f'||error|| ({unit})')
    l_tube, = ax_err.plot([], [], color='tab:cyan', lw=2.0, label=f'tube sigma_rms ({unit})')
    ax_err.legend(loc='upper left', fontsize=8)

    ax_ratio = fig.add_subplot(gs[1, 1])
    ax_ratio.set_title('Isotropic proxy ||err||/sigma_rms  vs  actual M_D', fontsize=10)
    ax_ratio.set_ylabel('distance')
    ax_ratio.grid(True, linestyle='--', alpha=0.4)
    l_proxy, = ax_ratio.plot([], [], color='tab:green', lw=1.5,
                             label='||err|| / sigma_rms (isotropic)')
    l_mda2, = ax_ratio.plot([], [], color='tab:red', lw=1.5, alpha=0.7,
                            label='M_Da (true, w/ correlations)')
    ax_ratio.legend(loc='upper left', fontsize=8)

    # Row 3: per-axis contribution + text summary
    ax_axes = fig.add_subplot(gs[2, 0])
    ax_axes.set_title('Per-axis Mahalanobis contribution  |err_i| / std_i', fontsize=10)
    ax_axes.set_xlabel('Time (s)')
    ax_axes.set_ylabel('|err_i| / std_i')
    ax_axes.grid(True, linestyle='--', alpha=0.4)
    axis_colors = ('tab:red', 'tab:green', 'tab:blue')
    axis_names = ('x', 'y', 'z')
    l_axis = []
    for c, nm in zip(axis_colors, axis_names):
        ln, = ax_axes.plot([], [], color=c, lw=1.5, label=f'{nm}')
        l_axis.append(ln)
    ax_axes.legend(loc='upper left', fontsize=8)

    ax_text = fig.add_subplot(gs[2, 1])
    ax_text.axis('off')
    text_handle = ax_text.text(
        0.02, 0.98, '', transform=ax_text.transAxes, va='top', ha='left',
        family='monospace', fontsize=10)

    def update(_frame):
        t = list(ros_node.times)
        n = len(t)
        if n < 1:
            return

        eucl = np.array(list(ros_node.eucl)[:n])
        m_d = np.array(list(ros_node.m_d)[:n])
        m_da = np.array(list(ros_node.m_da)[:n])
        c_h = np.array(list(ros_node.c_h)[:n])
        srms = np.array(list(ros_node.sigma_rms)[:n])
        err = np.array(list(ros_node.err)[:n])   # (n,3)
        std = np.array(list(ros_node.std)[:n])   # (n,3)

        if n >= 2:
            xmin, xmax = t[0], t[-1] + 0.1
            l_md.set_data(t, m_d)
            l_mda.set_data(t, m_da)
            ax_md.set_xlim(xmin, xmax)
            ax_md.relim(); ax_md.autoscale_view(scalex=False, scaley=True)

            l_ch.set_data(t, c_h)
            ax_ch.set_xlim(xmin, xmax)

            l_eucl.set_data(t, eucl)
            l_tube.set_data(t, srms)
            ax_err.set_xlim(xmin, xmax)
            ax_err.relim(); ax_err.autoscale_view(scalex=False, scaley=True)

            proxy = eucl / np.clip(srms, 1e-9, None)
            l_proxy.set_data(t, proxy)
            l_mda2.set_data(t, m_da)
            ax_ratio.set_xlim(xmin, xmax)
            ax_ratio.relim(); ax_ratio.autoscale_view(scalex=False, scaley=True)

            ratios = np.abs(err) / np.clip(std, 1e-9, None)  # (n,3)
            for i in range(3):
                l_axis[i].set_data(t, ratios[:, i])
            ax_axes.set_xlim(xmin, xmax)
            ax_axes.relim(); ax_axes.autoscale_view(scalex=False, scaley=True)

        # Text summary of the latest sample (the "story")
        e = float(eucl[-1])
        md = float(m_d[-1])
        mda = float(m_da[-1])
        ch = float(c_h[-1])
        sr = float(srms[-1])
        err_last = err[-1]
        std_last = std[-1]
        ratio_last = np.abs(err_last) / np.clip(std_last, 1e-9, None)
        dom = int(np.argmax(ratio_last))
        c_h_from_mda = float(np.exp(-mda / q)) if q > 1e-9 else 0.0

        summary = (
            f"channel : {channel}   q = {q:.1f}   j* = {ros_node.latest_j_star:.0f}\n"
            f"------------------------------------------\n"
            f"||error||     = {e * 1000:8.2f} m·e-3 ({unit})\n"
            f"tube sigma_rms= {sr * 1000:8.2f} m·e-3 ({unit})\n"
            f"ratio e/tube  = {e / max(sr, 1e-9):8.2f}\n"
            f"------------------------------------------\n"
            f"M_D  (raw)    = {md:8.2f}\n"
            f"M_Da (smooth) = {mda:8.2f}\n"
            f"C_H = exp(-M_Da/q) = {c_h_from_mda:6.3f}  (pub {ch:.3f})\n"
            f"------------------------------------------\n"
            f"per-axis |err|/std:\n"
            f"   x = {ratio_last[0]:6.2f}   (err {err_last[0] * 1000:+7.2f}e-3, "
            f"std {std_last[0] * 1000:6.2f}e-3)\n"
            f"   y = {ratio_last[1]:6.2f}   (err {err_last[1] * 1000:+7.2f}e-3, "
            f"std {std_last[1] * 1000:6.2f}e-3)\n"
            f"   z = {ratio_last[2]:6.2f}   (err {err_last[2] * 1000:+7.2f}e-3, "
            f"std {std_last[2] * 1000:6.2f}e-3)\n"
            f"   dominant axis: {axis_names[dom]}\n"
            f"------------------------------------------\n"
            f"reading: large M_D + small ||error|| + tiny\n"
            f"sigma_rms => tube too tight (over-confident\n"
            f"robot), not a genuine operator deviation."
        )
        text_handle.set_text(summary)
        ax_ch.set_title(f'Human confidence C_H  (now {ch:.3f})', fontsize=10)

    _ani = FuncAnimation(  # noqa: F841 - keep reference alive
        fig, update, interval=60, blit=False, cache_frame_data=False)

    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        ros_node.get_logger().info('Shutting down confidence-debug plotter...')
        ros_node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
