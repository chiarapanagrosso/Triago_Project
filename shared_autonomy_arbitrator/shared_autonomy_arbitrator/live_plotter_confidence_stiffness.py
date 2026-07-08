#!/usr/bin/env python3

"""
live_plotter_confidence_stiffness.py

Diagnostic plotter that visualises the MAPPING from the currently evaluated
robot confidence C_R to the guidance stiffness actually delivered to the
Haption, for the linear and angular channels.

For each channel it scatters (C_R, delivered stiffness) as the robot moves
through the trajectory:
  * X axis: robot confidence C_R = -log(trace(Sigma))  (/arbitrator/C_R_lin, _ang)
  * Y axis: the per-axis covariance stiffness SCALE in [0,1] published on
    /arbitrator/guidance_stiffness_scale_lin, _ang (mean of the 3 axes), which
    the trajectory_guidance strategy multiplies by its configured max stiffness.
    Pass --linear-stiffness / --angular-stiffness to show the delivered value in
    physical units (N/m, Nm/rad) instead of the [0,1] scale.

A faded trail shows recent operating points and a large marker shows the
current one, so you can read off "at this confidence, this much stiffness is
delivered" and confirm the minimum-stiffness floor (points never drop below
stiffness_scale_min * K_max).

Usage:
  python3 live_plotter_confidence_stiffness.py
  python3 live_plotter_confidence_stiffness.py --linear-stiffness 60 --angular-stiffness 0.3
"""
from __future__ import annotations

import argparse
import threading
from collections import deque

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Vector3
from std_msgs.msg import Float64


class ConfidenceStiffnessCollector(Node):
    """Subscribes to the confidence and delivered-stiffness-scale topics and
    stores paired (C_R, stiffness) samples for the animation loop."""

    def __init__(self, max_points: int):
        super().__init__('confidence_stiffness_plotter_node')
        self.max_points = max_points

        # Latest scalar values
        self.c_r_lin = 0.0
        self.c_r_ang = 0.0
        self.stiff_lin = 1.0   # mean per-axis linear stiffness scale [0,1]
        self.stiff_ang = 0.0   # mean per-axis angular stiffness scale [0,1]

        # Paired (C_R, stiffness) history, appended each animation frame.
        self.hist_lin = deque(maxlen=max_points)  # (c_r, stiffness)
        self.hist_ang = deque(maxlen=max_points)

        self.create_subscription(Float64, '/arbitrator/C_R_lin', self._cr_lin_cb, 10)
        self.create_subscription(Float64, '/arbitrator/C_R_ang', self._cr_ang_cb, 10)
        self.create_subscription(
            Vector3, '/arbitrator/guidance_stiffness_scale_lin', self._stiff_lin_cb, 10)
        self.create_subscription(
            Vector3, '/arbitrator/guidance_stiffness_scale_ang', self._stiff_ang_cb, 10)

        self.get_logger().info('Confidence->stiffness mapping collector initialized.')

    def _cr_lin_cb(self, msg: Float64):
        self.c_r_lin = msg.data

    def _cr_ang_cb(self, msg: Float64):
        self.c_r_ang = msg.data

    def _stiff_lin_cb(self, msg: Vector3):
        self.stiff_lin = (msg.x + msg.y + msg.z) / 3.0

    def _stiff_ang_cb(self, msg: Vector3):
        self.stiff_ang = (msg.x + msg.y + msg.z) / 3.0

    def sample(self):
        """Append the current paired operating points (called each frame)."""
        self.hist_lin.append((self.c_r_lin, self.stiff_lin))
        self.hist_ang.append((self.c_r_ang, self.stiff_ang))


def _setup_axis(ax, title, y_label, y_max):
    ax.set_title(title, fontsize=10)
    ax.set_xlabel('Robot confidence  C_R = -log(trace(Sigma))')
    ax.set_ylabel(y_label)
    ax.set_ylim(0.0, y_max * 1.05)
    ax.grid(True, linestyle='--', alpha=0.5)


def main():
    parser = argparse.ArgumentParser(
        description='Live confidence -> delivered-stiffness mapping plotter.')
    parser.add_argument('--linear-stiffness', type=float, default=1.0,
                        help='Max linear stiffness [N/m] to convert the scale to physical '
                             'units (default 1.0 = show the [0,1] scale).')
    parser.add_argument('--angular-stiffness', type=float, default=1.0,
                        help='Max angular stiffness [Nm/rad] to convert the scale (default '
                             '1.0 = show the [0,1] scale).')
    parser.add_argument('--max-points', type=int, default=600,
                        help='Number of recent samples kept in the trail.')
    args = parser.parse_args()

    k_lin = args.linear_stiffness
    k_ang = args.angular_stiffness
    unit_lin = 'N/m' if k_lin != 1.0 else 'scale [0,1]'
    unit_ang = 'Nm/rad' if k_ang != 1.0 else 'scale [0,1]'

    rclpy.init()
    ros_node = ConfidenceStiffnessCollector(max_points=args.max_points)
    spin_thread = threading.Thread(target=rclpy.spin, args=(ros_node,), daemon=True)
    spin_thread.start()

    fig, (ax_lin, ax_ang) = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    fig.canvas.manager.set_window_title('Shared Autonomy - Confidence -> Delivered Stiffness')

    _setup_axis(ax_lin, 'Linear channel', f'Delivered linear stiffness ({unit_lin})',
                max(k_lin, 1.0))
    _setup_axis(ax_ang, 'Angular channel', f'Delivered angular stiffness ({unit_ang})',
                max(k_ang, 1.0))

    # Faded trail (recent points) + current operating point.
    trail_lin = ax_lin.scatter([], [], s=12, c=[], cmap='viridis', vmin=0.0, vmax=1.0, alpha=0.6)
    trail_ang = ax_ang.scatter([], [], s=12, c=[], cmap='viridis', vmin=0.0, vmax=1.0, alpha=0.6)
    cur_lin, = ax_lin.plot([], [], 'o', ms=14, mfc='red', mec='k', mew=1.5, label='current')
    cur_ang, = ax_ang.plot([], [], 'o', ms=14, mfc='red', mec='k', mew=1.5, label='current')
    ax_lin.legend(loc='lower right', fontsize=8)
    ax_ang.legend(loc='lower right', fontsize=8)

    def _update_channel(ax, trail, cur, hist, k):
        if not hist:
            return
        arr = np.array(hist, dtype=float)          # (M, 2): [C_R, scale]
        cr = arr[:, 0]
        y = arr[:, 1] * k
        # trail coloured by recency (0 = oldest, 1 = newest)
        recency = np.linspace(0.0, 1.0, len(cr))
        trail.set_offsets(np.column_stack([cr, y]))
        trail.set_array(recency)
        cur.set_data([cr[-1]], [y[-1]])
        # autoscale X to the observed confidence range with a little padding
        x_min, x_max = float(np.min(cr)), float(np.max(cr))
        pad = (x_max - x_min) * 0.1 if x_max > x_min else 1.0
        ax.set_xlim(x_min - pad, x_max + pad)
        ax.set_title(f'{ax.get_title().split("  [")[0]}  '
                     f'[C_R={cr[-1]:.2f} -> stiffness={y[-1]:.3f}]', fontsize=10)

    def update(_frame):
        ros_node.sample()
        _update_channel(ax_lin, trail_lin, cur_lin, list(ros_node.hist_lin), k_lin)
        _update_channel(ax_ang, trail_ang, cur_ang, list(ros_node.hist_ang), k_ang)

    ani = FuncAnimation(  # noqa: F841 - keep a reference alive
        fig, update, interval=50, blit=False, cache_frame_data=False)

    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        ros_node.get_logger().info('Shutting down confidence->stiffness plotter...')
        ros_node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
