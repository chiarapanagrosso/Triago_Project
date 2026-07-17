#!/usr/bin/env python3

"""
live_plotter_confidence_stiffness.py

Diagnostic plotter that visualises the FUNCTIONAL MAP from trajectory phase
to the guidance stiffness actually delivered to the Haption, per axis, for
the linear and angular channels.

For each channel it plots, for each of the 3 axes (x, y, z) separately, the
delivered stiffness as a function of the trajectory phase:
  * X axis: trajectory phase index j* (/arbitrator/j_star) - the shared
    trajectory-table index used by all phase_method implementations in
    arbitrator_node.py (see _compute_phase_index there). This plotter does
    not load the ProDMP model (unlike live_plotter_shared_autonomy.py), so
    unlike that plotter's normalised "progress j*/N" it shows the raw index
    j* directly; it is still monotonically related to progress along the
    trajectory table and is labelled accordingly. See "Design note" below.
  * Y axis: the per-axis covariance stiffness SCALE in [0,1] published on
    /arbitrator/guidance_stiffness_scale_lin, _ang, plotted as three separate
    series (one per axis) instead of an average. Set the linear_stiffness /
    angular_stiffness parameters to show the delivered value in physical
    units (N/m, Nm/rad) instead of the [0,1] scale.

Design note (phase ordering for the line plot): most phase_method
implementations are monotone by construction, but 'goal_distance' and
'arc_length' with phase_forward_only=false can retreat when the operator
moves backward, so a naive time-ordered line would visually double back on
itself. To keep the plot reading as an actual function stiffness(phase)
rather than a tangled scatter, each frame we sort the buffered history by
phase j* before drawing the line for each axis. This means the drawn shape
always reflects "what stiffness is delivered at phase j*" regardless of the
order samples were collected in, at the cost of the line not literally
showing "what just happened in time" during a retreat (the small circular
markers, which use the latest live sample in time order, still show that).
If you need a strictly time-ordered trail instead, drop the argsort below.

A small marker per axis shows the current (most recent, time-ordered)
operating point, so you can still read off "at this phase, this much
stiffness is delivered right now" and confirm the minimum-stiffness floor
(points never drop below stiffness_scale_min * K_max).

Node vs. script (see Task 1 design note): this file is registered as a
console_scripts entry point in setup.py (live_plotter_confidence_stiffness)
and is configured via DECLARED ROS 2 PARAMETERS (linear_stiffness,
angular_stiffness, max_points) rather than argparse CLI flags, mirroring the
declare_parameter/get_parameter convention established by arbitrator_node.py
(_declare_and_read_parameters). This is what makes it a proper ROS 2 node:
its configuration can be supplied via a launch file's parameters=[...] list
(see launch/live_plotter_confidence_stiffness.launch.py) or overridden ad hoc
with `ros2 run shared_autonomy_arbitrator live_plotter_confidence_stiffness
--ros-args -p max_points:=800`, exactly like any other node in this package -
neither of which was possible with the previous argparse-based flags. There
is deliberately NO scripts/ copy of this file any more (the old
scripts/live_plotter_confidence_stiffness.py duplicate was removed as part of
this conversion) - see the Task 1 write-up in the PR/commit description for
the full reasoning; in short, once configuration lives in declared ROS
parameters, a standalone argparse-driven copy can only ever be a stale
shadow of this node (it cannot express "launch-file parameters" or
"ros2 param" at all), so keeping it in sync would just be duplicated
maintenance for a strictly worse capability set than `ros2 run` already
provides.

Usage:
  ros2 run shared_autonomy_arbitrator live_plotter_confidence_stiffness
  ros2 run shared_autonomy_arbitrator live_plotter_confidence_stiffness \\
      --ros-args -p linear_stiffness:=60.0 -p angular_stiffness:=0.3
  ros2 launch shared_autonomy_arbitrator live_plotter_confidence_stiffness.launch.py
"""
from __future__ import annotations

import threading
from collections import deque

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Vector3
from std_msgs.msg import Float64

# Consistent per-axis colours shared by both channels so "x/y/z" always maps
# to the same colour regardless of which subplot you're looking at.
_AXIS_NAMES = ('x', 'y', 'z')
_AXIS_COLORS = ('tab:red', 'tab:green', 'tab:blue')


class PhaseStiffnessCollector(Node):
    """Subscribes to the trajectory phase and delivered-stiffness-scale
    topics and stores per-axis (j*, stiffness_x, stiffness_y, stiffness_z)
    samples for the animation loop.

    Configuration (linear_stiffness / angular_stiffness / max_points) is read
    from declared ROS 2 parameters, following the exact
    declare_parameter/get_parameter pattern used by arbitrator_node.py's
    _declare_and_read_parameters, rather than argparse CLI flags - see the
    module docstring "Node vs. script" note for why this matters.
    """

    def __init__(self):
        super().__init__('phase_stiffness_plotter_node')

        self._declare_and_read_parameters()

        # Latest scalar/vector values
        self.j_star = 0.0
        self.stiff_lin = np.array([1.0, 1.0, 1.0])  # per-axis linear stiffness scale [0,1]
        self.stiff_ang = np.array([0.0, 0.0, 0.0])  # per-axis angular stiffness scale [0,1]

        # (j_star, stiff_x, stiff_y, stiff_z) history, appended each frame.
        self.hist_lin = deque(maxlen=self.max_points)
        self.hist_ang = deque(maxlen=self.max_points)

        self.create_subscription(Float64, '/arbitrator/j_star', self._j_star_cb, 10)
        self.create_subscription(
            Vector3, '/arbitrator/guidance_stiffness_scale_lin', self._stiff_lin_cb, 10)
        self.create_subscription(
            Vector3, '/arbitrator/guidance_stiffness_scale_ang', self._stiff_ang_cb, 10)

        self.get_logger().info(
            f"Phase->per-axis-stiffness mapping collector initialized. "
            f"linear_stiffness={self.linear_stiffness}, "
            f"angular_stiffness={self.angular_stiffness}, max_points={self.max_points}")

    # ------------------------------------------------------------------
    # Parameter loading
    # ------------------------------------------------------------------
    def _declare_and_read_parameters(self):
        """Declare and read all ROS 2 parameters for this node.

        Mirrors arbitrator_node.py's _declare_and_read_parameters style:
        declare with sensible standalone defaults, then read via
        get_parameter(...).get_parameter_value(). This is what lets these
        values be set from a launch file's parameters=[...] (see
        launch/live_plotter_confidence_stiffness.launch.py) or via
        `ros2 param set`/`--ros-args -p`, unlike the previous argparse flags.
        """
        # Max linear stiffness [N/m] to convert the [0,1] scale into
        # physical units. Default 1.0 = show the raw [0,1] scale.
        self.declare_parameter('linear_stiffness', 1.0)
        # Max angular stiffness [Nm/rad] to convert the [0,1] scale.
        # Default 1.0 = show the raw [0,1] scale.
        self.declare_parameter('angular_stiffness', 1.0)
        # Number of recent samples kept in the trail (sliding window).
        self.declare_parameter('max_points', 600)

        gp = self.get_parameter
        self.linear_stiffness = gp('linear_stiffness').get_parameter_value().double_value
        self.angular_stiffness = gp('angular_stiffness').get_parameter_value().double_value
        self.max_points = int(gp('max_points').get_parameter_value().integer_value)

    def _j_star_cb(self, msg: Float64):
        self.j_star = msg.data

    def _stiff_lin_cb(self, msg: Vector3):
        self.stiff_lin = np.array([msg.x, msg.y, msg.z])

    def _stiff_ang_cb(self, msg: Vector3):
        self.stiff_ang = np.array([msg.x, msg.y, msg.z])

    def sample(self):
        """Append the current per-axis operating points (called each frame)."""
        self.hist_lin.append((self.j_star, *self.stiff_lin))
        self.hist_ang.append((self.j_star, *self.stiff_ang))


def _setup_axis(ax, title, y_label, y_max):
    ax.set_title(title, fontsize=10)
    ax.set_xlabel('Trajectory phase index  j*  (/arbitrator/j_star)')
    ax.set_ylabel(y_label)
    ax.set_ylim(0.0, y_max * 1.05)
    ax.grid(True, linestyle='--', alpha=0.5)


def main(args=None):
    rclpy.init(args=args)
    ros_node = PhaseStiffnessCollector()

    k_lin = ros_node.linear_stiffness
    k_ang = ros_node.angular_stiffness
    unit_lin = 'N/m' if k_lin != 1.0 else 'scale [0,1]'
    unit_ang = 'Nm/rad' if k_ang != 1.0 else 'scale [0,1]'

    spin_thread = threading.Thread(target=rclpy.spin, args=(ros_node,), daemon=True)
    spin_thread.start()

    fig, (ax_lin, ax_ang) = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    fig.canvas.manager.set_window_title(
        'Shared Autonomy - Delivered Stiffness per Axis vs Phase')

    _setup_axis(ax_lin, 'Linear channel', f'Delivered linear stiffness ({unit_lin})',
                max(k_lin, 1.0))
    _setup_axis(ax_ang, 'Angular channel', f'Delivered angular stiffness ({unit_ang})',
                max(k_ang, 1.0))

    # One line + one "current point" marker per axis, per channel.
    lines_lin, cur_lin = [], []
    lines_ang, cur_ang = [], []
    for name, color in zip(_AXIS_NAMES, _AXIS_COLORS):
        line, = ax_lin.plot([], [], '-', color=color, linewidth=1.5, marker='o',
                            markersize=3, alpha=0.85, label=f'{name}-axis')
        lines_lin.append(line)
        pt, = ax_lin.plot([], [], 'o', ms=12, mfc=color, mec='k', mew=1.2)
        cur_lin.append(pt)

        line, = ax_ang.plot([], [], '-', color=color, linewidth=1.5, marker='o',
                            markersize=3, alpha=0.85, label=f'{name}-axis')
        lines_ang.append(line)
        pt, = ax_ang.plot([], [], 'o', ms=12, mfc=color, mec='k', mew=1.2)
        cur_ang.append(pt)
    ax_lin.legend(loc='lower right', fontsize=8)
    ax_ang.legend(loc='lower right', fontsize=8)

    def _update_channel(ax, lines, cur_markers, hist, k):
        if not hist:
            return
        arr = np.array(hist, dtype=float)  # (M, 4): [j_star, x, y, z]
        # Sort by phase so the line reads as an actual function stiffness(j*)
        # rather than a tangled scatter when the phase retreats (see the
        # "Design note" in the module docstring).
        order = np.argsort(arr[:, 0], kind='stable')
        j_sorted = arr[order, 0]
        for i in range(3):
            y_sorted = arr[order, i + 1] * k
            lines[i].set_data(j_sorted, y_sorted)
            # "Current" marker uses the latest sample in TIME order (last row
            # of the unsorted array), not the sorted array, so it always
            # reflects what is being delivered right now.
            cur_markers[i].set_data([arr[-1, 0]], [arr[-1, i + 1] * k])
        # autoscale X to the observed phase range with a little padding
        x_min, x_max = float(j_sorted.min()), float(j_sorted.max())
        pad = (x_max - x_min) * 0.05 if x_max > x_min else 1.0
        ax.set_xlim(x_min - pad, x_max + pad)
        cur_vals = ', '.join(f'{n}={arr[-1, i + 1] * k:.3f}' for i, n in enumerate(_AXIS_NAMES))
        ax.set_title(f'{ax.get_title().split("  [")[0]}  [j*={arr[-1, 0]:.1f} -> {cur_vals}]',
                     fontsize=10)

    def update(_frame):
        ros_node.sample()
        _update_channel(ax_lin, lines_lin, cur_lin, list(ros_node.hist_lin), k_lin)
        _update_channel(ax_ang, lines_ang, cur_ang, list(ros_node.hist_ang), k_ang)

    ani = FuncAnimation(  # noqa: F841 - keep a reference alive
        fig, update, interval=50, blit=False, cache_frame_data=False)

    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        ros_node.get_logger().info('Shutting down phase->stiffness plotter...')
        ros_node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
