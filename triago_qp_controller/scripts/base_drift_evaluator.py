#!/usr/bin/env python3
"""Live plot of simulated base displacement from its desired world pose."""

import math
import threading
import time

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import rclpy
from matplotlib.gridspec import GridSpec
from nav_msgs.msg import Odometry
from rclpy.node import Node


class BaseDriftEvaluator(Node):
    """Collect odometry only; it never publishes a TF or motion command."""

    def __init__(self):
        super().__init__('base_drift_evaluator')
        self.declare_parameter('odom_topic', '/mobile_base_controller/odom')
        self.declare_parameter('window_seconds', 10.0)
        self.declare_parameter('target_x', 0.0)
        self.declare_parameter('target_y', 0.0)
        self.declare_parameter('target_yaw', 0.0)

        self.window_seconds = float(self.get_parameter('window_seconds').value)
        self.target_x = float(self.get_parameter('target_x').value)
        self.target_y = float(self.get_parameter('target_y').value)
        self.target_yaw = float(self.get_parameter('target_yaw').value)
        self.declare_parameter('base_length', 0.54)
        self.declare_parameter('base_width', 0.54)
        self.base_length = float(self.get_parameter('base_length').value)
        self.base_width = float(self.get_parameter('base_width').value)
        self.times = []
        self.x_data = []
        self.y_data = []
        self.yaw_data = []
        self.start_wall_time = None
        self.create_subscription(
            Odometry, str(self.get_parameter('odom_topic').value), self.odom_callback, 10)
        self.get_logger().info('Base drift evaluator active; plotting odometry without publishing TF.')

    @staticmethod
    def _yaw(quaternion):
        siny = 2.0 * (quaternion.w * quaternion.z + quaternion.x * quaternion.y)
        cosy = 1.0 - 2.0 * (quaternion.y * quaternion.y + quaternion.z * quaternion.z)
        return math.atan2(siny, cosy)

    def odom_callback(self, msg):
        now = time.monotonic()
        if self.start_wall_time is None:
            self.start_wall_time = now
        elapsed = now - self.start_wall_time
        x = msg.pose.pose.position.x - self.target_x
        y = msg.pose.pose.position.y - self.target_y
        yaw = self._yaw(msg.pose.pose.orientation)
        yaw_error = math.degrees(math.atan2(
            math.sin(yaw - self.target_yaw), math.cos(yaw - self.target_yaw)))
        self.times.append(elapsed)
        self.x_data.append(x)
        self.y_data.append(y)
        self.yaw_data.append(yaw_error)
        while self.times and elapsed - self.times[0] > self.window_seconds:
            self.times.pop(0)
            self.x_data.pop(0)
            self.y_data.pop(0)
            self.yaw_data.pop(0)


def main(args=None):
    rclpy.init(args=args)
    node = BaseDriftEvaluator()
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    try:
        figure = plt.figure(figsize=(12, 8))
        figure.canvas.manager.set_window_title('Rigorous Base Drift Evaluation (10s Window)')
        grid = GridSpec(3, 2, figure=figure)
        ax_x = figure.add_subplot(grid[0, 0])
        ax_y = figure.add_subplot(grid[1, 0])
        ax_yaw = figure.add_subplot(grid[2, 0])
        ax_xy = figure.add_subplot(grid[:, 1])

        line_x, = ax_x.plot([], [], 'r-', lw=2, label='X Drift [m]')
        line_y, = ax_y.plot([], [], 'g-', lw=2, label='Y Drift [m]')
        line_yaw, = ax_yaw.plot([], [], 'b-', lw=2, label='Yaw Drift [deg]')
        temporal_axes = [ax_x, ax_y, ax_yaw]
        temporal_lines = [line_x, line_y, line_yaw]
        for axis in temporal_axes:
            axis.grid(True, linestyle='--', alpha=0.7)
            axis.legend(loc='upper left')
        ax_yaw.set_xlabel('Time [s]')

        ax_xy.grid(True, linestyle='--', alpha=0.7)
        ax_xy.set_title('SE(2) Phase Portrait')
        ax_xy.set_xlabel('X Drift [m]')
        ax_xy.set_ylabel('Y Drift [m]')
        ax_xy.set_aspect('equal', adjustable='datalim')
        ax_xy.plot(0.0, 0.0, 'ko', markersize=8, label='Desired Base Pose')
        base_rectangle, = ax_xy.plot([], [], 'c-', lw=2, label='TRIAGo Base')
        base_trajectory, = ax_xy.plot([], [], 'c--', lw=1, alpha=0.5)
        ax_xy.legend(loc='upper right')

        def update(_):
            if not node.times:
                return temporal_lines + [base_rectangle, base_trajectory]

            current_time = node.times[-1]
            window_start = max(0.0, current_time - node.window_seconds)
            data_arrays = [node.x_data, node.y_data, node.yaw_data]
            min_half_ranges = [0.01, 0.01, 0.5]
            for index, axis in enumerate(temporal_axes):
                temporal_lines[index].set_data(node.times, data_arrays[index])
                axis.set_xlim(window_start, window_start + node.window_seconds)
                value_min, value_max = min(data_arrays[index]), max(data_arrays[index])
                center = (value_max + value_min) / 2.0
                half_range = max((value_max - value_min) / 2.0, min_half_ranges[index])
                axis.set_ylim(center - half_range, center + half_range)

            base_trajectory.set_data(node.x_data, node.y_data)
            yaw = math.radians(node.yaw_data[-1])
            dx = np.array([
                -node.base_length / 2.0, node.base_length / 2.0,
                node.base_length / 2.0, -node.base_length / 2.0,
                -node.base_length / 2.0,
            ])
            dy = np.array([
                -node.base_width / 2.0, -node.base_width / 2.0,
                node.base_width / 2.0, node.base_width / 2.0,
                -node.base_width / 2.0,
            ])
            base_rectangle.set_data(
                node.x_data[-1] + dx * math.cos(yaw) - dy * math.sin(yaw),
                node.y_data[-1] + dx * math.sin(yaw) + dy * math.cos(yaw))
            ax_xy.relim()
            ax_xy.autoscale_view()
            return temporal_lines + [base_rectangle, base_trajectory]

        # Keep a strong reference until plt.show() returns; otherwise
        # Matplotlib garbage-collects the animation before its first frame.
        drift_animation = animation.FuncAnimation(
            figure, update, interval=100, cache_frame_data=False)
        plt.tight_layout()
        plt.show()
    finally:
        node.destroy_node()
        rclpy.shutdown()
        spin_thread.join(timeout=1.0)


if __name__ == '__main__':
    main()
