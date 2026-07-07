#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import threading
from collections import deque
import numpy as np


class ArbitrationDataCollector(Node):
    """
    ROS 2 Node dedicated to collecting orientation (angular) arbitration data.
    Runs in a background thread to prevent blocking the Matplotlib GUI.
    """
    def __init__(self):
        super().__init__('arbitration_orientation_live_plotter_node')

        # Max data points to store (Sliding window of approx 10-15 seconds)
        self.max_data_points = 500

        # Thread-safe deques for fast append operations
        self.time_data = deque(maxlen=self.max_data_points)
        self.c_r_ang = deque(maxlen=self.max_data_points)
        self.c_h_ang = deque(maxlen=self.max_data_points)

        # Latest alpha value for the moving-bar display (not windowed)
        self.latest_alpha_ang = 0.0

        self.start_time = self.get_clock().now().nanoseconds / 1e9

        # ROS 2 Subscribers
        self.sub_c_r_ang = self.create_subscription(
            Float64, "/arbitrator/C_R_ang", self.c_r_ang_cb, 10)

        self.sub_c_h_ang = self.create_subscription(
            Float64, "/arbitrator/C_H_ang", self.c_h_ang_cb, 10)

        self.sub_alpha_ang = self.create_subscription(
            Float64, "/arbitrator/alpha_ang", self.alpha_ang_cb, 10)

        self.get_logger().info("Matplotlib Orientation Arbitration Collector Initialized.")

    def c_r_ang_cb(self, msg: Float64):
        current_time = (self.get_clock().now().nanoseconds / 1e9) - self.start_time
        self.time_data.append(current_time)
        self.c_r_ang.append(msg.data)

    def c_h_ang_cb(self, msg: Float64):
        self.c_h_ang.append(msg.data)

    def alpha_ang_cb(self, msg: Float64):
        self.latest_alpha_ang = msg.data


def _alpha_to_color(alpha: float):
    """Interpolate bar color from blue (alpha=0, full human) to orange/red
    (alpha=1, full robot autonomy)."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    blue = np.array([0.10, 0.35, 0.95])
    red = np.array([0.95, 0.30, 0.10])
    color = (1.0 - alpha) * blue + alpha * red
    return tuple(color)


def update_plot(frame, ros_node, lines, bar_ax, state):
    """
    Callback function for FuncAnimation.
    Extracts data from the ROS node buffers and updates the Matplotlib lines
    and the alpha moving-bar plot.
    """
    # Convert deques to lists to avoid mutation during iteration
    t = list(ros_node.time_data)

    if len(t) < 2:
        return list(lines.values())

    # Update Confidence Plot (top axis)
    lines['c_r_ang'].set_data(t, list(ros_node.c_r_ang))

    c_h = list(ros_node.c_h_ang)
    # c_h may be one shorter/longer than t depending on message arrival order;
    # align defensively by trimming to the shortest common length.
    n = min(len(t), len(c_h))
    lines['c_h_ang'].set_data(t[:n], c_h[:n])

    # Dynamic Axes Scaling (Sliding Window Effect) for the top axis only.
    x_min, x_max = t[0], t[-1]
    padding = (x_max - x_min) * 0.05 if x_max > x_min else 1.0
    lines['axis'].set_xlim(x_min, x_max + padding)
    lines['axis'].relim()
    lines['axis'].autoscale_view(scalex=False, scaley=True)

    # Update the alpha moving-bar plot: recreate the bar each frame so its
    # height and color can both change (BarContainer patches don't expose a
    # simple set_data()).
    bar_ax.cla()
    bar_ax.set_ylim(0.0, 1.0)
    bar_ax.set_xlim(-1.0, 1.0)
    bar_ax.set_xticks([])
    bar_ax.set_title("Authority Allocation (alpha_ang)")
    bar_ax.axhline(0.0, color='blue', linestyle='--', linewidth=1)
    bar_ax.axhline(0.5, color='gray', linestyle=':', linewidth=1)
    bar_ax.axhline(1.0, color='red', linestyle='--', linewidth=1)
    bar_ax.text(-1.15, 0.0, "HUMAN", va='center', ha='right', fontsize=9, color='blue')
    bar_ax.text(-1.15, 1.0, "ROBOT", va='center', ha='right', fontsize=9, color='red')

    alpha_val = float(np.clip(ros_node.latest_alpha_ang, 0.0, 1.0))
    bar_ax.bar([0.0], [alpha_val], width=0.6, color=_alpha_to_color(alpha_val))
    bar_ax.text(0.0, alpha_val + 0.03, f"{alpha_val:.2f}", ha='center', fontsize=10)

    return list(lines.values())


def ros_spin_thread(node):
    """
    Dedicated thread to keep ROS 2 callbacks alive.
    """
    rclpy.spin(node)


def main():
    rclpy.init()
    ros_node = ArbitrationDataCollector()

    # 1. Start ROS 2 spinning in a background thread
    spin_thread = threading.Thread(target=ros_spin_thread, args=(ros_node,), daemon=True)
    spin_thread.start()

    # 2. Setup Matplotlib Figure and Axes
    fig, axes = plt.subplots(2, 1, figsize=(8, 8), constrained_layout=True)
    fig.canvas.manager.set_window_title("Shared Autonomy - Orientation Arbitration")

    # Plot 1: Confidences
    axes[0].set_title("Orientation Arbitration Confidence")
    axes[0].set_ylabel("Confidence")
    axes[0].set_xlabel("Time (s)")
    axes[0].grid(True, linestyle='--', alpha=0.6)
    line_c_r, = axes[0].plot([], [], color='red', label='C_R (robot)', linewidth=2)
    line_c_h, = axes[0].plot([], [], color='blue', label='C_H (human)', linewidth=2)
    axes[0].legend(loc='upper right')

    # Plot 2: Moving bar for alpha_ang
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_xlim(-1.0, 1.0)
    axes[1].set_xticks([])
    axes[1].set_title("Authority Allocation (alpha_ang)")

    lines_dict = {
        'c_r_ang': line_c_r,
        'c_h_ang': line_c_h,
        'axis': axes[0],
    }
    state = {}

    # 3. Initialize FuncAnimation
    ani = FuncAnimation(
        fig,
        update_plot,
        fargs=(ros_node, lines_dict, axes[1], state),
        interval=50,
        blit=False,
        cache_frame_data=False
    )

    # 4. Blocking call to show the GUI
    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        # Clean shutdown sequence
        ros_node.get_logger().info("Shutting down plotter...")
        ros_node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
