#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, Wrench
# Adjust this import based on your specific custom messages if needed
# from triago_qp_msgs.msg import QpTarget, QpState

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import threading
from collections import deque
import numpy as np

class HapticDataCollector(Node):
    """
    ROS 2 Node dedicated to collecting haptic and kinematic data.
    Runs in a background thread to prevent blocking the Matplotlib GUI.
    """
    def __init__(self):
        super().__init__('haptic_live_plotter_node')
        
        # Max data points to store (Sliding window of approx 10-15 seconds)
        self.max_data_points = 500 
        
        # Thread-safe deques for fast append operations
        self.time_data = deque(maxlen=self.max_data_points)
        self.left_wrench_time = deque(maxlen=self.max_data_points)
        self.right_wrench_time = deque(maxlen=self.max_data_points)
        
        self.force_x = deque(maxlen=self.max_data_points)
        self.force_y = deque(maxlen=self.max_data_points)
        self.force_z = deque(maxlen=self.max_data_points)
        
        self.torque_x = deque(maxlen=self.max_data_points)
        self.torque_y = deque(maxlen=self.max_data_points)
        self.torque_z = deque(maxlen=self.max_data_points)

        self.latest_left_wrench_x = deque(maxlen=self.max_data_points)
        self.latest_right_wrench_x = deque(maxlen=self.max_data_points)

        self.start_time = self.get_clock().now().nanoseconds / 1e9

        # ROS 2 Subscribers
        self.sub_qp_wrench_left = self.create_subscription(
            Wrench, "/qp/cbf_haptic_wrench/left", self.left_wrench_cb, 10)  
        

        self.sub_qp_wrench_right = self.create_subscription(
            Wrench, "/qp/cbf_haptic_wrench/right", self.right_wrench_cb, 10)
        
     
        self.sub_force = self.create_subscription(
            Wrench, '/virtuose/force_cmd', self.force_cb, 10)

        self.get_logger().info("Matplotlib Data Collector Initialized.")

    def left_wrench_cb(self, msg):
        current_time = (self.get_clock().now().nanoseconds / 1e9) - self.start_time

        self.left_wrench_time.append(current_time)
        self.latest_left_wrench_x.append(msg.force.x)

    def right_wrench_cb(self, msg: Wrench):
        current_time = (self.get_clock().now().nanoseconds / 1e9) - self.start_time

        self.right_wrench_time.append(current_time)
        self.latest_right_wrench_x.append(msg.force.x)

    def force_cb(self, msg: Wrench):
        current_time = (self.get_clock().now().nanoseconds / 1e9) - self.start_time        
        self.time_data.append(current_time)
        
        # Map-back visualization (reverting the 180 Z-rotation done in C++)
        # This allows visualizing the physical causality in the same reference frame
        self.force_x.append(-msg.force.x)
        self.force_y.append(-msg.force.y)
        self.force_z.append(msg.force.z)
        
        self.torque_x.append(-msg.torque.x)
        self.torque_y.append(-msg.torque.y)
        self.torque_z.append(msg.torque.z)


def update_plot(frame, ros_node, lines, axes):
    """
    Callback function for FuncAnimation.
    Extracts data from the ROS node buffers and updates the Matplotlib lines.
    """
    # Convert deques to lists to avoid mutation during iteration
    t = list(ros_node.time_data)
    
    if len(t) < 2:
        return lines

    # Update WRench Plot (Axis 0)
    lines['wrench_left'].set_data(
        list(ros_node.left_wrench_time),
        list(ros_node.latest_left_wrench_x)
    )

    lines['wrench_right'].set_data(
        list(ros_node.right_wrench_time),
        list(ros_node.latest_right_wrench_x)
    )

    # Update Force Plot (Axis 1)
    lines['f_x'].set_data(t, list(ros_node.force_x))
    lines['f_y'].set_data(t, list(ros_node.force_y))
    lines['f_z'].set_data(t, list(ros_node.force_z))

    # Update Torque Plot (Axis 2)
    lines['t_x'].set_data(t, list(ros_node.torque_x))
    lines['t_y'].set_data(t, list(ros_node.torque_y))
    lines['t_z'].set_data(t, list(ros_node.torque_z))

    # Dynamic Axes Scaling (Sliding Window Effect)
    x_min, x_max = t[0], t[-1]
    # Add a small padding to max X to prevent lines clipping at the edge
    padding = (x_max - x_min) * 0.05 if x_max > x_min else 1.0
    
    for ax in axes:
        ax.set_xlim(x_min, x_max + padding)
        # Dynamically scale the Y axis based on the visible data to maintain focus
        ax.relim()
        ax.autoscale_view(scalex=False, scaley=True)

    # Return the iterable of Line2D objects to update
    return list(lines.values())


def ros_spin_thread(node):
    """
    Dedicated thread to keep ROS 2 callbacks alive.
    """
    rclpy.spin(node)


def main():
    rclpy.init()
    ros_node = HapticDataCollector()

    # 1. Start ROS 2 spinning in a background thread
    spin_thread = threading.Thread(target=ros_spin_thread, args=(ros_node,), daemon=True)
    spin_thread.start()

    # 2. Setup Matplotlib Figure and Axes
    # Use 'constrained_layout' for better spacing between subplots
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), constrained_layout=True)
    fig.canvas.manager.set_window_title("Shared Autonomy - Live Plotter (Matplotlib)")

    # Plot 1: Kinematic Discrepancy
    axes[0].set_title("QP Lagrange Multiplier resulting Wrench")
    axes[0].set_ylabel("Velocity Error (m/s)")
    axes[0].grid(True, linestyle='--', alpha=0.6)
    axes[0].axhline(0, color='black', linestyle='--', linewidth=1) # Zero-line reference
    line_wrench_left, = axes[0].plot([], [], color='orange', label='Wrench Left', linewidth=2)
    line_wrench_right, = axes[0].plot([], [], color='blue', label='Wrench Right', linewidth=2)
    axes[0].legend(loc='upper right')

    # Plot 2: Forces
    axes[1].set_title("Haptic Force (Mapped to TIAGo Frame)")
    axes[1].set_ylabel("Force (N)")
    axes[1].grid(True, linestyle='--', alpha=0.6)
    line_fx, = axes[1].plot([], [], color='red', label='Fx')
    line_fy, = axes[1].plot([], [], color='green', label='Fy')
    line_fz, = axes[1].plot([], [], color='blue', label='Fz')
    axes[1].legend(loc='upper right')

    # Plot 3: Torques
    axes[2].set_title("Haptic Torque (Mapped to TIAGo Frame)")
    axes[2].set_ylabel("Torque (Nm)")
    axes[2].set_xlabel("Time (s)")
    axes[2].grid(True, linestyle='--', alpha=0.6)
    line_tx, = axes[2].plot([], [], color='red', label='Tx', linestyle='-.')
    line_ty, = axes[2].plot([], [], color='green', label='Ty', linestyle='-.')
    line_tz, = axes[2].plot([], [], color='blue', label='Tz', linestyle='-.')
    axes[2].legend(loc='upper right')

    # Dictionary packing of Line2D objects to pass to the animation function
    lines_dict = {
        'wrench_left': line_wrench_left, 'wrench_right': line_wrench_right,
        'f_x': line_fx, 'f_y': line_fy, 'f_z': line_fz,
        't_x': line_tx, 't_y': line_ty, 't_z': line_tz
    }

    # 3. Initialize FuncAnimation
    # interval=50 implies ~20 FPS. Lowering it further might choke Matplotlib.
    # blit=False is safer for axes that dynamically change limits (sliding window).
    ani = FuncAnimation(
        fig, 
        update_plot, 
        fargs=(ros_node, lines_dict, axes),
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