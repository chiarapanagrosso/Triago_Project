#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, Wrench
from triago_qp_msgs.msg import QpTarget, QpState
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
        self.vel_error_x = deque(maxlen=self.max_data_points)
        
        self.force_x = deque(maxlen=self.max_data_points)
        self.force_y = deque(maxlen=self.max_data_points)
        self.force_z = deque(maxlen=self.max_data_points)
        
        self.torque_x = deque(maxlen=self.max_data_points)
        self.torque_y = deque(maxlen=self.max_data_points)
        self.torque_z = deque(maxlen=self.max_data_points)

        self.start_time = self.get_clock().now().nanoseconds / 1e9

        # Async state variables
        self.latest_human_x = 0.0
        self.latest_qp_x = 0.0

        # ROS 2 Subscribers
        self.sub_human_right = self.create_subscription(
            QpTarget,  "/qp/target_state/right", self.human_cb, 10)
            
        self.sub_qp = self.create_subscription(
            QpState,  "/qp_debug/ee_real", self.qp_cb, 10)
            
        self.sub_force = self.create_subscription(
            Wrench, '/virtuose/force_cmd', self.force_cb, 10)

        self.get_logger().info("Matplotlib Data Collector Initialized.")

    def human_cb(self, msg: QpTarget):
        self.latest_human_x = msg.twist.linear.x

    def qp_cb(self, msg: QpState):
        self.latest_qp_x = msg.ee_twist_right.linear.x

    def force_cb(self, msg: Wrench):
        current_time = (self.get_clock().now().nanoseconds / 1e9) - self.start_time
        
        # Compute kinematic discrepancy (TIAGo Frame)
        current_error_x = self.latest_qp_x - self.latest_human_x
        
        self.time_data.append(current_time)
        self.vel_error_x.append(current_error_x)
        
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

    # Update Error Plot (Axis 0)
    lines['err_x'].set_data(t, list(ros_node.vel_error_x))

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
    axes[0].set_title("Kinematic Discrepancy Error (TIAGo X Axis)")
    axes[0].set_ylabel("Velocity Error (m/s)")
    axes[0].grid(True, linestyle='--', alpha=0.6)
    axes[0].axhline(0, color='black', linestyle='--', linewidth=1) # Zero-line reference
    line_err, = axes[0].plot([], [], color='orange', label='Error (QP - Human)', linewidth=2)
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
        'err_x': line_err,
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