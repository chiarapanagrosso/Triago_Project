#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import matplotlib.animation as animation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial.transform import Rotation as R
import threading

class VirtmechGuiNode(Node):
    def __init__(self):
        super().__init__('virtmech_gui')

        # ==========================================
        # 1. FEED WORKSPACE LIMITS HERE (in meters)
        # ==========================================
        self.ws_min = np.array([0.118, -0.561, -0.352]) # Min X, Y, Z
        self.ws_max = np.array([0.727,  0.490,  0.424]) # Max X, Y, Z
        
        # Start the target in the center of the workspace
        self.center = (self.ws_max + self.ws_min) / 2.0
        
        # State: [X, Y, Z, Roll, Pitch, Yaw]
        self.target_state = [self.center[0], self.center[1], self.center[2], 0.0, 0.0, 0.0]
        self.current_pose = None

        self.pub = self.create_publisher(Pose, 'virtuose/pose_cmd', 10)
        self.sub = self.create_subscription(Pose, 'virtuose/pose', self.pose_cb, 10)

    def pose_cb(self, msg):
        self.current_pose = msg

    def publish_target(self):
        # Clamp translation commands to the workspace limits
        self.target_state[0] = np.clip(self.target_state[0], self.ws_min[0], self.ws_max[0])
        self.target_state[1] = np.clip(self.target_state[1], self.ws_min[1], self.ws_max[1])
        self.target_state[2] = np.clip(self.target_state[2], self.ws_min[2], self.ws_max[2])

        msg = Pose()
        msg.position.x = self.target_state[0]
        msg.position.y = self.target_state[1]
        msg.position.z = self.target_state[2]

        # Convert RPY to Quaternion
        rot = R.from_euler('xyz', self.target_state[3:6], degrees=False)
        q = rot.as_quat()
        msg.orientation.x = q[0]
        msg.orientation.y = q[1]
        msg.orientation.z = q[2]
        msg.orientation.w = q[3]

        self.pub.publish(msg)

# ==========================================
# Visualization & GUI Setup
# ==========================================
def draw_bounding_box(ax, min_b, max_b):
    v = np.array([[min_b[0], min_b[1], min_b[2]], [max_b[0], min_b[1], min_b[2]],
                  [max_b[0], max_b[1], min_b[2]], [min_b[0], max_b[1], min_b[2]],
                  [min_b[0], min_b[1], max_b[2]], [max_b[0], min_b[1], max_b[2]],
                  [max_b[0], max_b[1], max_b[2]], [min_b[0], max_b[1], max_b[2]]])
    
    # The fix is in this array (changed 6 to v[6])
    faces = [[v[0],v[1],v[2],v[3]], [v[4],v[5],v[6],v[7]], 
             [v[0],v[1],v[5],v[4]], [v[2],v[3],v[7],v[6]], 
             [v[1],v[2],v[6],v[5]], [v[4],v[7],v[3],v[0]]]
    
    box = Poly3DCollection(faces, alpha=0.1, facecolors='cyan', edgecolors='blue')
    ax.add_collection3d(box)

def update_plot(frame, node, target_dot, actual_dot, ori_lines):
    # Update Target Position (Red Dot)
    tx, ty, tz = node.target_state[0:3]
    target_dot.set_data([tx], [ty])
    target_dot.set_3d_properties([tz])

    # Update Actual Position (Blue Dot)
    if node.current_pose:
        px = node.current_pose.position.x
        py = node.current_pose.position.y
        pz = node.current_pose.position.z
        actual_dot.set_data([px], [py])
        actual_dot.set_3d_properties([pz])

    # Update Orientation Triad based on TARGET
    rot_mat = R.from_euler('xyz', node.target_state[3:6], degrees=False).as_matrix()
    axis_length = 0.5
    for i in range(3):
        ori_lines[i].set_data([0, rot_mat[0, i] * axis_length], [0, rot_mat[1, i] * axis_length])
        ori_lines[i].set_3d_properties([0, rot_mat[2, i] * axis_length])

    # Publish the target every frame (approx 20Hz)
    node.publish_target()
    
    return target_dot, actual_dot, *ori_lines

def main(args=None):
    rclpy.init(args=args)
    node = VirtmechGuiNode()

    # Spin ROS 2 in background
    ros_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    ros_thread.start()

    # --- Setup Figure Layout ---
    fig = plt.figure(figsize=(14, 7))
    fig.canvas.manager.set_window_title('VIRTMECH Command GUI')
    
    # 3D Translation Plot
    ax_trans = fig.add_axes([0.4, 0.1, 0.3, 0.8], projection='3d')
    ax_trans.set_title('Workspace Tracking')
    ax_trans.set_xlabel('X')
    ax_trans.set_ylabel('Y')
    ax_trans.set_zlabel('Z')
    draw_bounding_box(ax_trans, node.ws_min, node.ws_max)
    
    # Force proportional axes
    max_range = np.max(node.ws_max - node.ws_min) / 2.0
    ax_trans.set_xlim(node.center[0] - max_range, node.center[0] + max_range)
    ax_trans.set_ylim(node.center[1] - max_range, node.center[1] + max_range)
    ax_trans.set_zlim(node.center[2] - max_range, node.center[2] + max_range)

    target_dot, = ax_trans.plot([], [], [], 'ro', markersize=8, label='Target Cmd')
    actual_dot, = ax_trans.plot([], [], [], 'bo', markersize=6, alpha=0.6, label='Actual Handle')
    ax_trans.legend()

    # 3D Orientation Plot
    ax_ori = fig.add_axes([0.7, 0.1, 0.3, 0.8], projection='3d')
    ax_ori.set_title('Target Orientation')
    ax_ori.set_xlim([-1, 1]); ax_ori.set_ylim([-1, 1]); ax_ori.set_zlim([-1, 1])
    ori_lines = [
        ax_ori.plot([], [], [], color='red', linewidth=4, label='X')[0],
        ax_ori.plot([], [], [], color='green', linewidth=4, label='Y')[0],
        ax_ori.plot([], [], [], color='blue', linewidth=4, label='Z')[0]
    ]

    # --- GUI Sliders ---
    ax_x = fig.add_axes([0.1, 0.75, 0.2, 0.03])
    ax_y = fig.add_axes([0.1, 0.65, 0.2, 0.03])
    ax_z = fig.add_axes([0.1, 0.55, 0.2, 0.03])
    ax_r = fig.add_axes([0.1, 0.35, 0.2, 0.03])
    ax_p = fig.add_axes([0.1, 0.25, 0.2, 0.03])
    ax_yw = fig.add_axes([0.1, 0.15, 0.2, 0.03])

    s_x = Slider(ax_x, 'X (m)', node.ws_min[0], node.ws_max[0], valinit=node.center[0])
    s_y = Slider(ax_y, 'Y (m)', node.ws_min[1], node.ws_max[1], valinit=node.center[1])
    s_z = Slider(ax_z, 'Z (m)', node.ws_min[2], node.ws_max[2], valinit=node.center[2])
    
    # Orientation sliders (Radians: -Pi to Pi)
    s_r = Slider(ax_r, 'Roll', -3.14, 3.14, valinit=0.0)
    s_p = Slider(ax_p, 'Pitch', -3.14, 3.14, valinit=0.0)
    s_yw = Slider(ax_yw, 'Yaw', -3.14, 3.14, valinit=0.0)

    def update_state(val):
        node.target_state = [s_x.val, s_y.val, s_z.val, s_r.val, s_p.val, s_yw.val]
    
    for s in [s_x, s_y, s_z, s_r, s_p, s_yw]:
        s.on_changed(update_state)

    # --- Keyboard Arrow Controls ---
    def on_press(event):
        step = 0.005 # Move 5mm per key press
        if event.key == 'up': s_x.set_val(s_x.val + step)
        elif event.key == 'down': s_x.set_val(s_x.val - step)
        elif event.key == 'left': s_y.set_val(s_y.val + step)
        elif event.key == 'right': s_y.set_val(s_y.val - step)
        elif event.key == 'w': s_z.set_val(s_z.val + step)
        elif event.key == 's': s_z.set_val(s_z.val - step)

    fig.canvas.mpl_connect('key_press_event', on_press)

    # Start Animation Loop
    ani = animation.FuncAnimation(
        fig, update_plot, fargs=(node, target_dot, actual_dot, ori_lines), 
        interval=50, blit=False, cache_frame_data=False
    )

    plt.figtext(0.05, 0.9, "Keyboard Controls:\nArrows = X/Y\nW/S = Z", fontsize=10, bbox=dict(facecolor='yellow', alpha=0.5))
    plt.show()

    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()