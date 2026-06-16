#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial.transform import Rotation as R
import threading
import sys
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

class WorkspaceMapperNode(Node):
    def __init__(self):
        super().__init__('haption_workspace_mapper')
        
        # State: 0=Idle, 1=Mapping Bounds, 2=Mapping Volume, 3=Live Plot
        self.state = 0 
        
        self.point_cloud = []
        self.current_pose = None
        
        # Bounding box variables
        self.min_bounds = np.zeros(3)
        self.max_bounds = np.zeros(3)
        self.center = np.zeros(3)

        self.create_subscription(Pose, 'virtuose/pose', self.pose_callback, 10)

    def pose_callback(self, msg):
        self.current_pose = msg
        
        # Only record points during state 1 and 2
        if self.state in [1, 2]:
            self.point_cloud.append([
                msg.position.x, 
                msg.position.y, 
                msg.position.z
            ])

    def compute_limits(self):
        pts = np.array(self.point_cloud)
        if len(pts) == 0:
            print("[ERROR] No points collected! Aborting.")
            sys.exit(1)

        self.min_bounds = np.min(pts, axis=0)
        self.max_bounds = np.max(pts, axis=0)
        self.center = (self.max_bounds + self.min_bounds) / 2.0

        print("\n=== WORKSPACE LIMITS EVALUATED ===")
        print(f"X Limits: [{self.min_bounds[0]:.3f}, {self.max_bounds[0]:.3f}] m (Range: {self.max_bounds[0]-self.min_bounds[0]:.3f} m)")
        print(f"Y Limits: [{self.min_bounds[1]:.3f}, {self.max_bounds[1]:.3f}] m (Range: {self.max_bounds[1]-self.min_bounds[1]:.3f} m)")
        print(f"Z Limits: [{self.min_bounds[2]:.3f}, {self.max_bounds[2]:.3f}] m (Range: {self.max_bounds[2]-self.min_bounds[2]:.3f} m)")
        print(f"Center Point: {self.center}")
        print("==================================\n")

# ==========================================
# Terminal Guidance Thread
# ==========================================
def terminal_guide(node):
    print("\n" + "="*50)
    print("  HAPTION EMPIRICAL WORKSPACE MAPPER")
    print("="*50)
    
    input("\n[STEP 1] Press ENTER to begin mapping the OUTER BOUNDARIES...")
    node.state = 1
    print(">> RECORDING: Trace the absolute maximum physical reach of the device.")
    print("   (Push it to its mechanical limits in a sphere-like shape).")
    
    input("\n[STEP 2] Press ENTER to switch to INNER VOLUME mapping...")
    node.state = 2
    print(">> RECORDING: Move the handle continuously through the interior space.")
    print("   (This captures the dense, usable core of the workspace).")
    
    input("\n[STEP 3] Press ENTER to finalize and launch the Live Visualizer...")
    node.state = 3
    node.compute_limits()

# ==========================================
# Live Visualization Functions
# ==========================================
def draw_bounding_box(ax, min_b, max_b):
    # Define the 8 vertices of the box
    v = np.array([[min_b[0], min_b[1], min_b[2]], [max_b[0], min_b[1], min_b[2]],
                  [max_b[0], max_b[1], min_b[2]], [min_b[0], max_b[1], min_b[2]],
                  [min_b[0], min_b[1], max_b[2]], [max_b[0], min_b[1], max_b[2]],
                  [max_b[0], max_b[1], max_b[2]], [min_b[0], max_b[1], max_b[2]]])
    
    # Define the 6 faces
    faces = [[v[0],v[1],v[2],v[3]], [v[4],v[5],v[6],v[7]], 
             [v[0],v[1],v[5],v[4]], [v[2],v[3],v[7],v[6]], 
             [v[1],v[2],v[6],v[5]], [v[4],v[7],v[3],v[0]]]
    
    # Add a semi-transparent blue "glass" box
    box = Poly3DCollection(faces, alpha=0.1, facecolors='cyan', edgecolors='blue')
    ax.add_collection3d(box)

def update_plot(frame, node, dot, ori_lines):
    if node.state != 3 or node.current_pose is None:
        return dot, *ori_lines

    # 1. Update Position Dot
    px = node.current_pose.position.x
    py = node.current_pose.position.y
    pz = node.current_pose.position.z
    dot.set_data([px], [py])
    dot.set_3d_properties([pz])

    # 2. Update Orientation Triad
    qx = node.current_pose.orientation.x
    qy = node.current_pose.orientation.y
    qz = node.current_pose.orientation.z
    qw = node.current_pose.orientation.w
    
    # Convert quaternion to 3x3 Rotation Matrix
    r = R.from_quat([qx, qy, qz, qw])
    rot_mat = r.as_matrix()
    
    # The columns of the rotation matrix represent the local X, Y, Z axes
    axis_length = 0.5
    for i in range(3):
        # Line from origin (0,0,0) to tip of the axis vector
        ori_lines[i].set_data([0, rot_mat[0, i] * axis_length], [0, rot_mat[1, i] * axis_length])
        ori_lines[i].set_3d_properties([0, rot_mat[2, i] * axis_length])

    return dot, *ori_lines

def main(args=None):
    rclpy.init(args=args)
    node = WorkspaceMapperNode()

    # Wait for the first pose message to ensure hardware is connected
    print("Waiting for Virtuose connection...")
    while node.current_pose is None and rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.1)

    # Launch Terminal Guidance in background
    guide_thread = threading.Thread(target=terminal_guide, args=(node,), daemon=True)
    guide_thread.start()

    # Spin ROS 2 in background
    ros_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    ros_thread.start()

    # Block main thread until state 3 is reached
    while node.state != 3:
        pass

    # ==============================
    # Setup Matplotlib Figure
    # ==============================
    fig = plt.figure(figsize=(12, 6))
    fig.canvas.manager.set_window_title('Haption Operational Space Mapping')

    # Subplot 1: Translation Workspace
    ax_trans = fig.add_subplot(1, 2, 1, projection='3d')
    ax_trans.set_title('Absolute Workspace (Position)')
    ax_trans.set_xlabel('X (m)')
    ax_trans.set_ylabel('Y (m)')
    ax_trans.set_zlabel('Z (m)')
    
    # Downsample point cloud for performance (plot max 1000 background points)
    pts = np.array(node.point_cloud)
    if len(pts) > 1000:
        indices = np.random.choice(len(pts), 1000, replace=False)
        pts_sampled = pts[indices]
    else:
        pts_sampled = pts
        
    ax_trans.scatter(pts_sampled[:,0], pts_sampled[:,1], pts_sampled[:,2], 
                     c='cyan', alpha=0.1, s=5, label='Mapped Cloud')
    
    draw_bounding_box(ax_trans, node.min_bounds, node.max_bounds)
    dot, = ax_trans.plot([], [], [], 'ro', markersize=10, label='Current Handle')
    ax_trans.legend()

    # Force proportional axes so the box isn't visually warped
    max_range = np.max(node.max_bounds - node.min_bounds) / 2.0
    mid_x = (node.max_bounds[0] + node.min_bounds[0]) * 0.5
    mid_y = (node.max_bounds[1] + node.min_bounds[1]) * 0.5
    mid_z = (node.max_bounds[2] + node.min_bounds[2]) * 0.5
    ax_trans.set_xlim(mid_x - max_range, mid_x + max_range)
    ax_trans.set_ylim(mid_y - max_range, mid_y + max_range)
    ax_trans.set_zlim(mid_z - max_range, mid_z + max_range)

    # Subplot 2: Orientation Triad
    ax_ori = fig.add_subplot(1, 2, 2, projection='3d')
    ax_ori.set_title('Current Orientation Triad')
    ax_ori.set_xlim([-1, 1])
    ax_ori.set_ylim([-1, 1])
    ax_ori.set_zlim([-1, 1])
    ax_ori.set_xlabel('Local X')
    ax_ori.set_ylabel('Local Y')
    ax_ori.set_zlabel('Local Z')
    
    # X (Red), Y (Green), Z (Blue)
    ori_lines = [
        ax_ori.plot([], [], [], color='red', linewidth=4, label='X (Forward)')[0],
        ax_ori.plot([], [], [], color='green', linewidth=4, label='Y (Left)')[0],
        ax_ori.plot([], [], [], color='blue', linewidth=4, label='Z (Up)')[0]
    ]
    ax_ori.legend()

    # Start Animation
    ani = animation.FuncAnimation(
        fig, update_plot, fargs=(node, dot, ori_lines), 
        interval=50, blit=False, cache_frame_data=False
    )

    plt.tight_layout()
    plt.show()

    # Cleanup
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()