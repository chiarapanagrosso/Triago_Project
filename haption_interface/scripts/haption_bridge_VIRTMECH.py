#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose
from std_msgs.msg import Float64MultiArray
from scipy.spatial.transform import Rotation as R
import numpy as np

class ReverseTeleopBridge(Node):
    # Initializes the ROS 2 node, parameters, and Pub/Sub interfaces.
    def __init__(self):
        super().__init__('reverse_teleop_bridge')

        # Workspace Centers
        self.center_triago = np.array([0.544, -0.215, 0.986])
        self.center_haption = np.array([0.4647, -0.0357, 0.0357])
        
        # Scaling Factor K: Adjusted to 2.0 for a more realistic volume mapping
        self.K = 1.0

        # Publishers / Subscribers
        self.create_subscription(Float64MultiArray, '/qp_debug/ee_real', self.ee_callback, 10)
        self.pose_pub = self.create_publisher(Pose, 'virtuose/pose_cmd', 10)

    # Maps the TIAGo EE pose to the Haption target pose via a Z-axis 180-deg rotation.
    def ee_callback(self, msg):
        try:
            p_real_r = np.array(msg.data[0:3])
            rpy_real_r = np.array(msg.data[12:15])

            # 1. Base Translation Mapping (Inverted X and Y via pi rotation on Z)
            delta_p = (p_real_r - self.center_triago) / self.K
            p_target = np.zeros(3)
            p_target[0] = self.center_haption[0] - delta_p[0] 
            p_target[1] = self.center_haption[1] - delta_p[1] 
            p_target[2] = self.center_haption[2] + delta_p[2] 

            # 2. Analytical Reference Rotation for the End-Effector
            rot_triago = R.from_euler('xyz', rpy_real_r, degrees=False)
            
            # GLOBAL FIX: 180 degrees (pi) around Z to flip the room's X and Y axes
            rot_base_flip = R.from_euler('z', np.pi, degrees=False)
            

            rot_tool_align = R.from_euler('y', -np.pi/2, degrees=False)

            # Apply transformations: 
            # Global rotations are multiplied on the LEFT.
            # Local (intrinsic) tool rotations are multiplied on the RIGHT.
            rot_target = rot_base_flip * rot_triago * rot_tool_align 
            
            q = rot_target.as_quat()

            # 3. Publish to Virtuose
            cmd_msg = Pose()
            cmd_msg.position.x = p_target[0]
            cmd_msg.position.y = p_target[1]
            cmd_msg.position.z = p_target[2]
            
            cmd_msg.orientation.x = q[0]
            cmd_msg.orientation.y = q[1]
            cmd_msg.orientation.z = q[2]
            cmd_msg.orientation.w = q[3]

            self.pose_pub.publish(cmd_msg)

        except IndexError:
            self.get_logger().error("Received malformed Float64MultiArray on /qp_debug/ee_real")

# Main execution block to start the ROS 2 node.
def main(args=None):
    rclpy.init(args=args)
    node = ReverseTeleopBridge()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()