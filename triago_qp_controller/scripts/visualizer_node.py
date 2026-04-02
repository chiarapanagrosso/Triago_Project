#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import numpy as np
import cv2
from cv_bridge import CvBridge
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from sensor_msgs.msg import Image, CameraInfo
from tf2_ros import TransformException
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener

class VisionVisualizerNode(Node):
    def __init__(self):
        super().__init__('vision_visualizer_node')
        self.bridge = CvBridge()
        
        # 1. Camera Intrinsics
        self.fx = self.fy = self.cx = self.cy = 0.0
        self.camera_initialized = False
        
        # 2. Superellipse / FOV Parameters
        self.u_c = self.v_c = self.a = self.b = 0.0
        self.p = 4.0
        self.margin = 30.0 # Match the C++ margin
        
        # 3. TF2 Architecture
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        # The frames we care about
        self.camera_link = "gripper_head_camera_rgbd_link" 
        self.left_ee_link = "gripper_left_grasping_link"
        self.right_ee_link = "gripper_right_grasping_link"

        # 4. ROS Comms
        self.cv_image_pub = self.create_publisher(Image, '/triago/vision_debug_image', 10)

        self.camera_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST, depth=5, reliability=QoSReliabilityPolicy.BEST_EFFORT
        )
        
        self.create_subscription(CameraInfo, '/gripper_head_camera_rgbd/color/camera_info', self.info_callback, self.camera_qos)
        self.create_subscription(Image, '/gripper_head_camera_rgbd/color/image_raw', self.image_callback, self.camera_qos)
        
        self.get_logger().info("Pure TF2 Vision Visualizer Initialized.")

    def info_callback(self, msg):
        if not self.camera_initialized:
            self.fx, self.cx = msg.k[0], msg.k[2]
            self.fy, self.cy = msg.k[4], msg.k[5]

            u_min, u_max = self.margin, float(msg.width) - self.margin
            v_min, v_max = self.margin, float(msg.height) - self.margin
            
            self.u_c, self.v_c = (u_max + u_min) / 2.0, (v_max + v_min) / 2.0
            self.a, self.b = (u_max - u_min) / 2.0, (v_max - v_min) / 2.0
            self.camera_initialized = True

    def get_projected_pixel(self, target_ee_frame):
        """ Asks TF for the direct position of the EE relative to the camera, then projects it. """
        try:
            # We want the position OF the end-effector IN the camera frame
            t = self.tf_buffer.lookup_transform(
                self.camera_link, 
                target_ee_frame, 
                rclpy.time.Time()
            )
        except TransformException as ex:
            return None, None

        # 1. Extract standard ROS coordinates
        x_ros = t.transform.translation.x
        y_ros = t.transform.translation.y
        z_ros = t.transform.translation.z

        # 2. Manual Optical Rotation (ROS -> Optical)
        X_opt = -y_ros
        Y_opt = -z_ros
        Z_opt = x_ros
        
        # 3. Z-Singularity check
        if Z_opt <= 0.05:
            return None, (X_opt, Y_opt, Z_opt)

        # 4. Pinhole Projection
        u = int((X_opt * self.fx / Z_opt) + self.cx)
        v = int((Y_opt * self.fy / Z_opt) + self.cy)
        
        return (u, v), (X_opt, Y_opt, Z_opt)

    def image_callback(self, rgb_msg):
        if not self.camera_initialized:
            return
            
        cv_image = self.bridge.imgmsg_to_cv2(rgb_msg, "bgr8")

        # Process Right Hand
        pixel_right, coords_right = self.get_projected_pixel(self.right_ee_link)
        if pixel_right:
            u, v = pixel_right
            X, Y, Z = coords_right
            cv2.circle(cv_image, (u, v), 5, (0, 0, 255), -1) 
            cv2.putText(cv_image, f"Z:{Z:.2f}", (u + 10, v), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        # Process Left Hand
        pixel_left, coords_left = self.get_projected_pixel(self.left_ee_link)
        if pixel_left:
            u, v = pixel_left
            X, Y, Z = coords_left
            cv2.circle(cv_image, (u, v), 5, (255, 0, 0), -1) 
            cv2.putText(cv_image, f"Z:{Z:.2f}", (u + 10, v), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        # Draw Safe Superellipse Boundary
        points = []
        for angle in np.linspace(0, 2 * np.pi, 100):
            cos_t, sin_t = np.cos(angle), np.sin(angle)
            x = self.u_c + self.a * (abs(cos_t)**(2.0 / self.p)) * np.sign(cos_t)
            y = self.v_c + self.b * (abs(sin_t)**(2.0 / self.p)) * np.sign(sin_t)
            points.append([int(x), int(y)])
            
        pts = np.array(points, np.int32).reshape((-1, 1, 2))
        cv2.polylines(cv_image, [pts], isClosed=True, color=(0, 255, 0), thickness=2)

        self.cv_image_pub.publish(self.bridge.cv2_to_imgmsg(cv_image, "bgr8"))

def main(args=None):
    rclpy.init(args=args)
    node = VisionVisualizerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        cv2.destroyAllWindows()
        rclpy.shutdown()

if __name__ == '__main__':
    main()