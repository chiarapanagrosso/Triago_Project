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
        
        self.declare_parameter('camera_link_name', 'camera_head_camera_rgbd_link')
        self.declare_parameter('camera_name_prefix', 'camera_head_camera_rgbd')
        self.declare_parameter('camera_image_topic', '')
        self.declare_parameter('camera_info_topic', '')
        self.declare_parameter('camera_optical_frame_name', 'camera_optical_frame')
        self.declare_parameter('optical_translation', [0.0, 0.0, 0.0])
        self.declare_parameter('optical_rpy', [-1.570, 0.0, -1.570])
        self.declare_parameter('left_ee_frame_name', 'gripper_left_grasping_link')
        self.declare_parameter('right_ee_frame_name', 'gripper_right_grasping_link')

        # The frames we care about
        self.camera_link = self.get_parameter('camera_link_name').value
        camera_name_prefix = self._normalize_camera_name_prefix(
            self.get_parameter('camera_name_prefix').value
        )
        self.camera_optical_frame = self.get_parameter('camera_optical_frame_name').value
        self.optical_translation = np.array(self.get_parameter('optical_translation').value, dtype=float)
        self.optical_rotation = self._rotation_from_rpy(
            np.array(self.get_parameter('optical_rpy').value, dtype=float)
        )
        self.left_ee_link = self.get_parameter('left_ee_frame_name').value
        self.right_ee_link = self.get_parameter('right_ee_frame_name').value
        camera_info_topic = self.get_parameter('camera_info_topic').value
        camera_image_topic = self.get_parameter('camera_image_topic').value
        if not camera_info_topic:
            camera_info_topic = f'/{camera_name_prefix}/color/camera_info'
        if not camera_image_topic:
            camera_image_topic = f'/{camera_name_prefix}/color/image_raw'

        # 4. ROS Comms
        self.cv_image_pub = self.create_publisher(Image, '/triago/vision_debug_image', 10)

        self.camera_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST, depth=5, reliability=QoSReliabilityPolicy.BEST_EFFORT
        )
        
        self.create_subscription(CameraInfo, camera_info_topic, self.info_callback, self.camera_qos)
        self.create_subscription(Image, camera_image_topic, self.image_callback, self.camera_qos)
        
        self.get_logger().info(
            f"Pure TF2 Vision Visualizer Initialized. "
            f"camera={self.camera_link}, optical={self.camera_optical_frame}, "
            f"left={self.left_ee_link}, right={self.right_ee_link}, "
            f"camera_info_topic={camera_info_topic}, image_topic={camera_image_topic}"
        )

    @staticmethod
    def _normalize_camera_name_prefix(camera_name_prefix):
        return camera_name_prefix.strip('/')

    @staticmethod
    def _rotation_from_rpy(rpy):
        roll, pitch, yaw = rpy
        cr, sr = np.cos(roll), np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw), np.sin(yaw)

        rx = np.array([
            [1.0, 0.0, 0.0],
            [0.0, cr, -sr],
            [0.0, sr, cr],
        ])
        ry = np.array([
            [cp, 0.0, sp],
            [0.0, 1.0, 0.0],
            [-sp, 0.0, cp],
        ])
        rz = np.array([
            [cy, -sy, 0.0],
            [sy, cy, 0.0],
            [0.0, 0.0, 1.0],
        ])
        return rz @ ry @ rx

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

        # Convert from camera_link coordinates into the injected optical frame.
        p_camera = np.array([
            t.transform.translation.x,
            t.transform.translation.y,
            t.transform.translation.z,
        ])

        X_opt, Y_opt, Z_opt = self.optical_rotation.T @ (p_camera - self.optical_translation)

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
