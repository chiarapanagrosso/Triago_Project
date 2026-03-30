#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
import numpy as np
import cv2
from cv_bridge import CvBridge
import message_filters
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from sensor_msgs.msg import Image, CameraInfo
from triago_cbf_msgs.msg import CBFVision

class VisionCBFNode(Node):
    def __init__(self):
        super().__init__('vision_cbf_node', parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.bridge = CvBridge()
        
        # 1. Camera Intrinsics
        self.fx = self.fy = self.cx = self.cy = 0.0
        self.camera_initialized = False
        
        # 2. Superellipse / FOV Parameters
        self.u_min, self.u_max = 0.0, 0.0  # Safe pixel boundaries (X)
        self.v_min, self.v_max = 0.0, 0.0  # Safe pixel boundaries (Y)
        self.u_c = 0.0
        self.v_c = 0.0
        self.a = 0.0
        self.b = 0.0
        self.p = 10.0        # Superellipse power (higher = sharper corners)
        self.alpha_cbf = 0.5  # How hard the CBF pushes back
        
        # 3. Grayscale Tracking Parameters
        # Tune these to isolate the specific intensity of the simulated grippers
        self.gray_min = 80   # Lower intensity bound
        self.gray_max = 160   # Upper intensity bound
        self.min_area = 100  # Minimum pixel area to ignore noise (500)
        
        # 4. Publisher
        self.constraint_pub = self.create_publisher(CBFVision, '/triago/cbf_vision_constraint', 10)
        self.cv_image_pub = self.create_publisher(Image, '/triago/vision_cbf_image', 10)

        # Camera subscriptions should match sensor-data QoS (Best Effort)
        self.camera_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=5,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
        )
        
        # # 5. Synchronized Subscribers
        self.sub_info = self.create_subscription(
            CameraInfo,
            '/gripper_head_camera_rgbd/color/camera_info',
            self.info_callback,
            self.camera_qos,
        )
        self.sub_rgb = message_filters.Subscriber(
            self,
            Image,
            '/gripper_head_camera_rgbd/color/image_raw',
            qos_profile=self.camera_qos,
        )
        self.sub_depth = message_filters.Subscriber(
            self,
            Image,
            '/gripper_head_camera_rgbd/depth/image_raw',
            qos_profile=self.camera_qos,
        )
        self.ts = message_filters.ApproximateTimeSynchronizer([self.sub_rgb, self.sub_depth], queue_size=30, slop=0.2)
        self.ts.registerCallback(self.vision_callback)

        # # Store the latest depth image independently
        # self.latest_depth_image = None
        
        # # 5. Independent Subscribers
        # self.sub_info = self.create_subscription(
        #     CameraInfo,
        #     '/gripper_head_camera_rgbd/color/camera_info',
        #     self.info_callback,
        #     self.camera_qos,
        # )
        
        # # Depth Subscriber just updates the variable
        # self.sub_depth = self.create_subscription(
        #     Image,
        #     '/gripper_head_camera_rgbd/depth/image_raw',
        #     self.depth_callback,
        #     self.camera_qos,
        # )
        
        # # RGB Subscriber drives the main vision loop
        # self.sub_rgb = self.create_subscription(
        #     Image,
        #     '/gripper_head_camera_rgbd/color/image_raw',
        #     self.rgb_callback,
        #     self.camera_qos,
        # )
        
        self.get_logger().info("Vision CBF Node Initialized. Waiting for camera data...")

    def info_callback(self, msg):
        if not self.camera_initialized:
            self.fx = msg.k[0]
            self.cx = msg.k[2]
            self.fy = msg.k[4]
            self.cy = msg.k[5]
            # Match the exact resolution of the image plane
            margin = 30.0  # 30 pixel safety margin from the physical edge
            self.u_min, self.u_max = margin, float(msg.width) - margin
            self.v_min, self.v_max = margin, float(msg.height) - margin
            
            self.u_c = (self.u_max + self.u_min) / 2.0
            self.v_c = (self.v_max + self.v_min) / 2.0
            self.a = (self.u_max - self.u_min) / 2.0
            self.b = (self.v_max - self.v_min) / 2.0

            self.camera_initialized = True
            self.get_logger().info(f"Camera Info received: fx={self.fx}, fy={self.fy}")

    def compute_interaction_matrix(self, u, v, Z):
        """ Computes the 2x6 Image Jacobian L_s """
        L_s = np.zeros((2, 6))
        L_s[0, 0] = -self.fx / Z
        L_s[0, 2] = u / Z
        L_s[0, 3] = (u * v) / self.fx
        L_s[0, 4] = -(self.fx**2 + u**2) / self.fx
        L_s[0, 5] = v
        
        L_s[1, 1] = -self.fy / Z
        L_s[1, 2] = v / Z
        L_s[1, 3] = (self.fy**2 + v**2) / self.fy
        L_s[1, 4] = -(u * v) / self.fy
        L_s[1, 5] = -u
        return L_s

    def compute_superellipse_cbf(self, u, v, Z):
        """ Calculates the CBF Constraint A matrix and b scalar """
        # 1. Evaluate the boundary function h(s)
        u_norm = (u - self.u_c) / self.a
        v_norm = (v - self.v_c) / self.b
        h_val = 1.0 - (u_norm**self.p) - (v_norm**self.p)
        
        # 2. Compute Gradient dh/ds
        dh_du = -(self.p / self.a) * (u_norm**(self.p - 1))
        dh_dv = -(self.p / self.b) * (v_norm**(self.p - 1))
        dh_ds = np.array([[dh_du, dh_dv]])  # 1x2 matrix
        
        # 3. Compute Interaction Matrix
        L_s = self.compute_interaction_matrix(u - self.cx, v - self.cy, Z) # Note: L_s expects centered coordinates
        
        # 4. Chain Rule: A_cbf = (dh/ds) * L_s
        A_cbf = np.dot(dh_ds, L_s).flatten()  # 1x6 array
        
        # 5. Calculate bound: b_cbf = -alpha * h
        b_cbf = -self.alpha_cbf * h_val
        
        return A_cbf.tolist(), float(b_cbf)
    
    # def depth_callback(self, depth_msg):
    #     # Update the latest depth image
    #     self.latest_depth_image = self.bridge.imgmsg_to_cv2(depth_msg, "16UC1")

    def vision_callback(self, rgb_msg, depth_msg):
    #def rgb_callback(self, rgb_msg):
        if not self.camera_initialized:
            return
            
        cv_image = self.bridge.imgmsg_to_cv2(rgb_msg, "bgr8")
        depth_image = self.bridge.imgmsg_to_cv2(depth_msg, "16UC1")
        #depth_image = self.latest_depth_image
        
        # --- GRAYSCALE BLOB DETECTION ---
        # 1. Convert BGR to Grayscale
        gray_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
        
        # 2. Threshold the image to find the specific "shade of gray"
        mask = cv2.inRange(gray_image, self.gray_min, self.gray_max)
        
        # 3. Clean up the mask (remove small noise, fill gaps)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # 4. Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter by minimum area and sort by largest area
        valid_blobs = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > self.min_area:
                M = cv2.moments(cnt)
                if M["m00"] != 0:
                    u = int(M["m10"] / M["m00"])
                    v = int(M["m01"] / M["m00"])
                    valid_blobs.append((u, v, cnt))
        
        # Sort blobs left-to-right based on the 'u' coordinate
        valid_blobs = sorted(valid_blobs, key=lambda b: b[0])
        
        # Initialize constraint message
        msg =  CBFVision()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.camera_frame = "gripper_head_camera_rgbd_link"
        msg.a_cbf_left = [0.0]*6; msg.b_cbf_left = 0.0
        msg.a_cbf_right = [0.0]*6; msg.b_cbf_right = 0.0

        # ---------------------------------------------------------
        # ROBUST GROUPING & AVERAGING LOGIC (Handles 1 to 4+ blobs)
        # ---------------------------------------------------------
        if len(valid_blobs) > 0:
            # 1. Group fingers into "Hands" based on pixel distance
            # If two fingers are less than 100 pixels apart, they belong to the same hand.
            # (Tune this 100.0 value based on how big your gripper looks in the image)
            finger_gap_threshold = 65.0  
            
            hands_list = []
            current_hand = [valid_blobs[0]]
            
            for i in range(1, len(valid_blobs)):
                # Calculate Euclidean distance to the last finger in the current group
                dist = np.linalg.norm(np.array(valid_blobs[i][:2]) - np.array(current_hand[-1][:2]))
                
                if dist < finger_gap_threshold:
                    current_hand.append(valid_blobs[i]) # Same hand
                else:
                    hands_list.append(current_hand)     # Gap detected! Save current hand...
                    current_hand = [valid_blobs[i]]     # ...and start a new hand
            hands_list.append(current_hand) # Save the last hand
            
            # 2. Keep only the 2 largest hands (in case noise created a 3rd group)
            # We sort by total contour area of the group, keep top 2, then sort left-to-right again
            hands_list = sorted(hands_list, key=lambda h: sum([cv2.contourArea(b[2]) for b in h]), reverse=True)[:2]
            hands_list = sorted(hands_list, key=lambda h: h[0][0])
            
            # 3. Calculate Averages and Assign Left/Right
            hands_dict = {}
            for i, hand_group in enumerate(hands_list):
                # Geometric average of however many fingers are visible (1, 2, or more)
                u_avg = int(np.mean([b[0] for b in hand_group]))
                v_avg = int(np.mean([b[1] for b in hand_group]))
                cnts = [b[2] for b in hand_group] # Grab all contours in this group
                
                # Assign side
                if len(hands_list) == 2:
                    side = 'left' if i == 0 else 'right'
                else:
                    # If ONLY 1 hand is visible in the whole image, guess based on screen half
                    side = 'left' if u_avg < self.u_c else 'right'
                    
                hands_dict[side] = (u_avg, v_avg, cnts)
            
            # 4. Execute the CBF Math for whatever hands we found
            for side, (u, v, cnts) in hands_dict.items():
                # # Extract Depth at the geometric grasping point
                Z = depth_image[v, u] / 1000.0
                if Z <= 0.01:
                     Z = 0.01  # Safe fallback

                #Compute CBF using the robust grasping point
                A_cbf, b_cbf = self.compute_superellipse_cbf(u, v, Z)
                
                if side == 'left':
                    msg.a_cbf_left = A_cbf
                    msg.b_cbf_left = b_cbf
                    color = (255, 0, 0) # Blue for Left 
                else:
                    msg.a_cbf_right = A_cbf
                    msg.b_cbf_right = b_cbf
                    color = (0, 0, 255) # Red for Right
                
                # Visualization drawing
                cv2.drawContours(cv_image, cnts, -1, color, 2)       # Draw outlines on 1 or 2 fingers
                cv2.circle(cv_image, (u, v), 6, (0, 255, 255), -1)   # Draw a yellow dot on the robust grasping point
                cv2.putText(cv_image, f"{side.upper()} Z:{Z:.2f}m", (u - 20, v - 20), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        self.constraint_pub.publish(msg)
        
        # Draw Safe Superellipse and Mask for tuning
        points = []
        for angle in np.linspace(0, 2 * np.pi, 100):
            # Parametric equation of a superellipse
            cos_t = np.cos(angle)
            sin_t = np.sin(angle)
            x = self.u_c + self.a * (abs(cos_t)**(2.0 / self.p)) * np.sign(cos_t)
            y = self.v_c + self.b * (abs(sin_t)**(2.0 / self.p)) * np.sign(sin_t)
            points.append([int(x), int(y)])
            
        pts = np.array(points, np.int32).reshape((-1, 1, 2))
        cv2.polylines(cv_image, [pts], isClosed=True, color=(0, 255, 0), thickness=2)

        self.cv_image_pub.publish(self.bridge.cv2_to_imgmsg(cv_image, "bgr8"))
        
        #cv2.imshow("Vision Tracking", cv_image)
        #cv2.imshow("HSV Mask", mask)  # Helpful for tuning your colors!
        #cv2.waitKey(1)
    

def main(args=None):
    rclpy.init(args=args)
    node = VisionCBFNode()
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