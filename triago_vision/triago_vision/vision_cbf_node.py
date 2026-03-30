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
        self.p = 4.0        # Superellipse power (higher = sharper corners)
        self.alpha_cbf = 0.5  # How hard the CBF pushes back
        self.safety_margin = 0.2  # Margin in pixels to keep from the image edges
        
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
        
        self.get_logger().info("Vision CBF Node Initialized. Waiting for camera data...")

    def info_callback(self, msg):
        if not self.camera_initialized:
            self.fx = msg.k[0]
            self.cx = msg.k[2]
            self.fy = msg.k[4]
            self.cy = msg.k[5]

            # 1. Define margins in raw pixels
            margin = 30.0  
            u_min, u_max = margin, float(msg.width) - margin
            v_min, v_max = margin, float(msg.height) - margin
            
            self.u_c = (u_max + u_min) / 2.0
            self.v_c = (v_max + v_min) / 2.0
            self.a = (u_max - u_min) / 2.0
            self.b = (v_max - v_min) / 2.0
            
            # 2. Convert FOV boundaries into Normalized Coordinates (X, Y)
            self.X_min = (u_min - self.cx) / self.fx
            self.X_max = (u_max - self.cx) / self.fx
            self.Y_min = (v_min - self.cy) / self.fy
            self.Y_max = (v_max - self.cy) / self.fy

            # 3. Define the Superellipse in Normalized Space
            self.X_c = (self.X_max + self.X_min) / 2.0
            self.Y_c = (self.Y_max + self.Y_min) / 2.0
            self.a_X = (self.X_max - self.X_min) / 2.0
            self.b_Y = (self.Y_max - self.Y_min) / 2.0

            self.camera_initialized = True
            self.get_logger().info(f"Camera Info received: fx={self.fx}, fy={self.fy}")

    def compute_interaction_matrix(self, X, Y, Z):
        """ Computes the 2x6 Image Jacobian in pure normalized coordinates """
        L_s = np.zeros((2, 6))
        
        # Row 1 (X dynamics)
        L_s[0, 0] = -1.0 / Z
        L_s[0, 1] = 0.0
        L_s[0, 2] = X / Z
        L_s[0, 3] = X * Y
        L_s[0, 4] = -(1.0 + X**2)
        L_s[0, 5] = Y
        
        # Row 2 (Y dynamics)
        L_s[1, 0] = 0.0
        L_s[1, 1] = -1.0 / Z
        L_s[1, 2] = Y / Z
        L_s[1, 3] = 1.0 + Y**2
        L_s[1, 4] = -(X * Y)
        L_s[1, 5] = -X
        
        return L_s

    def compute_superellipse_cbf(self, u, v, Z):
        """ Calculates the CBF Constraint in normalized metric space """
        
        # 1. Convert raw pixels to Normalized Coordinates
        X = (u - self.cx) / self.fx
        Y = (v - self.cy) / self.fy

        # 2. Evaluate the boundary function h(s) in Normalized Space
        X_norm = (X - self.X_c) / self.a_X
        Y_norm = (Y - self.Y_c) / self.b_Y
        h_val = 1.0 - (X_norm**self.p) - (Y_norm**self.p)
        
        # 3. Compute Gradient dh/ds in Normalized Space
        dh_dX = -(self.p / self.a_X) * (X_norm**(self.p - 1))
        dh_dY = -(self.p / self.b_Y) * (Y_norm**(self.p - 1))
        dh_ds = np.array([[dh_dX, dh_dY]])  # 1x2 matrix
        
        # 4. Pure Theoretical Interaction Matrix
        L_s = self.compute_interaction_matrix(X, Y, Z)
        
        # 5. Chain Rule: A_cbf = (dh/ds) * L_s
        A_cbf = np.dot(dh_ds, L_s).flatten()  # 1x6 array
        
        # 6. Calculate bound: b_cbf = -alpha * h
        b_cbf = -self.alpha_cbf * (h_val - self.safety_margin)
        
        return A_cbf.tolist(), float(b_cbf), h_val
    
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

        # --- GRAYSCALE HISTOGRAM ---
        
        # 1. Convert BGR to Grayscale
        gray_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)

        # --- GRAYSCALE HISTOGRAM ---
        # 1. Calculate the histogram (256 bins for values 0-255)
        hist = cv2.calcHist([gray_image], [0], None, [256], [0, 256])
        
        # 2. Create a blank black image to draw the plot, adding a bottom margin for the scale
        hist_w, hist_h = 512, 400
        bottom_margin = 40
        plot_h = hist_h - bottom_margin
        bin_w = hist_w / 256.0
        hist_image = np.zeros((hist_h, hist_w, 3), dtype=np.uint8)
        
        # 3. Normalize the histogram to fit the drawing area (leaving the bottom margin empty)
        cv2.normalize(hist, hist, alpha=0, beta=plot_h, norm_type=cv2.NORM_MINMAX)
        
        # 4. Draw the histogram lines
        for i in range(1, 256):
            cv2.line(hist_image, 
                     (int((i - 1) * bin_w), plot_h - int(hist[i - 1][0])),
                     (int(i * bin_w), plot_h - int(hist[i][0])),
                     (0, 255, 0), thickness=2)

        # 5. Draw the horizontal X-axis line at the bottom of the plot area
        cv2.line(hist_image, (0, plot_h), (hist_w, plot_h), (255, 255, 255), thickness=2)
        
        # 6. Add tick marks and scale text (0 to 255)
        scale_steps = [0, 25, 50, 75, 100, 125, 150, 175, 200, 225, 255]
        for val in scale_steps:
            x_pos = int(val * bin_w)
            
            # Shift the text slightly left to center it on the tick mark
            # Shift the '255' label further left so it doesn't get cut off by the window edge
            text_x = x_pos - 10 if val != 255 else x_pos - 30
            
            # Draw the tick mark
            cv2.line(hist_image, (x_pos, plot_h), (x_pos, plot_h + 10), (255, 255, 255), thickness=2)
            
            # Draw the text label
            cv2.putText(hist_image, str(val), (text_x, plot_h + 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
        # Add some text to help read the X-axis
        cv2.putText(hist_image, "0 (Black)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv2.putText(hist_image, "255 (White)", (350, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        
        cv2.imshow("Grayscale Histogram", hist_image)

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
                
                valid_depths = []
                for b in hand_group:
                    blob_u, blob_v = b[0], b[1]
                    z_val = depth_image[blob_v, blob_u] / 1000.0
                    
                    # Only include valid, non-zero depth readings in the average
                    if z_val > 0.01:
                        valid_depths.append(z_val)
                
                # Calculate the true average depth of the fingers
                if len(valid_depths) > 0:
                    Z_avg = float(np.mean(valid_depths))
                else:
                    Z_avg = 0.01 # Ultimate fallback if ALL fingers are invisible to the depth sensor
              
                # Assign side
                if len(hands_list) == 2:
                    side = 'left' if i == 0 else 'right'
                else:
                    # If ONLY 1 hand is visible in the whole image, guess based on screen half
                    side = 'left' if u_avg < self.u_c else 'right'
                    
                # hands_dict[side] = (u_avg, v_avg, cnts)
                hands_dict[side] = (u_avg, v_avg, Z_avg, cnts)

            
            
            # 4. Execute the CBF Math for whatever hands we found
            # for side, (u, v, cnts) in hands_dict.items():
            for side, (u, v, Z, cnts) in hands_dict.items():
                # # # Extract Depth at the geometric grasping point
                # Z = depth_image[v, u] / 1000.0
                # if Z <= 0.01:
                #      Z = 0.01  # Safe fallback

                #Compute CBF using the robust grasping point
                A_cbf, b_cbf, h_val = self.compute_superellipse_cbf(u, v, Z)
                
                if side == 'left':
                    msg.a_cbf_left = A_cbf
                    msg.b_cbf_left = b_cbf
                    msg.cbf_value_left = h_val
                    color = (255, 0, 0) # Blue for Left 
                else:
                    msg.a_cbf_right = A_cbf
                    msg.b_cbf_right = b_cbf
                    msg.cbf_value_right = h_val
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
            
        
        # cv2.imshow("Vision Tracking", cv_image)
        # cv2.imshow("HSV Mask", mask)  # Helpful for tuning your colors!
        # cv2.waitKey(1)
    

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