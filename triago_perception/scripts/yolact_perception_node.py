#!/usr/bin/env python3
"""
YOLACT-based Perception Node for Triago Project.

Inspired by Section C of:
  "Target-Referred DMPs for Learning Bimanual Tasks from Shared-Autonomy
   Telemanipulation" (Amadio et al., Humanoids 2022)

Pipeline:
  1. RGB object segmentation using YOLACT (instance segmentation)
  2. Mask-depth fusion to generate per-object 3D point clouds
  3. Plane segmentation to isolate upper face (filter noise)
  4. Bounding box computation and pose estimation via PCA

Maintains full interface compatibility with the existing PCL-based
tabletop_perception_node (publishes to same topics).

Author: Triago Project
License: MIT
"""

import numpy as np
import cv2
import threading
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PoseStamped, TransformStamped
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import Header

from cv_bridge import CvBridge

import tf2_ros
from tf2_ros import Buffer, TransformListener



# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class DetectedObject:
    """Represents a single detected and localized object."""
    class_name: str
    class_id: int
    confidence: float
    mask: np.ndarray  # Binary mask (H x W)
    bbox_2d: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    point_cloud: Optional[np.ndarray] = None  # Nx3 array of 3D points
    position: Optional[np.ndarray] = None  # 3D centroid [x, y, z]
    orientation: Optional[np.ndarray] = None  # quaternion [x, y, z, w]
    dimensions: Optional[np.ndarray] = None  # OBB dimensions [dx, dy, dz]


@dataclass
class TrackedObject:
    """Memory-tracked object with persistence across frames."""
    obj_id: int
    class_name: str
    class_id: int
    position: np.ndarray
    orientation: np.ndarray
    dimensions: np.ndarray
    confidence: float
    frames_unseen: int = 0
    matched_this_frame: bool = False
    is_target: bool = False



# ---------------------------------------------------------------------------
# YOLACT Inference Wrapper
# ---------------------------------------------------------------------------

class YolactDetector:
    """
    Wrapper for YOLACT instance segmentation inference.
    
    Uses ONNX Runtime for efficient inference, making it suitable for
    onboard deployment on robot computers (e.g., NVIDIA Jetson or Intel NUC).
    
    The model can be exported from the original YOLACT PyTorch implementation
    or trained on custom datasets with ~100 images per object class.
    """

    def __init__(self, model_path: str, class_names: List[str],
                 confidence_threshold: float = 0.5,
                 nms_threshold: float = 0.5,
                 use_gpu: bool = True):
        self.class_names = class_names
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.model_path = model_path
        self.use_gpu = use_gpu
        self.model_loaded = False
        
        self._load_model()

    def _load_model(self):
        """Load the ONNX model for inference."""
        try:
            import onnxruntime as ort
            
            providers = []
            if self.use_gpu:
                providers.append('CUDAExecutionProvider')
            providers.append('CPUExecutionProvider')
            
            self.session = ort.InferenceSession(
                self.model_path, providers=providers
            )
            self.input_name = self.session.get_inputs()[0].name
            self.input_shape = self.session.get_inputs()[0].shape
            self.model_loaded = True
        except (ImportError, Exception) as e:
            self.model_loaded = False
            self._load_error = str(e)


    def detect(self, rgb_image: np.ndarray) -> List[DetectedObject]:
        """
        Run YOLACT inference on an RGB image.
        
        Args:
            rgb_image: Input image (H x W x 3), BGR format.
            
        Returns:
            List of DetectedObject with masks and 2D bounding boxes.
        """
        if not self.model_loaded:
            return []

        h, w = rgb_image.shape[:2]
        
        # Preprocess: resize, normalize, transpose to NCHW
        input_h, input_w = self.input_shape[2], self.input_shape[3]
        resized = cv2.resize(rgb_image, (input_w, input_h))
        blob = resized.astype(np.float32) / 255.0
        blob = blob.transpose(2, 0, 1)[np.newaxis, ...]  # (1, 3, H, W)

        # Run inference
        outputs = self.session.run(None, {self.input_name: blob})
        
        # Parse outputs: [boxes, classes, scores, masks]
        # Output format depends on the exported ONNX model structure
        boxes = outputs[0][0]      # (N, 4) normalized [x1, y1, x2, y2]
        classes = outputs[1][0]    # (N,) class indices
        scores = outputs[2][0]     # (N,) confidence scores
        masks = outputs[3][0]      # (N, H, W) binary masks

        detections = []
        for i in range(len(scores)):
            if scores[i] < self.confidence_threshold:
                continue

            class_id = int(classes[i])
            if class_id >= len(self.class_names):
                continue

            # Scale bounding box to original image size
            x1 = int(boxes[i][0] * w)
            y1 = int(boxes[i][1] * h)
            x2 = int(boxes[i][2] * w)
            y2 = int(boxes[i][3] * h)

            # Resize mask to original image dimensions
            mask_resized = cv2.resize(
                masks[i], (w, h), interpolation=cv2.INTER_LINEAR
            )
            binary_mask = (mask_resized > 0.5).astype(np.uint8)

            detections.append(DetectedObject(
                class_name=self.class_names[class_id],
                class_id=class_id,
                confidence=float(scores[i]),
                mask=binary_mask,
                bbox_2d=(x1, y1, x2, y2)
            ))

        # Apply NMS on the final detections
        detections = self._nms(detections)
        return detections


    def _nms(self, detections: List[DetectedObject]) -> List[DetectedObject]:
        """Non-maximum suppression based on mask IoU."""
        if len(detections) <= 1:
            return detections

        # Sort by confidence (descending)
        detections.sort(key=lambda d: d.confidence, reverse=True)

        keep = []
        for i, det_i in enumerate(detections):
            suppressed = False
            for det_k in keep:
                # Compute mask IoU
                intersection = np.logical_and(det_i.mask, det_k.mask).sum()
                union = np.logical_or(det_i.mask, det_k.mask).sum()
                iou = intersection / max(union, 1)
                if iou > self.nms_threshold:
                    suppressed = True
                    break
            if not suppressed:
                keep.append(det_i)
        return keep



# ---------------------------------------------------------------------------
# YOLOE Zero-Shot Inference Wrapper (text-promptable, no training required)
# ---------------------------------------------------------------------------

class YoloeDetector:
    """
    Wrapper for YOLOE open-vocabulary instance segmentation.

    YOLOE is a zero-shot, text-promptable segmentation model: instead of
    training on a labeled dataset, you simply provide a list of object names
    (in plain English) and the model detects/segments those objects directly.

    This is ideal for quickly experimenting with a new set of tabletop objects.
    Specify as many object types as you expect on the table via `prompts`.

    Example prompts:
        ["cardboard box", "plastic envelope", "valve", "bottle", "mug"]

    Requires the `ultralytics` package:
        pip install ultralytics

    Note: Zero-shot accuracy is generally lower than a fine-tuned model.
    For production reliability, consider fine-tuning (see README).
    """

    def __init__(self, model_name: str, prompts: List[str],
                 confidence_threshold: float = 0.25,
                 use_gpu: bool = True):
        # Strip empty/whitespace prompts defensively
        self.prompts = [p.strip() for p in prompts if p and p.strip()]
        self.confidence_threshold = confidence_threshold
        self.use_gpu = use_gpu
        self.model_name = model_name
        self.model_loaded = False
        self._load_error = None

        self._load_model()

    @property
    def class_names(self) -> List[str]:
        """The active text prompts double as the class-name list."""
        return self.prompts

    def _load_model(self):
        """Load the YOLOE model and register the text prompts as classes."""
        if not self.prompts:
            self.model_loaded = False
            self._load_error = (
                'No prompts provided. Set yoloe_prompts to a non-empty list '
                'of object names (e.g. ["cardboard box", "valve"]).')
            return

        try:
            from ultralytics import YOLOE

            self.model = YOLOE(self.model_name)

            # Register the text prompts as the detection vocabulary.
            # This is what makes the model "see" exactly the objects we name.
            self.model.set_classes(
                self.prompts, self.model.get_text_pe(self.prompts))

            # Select compute device (GPU if requested and available)
            self.device = 'cuda' if self.use_gpu else 'cpu'
            try:
                self.model.to(self.device)
            except Exception:
                # Fall back to CPU if GPU placement fails
                self.device = 'cpu'

            self.model_loaded = True
        except Exception as e:
            self.model_loaded = False
            self._load_error = str(e)

    def detect(self, rgb_image: np.ndarray) -> List[DetectedObject]:
        """
        Run YOLOE inference on an RGB image.

        Args:
            rgb_image: Input image (H x W x 3), BGR format.

        Returns:
            List of DetectedObject with masks and 2D bounding boxes.
        """
        if not self.model_loaded:
            return []

        h, w = rgb_image.shape[:2]

        try:
            results = self.model.predict(
                rgb_image,
                conf=self.confidence_threshold,
                verbose=False,
                device=self.device,
            )
        except Exception:
            return []

        if not results:
            return []

        res = results[0]
        # No masks/boxes means nothing matched the prompts this frame
        if res.masks is None or res.boxes is None:
            return []

        masks_np = res.masks.data.cpu().numpy()       # (N, mh, mw)
        cls = res.boxes.cls.cpu().numpy().astype(int)  # (N,)
        conf = res.boxes.conf.cpu().numpy()            # (N,)
        xyxy = res.boxes.xyxy.cpu().numpy()            # (N, 4)

        detections = []
        for i in range(len(cls)):
            if conf[i] < self.confidence_threshold:
                continue

            class_id = int(cls[i])
            if class_id >= len(self.prompts):
                continue

            # Resize mask to original image dimensions if needed
            mask_i = masks_np[i]
            if mask_i.shape[:2] != (h, w):
                mask_i = cv2.resize(
                    mask_i, (w, h), interpolation=cv2.INTER_LINEAR)
            binary_mask = (mask_i > 0.5).astype(np.uint8)

            x1, y1, x2, y2 = xyxy[i].astype(int)

            detections.append(DetectedObject(
                class_name=self.prompts[class_id],
                class_id=class_id,
                confidence=float(conf[i]),
                mask=binary_mask,
                bbox_2d=(int(x1), int(y1), int(x2), int(y2))
            ))

        return detections


# ---------------------------------------------------------------------------
# Fallback: Color-based segmentation (when YOLACT model is unavailable)
# ---------------------------------------------------------------------------

class ColorSegmentationDetector:
    """
    Fallback detector using HSV color-based segmentation.
    
    This is used when no YOLACT ONNX model is available, providing basic
    object detection via color filtering. Useful for development, testing,
    and scenarios where training data is not yet available.
    """

    def __init__(self, class_names: List[str], 
                 color_ranges: Optional[dict] = None):
        self.class_names = class_names
        self.model_loaded = True  # Always "loaded"
        
        # Default color ranges (HSV) for common objects
        # Users should customize these in config
        self.color_ranges = color_ranges or {
            'target_object': {
                'lower': np.array([0, 100, 100]),
                'upper': np.array([15, 255, 255])
            },
            'obstacle': {
                'lower': np.array([20, 80, 80]),
                'upper': np.array([40, 255, 255])
            }
        }

    def detect(self, rgb_image: np.ndarray) -> List[DetectedObject]:
        """Detect objects using color segmentation."""
        hsv = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2HSV)
        detections = []

        for class_id, (class_name, ranges) in enumerate(
            self.color_ranges.items()
        ):
            lower = ranges['lower']
            upper = ranges['upper']
            mask = cv2.inRange(hsv, lower, upper)

            # Morphological operations to clean up
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

            # Find contours
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            for contour in contours:
                area = cv2.contourArea(contour)
                if area < 500:  # Minimum area threshold
                    continue

                x, y, w, h = cv2.boundingRect(contour)
                obj_mask = np.zeros_like(mask)
                cv2.drawContours(obj_mask, [contour], -1, 1, -1)

                detections.append(DetectedObject(
                    class_name=class_name,
                    class_id=class_id,
                    confidence=0.8,  # Pseudo-confidence
                    mask=obj_mask,
                    bbox_2d=(x, y, x + w, y + h)
                ))

        return detections



# ---------------------------------------------------------------------------
# 3D Geometry Processing (Paper Section C.2)
# ---------------------------------------------------------------------------

class PointCloudProcessor:
    """
    Processes detected object masks with depth data to compute 3D poses.
    
    Follows the pipeline from the paper:
      1. Element-wise multiply RGB+depth with detected mask -> object point cloud
      2. Plane segmentation to isolate upper face (filter camera noise)
      3. Map 2D mask vertices to 3D points in segmented point cloud
      4. Compute bounding box around detected object
      5. Position object frame on bounding box centroid, aligned with sides
    """

    def __init__(self, min_points: int = 50,
                 plane_distance_threshold: float = 0.01,
                 ransac_iterations: int = 100):
        self.min_points = min_points
        self.plane_distance_threshold = plane_distance_threshold
        self.ransac_iterations = ransac_iterations

    def generate_object_pointcloud(
        self, mask: np.ndarray, depth_image: np.ndarray,
        camera_intrinsics: dict
    ) -> Optional[np.ndarray]:
        """
        Generate a 3D point cloud for the masked region of the depth image.
        
        This implements the paper's approach of element-wise multiplying
        RGB and depth data with the detected mask to construct a point cloud.
        
        Args:
            mask: Binary mask (H x W) from YOLACT segmentation
            depth_image: Depth image (H x W), values in meters
            camera_intrinsics: dict with 'fx', 'fy', 'cx', 'cy'
            
        Returns:
            Nx3 numpy array of 3D points, or None if insufficient points.
        """
        fx = camera_intrinsics['fx']
        fy = camera_intrinsics['fy']
        cx = camera_intrinsics['cx']
        cy = camera_intrinsics['cy']

        # Get valid depth pixels within the mask
        mask_indices = np.where((mask > 0) & (depth_image > 0.01))
        
        if len(mask_indices[0]) < self.min_points:
            return None

        v_coords = mask_indices[0]  # rows (y)
        u_coords = mask_indices[1]  # cols (x)
        depths = depth_image[v_coords, u_coords]

        # Back-project to 3D using pinhole camera model
        x = (u_coords.astype(np.float64) - cx) * depths / fx
        y = (v_coords.astype(np.float64) - cy) * depths / fy
        z = depths.astype(np.float64)

        points = np.column_stack((x, y, z))

        # Filter statistical outliers (simple z-score approach)
        points = self._filter_outliers(points)

        if len(points) < self.min_points:
            return None

        return points


    def isolate_upper_face(self, points: np.ndarray) -> np.ndarray:
        """
        Isolate the upper face of the object using plane segmentation.
        
        From the paper: "Using a plane segmentation algorithm, the upper face
        is isolated in the point cloud to filter out the outliers caused by
        the camera noise and environment disturbances."
        
        Uses RANSAC to find the dominant horizontal plane (upper face),
        then keeps only inlier points for cleaner pose estimation.
        
        Args:
            points: Nx3 array of 3D points
            
        Returns:
            Filtered Nx3 array (upper face points only)
        """
        if len(points) < self.min_points:
            return points

        best_inliers = None
        best_count = 0

        for _ in range(self.ransac_iterations):
            # Sample 3 random points
            idx = np.random.choice(len(points), 3, replace=False)
            p1, p2, p3 = points[idx]

            # Compute plane normal
            v1 = p2 - p1
            v2 = p3 - p1
            normal = np.cross(v1, v2)
            norm_len = np.linalg.norm(normal)
            if norm_len < 1e-10:
                continue
            normal = normal / norm_len

            # Check if this is roughly horizontal (upper face)
            # In camera frame, the vertical direction depends on orientation
            # We look for the plane with highest Z inliers (closest to camera
            # for overhead, or use the plane with most points)
            d = -np.dot(normal, p1)
            distances = np.abs(np.dot(points, normal) + d)
            inliers = distances < self.plane_distance_threshold

            count = np.sum(inliers)
            if count > best_count:
                best_count = count
                best_inliers = inliers

        if best_inliers is not None and best_count >= self.min_points:
            return points[best_inliers]
        return points


    def compute_oriented_bounding_box(
        self, points: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute an oriented bounding box (OBB) for the object.
        
        From the paper: "From this data, it is possible to compute a bounding
        box around the detected object. Finally, the frame associated to the
        object is positioned on the bounding box centroid and aligned with
        its sides."
        
        Uses Z-aligned PCA (2D PCA in the XY plane) to find the principal
        axes, maintaining vertical alignment.
        
        Args:
            points: Nx3 array of 3D points (in robot base frame)
            
        Returns:
            Tuple of (position, orientation_quat, dimensions)
            - position: [x, y, z] centroid
            - orientation_quat: [x, y, z, w] quaternion
            - dimensions: [dx, dy, dz] bounding box extents
        """
        centroid = np.mean(points, axis=0)

        # Z-aligned PCA: only compute principal axes in XY plane
        points_2d = points[:, :2] - centroid[:2]
        
        # Covariance matrix in 2D
        cov = np.cov(points_2d.T)
        
        # Eigendecomposition
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        
        # Sort by eigenvalue (largest first)
        sort_idx = np.argsort(eigenvalues)[::-1]
        eigenvectors = eigenvectors[:, sort_idx]

        # Ensure right-handed frame
        if np.cross(eigenvectors[:, 0], eigenvectors[:, 1]) < 0:
            eigenvectors[:, 1] = -eigenvectors[:, 1]

        # Build 3D rotation matrix (Z-axis stays vertical)
        rotation_3d = np.eye(3)
        rotation_3d[:2, :2] = eigenvectors
        # Z-axis column stays [0, 0, 1]

        # Project points to PCA frame to get extents
        points_centered = points - centroid
        points_pca = points_centered @ rotation_3d

        mins = np.min(points_pca, axis=0)
        maxs = np.max(points_pca, axis=0)
        dimensions = maxs - mins

        # Refine centroid to geometric center of bounding box
        center_offset_pca = (mins + maxs) / 2.0
        position = centroid + rotation_3d @ center_offset_pca

        # Convert rotation matrix to quaternion
        orientation_quat = self._rotation_matrix_to_quaternion(rotation_3d)

        return position, orientation_quat, dimensions


    def _filter_outliers(self, points: np.ndarray, 
                         z_threshold: float = 2.0) -> np.ndarray:
        """Remove statistical outliers using z-score on distances from centroid."""
        if len(points) < 10:
            return points
        centroid = np.mean(points, axis=0)
        distances = np.linalg.norm(points - centroid, axis=1)
        mean_dist = np.mean(distances)
        std_dist = np.std(distances)
        if std_dist < 1e-10:
            return points
        z_scores = (distances - mean_dist) / std_dist
        return points[np.abs(z_scores) < z_threshold]

    @staticmethod
    def _rotation_matrix_to_quaternion(R: np.ndarray) -> np.ndarray:
        """Convert 3x3 rotation matrix to quaternion [x, y, z, w]."""
        trace = R[0, 0] + R[1, 1] + R[2, 2]
        
        if trace > 0:
            s = 0.5 / np.sqrt(trace + 1.0)
            w = 0.25 / s
            x = (R[2, 1] - R[1, 2]) * s
            y = (R[0, 2] - R[2, 0]) * s
            z = (R[1, 0] - R[0, 1]) * s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s

        return np.array([x, y, z, w])



# ---------------------------------------------------------------------------
# ROS2 Perception Node
# ---------------------------------------------------------------------------

class YolactPerceptionNode(Node):
    """
    ROS2 node implementing the YOLACT-based perception pipeline.
    
    Subscribes to:
      - RGB image topic (sensor_msgs/Image)
      - Depth image topic (sensor_msgs/Image)  
      - Camera info topic (sensor_msgs/CameraInfo)
    
    Publishes (same interfaces as tabletop_perception_node):
      - /perception/bounding_boxes (MarkerArray)
      - /perception/target_pose (PoseStamped)
      - /perception/detections_image (Image) - debug visualization
    """

    def __init__(self):
        super().__init__('yolact_perception_node')
        
        # Declare parameters
        self._declare_parameters()
        
        # Load parameters
        self._load_parameters()
        
        # Initialize components
        self.cv_bridge = CvBridge()
        self.pc_processor = PointCloudProcessor(
            min_points=self.min_cluster_points,
            plane_distance_threshold=self.plane_seg_threshold,
            ransac_iterations=self.ransac_iterations
        )
        
        # Initialize detector (YOLACT or fallback)
        self._init_detector()
        
        # TF2 for frame transformations
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        # Object tracking memory
        self.tracked_objects: List[TrackedObject] = []
        self.next_marker_id = 10
        self.lock = threading.Lock()
        
        # Camera intrinsics (updated from CameraInfo)
        self.camera_intrinsics = None
        
        # Image buffers (synchronized manually)
        self.latest_rgb = None
        self.latest_depth = None
        self.rgb_stamp = None
        self.depth_stamp = None


        # Setup QoS for sensor data
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )
        
        # Subscribers
        self.rgb_sub = self.create_subscription(
            Image, self.rgb_topic, self._rgb_callback, sensor_qos)
        self.depth_sub = self.create_subscription(
            Image, self.depth_topic, self._depth_callback, sensor_qos)
        self.camera_info_sub = self.create_subscription(
            CameraInfo, self.camera_info_topic, self._camera_info_callback, 10)
        
        # Publishers (same interface as existing node)
        self.bbox_pub = self.create_publisher(
            MarkerArray, 'perception/bounding_boxes', 10)
        self.target_pose_pub = self.create_publisher(
            PoseStamped, 'perception/target_pose', 10)
        self.debug_image_pub = self.create_publisher(
            Image, 'perception/detections_image', 10)
        
        # Processing timer (controlled rate)
        self.timer = self.create_timer(
            1.0 / self.processing_rate, self._process_frame)

        self.get_logger().info(
            f'Perception node initialized. '
            f'Detector: {type(self.detector).__name__}. '
            f'Rate: {self.processing_rate} Hz. '
            f'Target frame: {self.target_frame}'
        )


    def _declare_parameters(self):
        """Declare all ROS2 parameters."""
        # Detector backend selection: 'auto' | 'yolact' | 'yoloe' | 'color'
        #   'auto'   -> yoloe if backend set, else yolact if model_path set,
        #               else color fallback
        #   'yolact' -> custom-trained YOLACT ONNX model (needs model_path)
        #   'yoloe'  -> zero-shot text-promptable detection (needs yoloe_prompts)
        #   'color'  -> HSV color segmentation fallback (no model)
        self.declare_parameter('detector_backend', 'auto')

        # Model parameters (YOLACT)
        self.declare_parameter('model_path', '')
        self.declare_parameter('use_gpu', True)
        self.declare_parameter('confidence_threshold', 0.5)
        self.declare_parameter('nms_threshold', 0.5)

        # YOLOE zero-shot parameters
        # The model file (auto-downloaded by ultralytics on first use).
        self.declare_parameter('yoloe_model', 'yoloe-11s-seg.pt')
        # The list of object types expected on the table, in plain English.
        # Add as many as you like - each becomes a detectable class.
        self.declare_parameter('yoloe_prompts',
            ['cardboard box', 'plastic envelope', 'valve'])
        # YOLOE often works better with a lower confidence threshold than YOLACT.
        self.declare_parameter('yoloe_confidence_threshold', 0.25)

        # Object classes
        self.declare_parameter('class_names', ['target_object', 'obstacle'])
        self.declare_parameter('target_class_names', ['target_object'])
        
        # Topic parameters
        self.declare_parameter('rgb_topic', 
            '/camera_head_camera_rgbd/rgb/image_raw')
        self.declare_parameter('depth_topic',
            '/camera_head_camera_rgbd/depth/image_raw')
        self.declare_parameter('camera_info_topic',
            '/camera_head_camera_rgbd/depth/camera_info')
        
        # Frame parameters
        self.declare_parameter('target_frame', 'base_footprint')
        self.declare_parameter('camera_optical_frame', 
            'camera_head_camera_rgbd_depth_optical_frame')
        
        # Processing parameters
        self.declare_parameter('processing_rate', 5.0)
        self.declare_parameter('min_cluster_points', 50)
        self.declare_parameter('plane_seg_threshold', 0.01)
        self.declare_parameter('ransac_iterations', 100)
        self.declare_parameter('use_upper_face_isolation', True)
        
        # Tracking parameters
        self.declare_parameter('max_unseen_frames', 10)
        self.declare_parameter('matching_distance_threshold', 0.15)
        self.declare_parameter('dimension_hysteresis', True)

    def _load_parameters(self):
        """Load parameter values."""
        self.detector_backend = self.get_parameter('detector_backend').value
        self.model_path = self.get_parameter('model_path').value
        self.use_gpu = self.get_parameter('use_gpu').value
        self.confidence_threshold = self.get_parameter(
            'confidence_threshold').value
        self.nms_threshold = self.get_parameter('nms_threshold').value

        self.yoloe_model = self.get_parameter('yoloe_model').value
        self.yoloe_prompts = self.get_parameter('yoloe_prompts').value
        self.yoloe_confidence_threshold = self.get_parameter(
            'yoloe_confidence_threshold').value

        self.class_names = self.get_parameter('class_names').value
        self.target_class_names = self.get_parameter(
            'target_class_names').value
        
        self.rgb_topic = self.get_parameter('rgb_topic').value
        self.depth_topic = self.get_parameter('depth_topic').value
        self.camera_info_topic = self.get_parameter(
            'camera_info_topic').value
        
        self.target_frame = self.get_parameter('target_frame').value
        self.camera_optical_frame = self.get_parameter(
            'camera_optical_frame').value
        
        self.processing_rate = self.get_parameter('processing_rate').value
        self.min_cluster_points = self.get_parameter(
            'min_cluster_points').value
        self.plane_seg_threshold = self.get_parameter(
            'plane_seg_threshold').value
        self.ransac_iterations = self.get_parameter(
            'ransac_iterations').value
        self.use_upper_face = self.get_parameter(
            'use_upper_face_isolation').value
        
        self.max_unseen_frames = self.get_parameter(
            'max_unseen_frames').value
        self.matching_distance = self.get_parameter(
            'matching_distance_threshold').value
        self.dimension_hysteresis = self.get_parameter(
            'dimension_hysteresis').value


    def _init_detector(self):
        """
        Initialize the object detector based on the selected backend.

        Backends:
          'yoloe'  -> zero-shot text-promptable segmentation
          'yolact' -> custom-trained YOLACT ONNX model
          'color'  -> HSV color segmentation fallback
          'auto'   -> pick yolact if model_path is set, else color
        """
        backend = (self.detector_backend or 'auto').lower()

        if backend == 'yoloe':
            self._init_yoloe()
        elif backend == 'yolact':
            self._init_yolact()
        elif backend == 'color':
            self.detector = ColorSegmentationDetector(self.class_names)
            self.get_logger().info('Using color segmentation backend.')
        else:  # 'auto'
            if self.model_path and self.model_path != '':
                self._init_yolact()
            else:
                self.detector = ColorSegmentationDetector(self.class_names)
                self.get_logger().info(
                    'No model_path specified. '
                    'Using color segmentation fallback.')

        # Keep target classes meaningful for the active backend.
        # For YOLOE, the prompts ARE the class names.
        if isinstance(self.detector, YoloeDetector):
            self.class_names = self.detector.class_names

    def _init_yoloe(self):
        """Initialize the YOLOE zero-shot detector."""
        self.detector = YoloeDetector(
            model_name=self.yoloe_model,
            prompts=self.yoloe_prompts,
            confidence_threshold=self.yoloe_confidence_threshold,
            use_gpu=self.use_gpu,
        )
        if self.detector.model_loaded:
            self.get_logger().info(
                f'YOLOE zero-shot detector loaded '
                f'(model: {self.yoloe_model}). '
                f'Detecting object types: {self.detector.class_names}')
        else:
            self.get_logger().warn(
                f'Failed to load YOLOE: {self.detector._load_error}. '
                f'Falling back to color segmentation. '
                f'(Hint: `pip install ultralytics`)')
            self.detector = ColorSegmentationDetector(self.class_names)

    def _init_yolact(self):
        """Initialize the custom-trained YOLACT detector."""
        self.detector = YolactDetector(
            model_path=self.model_path,
            class_names=self.class_names,
            confidence_threshold=self.confidence_threshold,
            nms_threshold=self.nms_threshold,
            use_gpu=self.use_gpu
        )
        if self.detector.model_loaded:
            self.get_logger().info(
                f'YOLACT model loaded from: {self.model_path}')
        else:
            self.get_logger().warn(
                f'Failed to load YOLACT model: '
                f'{self.detector._load_error}. '
                f'Falling back to color segmentation.')
            self.detector = ColorSegmentationDetector(self.class_names)

    # ------------------------------------------------------------------
    # Subscriber Callbacks
    # ------------------------------------------------------------------

    def _rgb_callback(self, msg: Image):
        """Store latest RGB image."""
        try:
            self.latest_rgb = self.cv_bridge.imgmsg_to_cv2(msg, 'bgr8')
            self.rgb_stamp = msg.header.stamp
        except Exception as e:
            self.get_logger().error(f'RGB conversion error: {e}')

    def _depth_callback(self, msg: Image):
        """Store latest depth image."""
        try:
            # Handle different depth encodings
            if msg.encoding == '16UC1':
                depth = self.cv_bridge.imgmsg_to_cv2(msg, '16UC1')
                self.latest_depth = depth.astype(np.float64) / 1000.0
            elif msg.encoding == '32FC1':
                self.latest_depth = self.cv_bridge.imgmsg_to_cv2(
                    msg, '32FC1')
            else:
                self.latest_depth = self.cv_bridge.imgmsg_to_cv2(
                    msg, 'passthrough').astype(np.float64)
            self.depth_stamp = msg.header.stamp
        except Exception as e:
            self.get_logger().error(f'Depth conversion error: {e}')

    def _camera_info_callback(self, msg: CameraInfo):
        """Extract camera intrinsics from CameraInfo message."""
        if self.camera_intrinsics is None:
            self.camera_intrinsics = {
                'fx': msg.k[0],
                'fy': msg.k[4],
                'cx': msg.k[2],
                'cy': msg.k[5],
                'width': msg.width,
                'height': msg.height
            }
            self.get_logger().info(
                f'Camera intrinsics received: '
                f'fx={self.camera_intrinsics["fx"]:.1f}, '
                f'fy={self.camera_intrinsics["fy"]:.1f}, '
                f'cx={self.camera_intrinsics["cx"]:.1f}, '
                f'cy={self.camera_intrinsics["cy"]:.1f}')


    # ------------------------------------------------------------------
    # Main Processing Loop
    # ------------------------------------------------------------------

    def _process_frame(self):
        """Main processing callback - runs at configured rate."""
        # Check data availability
        if (self.latest_rgb is None or self.latest_depth is None 
                or self.camera_intrinsics is None):
            return

        rgb_image = self.latest_rgb.copy()
        depth_image = self.latest_depth.copy()

        # Get camera-to-base transform
        try:
            transform = self.tf_buffer.lookup_transform(
                self.target_frame, self.camera_optical_frame,
                rclpy.time.Time(), timeout=rclpy.duration.Duration(seconds=0.1)
            )
        except Exception as e:
            self.get_logger().warn_once(
                f'Cannot get TF {self.camera_optical_frame} -> '
                f'{self.target_frame}: {e}')
            return

        # ---- STEP 1: Object detection/segmentation (Paper C.1) ----
        detections = self.detector.detect(rgb_image)

        if not detections:
            self._handle_no_detections()
            return

        # ---- STEP 2: Generate 3D point clouds per object (Paper C.2) ----
        for det in detections:
            points_camera = self.pc_processor.generate_object_pointcloud(
                det.mask, depth_image, self.camera_intrinsics
            )
            if points_camera is None:
                continue

            # Apply upper face isolation (RANSAC plane segmentation)
            if self.use_upper_face:
                points_camera = self.pc_processor.isolate_upper_face(
                    points_camera)

            # Transform points to robot base frame
            points_base = self._transform_points(points_camera, transform)
            if points_base is None or len(points_base) < self.min_cluster_points:
                continue

            det.point_cloud = points_base

            # ---- STEP 3: Compute OBB and pose (Paper C.2) ----
            position, orientation, dimensions = \
                self.pc_processor.compute_oriented_bounding_box(points_base)
            det.position = position
            det.orientation = orientation
            det.dimensions = dimensions

        # ---- STEP 4: Update tracking memory ----
        self._update_tracking(detections)

        # ---- STEP 5: Publish results ----
        self._publish_results()

        # ---- STEP 6: Publish debug visualization ----
        if self.debug_image_pub.get_subscription_count() > 0:
            self._publish_debug_image(rgb_image, detections)


    # ------------------------------------------------------------------
    # Coordinate Transformation
    # ------------------------------------------------------------------

    def _transform_points(self, points: np.ndarray,
                          transform: TransformStamped) -> Optional[np.ndarray]:
        """Transform 3D points from camera frame to target frame."""
        t = transform.transform.translation
        q = transform.transform.rotation
        
        # Quaternion to rotation matrix
        qx, qy, qz, qw = q.x, q.y, q.z, q.w
        R = np.array([
            [1 - 2*(qy**2 + qz**2), 2*(qx*qy - qz*qw), 2*(qx*qz + qy*qw)],
            [2*(qx*qy + qz*qw), 1 - 2*(qx**2 + qz**2), 2*(qy*qz - qx*qw)],
            [2*(qx*qz - qy*qw), 2*(qy*qz + qx*qw), 1 - 2*(qx**2 + qy**2)]
        ])
        translation = np.array([t.x, t.y, t.z])

        # Apply transformation: p_base = R * p_camera + t
        points_transformed = (R @ points.T).T + translation
        return points_transformed

    # ------------------------------------------------------------------
    # Object Tracking (Memory/Hysteresis)
    # ------------------------------------------------------------------

    def _update_tracking(self, detections: List[DetectedObject]):
        """Update tracked objects with new detections."""
        with self.lock:
            # Reset matching flags
            for obj in self.tracked_objects:
                obj.matched_this_frame = False

            # Match new detections to tracked objects
            for det in detections:
                if det.position is None:
                    continue

                best_match = None
                min_dist = float('inf')

                for obj in self.tracked_objects:
                    dist = np.linalg.norm(obj.position - det.position)
                    if dist < min_dist and dist < self.matching_distance:
                        min_dist = dist
                        best_match = obj

                if best_match is not None:
                    # Update existing tracked object
                    best_match.position = det.position
                    best_match.orientation = det.orientation
                    best_match.confidence = det.confidence
                    best_match.class_name = det.class_name
                    best_match.class_id = det.class_id
                    best_match.frames_unseen = 0
                    best_match.matched_this_frame = True

                    # Dimension hysteresis: only grow, never shrink
                    if self.dimension_hysteresis:
                        best_match.dimensions = np.maximum(
                            best_match.dimensions, det.dimensions)
                    else:
                        best_match.dimensions = det.dimensions
                else:
                    # Create new tracked object
                    new_obj = TrackedObject(
                        obj_id=self.next_marker_id,
                        class_name=det.class_name,
                        class_id=det.class_id,
                        position=det.position,
                        orientation=det.orientation,
                        dimensions=det.dimensions,
                        confidence=det.confidence,
                        is_target=(det.class_name in self.target_class_names)
                    )
                    self.tracked_objects.append(new_obj)
                    self.next_marker_id += 1

            # Update unseen counters and remove stale objects
            self.tracked_objects = [
                obj for obj in self.tracked_objects
                if obj.matched_this_frame or 
                   obj.frames_unseen < self.max_unseen_frames
            ]
            for obj in self.tracked_objects:
                if not obj.matched_this_frame:
                    obj.frames_unseen += 1


    def _handle_no_detections(self):
        """Handle frames with no detections (update unseen counters)."""
        with self.lock:
            for obj in self.tracked_objects:
                obj.matched_this_frame = False
                obj.frames_unseen += 1
            self.tracked_objects = [
                obj for obj in self.tracked_objects
                if obj.frames_unseen < self.max_unseen_frames
            ]
        self._publish_results()

    # ------------------------------------------------------------------
    # Publishing
    # ------------------------------------------------------------------

    def _publish_results(self):
        """Publish bounding boxes and target pose."""
        marker_array = MarkerArray()
        primary_target_published = False
        now = self.get_clock().now().to_msg()

        with self.lock:
            for obj in self.tracked_objects:
                # Determine namespace based on classification
                if obj.is_target:
                    ns = 'target_obb'
                    r, g, b = 1.0, 0.0, 0.0
                else:
                    ns = 'obstacle_obb'
                    r, g, b = 1.0, 0.5, 0.0

                marker = self._create_obb_marker(
                    obj, ns, r, g, b, now)
                marker_array.markers.append(marker)

                # Publish target pose for ProDMP attractor
                if (obj.is_target and not primary_target_published 
                        and obj.frames_unseen == 0):
                    pose_msg = PoseStamped()
                    pose_msg.header.frame_id = self.target_frame
                    pose_msg.header.stamp = now

                    pose_msg.pose.position.x = float(obj.position[0])
                    pose_msg.pose.position.y = float(obj.position[1])
                    pose_msg.pose.position.z = float(obj.position[2])

                    pose_msg.pose.orientation.x = float(obj.orientation[0])
                    pose_msg.pose.orientation.y = float(obj.orientation[1])
                    pose_msg.pose.orientation.z = float(obj.orientation[2])
                    pose_msg.pose.orientation.w = float(obj.orientation[3])

                    self.target_pose_pub.publish(pose_msg)
                    primary_target_published = True

            # Publish delete markers for removed objects
            # (handled by the tracking cleanup)

        self.bbox_pub.publish(marker_array)


    def _create_obb_marker(self, obj: TrackedObject, ns: str,
                           r: float, g: float, b: float,
                           stamp) -> Marker:
        """Create a visualization marker for an oriented bounding box."""
        marker = Marker()
        marker.header.frame_id = self.target_frame
        marker.header.stamp = stamp
        marker.ns = ns
        marker.id = obj.obj_id
        marker.type = Marker.CUBE
        marker.action = Marker.ADD

        marker.pose.position.x = float(obj.position[0])
        marker.pose.position.y = float(obj.position[1])
        marker.pose.position.z = float(obj.position[2])

        marker.pose.orientation.x = float(obj.orientation[0])
        marker.pose.orientation.y = float(obj.orientation[1])
        marker.pose.orientation.z = float(obj.orientation[2])
        marker.pose.orientation.w = float(obj.orientation[3])

        padding = 0.005
        marker.scale.x = max(float(obj.dimensions[0]) + padding, 0.01)
        marker.scale.y = max(float(obj.dimensions[1]) + padding, 0.01)
        marker.scale.z = max(float(obj.dimensions[2]) + padding, 0.01)

        marker.color.r = r
        marker.color.g = g
        marker.color.b = b
        marker.color.a = 0.5

        # Auto-expire markers after 2 seconds if not refreshed
        marker.lifetime.sec = 2
        return marker

    def _publish_debug_image(self, rgb_image: np.ndarray,
                             detections: List[DetectedObject]):
        """Publish annotated image with detection overlays."""
        debug_img = rgb_image.copy()

        for det in detections:
            # Draw mask overlay
            color = (0, 255, 0) if det.class_name in self.target_class_names \
                else (0, 165, 255)
            mask_overlay = debug_img.copy()
            mask_overlay[det.mask > 0] = color
            cv2.addWeighted(mask_overlay, 0.3, debug_img, 0.7, 0, debug_img)

            # Draw bounding box
            x1, y1, x2, y2 = det.bbox_2d
            cv2.rectangle(debug_img, (x1, y1), (x2, y2), color, 2)

            # Draw label
            label = f'{det.class_name}: {det.confidence:.2f}'
            cv2.putText(debug_img, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        try:
            msg = self.cv_bridge.cv2_to_imgmsg(debug_img, 'bgr8')
            self.debug_image_pub.publish(msg)
        except Exception as e:
            self.get_logger().error(f'Debug image publish error: {e}')



# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = YolactPerceptionNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
