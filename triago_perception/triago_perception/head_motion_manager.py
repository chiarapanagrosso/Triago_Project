"""Publish optical-frame viewpoint targets for the QP soft head-tracking task."""

from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.duration import Duration
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
from tf2_ros import Buffer, TransformException, TransformListener

from triago_perception.head_motion_geometry import pose_components, transform_matrix


class HeadMotionManager:
    """Bridge table-explorer optical poses to the QP head-tracking objective.

    The QP remains the sole producer of head joint-velocity commands. This class
    only publishes an absolute camera-optical-frame pose and evaluates convergence
    from live TF.
    """

    def __init__(self, node: Node) -> None:
        self._node = node
        self._world_frame = str(node.get_parameter("world_frame").value)
        self._optical_frame = str(node.get_parameter("camera_optical_frame").value)
        self._position_tolerance = float(
            node.get_parameter("cartesian_position_tolerance_m").value
        )
        self._orientation_tolerance = float(
            node.get_parameter("cartesian_orientation_tolerance_rad").value
        )
        target_topic = str(
            self._parameter("qp_head_target_topic", "/qp/head_tracking/target")
        )

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, node, spin_thread=False)
        self._target_pub = node.create_publisher(PoseStamped, target_topic, 10)

        self._initial_world_optical: Optional[np.ndarray] = None
        self._desired_world_optical: Optional[np.ndarray] = None
        self._last_current_world_optical: Optional[np.ndarray] = None
        self._last_position_error_m = math.nan
        self._last_orientation_error_rad = math.nan
        self._qp_debug = [math.nan] * 7
        self._qp_debug_receipt_s: Optional[float] = None
        self._qp_head_command_norm = math.nan
        self._qp_head_command_receipt_s: Optional[float] = None
        self._waiting_for_qp_reported = False
        self._tracking_reported = False

        qp_debug_topic = str(
            self._parameter("qp_head_debug_topic", "/qp_debug/head_tracking")
        )
        self._qp_debug_subscription = node.create_subscription(
            Float64MultiArray, qp_debug_topic, self._qp_debug_callback, 10
        )
        qp_command_topic = str(
            self._parameter(
                "qp_head_command_topic",
                "/arm_head_joint_space_controller_vel/joint_velocity_cmd",
            )
        )
        self._qp_head_command_subscription = node.create_subscription(
            Float64MultiArray,
            qp_command_topic,
            self._qp_head_command_callback,
            10,
        )

        node.get_logger().info(
            "QP head-target interface: "
            f"topic='{target_topic}', type='geometry_msgs/msg/PoseStamped', "
            f"target_frame='{self._world_frame}', controlled_frame='{self._optical_frame}'."
        )

    def _parameter(self, name: str, default):
        if not self._node.has_parameter(name):
            self._node.declare_parameter(name, default)
        return self._node.get_parameter(name).value

    @property
    def ready(self) -> bool:
        return self._initial_world_optical is not None

    @property
    def initial_world_optical(self) -> Optional[np.ndarray]:
        """Return the optical pose captured before exploration."""
        return (
            None
            if self._initial_world_optical is None
            else self._initial_world_optical.copy()
        )

    def initialize_from_tf(self) -> bool:
        """Capture the initial optical pose used as the final return-home target."""
        if self.ready:
            return True
        current = self._current_world_optical(timeout_seconds=0.2)
        if current is None:
            return False
        self._initial_world_optical = current
        self._last_current_world_optical = current.copy()
        self._node.get_logger().info(
            "HeadMotionManager ready for QP soft optical-frame tracking: "
            f"'{self._world_frame}' -> '{self._optical_frame}'."
        )
        return True

    def wait_for_qp(self) -> bool:
        """Wait until the QP head-tracking target subscriber is available."""
        if self._target_pub.get_subscription_count() < 1:
            if not self._waiting_for_qp_reported:
                self._node.get_logger().warn(
                    "Waiting for the QP subscriber on /qp/head_tracking/target; "
                    "the head joint-velocity controller remains active."
                )
                self._waiting_for_qp_reported = True
            return False
        if not self._tracking_reported:
            self._node.get_logger().info(
                "QP soft head tracking is available. Keeping "
                "'arm_head_joint_space_controller_vel' active; no Cartesian "
                "controller switch is performed."
            )
            self._tracking_reported = True
        self._waiting_for_qp_reported = False
        return True

    def release(self) -> None:
        """Clear the local target after lifecycle ownership returns to the QP."""
        self._desired_world_optical = None

    def command_optical_pose(self, desired_world_optical: np.ndarray) -> None:
        self._publish_target(desired_world_optical)

    def hold_current_pose(self) -> Optional[np.ndarray]:
        """Turn the best live camera pose into a stationary QP target.

        This is the graceful fallback when safety constraints prevent the QP
        from reaching the preferred viewpoint.  The QP keeps ownership, but it
        no longer tries to make progress toward an infeasible target.
        """

        current = self._current_world_optical(timeout_seconds=0.1)
        if current is None and self._last_current_world_optical is not None:
            current = self._last_current_world_optical.copy()
        if current is None:
            return None
        self._last_current_world_optical = current.copy()
        self._publish_target(current)
        return current.copy()

    def target_reached(self) -> bool:
        desired = self._desired_world_optical
        if desired is None:
            return False
        current = self._current_world_optical(timeout_seconds=0.05)
        if current is None:
            return False

        self._last_current_world_optical = current.copy()
        position_error = float(np.linalg.norm(current[:3, 3] - desired[:3, 3]))
        relative_rotation = desired[:3, :3] @ current[:3, :3].T
        cosine = float(
            np.clip((np.trace(relative_rotation) - 1.0) * 0.5, -1.0, 1.0)
        )
        orientation_error = abs(math.acos(cosine))
        self._last_position_error_m = position_error
        self._last_orientation_error_rad = orientation_error
        return (
            position_error <= self._position_tolerance
            and orientation_error <= self._orientation_tolerance
        )

    def diagnostics(self) -> dict:
        """Return JSON-serializable motion/QP state for the explorer plotter."""

        qp_age = (
            None
            if self._qp_debug_receipt_s is None
            else max(0.0, time.monotonic() - self._qp_debug_receipt_s)
        )
        command_age = (
            None
            if self._qp_head_command_receipt_s is None
            else max(0.0, time.monotonic() - self._qp_head_command_receipt_s)
        )
        return {
            "desired_pose": self._matrix_or_none(self._desired_world_optical),
            "current_pose": self._matrix_or_none(self._last_current_world_optical),
            "position_error_m": self._finite_or_none(self._last_position_error_m),
            "orientation_error_rad": self._finite_or_none(
                self._last_orientation_error_rad
            ),
            "qp": {
                "active": self._finite_or_none(self._qp_debug[0]),
                "position_error_m": self._finite_or_none(self._qp_debug[1]),
                "orientation_error_rad": self._finite_or_none(self._qp_debug[2]),
                "position_slack": self._finite_or_none(self._qp_debug[3]),
                "orientation_slack": self._finite_or_none(self._qp_debug[4]),
                "explorer_owns_head": self._finite_or_none(self._qp_debug[5]),
                "vision_cbf_active": self._finite_or_none(self._qp_debug[6]),
                "age_s": qp_age,
                "head_command_norm": self._finite_or_none(
                    self._qp_head_command_norm
                ),
                "head_command_age_s": command_age,
            },
        }

    def _qp_debug_callback(self, message: Float64MultiArray) -> None:
        values = list(message.data[:7])
        values.extend([math.nan] * (7 - len(values)))
        self._qp_debug = [float(value) for value in values]
        self._qp_debug_receipt_s = time.monotonic()

    def _qp_head_command_callback(self, message: Float64MultiArray) -> None:
        values = np.asarray(message.data, dtype=float)
        self._qp_head_command_norm = (
            float(np.linalg.norm(values))
            if values.size > 0 and np.all(np.isfinite(values))
            else math.nan
        )
        self._qp_head_command_receipt_s = time.monotonic()

    @staticmethod
    def _finite_or_none(value: float):
        return float(value) if math.isfinite(float(value)) else None

    @staticmethod
    def _matrix_or_none(matrix: Optional[np.ndarray]):
        return None if matrix is None else np.asarray(matrix, dtype=float).tolist()

    def _publish_target(self, desired_world_optical: np.ndarray) -> None:
        desired = np.asarray(desired_world_optical, dtype=float)
        if desired.shape != (4, 4) or not np.all(np.isfinite(desired)):
            raise ValueError("desired_world_optical must be a finite 4x4 transform")

        translation, quaternion = pose_components(desired)
        message = PoseStamped()
        message.header.stamp = self._node.get_clock().now().to_msg()
        message.header.frame_id = self._world_frame
        message.pose.position.x, message.pose.position.y, message.pose.position.z = [
            float(value) for value in translation
        ]
        (
            message.pose.orientation.x,
            message.pose.orientation.y,
            message.pose.orientation.z,
            message.pose.orientation.w,
        ) = [float(value) for value in quaternion]
        self._target_pub.publish(message)
        self._desired_world_optical = desired.copy()

    def _current_world_optical(self, timeout_seconds: float) -> Optional[np.ndarray]:
        try:
            transform = self._tf_buffer.lookup_transform(
                self._world_frame,
                self._optical_frame,
                rclpy.time.Time(),
                timeout=Duration(seconds=timeout_seconds),
            )
        except TransformException as error:
            self._node.get_logger().warn(
                f"Waiting for live TF {self._world_frame} -> {self._optical_frame}: "
                f"{error}",
                throttle_duration_sec=3.0,
            )
            return None
        return self._transform_stamped_to_matrix(transform)

    @staticmethod
    def _transform_stamped_to_matrix(message) -> np.ndarray:
        transform = message.transform
        return transform_matrix(
            [
                transform.translation.x,
                transform.translation.y,
                transform.translation.z,
            ],
            [
                transform.rotation.x,
                transform.rotation.y,
                transform.rotation.z,
                transform.rotation.w,
            ],
        )
