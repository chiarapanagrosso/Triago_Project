"""Publish optical-frame viewpoint targets for the QP soft head-tracking task."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.duration import Duration
from rclpy.node import Node
from tf2_ros import Buffer, TransformException, TransformListener

from triago_perception.head_motion_geometry import pose_components, transform_matrix


class HeadMotionManager:
    """Bridge table-explorer optical poses to the QP head-tracking objective.

    The QP remains the sole producer of head joint-velocity commands.  This class
    only publishes an absolute camera-optical-frame pose and evaluates convergence
    from live TF.  The existing method names are retained so the world-explorer
    state machine does not need a controller-switching compatibility fork.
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
        self._waiting_for_qp_reported = False
        self._tracking_reported = False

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
    def initial_world_ee(self) -> Optional[np.ndarray]:
        """Compatibility property containing the initial optical, not TSID EE, pose."""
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
        self._node.get_logger().info(
            "HeadMotionManager ready for QP soft optical-frame tracking: "
            f"'{self._world_frame}' -> '{self._optical_frame}'."
        )
        return True

    def request_cartesian_control(self) -> bool:
        """Compatibility hook: wait for the QP target subscriber, never switch controllers."""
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

    def request_joint_control(self) -> bool:
        """Compatibility hook; QP joint-velocity ownership was never relinquished."""
        self._desired_world_optical = None
        return True

    def command_optical_pose(self, desired_world_optical: np.ndarray) -> None:
        self._publish_target(desired_world_optical)

    def command_ee_pose(self, desired_world_ee: np.ndarray) -> None:
        """Compatibility alias used for return-home; the matrix is an optical pose."""
        self._publish_target(desired_world_ee)

    def target_reached(self) -> bool:
        desired = self._desired_world_optical
        if desired is None:
            return False
        current = self._current_world_optical(timeout_seconds=0.05)
        if current is None:
            return False

        position_error = float(np.linalg.norm(current[:3, 3] - desired[:3, 3]))
        relative_rotation = desired[:3, :3] @ current[:3, :3].T
        cosine = float(
            np.clip((np.trace(relative_rotation) - 1.0) * 0.5, -1.0, 1.0)
        )
        orientation_error = abs(math.acos(cosine))
        return (
            position_error <= self._position_tolerance
            and orientation_error <= self._orientation_tolerance
        )

    def stop(self) -> None:
        """Clear the local target; QP deactivation follows the owner heartbeat."""
        self._desired_world_optical = None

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
