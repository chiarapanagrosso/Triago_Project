"""Own Cartesian head motion, TF compensation, and ros2_control switching."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import rclpy
from controller_manager_msgs.srv import SwitchController
from geometry_msgs.msg import Pose
from rclpy.duration import Duration
from rclpy.node import Node
from tf2_ros import Buffer, TransformException, TransformListener
from tsid_controller_msgs.msg import EePos

from triago_perception.head_motion_geometry import (
    desired_ee_pose,
    pose_components,
    transform_matrix,
)


class HeadMotionManager:
    """Convert optical targets to EE commands and coordinate controller ownership."""

    def __init__(self, node: Node) -> None:
        self._node = node
        self._world_frame = str(node.get_parameter("world_frame").value)
        self._ee_frame = str(node.get_parameter("controlled_ee_frame").value)
        self._optical_frame = str(node.get_parameter("camera_optical_frame").value)
        self._cartesian_controller = str(node.get_parameter("cartesian_controller").value)
        self._joint_controller = str(node.get_parameter("joint_velocity_controller").value)
        pose_topic = str(node.get_parameter("cartesian_pose_command_topic").value)
        feedback_topic = str(node.get_parameter("cartesian_pose_feedback_topic").value)
        switch_service = str(node.get_parameter("switch_controller_service").value)
        self._position_tolerance = float(
            node.get_parameter("cartesian_position_tolerance_m").value
        )
        self._orientation_tolerance = float(
            node.get_parameter("cartesian_orientation_tolerance_rad").value
        )

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, node, spin_thread=False)
        self._pose_pub = node.create_publisher(EePos, pose_topic, 10)
        self._pose_sub = node.create_subscription(
            Pose, feedback_topic, self._pose_callback, 20
        )
        self._switch_client = node.create_client(SwitchController, switch_service)

        self._ee_to_optical: Optional[np.ndarray] = None
        self._initial_world_ee: Optional[np.ndarray] = None
        self._diagnostic_feedback_world_ee: Optional[np.ndarray] = None
        self._desired_world_ee: Optional[np.ndarray] = None
        self._switch_future = None
        self._switch_target: Optional[str] = None
        self._invalid_feedback_reported = False

    @property
    def ready(self) -> bool:
        return self._ee_to_optical is not None and self._initial_world_ee is not None

    @property
    def initial_world_ee(self) -> Optional[np.ndarray]:
        return None if self._initial_world_ee is None else self._initial_world_ee.copy()

    def initialize_from_tf(self) -> bool:
        """Resolve the fixed camera extrinsic and save the initial EE pose."""
        if self.ready:
            return True
        try:
            ee_to_optical = self._tf_buffer.lookup_transform(
                self._ee_frame,
                self._optical_frame,
                rclpy.time.Time(),
                timeout=Duration(seconds=0.2),
            )
            world_to_ee = self._tf_buffer.lookup_transform(
                self._world_frame,
                self._ee_frame,
                rclpy.time.Time(),
                timeout=Duration(seconds=0.2),
            )
        except TransformException as error:
            self._node.get_logger().warn(
                f"Waiting for TF {self._ee_frame} -> {self._optical_frame} and "
                f"{self._world_frame} -> {self._ee_frame}: {error}",
                throttle_duration_sec=3.0,
            )
            return False

        self._ee_to_optical = self._transform_stamped_to_matrix(ee_to_optical)
        self._initial_world_ee = self._transform_stamped_to_matrix(world_to_ee)
        self._node.get_logger().info(
            f"HeadMotionManager ready: controlled EE '{self._ee_frame}', "
            f"optical frame '{self._optical_frame}', world frame '{self._world_frame}'."
        )
        return True

    def request_cartesian_control(self) -> bool:
        return self._request_switch(self._cartesian_controller, self._joint_controller)

    def request_joint_control(self) -> bool:
        return self._request_switch(self._joint_controller, self._cartesian_controller)

    def command_optical_pose(self, desired_world_optical: np.ndarray) -> None:
        if self._ee_to_optical is None:
            raise RuntimeError("HeadMotionManager is not initialized from TF")
        self.command_ee_pose(
            desired_ee_pose(desired_world_optical, self._ee_to_optical)
        )

    def command_ee_pose(self, desired_world_ee: np.ndarray) -> None:
        """Publish an absolute target immediately; no feedback handshake is required."""
        translation, quaternion = pose_components(desired_world_ee)
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = [
            float(value) for value in translation
        ]
        (
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        ) = [float(value) for value in quaternion]

        message = EePos()
        message.ee_name = [self._ee_frame]
        message.desired_pose = [pose]
        self._pose_pub.publish(message)
        self._desired_world_ee = np.asarray(desired_world_ee, dtype=float).copy()

    def target_reached(self) -> bool:
        """Evaluate convergence from live robot TF, not controller diagnostics."""
        if self._desired_world_ee is None:
            return False

        try:
            current_tf = self._tf_buffer.lookup_transform(
                self._world_frame,
                self._ee_frame,
                rclpy.time.Time(),
                timeout=Duration(seconds=0.05),
            )
        except TransformException as error:
            self._node.get_logger().warn(
                f"Waiting for live TF {self._world_frame} -> {self._ee_frame} "
                f"while checking Cartesian target: {error}",
                throttle_duration_sec=3.0,
            )
            return False

        current_world_ee = self._transform_stamped_to_matrix(current_tf)
        position_error = float(
            np.linalg.norm(
                current_world_ee[:3, 3] - self._desired_world_ee[:3, 3]
            )
        )
        relative_rotation = (
            self._desired_world_ee[:3, :3].T @ current_world_ee[:3, :3]
        )
        cosine = float(
            np.clip((np.trace(relative_rotation) - 1.0) * 0.5, -1.0, 1.0)
        )
        orientation_error = abs(math.acos(cosine))
        return (
            position_error <= self._position_tolerance
            and orientation_error <= self._orientation_tolerance
        )

    def _pose_callback(self, message: Pose) -> None:
        """Keep valid controller feedback for diagnostics, but never depend on it."""
        translation = np.asarray(
            [message.position.x, message.position.y, message.position.z], dtype=float
        )
        quaternion = np.asarray(
            [
                message.orientation.x,
                message.orientation.y,
                message.orientation.z,
                message.orientation.w,
            ],
            dtype=float,
        )

        if not np.all(np.isfinite(translation)) or not np.all(np.isfinite(quaternion)):
            if not self._invalid_feedback_reported:
                self._node.get_logger().warn(
                    "Cartesian controller current_position is non-finite; "
                    "ignoring it and using live TF for convergence checks."
                )
                self._invalid_feedback_reported = True
            return

        quaternion_norm = float(np.linalg.norm(quaternion))
        if quaternion_norm <= 1.0e-12:
            return

        self._diagnostic_feedback_world_ee = transform_matrix(
            translation, quaternion
        )
        if self._invalid_feedback_reported:
            self._node.get_logger().info(
                "Cartesian controller current_position became valid; TF remains the "
                "authoritative convergence source."
            )
            self._invalid_feedback_reported = False

    def _request_switch(self, activate: str, deactivate: str) -> bool:
        if self._switch_future is None:
            if not self._switch_client.service_is_ready():
                self._switch_client.wait_for_service(timeout_sec=0.0)
                return False
            request = SwitchController.Request()
            request.activate_controllers = [activate]
            request.deactivate_controllers = [deactivate]
            request.strictness = 2
            request.activate_asap = True
            request.timeout.sec = 5
            self._switch_future = self._switch_client.call_async(request)
            self._switch_target = activate
            self._node.get_logger().info(
                f"Switching head control: deactivate '{deactivate}', "
                f"activate '{activate}'."
            )
            return False

        if not self._switch_future.done():
            return False

        response = self._switch_future.result()
        target = self._switch_target
        self._switch_future = None
        self._switch_target = None
        if response is None or not response.ok:
            raise RuntimeError(f"Failed to switch head controller to '{target}'")
        self._node.get_logger().info(f"Head controller '{target}' is active.")
        return True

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
