"""Own bounded Cartesian-velocity head motion and ros2_control switching."""

from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np
import rclpy
from controller_manager_msgs.srv import SwitchController
from geometry_msgs.msg import Twist
from rclpy.duration import Duration
from rclpy.node import Node
from rosidl_runtime_py.utilities import get_message
from tf2_ros import Buffer, TransformException, TransformListener

from triago_perception.head_motion_geometry import desired_ee_pose, transform_matrix


class HeadMotionManager:
    """Track Cartesian EE pose targets with bounded world-frame velocity commands."""

    def __init__(self, node: Node) -> None:
        self._node = node
        self._world_frame = str(node.get_parameter("world_frame").value)
        self._ee_frame = str(node.get_parameter("controlled_ee_frame").value)
        self._optical_frame = str(node.get_parameter("camera_optical_frame").value)
        self._cartesian_controller = str(node.get_parameter("cartesian_controller").value)
        self._joint_controller = str(node.get_parameter("joint_velocity_controller").value)
        command_topic = str(node.get_parameter("cartesian_velocity_command_topic").value)
        message_type_name = str(node.get_parameter("cartesian_velocity_message_type").value)
        switch_service = str(node.get_parameter("switch_controller_service").value)

        self._position_tolerance = float(node.get_parameter("cartesian_position_tolerance_m").value)
        self._orientation_tolerance = float(node.get_parameter("cartesian_orientation_tolerance_rad").value)
        self._linear_gain = float(node.get_parameter("cartesian_linear_gain").value)
        self._angular_gain = float(node.get_parameter("cartesian_angular_gain").value)
        self._max_linear_speed = float(node.get_parameter("maximum_linear_velocity_m_s").value)
        self._max_angular_speed = float(node.get_parameter("maximum_angular_velocity_rad_s").value)
        self._max_linear_acceleration = float(node.get_parameter("maximum_linear_acceleration_m_s2").value)
        self._max_angular_acceleration = float(node.get_parameter("maximum_angular_acceleration_rad_s2").value)

        if min(
            self._linear_gain,
            self._angular_gain,
            self._max_linear_speed,
            self._max_angular_speed,
            self._max_linear_acceleration,
            self._max_angular_acceleration,
        ) <= 0.0:
            raise ValueError("Cartesian velocity gains and limits must be positive")

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, node, spin_thread=False)
        try:
            self._velocity_message_type = get_message(message_type_name)
        except (AttributeError, ModuleNotFoundError, ValueError) as error:
            raise RuntimeError(
                f"Cannot load Cartesian velocity message type '{message_type_name}': {error}"
            ) from error
        self._velocity_pub = node.create_publisher(
            self._velocity_message_type, command_topic, 10
        )
        self._switch_client = node.create_client(SwitchController, switch_service)

        self._ee_to_optical: Optional[np.ndarray] = None
        self._initial_world_ee: Optional[np.ndarray] = None
        self._desired_world_ee: Optional[np.ndarray] = None
        self._last_command = np.zeros(6, dtype=float)
        self._last_command_time: Optional[float] = None
        self._switch_future = None
        self._switch_target: Optional[str] = None

    @property
    def ready(self) -> bool:
        return self._ee_to_optical is not None and self._initial_world_ee is not None

    @property
    def initial_world_ee(self) -> Optional[np.ndarray]:
        return None if self._initial_world_ee is None else self._initial_world_ee.copy()

    def initialize_from_tf(self) -> bool:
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
            f"HeadMotionManager ready for bounded Cartesian velocity control: "
            f"EE '{self._ee_frame}', optical '{self._optical_frame}', world '{self._world_frame}'."
        )
        return True

    def request_cartesian_control(self) -> bool:
        return self._request_switch(self._cartesian_controller, self._joint_controller)

    def request_joint_control(self) -> bool:
        self.stop()
        return self._request_switch(self._joint_controller, self._cartesian_controller)

    def command_optical_pose(self, desired_world_optical: np.ndarray) -> None:
        if self._ee_to_optical is None:
            raise RuntimeError("HeadMotionManager is not initialized from TF")
        self.command_ee_pose(desired_ee_pose(desired_world_optical, self._ee_to_optical))

    def command_ee_pose(self, desired_world_ee: np.ndarray) -> None:
        """Run one closed-loop Cartesian velocity-control iteration."""
        desired = np.asarray(desired_world_ee, dtype=float)
        if desired.shape != (4, 4) or not np.all(np.isfinite(desired)):
            raise ValueError("desired_world_ee must be a finite 4x4 transform")
        self._desired_world_ee = desired.copy()
        current = self._current_world_ee()
        if current is None:
            self.stop()
            return

        linear_error = desired[:3, 3] - current[:3, 3]
        angular_error = self._rotation_vector(desired[:3, :3] @ current[:3, :3].T)
        command = np.concatenate(
            (self._linear_gain * linear_error, self._angular_gain * angular_error)
        )
        command[:3] = self._clamp_norm(command[:3], self._max_linear_speed)
        command[3:] = self._clamp_norm(command[3:], self._max_angular_speed)
        command = self._acceleration_limit(command)
        self._publish_velocity(command)

    def target_reached(self) -> bool:
        if self._desired_world_ee is None:
            return False
        current = self._current_world_ee()
        if current is None:
            return False
        position_error = float(
            np.linalg.norm(current[:3, 3] - self._desired_world_ee[:3, 3])
        )
        angle_error = float(
            np.linalg.norm(
                self._rotation_vector(
                    self._desired_world_ee[:3, :3] @ current[:3, :3].T
                )
            )
        )
        reached = (
            position_error <= self._position_tolerance
            and angle_error <= self._orientation_tolerance
        )
        if reached:
            self.stop()
        return reached

    def stop(self) -> None:
        """Publish an immediate zero twist and reset acceleration history."""
        self._publish_velocity(np.zeros(6, dtype=float), apply_history=False)
        self._last_command[:] = 0.0
        self._last_command_time = time.monotonic()

    def _current_world_ee(self) -> Optional[np.ndarray]:
        try:
            current_tf = self._tf_buffer.lookup_transform(
                self._world_frame,
                self._ee_frame,
                rclpy.time.Time(),
                timeout=Duration(seconds=0.05),
            )
        except TransformException as error:
            self._node.get_logger().warn(
                f"Waiting for live TF {self._world_frame} -> {self._ee_frame}: {error}",
                throttle_duration_sec=3.0,
            )
            return None
        return self._transform_stamped_to_matrix(current_tf)

    def _acceleration_limit(self, requested: np.ndarray) -> np.ndarray:
        now = time.monotonic()
        if self._last_command_time is None:
            self._last_command_time = now
            self._last_command[:] = 0.0
        dt = max(1.0e-3, min(0.2, now - self._last_command_time))
        result = requested.copy()
        linear_delta = result[:3] - self._last_command[:3]
        angular_delta = result[3:] - self._last_command[3:]
        linear_delta = self._clamp_norm(linear_delta, self._max_linear_acceleration * dt)
        angular_delta = self._clamp_norm(
            angular_delta, self._max_angular_acceleration * dt
        )
        result[:3] = self._last_command[:3] + linear_delta
        result[3:] = self._last_command[3:] + angular_delta
        self._last_command = result.copy()
        self._last_command_time = now
        return result

    def _publish_velocity(self, values: np.ndarray, apply_history: bool = True) -> None:
        twist = Twist()
        twist.linear.x, twist.linear.y, twist.linear.z = [float(v) for v in values[:3]]
        twist.angular.x, twist.angular.y, twist.angular.z = [float(v) for v in values[3:]]
        message = self._velocity_message_type()
        if hasattr(message, "ee_name"):
            message.ee_name = [self._ee_frame]
        elif hasattr(message, "end_effector_names"):
            message.end_effector_names = [self._ee_frame]
        else:
            raise RuntimeError("Cartesian velocity message has no EE-name field")

        assigned = False
        for field in ("desired_velocity", "desired_twist", "desired_vel", "twist"):
            if hasattr(message, field):
                current = getattr(message, field)
                setattr(message, field, [twist] if isinstance(current, (list, tuple)) else twist)
                assigned = True
                break
        if not assigned:
            raise RuntimeError(
                "Cartesian velocity message has no supported Twist command field"
            )
        self._velocity_pub.publish(message)
        if not apply_history:
            self._last_command[:] = 0.0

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
                f"Switching head control: deactivate '{deactivate}', activate '{activate}'."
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
        self._last_command[:] = 0.0
        self._last_command_time = time.monotonic()
        self._node.get_logger().info(f"Head controller '{target}' is active.")
        return True

    @staticmethod
    def _clamp_norm(vector: np.ndarray, maximum: float) -> np.ndarray:
        norm = float(np.linalg.norm(vector))
        return vector if norm <= maximum or norm <= 1.0e-12 else vector * (maximum / norm)

    @staticmethod
    def _rotation_vector(rotation: np.ndarray) -> np.ndarray:
        cosine = float(np.clip((np.trace(rotation) - 1.0) * 0.5, -1.0, 1.0))
        angle = math.acos(cosine)
        if angle <= 1.0e-8:
            return np.zeros(3, dtype=float)
        if abs(math.pi - angle) < 1.0e-5:
            eigenvalues, eigenvectors = np.linalg.eig(rotation)
            axis = np.real(eigenvectors[:, int(np.argmin(np.abs(eigenvalues - 1.0)))])
            axis /= max(float(np.linalg.norm(axis)), 1.0e-12)
            return axis * angle
        axis = np.asarray(
            [
                rotation[2, 1] - rotation[1, 2],
                rotation[0, 2] - rotation[2, 0],
                rotation[1, 0] - rotation[0, 1],
            ],
            dtype=float,
        ) / (2.0 * math.sin(angle))
        return axis * angle

    @staticmethod
    def _transform_stamped_to_matrix(message) -> np.ndarray:
        transform = message.transform
        return transform_matrix(
            [transform.translation.x, transform.translation.y, transform.translation.z],
            [transform.rotation.x, transform.rotation.y, transform.rotation.z, transform.rotation.w],
        )
