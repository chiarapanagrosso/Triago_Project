"""Own Cartesian head motion, TF compensation, and ros2_control switching."""  # Describe the module responsibility.

from __future__ import annotations  # Keep annotations compatible across ROS Python versions.

import math  # Provide quaternion angular-error calculations.
from typing import Optional  # Describe state that becomes available asynchronously.

import numpy as np  # Provide rigid-transform and norm operations.
from controller_manager_msgs.srv import SwitchController  # Switch mutually exclusive head controllers safely.
from geometry_msgs.msg import Pose  # Receive the Cartesian controller feedback pose.
from rclpy.duration import Duration  # Express bounded TF lookup timeouts.
from rclpy.node import Node  # Type the owning ROS node.
from tf2_ros import Buffer, TransformException, TransformListener  # Resolve simulation and real camera extrinsics from TF.
from tsid_controller_msgs.msg import EePos  # Send the desired EE pose to the TSID Cartesian controller.

from triago_perception.head_motion_geometry import desired_ee_pose, pose_components, transform_matrix  # Reuse rigid-transform helpers.


class HeadMotionManager:  # Isolate controller-specific behavior from world exploration logic.
    """Convert optical targets to EE commands and coordinate controller ownership."""  # Define the public role.

    def __init__(self, node: Node) -> None:  # Attach the manager to the world explorer node.
        self._node = node  # Keep the ROS node for logging, clocks, and interfaces.
        self._world_frame = str(node.get_parameter("world_frame").value)  # Read the frame used by TSID desired poses.
        self._ee_frame = str(node.get_parameter("controlled_ee_frame").value)  # Read the actual frame controlled by TSID.
        self._optical_frame = str(node.get_parameter("camera_optical_frame").value)  # Read the environment-specific optical frame.
        self._cartesian_controller = str(node.get_parameter("cartesian_controller").value)  # Read the controller activated during exploration.
        self._joint_controller = str(node.get_parameter("joint_velocity_controller").value)  # Read the controller restored after exploration.
        pose_topic = str(node.get_parameter("cartesian_pose_command_topic").value)  # Resolve the TSID command topic.
        feedback_topic = str(node.get_parameter("cartesian_pose_feedback_topic").value)  # Resolve the Cartesian feedback topic.
        switch_service = str(node.get_parameter("switch_controller_service").value)  # Resolve the ros2_control switch service.
        self._position_tolerance = float(node.get_parameter("cartesian_position_tolerance_m").value)  # Store the translational arrival threshold.
        self._orientation_tolerance = float(node.get_parameter("cartesian_orientation_tolerance_rad").value)  # Store the rotational arrival threshold.
        self._tf_buffer = Buffer()  # Create a local TF cache.
        self._tf_listener = TransformListener(self._tf_buffer, node, spin_thread=False)  # Feed TF data through the node executor.
        self._pose_pub = node.create_publisher(EePos, pose_topic, 10)  # Create the only exploration Cartesian command publisher.
        self._pose_sub = node.create_subscription(Pose, feedback_topic, self._pose_callback, 20)  # Observe controller convergence.
        self._switch_client = node.create_client(SwitchController, switch_service)  # Create the asynchronous controller switch client.
        self._ee_to_optical: Optional[np.ndarray] = None  # Cache the fixed camera extrinsic after the first successful lookup.
        self._initial_world_ee: Optional[np.ndarray] = None  # Save the pre-exploration EE pose for deterministic return.
        self._current_world_ee: Optional[np.ndarray] = None  # Track the latest Cartesian controller feedback.
        self._desired_world_ee: Optional[np.ndarray] = None  # Track the active command for arrival checks.
        self._switch_future = None  # Track an outstanding controller switch request.
        self._switch_target: Optional[str] = None  # Record which controller mode the request is entering.

    @property  # Expose whether both startup TF transforms have been acquired.
    def ready(self) -> bool:  # Report whether Cartesian conversion and home return are available.
        return self._ee_to_optical is not None and self._initial_world_ee is not None  # Require both fixed extrinsic and initial pose.

    @property  # Expose the saved initial EE pose without allowing mutation.
    def initial_world_ee(self) -> Optional[np.ndarray]:  # Return a defensive copy of the home pose.
        return None if self._initial_world_ee is None else self._initial_world_ee.copy()  # Protect internal state from callers.

    def initialize_from_tf(self) -> bool:  # Resolve robot-specific transforms once at startup.
        if self.ready:  # Avoid repeating successful TF lookups.
            return True  # Report immediate readiness.
        try:  # Handle TF startup delays without terminating the explorer.
            ee_to_optical = self._tf_buffer.lookup_transform(self._ee_frame, self._optical_frame, rclpy.time.Time(), timeout=Duration(seconds=0.2))  # Resolve fixed EE-to-camera calibration.
            world_to_ee = self._tf_buffer.lookup_transform(self._world_frame, self._ee_frame, rclpy.time.Time(), timeout=Duration(seconds=0.2))  # Capture the initial EE pose.
        except TransformException as error:  # Catch missing or temporarily disconnected TF chains.
            self._node.get_logger().warn(f"Waiting for TF {self._ee_frame} -> {self._optical_frame} and {self._world_frame} -> {self._ee_frame}: {error}", throttle_duration_sec=3.0)  # Provide actionable startup diagnostics.
            return False  # Ask the state machine to retry later.
        self._ee_to_optical = self._transform_stamped_to_matrix(ee_to_optical)  # Cache the optical extrinsic used for every viewpoint.
        self._initial_world_ee = self._transform_stamped_to_matrix(world_to_ee)  # Save the exact pre-exploration Cartesian pose.
        self._node.get_logger().info(f"HeadMotionManager ready: controlled EE '{self._ee_frame}', optical frame '{self._optical_frame}', world frame '{self._world_frame}'.")  # Confirm the resolved architecture.
        return True  # Allow controller switching to begin.

    def request_cartesian_control(self) -> bool:  # Start or poll the switch into Cartesian position control.
        return self._request_switch(self._cartesian_controller, self._joint_controller)  # Activate Cartesian and deactivate joint velocity atomically.

    def request_joint_control(self) -> bool:  # Start or poll the switch back to QP-compatible joint control.
        return self._request_switch(self._joint_controller, self._cartesian_controller)  # Restore joint velocity and deactivate Cartesian atomically.

    def command_optical_pose(self, desired_world_optical: np.ndarray) -> None:  # Convert and send a desired camera optical pose.
        if self._ee_to_optical is None:  # Prevent commands before calibration is available.
            raise RuntimeError("HeadMotionManager is not initialized from TF")  # Surface invalid lifecycle use.
        world_ee = desired_ee_pose(desired_world_optical, self._ee_to_optical)  # Compensate the fixed camera-to-EE transform.
        self.command_ee_pose(world_ee)  # Publish the resulting TSID-controlled EE pose.

    def command_ee_pose(self, desired_world_ee: np.ndarray) -> None:  # Publish one absolute TSID Cartesian position target.
        translation, quaternion = pose_components(desired_world_ee)  # Extract ROS-compatible pose components.
        pose = Pose()  # Allocate the sole desired pose entry.
        pose.position.x, pose.position.y, pose.position.z = [float(value) for value in translation]  # Fill target translation.
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = [float(value) for value in quaternion]  # Fill target orientation.
        message = EePos()  # Allocate the TSID multi-EE command message.
        message.ee_name = [self._ee_frame]  # Address the configured controlled frame explicitly.
        message.desired_pose = [pose]  # Pair one pose with the one EE name.
        self._pose_pub.publish(message)  # Send the absolute target to the Cartesian controller.
        self._desired_world_ee = np.asarray(desired_world_ee, dtype=float).copy()  # Save the command for arrival checks.

    def target_reached(self) -> bool:  # Check Cartesian translation and orientation errors against configured tolerances.
        if self._current_world_ee is None or self._desired_world_ee is None:  # Require both feedback and an active command.
            return False  # Continue waiting until both exist.
        position_error = float(np.linalg.norm(self._current_world_ee[:3, 3] - self._desired_world_ee[:3, 3]))  # Compute Euclidean translation error.
        relative_rotation = self._desired_world_ee[:3, :3].T @ self._current_world_ee[:3, :3]  # Compute desired-to-current rotational difference.
        cosine = float(np.clip((np.trace(relative_rotation) - 1.0) * 0.5, -1.0, 1.0))  # Convert rotation trace into a stable cosine.
        orientation_error = abs(math.acos(cosine))  # Recover the shortest rotation angle.
        return position_error <= self._position_tolerance and orientation_error <= self._orientation_tolerance  # Require both pose components to converge.

    def _pose_callback(self, message: Pose) -> None:  # Convert controller feedback into a homogeneous transform.
        translation = [message.position.x, message.position.y, message.position.z]  # Read feedback translation.
        quaternion = [message.orientation.x, message.orientation.y, message.orientation.z, message.orientation.w]  # Read feedback quaternion.
        self._current_world_ee = transform_matrix(translation, quaternion)  # Store feedback using the same convention as commands.

    def _request_switch(self, activate: str, deactivate: str) -> bool:  # Start one strict switch and return true once it succeeds.
        if self._switch_future is None:  # Create a request only when no previous switch is pending.
            if not self._switch_client.service_is_ready():  # Avoid blocking the executor while controller_manager starts.
                self._switch_client.wait_for_service(timeout_sec=0.0)  # Refresh service graph state without waiting.
                return False  # Retry on the next state-machine tick.
            request = SwitchController.Request()  # Allocate the ros2_control switch request.
            request.activate_controllers = [activate]  # Select the controller that must become active.
            request.deactivate_controllers = [deactivate]  # Select the mutually exclusive controller that must stop.
            request.strictness = 2  # Use STRICT semantics so partial transitions are rejected.
            request.activate_asap = True  # Complete the switch as soon as claimed interfaces are available.
            request.timeout.sec = 5  # Bound controller-manager transition time.
            self._switch_future = self._switch_client.call_async(request)  # Submit the non-blocking service request.
            self._switch_target = activate  # Save the requested target for diagnostics.
            self._node.get_logger().info(f"Switching head control: deactivate '{deactivate}', activate '{activate}'.")  # Make mode transitions visible in simulation logs.
            return False  # Wait for the asynchronous response.
        if not self._switch_future.done():  # Keep polling while controller_manager processes the request.
            return False  # Preserve the current state.
        response = self._switch_future.result()  # Read the completed service response.
        target = self._switch_target  # Preserve the target name before clearing request state.
        self._switch_future = None  # Allow a later switch request.
        self._switch_target = None  # Clear completed transition metadata.
        if response is None or not response.ok:  # Treat service failure as incomplete transition.
            raise RuntimeError(f"Failed to switch head controller to '{target}'")  # Stop unsafe continuation after a partial switch.
        self._node.get_logger().info(f"Head controller '{target}' is active.")  # Confirm successful mode ownership.
        return True  # Advance the exploration state machine.

    @staticmethod  # Convert TF messages without depending on node state.
    def _transform_stamped_to_matrix(message) -> np.ndarray:  # Build a homogeneous matrix from geometry_msgs/TransformStamped.
        transform = message.transform  # Access the nested rigid transform.
        return transform_matrix([transform.translation.x, transform.translation.y, transform.translation.z], [transform.rotation.x, transform.rotation.y, transform.rotation.z, transform.rotation.w])  # Preserve ROS xyzw ordering.


import rclpy  # Import after class definitions to keep the public dependencies grouped above.
