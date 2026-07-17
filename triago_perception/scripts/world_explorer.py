#!/usr/bin/env python3
"""Build and freeze a trusted tabletop world through Cartesian active perception."""

from __future__ import annotations

import copy
import math
import time
from collections import defaultdict
from typing import Dict, List, Optional, Set

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

from triago_perception.head_motion_manager import HeadMotionManager
from triago_perception.next_best_view import NextBestViewPlanner
from triago_perception_msgs.msg import PerceivedObject, PerceivedScene


class WorldExplorer(Node):
    """Coordinate Next Best View planning, Cartesian head motion, and world freezing."""

    def __init__(self) -> None:
        super().__init__("world_explorer")

        # Declare lifecycle and topic parameters.
        self.declare_parameter("enabled", True)
        self.declare_parameter("input_scene_topic", "/perception/tracked_scene")
        self.declare_parameter("owner_topic", "/perception/head_control_owner")
        self.declare_parameter("state_topic", "/perception/world_state")
        self.declare_parameter("fused_scene_topic", "/perception/fused_tracked_scene")
        self.declare_parameter("snapshot_topic", "/perception/world_snapshot")
        self.declare_parameter("control_rate_hz", 20.0)

        # Declare the robot-independent Cartesian motion interface.
        self.declare_parameter("world_frame", "base_footprint")
        self.declare_parameter("controlled_ee_frame", "arm_head_7_link")
        self.declare_parameter("camera_optical_frame", "camera_optical_frame")
        self.declare_parameter("cartesian_controller", "arm_head_cartesian_space_controller_ee_frame")
        self.declare_parameter("joint_velocity_controller", "arm_head_joint_space_controller_vel")
        self.declare_parameter("switch_controller_service", "/controller_manager/switch_controller")
        self.declare_parameter(
            "cartesian_pose_command_topic",
            "/arm_head_cartesian_space_controller_ee_frame/pose_cmd",
        )
        self.declare_parameter(
            "cartesian_pose_feedback_topic",
            "/arm_head_cartesian_space_controller_ee_frame/current_position",
        )
        self.declare_parameter("cartesian_position_tolerance_m", 0.015)
        self.declare_parameter("cartesian_orientation_tolerance_rad", 0.05)
        self.declare_parameter("settle_time_s", 0.7)
        self.declare_parameter("motion_timeout_s", 15.0)

        # Declare Cartesian optical-frame offsets around the automatically selected scene target.
        self.declare_parameter(
            "view_offsets",
            [
                -0.55, 0.00, 0.50,
                -0.45, 0.25, 0.38,
                -0.45, -0.25, 0.38,
            ],
        )

        # Declare fusion and convergence parameters.
        self.declare_parameter("minimum_views", 3)
        self.declare_parameter("minimum_object_confidence", 0.60)
        self.declare_parameter("required_stable_fused_updates", 2)
        self.declare_parameter("max_fused_position_drift_m", 0.01)
        self.declare_parameter("max_fused_dimension_drift_m", 0.01)

        # Read scalar configuration once.
        self._enabled = bool(self.get_parameter("enabled").value)
        self._settle_time_s = float(self.get_parameter("settle_time_s").value)
        self._motion_timeout_s = float(self.get_parameter("motion_timeout_s").value)
        self._minimum_views = int(self.get_parameter("minimum_views").value)
        self._minimum_confidence = float(self.get_parameter("minimum_object_confidence").value)
        self._stable_required = int(self.get_parameter("required_stable_fused_updates").value)
        self._max_position_drift = float(self.get_parameter("max_fused_position_drift_m").value)
        self._max_dimension_drift = float(self.get_parameter("max_fused_dimension_drift_m").value)

        # Construct the architecture components.
        self._planner = NextBestViewPlanner(self.get_parameter("view_offsets").value)
        if self._minimum_views > self._planner.view_count:
            raise ValueError("minimum_views cannot exceed the number of configured view_offsets")
        self._head_motion = HeadMotionManager(self)

        # Initialize the explicit exploration state machine.
        self._state = "WAITING_FOR_SCENE" if self._enabled else "FROZEN"
        self._latest_scene: Optional[PerceivedScene] = None
        self._target_position: Optional[np.ndarray] = None
        self._optical_viewpoints: List[np.ndarray] = []
        self._view_index = 0
        self._accepted_view_indices: Set[int] = set()
        self._accepted_observation_count = 0
        self._settled_since: Optional[float] = None
        self._motion_started_at: Optional[float] = None
        self._samples: Dict[int, List[PerceivedObject]] = defaultdict(list)
        self._last_fused: Optional[PerceivedScene] = None
        self._stable_fused_updates = 0
        self._pending_snapshot: Optional[PerceivedScene] = None

        # Create lifecycle publishers.
        self._owner_pub = self.create_publisher(
            String,
            str(self.get_parameter("owner_topic").value),
            10,
        )
        self._state_pub = self.create_publisher(
            String,
            str(self.get_parameter("state_topic").value),
            10,
        )
        self._fused_pub = self.create_publisher(
            PerceivedScene,
            str(self.get_parameter("fused_scene_topic").value),
            10,
        )

        # Publish the authoritative frozen world with transient-local durability.
        snapshot_qos = QoSProfile(depth=1)
        snapshot_qos.reliability = ReliabilityPolicy.RELIABLE
        snapshot_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self._snapshot_pub = self.create_publisher(
            PerceivedScene,
            str(self.get_parameter("snapshot_topic").value),
            snapshot_qos,
        )

        # Subscribe only to the canonical tracked scene; no extra /filtered_cloud consumer is introduced.
        self.create_subscription(
            PerceivedScene,
            str(self.get_parameter("input_scene_topic").value),
            self._scene_callback,
            10,
        )

        # Drive all asynchronous operations from one non-blocking timer.
        rate = max(1.0, float(self.get_parameter("control_rate_hz").value))
        self.create_timer(1.0 / rate, self._control_tick)
        self.get_logger().info(
            "Cartesian world exploration configured: "
            f"{self._planner.view_count} optical viewpoints, "
            f"minimum_views={self._minimum_views}."
        )

    def _scene_callback(self, message: PerceivedScene) -> None:
        """Store the newest canonical scene without modifying the frozen world."""
        self._latest_scene = copy.deepcopy(message)

    def _control_tick(self) -> None:
        """Advance one state-machine step without blocking the ROS executor."""
        self._publish_lifecycle()

        if self._state == "FROZEN":
            return

        try:
            if self._state == "WAITING_FOR_SCENE":
                self._wait_for_scene_and_tf()
            elif self._state == "SWITCHING_TO_CARTESIAN":
                self._switch_to_cartesian()
            elif self._state == "MOVING_TO_VIEW":
                self._move_to_view()
            elif self._state == "SETTLING_AT_VIEW":
                self._settle_at_view()
            elif self._state == "RETURNING_HOME":
                self._return_home()
            elif self._state == "SWITCHING_TO_JOINT":
                self._switch_to_joint()
        except RuntimeError as error:
            self._state = "ERROR"
            self.get_logger().error(str(error))

    def _wait_for_scene_and_tf(self) -> None:
        """Select a scene target and resolve both startup transforms."""
        target = self._compute_scene_target()
        if target is None:
            return
        if not self._head_motion.initialize_from_tf():
            return
        self._target_position = target
        self._optical_viewpoints = self._planner.plan(target)
        self._state = "SWITCHING_TO_CARTESIAN"
        self.get_logger().info(
            "NextBestViewPlanner selected target "
            f"[{target[0]:.3f}, {target[1]:.3f}, {target[2]:.3f}] in "
            f"'{self.get_parameter('world_frame').value}'."
        )

    def _switch_to_cartesian(self) -> None:
        """Atomically replace the QP joint-velocity controller with Cartesian TSID control."""
        if not self._head_motion.request_cartesian_control():
            return
        self._start_motion("MOVING_TO_VIEW")

    def _move_to_view(self) -> None:
        """Continuously command the current optical viewpoint until it is reached."""
        self._check_motion_timeout("Cartesian viewpoint")
        self._head_motion.command_optical_pose(self._optical_viewpoints[self._view_index])
        if not self._head_motion.target_reached():
            self._settled_since = None
            return
        self._state = "SETTLING_AT_VIEW"
        self._settled_since = time.monotonic()

    def _settle_at_view(self) -> None:
        """Hold the target pose before accepting exactly one fresh canonical observation."""
        self._check_motion_timeout("Cartesian viewpoint settling")
        self._head_motion.command_optical_pose(self._optical_viewpoints[self._view_index])
        if not self._head_motion.target_reached():
            self._state = "MOVING_TO_VIEW"
            self._settled_since = None
            return
        if self._settled_since is None:
            self._settled_since = time.monotonic()
            return
        if time.monotonic() - self._settled_since < self._settle_time_s:
            return
        if not self._accept_latest_scene():
            return

        self._accepted_view_indices.add(self._view_index)
        self._accepted_observation_count += 1
        self.get_logger().info(
            f"Accepted Cartesian view {self._view_index + 1}/{len(self._optical_viewpoints)}; "
            f"distinct views={len(self._accepted_view_indices)}, "
            f"observations={self._accepted_observation_count}."
        )

        if self._should_freeze():
            self._prepare_snapshot_and_return_home()
            return

        self._view_index = (self._view_index + 1) % len(self._optical_viewpoints)
        self._start_motion("MOVING_TO_VIEW")

    def _prepare_snapshot_and_return_home(self) -> None:
        """Freeze fusion content, but retain head ownership until the original pose is restored."""
        snapshot = copy.deepcopy(self._last_fused)
        snapshot.converged = True
        snapshot.stale = False
        snapshot.scene_version += 1
        self._pending_snapshot = snapshot
        self._start_motion("RETURNING_HOME")
        self.get_logger().info("World converged. Returning the head to its pre-exploration Cartesian pose.")

    def _return_home(self) -> None:
        """Return to the exact Cartesian EE pose captured before controller switching."""
        self._check_motion_timeout("Head return-home motion")
        initial_pose = self._head_motion.initial_world_ee
        if initial_pose is None:
            raise RuntimeError("Initial EE pose is unavailable during return-home")
        self._head_motion.command_ee_pose(initial_pose)
        if not self._head_motion.target_reached():
            self._settled_since = None
            return
        if self._settled_since is None:
            self._settled_since = time.monotonic()
            return
        if time.monotonic() - self._settled_since < self._settle_time_s:
            return
        self._state = "SWITCHING_TO_JOINT"

    def _switch_to_joint(self) -> None:
        """Restore the QP-compatible joint controller before releasing head ownership."""
        if not self._head_motion.request_joint_control():
            return
        if self._pending_snapshot is None:
            raise RuntimeError("No frozen world snapshot is available after exploration")
        self._snapshot_pub.publish(self._pending_snapshot)
        self._fused_pub.publish(self._pending_snapshot)
        self._state = "FROZEN"
        self._publish_lifecycle()
        self.get_logger().info(
            f"World FROZEN after {len(self._accepted_view_indices)} distinct Cartesian views "
            f"with {len(self._pending_snapshot.objects)} fused objects. "
            "Joint-velocity control and head ownership returned to QP."
        )

    def _compute_scene_target(self) -> Optional[np.ndarray]:
        """Use the centroid of confirmed objects as the initial NBV look-at target."""
        scene = self._latest_scene
        if scene is None or scene.stale:
            return None
        confirmed = [
            obj
            for obj in scene.objects
            if obj.lifecycle_state == PerceivedObject.STATE_CONFIRMED
            and obj.confidence >= self._minimum_confidence
        ]
        if not confirmed:
            return None
        positions = np.asarray(
            [[obj.pose.position.x, obj.pose.position.y, obj.pose.position.z] for obj in confirmed],
            dtype=float,
        )
        return np.mean(positions, axis=0)

    def _accept_latest_scene(self) -> bool:
        """Fuse one fresh settled observation using persistent object identifiers."""
        scene = self._latest_scene
        if scene is None or scene.stale:
            return False
        confirmed = [
            obj
            for obj in scene.objects
            if obj.lifecycle_state == PerceivedObject.STATE_CONFIRMED
            and obj.confidence >= self._minimum_confidence
        ]
        if not confirmed:
            return False
        for obj in confirmed:
            self._samples[int(obj.track_id)].append(copy.deepcopy(obj))
        fused = self._build_fused_scene(scene)
        self._update_fused_stability(fused)
        self._last_fused = fused
        self._fused_pub.publish(fused)
        return True

    def _build_fused_scene(self, source: PerceivedScene) -> PerceivedScene:
        """Average repeated persistent-track estimates into one scene-level fused world."""
        fused = copy.deepcopy(source)
        fused.objects = []
        for _, samples in sorted(self._samples.items()):
            template = copy.deepcopy(samples[-1])
            template.pose.position.x = float(np.mean([sample.pose.position.x for sample in samples]))
            template.pose.position.y = float(np.mean([sample.pose.position.y for sample in samples]))
            template.pose.position.z = float(np.mean([sample.pose.position.z for sample in samples]))

            reference = np.asarray(
                [
                    samples[-1].pose.orientation.x,
                    samples[-1].pose.orientation.y,
                    samples[-1].pose.orientation.z,
                    samples[-1].pose.orientation.w,
                ],
                dtype=float,
            )
            quaternions = []
            for sample in samples:
                quaternion = np.asarray(
                    [
                        sample.pose.orientation.x,
                        sample.pose.orientation.y,
                        sample.pose.orientation.z,
                        sample.pose.orientation.w,
                    ],
                    dtype=float,
                )
                if float(np.dot(quaternion, reference)) < 0.0:
                    quaternion = -quaternion
                quaternions.append(quaternion)
            mean_quaternion = np.mean(quaternions, axis=0)
            norm = float(np.linalg.norm(mean_quaternion))
            if norm > 1.0e-9:
                mean_quaternion /= norm
                template.pose.orientation.x = float(mean_quaternion[0])
                template.pose.orientation.y = float(mean_quaternion[1])
                template.pose.orientation.z = float(mean_quaternion[2])
                template.pose.orientation.w = float(mean_quaternion[3])

            dimension_count = min(len(sample.dimensions) for sample in samples)
            template.dimensions = [
                float(np.mean([sample.dimensions[index] for sample in samples]))
                for index in range(dimension_count)
            ]
            template.confidence = float(np.mean([sample.confidence for sample in samples]))
            template.shape_confidence = float(np.mean([sample.shape_confidence for sample in samples]))
            template.shape_fit_rms = float(np.mean([sample.shape_fit_rms for sample in samples]))
            template.shape_inlier_ratio = float(np.mean([sample.shape_inlier_ratio for sample in samples]))
            template.velocity.linear.x = 0.0
            template.velocity.linear.y = 0.0
            template.velocity.linear.z = 0.0
            fused.objects.append(template)

        fused.converged = False
        fused.stale = False
        return fused

    def _update_fused_stability(self, fused: PerceivedScene) -> None:
        """Count consecutive observations whose fused geometry changes only slightly."""
        previous = self._last_fused
        if previous is None:
            self._stable_fused_updates = 0
            return
        previous_by_id = {int(obj.track_id): obj for obj in previous.objects}
        stable = len(previous_by_id) == len(fused.objects)
        for obj in fused.objects:
            old = previous_by_id.get(int(obj.track_id))
            if old is None:
                stable = False
                break
            position_drift = math.sqrt(
                (obj.pose.position.x - old.pose.position.x) ** 2
                + (obj.pose.position.y - old.pose.position.y) ** 2
                + (obj.pose.position.z - old.pose.position.z) ** 2
            )
            dimensions = np.asarray(obj.dimensions, dtype=float)
            old_dimensions = np.asarray(old.dimensions, dtype=float)
            dimension_drift = (
                float(np.linalg.norm(dimensions - old_dimensions))
                if dimensions.shape == old_dimensions.shape
                else math.inf
            )
            if position_drift > self._max_position_drift or dimension_drift > self._max_dimension_drift:
                stable = False
                break
        self._stable_fused_updates = self._stable_fused_updates + 1 if stable else 0

    def _should_freeze(self) -> bool:
        """Let the explorer, not the moving perception pipeline, decide convergence."""
        return (
            len(self._accepted_view_indices) >= self._minimum_views
            and self._last_fused is not None
            and len(self._last_fused.objects) > 0
            and self._stable_fused_updates >= self._stable_required
        )

    def _start_motion(self, state: str) -> None:
        """Enter a motion state with fresh settling and timeout bookkeeping."""
        self._state = state
        self._settled_since = None
        self._motion_started_at = time.monotonic()

    def _check_motion_timeout(self, description: str) -> None:
        """Stop exploration if TSID cannot reach a requested Cartesian pose."""
        if self._motion_started_at is None:
            self._motion_started_at = time.monotonic()
        if time.monotonic() - self._motion_started_at > self._motion_timeout_s:
            raise RuntimeError(f"{description} exceeded {self._motion_timeout_s:.1f}s")

    def _publish_lifecycle(self) -> None:
        """Keep the QP ownership lease active until joint control has been restored."""
        owner = "QP" if self._state == "FROZEN" else "EXPLORING"
        self._owner_pub.publish(String(data=owner))
        self._state_pub.publish(String(data=self._state))


def main(args=None) -> None:
    """Run the Cartesian world explorer."""
    rclpy.init(args=args)
    node = WorldExplorer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._owner_pub.publish(String(data="QP"))
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
