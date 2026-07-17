#!/usr/bin/env python3
"""Build and freeze a trusted tabletop world through safe Cartesian table exploration."""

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
from triago_perception.next_best_view import (
    TableBelief,
    TableBeliefEstimator,
    TableExplorerPlanner,
)
from triago_perception_msgs.msg import PerceivedObject, PerceivedScene


class WorldExplorer(Node):
    """Coordinate table-belief planning, Cartesian head motion, and world freezing."""

    def __init__(self) -> None:
        super().__init__("world_explorer")

        self.declare_parameter("enabled", True)
        self.declare_parameter("input_scene_topic", "/perception/tracked_scene")
        self.declare_parameter("owner_topic", "/perception/head_control_owner")
        self.declare_parameter("state_topic", "/perception/world_state")
        self.declare_parameter("fused_scene_topic", "/perception/fused_tracked_scene")
        self.declare_parameter("snapshot_topic", "/perception/world_snapshot")
        self.declare_parameter("control_rate_hz", 20.0)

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
        self.declare_parameter("motion_timeout_s", 20.0)

        # Table-belief validation and filtering.
        self.declare_parameter("minimum_table_confidence", 0.65)
        self.declare_parameter("minimum_table_half_extent_m", 0.20)
        self.declare_parameter("maximum_table_half_extent_m", 1.50)
        self.declare_parameter("minimum_table_observations", 3)
        self.declare_parameter("maximum_table_center_jump_m", 0.15)
        self.declare_parameter("table_belief_filter_alpha", 0.35)
        self.declare_parameter("minimum_table_normal_z", 0.75)
        self.declare_parameter("maximum_locked_table_center_error_m", 0.25)
        self.declare_parameter("table_reacquisition_timeout_s", 3.0)
        self.declare_parameter("maximum_failed_viewpoints", 2)

        # Robot-side table views. Zero degrees is the direction from table centre
        # toward base_footprint; positive/negative angles give lateral views.
        self.declare_parameter("table_view_angles_deg", [0.0, 24.0, -24.0])
        self.declare_parameter("table_edge_clearance_m", 0.12)
        self.declare_parameter("camera_standoff_m", 0.30)
        self.declare_parameter("camera_height_above_table_m", 0.42)
        self.declare_parameter("look_target_height_m", 0.08)
        self.declare_parameter("minimum_camera_table_distance_m", 0.65)
        self.declare_parameter("maximum_camera_table_distance_m", 1.10)

        self.declare_parameter("minimum_views", 3)
        self.declare_parameter("minimum_object_confidence", 0.60)
        self.declare_parameter("required_stable_fused_updates", 2)
        self.declare_parameter("max_fused_position_drift_m", 0.01)
        self.declare_parameter("max_fused_dimension_drift_m", 0.01)

        self._enabled = bool(self.get_parameter("enabled").value)
        self._settle_time_s = float(self.get_parameter("settle_time_s").value)
        self._motion_timeout_s = float(self.get_parameter("motion_timeout_s").value)
        self._table_reacquisition_timeout_s = float(
            self.get_parameter("table_reacquisition_timeout_s").value
        )
        self._maximum_failed_viewpoints = int(
            self.get_parameter("maximum_failed_viewpoints").value
        )
        self._maximum_locked_table_center_error = float(
            self.get_parameter("maximum_locked_table_center_error_m").value
        )
        self._minimum_views = int(self.get_parameter("minimum_views").value)
        self._minimum_confidence = float(
            self.get_parameter("minimum_object_confidence").value
        )
        self._stable_required = int(
            self.get_parameter("required_stable_fused_updates").value
        )
        self._max_position_drift = float(
            self.get_parameter("max_fused_position_drift_m").value
        )
        self._max_dimension_drift = float(
            self.get_parameter("max_fused_dimension_drift_m").value
        )

        self._table_estimator = TableBeliefEstimator(
            minimum_confidence=float(self.get_parameter("minimum_table_confidence").value),
            minimum_half_extent_m=float(
                self.get_parameter("minimum_table_half_extent_m").value
            ),
            maximum_half_extent_m=float(
                self.get_parameter("maximum_table_half_extent_m").value
            ),
            minimum_observations=int(
                self.get_parameter("minimum_table_observations").value
            ),
            maximum_center_jump_m=float(
                self.get_parameter("maximum_table_center_jump_m").value
            ),
            filter_alpha=float(self.get_parameter("table_belief_filter_alpha").value),
            minimum_upward_normal_z=float(
                self.get_parameter("minimum_table_normal_z").value
            ),
        )
        self._planner = TableExplorerPlanner(
            self.get_parameter("table_view_angles_deg").value,
            table_edge_clearance_m=float(
                self.get_parameter("table_edge_clearance_m").value
            ),
            camera_standoff_m=float(self.get_parameter("camera_standoff_m").value),
            camera_height_above_table_m=float(
                self.get_parameter("camera_height_above_table_m").value
            ),
            look_target_height_m=float(
                self.get_parameter("look_target_height_m").value
            ),
            minimum_camera_table_distance_m=float(
                self.get_parameter("minimum_camera_table_distance_m").value
            ),
            maximum_camera_table_distance_m=float(
                self.get_parameter("maximum_camera_table_distance_m").value
            ),
        )
        if self._minimum_views > self._planner.view_count:
            raise ValueError(
                "minimum_views cannot exceed the number of table_view_angles_deg"
            )
        self._head_motion = HeadMotionManager(self)

        self._state = "WAITING_FOR_TABLE_BELIEF" if self._enabled else "FROZEN"
        self._latest_scene: Optional[PerceivedScene] = None
        self._locked_table: Optional[TableBelief] = None
        self._optical_viewpoints: List[np.ndarray] = []
        self._view_index = 0
        self._accepted_view_indices: Set[int] = set()
        self._failed_view_indices: Set[int] = set()
        self._accepted_observation_count = 0
        self._settled_since: Optional[float] = None
        self._motion_started_at: Optional[float] = None
        self._samples: Dict[int, List[PerceivedObject]] = defaultdict(list)
        self._last_fused: Optional[PerceivedScene] = None
        self._stable_fused_updates = 0
        self._pending_snapshot: Optional[PerceivedScene] = None
        self._error_message: Optional[str] = None

        self._owner_pub = self.create_publisher(
            String, str(self.get_parameter("owner_topic").value), 10
        )
        self._state_pub = self.create_publisher(
            String, str(self.get_parameter("state_topic").value), 10
        )
        self._fused_pub = self.create_publisher(
            PerceivedScene, str(self.get_parameter("fused_scene_topic").value), 10
        )

        snapshot_qos = QoSProfile(depth=1)
        snapshot_qos.reliability = ReliabilityPolicy.RELIABLE
        snapshot_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self._snapshot_pub = self.create_publisher(
            PerceivedScene,
            str(self.get_parameter("snapshot_topic").value),
            snapshot_qos,
        )

        self.create_subscription(
            PerceivedScene,
            str(self.get_parameter("input_scene_topic").value),
            self._scene_callback,
            10,
        )

        rate = max(1.0, float(self.get_parameter("control_rate_hz").value))
        self.create_timer(1.0 / rate, self._control_tick)
        self.get_logger().info(
            "Belief-driven Table Explorer configured: "
            f"{self._planner.view_count} safe optical viewpoints, "
            f"minimum_views={self._minimum_views}."
        )

    def _scene_callback(self, message: PerceivedScene) -> None:
        self._latest_scene = copy.deepcopy(message)
        if self._locked_table is None and not message.stale:
            updated = self._table_estimator.update(message.surfaces)
            belief = self._table_estimator.belief
            if updated and belief is not None:
                self.get_logger().info(
                    "Table belief update "
                    f"{belief.observation_count}: center="
                    f"[{belief.center[0]:.3f}, {belief.center[1]:.3f}, {belief.center[2]:.3f}], "
                    f"half-extents=[{belief.half_extent_u:.3f}, {belief.half_extent_v:.3f}], "
                    f"confidence={belief.confidence:.2f}.",
                    throttle_duration_sec=1.0,
                )

    def _control_tick(self) -> None:
        self._publish_lifecycle()
        if self._state == "FROZEN":
            return
        try:
            if self._state == "WAITING_FOR_TABLE_BELIEF":
                self._wait_for_table_belief_and_tf()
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
            elif self._state == "ERROR_RECOVERY":
                self._recover_joint_controller()
        except RuntimeError as error:
            self._error_message = str(error)
            self.get_logger().error(self._error_message)
            self._state = "ERROR_RECOVERY"

    def _wait_for_table_belief_and_tf(self) -> None:
        if not self._table_estimator.ready:
            return
        if not self._head_motion.initialize_from_tf():
            return
        self._locked_table = self._table_estimator.lock()
        self._optical_viewpoints = self._planner.plan(self._locked_table)
        self._state = "SWITCHING_TO_CARTESIAN"
        table = self._locked_table
        self.get_logger().info(
            "Table belief locked: center="
            f"[{table.center[0]:.3f}, {table.center[1]:.3f}, {table.center[2]:.3f}], "
            f"half-extents=[{table.half_extent_u:.3f}, {table.half_extent_v:.3f}], "
            f"observations={table.observation_count}. Planned "
            f"{len(self._optical_viewpoints)} robot-side views."
        )

    def _switch_to_cartesian(self) -> None:
        if not self._head_motion.request_cartesian_control():
            return
        self._start_motion("MOVING_TO_VIEW")

    def _move_to_view(self) -> None:
        self._check_motion_timeout("Cartesian table viewpoint")
        self._head_motion.command_optical_pose(self._optical_viewpoints[self._view_index])
        if not self._head_motion.target_reached():
            self._settled_since = None
            return
        self._state = "SETTLING_AT_VIEW"
        self._settled_since = time.monotonic()

    def _settle_at_view(self) -> None:
        self._check_motion_timeout("Cartesian table viewpoint settling")
        self._head_motion.command_optical_pose(self._optical_viewpoints[self._view_index])
        if not self._head_motion.target_reached():
            self._state = "MOVING_TO_VIEW"
            self._settled_since = None
            return
        if self._settled_since is None:
            self._settled_since = time.monotonic()
            return

        settled_duration = time.monotonic() - self._settled_since
        if settled_duration < self._settle_time_s:
            return
        if not self._locked_table_visible():
            if settled_duration < self._settle_time_s + self._table_reacquisition_timeout_s:
                return
            self._skip_current_view("table was not reacquired")
            return
        if not self._accept_latest_scene():
            if settled_duration < self._settle_time_s + self._table_reacquisition_timeout_s:
                return
            self._skip_current_view("no confirmed objects were available")
            return

        self._accepted_view_indices.add(self._view_index)
        self._accepted_observation_count += 1
        self.get_logger().info(
            f"Accepted table view {self._view_index + 1}/{len(self._optical_viewpoints)}; "
            f"distinct views={len(self._accepted_view_indices)}, "
            f"observations={self._accepted_observation_count}."
        )

        if self._should_freeze():
            self._prepare_snapshot_and_return_home()
            return
        self._advance_to_next_view()

    def _locked_table_visible(self) -> bool:
        scene = self._latest_scene
        if scene is None or scene.stale or self._locked_table is None:
            return False
        return any(
            self._table_estimator.surface_matches(
                surface,
                self._locked_table,
                self._maximum_locked_table_center_error,
            )
            for surface in scene.surfaces
        )

    def _skip_current_view(self, reason: str) -> None:
        self._failed_view_indices.add(self._view_index)
        self.get_logger().warn(
            f"Skipping table view {self._view_index + 1}/{len(self._optical_viewpoints)}: "
            f"{reason}. Failed views={len(self._failed_view_indices)}."
        )
        if len(self._failed_view_indices) > self._maximum_failed_viewpoints:
            raise RuntimeError(
                "Table exploration aborted because too many viewpoints lost the table"
            )
        self._advance_to_next_view()

    def _advance_to_next_view(self) -> None:
        self._view_index = (self._view_index + 1) % len(self._optical_viewpoints)
        self._start_motion("MOVING_TO_VIEW")

    def _prepare_snapshot_and_return_home(self) -> None:
        snapshot = copy.deepcopy(self._last_fused)
        snapshot.converged = True
        snapshot.stale = False
        snapshot.scene_version += 1
        self._pending_snapshot = snapshot
        self._start_motion("RETURNING_HOME")
        self.get_logger().info(
            "World converged from table-centric views. Returning the head home."
        )

    def _return_home(self) -> None:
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
        if not self._head_motion.request_joint_control():
            return
        if self._pending_snapshot is None:
            raise RuntimeError("No frozen world snapshot is available after exploration")
        self._snapshot_pub.publish(self._pending_snapshot)
        self._fused_pub.publish(self._pending_snapshot)
        self._state = "FROZEN"
        self._publish_lifecycle()
        self.get_logger().info(
            f"World FROZEN after {len(self._accepted_view_indices)} table views with "
            f"{len(self._pending_snapshot.objects)} fused objects. "
            "Joint-velocity control and head ownership returned to QP."
        )

    def _recover_joint_controller(self) -> None:
        """Best-effort recovery after a motion/planning failure."""
        try:
            if not self._head_motion.request_joint_control():
                return
        except RuntimeError as error:
            self.get_logger().error(f"Controller recovery failed: {error}")
            return
        self._state = "ERROR"
        self._owner_pub.publish(String(data="QP"))
        self._state_pub.publish(String(data=self._state))
        self.get_logger().error(
            "Exploration stopped safely and joint control was restored. "
            f"Cause: {self._error_message}"
        )

    def _accept_latest_scene(self) -> bool:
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
        fused = copy.deepcopy(source)
        fused.objects = []
        for _, samples in sorted(self._samples.items()):
            template = copy.deepcopy(samples[-1])
            template.pose.position.x = float(
                np.mean([sample.pose.position.x for sample in samples])
            )
            template.pose.position.y = float(
                np.mean([sample.pose.position.y for sample in samples])
            )
            template.pose.position.z = float(
                np.mean([sample.pose.position.z for sample in samples])
            )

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
            template.confidence = float(
                np.mean([sample.confidence for sample in samples])
            )
            template.shape_confidence = float(
                np.mean([sample.shape_confidence for sample in samples])
            )
            template.shape_fit_rms = float(
                np.mean([sample.shape_fit_rms for sample in samples])
            )
            template.shape_inlier_ratio = float(
                np.mean([sample.shape_inlier_ratio for sample in samples])
            )
            template.velocity.linear.x = 0.0
            template.velocity.linear.y = 0.0
            template.velocity.linear.z = 0.0
            fused.objects.append(template)

        fused.converged = False
        fused.stale = False
        return fused

    def _update_fused_stability(self, fused: PerceivedScene) -> None:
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
            if (
                position_drift > self._max_position_drift
                or dimension_drift > self._max_dimension_drift
            ):
                stable = False
                break
        self._stable_fused_updates = self._stable_fused_updates + 1 if stable else 0

    def _should_freeze(self) -> bool:
        return (
            len(self._accepted_view_indices) >= self._minimum_views
            and self._last_fused is not None
            and len(self._last_fused.objects) > 0
            and self._stable_fused_updates >= self._stable_required
        )

    def _start_motion(self, state: str) -> None:
        self._state = state
        self._settled_since = None
        self._motion_started_at = time.monotonic()

    def _check_motion_timeout(self, description: str) -> None:
        if self._motion_started_at is None:
            self._motion_started_at = time.monotonic()
        if time.monotonic() - self._motion_started_at > self._motion_timeout_s:
            raise RuntimeError(f"{description} exceeded {self._motion_timeout_s:.1f}s")

    def _publish_lifecycle(self) -> None:
        owner = "QP" if self._state in ("FROZEN", "ERROR") else "EXPLORING"
        self._owner_pub.publish(String(data=owner))
        self._state_pub.publish(String(data=self._state))


def main(args=None) -> None:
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
