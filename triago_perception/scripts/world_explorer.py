#!/usr/bin/env python3
"""Explore a static tabletop world from several settled head viewpoints.

This first multi-view implementation fuses canonical PerceivedScene estimates,
not raw point clouds. It deliberately establishes the lifecycle and command
ownership contracts before introducing per-track voxel-cloud accumulation.

Lifecycle:
    EXPLORING -> FROZEN

While EXPLORING this node is the sole head-command owner. It visits configured
relative head waypoints, waits for the head to settle, accepts one converged
canonical scene per distinct viewpoint, and fuses observations with persistent
object IDs. Once enough settled views agree, it publishes one transient-local
world snapshot, sends a zero head command, and returns ownership to QP.
"""

from __future__ import annotations

import copy
import math
import time
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String

from triago_perception_msgs.msg import PerceivedObject, PerceivedScene


HEAD_JOINTS = [
    "arm_head_1_joint", "arm_head_2_joint", "arm_head_3_joint",
    "arm_head_4_joint", "arm_head_5_joint", "arm_head_6_joint",
    "arm_head_7_joint",
]


class WorldExplorer(Node):
    """Coordinate settled-view exploration and freeze one trusted static world."""

    def __init__(self) -> None:
        super().__init__("world_explorer")

        self.declare_parameter("enabled", True)
        self.declare_parameter("input_scene_topic", "/perception/tracked_scene")
        self.declare_parameter("head_command_topic", "/arm_head_joint_space_controller_vel/joint_velocity_cmd")
        self.declare_parameter("owner_topic", "/perception/head_control_owner")
        self.declare_parameter("state_topic", "/perception/world_state")
        self.declare_parameter("fused_scene_topic", "/perception/fused_tracked_scene")
        self.declare_parameter("snapshot_topic", "/perception/world_snapshot")
        self.declare_parameter("control_rate_hz", 20.0)
        self.declare_parameter("max_head_velocity", 0.12)
        self.declare_parameter("position_gain", 0.8)
        self.declare_parameter("waypoint_tolerance_rad", 0.025)
        self.declare_parameter("settle_velocity_norm", 0.03)
        self.declare_parameter("settle_time_s", 0.6)
        self.declare_parameter("minimum_views", 3)
        self.declare_parameter("minimum_view_separation_rad", 0.04)
        self.declare_parameter("minimum_object_confidence", 0.60)
        self.declare_parameter("required_stable_fused_updates", 2)
        self.declare_parameter("max_fused_position_drift_m", 0.01)
        self.declare_parameter("max_fused_dimension_drift_m", 0.01)
        # Seven relative joint offsets per view. Defaults are intentionally small;
        # real-hardware deployments should tune these after checking joint limits.
        self.declare_parameter("relative_waypoints", [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.08, -0.05, 0.0, 0.0, 0.0, 0.0, 0.0,
            -0.08, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0,
        ])

        self._enabled = bool(self.get_parameter("enabled").value)
        flat_waypoints = list(self.get_parameter("relative_waypoints").value)
        if len(flat_waypoints) < 7 or len(flat_waypoints) % 7:
            raise ValueError("relative_waypoints must contain N*7 values")
        self._relative_waypoints = np.asarray(flat_waypoints, dtype=float).reshape((-1, 7))

        self._max_velocity = float(self.get_parameter("max_head_velocity").value)
        self._gain = float(self.get_parameter("position_gain").value)
        self._position_tolerance = float(self.get_parameter("waypoint_tolerance_rad").value)
        self._settle_velocity_norm = float(self.get_parameter("settle_velocity_norm").value)
        self._settle_time_s = float(self.get_parameter("settle_time_s").value)
        self._minimum_views = int(self.get_parameter("minimum_views").value)
        self._minimum_view_separation = float(self.get_parameter("minimum_view_separation_rad").value)
        self._minimum_confidence = float(self.get_parameter("minimum_object_confidence").value)
        self._stable_required = int(self.get_parameter("required_stable_fused_updates").value)
        self._max_position_drift = float(self.get_parameter("max_fused_position_drift_m").value)
        self._max_dimension_drift = float(self.get_parameter("max_fused_dimension_drift_m").value)

        self._state = "EXPLORING" if self._enabled else "FROZEN"
        self._q: Optional[np.ndarray] = None
        self._dq: Optional[np.ndarray] = None
        self._initial_q: Optional[np.ndarray] = None
        self._waypoint_index = 0
        self._settled_since: Optional[float] = None
        self._accepted_view_q: List[np.ndarray] = []
        self._latest_scene: Optional[PerceivedScene] = None
        self._samples: Dict[int, List[PerceivedObject]] = defaultdict(list)
        self._scene_template: Optional[PerceivedScene] = None
        self._last_fused: Optional[PerceivedScene] = None
        self._stable_fused_updates = 0

        owner_topic = str(self.get_parameter("owner_topic").value)
        state_topic = str(self.get_parameter("state_topic").value)
        command_topic = str(self.get_parameter("head_command_topic").value)
        fused_topic = str(self.get_parameter("fused_scene_topic").value)
        snapshot_topic = str(self.get_parameter("snapshot_topic").value)

        self._owner_pub = self.create_publisher(String, owner_topic, 10)
        self._state_pub = self.create_publisher(String, state_topic, 10)
        self._head_pub = self.create_publisher(Float64MultiArray, command_topic, 10)
        self._fused_pub = self.create_publisher(PerceivedScene, fused_topic, 10)

        snapshot_qos = QoSProfile(depth=1)
        snapshot_qos.reliability = ReliabilityPolicy.RELIABLE
        snapshot_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self._snapshot_pub = self.create_publisher(PerceivedScene, snapshot_topic, snapshot_qos)

        self.create_subscription(JointState, "/joint_states", self._joint_callback, 50)
        self.create_subscription(
            PerceivedScene,
            str(self.get_parameter("input_scene_topic").value),
            self._scene_callback,
            10,
        )

        rate = max(1.0, float(self.get_parameter("control_rate_hz").value))
        self.create_timer(1.0 / rate, self._control_tick)
        self.get_logger().info(
            f"World explorer state={self._state}, views={len(self._relative_waypoints)}, "
            f"minimum_views={self._minimum_views}."
        )

    def _joint_callback(self, message: JointState) -> None:
        index = {name: i for i, name in enumerate(message.name)}
        if any(name not in index for name in HEAD_JOINTS):
            return
        self._q = np.asarray([message.position[index[name]] for name in HEAD_JOINTS], dtype=float)
        if len(message.velocity) == len(message.name):
            self._dq = np.asarray([message.velocity[index[name]] for name in HEAD_JOINTS], dtype=float)
        else:
            self._dq = np.zeros(7, dtype=float)
        if self._initial_q is None:
            self._initial_q = self._q.copy()

    def _scene_callback(self, message: PerceivedScene) -> None:
        self._latest_scene = copy.deepcopy(message)

    def _control_tick(self) -> None:
        self._owner_pub.publish(String(data=self._state))
        self._state_pub.publish(String(data=self._state))

        if self._state != "EXPLORING":
            self._publish_head(np.zeros(7))
            return
        if self._q is None or self._dq is None or self._initial_q is None:
            return

        target = self._initial_q + self._relative_waypoints[self._waypoint_index]
        error = target - self._q
        command = np.clip(self._gain * error, -self._max_velocity, self._max_velocity)
        self._publish_head(command)

        at_waypoint = float(np.max(np.abs(error))) <= self._position_tolerance
        settled = float(np.linalg.norm(self._dq)) <= self._settle_velocity_norm
        now = time.monotonic()
        if not (at_waypoint and settled):
            self._settled_since = None
            return
        if self._settled_since is None:
            self._settled_since = now
            return
        if now - self._settled_since < self._settle_time_s:
            return

        # Accept at most one scene for this settled waypoint and require a genuinely
        # different joint configuration from previously accepted viewpoints.
        if self._is_distinct_view(self._q) and self._accept_latest_scene():
            self._accepted_view_q.append(self._q.copy())
            self.get_logger().info(
                f"Accepted settled view {len(self._accepted_view_q)} at waypoint "
                f"{self._waypoint_index + 1}/{len(self._relative_waypoints)}."
            )

        if self._should_freeze():
            self._freeze_world()
            return

        self._waypoint_index = (self._waypoint_index + 1) % len(self._relative_waypoints)
        self._settled_since = None

    def _publish_head(self, command: np.ndarray) -> None:
        self._head_pub.publish(Float64MultiArray(data=[float(value) for value in command]))

    def _is_distinct_view(self, q: np.ndarray) -> bool:
        return not any(
            float(np.linalg.norm(q - previous)) < self._minimum_view_separation
            for previous in self._accepted_view_q
        )

    def _accept_latest_scene(self) -> bool:
        scene = self._latest_scene
        if scene is None or scene.stale:
            return False
        confirmed = [
            obj for obj in scene.objects
            if obj.lifecycle_state == PerceivedObject.STATE_CONFIRMED
            and obj.confidence >= self._minimum_confidence
        ]
        if not confirmed:
            return False
        self._scene_template = copy.deepcopy(scene)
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
        for track_id, samples in sorted(self._samples.items()):
            template = copy.deepcopy(samples[-1])
            template.pose.position.x = float(np.mean([sample.pose.position.x for sample in samples]))
            template.pose.position.y = float(np.mean([sample.pose.position.y for sample in samples]))
            template.pose.position.z = float(np.mean([sample.pose.position.z for sample in samples]))

            # Average quaternions after hemisphere alignment to the newest sample.
            reference = np.asarray([
                samples[-1].pose.orientation.x, samples[-1].pose.orientation.y,
                samples[-1].pose.orientation.z, samples[-1].pose.orientation.w,
            ], dtype=float)
            quaternions = []
            for sample in samples:
                quat = np.asarray([
                    sample.pose.orientation.x, sample.pose.orientation.y,
                    sample.pose.orientation.z, sample.pose.orientation.w,
                ], dtype=float)
                if float(np.dot(quat, reference)) < 0.0:
                    quat = -quat
                quaternions.append(quat)
            mean_quat = np.mean(quaternions, axis=0)
            norm = float(np.linalg.norm(mean_quat))
            if norm > 1e-9:
                mean_quat /= norm
                template.pose.orientation.x = float(mean_quat[0])
                template.pose.orientation.y = float(mean_quat[1])
                template.pose.orientation.z = float(mean_quat[2])
                template.pose.orientation.w = float(mean_quat[3])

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
                if dimensions.shape == old_dimensions.shape else math.inf
            )
            if position_drift > self._max_position_drift or dimension_drift > self._max_dimension_drift:
                stable = False
                break
        self._stable_fused_updates = self._stable_fused_updates + 1 if stable else 0

    def _should_freeze(self) -> bool:
        return (
            len(self._accepted_view_q) >= self._minimum_views
            and self._last_fused is not None
            and len(self._last_fused.objects) > 0
            and self._stable_fused_updates >= self._stable_required
        )

    def _freeze_world(self) -> None:
        snapshot = copy.deepcopy(self._last_fused)
        snapshot.converged = True
        snapshot.stale = False
        snapshot.scene_version += 1
        self._snapshot_pub.publish(snapshot)
        self._fused_pub.publish(snapshot)
        self._publish_head(np.zeros(7))
        self._state = "FROZEN"
        self._owner_pub.publish(String(data="QP"))
        self._state_pub.publish(String(data=self._state))
        self.get_logger().info(
            f"World FROZEN after {len(self._accepted_view_q)} settled views with "
            f"{len(snapshot.objects)} fused objects. Head ownership returned to QP."
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = WorldExplorer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # Explicitly relinquish ownership on an orderly shutdown.
        node._owner_pub.publish(String(data="QP"))
        node._publish_head(np.zeros(7))
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
