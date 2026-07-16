#!/usr/bin/env python3
"""Normalize RGB-D perception output before exposing canonical scene topics.

The existing tabletop perception node remains responsible for point-cloud
processing, table segmentation, clustering and tracking. In RGB-D mode its
scene and MarkerArray outputs are remapped to internal topics. This adapter then
publishes the canonical contract consumed by CBF, grasp and diagnostics:

* role-independent object IDs: ``object_<track_id>``;
* support-surface orientation, extents and measured confidence;
* convergence that cannot succeed with an empty confirmed-object set;
* a transient-local world snapshot generated from the normalized scene.

Gazebo ground-truth mode does not start this node and is therefore unaffected.
"""

from __future__ import annotations

import copy
from typing import Optional, Tuple

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from std_msgs.msg import Bool
from visualization_msgs.msg import Marker, MarkerArray

from triago_perception.scene_contract import (
    ConvergenceGate,
    ConvergenceSettings,
    TrackedSample,
    stable_object_id,
    support_surface_confidence,
)
from triago_perception_msgs.msg import PerceivedObject, PerceivedScene


class SceneContractAdapter(Node):
    """Publish a stable, downstream-facing scene contract for RGB-D mode."""

    def __init__(self) -> None:
        super().__init__("scene_contract_adapter")

        # Internal topics are intentionally separate from canonical output.
        # This prevents the legacy scene publisher and the adapter from becoming
        # simultaneous publishers on the CBF-facing topic.
        self.declare_parameter(
            "internal.tracked_scene_topic",
            "/perception/internal/tracked_scene",
        )
        self.declare_parameter(
            "internal.bounding_boxes_topic",
            "/perception/internal/bounding_boxes",
        )
        self.declare_parameter("scene_stale_topic", "/perception/scene_stale")
        self.declare_parameter("tracked_scene_topic", "/perception/tracked_scene")
        self.declare_parameter("world_snapshot_topic", "/perception/world_snapshot")
        self.declare_parameter("bounding_boxes_topic", "/perception/bounding_boxes")

        # Convergence settings mirror the existing node defaults, with one
        # important addition: at least one confirmed object is required.
        min_confirmed_objects = int(
            self.declare_parameter(
                "convergence.min_confirmed_objects", 1
            ).value
        )
        min_object_confidence = float(
            self.declare_parameter(
                "convergence.min_object_confidence", 0.60
            ).value
        )
        max_position_drift_m = float(
            self.declare_parameter(
                "convergence.max_position_drift_m", 0.01
            ).value
        )
        max_dimension_drift_m = float(
            self.declare_parameter(
                "convergence.max_dimension_drift_m", 0.01
            ).value
        )
        stable_frames_required = int(
            self.declare_parameter(
                "convergence.stable_frames_required", 5
            ).value
        )

        self._gate = ConvergenceGate(
            ConvergenceSettings(
                confirmed_state=PerceivedObject.STATE_CONFIRMED,
                min_confirmed_objects=min_confirmed_objects,
                min_object_confidence=min_object_confidence,
                max_position_drift_m=max_position_drift_m,
                max_dimension_drift_m=max_dimension_drift_m,
                stable_frames_required=stable_frames_required,
            )
        )

        # Latest watchdog state. Start stale until the watchdog explicitly
        # reports a healthy stream; this is conservative during startup.
        self._scene_stale = True
        self._last_published_scene: Optional[PerceivedScene] = None

        # The table footprint is currently observable in the table Marker but
        # not populated in SupportSurface. Cache the last two table signatures
        # so scene messages can be completed and assigned temporal confidence.
        self._latest_table_marker: Optional[Marker] = None
        self._previous_table_center: Optional[Tuple[float, float, float]] = None
        self._previous_table_extents: Optional[Tuple[float, float]] = None

        internal_scene_topic = str(
            self.get_parameter("internal.tracked_scene_topic").value
        )
        internal_boxes_topic = str(
            self.get_parameter("internal.bounding_boxes_topic").value
        )
        stale_topic = str(self.get_parameter("scene_stale_topic").value)
        tracked_scene_topic = str(self.get_parameter("tracked_scene_topic").value)
        snapshot_topic = str(self.get_parameter("world_snapshot_topic").value)
        boxes_topic = str(self.get_parameter("bounding_boxes_topic").value)

        self._tracked_scene_publisher = self.create_publisher(
            PerceivedScene, tracked_scene_topic, 10
        )

        # Match the original world-snapshot contract: reliable and
        # transient-local, so a late subscriber receives the latest snapshot.
        snapshot_qos = QoSProfile(depth=1)
        snapshot_qos.reliability = ReliabilityPolicy.RELIABLE
        snapshot_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self._snapshot_publisher = self.create_publisher(
            PerceivedScene, snapshot_topic, snapshot_qos
        )
        self._boxes_publisher = self.create_publisher(
            MarkerArray, boxes_topic, 10
        )

        self.create_subscription(
            PerceivedScene,
            internal_scene_topic,
            self._scene_callback,
            10,
        )
        self.create_subscription(
            MarkerArray,
            internal_boxes_topic,
            self._boxes_callback,
            10,
        )
        self.create_subscription(Bool, stale_topic, self._stale_callback, 10)

        self.get_logger().info(
            "RGB-D scene contract adapter active: internal scene='%s', "
            "canonical scene='%s', min_confirmed_objects=%d"
            % (
                internal_scene_topic,
                tracked_scene_topic,
                min_confirmed_objects,
            )
        )

    @staticmethod
    def _is_legacy_object_namespace(namespace: str) -> bool:
        """Return true only for legacy RGB-D track marker namespaces."""

        return namespace.startswith("target_") or namespace.startswith("obstacle_")

    def _boxes_callback(self, incoming: MarkerArray) -> None:
        """Rewrite object marker namespaces and cache the table footprint."""

        output = copy.deepcopy(incoming)

        for marker in output.markers:
            if marker.action == Marker.DELETEALL:
                continue

            if marker.ns == "table_bbox" and marker.action == Marker.ADD:
                # Cache the table Marker before publishing. Its scale is the full
                # U/V footprint and its quaternion carries the surface basis.
                if self._latest_table_marker is not None:
                    previous = self._latest_table_marker
                    self._previous_table_center = (
                        previous.pose.position.x,
                        previous.pose.position.y,
                        previous.pose.position.z,
                    )
                    self._previous_table_extents = (
                        0.5 * previous.scale.x,
                        0.5 * previous.scale.y,
                    )
                self._latest_table_marker = copy.deepcopy(marker)
                continue

            if self._is_legacy_object_namespace(marker.ns):
                # Marker.id is the numeric track ID in the current C++ node.
                # Using it here keeps ADD and DELETE actions on one stable name,
                # even if an object's semantic role changes later.
                marker.ns = stable_object_id(int(marker.id))

        self._boxes_publisher.publish(output)

    def _stale_callback(self, message: Bool) -> None:
        """Update stream freshness and immediately invalidate cached scenes."""

        was_stale = self._scene_stale
        self._scene_stale = bool(message.data)

        if self._scene_stale:
            self._gate.reset()

            # Do not leave a previously converged scene visible as current while
            # the input stream is stale. Republish the last scene with explicit
            # stale/non-converged metadata as soon as the watchdog changes.
            if self._last_published_scene is not None:
                invalidated = copy.deepcopy(self._last_published_scene)
                invalidated.stale = True
                invalidated.converged = False
                self._tracked_scene_publisher.publish(invalidated)
                self._last_published_scene = invalidated

        if was_stale != self._scene_stale:
            self.get_logger().info(
                "Canonical scene freshness changed: stale=%s"
                % self._scene_stale
            )

    def _complete_support_surface(self, scene: PerceivedScene) -> None:
        """Populate support orientation, half-extents and confidence."""

        if not scene.surfaces or self._latest_table_marker is None:
            return

        marker = self._latest_table_marker
        half_extent_u = max(0.0, 0.5 * float(marker.scale.x))
        half_extent_v = max(0.0, 0.5 * float(marker.scale.y))
        center = (
            float(marker.pose.position.x),
            float(marker.pose.position.y),
            float(marker.pose.position.z),
        )
        extents = (half_extent_u, half_extent_v)

        for surface in scene.surfaces:
            surface.half_extent_u = half_extent_u
            surface.half_extent_v = half_extent_v
            surface.orientation = copy.deepcopy(marker.pose.orientation)
            surface.confidence = support_surface_confidence(
                normal=(
                    float(surface.normal.x),
                    float(surface.normal.y),
                    float(surface.normal.z),
                ),
                half_extent_u=half_extent_u,
                half_extent_v=half_extent_v,
                current_center=center,
                current_extents=extents,
                previous_center=self._previous_table_center,
                previous_extents=self._previous_table_extents,
            )

    @staticmethod
    def _tracked_samples(scene: PerceivedScene):
        """Convert ROS objects to the pure convergence representation."""

        return [
            TrackedSample(
                track_id=int(obj.track_id),
                confidence=float(obj.confidence),
                lifecycle_state=int(obj.lifecycle_state),
                position=(
                    float(obj.pose.position.x),
                    float(obj.pose.position.y),
                    float(obj.pose.position.z),
                ),
                dimensions=tuple(float(value) for value in obj.dimensions),
            )
            for obj in scene.objects
        ]

    def _scene_callback(self, incoming: PerceivedScene) -> None:
        """Normalize IDs and publish canonical tracked scene/snapshot output."""

        scene = copy.deepcopy(incoming)

        # Object identity is permanent and role-independent. Role remains in
        # PerceivedObject.role and may change without renaming the object.
        for obj in scene.objects:
            obj.object_id = stable_object_id(int(obj.track_id))

        self._complete_support_surface(scene)

        # The dedicated watchdog is the authoritative input-freshness signal.
        # The legacy scene.stale flag is ORed in defensively during transition.
        effective_stale = self._scene_stale or bool(scene.stale)
        result = self._gate.update(
            self._tracked_samples(scene),
            stale=effective_stale,
        )

        scene.stale = effective_stale
        scene.converged = result.converged
        scene.scene_version = result.scene_version

        self._tracked_scene_publisher.publish(scene)
        self._last_published_scene = copy.deepcopy(scene)

        if result.converged:
            snapshot = copy.deepcopy(scene)
            snapshot.objects = [
                obj
                for obj in snapshot.objects
                if obj.lifecycle_state == PerceivedObject.STATE_CONFIRMED
            ]
            self._snapshot_publisher.publish(snapshot)

        self.get_logger().debug(
            "convergence=%s stable_frames=%d confirmed=%d reason=%s"
            % (
                result.converged,
                result.stable_frame_count,
                result.confirmed_object_count,
                result.reason,
            )
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SceneContractAdapter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
