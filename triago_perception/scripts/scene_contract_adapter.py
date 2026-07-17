#!/usr/bin/env python3
"""Normalize RGB-D perception output before exposing canonical scene topics.

The existing tabletop perception node remains responsible for point-cloud
processing, table segmentation, clustering and tracking. RGB-D table geometry
first passes through ``table_footprint_adapter``; this node then publishes the
canonical contract consumed by CBF, grasp and diagnostics:

* role-independent object IDs: ``object_<track_id>``;
* support-surface orientation, center, extents and measured confidence;
* removal of graspable objects outside the selected connected tabletop;
* convergence that cannot succeed with an empty confirmed-object set;
* a transient-local world snapshot generated from the normalized scene.

Gazebo ground-truth mode does not start this node and is therefore unaffected.
"""

from __future__ import annotations

import copy
from typing import Optional, Tuple

import numpy as np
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
from triago_perception.table_components import point_inside_footprint
from triago_perception.table_footprint import quaternion_to_rotation_matrix
from triago_perception_msgs.msg import PerceivedObject, PerceivedScene


class SceneContractAdapter(Node):
    """Publish a stable, selected-surface scene contract for RGB-D mode."""

    def __init__(self) -> None:
        super().__init__("scene_contract_adapter")

        # Internal topics are intentionally separate from canonical output. This
        # prevents legacy and normalized publishers from competing downstream.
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

        # Graspable objects are associated with the selected connected support
        # surface. Obstacles remain available regardless of the table footprint.
        self._filter_graspables_outside_surface = bool(
            self.declare_parameter(
                "association.filter_graspables_outside_surface", True
            ).value
        )
        self._association_margin_m = float(
            self.declare_parameter("association.footprint_margin_m", 0.03).value
        )
        if self._association_margin_m < 0.0:
            raise ValueError("association.footprint_margin_m must be non-negative")

        # Convergence settings mirror the established defaults, with the explicit
        # requirement that at least one confirmed object exists.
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

        # Start stale until the watchdog explicitly reports a healthy stream.
        self._scene_stale = True
        self._last_published_scene: Optional[PerceivedScene] = None

        # The corrected table marker is the authoritative selected-surface frame.
        # Cache two consecutive signatures for surface confidence estimation.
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
            "canonical scene='%s', min_confirmed_objects=%d, "
            "filter_graspables_outside_surface=%s"
            % (
                internal_scene_topic,
                tracked_scene_topic,
                min_confirmed_objects,
                self._filter_graspables_outside_surface,
            )
        )

    @staticmethod
    def _is_legacy_object_namespace(namespace: str) -> bool:
        """Return true only for legacy RGB-D track marker namespaces."""

        return namespace.startswith("target_") or namespace.startswith("obstacle_")

    def _boxes_callback(self, incoming: MarkerArray) -> None:
        """Rewrite object marker namespaces and cache selected table geometry."""

        output = copy.deepcopy(incoming)

        for marker in output.markers:
            if marker.action == Marker.DELETEALL:
                continue

            if marker.ns == "table_bbox" and marker.action == Marker.ADD:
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
                marker.ns = stable_object_id(int(marker.id))

        self._boxes_publisher.publish(output)

    def _stale_callback(self, message: Bool) -> None:
        """Update stream freshness and immediately invalidate cached scenes."""

        was_stale = self._scene_stale
        self._scene_stale = bool(message.data)

        if self._scene_stale:
            self._gate.reset()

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

    def _table_geometry(self):
        """Return selected table center, axes and half-extents, or ``None``."""

        marker = self._latest_table_marker
        if marker is None:
            return None

        quaternion = np.asarray(
            [
                marker.pose.orientation.x,
                marker.pose.orientation.y,
                marker.pose.orientation.z,
                marker.pose.orientation.w,
            ],
            dtype=float,
        )
        try:
            rotation = quaternion_to_rotation_matrix(quaternion)
        except ValueError:
            return None

        center = np.asarray(
            [
                marker.pose.position.x,
                marker.pose.position.y,
                marker.pose.position.z,
            ],
            dtype=float,
        )
        return (
            center,
            rotation[:, 0],
            rotation[:, 1],
            max(0.0, 0.5 * float(marker.scale.x)),
            max(0.0, 0.5 * float(marker.scale.y)),
        )

    def _filter_objects_for_selected_surface(self, scene: PerceivedScene) -> None:
        """Remove graspable tracks whose centers belong to another tabletop."""

        if not self._filter_graspables_outside_surface:
            return
        geometry = self._table_geometry()
        if geometry is None:
            # During startup, preserve the legacy scene rather than dropping all
            # objects before the first corrected table marker arrives.
            return

        center, axis_u, axis_v, half_u, half_v = geometry
        retained = []
        removed = 0
        for obj in scene.objects:
            if obj.role != PerceivedObject.ROLE_GRASPABLE:
                retained.append(obj)
                continue

            inside = point_inside_footprint(
                point_xyz=(
                    obj.pose.position.x,
                    obj.pose.position.y,
                    obj.pose.position.z,
                ),
                center_xyz=center,
                axis_u=axis_u,
                axis_v=axis_v,
                half_extent_u=half_u,
                half_extent_v=half_v,
                margin_m=self._association_margin_m,
            )
            if inside:
                retained.append(obj)
            else:
                removed += 1

        scene.objects = retained
        if removed:
            self.get_logger().debug(
                "Excluded %d graspable track(s) outside selected table footprint"
                % removed
            )

    def _complete_support_surface(self, scene: PerceivedScene) -> None:
        """Populate selected support center, orientation, extents and confidence."""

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
            # The corrected marker represents the selected connected component,
            # so its center replaces the old centroid spanning multiple tables.
            surface.centroid.x = center[0]
            surface.centroid.y = center[1]
            surface.centroid.z = center[2]
            surface.surface_height_m = center[2]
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
        """Normalize IDs, surface association and canonical convergence output."""

        scene = copy.deepcopy(incoming)

        # Apply support-surface association before convergence so neighbouring
        # table objects cannot satisfy min_confirmed_objects or enter snapshots.
        self._filter_objects_for_selected_surface(scene)

        for obj in scene.objects:
            obj.object_id = stable_object_id(int(obj.track_id))

        self._complete_support_surface(scene)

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
