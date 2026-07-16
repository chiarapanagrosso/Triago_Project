#!/usr/bin/env python3
"""Refine the RGB-D table footprint with a robust minimum-area rectangle.

The C++ tabletop node remains responsible for cloud preprocessing, support-plane
selection, object extraction and tracking.  This node consumes only outputs that
already exist:

* ``/perception/table_cloud``: support-plane inlier points;
* ``/perception/internal/table_pose``: fitted plane origin and basis;
* ``/perception/internal/raw_bounding_boxes``: legacy table/object markers.

It rewrites only the table marker and republishes the corrected table pose.  All
object markers pass through unchanged.  The corrected MarkerArray is sent to
``/perception/internal/bounding_boxes``, where ``scene_contract_adapter`` applies
stable object IDs before publishing the canonical CBF-facing MarkerArray.

This adapter never subscribes to or publishes ``/filtered_cloud`` and is launched
only in RGB-D mode.  Gazebo ground-truth perception is therefore unaffected.
"""

from __future__ import annotations

import copy
import time
from collections import OrderedDict
from typing import Optional, Tuple

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from visualization_msgs.msg import Marker, MarkerArray

from triago_perception.table_footprint import (
    fit_table_footprint,
    quaternion_to_rotation_matrix,
    rotation_matrix_to_quaternion,
)


def _stamp_key(message_header) -> int:
    """Convert a ROS header stamp to an integer nanosecond lookup key."""

    return int(message_header.stamp.sec) * 1_000_000_000 + int(
        message_header.stamp.nanosec
    )


class TableFootprintAdapter(Node):
    """Fit and publish an edge-aligned table rectangle for RGB-D mode."""

    def __init__(self) -> None:
        super().__init__("table_footprint_adapter")

        # Input/output topics are parameters so bag replay and isolated component
        # tests can use private namespaces without editing the implementation.
        self.declare_parameter("input.table_cloud_topic", "/perception/table_cloud")
        self.declare_parameter(
            "input.table_pose_topic", "/perception/internal/table_pose"
        )
        self.declare_parameter(
            "input.bounding_boxes_topic",
            "/perception/internal/raw_bounding_boxes",
        )
        self.declare_parameter(
            "output.table_pose_topic", "/perception/table_pose"
        )
        self.declare_parameter(
            "output.bounding_boxes_topic",
            "/perception/internal/bounding_boxes",
        )

        # Geometry settings.  Padding is intentionally applied after fitting so
        # the measured table dimensions remain independent of safety inflation.
        self._enabled = bool(self.declare_parameter("fit.enabled", True).value)
        self._min_points = int(
            self.declare_parameter("fit.min_points", 100).value
        )
        self._trim_percentile = float(
            self.declare_parameter("fit.trim_percentile", 1.0).value
        )
        self._outward_margin_m = float(
            self.declare_parameter("fit.outward_margin_m", 0.01).value
        )
        self._max_points = int(
            self.declare_parameter("fit.max_points", 12000).value
        )
        self._cache_size = int(
            self.declare_parameter("synchronization.cache_size", 8).value
        )
        self._max_sync_age_wall_s = float(
            self.declare_parameter(
                "synchronization.max_sync_age_wall_s", 1.0
            ).value
        )
        self._fallback_delay_wall_s = float(
            self.declare_parameter(
                "synchronization.fallback_delay_wall_s", 0.25
            ).value
        )

        if self._min_points < 3:
            raise ValueError("fit.min_points must be at least 3")
        if self._max_points < self._min_points:
            raise ValueError("fit.max_points must be >= fit.min_points")
        if self._cache_size < 1:
            raise ValueError("synchronization.cache_size must be positive")

        table_cloud_topic = str(
            self.get_parameter("input.table_cloud_topic").value
        )
        table_pose_topic = str(self.get_parameter("input.table_pose_topic").value)
        raw_boxes_topic = str(
            self.get_parameter("input.bounding_boxes_topic").value
        )
        corrected_pose_topic = str(
            self.get_parameter("output.table_pose_topic").value
        )
        corrected_boxes_topic = str(
            self.get_parameter("output.bounding_boxes_topic").value
        )

        self._boxes_publisher = self.create_publisher(
            MarkerArray, corrected_boxes_topic, 10
        )
        self._pose_publisher = self.create_publisher(
            PoseStamped, corrected_pose_topic, 10
        )

        self.create_subscription(
            PointCloud2,
            table_cloud_topic,
            self._table_cloud_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            PoseStamped,
            table_pose_topic,
            self._table_pose_callback,
            10,
        )
        self.create_subscription(
            MarkerArray,
            raw_boxes_topic,
            self._raw_boxes_callback,
            10,
        )

        # The C++ node publishes pose, table cloud and MarkerArray sequentially,
        # but DDS topics are independent.  Small timestamp-keyed caches make the
        # component robust to cross-topic callback reordering.
        self._clouds: OrderedDict[int, Tuple[np.ndarray, float]] = OrderedDict()
        self._poses: OrderedDict[int, Tuple[PoseStamped, float]] = OrderedDict()
        self._pending_boxes: Optional[Tuple[MarkerArray, float]] = None
        self._last_warning_wall_s = 0.0

        # A short timer guarantees that a missing pose/cloud never blocks all
        # collision markers.  The original MarkerArray is published as fallback.
        self._fallback_timer = self.create_timer(
            max(0.05, self._fallback_delay_wall_s), self._flush_pending_if_expired
        )

        self.get_logger().info(
            "Table footprint adapter active: trim=%.2f%% margin=%.3fm min_points=%d"
            % (
                self._trim_percentile,
                self._outward_margin_m,
                self._min_points,
            )
        )

    def _bounded_insert(self, cache: OrderedDict, key: int, value) -> None:
        """Insert a timestamped value and cap cache memory deterministically."""

        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > self._cache_size:
            cache.popitem(last=False)

    @staticmethod
    def _cloud_to_xyz(message: PointCloud2) -> np.ndarray:
        """Decode XYZ fields while supporting multiple sensor_msgs_py releases."""

        try:
            points = point_cloud2.read_points_numpy(
                message,
                field_names=("x", "y", "z"),
                skip_nans=True,
            )
            array = np.asarray(points)
            if array.dtype.names:
                array = np.column_stack(
                    (array["x"], array["y"], array["z"])
                )
            array = np.asarray(array, dtype=float).reshape((-1, 3))
        except (AttributeError, TypeError, ValueError):
            # ``read_points_numpy`` is unavailable in some older ROS 2 releases.
            # The iterator fallback is slower but correct and remains bounded by
            # ``fit.max_points`` immediately after decoding.
            array = np.asarray(
                list(
                    point_cloud2.read_points(
                        message,
                        field_names=("x", "y", "z"),
                        skip_nans=True,
                    )
                ),
                dtype=float,
            ).reshape((-1, 3))

        return array[np.all(np.isfinite(array), axis=1)]

    def _table_cloud_callback(self, message: PointCloud2) -> None:
        """Cache a bounded set of support-plane inlier points by sensor stamp."""

        key = _stamp_key(message.header)
        if key == 0:
            self._warn("Received table cloud with a zero timestamp; using fallback marker")
            return

        try:
            points = self._cloud_to_xyz(message)
        except Exception as error:  # Keep collision output alive on malformed data.
            self._warn(f"Could not decode table cloud: {error}")
            return

        if points.shape[0] > self._max_points:
            # Deterministic evenly-spaced sampling avoids random test/runtime
            # behavior while bounding convex-hull cost.
            indices = np.linspace(
                0, points.shape[0] - 1, self._max_points, dtype=int
            )
            points = points[indices]

        self._bounded_insert(self._clouds, key, (points, time.monotonic()))
        self._try_process_pending()

    def _table_pose_callback(self, message: PoseStamped) -> None:
        """Cache the support-plane origin and orientation by sensor stamp."""

        key = _stamp_key(message.header)
        if key == 0:
            self._warn("Received table pose with a zero timestamp; using fallback marker")
            return
        self._bounded_insert(
            self._poses,
            key,
            (copy.deepcopy(message), time.monotonic()),
        )
        self._try_process_pending()

    def _raw_boxes_callback(self, message: MarkerArray) -> None:
        """Hold one raw MarkerArray until its table cloud and pose are available."""

        if self._pending_boxes is not None:
            # Never allow a missing synchronization partner to create an
            # unbounded queue.  Publish the older frame unchanged first.
            previous, _ = self._pending_boxes
            self._publish_fallback(previous, "newer MarkerArray arrived")

        self._pending_boxes = (copy.deepcopy(message), time.monotonic())
        self._try_process_pending()

    def _newest_synchronized_input(
        self,
    ) -> Optional[Tuple[np.ndarray, PoseStamped]]:
        """Return the newest common cloud/pose stamp that is still fresh."""

        now = time.monotonic()
        common_keys = set(self._clouds.keys()).intersection(self._poses.keys())
        for key in sorted(common_keys, reverse=True):
            points, cloud_arrival = self._clouds[key]
            pose, pose_arrival = self._poses[key]
            if (
                now - cloud_arrival <= self._max_sync_age_wall_s
                and now - pose_arrival <= self._max_sync_age_wall_s
            ):
                return points, pose
        return None

    def _try_process_pending(self) -> None:
        """Publish the pending frame when a synchronized geometry pair exists."""

        if self._pending_boxes is None:
            return

        message, _ = self._pending_boxes
        synchronized = self._newest_synchronized_input()
        if synchronized is None:
            return

        points, raw_pose = synchronized
        self._pending_boxes = None

        if not self._enabled:
            self._publish_fallback(message, "fit.enabled=false", raw_pose)
            return
        if points.shape[0] < self._min_points:
            self._publish_fallback(
                message,
                f"only {points.shape[0]} table points available",
                raw_pose,
            )
            return

        try:
            self._publish_refined(message, points, raw_pose)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            self._publish_fallback(message, f"footprint fit failed: {error}", raw_pose)

    def _publish_refined(
        self,
        raw_boxes: MarkerArray,
        points: np.ndarray,
        raw_pose: PoseStamped,
    ) -> None:
        """Fit the rectangle and replace only the table marker geometry."""

        quaternion = np.asarray(
            [
                raw_pose.pose.orientation.x,
                raw_pose.pose.orientation.y,
                raw_pose.pose.orientation.z,
                raw_pose.pose.orientation.w,
            ],
            dtype=float,
        )
        rotation = quaternion_to_rotation_matrix(quaternion)
        reference_u = rotation[:, 0]
        normal = rotation[:, 2]
        origin = np.asarray(
            [
                raw_pose.pose.position.x,
                raw_pose.pose.position.y,
                raw_pose.pose.position.z,
            ],
            dtype=float,
        )

        footprint = fit_table_footprint(
            points,
            plane_origin=origin,
            plane_normal=normal,
            reference_u=reference_u,
            trim_percentile=self._trim_percentile,
            outward_margin=self._outward_margin_m,
        )
        refined_rotation = np.column_stack(
            (footprint.axis_u, footprint.axis_v, footprint.normal)
        )
        refined_quaternion = rotation_matrix_to_quaternion(refined_rotation)

        output = copy.deepcopy(raw_boxes)
        table_marker_found = False
        for marker in output.markers:
            if marker.ns != "table_bbox" or marker.action != Marker.ADD:
                continue

            table_marker_found = True
            marker.header = copy.deepcopy(raw_pose.header)
            marker.pose.position.x = float(footprint.center[0])
            marker.pose.position.y = float(footprint.center[1])
            marker.pose.position.z = float(footprint.center[2])
            marker.pose.orientation.x = float(refined_quaternion[0])
            marker.pose.orientation.y = float(refined_quaternion[1])
            marker.pose.orientation.z = float(refined_quaternion[2])
            marker.pose.orientation.w = float(refined_quaternion[3])
            marker.scale.x = max(0.01, 2.0 * footprint.half_extent_u)
            marker.scale.y = max(0.01, 2.0 * footprint.half_extent_v)
            # Keep the existing thickness unchanged in this batch.  Only the
            # in-plane footprint estimate is being modified.

        if not table_marker_found:
            self._publish_fallback(raw_boxes, "table_bbox marker missing", raw_pose)
            return

        corrected_pose = copy.deepcopy(raw_pose)
        corrected_pose.pose.position.x = float(footprint.center[0])
        corrected_pose.pose.position.y = float(footprint.center[1])
        corrected_pose.pose.position.z = float(footprint.center[2])
        corrected_pose.pose.orientation.x = float(refined_quaternion[0])
        corrected_pose.pose.orientation.y = float(refined_quaternion[1])
        corrected_pose.pose.orientation.z = float(refined_quaternion[2])
        corrected_pose.pose.orientation.w = float(refined_quaternion[3])

        self._pose_publisher.publish(corrected_pose)
        self._boxes_publisher.publish(output)
        self.get_logger().debug(
            "Refined table footprint: %.3f x %.3f m from %d retained points"
            % (
                2.0 * footprint.half_extent_u,
                2.0 * footprint.half_extent_v,
                footprint.inlier_count,
            )
        )

    def _publish_fallback(
        self,
        message: MarkerArray,
        reason: str,
        raw_pose: Optional[PoseStamped] = None,
    ) -> None:
        """Forward legacy geometry when robust refinement is unavailable."""

        if raw_pose is not None:
            self._pose_publisher.publish(raw_pose)
        self._boxes_publisher.publish(message)
        self._warn(f"Publishing legacy table footprint: {reason}")

    def _flush_pending_if_expired(self) -> None:
        """Prevent synchronization failures from suppressing collision output."""

        if self._pending_boxes is None:
            return
        message, arrival = self._pending_boxes
        if time.monotonic() - arrival < self._fallback_delay_wall_s:
            return

        self._pending_boxes = None
        pose = None
        if self._poses:
            pose = next(reversed(self._poses.values()))[0]
        self._publish_fallback(message, "synchronization timeout", pose)

    def _warn(self, message: str) -> None:
        """Wall-clock throttle repeated fallback warnings for readable logs."""

        now = time.monotonic()
        if now - self._last_warning_wall_s >= 5.0:
            self.get_logger().warning(message)
            self._last_warning_wall_s = now


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TableFootprintAdapter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
