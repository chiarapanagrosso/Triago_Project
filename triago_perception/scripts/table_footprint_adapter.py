#!/usr/bin/env python3
"""Select one connected tabletop and fit its minimum-area rectangle.

The C++ tabletop node remains responsible for preprocessing, plane detection,
initial object extraction and tracking. This RGB-D-only adapter corrects the
case where one mathematical RANSAC plane contains two physically disconnected
coplanar tables:

* project ``/perception/table_cloud`` into the fitted support plane;
* split the points into radius-connected components;
* select the main component with temporal continuity;
* fit the edge-aligned minimum-area rectangle only to that component;
* remove graspable markers whose centers lie outside the selected footprint;
* keep below-table obstacle markers unchanged for CBF safety;
* fall back to the latest safe geometry instead of suppressing marker output.

The node never subscribes to or publishes ``/filtered_cloud`` and is launched
only when ``perception_source:=rgbd``. Gazebo ground-truth mode is unchanged.
"""

from __future__ import annotations

import copy
import time
from collections import OrderedDict
from typing import Optional, Set, Tuple

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from visualization_msgs.msg import Marker, MarkerArray

from triago_perception.table_components import (
    point_inside_footprint,
    select_surface_component,
)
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
    """Select and publish one physical RGB-D support-surface component."""

    def __init__(self) -> None:
        super().__init__("table_footprint_adapter")

        # Topics are configurable so bag replay and isolated component tests can
        # use private namespaces without changing the implementation.
        self.declare_parameter("input.table_cloud_topic", "/perception/table_cloud")
        self.declare_parameter(
            "input.table_pose_topic", "/perception/internal/table_pose"
        )
        self.declare_parameter(
            "input.bounding_boxes_topic",
            "/perception/internal/raw_bounding_boxes",
        )
        self.declare_parameter("output.table_pose_topic", "/perception/table_pose")
        self.declare_parameter(
            "output.bounding_boxes_topic",
            "/perception/internal/bounding_boxes",
        )
        self.declare_parameter(
            "output.selected_table_cloud_topic",
            "/perception/selected_table_cloud",
        )

        # Connected-component gates. A tolerance greater than the point spacing
        # but much smaller than the physical inter-table gap keeps one tabletop
        # connected while preventing a convex hull from bridging the two tables.
        self._component_enabled = bool(
            self.declare_parameter("component_selection.enabled", True).value
        )
        self._component_cluster_tolerance_m = float(
            self.declare_parameter(
                "component_selection.cluster_tolerance_m", 0.05
            ).value
        )
        self._component_min_points = int(
            self.declare_parameter("component_selection.min_points", 100).value
        )
        self._component_min_area_m2 = float(
            self.declare_parameter("component_selection.min_area_m2", 0.08).value
        )
        self._component_max_center_jump_m = float(
            self.declare_parameter(
                "component_selection.max_center_jump_m", 0.35
            ).value
        )

        # Canonical association policy. Only legacy ``target_<id>`` markers are
        # filtered by the selected tabletop. ``obstacle_<id>`` markers are kept
        # because below-table geometry remains safety-relevant to the CBF.
        self._filter_graspable_markers = bool(
            self.declare_parameter(
                "association.filter_graspable_markers", True
            ).value
        )
        self._association_margin_m = float(
            self.declare_parameter("association.footprint_margin_m", 0.03).value
        )

        # Rectangle fitting settings. Padding is applied only after the selected
        # component has been isolated and fitted.
        self._fit_enabled = bool(self.declare_parameter("fit.enabled", True).value)
        self._fit_min_points = int(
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

        # Cross-topic synchronization remains bounded and fail-safe. The C++
        # publisher emits pose, cloud and markers sequentially, but DDS callbacks
        # can be delivered in another order.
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

        self._validate_parameters()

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
        selected_cloud_topic = str(
            self.get_parameter("output.selected_table_cloud_topic").value
        )

        self._boxes_publisher = self.create_publisher(
            MarkerArray, corrected_boxes_topic, 10
        )
        self._pose_publisher = self.create_publisher(
            PoseStamped, corrected_pose_topic, 10
        )
        self._selected_cloud_publisher = self.create_publisher(
            PointCloud2, selected_cloud_topic, 10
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

        self._clouds: OrderedDict[int, Tuple[np.ndarray, float]] = OrderedDict()
        self._poses: OrderedDict[int, Tuple[PoseStamped, float]] = OrderedDict()
        self._pending_boxes: Optional[Tuple[MarkerArray, float]] = None
        self._last_warning_wall_s = 0.0

        # Temporal state prevents switching between adjacent tables. The initial
        # frame selects the largest valid component; subsequent frames prefer the
        # component nearest this center within max_center_jump_m.
        self._previous_component_center: Optional[np.ndarray] = None

        # The last valid footprint lets fallback frames retain consistent marker
        # filtering. The tuple is (center, axis_u, axis_v, half_u, half_v).
        self._last_footprint = None
        self._published_target_keys: Set[Tuple[str, int]] = set()

        self._fallback_timer = self.create_timer(
            max(0.05, self._fallback_delay_wall_s),
            self._flush_pending_if_expired,
        )

        self.get_logger().info(
            "Table component/footprint adapter active: component_tolerance=%.3fm "
            "component_min_points=%d fit_margin=%.3fm"
            % (
                self._component_cluster_tolerance_m,
                self._component_min_points,
                self._outward_margin_m,
            )
        )

    def _validate_parameters(self) -> None:
        """Reject invalid settings before any collision topic is connected."""

        if self._component_min_points < 3:
            raise ValueError("component_selection.min_points must be at least 3")
        if self._fit_min_points < 3:
            raise ValueError("fit.min_points must be at least 3")
        if self._max_points < max(self._component_min_points, self._fit_min_points):
            raise ValueError("fit.max_points must cover component and fit min_points")
        if self._component_cluster_tolerance_m <= 0.0:
            raise ValueError("component_selection.cluster_tolerance_m must be positive")
        if self._component_min_area_m2 < 0.0:
            raise ValueError("component_selection.min_area_m2 must be non-negative")
        if self._component_max_center_jump_m < 0.0:
            raise ValueError("component_selection.max_center_jump_m must be non-negative")
        if self._association_margin_m < 0.0:
            raise ValueError("association.footprint_margin_m must be non-negative")
        if self._cache_size < 1:
            raise ValueError("synchronization.cache_size must be positive")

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
        """Cache a bounded set of support-plane inliers by sensor timestamp."""

        key = _stamp_key(message.header)
        if key == 0:
            self._warn("Received table cloud with zero timestamp; using fallback")
            return

        try:
            points = self._cloud_to_xyz(message)
        except Exception as error:
            self._warn(f"Could not decode table cloud: {error}")
            return

        if points.shape[0] > self._max_points:
            indices = np.linspace(
                0, points.shape[0] - 1, self._max_points, dtype=int
            )
            points = points[indices]

        self._bounded_insert(self._clouds, key, (points, time.monotonic()))
        self._try_process_pending()

    def _table_pose_callback(self, message: PoseStamped) -> None:
        """Cache the support-plane origin and orientation by sensor timestamp."""

        key = _stamp_key(message.header)
        if key == 0:
            self._warn("Received table pose with zero timestamp; using fallback")
            return
        self._bounded_insert(
            self._poses,
            key,
            (copy.deepcopy(message), time.monotonic()),
        )
        self._try_process_pending()

    def _raw_boxes_callback(self, message: MarkerArray) -> None:
        """Hold one raw MarkerArray until matching plane geometry is available."""

        if self._pending_boxes is not None:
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
        """Publish the pending frame when synchronized plane data is available."""

        if self._pending_boxes is None:
            return

        message, _ = self._pending_boxes
        synchronized = self._newest_synchronized_input()
        if synchronized is None:
            return

        points, raw_pose = synchronized
        self._pending_boxes = None

        if not self._fit_enabled:
            self._publish_fallback(message, "fit.enabled=false", raw_pose)
            return
        if points.shape[0] < max(self._component_min_points, self._fit_min_points):
            self._publish_fallback(
                message,
                f"only {points.shape[0]} table points available",
                raw_pose,
            )
            return

        try:
            self._publish_refined(message, points, raw_pose)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            self._publish_fallback(message, f"component/footprint fit failed: {error}", raw_pose)

    @staticmethod
    def _pose_geometry(raw_pose: PoseStamped):
        """Return plane origin, reference U and normal from the raw table pose."""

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
        origin = np.asarray(
            [
                raw_pose.pose.position.x,
                raw_pose.pose.position.y,
                raw_pose.pose.position.z,
            ],
            dtype=float,
        )
        return origin, rotation[:, 0], rotation[:, 2]

    def _publish_refined(
        self,
        raw_boxes: MarkerArray,
        points: np.ndarray,
        raw_pose: PoseStamped,
    ) -> None:
        """Select one connected table, fit it, and filter graspable markers."""

        origin, reference_u, normal = self._pose_geometry(raw_pose)
        selected_points = points
        selection_reason = "component_selection.disabled"
        valid_component_count = 1

        if self._component_enabled:
            selection = select_surface_component(
                points,
                plane_origin=origin,
                plane_normal=normal,
                reference_u=reference_u,
                cluster_tolerance_m=self._component_cluster_tolerance_m,
                min_points=self._component_min_points,
                min_area_m2=self._component_min_area_m2,
                previous_center_xyz=self._previous_component_center,
                max_center_jump_m=self._component_max_center_jump_m,
            )
            selected_points = selection.selected.points_xyz
            self._previous_component_center = selection.selected.center_xyz.copy()
            selection_reason = selection.selection_reason
            valid_component_count = selection.valid_component_count

        if selected_points.shape[0] < self._fit_min_points:
            raise ValueError(
                f"selected component has only {selected_points.shape[0]} points"
            )

        footprint = fit_table_footprint(
            selected_points,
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

        self._last_footprint = (
            footprint.center.copy(),
            footprint.axis_u.copy(),
            footprint.axis_v.copy(),
            float(footprint.half_extent_u),
            float(footprint.half_extent_v),
        )

        output = self._rewrite_markers(raw_boxes, raw_pose, footprint, refined_quaternion)

        corrected_pose = copy.deepcopy(raw_pose)
        corrected_pose.pose.position.x = float(footprint.center[0])
        corrected_pose.pose.position.y = float(footprint.center[1])
        corrected_pose.pose.position.z = float(footprint.center[2])
        corrected_pose.pose.orientation.x = float(refined_quaternion[0])
        corrected_pose.pose.orientation.y = float(refined_quaternion[1])
        corrected_pose.pose.orientation.z = float(refined_quaternion[2])
        corrected_pose.pose.orientation.w = float(refined_quaternion[3])

        selected_cloud = point_cloud2.create_cloud_xyz32(
            copy.deepcopy(raw_pose.header),
            selected_points.astype(np.float32).tolist(),
        )
        self._selected_cloud_publisher.publish(selected_cloud)
        self._pose_publisher.publish(corrected_pose)
        self._boxes_publisher.publish(output)

        self.get_logger().debug(
            "Selected table component: reason=%s valid_components=%d points=%d "
            "footprint=%.3f x %.3f m"
            % (
                selection_reason,
                valid_component_count,
                selected_points.shape[0],
                2.0 * footprint.half_extent_u,
                2.0 * footprint.half_extent_v,
            )
        )

    def _rewrite_markers(
        self,
        raw_boxes: MarkerArray,
        raw_pose: PoseStamped,
        footprint,
        refined_quaternion: np.ndarray,
    ) -> MarkerArray:
        """Replace table geometry and remove targets outside the chosen table."""

        output = MarkerArray()
        current_target_keys: Set[Tuple[str, int]] = set()
        explicitly_deleted: Set[Tuple[str, int]] = set()
        table_marker_found = False

        for original in raw_boxes.markers:
            marker = copy.deepcopy(original)
            key = (marker.ns, int(marker.id))

            if marker.ns == "table_bbox" and marker.action == Marker.ADD:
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
                output.markers.append(marker)
                continue

            if marker.action in (Marker.DELETE, Marker.DELETEALL):
                output.markers.append(marker)
                explicitly_deleted.add(key)
                continue

            if (
                self._filter_graspable_markers
                and marker.ns.startswith("target_")
                and marker.action == Marker.ADD
            ):
                inside = point_inside_footprint(
                    point_xyz=(
                        marker.pose.position.x,
                        marker.pose.position.y,
                        marker.pose.position.z,
                    ),
                    center_xyz=footprint.center,
                    axis_u=footprint.axis_u,
                    axis_v=footprint.axis_v,
                    half_extent_u=footprint.half_extent_u,
                    half_extent_v=footprint.half_extent_v,
                    margin_m=self._association_margin_m,
                )
                if not inside:
                    continue
                current_target_keys.add(key)

            output.markers.append(marker)

        if not table_marker_found:
            raise ValueError("table_bbox marker missing")

        # RViz and the CBF retain old markers until a DELETE arrives. Emit an
        # explicit DELETE when a target that was previously inside the selected
        # table is now outside it or no longer appears in the current frame.
        for namespace, marker_id in sorted(
            self._published_target_keys - current_target_keys - explicitly_deleted
        ):
            delete_marker = Marker()
            delete_marker.header = copy.deepcopy(raw_pose.header)
            delete_marker.ns = namespace
            delete_marker.id = marker_id
            delete_marker.action = Marker.DELETE
            output.markers.append(delete_marker)

        self._published_target_keys = current_target_keys
        return output

    def _filter_with_last_footprint(self, message: MarkerArray) -> MarkerArray:
        """Keep fallback marker association consistent with the last valid table."""

        if self._last_footprint is None or not self._filter_graspable_markers:
            return message

        center, axis_u, axis_v, half_u, half_v = self._last_footprint
        output = MarkerArray()
        current_target_keys: Set[Tuple[str, int]] = set()
        explicitly_deleted: Set[Tuple[str, int]] = set()

        for original in message.markers:
            marker = copy.deepcopy(original)
            key = (marker.ns, int(marker.id))
            if marker.action in (Marker.DELETE, Marker.DELETEALL):
                output.markers.append(marker)
                explicitly_deleted.add(key)
                continue
            if marker.ns.startswith("target_") and marker.action == Marker.ADD:
                if not point_inside_footprint(
                    (
                        marker.pose.position.x,
                        marker.pose.position.y,
                        marker.pose.position.z,
                    ),
                    center,
                    axis_u,
                    axis_v,
                    half_u,
                    half_v,
                    self._association_margin_m,
                ):
                    continue
                current_target_keys.add(key)
            output.markers.append(marker)

        for namespace, marker_id in sorted(
            self._published_target_keys - current_target_keys - explicitly_deleted
        ):
            delete_marker = Marker()
            delete_marker.ns = namespace
            delete_marker.id = marker_id
            delete_marker.action = Marker.DELETE
            output.markers.append(delete_marker)

        self._published_target_keys = current_target_keys
        return output

    def _publish_fallback(
        self,
        message: MarkerArray,
        reason: str,
        raw_pose: Optional[PoseStamped] = None,
    ) -> None:
        """Forward safe geometry when component selection or fitting is unavailable."""

        if raw_pose is not None:
            self._pose_publisher.publish(raw_pose)
        self._boxes_publisher.publish(self._filter_with_last_footprint(message))
        self._warn(f"Publishing fallback table geometry: {reason}")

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
