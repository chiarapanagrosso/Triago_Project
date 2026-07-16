#!/usr/bin/env python3
"""Recognize upright boxes/cylinders before publishing the canonical scene.

The legacy C++ perception node keeps ownership of preprocessing, clustering,
tracking and conservative OBB generation. This RGB-D-only adapter combines:

* ``/perception/objects_cloud`` for geometric evidence;
* the table-corrected internal MarkerArray for per-track OBB crops;
* the internal tracked scene for persistent object metadata.

Only graspable ``target_<track_id>`` objects are classified in this batch.
Below-table obstacles remain conservative boxes until their separate cleanup.
Ambiguous or missing evidence becomes SHAPE_UNKNOWN while retaining the OBB as
safe collision geometry.
"""

from __future__ import annotations

import copy
import time
from collections import OrderedDict
from typing import Dict, Optional, Tuple

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from visualization_msgs.msg import Marker, MarkerArray

from triago_perception.primitive_shapes import (
    SHAPE_BOX,
    SHAPE_CYLINDER,
    SHAPE_UNKNOWN,
    PrimitiveFit,
    PrimitiveHypothesis,
    ShapeHysteresisState,
    crop_points_to_oriented_box,
    fit_upright_primitives,
    select_candidate,
    update_shape_hysteresis,
)
from triago_perception.table_footprint import quaternion_to_rotation_matrix
from triago_perception_msgs.msg import PerceivedObject, PerceivedScene


def _stamp_key(header) -> int:
    """Convert a ROS header timestamp to an integer nanosecond key."""

    return int(header.stamp.sec) * 1_000_000_000 + int(header.stamp.nanosec)


def _marker_array_stamp(message: MarkerArray) -> int:
    """Read the corrected table marker stamp used to synchronize one frame."""

    for marker in message.markers:
        if marker.ns == "table_bbox":
            key = _stamp_key(marker.header)
            if key != 0:
                return key
    for marker in message.markers:
        key = _stamp_key(marker.header)
        if key != 0:
            return key
    return 0


def _marker_rotation(marker: Marker) -> np.ndarray:
    """Return the marker's normalized world-from-local rotation matrix."""

    quaternion = np.asarray(
        [
            marker.pose.orientation.x,
            marker.pose.orientation.y,
            marker.pose.orientation.z,
            marker.pose.orientation.w,
        ],
        dtype=float,
    )
    return quaternion_to_rotation_matrix(quaternion)


def _marker_center(marker: Marker) -> np.ndarray:
    return np.asarray(
        [
            marker.pose.position.x,
            marker.pose.position.y,
            marker.pose.position.z,
        ],
        dtype=float,
    )


def _marker_dimensions(marker: Marker) -> np.ndarray:
    return np.asarray(
        [marker.scale.x, marker.scale.y, marker.scale.z],
        dtype=float,
    )


class ObjectShapeAdapter(Node):
    """Classify persistent graspable tracks as BOX, CYLINDER, or UNKNOWN."""

    def __init__(self) -> None:
        super().__init__("object_shape_adapter")

        # Topic parameters keep the adapter usable for bag replay and isolated
        # component tests without changing its implementation.
        self.declare_parameter(
            "input.objects_cloud_topic", "/perception/objects_cloud"
        )
        self.declare_parameter(
            "input.bounding_boxes_topic",
            "/perception/internal/geometry_bounding_boxes",
        )
        self.declare_parameter(
            "input.tracked_scene_topic", "/perception/internal/tracked_scene"
        )
        self.declare_parameter(
            "output.bounding_boxes_topic", "/perception/internal/bounding_boxes"
        )
        self.declare_parameter(
            "output.tracked_scene_topic",
            "/perception/internal/shaped_tracked_scene",
        )

        # Point association uses the conservative OBB plus a small margin. This
        # margin absorbs tracking/measurement jitter without allowing adjacent
        # objects to share substantial point sets.
        self._crop_padding_m = float(
            self.declare_parameter("fit.crop_padding_m", 0.012).value
        )
        self._min_points = int(
            self.declare_parameter("fit.min_points", 50).value
        )
        self._trim_percentile = float(
            self.declare_parameter("fit.trim_percentile", 1.0).value
        )
        self._side_band_fraction = float(
            self.declare_parameter("fit.side_band_fraction", 0.15).value
        )
        self._max_cylinder_xy_aspect = float(
            self.declare_parameter("fit.max_cylinder_xy_aspect", 1.35).value
        )

        # Conservative selection: weak or nearly tied fits remain UNKNOWN.
        self._min_shape_confidence = float(
            self.declare_parameter("selection.min_confidence", 0.50).value
        )
        self._min_score_margin = float(
            self.declare_parameter("selection.min_score_margin", 0.08).value
        )
        self._confirmation_frames = int(
            self.declare_parameter("selection.confirmation_frames", 2).value
        )
        self._switch_frames = int(
            self.declare_parameter("selection.switch_frames", 3).value
        )

        # Padding is applied after fitting and therefore represents collision
        # inflation rather than measured object size.
        self._marker_padding_m = float(
            self.declare_parameter("marker.padding_m", 0.005).value
        )

        self._cache_size = int(
            self.declare_parameter("synchronization.cache_size", 8).value
        )
        self._max_sync_age_wall_s = float(
            self.declare_parameter(
                "synchronization.max_sync_age_wall_s", 1.5
            ).value
        )
        self._fallback_delay_wall_s = float(
            self.declare_parameter(
                "synchronization.fallback_delay_wall_s", 0.35
            ).value
        )

        if self._crop_padding_m < 0.0 or self._marker_padding_m < 0.0:
            raise ValueError("shape adapter padding values must be non-negative")
        if self._min_points < 20:
            raise ValueError("fit.min_points must be at least 20")
        if self._confirmation_frames < 1 or self._switch_frames < 1:
            raise ValueError("shape hysteresis frame counts must be positive")
        if self._cache_size < 1:
            raise ValueError("synchronization.cache_size must be positive")

        cloud_topic = str(self.get_parameter("input.objects_cloud_topic").value)
        boxes_topic = str(self.get_parameter("input.bounding_boxes_topic").value)
        scene_topic = str(self.get_parameter("input.tracked_scene_topic").value)
        output_boxes_topic = str(
            self.get_parameter("output.bounding_boxes_topic").value
        )
        output_scene_topic = str(
            self.get_parameter("output.tracked_scene_topic").value
        )

        self._boxes_publisher = self.create_publisher(
            MarkerArray, output_boxes_topic, 10
        )
        self._scene_publisher = self.create_publisher(
            PerceivedScene, output_scene_topic, 10
        )

        self.create_subscription(
            PointCloud2,
            cloud_topic,
            self._cloud_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            MarkerArray,
            boxes_topic,
            self._boxes_callback,
            10,
        )
        self.create_subscription(
            PerceivedScene,
            scene_topic,
            self._scene_callback,
            10,
        )

        # All three streams refer to the same sensor frame. The table marker has
        # a corrected non-zero stamp and provides the MarkerArray synchronization
        # key even though legacy object markers themselves have no stamp.
        self._clouds: OrderedDict[int, Tuple[np.ndarray, float]] = OrderedDict()
        self._boxes: OrderedDict[int, Tuple[MarkerArray, float]] = OrderedDict()
        self._scenes: OrderedDict[int, Tuple[PerceivedScene, float]] = OrderedDict()

        # Per-track hysteresis and last chosen fit are independent of callback
        # ordering and survive ordinary confirmed/occluded transitions.
        self._shape_states: Dict[int, ShapeHysteresisState] = {}
        self._last_hypotheses: Dict[int, PrimitiveHypothesis] = {}

        self._last_warning_wall_s = 0.0
        self._fallback_timer = self.create_timer(
            max(0.05, self._fallback_delay_wall_s),
            self._flush_expired_frames,
        )

        self.get_logger().info(
            "Object shape adapter active: min_points=%d confidence>=%.2f "
            "margin>=%.2f confirmation=%d switch=%d"
            % (
                self._min_points,
                self._min_shape_confidence,
                self._min_score_margin,
                self._confirmation_frames,
                self._switch_frames,
            )
        )

    def _bounded_insert(self, cache: OrderedDict, key: int, value) -> None:
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > self._cache_size:
            cache.popitem(last=False)

    @staticmethod
    def _cloud_to_xyz(message: PointCloud2) -> np.ndarray:
        """Decode XYZ while supporting older sensor_msgs_py releases."""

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

    def _cloud_callback(self, message: PointCloud2) -> None:
        key = _stamp_key(message.header)
        if key == 0:
            self._warn("objects_cloud has a zero stamp; shape frame ignored")
            return
        try:
            points = self._cloud_to_xyz(message)
        except Exception as error:
            self._warn(f"Could not decode objects_cloud: {error}")
            return
        self._bounded_insert(
            self._clouds,
            key,
            (points, time.monotonic()),
        )
        self._try_process_key(key)

    def _boxes_callback(self, message: MarkerArray) -> None:
        key = _marker_array_stamp(message)
        if key == 0:
            self._warn("Internal MarkerArray has no usable frame stamp")
            return

        # DELETE actions end the corresponding shape-memory lifetime.
        for marker in message.markers:
            if marker.action in (Marker.DELETE, Marker.DELETEALL):
                if marker.action == Marker.DELETEALL:
                    self._shape_states.clear()
                    self._last_hypotheses.clear()
                else:
                    self._shape_states.pop(int(marker.id), None)
                    self._last_hypotheses.pop(int(marker.id), None)

        self._bounded_insert(
            self._boxes,
            key,
            (copy.deepcopy(message), time.monotonic()),
        )
        self._try_process_key(key)

    def _scene_callback(self, message: PerceivedScene) -> None:
        key = _stamp_key(message.header)
        if key == 0:
            self._warn("Internal tracked scene has a zero stamp")
            return
        self._bounded_insert(
            self._scenes,
            key,
            (copy.deepcopy(message), time.monotonic()),
        )
        self._try_process_key(key)

    def _try_process_key(self, key: int) -> None:
        """Process a frame only after cloud, markers, and scene are available."""

        if key not in self._clouds or key not in self._boxes or key not in self._scenes:
            return

        points, cloud_arrival = self._clouds.pop(key)
        boxes, boxes_arrival = self._boxes.pop(key)
        scene, scene_arrival = self._scenes.pop(key)
        now = time.monotonic()
        if max(
            now - cloud_arrival,
            now - boxes_arrival,
            now - scene_arrival,
        ) > self._max_sync_age_wall_s:
            self._publish_fallback(
                boxes,
                scene,
                "synchronized shape inputs exceeded max age",
            )
            return

        try:
            shaped_boxes, shaped_scene = self._classify_frame(
                points,
                boxes,
                scene,
            )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            self._publish_fallback(boxes, scene, f"shape fitting failed: {error}")
            return

        self._boxes_publisher.publish(shaped_boxes)
        self._scene_publisher.publish(shaped_scene)

    def _classify_frame(
        self,
        points_world: np.ndarray,
        incoming_boxes: MarkerArray,
        incoming_scene: PerceivedScene,
    ) -> Tuple[MarkerArray, PerceivedScene]:
        """Classify each graspable marker and update its structured object."""

        output_boxes = copy.deepcopy(incoming_boxes)
        output_scene = copy.deepcopy(incoming_scene)
        objects_by_track = {
            int(obj.track_id): obj for obj in output_scene.objects
        }
        seen_target_ids = set()

        for marker in output_boxes.markers:
            if marker.action != Marker.ADD or not marker.ns.startswith("target_"):
                continue

            track_id = int(marker.id)
            seen_target_ids.add(track_id)
            obj = objects_by_track.get(track_id)
            if obj is None:
                continue

            center_world = _marker_center(marker)
            rotation = _marker_rotation(marker)
            reference_dimensions = _marker_dimensions(marker)
            local_points = crop_points_to_oriented_box(
                points_world,
                center_world=center_world,
                rotation_world_from_local=rotation,
                full_dimensions=reference_dimensions,
                padding_m=self._crop_padding_m,
            )

            fit: Optional[PrimitiveFit] = None
            observed_shape = SHAPE_UNKNOWN
            if local_points.shape[0] >= self._min_points:
                fit = fit_upright_primitives(
                    local_points,
                    reference_full_dimensions=reference_dimensions,
                    trim_percentile=self._trim_percentile,
                    side_band_fraction=self._side_band_fraction,
                    max_cylinder_xy_aspect=self._max_cylinder_xy_aspect,
                )
                observed_shape = select_candidate(
                    fit,
                    min_confidence=self._min_shape_confidence,
                    min_score_margin=self._min_score_margin,
                )

            state = self._shape_states.setdefault(
                track_id,
                ShapeHysteresisState(),
            )
            committed_shape = update_shape_hysteresis(
                state,
                observed_shape,
                confirmation_frames=self._confirmation_frames,
                switch_frames=self._switch_frames,
            )

            hypothesis = self._hypothesis_for_shape(fit, committed_shape)
            if hypothesis is None or not hypothesis.valid:
                hypothesis = self._last_hypotheses.get(track_id)

            if (
                committed_shape == SHAPE_UNKNOWN
                or hypothesis is None
                or not hypothesis.valid
            ):
                self._set_unknown(obj, marker)
                # The existing CUBE marker is the conservative UNKNOWN geometry.
                continue

            self._last_hypotheses[track_id] = hypothesis
            self._apply_hypothesis(
                marker,
                obj,
                hypothesis,
                rotation,
                center_world,
            )

        # A structured target without a corresponding filtered marker must not
        # retain the legacy hard-coded BOX label.
        for obj in output_scene.objects:
            if (
                obj.role == PerceivedObject.ROLE_GRASPABLE
                and int(obj.track_id) not in seen_target_ids
            ):
                self._set_unknown(obj)

        return output_boxes, output_scene

    @staticmethod
    def _hypothesis_for_shape(
        fit: Optional[PrimitiveFit],
        shape: int,
    ) -> Optional[PrimitiveHypothesis]:
        if fit is None:
            return None
        if shape == SHAPE_BOX:
            return fit.box
        if shape == SHAPE_CYLINDER:
            return fit.cylinder
        return None

    def _apply_hypothesis(
        self,
        marker: Marker,
        obj: PerceivedObject,
        hypothesis: PrimitiveHypothesis,
        rotation: np.ndarray,
        reference_center_world: np.ndarray,
    ) -> None:
        """Write one accepted primitive into Marker and PerceivedObject."""

        center_world = reference_center_world + rotation @ hypothesis.center_local
        marker.pose.position.x = float(center_world[0])
        marker.pose.position.y = float(center_world[1])
        marker.pose.position.z = float(center_world[2])

        full_dimensions = np.asarray(hypothesis.full_dimensions, dtype=float)
        padding = 2.0 * self._marker_padding_m
        if hypothesis.shape == SHAPE_CYLINDER:
            marker.type = Marker.CYLINDER
            marker.scale.x = max(0.01, float(full_dimensions[0] + padding))
            marker.scale.y = marker.scale.x
            marker.scale.z = max(0.01, float(full_dimensions[2] + padding))
            obj.shape_type = PerceivedObject.SHAPE_CYLINDER
            obj.dimensions = [
                float(full_dimensions[0]),
                float(full_dimensions[2]),
            ]
            # Preserve the raw horizontal/vertical uncertainty convention while
            # reducing x/y to one diameter variance.
            raw_variance = list(obj.dimension_variance)
            if len(raw_variance) >= 3:
                obj.dimension_variance = [
                    0.5 * (float(raw_variance[0]) + float(raw_variance[1])),
                    float(raw_variance[2]),
                ]
        else:
            marker.type = Marker.CUBE
            marker.scale.x = max(0.01, float(full_dimensions[0] + padding))
            marker.scale.y = max(0.01, float(full_dimensions[1] + padding))
            marker.scale.z = max(0.01, float(full_dimensions[2] + padding))
            obj.shape_type = PerceivedObject.SHAPE_BOX
            obj.dimensions = [float(value) for value in full_dimensions]

        obj.pose = copy.deepcopy(marker.pose)
        obj.shape_confidence = float(hypothesis.confidence)
        obj.shape_fit_rms = float(hypothesis.fit_rms)
        obj.shape_inlier_ratio = float(hypothesis.inlier_ratio)

    @staticmethod
    def _set_unknown(
        obj: PerceivedObject,
        marker: Optional[Marker] = None,
    ) -> None:
        """Declare ambiguity while retaining a conservative three-axis OBB."""

        obj.shape_type = PerceivedObject.SHAPE_UNKNOWN
        obj.shape_confidence = 0.0
        obj.shape_fit_rms = float("inf")
        obj.shape_inlier_ratio = 0.0

        if marker is not None:
            # Marker scale contains the latest conservative full OBB dimensions.
            obj.pose = copy.deepcopy(marker.pose)
            obj.dimensions = [
                float(marker.scale.x),
                float(marker.scale.y),
                float(marker.scale.z),
            ]
            if len(obj.dimension_variance) != 3:
                obj.dimension_variance = [0.0, 0.0, 0.0]
        elif len(obj.dimensions) == 2:
            # A previously recognized cylinder stores [diameter, height]. Expand
            # it back to a conservative OBB when a marker is temporarily absent.
            diameter = float(obj.dimensions[0])
            height = float(obj.dimensions[1])
            obj.dimensions = [diameter, diameter, height]
            if len(obj.dimension_variance) == 2:
                obj.dimension_variance = [
                    float(obj.dimension_variance[0]),
                    float(obj.dimension_variance[0]),
                    float(obj.dimension_variance[1]),
                ]
        elif len(obj.dimensions) != 3:
            obj.dimensions = [0.01, 0.01, 0.01]
            obj.dimension_variance = [0.0, 0.0, 0.0]

    def _publish_fallback(
        self,
        boxes: MarkerArray,
        scene: PerceivedScene,
        reason: str,
    ) -> None:
        """Keep collision output alive while refusing legacy forced BOX labels."""

        fallback_scene = copy.deepcopy(scene)
        for obj in fallback_scene.objects:
            if obj.role == PerceivedObject.ROLE_GRASPABLE:
                self._set_unknown(obj)
        self._boxes_publisher.publish(boxes)
        self._scene_publisher.publish(fallback_scene)
        self._warn(f"Publishing UNKNOWN OBB shape fallback: {reason}")

    def _flush_expired_frames(self) -> None:
        """Publish safe fallback once boxes+scene wait too long for a cloud."""

        now = time.monotonic()
        common = set(self._boxes.keys()).intersection(self._scenes.keys())
        for key in sorted(common):
            boxes, boxes_arrival = self._boxes[key]
            scene, scene_arrival = self._scenes[key]
            if now - min(boxes_arrival, scene_arrival) < self._fallback_delay_wall_s:
                continue
            self._boxes.pop(key, None)
            self._scenes.pop(key, None)
            self._clouds.pop(key, None)
            self._publish_fallback(
                boxes,
                scene,
                "objects_cloud synchronization timeout",
            )

        # Bound stale single-stream entries even when no complete pair forms.
        for cache in (self._clouds, self._boxes, self._scenes):
            stale_keys = [
                key
                for key, (_, arrival) in cache.items()
                if now - arrival > 2.0 * self._max_sync_age_wall_s
            ]
            for key in stale_keys:
                cache.pop(key, None)

    def _warn(self, message: str) -> None:
        """Wall-clock throttle repeated fallback warnings."""

        now = time.monotonic()
        if now - self._last_warning_wall_s >= 5.0:
            self.get_logger().warning(message)
            self._last_warning_wall_s = now


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ObjectShapeAdapter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
