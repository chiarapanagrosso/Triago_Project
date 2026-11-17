#!/usr/bin/env python3
"""Classify upright graspable objects from synchronized detector outputs.

The C++ node owns preprocessing, clustering, persistent tracking and conservative
OBB generation. This node combines three exact-timestamp outputs:

* ``/perception/objects_cloud`` for visible geometric evidence;
* internal markers for per-track crop geometry;
* the internal tracked scene for unpadded dimensions and persistent metadata.

The classifier is deliberately separated from geometry estimation.  A partial
point cloud may decide BOX/CYLINDER/UNKNOWN, but it may not shrink or translate
the persistent collision OBB.  Under-table obstacles are not classified and
remain conservative boxes.
"""

from __future__ import annotations

import copy
import json
import time
from collections import OrderedDict
from typing import Dict, Optional, Tuple

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

from triago_perception.primitive_shapes import (
    SHAPE_BOX,
    SHAPE_CYLINDER,
    SHAPE_UNKNOWN,
    PrimitiveFit,
    PrimitiveHypothesis,
    ShapeHysteresisState,
    assign_points_to_oriented_boxes,
    fit_upright_primitives,
    select_candidate,
    update_shape_hysteresis,
)
from triago_perception.head_motion_geometry import quaternion_xyzw_to_matrix
from triago_perception.shape_synchronization import plan_synchronization_maintenance
from triago_perception_msgs.msg import PerceivedObject, PerceivedScene


def _stamp_key(header) -> int:
    """Convert a ROS header timestamp to an integer nanosecond key."""

    return int(header.stamp.sec) * 1_000_000_000 + int(header.stamp.nanosec)


def _marker_array_stamp(message: MarkerArray) -> int:
    """Read the first non-zero marker stamp used to synchronize one frame."""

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
    return quaternion_xyzw_to_matrix(quaternion)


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


def _shape_name(shape: int) -> str:
    if shape == SHAPE_BOX:
        return "BOX"
    if shape == SHAPE_CYLINDER:
        return "CYLINDER"
    return "UNKNOWN"


class PrimitiveClassifier(Node):
    """Classify persistent graspable tracks as BOX, CYLINDER, or UNKNOWN."""

    def __init__(self) -> None:
        super().__init__("primitive_classifier")

        # Topic parameters keep the classifier usable for bag replay and isolated
        # component tests without changing its implementation.
        self.declare_parameter(
            "input.objects_cloud_topic", "/perception/objects_cloud"
        )
        self.declare_parameter(
            "input.bounding_boxes_topic",
            "/perception/internal/bounding_boxes",
        )
        self.declare_parameter(
            "input.tracked_scene_topic", "/perception/internal/tracked_scene"
        )
        self.declare_parameter(
            "output.bounding_boxes_topic", "/perception/bounding_boxes"
        )
        self.declare_parameter(
            "output.tracked_scene_topic",
            "/perception/tracked_scene",
        )
        self.declare_parameter(
            "diagnostics.topic", "/perception/shape_debug"
        )

        # The crop margin absorbs normal tracking jitter.  Point ownership is
        # still disjoint when crops overlap, so adjacent tracks cannot receive
        # duplicate copies of the same depth points.
        self._crop_padding_m = float(
            self.declare_parameter("fit.crop_padding_m", 0.006).value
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
        self._top_band_fraction = float(
            self.declare_parameter("fit.top_band_fraction", 0.12).value
        )
        self._max_cylinder_xy_aspect = float(
            self.declare_parameter("fit.max_cylinder_xy_aspect", 1.35).value
        )

        # The improved scores are intentionally conservative.  UNKNOWN preserves
        # a safe OBB and is preferable to a confident wrong primitive.
        self._min_shape_confidence = float(
            self.declare_parameter("selection.min_confidence", 0.55).value
        )
        self._min_score_margin = float(
            self.declare_parameter("selection.min_score_margin", 0.12).value
        )
        self._confirmation_frames = int(
            self.declare_parameter("selection.confirmation_frames", 2).value
        )
        self._switch_frames = int(
            self.declare_parameter("selection.switch_frames", 3).value
        )
        self._unknown_reset_frames = int(
            self.declare_parameter("selection.unknown_reset_frames", 3).value
        )

        # Incoming C++ target markers are already inflated by their own padding.
        # The default is therefore zero to avoid the previous double inflation.
        self._marker_padding_m = float(
            self.declare_parameter("marker.additional_padding_m", 0.0).value
        )

        self._diagnostics_enabled = bool(
            self.declare_parameter("diagnostics.enabled", True).value
        )

        self._cache_size = int(
            self.declare_parameter("synchronization.cache_size", 24).value
        )
        self._incomplete_frame_timeout_wall_s = float(
            self.declare_parameter(
                "synchronization.incomplete_frame_timeout_wall_s", 10.0
            ).value
        )
        self._maintenance_period_wall_s = float(
            self.declare_parameter(
                "synchronization.maintenance_period_wall_s", 0.5
            ).value
        )

        if self._crop_padding_m < 0.0 or self._marker_padding_m < 0.0:
            raise ValueError("classifier padding values must be non-negative")
        if self._min_points < 20:
            raise ValueError("fit.min_points must be at least 20")
        if (
            self._confirmation_frames < 1
            or self._switch_frames < 1
            or self._unknown_reset_frames < 1
        ):
            raise ValueError("shape hysteresis frame counts must be positive")
        if self._cache_size < 1:
            raise ValueError("synchronization.cache_size must be positive")
        if self._incomplete_frame_timeout_wall_s <= 0.0:
            raise ValueError(
                "synchronization.incomplete_frame_timeout_wall_s must be positive"
            )
        if self._maintenance_period_wall_s <= 0.0:
            raise ValueError(
                "synchronization.maintenance_period_wall_s must be positive"
            )

        cloud_topic = str(self.get_parameter("input.objects_cloud_topic").value)
        boxes_topic = str(self.get_parameter("input.bounding_boxes_topic").value)
        scene_topic = str(self.get_parameter("input.tracked_scene_topic").value)
        output_boxes_topic = str(
            self.get_parameter("output.bounding_boxes_topic").value
        )
        self._output_boxes_topic = output_boxes_topic
        output_scene_topic = str(
            self.get_parameter("output.tracked_scene_topic").value
        )
        diagnostics_topic = str(self.get_parameter("diagnostics.topic").value)

        self._boxes_publisher = self.create_publisher(
            MarkerArray, output_boxes_topic, 10
        )
        self._scene_publisher = self.create_publisher(
            PerceivedScene, output_scene_topic, 10
        )
        self._debug_publisher = self.create_publisher(String, diagnostics_topic, 10)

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

        # All three streams refer to one sensor frame and use the cloud stamp.
        self._clouds: OrderedDict[int, Tuple[np.ndarray, float]] = OrderedDict()
        self._boxes: OrderedDict[int, Tuple[MarkerArray, float]] = OrderedDict()
        self._scenes: OrderedDict[int, Tuple[PerceivedScene, float]] = OrderedDict()

        self._shape_states: Dict[int, ShapeHysteresisState] = {}
        self._last_hypotheses: Dict[int, PrimitiveHypothesis] = {}

        self._last_warning_wall_s = 0.0
        self._fallback_timer = self.create_timer(
            self._maintenance_period_wall_s,
            self._flush_expired_frames,
        )
        self._source_guard_timer = self.create_timer(
            2.0,
            self._check_canonical_source,
        )

        self.get_logger().info(
            "Object shape classifier active: min_points=%d confidence>=%.2f "
            "margin>=%.2f confirmation=%d switch=%d unknown_reset=%d"
            % (
                self._min_points,
                self._min_shape_confidence,
                self._min_score_margin,
                self._confirmation_frames,
                self._switch_frames,
                self._unknown_reset_frames,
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
        """Process every complete exact-timestamp triple, regardless of latency."""

        if key not in self._clouds or key not in self._boxes or key not in self._scenes:
            return

        points, _ = self._clouds.pop(key)
        boxes, _ = self._boxes.pop(key)
        scene, _ = self._scenes.pop(key)

        try:
            shaped_boxes, shaped_scene, diagnostics = self._classify_frame(
                points,
                boxes,
                scene,
                key,
            )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            self._publish_fallback(
                boxes,
                scene,
                f"shape fitting failed: {error}",
                key,
            )
            return

        self._boxes_publisher.publish(shaped_boxes)
        self._scene_publisher.publish(shaped_scene)
        self._publish_diagnostics(diagnostics)

    @staticmethod
    def _reference_dimensions(
        obj: PerceivedObject,
        marker: Marker,
    ) -> np.ndarray:
        """Prefer unpadded tracked dimensions over inflated marker scale."""

        dimensions = np.asarray(list(obj.dimensions), dtype=float)
        if (
            dimensions.shape == (3,)
            and np.all(np.isfinite(dimensions))
            and np.all(dimensions > 0.005)
        ):
            return dimensions
        return _marker_dimensions(marker)

    def _classify_frame(
        self,
        points_world: np.ndarray,
        incoming_boxes: MarkerArray,
        incoming_scene: PerceivedScene,
        frame_key: int,
    ) -> Tuple[MarkerArray, PerceivedScene, dict]:
        """Classify all targets using disjoint point ownership."""

        output_boxes = copy.deepcopy(incoming_boxes)
        output_scene = copy.deepcopy(incoming_scene)
        objects_by_track = {
            int(obj.track_id): obj for obj in output_scene.objects
        }

        # Gather all target crops before assigning points.  Performing one global
        # ownership pass prevents overlapping OBBs from sharing depth points.
        contexts = {}
        boxes_for_assignment = []
        for marker in output_boxes.markers:
            if marker.action != Marker.ADD:
                continue
            track_id = int(marker.id)
            obj = objects_by_track.get(track_id)
            if obj is None or obj.role != PerceivedObject.ROLE_GRASPABLE:
                continue

            center = _marker_center(marker)
            rotation = _marker_rotation(marker)
            crop_dimensions = _marker_dimensions(marker)
            reference_dimensions = self._reference_dimensions(obj, marker)
            contexts[track_id] = (
                marker,
                obj,
                center,
                rotation,
                reference_dimensions,
            )
            boxes_for_assignment.append(
                (track_id, center, rotation, crop_dimensions)
            )

        assigned_points = assign_points_to_oriented_boxes(
            points_world,
            boxes_for_assignment,
            padding_m=self._crop_padding_m,
        )

        diagnostics = {
            "stamp_ns": int(frame_key),
            "source_point_count": int(points_world.shape[0]),
            "gates": {
                "min_confidence": self._min_shape_confidence,
                "min_score_margin": self._min_score_margin,
            },
            "tracks": [],
        }
        seen_target_ids = set(contexts)

        for track_id in sorted(contexts):
            marker, obj, _, rotation, reference_dimensions = contexts[track_id]
            local_points = assigned_points.get(
                track_id, np.empty((0, 3), dtype=float)
            )

            fit: Optional[PrimitiveFit] = None
            observed_shape = SHAPE_UNKNOWN
            if local_points.shape[0] >= self._min_points:
                fit = fit_upright_primitives(
                    local_points,
                    reference_full_dimensions=reference_dimensions,
                    trim_percentile=self._trim_percentile,
                    side_band_fraction=self._side_band_fraction,
                    top_band_fraction=self._top_band_fraction,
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
                unknown_reset_frames=self._unknown_reset_frames,
            )

            hypothesis = self._hypothesis_for_shape(fit, committed_shape)
            if hypothesis is not None and hypothesis.valid:
                self._last_hypotheses[track_id] = hypothesis
            elif committed_shape != SHAPE_UNKNOWN:
                # Hysteresis may intentionally hold the prior type for one or two
                # weak frames.  Reuse only its score metadata; geometry stays the
                # current conservative marker OBB in all cases.
                hypothesis = self._last_hypotheses.get(track_id)

            if (
                committed_shape == SHAPE_UNKNOWN
                or hypothesis is None
                or not hypothesis.valid
            ):
                self._set_unknown(obj, marker)
            else:
                self._apply_hypothesis(marker, obj, hypothesis)

            diagnostics["tracks"].append(
                self._diagnostic_record(
                    track_id=track_id,
                    reference_dimensions=reference_dimensions,
                    assigned_count=int(local_points.shape[0]),
                    fit=fit,
                    observed_shape=observed_shape,
                    committed_shape=committed_shape,
                    state=state,
                )
            )

        # A structured target without a corresponding filtered marker must not
        # retain an unsupported shape label.
        for obj in output_scene.objects:
            if (
                obj.role == PerceivedObject.ROLE_GRASPABLE
                and int(obj.track_id) not in seen_target_ids
            ):
                self._set_unknown(obj)

        return output_boxes, output_scene, diagnostics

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
    ) -> None:
        """Write a shape label while preserving conservative tracked geometry."""

        padding = 2.0 * self._marker_padding_m
        full_dimensions = np.asarray(hypothesis.full_dimensions, dtype=float)

        # Keep the tracked marker pose: a partial view would shift the object
        # toward whichever surfaces happen to be visible in one frame.
        if hypothesis.shape == SHAPE_CYLINDER:
            marker.type = Marker.CYLINDER
            # Diameter = longer horizontal side of the incoming OBB, height at
            # least the OBB's. For a true cylinder the OBB footprint is a square
            # of that side, so the cylinder covers the object. Incoming scale
            # already includes C++ target padding; only explicitly configured
            # extra padding is added.
            conservative_diameter = max(
                float(marker.scale.x),
                float(marker.scale.y),
                float(full_dimensions[0]),
            ) + padding
            marker.scale.x = max(0.01, conservative_diameter)
            marker.scale.y = marker.scale.x
            marker.scale.z = max(
                0.01,
                max(float(marker.scale.z), float(full_dimensions[2])) + padding,
            )
            obj.shape_type = PerceivedObject.SHAPE_CYLINDER
            obj.dimensions = [
                float(full_dimensions[0]),
                float(full_dimensions[2]),
            ]
            raw_variance = list(obj.dimension_variance)
            if len(raw_variance) >= 3:
                obj.dimension_variance = [
                    0.5 * (float(raw_variance[0]) + float(raw_variance[1])),
                    float(raw_variance[2]),
                ]
        else:
            marker.type = Marker.CUBE
            if padding > 0.0:
                marker.scale.x += padding
                marker.scale.y += padding
                marker.scale.z += padding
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
        # A finite sentinel is safer in DDS, bags, CSV exports and plotting tools.
        obj.shape_fit_rms = -1.0
        obj.shape_inlier_ratio = 0.0

        if marker is not None:
            marker.type = Marker.CUBE
            obj.pose = copy.deepcopy(marker.pose)
            # Prefer the incoming structured OBB dimensions, which are unpadded.
            # Marker scale is only a fallback because it includes collision margin.
            if len(obj.dimensions) != 3:
                obj.dimensions = [
                    float(marker.scale.x),
                    float(marker.scale.y),
                    float(marker.scale.z),
                ]
                obj.dimension_variance = [0.0, 0.0, 0.0]
        elif len(obj.dimensions) == 2:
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

    @staticmethod
    def _diagnostic_record(
        *,
        track_id: int,
        reference_dimensions: np.ndarray,
        assigned_count: int,
        fit: Optional[PrimitiveFit],
        observed_shape: int,
        committed_shape: int,
        state: ShapeHysteresisState,
    ) -> dict:
        """Build one compact JSON-serializable per-track diagnostic record."""

        record = {
            "track_id": int(track_id),
            "assigned_points": int(assigned_count),
            "reference_dimensions": [
                round(float(value), 6) for value in reference_dimensions
            ],
            "observed_shape": _shape_name(observed_shape),
            "committed_shape": _shape_name(committed_shape),
            "pending_shape": _shape_name(state.pending_shape),
            "pending_frames": int(state.pending_frames),
            "unknown_frames": int(state.unknown_frames),
        }
        if fit is None:
            record["status"] = "insufficient_points"
            return record

        record.update(
            {
                "status": "fit",
                "side_points": int(fit.side_point_count),
                "top_points": int(fit.top_point_count),
                "top_circularity": round(float(fit.top_circularity), 6),
                "top_rectangularity": round(float(fit.top_rectangularity), 6),
                "xy_aspect": round(float(fit.reference_xy_aspect), 6),
                "box_score": round(float(fit.box.confidence), 6),
                "box_rms": round(float(fit.box.fit_rms), 6),
                "box_inliers": round(float(fit.box.inlier_ratio), 6),
                "cylinder_valid": bool(fit.cylinder.valid),
                "cylinder_score": round(float(fit.cylinder.confidence), 6),
                "cylinder_rms": round(float(fit.cylinder.fit_rms), 6),
                "cylinder_inliers": round(float(fit.cylinder.inlier_ratio), 6),
                "score_margin": round(float(fit.score_margin), 6),
            }
        )
        return record

    def _publish_diagnostics(self, payload: dict) -> None:
        if not self._diagnostics_enabled:
            return
        message = String()
        message.data = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        self._debug_publisher.publish(message)

    def _publish_fallback(
        self,
        boxes: MarkerArray,
        scene: PerceivedScene,
        reason: str,
        frame_key: int = 0,
    ) -> None:
        """Keep output alive while refusing an unsupported forced shape."""

        fallback_boxes = copy.deepcopy(boxes)
        fallback_scene = copy.deepcopy(scene)
        graspable_ids = {
            int(obj.track_id)
            for obj in fallback_scene.objects
            if obj.role == PerceivedObject.ROLE_GRASPABLE
        }
        for marker in fallback_boxes.markers:
            if marker.action == Marker.ADD and int(marker.id) in graspable_ids:
                marker.type = Marker.CUBE
        for obj in fallback_scene.objects:
            if obj.role == PerceivedObject.ROLE_GRASPABLE:
                self._set_unknown(obj)
        self._boxes_publisher.publish(fallback_boxes)
        self._scene_publisher.publish(fallback_scene)
        self._publish_diagnostics(
            {
                "stamp_ns": int(frame_key),
                "status": "fallback",
                "reason": reason,
                "gates": {
                    "min_confidence": self._min_shape_confidence,
                    "min_score_margin": self._min_score_margin,
                },
                "tracks": [],
            }
        )
        self._warn(f"Publishing UNKNOWN OBB shape fallback: {reason}")

    def _flush_expired_frames(self) -> None:
        """Expire incomplete timestamp groups without rejecting complete frames."""

        now = time.monotonic()
        plan = plan_synchronization_maintenance(
            cloud_arrivals=self._arrival_map(self._clouds),
            box_arrivals=self._arrival_map(self._boxes),
            scene_arrivals=self._arrival_map(self._scenes),
            now_wall_s=now,
            incomplete_timeout_wall_s=self._incomplete_frame_timeout_wall_s,
        )

        for key in sorted(plan.complete_keys):
            self._try_process_key(key)

        for key in sorted(plan.fallback_keys):
            boxes_entry = self._boxes.pop(key, None)
            scene_entry = self._scenes.pop(key, None)
            cloud_entry = self._clouds.pop(key, None)
            if boxes_entry is None or scene_entry is None:
                continue
            missing = "objects_cloud" if cloud_entry is None else "input"
            self._publish_fallback(
                boxes_entry[0],
                scene_entry[0],
                f"incomplete exact-stamp frame timeout: missing {missing}",
                key,
            )

        for key in sorted(plan.drop_keys):
            self._clouds.pop(key, None)
            self._boxes.pop(key, None)
            self._scenes.pop(key, None)

    @staticmethod
    def _arrival_map(cache: OrderedDict) -> Dict[int, float]:
        return {int(key): float(value[1]) for key, value in cache.items()}

    def _check_canonical_source(self) -> None:
        count = self.count_publishers(self._output_boxes_topic)
        if count > 1:
            self._warn(
                "MULTIPLE PERCEPTION SOURCES: %d publishers on "
                "%s; stop duplicate perception or Gazebo ground-truth launches"
                % (count, self._output_boxes_topic)
            )

    def _warn(self, message: str) -> None:
        """Wall-clock throttle repeated fallback warnings."""

        now = time.monotonic()
        if now - self._last_warning_wall_s >= 5.0:
            self.get_logger().warning(message)
            self._last_warning_wall_s = now


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PrimitiveClassifier()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
