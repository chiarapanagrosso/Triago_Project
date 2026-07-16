#!/usr/bin/env python3
"""Run the shape adapter with exact-stamp synchronization and OBB correction.

The existing classifier remains the single implementation of primitive scoring,
hysteresis, marker output and shape diagnostics.  This runtime subclass adds two
narrow corrections before that classifier runs:

* complete exact-timestamp triples are never rejected because of wall latency;
* a target OBB that does not contain its assigned cloud points is conservatively
  refitted before primitive classification.

The geometry correction exists because the legacy C++ tracker smooths dimensions
and orientation independently.  Near-square PCA frames can rotate while yaw is
frozen, leaving dimensions expressed in a frame different from the published pose.
The correction fits an upright minimum-area rectangle around both the visible cloud
and all eight corners of the previous OBB, so it may rotate/grow but cannot discard
previously published collision volume.
"""

from __future__ import annotations

import copy
import importlib.util
import time
from pathlib import Path

import numpy as np
import rclpy
from visualization_msgs.msg import Marker, MarkerArray

from triago_perception.object_geometry import (
    UprightObb,
    assign_points_to_nearest_centers,
    containment_ratio,
    fit_conservative_upright_obb,
    oriented_box_corners,
)
from triago_perception.shape_synchronization import (
    plan_synchronization_maintenance,
)
from triago_perception.table_footprint import (
    quaternion_to_rotation_matrix,
    rotation_matrix_to_quaternion,
)
from triago_perception_msgs.msg import PerceivedObject, PerceivedScene


def _load_base_adapter_class():
    """Load the existing runtime adapter from the same installed directory.

    CMake installs the original implementation as ``object_shape_adapter_base.py``
    and this synchronized wrapper as the public ``object_shape_adapter.py``
    executable.  The source-tree fallback keeps direct developer execution useful.
    """

    directory = Path(__file__).resolve().parent
    base_path = directory / "object_shape_adapter_base.py"
    if not base_path.exists():
        base_path = directory / "object_shape_adapter.py"

    spec = importlib.util.spec_from_file_location(
        "triago_object_shape_adapter_base",
        base_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load base shape adapter from {base_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ObjectShapeAdapter


BaseObjectShapeAdapter = _load_base_adapter_class()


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


def _marker_rotation(marker: Marker) -> np.ndarray:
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


def _write_marker_obb(marker: Marker, obb: UprightObb) -> None:
    quaternion = rotation_matrix_to_quaternion(obb.rotation_world_from_local)
    marker.pose.position.x = float(obb.center[0])
    marker.pose.position.y = float(obb.center[1])
    marker.pose.position.z = float(obb.center[2])
    marker.pose.orientation.x = float(quaternion[0])
    marker.pose.orientation.y = float(quaternion[1])
    marker.pose.orientation.z = float(quaternion[2])
    marker.pose.orientation.w = float(quaternion[3])
    marker.scale.x = float(obb.full_dimensions[0])
    marker.scale.y = float(obb.full_dimensions[1])
    marker.scale.z = float(obb.full_dimensions[2])
    # Geometry correction is shape-agnostic. Primitive classification below will
    # set CYLINDER only after the evidence passes its own gates.
    marker.type = Marker.CUBE


def _write_object_obb(obj: PerceivedObject, marker: Marker) -> None:
    obj.pose = copy.deepcopy(marker.pose)
    obj.dimensions = [
        float(marker.scale.x),
        float(marker.scale.y),
        float(marker.scale.z),
    ]
    if len(obj.dimension_variance) != 3:
        obj.dimension_variance = [0.0, 0.0, 0.0]


class SynchronizedObjectShapeAdapter(BaseObjectShapeAdapter):
    """Shape adapter with latency-safe synchronization and conservative OBB repair."""

    def __init__(self) -> None:
        super().__init__()

        # The timeout applies only while one or more streams are still missing.
        self._incomplete_frame_timeout_wall_s = float(
            self.declare_parameter(
                "synchronization.incomplete_frame_timeout_wall_s",
                10.0,
            ).value
        )
        self._maintenance_period_wall_s = float(
            self.declare_parameter(
                "synchronization.maintenance_period_wall_s",
                0.5,
            ).value
        )

        # OBB repair uses nearest-center assignment so a bad orientation/extent
        # cannot prevent the very cloud points needed to correct it from being seen.
        self._geometry_correction_enabled = bool(
            self.declare_parameter("geometry_correction.enabled", True).value
        )
        self._geometry_association_max_distance_m = float(
            self.declare_parameter(
                "geometry_correction.association_max_distance_m",
                0.12,
            ).value
        )
        self._geometry_min_points = int(
            self.declare_parameter("geometry_correction.min_points", 40).value
        )
        self._geometry_outward_margin_m = float(
            self.declare_parameter(
                "geometry_correction.outward_margin_m",
                0.002,
            ).value
        )
        self._geometry_trigger_containment_ratio = float(
            self.declare_parameter(
                "geometry_correction.trigger_containment_ratio",
                0.985,
            ).value
        )

        if self._incomplete_frame_timeout_wall_s <= 0.0:
            raise ValueError(
                "synchronization.incomplete_frame_timeout_wall_s must be positive"
            )
        if self._maintenance_period_wall_s <= 0.0:
            raise ValueError(
                "synchronization.maintenance_period_wall_s must be positive"
            )
        if self._geometry_association_max_distance_m <= 0.0:
            raise ValueError(
                "geometry_correction.association_max_distance_m must be positive"
            )
        if self._geometry_min_points < 3:
            raise ValueError("geometry_correction.min_points must be at least three")
        if self._geometry_outward_margin_m < 0.0:
            raise ValueError("geometry_correction.outward_margin_m must be non-negative")
        if not 0.0 < self._geometry_trigger_containment_ratio <= 1.0:
            raise ValueError(
                "geometry_correction.trigger_containment_ratio must be in (0, 1]"
            )

        # Per-track axis history selects the temporally closest equivalent rectangle
        # representation, avoiding gratuitous 90/180 degree marker flips.
        self._geometry_rotations: dict[int, np.ndarray] = {}

        # Replace the base adapter's aggressive legacy fallback timer.
        self._fallback_timer.cancel()
        self._fallback_timer = self.create_timer(
            self._maintenance_period_wall_s,
            self._flush_expired_frames,
        )

        self.get_logger().info(
            "Corrected shape runtime active: exact-stamp triples always process; "
            "incomplete_timeout=%.2fs; obb_correction=%s containment<%.3f"
            % (
                self._incomplete_frame_timeout_wall_s,
                self._geometry_correction_enabled,
                self._geometry_trigger_containment_ratio,
            )
        )

    def _try_process_key(self, key: int) -> None:
        """Classify a complete exact-timestamp frame without an age rejection."""

        if key not in self._clouds or key not in self._boxes or key not in self._scenes:
            return

        # The common ROS stamp already proves frame coherence. Arrival age is not a
        # geometric-validity criterion once all three streams are present.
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

    def _correct_object_geometry(
        self,
        points_world: np.ndarray,
        incoming_boxes: MarkerArray,
        incoming_scene: PerceivedScene,
    ) -> tuple[MarkerArray, PerceivedScene, dict[int, dict]]:
        """Repair only target OBBs that fail measured cloud containment."""

        corrected_boxes = copy.deepcopy(incoming_boxes)
        corrected_scene = copy.deepcopy(incoming_scene)
        objects_by_track = {
            int(obj.track_id): obj for obj in corrected_scene.objects
        }

        target_markers: dict[int, Marker] = {}
        centers: dict[int, np.ndarray] = {}
        for marker in corrected_boxes.markers:
            if marker.action != Marker.ADD or not marker.ns.startswith("target_"):
                continue
            track_id = int(marker.id)
            if track_id not in objects_by_track:
                continue
            target_markers[track_id] = marker
            centers[track_id] = _marker_center(marker)

        assigned = assign_points_to_nearest_centers(
            points_world,
            centers,
            max_distance_m=self._geometry_association_max_distance_m,
        )

        geometry_debug: dict[int, dict] = {}
        for track_id, marker in target_markers.items():
            cloud = assigned.get(track_id, np.empty((0, 3), dtype=float))
            center = _marker_center(marker)
            rotation = _marker_rotation(marker)
            dimensions = _marker_dimensions(marker)
            current_obb = UprightObb(center, rotation, dimensions)
            pre_ratio = containment_ratio(cloud, current_obb) if cloud.size else 1.0

            record = {
                "geometry_assigned_points": int(cloud.shape[0]),
                "geometry_pre_containment": round(float(pre_ratio), 6),
                "geometry_post_containment": round(float(pre_ratio), 6),
                "geometry_corrected": False,
            }

            should_correct = (
                self._geometry_correction_enabled
                and cloud.shape[0] >= self._geometry_min_points
                and pre_ratio < self._geometry_trigger_containment_ratio
            )
            if should_correct:
                previous_corners = oriented_box_corners(center, rotation, dimensions)
                temporal_rotation = self._geometry_rotations.get(track_id, rotation)
                corrected_obb = fit_conservative_upright_obb(
                    cloud,
                    previous_corners,
                    previous_rotation_world_from_local=temporal_rotation,
                    outward_margin_m=self._geometry_outward_margin_m,
                )
                post_ratio = containment_ratio(cloud, corrected_obb)
                _write_marker_obb(marker, corrected_obb)
                _write_object_obb(objects_by_track[track_id], marker)
                self._geometry_rotations[track_id] = corrected_obb.rotation_world_from_local

                record.update(
                    {
                        "geometry_post_containment": round(float(post_ratio), 6),
                        "geometry_corrected": True,
                        "geometry_corrected_dimensions": [
                            round(float(value), 6)
                            for value in corrected_obb.full_dimensions
                        ],
                    }
                )
            else:
                self._geometry_rotations[track_id] = rotation

            geometry_debug[track_id] = record

        # Bound temporal state to tracks that still have a target marker.
        live_ids = set(target_markers)
        self._geometry_rotations = {
            track_id: rotation
            for track_id, rotation in self._geometry_rotations.items()
            if track_id in live_ids
        }
        return corrected_boxes, corrected_scene, geometry_debug

    def _classify_frame(
        self,
        points_world: np.ndarray,
        incoming_boxes: MarkerArray,
        incoming_scene: PerceivedScene,
        frame_key: int,
    ):
        """Correct invalid OBBs, then run the unchanged primitive classifier."""

        corrected_boxes, corrected_scene, geometry_debug = self._correct_object_geometry(
            points_world,
            incoming_boxes,
            incoming_scene,
        )
        shaped_boxes, shaped_scene, diagnostics = super()._classify_frame(
            points_world,
            corrected_boxes,
            corrected_scene,
            frame_key,
        )

        diagnostics["geometry_correction_enabled"] = bool(
            self._geometry_correction_enabled
        )
        for track_record in diagnostics.get("tracks", []):
            track_record.update(
                geometry_debug.get(int(track_record.get("track_id", -1)), {})
            )
        return shaped_boxes, shaped_scene, diagnostics

    @staticmethod
    def _arrival_map(cache) -> dict[int, float]:
        return {int(key): float(value[1]) for key, value in cache.items()}

    def _flush_expired_frames(self) -> None:
        """Process complete frames and expire only incomplete timestamp groups."""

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

            missing_streams = []
            if cloud_entry is None:
                missing_streams.append("objects_cloud")
            reason = (
                "incomplete exact-stamp frame timeout: missing "
                + ",".join(missing_streams or ["input"])
            )
            self._publish_fallback(
                boxes_entry[0],
                scene_entry[0],
                reason,
                key,
            )

        dropped = 0
        for key in sorted(plan.drop_keys):
            removed = False
            removed = self._clouds.pop(key, None) is not None or removed
            removed = self._boxes.pop(key, None) is not None or removed
            removed = self._scenes.pop(key, None) is not None or removed
            dropped += int(removed)

        if dropped:
            self._warn(
                "Dropped %d incomplete shape timestamp group(s) after %.2fs"
                % (dropped, self._incomplete_frame_timeout_wall_s)
            )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SynchronizedObjectShapeAdapter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
