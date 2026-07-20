#!/usr/bin/env python3
"""Build and freeze a tabletop world from settled, reachable head observations."""

from __future__ import annotations

import copy
import json
import math
import time
from typing import Dict, List, Optional

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, JointState
from std_msgs.msg import Bool, String
from visualization_msgs.msg import Marker, MarkerArray

from triago_perception.head_motion_manager import HeadMotionManager
from triago_perception.head_motion_geometry import quaternion_xyzw_to_matrix
from triago_perception.table_explorer import (
    TableBelief,
    TableBeliefEstimator,
    TableExplorerPlanner,
)
from triago_perception_msgs.msg import PerceivedObject, PerceivedScene


class WorldExplorer(Node):
    """Coordinate table belief, QP head observation, and world freezing."""

    def __init__(self) -> None:
        super().__init__("world_explorer")

        self.declare_parameter("input_scene_topic", "/perception/tracked_scene")
        self.declare_parameter("owner_topic", "/perception/head_control_owner")
        self.declare_parameter("state_topic", "/perception/world_state")
        self.declare_parameter("snapshot_topic", "/perception/world_snapshot")
        self.declare_parameter(
            "snapshot_markers_topic", "/perception/world_snapshot_markers"
        )
        self.declare_parameter(
            "integration_enabled_topic", "/perception/integration_enabled"
        )
        self.declare_parameter(
            "debug_topic", "/perception/world_exploration_debug"
        )
        self.declare_parameter("control_rate_hz", 20.0)
        self.declare_parameter("scene_timeout_s", 3.0)

        self.declare_parameter("world_frame", "base_footprint")
        self.declare_parameter("camera_optical_frame", "camera_optical_frame")
        # Exploration needs a useful observation pose, not exact Cartesian
        # regulation. These tolerances intentionally allow a gentle QP motion to
        # finish once the remaining optical-pose error is perceptually negligible.
        self.declare_parameter("cartesian_position_tolerance_m", 0.03)
        self.declare_parameter("cartesian_orientation_tolerance_rad", 0.10)
        self.declare_parameter("settle_time_s", 0.7)
        self.declare_parameter("motion_timeout_s", 35.0)
        self.declare_parameter("viewpoint_stall_timeout_s", 6.0)
        self.declare_parameter("minimum_position_progress_m", 0.005)
        self.declare_parameter("minimum_orientation_progress_rad", 0.035)
        self.declare_parameter("joint_state_topic", "/joint_states")
        self.declare_parameter(
            "head_joint_names",
            [f"arm_head_{index}_joint" for index in range(1, 8)],
        )
        self.declare_parameter("require_head_velocity_feedback", False)
        self.declare_parameter("maximum_head_velocity_norm", 0.03)
        self.declare_parameter("maximum_head_velocity_age_s", 1.0)
        self.declare_parameter("head_velocity_ema_alpha", 0.15)

        # Table-belief validation and filtering.
        self.declare_parameter("minimum_table_confidence", 0.65)
        self.declare_parameter("minimum_table_half_extent_m", 0.20)
        self.declare_parameter("maximum_table_half_extent_m", 1.50)
        self.declare_parameter("minimum_table_observations", 3)
        self.declare_parameter("maximum_table_center_jump_m", 0.15)
        self.declare_parameter("table_belief_filter_alpha", 0.35)
        self.declare_parameter("minimum_table_normal_z", 0.75)
        self.declare_parameter("maximum_locked_table_center_error_m", 0.25)
        # main_head.py's real-hardware policy: localize the expected objects,
        # then make one permanent elevated move aimed at their centroid.
        self.declare_parameter("camera_info_topic", "/camera/color/camera_info")
        self.declare_parameter("close_inspect_phase1_duration_s", 3.0)
        self.declare_parameter("expected_objects", 2)
        self.declare_parameter("close_inspect_elevation_deg", 65.0)
        self.declare_parameter("close_inspect_min_standoff_m", 0.45)
        self.declare_parameter("close_inspect_max_standoff_m", 0.60)
        self.declare_parameter("close_inspect_overhang_margin_m", 0.05)
        self.declare_parameter("close_inspect_fov_margin_fraction", 0.90)

        self.declare_parameter("minimum_object_confidence", 0.60)
        self.declare_parameter("minimum_shape_confidence", 0.55)
        self.declare_parameter("degraded_minimum_object_confidence", 0.45)
        self.declare_parameter("degraded_minimum_shape_confidence", 0.40)
        self.declare_parameter("degraded_required_stable_fused_updates", 5)
        self.declare_parameter("settled_scene_ema_alpha", 0.30)
        self.declare_parameter("required_stable_fused_updates", 15)
        self.declare_parameter("max_fused_position_drift_m", 0.005)
        self.declare_parameter("max_fused_dimension_drift_m", 0.003)
        self.declare_parameter("max_fused_orientation_drift_rad", 0.05)

        self._world_frame = str(self.get_parameter("world_frame").value)
        self._scene_timeout_s = float(self.get_parameter("scene_timeout_s").value)
        if self._scene_timeout_s <= 0.0:
            raise ValueError("scene_timeout_s must be positive")
        self._settle_time_s = float(self.get_parameter("settle_time_s").value)
        self._motion_timeout_s = float(self.get_parameter("motion_timeout_s").value)
        self._viewpoint_stall_timeout_s = float(
            self.get_parameter("viewpoint_stall_timeout_s").value
        )
        self._minimum_position_progress = float(
            self.get_parameter("minimum_position_progress_m").value
        )
        self._minimum_orientation_progress = float(
            self.get_parameter("minimum_orientation_progress_rad").value
        )
        self._head_joint_names = list(self.get_parameter("head_joint_names").value)
        self._head_joint_name_set = set(self._head_joint_names)
        if len(self._head_joint_names) != len(self._head_joint_name_set):
            raise ValueError("head_joint_names must not contain duplicates")
        self._require_head_velocity = bool(
            self.get_parameter("require_head_velocity_feedback").value
        )
        self._maximum_head_velocity_norm = float(
            self.get_parameter("maximum_head_velocity_norm").value
        )
        self._maximum_head_velocity_age_s = float(
            self.get_parameter("maximum_head_velocity_age_s").value
        )
        self._head_velocity_ema_alpha = float(
            self.get_parameter("head_velocity_ema_alpha").value
        )
        if not 0.0 < self._head_velocity_ema_alpha <= 1.0:
            raise ValueError("head_velocity_ema_alpha must be in (0, 1]")
        self._maximum_locked_table_center_error = float(
            self.get_parameter("maximum_locked_table_center_error_m").value
        )
        self._close_phase1_duration_s = float(
            self.get_parameter("close_inspect_phase1_duration_s").value
        )
        self._close_required_objects = int(
            self.get_parameter("expected_objects").value
        )
        if self._close_phase1_duration_s < 0.0:
            raise ValueError("close_inspect_phase1_duration_s must be non-negative")
        if self._close_required_objects < 1:
            raise ValueError("expected_objects must be at least 1")
        self._minimum_confidence = float(
            self.get_parameter("minimum_object_confidence").value
        )
        self._minimum_confirmed_objects = self._close_required_objects
        self._minimum_shape_confidence = float(
            self.get_parameter("minimum_shape_confidence").value
        )
        self._degraded_minimum_confidence = float(
            self.get_parameter("degraded_minimum_object_confidence").value
        )
        self._degraded_minimum_shape_confidence = float(
            self.get_parameter("degraded_minimum_shape_confidence").value
        )
        self._degraded_stable_required = int(
            self.get_parameter("degraded_required_stable_fused_updates").value
        )
        if not 0.0 <= self._degraded_minimum_confidence <= self._minimum_confidence:
            raise ValueError(
                "degraded_minimum_object_confidence must be between 0 and "
                "minimum_object_confidence"
            )
        if not (
            0.0
            <= self._degraded_minimum_shape_confidence
            <= self._minimum_shape_confidence
        ):
            raise ValueError(
                "degraded_minimum_shape_confidence must be between 0 and "
                "minimum_shape_confidence"
            )
        if self._degraded_stable_required < 1:
            raise ValueError(
                "degraded_required_stable_fused_updates must be at least 1"
            )
        self._settled_scene_ema_alpha = float(
            self.get_parameter("settled_scene_ema_alpha").value
        )
        if not 0.0 < self._settled_scene_ema_alpha <= 1.0:
            raise ValueError("settled_scene_ema_alpha must be in (0, 1]")
        self._stable_required = int(
            self.get_parameter("required_stable_fused_updates").value
        )
        if self._stable_required < 1:
            raise ValueError("required_stable_fused_updates must be at least 1")
        self._max_position_drift = float(
            self.get_parameter("max_fused_position_drift_m").value
        )
        self._max_dimension_drift = float(
            self.get_parameter("max_fused_dimension_drift_m").value
        )
        self._max_orientation_drift = float(
            self.get_parameter("max_fused_orientation_drift_rad").value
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
            close_inspect_elevation_deg=float(
                self.get_parameter("close_inspect_elevation_deg").value
            ),
            close_inspect_min_standoff_m=float(
                self.get_parameter("close_inspect_min_standoff_m").value
            ),
            close_inspect_max_standoff_m=float(
                self.get_parameter("close_inspect_max_standoff_m").value
            ),
            close_inspect_overhang_margin_m=float(
                self.get_parameter("close_inspect_overhang_margin_m").value
            ),
            close_inspect_fov_margin_fraction=float(
                self.get_parameter("close_inspect_fov_margin_fraction").value
            ),
        )
        self._head_motion = HeadMotionManager(self)

        self._state = "WAITING_FOR_TABLE_BELIEF"
        self._latest_scene: Optional[PerceivedScene] = None
        self._latest_scene_receipt_s: Optional[float] = None
        self._locked_table: Optional[TableBelief] = None
        self._planned_viewpoint: Optional[np.ndarray] = None
        self._viewpoint: Optional[np.ndarray] = None
        self._view_reached = False
        self._view_failed = False
        self._degraded_observation = False
        self._viewpoint_failure_reason: Optional[str] = None
        self._last_qualifying_object_count = 0
        self._settled_since: Optional[float] = None
        self._motion_started_at: Optional[float] = None
        self._last_progress_at: Optional[float] = None
        self._best_position_error = math.inf
        self._best_orientation_error = math.inf
        self._head_velocity_norm: Optional[float] = None
        self._head_velocity_receipt_s: Optional[float] = None
        self._last_head_positions: Dict[str, float] = {}
        self._last_head_position_time_s: Optional[float] = None
        self._filtered_head_velocity: Optional[np.ndarray] = None
        self._camera_intrinsics: Optional[tuple[float, float, int, int]] = None
        self._close_focus: Optional[np.ndarray] = None
        self._close_standoff_m: Optional[float] = None
        self._phase1_started_at = time.monotonic()
        self._waiting_for_close_objects_reported = False
        self._missing_intrinsics_reported = False
        self._integration_enabled = True
        self._integration_opened_at: Optional[float] = time.monotonic()
        self._last_evaluated_scene_receipt_s: Optional[float] = None
        self._last_fused: Optional[PerceivedScene] = None
        self._stable_fused_updates = 0
        self._pending_snapshot: Optional[PerceivedScene] = None
        self._snapshot_published = False
        self._error_message: Optional[str] = None
        self._error_home_restored = False

        self._owner_pub = self.create_publisher(
            String, str(self.get_parameter("owner_topic").value), 10
        )
        self._state_pub = self.create_publisher(
            String, str(self.get_parameter("state_topic").value), 10
        )
        self._integration_pub = self.create_publisher(
            Bool, str(self.get_parameter("integration_enabled_topic").value), 10
        )
        self._debug_pub = self.create_publisher(
            String, str(self.get_parameter("debug_topic").value), 10
        )
        snapshot_qos = QoSProfile(depth=1)
        snapshot_qos.reliability = ReliabilityPolicy.RELIABLE
        snapshot_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self._snapshot_pub = self.create_publisher(
            PerceivedScene,
            str(self.get_parameter("snapshot_topic").value),
            snapshot_qos,
        )
        self._snapshot_markers_pub = self.create_publisher(
            MarkerArray,
            str(self.get_parameter("snapshot_markers_topic").value),
            snapshot_qos,
        )

        self.create_subscription(
            PerceivedScene,
            str(self.get_parameter("input_scene_topic").value),
            self._scene_callback,
            10,
        )
        self.create_subscription(
            JointState,
            str(self.get_parameter("joint_state_topic").value),
            self._joint_state_callback,
            20,
        )
        self.create_subscription(
            CameraInfo,
            str(self.get_parameter("camera_info_topic").value),
            self._camera_info_callback,
            10,
        )

        rate = max(1.0, float(self.get_parameter("control_rate_hz").value))
        self.create_timer(1.0 / rate, self._control_tick)
        self.get_logger().info(
            "Reference-style close inspection configured: "
            f"minimum_objects={self._minimum_confirmed_objects}, "
            f"stable_frames={self._stable_required}."
        )

    def _scene_callback(self, message: PerceivedScene) -> None:
        if message.header.frame_id and message.header.frame_id != self._world_frame:
            self.get_logger().error(
                "Ignoring PerceivedScene in frame "
                f"'{message.header.frame_id}'; explorer world_frame is "
                f"'{self._world_frame}'.",
                throttle_duration_sec=3.0,
            )
            return
        self._latest_scene = copy.deepcopy(message)
        self._latest_scene_receipt_s = time.monotonic()
        if (
            self._locked_table is None
            and not message.stale
            and self._head_is_stationary()
        ):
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

    def _joint_state_callback(self, message: JointState) -> None:
        receipt_s = time.monotonic()
        position_by_name = {
            name: float(position)
            for name, position in zip(message.name, message.position)
            if name in self._head_joint_name_set
            and math.isfinite(float(position))
        }
        if not self._head_joint_name_set.issubset(position_by_name):
            return

        stamp_s = (
            float(message.header.stamp.sec)
            + float(message.header.stamp.nanosec) * 1.0e-9
        )
        sample_time_s = stamp_s if stamp_s > 0.0 else receipt_s
        if (
            not self._head_joint_name_set.issubset(self._last_head_positions)
            or self._last_head_position_time_s is None
        ):
            self._last_head_positions = position_by_name
            self._last_head_position_time_s = sample_time_s
            self._filtered_head_velocity = np.zeros(
                len(self._head_joint_names), dtype=float
            )
            return

        dt = sample_time_s - self._last_head_position_time_s
        previous = self._last_head_positions
        self._last_head_positions = position_by_name
        self._last_head_position_time_s = sample_time_s
        if dt <= 1.0e-5:
            self._filtered_head_velocity = None
            self._head_velocity_norm = None
            self._head_velocity_receipt_s = None
            return

        raw_velocity = np.asarray(
            [
                (position_by_name[name] - previous[name]) / dt
                for name in self._head_joint_names
            ],
            dtype=float,
        )
        if self._filtered_head_velocity is None:
            self._filtered_head_velocity = np.zeros_like(raw_velocity)
        alpha = self._head_velocity_ema_alpha
        self._filtered_head_velocity = (
            alpha * raw_velocity
            + (1.0 - alpha) * self._filtered_head_velocity
        )
        self._head_velocity_norm = float(
            np.linalg.norm(self._filtered_head_velocity)
        )
        self._head_velocity_receipt_s = receipt_s

    def _camera_info_callback(self, message: CameraInfo) -> None:
        fx = float(message.k[0])
        fy = float(message.k[4])
        width = int(message.width)
        height = int(message.height)
        if fx > 0.0 and fy > 0.0 and width > 0 and height > 0:
            self._camera_intrinsics = (fx, fy, width, height)

    def _control_tick(self) -> None:
        if self._state == "FROZEN":
            self._publish_lifecycle()
            self._publish_debug()
            return
        try:
            if self._state == "WAITING_FOR_TABLE_BELIEF":
                self._wait_for_table_belief_and_tf()
            elif self._state == "WAITING_FOR_QP":
                self._wait_for_qp()
            elif self._state == "MOVING_TO_VIEW":
                self._move_to_view()
            elif self._state == "SETTLING_AT_VIEW":
                self._settle_at_view()
            elif self._state == "FREEZING":
                self._freeze_world()
            elif self._state == "RETURNING_HOME":
                self._return_home_after_freeze()
            elif self._state == "ERROR_RETURNING_HOME":
                self._return_home_after_error()
        except (RuntimeError, ValueError) as error:
            self._error_message = str(error)
            self.get_logger().error(self._error_message)
            self._error_home_restored = False
            self._start_motion("ERROR_RETURNING_HOME")
        self._publish_lifecycle()
        self._publish_debug()

    def _wait_for_table_belief_and_tf(self) -> None:
        if not self._table_estimator.ready:
            return
        if not self._head_motion.initialize_from_tf():
            return
        candidate_table = self._table_estimator.lock()
        if time.monotonic() - self._phase1_started_at < self._close_phase1_duration_s:
            return
        selected = self._close_inspect_objects()
        if selected is None:
            if not self._waiting_for_close_objects_reported:
                self.get_logger().info(
                    "Close-inspection Phase 1: waiting for "
                    f"{self._close_required_objects} confirmed graspable "
                    "object track(s). Shape classification is deferred until "
                    "the close view."
                )
                self._waiting_for_close_objects_reported = True
            return
        self._waiting_for_close_objects_reported = False
        centers = [
            [obj.pose.position.x, obj.pose.position.y, obj.pose.position.z]
            for obj in selected
        ]
        if self._camera_intrinsics is None and not self._missing_intrinsics_reported:
            self.get_logger().warn(
                "CameraInfo has not arrived; close inspection will use the "
                "configured maximum standoff, matching main_head's fallback."
            )
            self._missing_intrinsics_reported = True
        pose, focus, standoff = self._planner.close_inspect_view(
            centers,
            candidate_table.rotation[:, 2],
            self._camera_intrinsics,
        )
        self._planned_viewpoint = pose.copy()
        self._viewpoint = pose
        self._close_focus = focus
        self._close_standoff_m = standoff
        self.get_logger().info(
            "Close-inspection Phase 2 planned from object tracks "
            f"{[int(obj.track_id) for obj in selected]}: focus="
            f"[{focus[0]:.3f}, {focus[1]:.3f}, {focus[2]:.3f}], "
            f"standoff={standoff:.3f} m. This is the permanent elevated view."
        )
        self._locked_table = candidate_table
        self._state = "WAITING_FOR_QP"
        table = self._locked_table
        self.get_logger().info(
            "Table belief locked: center="
            f"[{table.center[0]:.3f}, {table.center[1]:.3f}, {table.center[2]:.3f}], "
            f"half-extents=[{table.half_extent_u:.3f}, {table.half_extent_v:.3f}], "
            f"observations={table.observation_count}."
        )

    def _close_inspect_objects(self) -> Optional[List[PerceivedObject]]:
        """Select bootstrap tracks without requiring an initial-view shape.

        The elevated view is what provides enough geometric evidence for shape
        classification on real hardware. Requiring a known shape here creates
        a bootstrap deadlock, so Phase 1 uses only confirmed graspable tracks
        that pass the existing object-confidence gate. Final convergence still
        applies the shape type and shape-confidence gates.
        """

        scene = self._latest_scene
        if not self._scene_is_current() or scene is None or scene.stale:
            return None
        candidates = [
            obj
            for obj in scene.objects
            if obj.lifecycle_state == PerceivedObject.STATE_CONFIRMED
            and obj.role == PerceivedObject.ROLE_GRASPABLE
            and float(obj.confidence) >= self._minimum_confidence
        ]
        if len(candidates) < self._close_required_objects:
            return None
        candidates.sort(key=lambda obj: float(obj.confidence), reverse=True)
        return candidates[: self._close_required_objects]

    def _wait_for_qp(self) -> None:
        if not self._head_motion.wait_for_qp():
            return
        self._start_motion("MOVING_TO_VIEW")

    def _move_to_view(self) -> None:
        if self._motion_timed_out():
            self._skip_current_view(
                f"QP target was not reached within {self._motion_timeout_s:.1f}s"
            )
            return
        if self._viewpoint is None:
            raise RuntimeError("Close-inspection viewpoint is unavailable")
        self._head_motion.command_optical_pose(self._viewpoint)
        if not self._head_motion.target_reached():
            self._settled_since = None
            if self._viewpoint_motion_stalled():
                self._skip_current_view(
                    "desired-vs-actual camera error stopped improving; "
                    "the pose is likely infeasible under joint/safety constraints"
                )
            return
        self._state = "SETTLING_AT_VIEW"
        self._view_reached = True
        self._settled_since = time.monotonic()

    def _settle_at_view(self) -> None:
        if self._viewpoint is None:
            raise RuntimeError("Close-inspection viewpoint is unavailable")
        self._head_motion.command_optical_pose(self._viewpoint)
        if not self._head_motion.target_reached():
            if self._degraded_observation:
                held_pose = self._head_motion.hold_current_pose()
                if held_pose is not None:
                    self._viewpoint = held_pose
                self._settled_since = None
                return
            # Once a previously reached pose is lost, give the QP a fresh window.
            self._start_motion("MOVING_TO_VIEW")
            return
        if not self._head_is_stationary():
            self._settled_since = None
            self._reset_stable_run()
            return
        if self._settled_since is None:
            self._settled_since = time.monotonic()
            return

        settled_duration = time.monotonic() - self._settled_since
        if settled_duration < self._settle_time_s:
            return
        # Control runs faster than the point cloud. Waiting for the next scene
        # is normal and must not reset the settled-observation window.
        if not self._latest_scene_is_unevaluated():
            return
        if not self._locked_table_visible():
            self._reject_latest_scene_for_stability()
            return
        if not self._accept_latest_scene():
            return

        if self._should_freeze():
            self._prepare_snapshot_at_final_view()
            return

    def _locked_table_visible(self) -> bool:
        scene = self._latest_scene
        if (
            scene is None
            or scene.stale
            or self._locked_table is None
            or not self._scene_is_newer_than_integration_gate()
        ):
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
        self._view_failed = True
        self._degraded_observation = True
        self._viewpoint_failure_reason = reason
        current_pose = self._head_motion.hold_current_pose()
        if current_pose is None:
            raise RuntimeError(
                "Close-inspection viewpoint failed and the current optical pose "
                "could not be recovered from TF"
            )
        self._viewpoint = current_pose
        self._state = "SETTLING_AT_VIEW"
        self._settled_since = None
        self._reset_stable_run()
        self.get_logger().warn(
            "Preferred close-inspection viewpoint was not reachable: "
            f"{reason}. Holding the best current camera pose and collecting a "
            "degraded-confidence world instead of aborting exploration."
        )

    def _prepare_snapshot_at_final_view(self) -> None:
        snapshot = copy.deepcopy(self._last_fused)
        snapshot.converged = True
        snapshot.stale = False
        snapshot.scene_version += 1
        self._pending_snapshot = snapshot
        self._state = "FREEZING"
        quality = "degraded-confidence" if self._degraded_observation else "nominal"
        self.get_logger().info(
            f"World converged from consecutive settled {quality} observations. "
            "Freezing the estimate before the return motion so that moving-head "
            "frames cannot degrade it."
        )

    def _freeze_world(self) -> None:
        if self._pending_snapshot is None:
            raise RuntimeError("No frozen world snapshot is available after exploration")
        if not self._snapshot_published:
            self._snapshot_pub.publish(self._pending_snapshot)
            self._snapshot_markers_pub.publish(
                self._snapshot_to_markers(self._pending_snapshot)
            )
            self._snapshot_published = True
        self._start_motion("RETURNING_HOME", reset_fusion=False)
        self.get_logger().info(
            f"World snapshot frozen with "
            f"{len(self._pending_snapshot.objects)} settled objects. "
            "Returning the camera to its initial pose before releasing head "
            "ownership to the normal QP."
        )

    @staticmethod
    def _snapshot_to_markers(scene: PerceivedScene) -> MarkerArray:
        """Render the immutable final scene without sharing the live CBF topic."""

        result = MarkerArray()

        for index, surface in enumerate(scene.surfaces):
            marker = Marker()
            marker.header = copy.deepcopy(scene.header)
            marker.ns = "world_snapshot/surfaces"
            marker.id = index
            marker.type = Marker.CUBE
            marker.action = Marker.ADD
            marker.pose.position = copy.deepcopy(surface.centroid)
            marker.pose.position.z = float(surface.surface_height_m)
            marker.pose.orientation = copy.deepcopy(surface.orientation)
            marker.scale.x = max(0.01, 2.0 * float(surface.half_extent_u))
            marker.scale.y = max(0.01, 2.0 * float(surface.half_extent_v))
            marker.scale.z = 0.01
            marker.color.r = 0.10
            marker.color.g = 0.85
            marker.color.b = 0.20
            marker.color.a = 0.35
            result.markers.append(marker)

        for obj in scene.objects:
            dimensions = [float(value) for value in obj.dimensions]
            marker = Marker()
            marker.header = copy.deepcopy(scene.header)
            marker.ns = "world_snapshot/objects"
            marker.id = int(obj.track_id)
            marker.action = Marker.ADD
            marker.pose = copy.deepcopy(obj.pose)

            if obj.shape_type == PerceivedObject.SHAPE_CYLINDER:
                if len(dimensions) < 2:
                    continue
                marker.type = Marker.CYLINDER
                marker.scale.x = max(0.01, dimensions[0])
                marker.scale.y = max(0.01, dimensions[0])
                marker.scale.z = max(0.01, dimensions[1])
            elif obj.shape_type == PerceivedObject.SHAPE_SPHERE:
                if not dimensions:
                    continue
                marker.type = Marker.SPHERE
                diameter = max(0.01, dimensions[0])
                marker.scale.x = diameter
                marker.scale.y = diameter
                marker.scale.z = diameter
            else:
                # UNKNOWN objects retain their conservative three-axis OBB.
                if len(dimensions) < 3:
                    continue
                marker.type = Marker.CUBE
                marker.scale.x = max(0.01, dimensions[0])
                marker.scale.y = max(0.01, dimensions[1])
                marker.scale.z = max(0.01, dimensions[2])

            if obj.role == PerceivedObject.ROLE_OBSTACLE:
                marker.color.r = 0.90
                marker.color.g = 0.25
                marker.color.b = 0.10
            elif obj.shape_type == PerceivedObject.SHAPE_UNKNOWN:
                marker.color.r = 0.65
                marker.color.g = 0.65
                marker.color.b = 0.65
            elif obj.shape_type == PerceivedObject.SHAPE_CYLINDER:
                marker.color.r = 0.15
                marker.color.g = 0.45
                marker.color.b = 0.95
            else:
                marker.color.r = 0.95
                marker.color.g = 0.60
                marker.color.b = 0.10
            marker.color.a = 0.70
            result.markers.append(marker)

        return result

    def _return_home_after_freeze(self) -> None:
        """Return home with integration closed, then release QP ownership."""

        initial_pose = self._head_motion.initial_world_optical
        if initial_pose is None:
            raise RuntimeError("initial optical pose is unavailable after freezing")
        self._head_motion.command_optical_pose(initial_pose)
        if not self._head_motion.target_reached() or not self._head_is_stationary():
            self._settled_since = None
            if self._motion_timed_out():
                self.get_logger().warn(
                    "Return to the initial camera pose is taking longer than "
                    f"{self._motion_timeout_s:.1f}s; continuing safely with "
                    "exploration ownership and perception integration disabled.",
                    throttle_duration_sec=5.0,
                )
            return
        if self._settled_since is None:
            self._settled_since = time.monotonic()
            return
        if time.monotonic() - self._settled_since < self._settle_time_s:
            return
        self._head_motion.release()
        self._state = "FROZEN"
        self.get_logger().info(
            "World FROZEN and camera restored to its initial pose. Head "
            "ownership returned to the normal QP behavior."
        )

    def _return_home_after_error(self) -> None:
        """Return to the pre-exploration pose before reopening integration."""

        initial_pose = self._head_motion.initial_world_optical
        if initial_pose is None:
            self._finish_failed_recovery("initial optical pose is unavailable")
            return
        if self._motion_timed_out():
            self._finish_failed_recovery(
                f"return-home target was not reached within {self._motion_timeout_s:.1f}s"
            )
            return
        self._head_motion.command_optical_pose(initial_pose)
        if not self._head_motion.target_reached():
            self._settled_since = None
            self._reset_stable_run()
            return
        if not self._head_is_stationary():
            self._settled_since = None
            self._reset_stable_run()
            return
        if self._settled_since is None:
            self._settled_since = time.monotonic()
            return
        if time.monotonic() - self._settled_since < self._settle_time_s:
            return
        self._head_motion.release()
        self._error_home_restored = True
        self._state = "ERROR"
        self.get_logger().error(
            "Exploration stopped, but the head returned to its original pose "
            "before perception integration resumed. "
            f"Cause: {self._error_message}"
        )

    def _finish_failed_recovery(self, reason: str) -> None:
        self._head_motion.release()
        self._error_home_restored = False
        self._state = "ERROR"
        self.get_logger().error(
            "Exploration and return-home recovery both failed; perception "
            "integration remains disabled to protect the last good estimate. "
            f"Recovery cause: {reason}. Original cause: {self._error_message}"
        )

    def _accept_latest_scene(self) -> bool:
        scene = self._latest_scene
        if scene is None or not self._latest_scene_is_unevaluated():
            return False
        self._last_evaluated_scene_receipt_s = self._latest_scene_receipt_s
        if scene.stale:
            self._reset_stable_run()
            return False
        confirmed = [
            obj
            for obj in scene.objects
            if obj.lifecycle_state == PerceivedObject.STATE_CONFIRMED
            and obj.confidence >= self._effective_minimum_confidence()
        ]
        graspable = [
            obj for obj in confirmed if self._qualifies_for_convergence(obj)
        ]
        graspable.sort(key=lambda obj: float(obj.confidence), reverse=True)
        if len(graspable) < self._minimum_confirmed_objects:
            self._reset_stable_run()
            return False
        selected_graspable = graspable[: self._minimum_confirmed_objects]
        selected_ids = {int(obj.track_id) for obj in selected_graspable}
        selected_world = [
            obj
            for obj in confirmed
            if obj.role == PerceivedObject.ROLE_OBSTACLE
            or int(obj.track_id) in selected_ids
        ]
        self._last_qualifying_object_count = len(selected_graspable)
        fused = self._build_fused_scene(scene, selected_world)
        self._update_fused_stability(fused)
        self._last_fused = fused
        return True

    def _build_fused_scene(
        self, source: PerceivedScene, confirmed: List[PerceivedObject]
    ) -> PerceivedScene:
        """Apply a bounded EMA within one stationary observation dwell.

        Motion resets ``_last_fused``, so this never averages incompatible
        Cartesian views or accumulates raw point clouds. It only denoises
        consecutive settled estimates, matching the reference's object/table
        EMA without the layered-cloud failure mode.
        """

        fused = copy.deepcopy(source)
        fused.objects = [copy.deepcopy(obj) for obj in confirmed]
        previous = self._last_fused
        alpha = self._settled_scene_ema_alpha
        previous_objects = (
            {} if previous is None else {int(obj.track_id): obj for obj in previous.objects}
        )
        for template in fused.objects:
            old = previous_objects.get(int(template.track_id))
            if old is not None:
                template.pose.position.x = self._ema(
                    template.pose.position.x, old.pose.position.x, alpha
                )
                template.pose.position.y = self._ema(
                    template.pose.position.y, old.pose.position.y, alpha
                )
                template.pose.position.z = self._ema(
                    template.pose.position.z, old.pose.position.z, alpha
                )
                if (
                    template.shape_type == old.shape_type
                    and len(template.dimensions) == len(old.dimensions)
                ):
                    template.dimensions = [
                        self._ema(current, previous_value, alpha)
                        for current, previous_value in zip(
                            template.dimensions, old.dimensions
                        )
                    ]
                self._filter_pose_orientation(template, old, alpha)
            template.velocity.linear.x = 0.0
            template.velocity.linear.y = 0.0
            template.velocity.linear.z = 0.0

        if previous is not None:
            previous_surfaces = {
                surface.surface_id: surface for surface in previous.surfaces
            }
            for surface in fused.surfaces:
                old = previous_surfaces.get(surface.surface_id)
                if old is not None:
                    self._filter_surface(surface, old, alpha)

        fused.converged = False
        fused.stale = False
        return fused

    @staticmethod
    def _ema(current: float, previous: float, alpha: float) -> float:
        return float(alpha * float(current) + (1.0 - alpha) * float(previous))

    @classmethod
    def _filter_pose_orientation(
        cls, current: PerceivedObject, previous: PerceivedObject, alpha: float
    ) -> None:
        quaternion = cls._ema_quaternion(
            np.asarray(
                [
                    current.pose.orientation.x,
                    current.pose.orientation.y,
                    current.pose.orientation.z,
                    current.pose.orientation.w,
                ],
                dtype=float,
            ),
            np.asarray(
                [
                    previous.pose.orientation.x,
                    previous.pose.orientation.y,
                    previous.pose.orientation.z,
                    previous.pose.orientation.w,
                ],
                dtype=float,
            ),
            alpha,
        )
        if quaternion is None:
            return
        (
            current.pose.orientation.x,
            current.pose.orientation.y,
            current.pose.orientation.z,
            current.pose.orientation.w,
        ) = [float(value) for value in quaternion]

    @classmethod
    def _filter_surface(cls, current, previous, alpha: float) -> None:
        current.centroid.x = cls._ema(current.centroid.x, previous.centroid.x, alpha)
        current.centroid.y = cls._ema(current.centroid.y, previous.centroid.y, alpha)
        current.centroid.z = cls._ema(current.centroid.z, previous.centroid.z, alpha)
        current.surface_height_m = cls._ema(
            current.surface_height_m, previous.surface_height_m, alpha
        )
        current.half_extent_u = cls._ema(
            current.half_extent_u, previous.half_extent_u, alpha
        )
        current.half_extent_v = cls._ema(
            current.half_extent_v, previous.half_extent_v, alpha
        )

        normal = alpha * np.asarray(
            [current.normal.x, current.normal.y, current.normal.z], dtype=float
        ) + (1.0 - alpha) * np.asarray(
            [previous.normal.x, previous.normal.y, previous.normal.z], dtype=float
        )
        normal_norm = float(np.linalg.norm(normal))
        if normal_norm > 1.0e-9:
            normal /= normal_norm
            current.normal.x, current.normal.y, current.normal.z = [
                float(value) for value in normal
            ]
            center = np.asarray(
                [current.centroid.x, current.centroid.y, current.surface_height_m],
                dtype=float,
            )
            current.plane_coefficients = [
                float(normal[0]),
                float(normal[1]),
                float(normal[2]),
                -float(np.dot(normal, center)),
            ]

        quaternion = cls._ema_quaternion(
            np.asarray(
                [
                    current.orientation.x,
                    current.orientation.y,
                    current.orientation.z,
                    current.orientation.w,
                ],
                dtype=float,
            ),
            np.asarray(
                [
                    previous.orientation.x,
                    previous.orientation.y,
                    previous.orientation.z,
                    previous.orientation.w,
                ],
                dtype=float,
            ),
            alpha,
        )
        if quaternion is not None:
            (
                current.orientation.x,
                current.orientation.y,
                current.orientation.z,
                current.orientation.w,
            ) = [float(value) for value in quaternion]

    @staticmethod
    def _ema_quaternion(current: np.ndarray, previous: np.ndarray, alpha: float):
        current_norm = float(np.linalg.norm(current))
        previous_norm = float(np.linalg.norm(previous))
        if current_norm <= 1.0e-9 or previous_norm <= 1.0e-9:
            return None
        current = current / current_norm
        previous = previous / previous_norm
        if float(np.dot(current, previous)) < 0.0:
            current = -current
        filtered = alpha * current + (1.0 - alpha) * previous
        norm = float(np.linalg.norm(filtered))
        return None if norm <= 1.0e-9 else filtered / norm

    def _qualifies_for_convergence(self, obj: PerceivedObject) -> bool:
        if obj.role != PerceivedObject.ROLE_GRASPABLE:
            return False
        if obj.shape_type == PerceivedObject.SHAPE_UNKNOWN:
            return False
        if obj.shape_confidence < self._effective_minimum_shape_confidence():
            return False
        return True

    def _effective_minimum_confidence(self) -> float:
        return (
            self._degraded_minimum_confidence
            if self._degraded_observation
            else self._minimum_confidence
        )

    def _effective_minimum_shape_confidence(self) -> float:
        return (
            self._degraded_minimum_shape_confidence
            if self._degraded_observation
            else self._minimum_shape_confidence
        )

    def _effective_stable_required(self) -> int:
        return (
            self._degraded_stable_required
            if self._degraded_observation
            else self._stable_required
        )

    def _convergence_objects(self, scene: PerceivedScene) -> List[PerceivedObject]:
        return [obj for obj in scene.objects if self._qualifies_for_convergence(obj)]

    def _update_fused_stability(self, fused: PerceivedScene) -> None:
        previous = self._last_fused
        if previous is None:
            self._stable_fused_updates = 1
            return
        previous_objects = self._convergence_objects(previous)
        current_objects = self._convergence_objects(fused)
        previous_by_id = {int(obj.track_id): obj for obj in previous_objects}
        stable = len(previous_by_id) == len(current_objects)
        for obj in current_objects:
            old = previous_by_id.get(int(obj.track_id))
            if old is None:
                stable = False
                break
            if obj.shape_type != old.shape_type:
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
            if self._orientation_is_observable(obj):
                orientation_drift = self._quaternion_distance(
                    obj.pose.orientation, old.pose.orientation
                )
                if orientation_drift > self._max_orientation_drift:
                    stable = False
                    break

        previous_table = self._table_signature(previous)
        current_table = self._table_signature(fused)
        if previous_table is None or current_table is None:
            stable = False
        else:
            table_position_drift = float(
                np.linalg.norm(current_table[0] - previous_table[0])
            )
            table_extent_drift = float(
                np.linalg.norm(current_table[1] - previous_table[1])
            )
            if (
                table_position_drift > self._max_position_drift
                or table_extent_drift > self._max_dimension_drift
            ):
                stable = False
            table_normal_drift = self._axis_distance(
                current_table[2], previous_table[2], signed=True
            )
            if table_normal_drift > self._max_orientation_drift:
                stable = False
            if current_table[3] is not None and previous_table[3] is not None:
                table_axis_drift = self._axis_distance(
                    current_table[3], previous_table[3], signed=False
                )
                if table_axis_drift > self._max_orientation_drift:
                    stable = False

        # The current valid frame starts a fresh run after any discontinuity,
        # matching the reference monitor's consecutive-frame semantics.
        self._stable_fused_updates = (
            self._stable_fused_updates + 1 if stable else 1
        )

    def _table_signature(self, scene: PerceivedScene):
        """Return table centre, extents, normal, and observable long axis."""

        if not scene.surfaces:
            return None
        if self._locked_table is None:
            surface = max(
                scene.surfaces, key=lambda candidate: float(candidate.confidence)
            )
        else:
            surface = min(
                scene.surfaces,
                key=lambda candidate: float(
                    np.linalg.norm(
                        np.asarray(
                            [
                                candidate.centroid.x,
                                candidate.centroid.y,
                                candidate.surface_height_m,
                            ],
                            dtype=float,
                        )
                        - self._locked_table.center
                    )
                ),
            )
        center = np.asarray(
            [surface.centroid.x, surface.centroid.y, surface.surface_height_m],
            dtype=float,
        )
        half_extents = np.asarray(
            [surface.half_extent_u, surface.half_extent_v], dtype=float
        )
        extents = 2.0 * np.sort(half_extents)
        normal = np.asarray(
            [surface.normal.x, surface.normal.y, surface.normal.z], dtype=float
        )
        normal_norm = float(np.linalg.norm(normal))
        if (
            not np.all(np.isfinite(center))
            or not np.all(np.isfinite(extents))
            or not np.all(np.isfinite(normal))
            or normal_norm <= 1.0e-9
        ):
            return None
        normal /= normal_norm

        long_axis = None
        largest = float(np.max(np.abs(half_extents)))
        if largest > 1.0e-9 and (
            abs(float(half_extents[0] - half_extents[1])) / largest
        ) >= 0.10:
            quaternion = np.asarray(
                [
                    surface.orientation.x,
                    surface.orientation.y,
                    surface.orientation.z,
                    surface.orientation.w,
                ],
                dtype=float,
            )
            try:
                rotation = quaternion_xyzw_to_matrix(quaternion)
            except ValueError:
                rotation = None
            if rotation is not None:
                axis_index = 0 if half_extents[0] >= half_extents[1] else 1
                long_axis = rotation[:, axis_index]
                long_axis /= float(np.linalg.norm(long_axis))
        return center, extents, normal, long_axis

    @staticmethod
    def _axis_distance(current: np.ndarray, previous: np.ndarray, signed: bool) -> float:
        cosine = float(np.dot(current, previous))
        if not signed:
            cosine = abs(cosine)
        return math.acos(float(np.clip(cosine, -1.0, 1.0)))

    @staticmethod
    def _orientation_is_observable(obj: PerceivedObject) -> bool:
        if obj.shape_type not in (
            PerceivedObject.SHAPE_BOX,
            PerceivedObject.SHAPE_UNKNOWN,
        ) or len(obj.dimensions) < 2:
            return False
        width = max(abs(float(obj.dimensions[0])), abs(float(obj.dimensions[1])))
        return width > 1.0e-9 and (
            abs(float(obj.dimensions[0]) - float(obj.dimensions[1])) / width
        ) >= 0.10

    @staticmethod
    def _quaternion_distance(current, previous) -> float:
        current_q = np.asarray(
            [current.x, current.y, current.z, current.w], dtype=float
        )
        previous_q = np.asarray(
            [previous.x, previous.y, previous.z, previous.w], dtype=float
        )
        current_norm = float(np.linalg.norm(current_q))
        previous_norm = float(np.linalg.norm(previous_q))
        if current_norm <= 1.0e-9 or previous_norm <= 1.0e-9:
            return math.inf
        cosine = abs(float(np.dot(current_q / current_norm, previous_q / previous_norm)))
        return 2.0 * math.acos(float(np.clip(cosine, -1.0, 1.0)))

    def _should_freeze(self) -> bool:
        return (
            (self._view_reached or self._degraded_observation)
            and self._last_fused is not None
            and self._last_qualifying_object_count
            >= self._minimum_confirmed_objects
            and self._stable_fused_updates >= self._effective_stable_required()
        )

    def _start_motion(self, state: str, *, reset_fusion: bool = True) -> None:
        if reset_fusion:
            self._reset_stable_run()
        self._state = state
        self._settled_since = None
        self._motion_started_at = time.monotonic()
        self._last_progress_at = self._motion_started_at
        self._best_position_error = math.inf
        self._best_orientation_error = math.inf

    def _motion_timed_out(self) -> bool:
        if self._motion_started_at is None:
            self._motion_started_at = time.monotonic()
        return time.monotonic() - self._motion_started_at > self._motion_timeout_s

    def _viewpoint_motion_stalled(self) -> bool:
        diagnostics = self._head_motion.diagnostics()
        position_error = diagnostics.get("position_error_m")
        orientation_error = diagnostics.get("orientation_error_rad")
        now = time.monotonic()
        progressed = False
        if position_error is not None and (
            self._best_position_error - float(position_error)
            >= self._minimum_position_progress
        ):
            self._best_position_error = float(position_error)
            progressed = True
        if orientation_error is not None and (
            self._best_orientation_error - float(orientation_error)
            >= self._minimum_orientation_progress
        ):
            self._best_orientation_error = float(orientation_error)
            progressed = True
        if progressed or self._last_progress_at is None:
            self._last_progress_at = now
            return False
        return now - self._last_progress_at > self._viewpoint_stall_timeout_s

    def _head_is_stationary(self) -> bool:
        if not self._require_head_velocity:
            return True
        if (
            self._head_velocity_norm is None
            or self._head_velocity_receipt_s is None
            or time.monotonic() - self._head_velocity_receipt_s
            > self._maximum_head_velocity_age_s
        ):
            return False
        return self._head_velocity_norm <= self._maximum_head_velocity_norm

    def _scene_is_newer_than_integration_gate(self) -> bool:
        return (
            self._scene_is_current()
            and self._integration_opened_at is not None
            and self._latest_scene_receipt_s is not None
            and self._latest_scene_receipt_s >= self._integration_opened_at
        )

    def _scene_is_current(self) -> bool:
        return (
            self._latest_scene_receipt_s is not None
            and time.monotonic() - self._latest_scene_receipt_s
            <= self._scene_timeout_s
        )

    def _latest_scene_is_unevaluated(self) -> bool:
        return (
            self._scene_is_newer_than_integration_gate()
            and self._latest_scene_receipt_s is not None
            and (
                self._last_evaluated_scene_receipt_s is None
                or self._latest_scene_receipt_s
                > self._last_evaluated_scene_receipt_s
            )
        )

    def _reject_latest_scene_for_stability(self) -> None:
        """Reset a stable run once for each new invalid settled scene."""

        if (
            self._scene_is_newer_than_integration_gate()
            and self._latest_scene_receipt_s is not None
            and (
                self._last_evaluated_scene_receipt_s is None
                or self._latest_scene_receipt_s
                > self._last_evaluated_scene_receipt_s
            )
        ):
            self._last_evaluated_scene_receipt_s = self._latest_scene_receipt_s
            self._reset_stable_run()

    def _reset_stable_run(self) -> None:
        self._stable_fused_updates = 0
        self._last_fused = None
        self._last_qualifying_object_count = 0

    def _publish_lifecycle(self) -> None:
        owner = "QP" if self._state in ("FROZEN", "ERROR") else "EXPLORING"
        self._owner_pub.publish(String(data=owner))
        self._state_pub.publish(String(data=self._state))
        integration_enabled = self._integration_should_be_enabled()
        if integration_enabled and not self._integration_enabled:
            self._integration_opened_at = time.monotonic()
        elif not integration_enabled:
            self._integration_opened_at = None
        self._integration_enabled = integration_enabled
        self._integration_pub.publish(Bool(data=integration_enabled))

    def _integration_should_be_enabled(self) -> bool:
        if self._state == "WAITING_FOR_TABLE_BELIEF":
            return self._head_is_stationary()
        if self._state == "FROZEN":
            return False
        if self._state == "ERROR":
            return self._error_home_restored
        return self._state == "SETTLING_AT_VIEW" and self._head_is_stationary()

    def _publish_debug(self) -> None:
        now = time.monotonic()
        table = self._locked_table or self._table_estimator.belief
        scene = self._latest_scene
        motion = self._head_motion.diagnostics()
        payload = {
            "schema_version": 2,
            "stamp": self.get_clock().now().nanoseconds * 1.0e-9,
            "state": self._state,
            "owner": "QP" if self._state in ("FROZEN", "ERROR") else "EXPLORING",
            "integration_enabled": self._integration_enabled,
            "post_settle_scene_available": self._scene_is_newer_than_integration_gate(),
            "view_reached": self._view_reached,
            "view_failed": self._view_failed,
            "degraded_observation": self._degraded_observation,
            "viewpoint_failure_reason": self._viewpoint_failure_reason,
            "minimum_confirmed_objects": self._minimum_confirmed_objects,
            "effective_minimum_object_confidence": (
                self._effective_minimum_confidence()
            ),
            "effective_minimum_shape_confidence": (
                self._effective_minimum_shape_confidence()
            ),
            "qualifying_graspable_count": self._last_qualifying_object_count,
            "stable_fused_updates": self._stable_fused_updates,
            "required_stable_fused_updates": self._effective_stable_required(),
            "motion_elapsed_s": (
                None
                if self._motion_started_at is None
                else max(0.0, now - self._motion_started_at)
            ),
            "settled_elapsed_s": (
                None
                if self._settled_since is None
                else max(0.0, now - self._settled_since)
            ),
            "head_velocity_norm": self._head_velocity_norm,
            "head_velocity_feedback_required": self._require_head_velocity,
            "head_stationary": self._head_is_stationary(),
            "error": self._error_message,
            "error_home_restored": self._error_home_restored,
            "table": self._table_debug_payload(table),
            "close_inspect_focus": (
                None if self._close_focus is None else self._close_focus.tolist()
            ),
            "close_inspect_standoff_m": self._close_standoff_m,
            "camera_intrinsics_available": self._camera_intrinsics is not None,
            "viewpoint": None if self._viewpoint is None else self._viewpoint.tolist(),
            "planned_viewpoint": (
                None
                if self._planned_viewpoint is None
                else self._planned_viewpoint.tolist()
            ),
            "scene": {
                "available": scene is not None,
                "stale": None if scene is None else bool(scene.stale),
                "converged": None if scene is None else bool(scene.converged),
                "object_count": 0 if scene is None else len(scene.objects),
                "confirmed_object_count": (
                    0
                    if scene is None
                    else sum(
                        obj.lifecycle_state == PerceivedObject.STATE_CONFIRMED
                        for obj in scene.objects
                    )
                ),
                "age_s": (
                    None
                    if self._latest_scene_receipt_s is None
                    else max(0.0, now - self._latest_scene_receipt_s)
                ),
            },
            "motion": motion,
        }
        self._debug_pub.publish(String(data=json.dumps(payload, separators=(",", ":"))))

    @staticmethod
    def _table_debug_payload(table: Optional[TableBelief]):
        if table is None:
            return None
        return {
            "center": table.center.tolist(),
            "rotation": table.rotation.tolist(),
            "half_extent_u": table.half_extent_u,
            "half_extent_v": table.half_extent_v,
            "confidence": table.confidence,
            "observation_count": table.observation_count,
        }


def main(args=None) -> None:
    rclpy.init(args=args)
    node = WorldExplorer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._owner_pub.publish(String(data="QP"))
        node._integration_pub.publish(Bool(data=True))
        node._head_motion.release()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
