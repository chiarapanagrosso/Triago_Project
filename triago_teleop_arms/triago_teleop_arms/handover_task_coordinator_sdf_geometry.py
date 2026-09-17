#!/usr/bin/env python3
"""Canonical-scene-backed, operator-gated handover task coordinator.

The base coordinator owns the handover lifecycle and candidate scoring.  This
extension adds two runtime gates:

* the receiver skill is activated only after the operator's active arm is the
  receiver arm and the held-object pose is fresh;
* candidate geometry is read directly from the canonical ``PerceivedScene``
  contract.  ``PerceivedObject.dimensions`` are detector-produced FULL extents
  and are passed unchanged to ``DiscreteBoxGraspSolver``.

``GraspStateUpdate`` remains a lifecycle signal only.  Its geometry fields are
not consulted here, so Gazebo ground truth and RGB-D perception use exactly the
same coordinator input contract.
"""

from __future__ import annotations

import math

import numpy as np
import rclpy
from rclpy.qos import (
    DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy)
from std_msgs.msg import String
from triago_cbf_msgs.msg import GraspStateUpdate
from triago_perception_msgs.msg import PerceivedObject, PerceivedScene

from triago_teleop_arms.handover_task_coordinator import HandoverTaskCoordinator


class SceneGeometryHandoverTaskCoordinator(HandoverTaskCoordinator):
    """Use detected canonical-scene geometry and receiver-arm operator intent."""

    def __init__(self) -> None:
        # Initialize callback-visible state before the base class creates its
        # subscriptions. The node normally is not spun until construction ends,
        # but this also keeps custom executors safe.
        self._detected_geometry_by_object: dict[
            str, tuple[int, tuple[float, ...]]
        ] = {}
        self._active_arm: str | None = None
        self._held_object_pose_stamp = None
        self._scene_stale = True
        self._snapshot_received = False
        super().__init__()

        self.declare_parameter('active_arm_topic', '/teleop/active_arm')
        self.declare_parameter('held_object_pose_timeout_s', 0.25)
        self.declare_parameter('scene_topic', '/perception/tracked_scene')
        self.declare_parameter('snapshot_topic', '/perception/world_snapshot')
        self.declare_parameter('scene_reference_frame', 'base_footprint')
        self.declare_parameter('scene_min_object_confidence', 0.0)
        self.declare_parameter('scene_min_shape_confidence', 0.0)
        self.declare_parameter('scene_accept_occluded', True)

        self.active_arm_topic = str(self.get_parameter('active_arm_topic').value)
        self.held_object_pose_timeout_s = max(
            0.0, float(self.get_parameter('held_object_pose_timeout_s').value))
        self.scene_topic = str(self.get_parameter('scene_topic').value)
        self.snapshot_topic = str(self.get_parameter('snapshot_topic').value)
        self.scene_reference_frame = str(
            self.get_parameter('scene_reference_frame').value)
        self.scene_min_object_confidence = max(
            0.0, float(self.get_parameter('scene_min_object_confidence').value))
        self.scene_min_shape_confidence = max(
            0.0, float(self.get_parameter('scene_min_shape_confidence').value))
        self.scene_accept_occluded = bool(
            self.get_parameter('scene_accept_occluded').value)

        active_arm_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.sub_active_arm = self.create_subscription(
            String, self.active_arm_topic, self._active_arm_callback,
            active_arm_qos)

        # BEST_EFFORT accepts both the continuous RGB-D best-effort stream and
        # the reliable Gazebo-ground-truth implementation of the same contract.
        scene_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.sub_scene = self.create_subscription(
            PerceivedScene, self.scene_topic, self._live_scene_callback,
            scene_qos)
        snapshot_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.sub_snapshot = self.create_subscription(
            PerceivedScene, self.snapshot_topic, self._snapshot_callback,
            snapshot_qos)

        self.get_logger().info(
            "Handover geometry source: detected PerceivedObject.dimensions from "
            f"canonical live scene '{self.scene_topic}' and frozen snapshot "
            f"'{self.snapshot_topic}'. Left-skill activation also "
            f"requires active_arm == receiver_arm on '{self.active_arm_topic}'. "
            "GraspStateUpdate geometry and legacy object_half_extents_m are ignored.")

    # ------------------------------------------------------------------
    # Operator-intent and held-object gates.
    # ------------------------------------------------------------------
    def _active_arm_callback(self, msg: String) -> None:
        active_arm = str(msg.data).strip().lower()
        if active_arm not in ('left', 'right'):
            self.get_logger().warn(
                f"Ignoring invalid active arm '{msg.data}'; expected 'left' or 'right'.")
            return

        previous = self._active_arm
        self._active_arm = active_arm
        if previous != active_arm:
            self.get_logger().info(
                f"Operator active arm changed: '{previous or '<unknown>'}' -> "
                f"'{active_arm}'.")

        if self.state != self.LEFT_HANDOVER_ARMED or self._pending_object_id is None:
            return

        if active_arm == self.receiver_arm:
            # Start the readiness timeout only when the operator requests the
            # receiver phase, not while positioning the giver after the lift.
            self._pending_stamp = self.get_clock().now()
            self._try_activate_left_skill()
        else:
            self._pending_stamp = None

    def _held_object_pose_callback(self, msg) -> None:
        # Stamp first because the base callback may immediately call our
        # _try_activate_left_skill override.
        self._held_object_pose_stamp = self.get_clock().now()
        super()._held_object_pose_callback(msg)

    # ------------------------------------------------------------------
    # Canonical detected-scene geometry.
    # ------------------------------------------------------------------
    def _live_scene_callback(self, scene: PerceivedScene) -> None:
        if self._snapshot_received:
            return
        self._scene_callback(scene)

    def _snapshot_callback(self, scene: PerceivedScene) -> None:
        if scene.stale:
            return
        if (scene.header.frame_id
                and scene.header.frame_id != self.scene_reference_frame):
            self._scene_callback(scene)
            return
        self._scene_callback(scene)
        self._snapshot_received = True

    @staticmethod
    def _validated_detected_geometry(
        obj: PerceivedObject,
    ) -> tuple[int, tuple[float, ...]] | None:
        """Return validated detector dimensions in their canonical convention.

        PerceivedObject uses full dimensions:
          BOX      -> [x, y, z]
          CYLINDER -> [diameter, height]
          SPHERE   -> [diameter]
        """
        values = tuple(float(value) for value in obj.dimensions)
        shape_type = int(obj.shape_type)

        if shape_type == PerceivedObject.SHAPE_BOX:
            required = values[:3]
            if len(required) != 3:
                return None
        elif shape_type == PerceivedObject.SHAPE_CYLINDER:
            required = values[:2]
            if len(required) != 2:
                return None
        elif shape_type == PerceivedObject.SHAPE_SPHERE:
            required = values[:1]
            if len(required) != 1:
                return None
        else:
            return None

        if not all(math.isfinite(value) and value > 0.0 for value in required):
            return None
        return shape_type, required

    @staticmethod
    def _shape_name(shape_type: int) -> str:
        return {
            PerceivedObject.SHAPE_BOX: 'box',
            PerceivedObject.SHAPE_CYLINDER: 'cylinder',
            PerceivedObject.SHAPE_SPHERE: 'sphere',
        }.get(int(shape_type), 'unknown')

    def _scene_callback(self, scene: PerceivedScene) -> None:
        if (scene.header.frame_id
                and scene.header.frame_id != self.scene_reference_frame):
            self.get_logger().error(
                f"Ignoring PerceivedScene in frame '{scene.header.frame_id}'; "
                f"handover coordinator requires '{self.scene_reference_frame}'.")
            return

        if scene.stale:
            if not self._scene_stale:
                self.get_logger().warn(
                    'Canonical PerceivedScene became stale; retaining the last '
                    'valid detected dimensions for already observed tracks.')
            self._scene_stale = True
            return
        self._scene_stale = False

        updated_ids: set[str] = set()
        for obj in scene.objects:
            if obj.role != PerceivedObject.ROLE_GRASPABLE:
                continue
            if obj.lifecycle_state in (
                    PerceivedObject.STATE_TENTATIVE,
                    PerceivedObject.STATE_STALE):
                continue
            if (obj.lifecycle_state == PerceivedObject.STATE_OCCLUDED
                    and not self.scene_accept_occluded):
                continue
            if float(obj.confidence) < self.scene_min_object_confidence:
                continue
            if float(obj.shape_confidence) < self.scene_min_shape_confidence:
                continue

            geometry = self._validated_detected_geometry(obj)
            if geometry is None:
                continue

            previous = self._detected_geometry_by_object.get(obj.object_id)
            self._detected_geometry_by_object[obj.object_id] = geometry
            updated_ids.add(obj.object_id)

            changed = previous is None or previous[0] != geometry[0]
            if previous is not None and not changed:
                changed = not np.allclose(
                    np.asarray(previous[1]), np.asarray(geometry[1]),
                    rtol=0.0, atol=1e-4)
            if changed:
                self.get_logger().info(
                    f"Detected geometry for '{obj.object_id}' from canonical scene "
                    f"source='{scene.source}': shape={self._shape_name(geometry[0])}, "
                    f"full_dimensions={list(geometry[1])}.")

        # Dimensions are physical track properties, so retain the latest valid
        # observation when an attached object becomes occluded. If the scene
        # sample supplied a previously missing pending object, retry activation.
        if (self._pending_object_id in updated_ids
                and self._active_arm == self.receiver_arm):
            self._try_activate_left_skill()

    # ------------------------------------------------------------------
    # Grasp lifecycle. Geometry is deliberately not read from these messages.
    # ------------------------------------------------------------------
    def _on_giver_event(self, msg: GraspStateUpdate) -> None:
        if msg.grasp_phase == GraspStateUpdate.ATTACHED:
            # ATTACHED is republished continuously to carry the live object pose.
            # Log only the transition while preserving every message for tracker
            # and collision consumers.
            if self.state in (
                    self.RIGHT_GRASP_TRANSACTION,
                    self.RIGHT_PICK_ASSISTED):
                self.state = self.WAIT_RIGHT_LIFT_COMPLETE
                self.get_logger().info(
                    f"{self.giver_arm} ATTACHED to '{msg.object_id}' "
                    "(LIFT in progress; left skill NOT activated yet).")
            return

        if msg.grasp_phase == GraspStateUpdate.HOLDING:
            if self.target_object_id and msg.object_id != self.target_object_id:
                return
            self.state = self.LEFT_HANDOVER_ARMED
            self._pending_object_id = msg.object_id
            self._pending_stamp = (
                self.get_clock().now()
                if self._active_arm == self.receiver_arm else None)
            self._publish_assistance_arm('none')
            self.get_logger().info(
                f"{self.giver_arm} HOLDING '{msg.object_id}' (LIFT complete). "
                f"Left handover ARMED; waiting for active_arm='{self.receiver_arm}', "
                "a fresh held-object pose, and detected canonical-scene dimensions.")
            self._try_activate_left_skill()
            return

        super()._on_giver_event(msg)

    def _try_activate_left_skill(self) -> None:
        if self._pending_object_id is None or self._left_skill_active:
            return

        # HOLDING is necessary but not sufficient. Candidate selection must be
        # sampled only after the operator switches to the receiver arm.
        if self._active_arm != self.receiver_arm:
            return

        if self._pending_stamp is None:
            self._pending_stamp = self.get_clock().now()

        if self._held_object_pose_stamp is None:
            return
        pose_age = (
            self.get_clock().now() - self._held_object_pose_stamp
        ).nanoseconds * 1e-9
        if pose_age > self.held_object_pose_timeout_s:
            return

        if self._pending_object_id not in self._detected_geometry_by_object:
            elapsed = (
                self.get_clock().now() - self._pending_stamp
            ).nanoseconds * 1e-9
            if elapsed > self.activation_pending_timeout_s:
                object_id = self._pending_object_id
                self.get_logger().warn(
                    f"No valid detected dimensions for '{object_id}' arrived on "
                    f"'{self.scene_topic}' within "
                    f"{self.activation_pending_timeout_s:.1f}s of selecting the "
                    "receiver arm; abandoning this activation attempt.")
                self._pending_object_id = None
                self._pending_stamp = None
                if self.state == self.LEFT_HANDOVER_ARMED:
                    self._reset_to_idle()
            return

        super()._try_activate_left_skill()

    def _select_lateral_candidate(
        self,
        object_position,
        object_orientation,
        ee_position,
    ):
        object_id = self._pending_object_id or self._held_object_id
        geometry = self._detected_geometry_by_object.get(object_id)
        if geometry is None:
            # Normally gated before the base candidate-selection call. Keep this
            # defensive check for direct/unit-test invocation.
            self.get_logger().error(
                f"Cannot select a left handover candidate for '{object_id}': "
                "no valid detected dimensions were received from the canonical scene.")
            return None

        shape_type, dimensions = geometry
        if shape_type != PerceivedObject.SHAPE_BOX:
            self.get_logger().error(
                f"Cannot activate the learned left handover skill for "
                f"'{object_id}': detected shape={self._shape_name(shape_type)}. "
                "The current candidate selector is DiscreteBoxGraspSolver; "
                "refusing to approximate a non-box object.")
            return None

        # PerceivedObject.dimensions are already FULL box extents. Do not double
        # them and do not read GraspStateUpdate.shape_dimensions.
        x_size, y_size, z_size = dimensions
        self._box_dimensions = {
            'x': float(x_size),
            'y': float(y_size),
            'z': float(z_size),
        }
        return super()._select_lateral_candidate(
            object_position, object_orientation, ee_position)


# Backward-compatible import name; the executable now uses canonical scene
# geometry despite the historical module filename.
SdfGeometryHandoverTaskCoordinator = SceneGeometryHandoverTaskCoordinator


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SceneGeometryHandoverTaskCoordinator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
