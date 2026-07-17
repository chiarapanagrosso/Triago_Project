#!/usr/bin/env python3
"""Geometry-consistent, operator-gated handover task coordinator.

This extension keeps the authoritative grasp geometry carried by
``GraspStateUpdate`` and adds the operator-intent gate required by the bimanual
handover sequence.  The receiver skill is activated only after the giver is
HOLDING, held-object tracking is current, and the Haption active arm is the
receiver arm.
"""

from __future__ import annotations

import numpy as np
import rclpy
from std_msgs.msg import String
from triago_cbf_msgs.msg import GraspStateUpdate

from triago_teleop_arms.handover_geometry import PrimitiveGeometry, SHAPE_BOX
from triago_teleop_arms.handover_task_coordinator import HandoverTaskCoordinator


class SdfGeometryHandoverTaskCoordinator(HandoverTaskCoordinator):
    """Use authoritative geometry and wait for receiver-arm operator intent."""

    def __init__(self) -> None:
        # Initialize callback-visible state before the base class creates its
        # subscriptions.  The node is normally not spun until construction ends,
        # but this also keeps custom executors safe.
        self._geometry_by_object: dict[str, PrimitiveGeometry] = {}
        self._active_arm: str | None = None
        self._held_object_pose_stamp = None
        super().__init__()

        self.declare_parameter('active_arm_topic', 'virtuose/active_arm')
        self.declare_parameter('held_object_pose_timeout_s', 0.25)
        self.active_arm_topic = str(self.get_parameter('active_arm_topic').value)
        self.held_object_pose_timeout_s = max(
            0.0, float(self.get_parameter('held_object_pose_timeout_s').value))
        self.sub_active_arm = self.create_subscription(
            String, self.active_arm_topic, self._active_arm_callback, 10)

        self.get_logger().info(
            "Handover geometry source: GraspStateUpdate (canonical scene geometry). "
            "Left-skill activation additionally requires active_arm == receiver_arm "
            f"on '{self.active_arm_topic}'. The legacy object_half_extents_m value "
            "is ignored when selecting the left handover candidate.")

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
            # The tracker-readiness timeout starts when the operator actually
            # requests the receiver phase, not while they are still positioning
            # the giver arm after the lift.
            self._pending_stamp = self.get_clock().now()
            self._try_activate_left_skill()
        else:
            self._pending_stamp = None

    def _held_object_pose_callback(self, msg) -> None:
        # Stamp first because the base callback may immediately call our
        # _try_activate_left_skill override.
        self._held_object_pose_stamp = self.get_clock().now()
        super()._held_object_pose_callback(msg)

    def _cache_giver_geometry(self, msg: GraspStateUpdate) -> None:
        if not msg.object_id:
            return
        try:
            geometry = PrimitiveGeometry.from_values(
                msg.shape_type, msg.shape_dimensions)
        except (TypeError, ValueError) as error:
            self._geometry_by_object.pop(msg.object_id, None)
            self.get_logger().error(
                f"Rejecting invalid geometry for '{msg.object_id}' from "
                f"GraspStateUpdate: {error}.")
            return

        previous = self._geometry_by_object.get(msg.object_id)
        self._geometry_by_object[msg.object_id] = geometry
        if previous != geometry:
            self.get_logger().info(
                f"Cached authoritative geometry for '{msg.object_id}': "
                f"shape_type={geometry.shape_type}, "
                f"half_dimensions={list(geometry.dimensions)}.")

    def _on_giver_event(self, msg: GraspStateUpdate) -> None:
        if msg.grasp_phase in (
                GraspStateUpdate.APPROACHING,
                GraspStateUpdate.ATTACHED,
                GraspStateUpdate.HOLDING):
            self._cache_giver_geometry(msg)

        if msg.grasp_phase == GraspStateUpdate.ATTACHED:
            # ATTACHED is republished continuously to carry the live object pose.
            # Log only the state transition, while preserving every message for
            # the held-object tracker and CBF consumers.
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
                f"Left handover ARMED; waiting for active_arm='{self.receiver_arm}' "
                "and a fresh held-object pose before activation.")
            self._try_activate_left_skill()
            return

        super()._on_giver_event(msg)

        if msg.grasp_phase in (GraspStateUpdate.RELEASED, GraspStateUpdate.IDLE):
            if msg.object_id:
                self._geometry_by_object.pop(msg.object_id, None)

    def _try_activate_left_skill(self) -> None:
        if self._pending_object_id is None or self._left_skill_active:
            return

        # HOLDING is necessary but not sufficient.  The activation pose and
        # candidate must be sampled when the operator has actually switched to
        # the receiver arm, after any final giver-arm repositioning.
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

        super()._try_activate_left_skill()

    def _select_lateral_candidate(
        self,
        object_position,
        object_orientation,
        ee_position,
    ):
        object_id = self._pending_object_id or self._held_object_id
        geometry = self._geometry_by_object.get(object_id)
        if geometry is None:
            self.get_logger().error(
                f"Cannot select a left handover candidate for '{object_id}': "
                "no valid canonical geometry was received from the grasp module.")
            return None

        if geometry.shape_type != SHAPE_BOX:
            self.get_logger().error(
                f"Cannot activate the learned left handover skill for "
                f"'{object_id}': shape_type={geometry.shape_type} is not a box. "
                "The current candidate selector is DiscreteBoxGraspSolver; "
                "refusing to approximate a cylinder/sphere with box dimensions.")
            return None

        self._box_dimensions = geometry.full_box_dimensions()
        return super()._select_lateral_candidate(
            object_position, object_orientation, ee_position)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SdfGeometryHandoverTaskCoordinator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
