#!/usr/bin/env python3
"""Geometry-consistent handover task coordinator.

This focused extension removes the handover coordinator's independent object
size assumption.  ``GraspModuleManager`` is the simulation geometry owner: it
builds its registry from the active world SDF and publishes the resulting
primitive type/half-extents in every ``GraspStateUpdate``.  The CBF already
consumes that contract; this coordinator now consumes it as well when locking
the left-arm handover pregrasp candidate.

The learned left-handover candidate selector currently reuses
``DiscreteBoxGraspSolver``.  Therefore non-box objects are rejected explicitly
instead of being silently approximated with fixed box dimensions.  A future
cylinder handover skill should receive an authoritative selected candidate from
the grasp manager rather than inventing a second cylinder strategy here.
"""

from __future__ import annotations

import rclpy
from triago_cbf_msgs.msg import GraspStateUpdate

from triago_teleop_arms.handover_geometry import PrimitiveGeometry, SHAPE_BOX
from triago_teleop_arms.handover_task_coordinator import HandoverTaskCoordinator


class SdfGeometryHandoverTaskCoordinator(HandoverTaskCoordinator):
    """Use SDF-derived ``GraspStateUpdate`` geometry for candidate locking."""

    def __init__(self) -> None:
        # Must exist before the base class creates subscriptions.  The node is
        # not spun until construction completes, but initializing first also
        # keeps the callback safe under custom executors.
        self._geometry_by_object: dict[str, PrimitiveGeometry] = {}
        super().__init__()
        self.get_logger().info(
            "Handover geometry source: GraspStateUpdate (SDF-derived by "
            "GraspModuleManager). The legacy object_half_extents_m value is "
            "ignored when selecting the left handover candidate.")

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
        # Cache before delegating: the base HOLDING handler immediately calls
        # _try_activate_left_skill(), which in turn calls our candidate selector.
        if msg.grasp_phase in (
                GraspStateUpdate.APPROACHING,
                GraspStateUpdate.ATTACHED,
                GraspStateUpdate.HOLDING):
            self._cache_giver_geometry(msg)

        super()._on_giver_event(msg)

        if msg.grasp_phase in (GraspStateUpdate.RELEASED, GraspStateUpdate.IDLE):
            if msg.object_id:
                self._geometry_by_object.pop(msg.object_id, None)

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
                "no valid SDF-derived geometry was received from the grasp module.")
            return None

        if geometry.shape_type != SHAPE_BOX:
            self.get_logger().error(
                f"Cannot activate the learned left handover skill for "
                f"'{object_id}': shape_type={geometry.shape_type} is not a box. "
                "The current candidate selector is DiscreteBoxGraspSolver; "
                "refusing to approximate a cylinder/sphere with box dimensions.")
            return None

        # Reuse the base coordinator's candidate scoring and locking exactly;
        # only replace its legacy configured dimensions with the authoritative
        # SDF-derived values carried by GraspStateUpdate.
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
