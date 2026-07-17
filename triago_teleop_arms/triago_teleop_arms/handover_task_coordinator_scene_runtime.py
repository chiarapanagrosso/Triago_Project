#!/usr/bin/env python3
"""Canonical-scene handover coordinator with an explicit receiver-phase sample.

This is the executable coordinator used by the bimanual handover launch.  It
extends :class:`SceneGeometryHandoverTaskCoordinator` with the final runtime
ordering required by the task:

    giver HOLDING
      -> wait while the operator may still move the giver arm
      -> receiver arm selected
      -> wait for the first held-object pose sample observed after that gate
      -> lock the lateral candidate and publish HandoverSkillActivation

Requiring a post-gate pose sample makes the activation boundary deterministic:
the candidate cannot be built from a pose cached before the operator selected
the receiver arm.  Detected dimensions still come directly from the canonical
PerceivedScene through the parent class.
"""

from __future__ import annotations

import rclpy
from rclpy.time import Time
from std_msgs.msg import String
from triago_cbf_msgs.msg import GraspStateUpdate

from triago_teleop_arms.handover_task_coordinator_sdf_geometry import (
    SceneGeometryHandoverTaskCoordinator,
)


class OperatorSynchronizedSceneHandoverTaskCoordinator(
        SceneGeometryHandoverTaskCoordinator):
    """Activate the receiver skill only from a post-selection object sample."""

    def __init__(self) -> None:
        self._receiver_phase_request_stamp = None
        self._post_receiver_selection_pose_seen = False
        super().__init__()
        self.get_logger().info(
            "Receiver activation synchronization enabled: after active_arm becomes "
            f"'{self.receiver_arm}', candidate locking waits for the next fresh "
            "held-object pose sample.")

    def _clear_receiver_phase_request(self) -> None:
        self._receiver_phase_request_stamp = None
        self._post_receiver_selection_pose_seen = False

    def _arm_receiver_phase_request(self) -> None:
        now = self.get_clock().now()
        self._pending_stamp = now
        self._receiver_phase_request_stamp = now
        self._post_receiver_selection_pose_seen = False
        self.get_logger().info(
            f"Receiver arm '{self.receiver_arm}' selected; waiting for the first "
            "held-object pose sample after this selection before locking the "
            "handover candidate.")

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
            self._arm_receiver_phase_request()
        else:
            # Do not consume the activation timeout while the operator is still
            # positioning the giver arm, and invalidate any pre-switch pose gate.
            self._pending_stamp = None
            self._clear_receiver_phase_request()

    def _on_giver_event(self, msg: GraspStateUpdate) -> None:
        # If the receiver arm was already selected before HOLDING arrived, the
        # HOLDING transition itself becomes the receiver-phase request boundary.
        # Set the boundary before delegating because the parent HOLDING handler
        # immediately calls _try_activate_left_skill().
        if (msg.grasp_phase == GraspStateUpdate.HOLDING
                and (not self.target_object_id
                     or msg.object_id == self.target_object_id)
                and self._active_arm == self.receiver_arm):
            self._receiver_phase_request_stamp = self.get_clock().now()
            self._post_receiver_selection_pose_seen = False

        super()._on_giver_event(msg)

        if msg.grasp_phase in (GraspStateUpdate.RELEASED, GraspStateUpdate.IDLE):
            self._clear_receiver_phase_request()

    def _held_object_pose_callback(self, msg) -> None:
        # Validate the message's own timestamp before delegating.  Using callback
        # receipt time alone could accept a queued pre-switch sample delivered
        # just after the arm switch.  The held-object tracker stamps every pose;
        # a zero stamp is tolerated only as a compatibility fallback.
        now = self.get_clock().now()
        sample_stamp = Time.from_msg(msg.header.stamp)
        if sample_stamp.nanoseconds <= 0:
            sample_stamp = now

        request_stamp = self._receiver_phase_request_stamp
        if (self._active_arm == self.receiver_arm
                and request_stamp is not None
                and sample_stamp.nanoseconds >= request_stamp.nanoseconds):
            self._post_receiver_selection_pose_seen = True

        super()._held_object_pose_callback(msg)

    def _try_activate_left_skill(self) -> None:
        if self._pending_object_id is None or self._left_skill_active:
            return
        if self._active_arm != self.receiver_arm:
            return
        if self._receiver_phase_request_stamp is None:
            return
        if not self._post_receiver_selection_pose_seen:
            return

        was_active = self._left_skill_active
        super()._try_activate_left_skill()
        if not was_active and self._left_skill_active:
            # Candidate and activation are now immutable for this skill instance.
            self._clear_receiver_phase_request()

    def _abort(self, reason: str) -> None:
        self._clear_receiver_phase_request()
        super()._abort(reason)

    def _reset_to_idle(self) -> None:
        self._clear_receiver_phase_request()
        super()._reset_to_idle()

    def _deactivate_left_skill(self, reason: str) -> None:
        self._clear_receiver_phase_request()
        super()._deactivate_left_skill(reason)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = OperatorSynchronizedSceneHandoverTaskCoordinator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
