#!/usr/bin/env python3
"""Canonical-scene handover coordinator with an explicit receiver-phase sample.

This is the executable coordinator used by the bimanual handover launch. It
extends :class:`SceneGeometryHandoverTaskCoordinator` with the final runtime
ordering required by the task:

    giver HOLDING
      -> wait while the operator may still move the giver arm
      -> receiver arm selected
      -> wait for the first held-object pose callback after that gate
      -> lock the lateral candidate and publish HandoverSkillActivation

Detected dimensions come directly from the canonical PerceivedScene through
the parent class. The readiness timeout is deliberately longer than the base
legacy default because both the generator and arbitrator build a complete
trajectory distribution before HandoverSkillReady can be published.
"""

from __future__ import annotations

import numpy as np
import rclpy
from scipy.spatial.transform import Rotation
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
        self._held_object_pose_sequence = 0
        self._receiver_phase_pose_sequence = None
        super().__init__()

        self.declare_parameter('preparation_timeout_floor_s', 30.0)
        timeout_floor = max(
            0.0, float(self.get_parameter('preparation_timeout_floor_s').value))
        if self.preparation_timeout_s < timeout_floor:
            self.get_logger().info(
                f"Extending left-skill preparation timeout from "
                f"{self.preparation_timeout_s:.1f}s to {timeout_floor:.1f}s. "
                "The timeout covers both generator rollout construction and "
                "arbitrator object-frame table reconstruction.")
            self.preparation_timeout_s = timeout_floor

        self.get_logger().info(
            "Receiver activation synchronization enabled: after active_arm becomes "
            f"'{self.receiver_arm}', candidate locking waits for the next "
            "held-object pose callback.")

    def _clear_receiver_phase_request(self) -> None:
        self._receiver_phase_request_stamp = None
        self._receiver_phase_pose_sequence = None
        self._post_receiver_selection_pose_seen = False

    def _arm_receiver_phase_request(self) -> None:
        now = self.get_clock().now()
        self._pending_stamp = now
        self._receiver_phase_request_stamp = now
        self._receiver_phase_pose_sequence = self._held_object_pose_sequence
        self._post_receiver_selection_pose_seen = False
        self.get_logger().info(
            f"Receiver arm '{self.receiver_arm}' selected; waiting for the first "
            "held-object pose callback after this selection before locking the "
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
            self._pending_stamp = None
            self._clear_receiver_phase_request()

    def _on_giver_event(self, msg: GraspStateUpdate) -> None:
        # If the receiver was already selected before HOLDING, HOLDING itself is
        # the activation boundary. The next held-object pose callback is required.
        if (msg.grasp_phase == GraspStateUpdate.HOLDING
                and (not self.target_object_id
                     or msg.object_id == self.target_object_id)
                and self._active_arm == self.receiver_arm):
            now = self.get_clock().now()
            self._receiver_phase_request_stamp = now
            self._receiver_phase_pose_sequence = self._held_object_pose_sequence
            self._post_receiver_selection_pose_seen = False

        super()._on_giver_event(msg)

        if msg.grasp_phase in (GraspStateUpdate.RELEASED, GraspStateUpdate.IDLE):
            self._clear_receiver_phase_request()

    def _held_object_pose_callback(self, msg) -> None:
        # Use callback sequence rather than comparing ROS timestamps from
        # potentially different clock domains (Gazebo sim time vs system time).
        self._held_object_pose_sequence += 1
        boundary = self._receiver_phase_pose_sequence
        if (self._active_arm == self.receiver_arm
                and boundary is not None
                and self._held_object_pose_sequence > boundary):
            self._post_receiver_selection_pose_seen = True

        super()._held_object_pose_callback(msg)

    def _select_lateral_candidate(
        self, object_position, object_orientation, ee_position
    ):
        candidate = super()._select_lateral_candidate(
            object_position, object_orientation, ee_position)
        if candidate is None:
            return None

        object_id = self._pending_object_id or self._held_object_id
        geometry = self._detected_geometry_by_object.get(object_id)
        dimensions = list(geometry[1]) if geometry is not None else []
        R_object = Rotation.from_quat(object_orientation)
        world_pregrasp = (
            np.asarray(object_position, dtype=float)
            + R_object.apply(candidate['relative_position']))
        self.get_logger().info(
            f"Locked left lateral pregrasp for '{object_id}': "
            f"object_center={np.round(object_position, 4).tolist()}, "
            f"detected_full_dimensions={np.round(dimensions, 4).tolist()}, "
            f"candidate_id={candidate['candidate_id']}, "
            f"object_to_pregrasp={np.round(candidate['relative_position'], 4).tolist()}, "
            f"world_pregrasp_goal={np.round(world_pregrasp, 4).tolist()}. "
            "The ProDMP goal is this pregrasp pose, not the object center.")
        return candidate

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
