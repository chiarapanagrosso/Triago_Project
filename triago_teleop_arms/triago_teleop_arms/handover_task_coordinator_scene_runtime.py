#!/usr/bin/env python3
"""Canonical-scene handover coordinator with the learned receiver convention.

This is the executable coordinator used by the bimanual handover launch. It
extends :class:`SceneGeometryHandoverTaskCoordinator` with the final runtime
ordering required by the task:

    giver HOLDING
      -> wait while the operator may still move the giver arm
      -> receiver arm selected
      -> wait for the first held-object pose callback after that gate
      -> lock the demonstrated lateral pregrasp and publish activation

The left ProDMP demonstrations terminate at a specific task-space convention:
at activation time the pregrasp is displaced by ``[0, +0.18, 0]`` in
``base_footprint`` from the detected object center (the left side of the
object). This is a learned-skill contract, not a free nearest-face grasp
selection. The activation-time base-frame offset is converted once to an
object-relative transform; Option A then carries that immutable transform with
the live held-object pose during arbitration.

Detected dimensions come directly from the canonical PerceivedScene. They are
used to validate the target as a box and to obtain the lateral gripper
orientation compatible with the demonstrated side; they do not alter the
learned terminal position or project it to the receiver's current height.
"""

from __future__ import annotations

import numpy as np
import rclpy
from scipy.spatial.transform import Rotation
from std_msgs.msg import String
from triago_cbf_msgs.msg import GraspStateUpdate
from triago_perception_msgs.msg import PerceivedObject

from triago_teleop_arms.handover_task_coordinator_sdf_geometry import (
    SceneGeometryHandoverTaskCoordinator,
)


class OperatorSynchronizedSceneHandoverTaskCoordinator(
        SceneGeometryHandoverTaskCoordinator):
    """Activate the receiver skill from a post-selection object sample."""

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

        # Demonstration terminal convention. This vector is intentionally in
        # base_footprint at activation time. Do not reinterpret it as an object-
        # frame vector: the demonstrated object was nominally aligned with base,
        # but the runtime detected object may be slightly rotated.
        self.declare_parameter(
            'learned_pregrasp_offset_base_m', [0.0, 0.18, 0.0])
        self.declare_parameter(
            'learned_pregrasp_face_alignment_min', 0.70)
        learned_offset = np.asarray(
            self.get_parameter('learned_pregrasp_offset_base_m').value,
            dtype=float)
        if (learned_offset.shape != (3,)
                or not np.all(np.isfinite(learned_offset))
                or float(np.linalg.norm(learned_offset)) < 1e-6):
            self.get_logger().error(
                "Invalid learned_pregrasp_offset_base_m; using the demonstrated "
                "fallback [0.0, 0.18, 0.0].")
            learned_offset = np.array([0.0, 0.18, 0.0], dtype=float)
        self.learned_pregrasp_offset_base = learned_offset
        self.learned_pregrasp_direction_base = (
            learned_offset / np.linalg.norm(learned_offset))
        self.learned_pregrasp_face_alignment_min = float(np.clip(
            self.get_parameter('learned_pregrasp_face_alignment_min').value,
            -1.0, 1.0))

        self.get_logger().info(
            "Receiver activation synchronization enabled: after active_arm becomes "
            f"'{self.receiver_arm}', candidate locking waits for the next "
            "held-object pose callback. Learned left-handover terminal convention: "
            f"pregrasp = object_center + "
            f"{np.round(self.learned_pregrasp_offset_base, 4).tolist()} in "
            "base_footprint at activation time.")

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

    @staticmethod
    def _orientation_distance(reference_quat, candidate_quat) -> float:
        """Quaternion geodesic distance, or infinity for invalid input."""
        if reference_quat is None:
            return float('inf')
        reference = np.asarray(reference_quat, dtype=float)
        candidate = np.asarray(candidate_quat, dtype=float)
        if (reference.shape != (4,) or candidate.shape != (4,)
                or np.linalg.norm(reference) < 1e-6
                or np.linalg.norm(candidate) < 1e-6):
            return float('inf')
        return float((
            Rotation.from_quat(reference).inv()
            * Rotation.from_quat(candidate)).magnitude())

    def _select_lateral_candidate(
        self, object_position, object_orientation, ee_position
    ):
        """Lock the demonstrated +Y-base pregrasp, not the nearest box face.

        The solver remains the source of the lateral gripper orientations. Its
        position output is deliberately not used because it includes a current-
        EE height projection and allows nearest-face switching, neither of which
        belongs to the demonstrated ProDMP terminal condition.
        """
        object_id = self._pending_object_id or self._held_object_id
        geometry = self._detected_geometry_by_object.get(object_id)
        if geometry is None:
            self.get_logger().error(
                f"Cannot select a learned handover pregrasp for '{object_id}': "
                "no valid detected dimensions were received from the canonical scene.")
            return None

        shape_type, dimensions = geometry
        if shape_type != PerceivedObject.SHAPE_BOX:
            self.get_logger().error(
                f"Cannot activate the learned left handover skill for '{object_id}': "
                f"detected shape={self._shape_name(shape_type)}; the demonstrated "
                "terminal convention is defined for a box.")
            return None
        if object_orientation is None:
            return None

        # Canonical dimensions are full extents. They are used by the solver only
        # to construct compatible lateral orientations; no dimension-dependent
        # displacement is added to the learned terminal position.
        x_size, y_size, z_size = dimensions
        self._box_dimensions = {
            'x': float(x_size),
            'y': float(y_size),
            'z': float(z_size),
        }

        object_position = np.asarray(object_position, dtype=float)
        object_orientation = np.asarray(object_orientation, dtype=float)
        candidates = self._solver.solve(
            object_position,
            object_orientation,
            self._box_dimensions,
            ee_position=None,
        )[:self._lateral_candidate_count]
        if not candidates:
            return None

        # Pick the box face whose outward pregrasp direction best matches the
        # demonstrated +Y base-footprint side. The two candidates for that face
        # differ only by gripper Z sign; use the current receiver orientation to
        # break that tie, preserving the demonstrated wrist branch when possible.
        alignments: list[float] = []
        for solver_pregrasp, _solver_orientation, solver_grasp in candidates:
            outward = np.asarray(solver_pregrasp) - np.asarray(solver_grasp)
            norm = float(np.linalg.norm(outward))
            if norm < 1e-9:
                alignments.append(-1.0)
            else:
                alignments.append(float(np.dot(
                    outward / norm, self.learned_pregrasp_direction_base)))

        best_alignment = max(alignments)
        if best_alignment < self.learned_pregrasp_face_alignment_min:
            self.get_logger().error(
                f"No lateral face of '{object_id}' aligns with the demonstrated "
                f"base-frame pregrasp direction. Best dot product={best_alignment:.3f}, "
                f"required>={self.learned_pregrasp_face_alignment_min:.3f}.")
            return None

        alignment_eps = 1e-6
        aligned_indices = [
            index for index, alignment in enumerate(alignments)
            if alignment >= best_alignment - alignment_eps
        ]
        selected_index = min(
            aligned_indices,
            key=lambda index: (
                self._orientation_distance(
                    self._receiver_ee_orientation, candidates[index][1]),
                index,
            ),
        )
        _solver_pregrasp, selected_orientation_base, _solver_grasp = (
            candidates[selected_index])

        # Exact demonstrated terminal position in base_footprint at activation.
        world_pregrasp = (
            object_position + self.learned_pregrasp_offset_base)
        R_object = Rotation.from_quat(object_orientation)
        relative_position = R_object.inv().apply(
            world_pregrasp - object_position)
        relative_orientation = (
            R_object.inv()
            * Rotation.from_quat(selected_orientation_base)).as_quat()

        self._candidate_counter += 1
        candidate = {
            'candidate_id': self._candidate_counter,
            'relative_position': relative_position,
            'relative_orientation': relative_orientation,
        }

        self.get_logger().info(
            f"Locked DEMONSTRATED left lateral pregrasp for '{object_id}': "
            f"object_center={np.round(object_position, 4).tolist()}, "
            f"detected_full_dimensions={np.round(dimensions, 4).tolist()}, "
            f"learned_offset_base={np.round(self.learned_pregrasp_offset_base, 4).tolist()}, "
            f"world_pregrasp_goal={np.round(world_pregrasp, 4).tolist()}, "
            f"selected_lateral_solver_index={selected_index}, "
            f"face_alignment={best_alignment:.4f}, "
            f"candidate_id={candidate['candidate_id']}, "
            f"object_to_pregrasp={np.round(relative_position, 4).tolist()}.")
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
