#!/usr/bin/env python3
"""Select the receiver pregrasp from the learned terminal EE orientation.

The previous coordinator selected a lateral box face from the current receiver
position, then temporarily used a hard-coded base-frame offset to reproduce one
specific demonstration.  This implementation removes both assumptions.

The shared-autonomy arbitrator loads the left ProDMP model before activation and
publishes its nominal terminal EE quaternion on a transient-local topic.  At
activation time this coordinator:

1. obtains all lateral box pregrasp candidates from ``DiscreteBoxGraspSolver``;
2. scores each candidate by quaternion distance to the learned terminal EE
   orientation;
3. locks the best candidate as an object-relative transform;
4. publishes the normal ``HandoverSkillActivation`` contract.

The current receiver pose is not part of candidate scoring.  Detected dimensions
remain the geometry source, and the selected solver pregrasp supplies both the
position and orientation, including the demonstrated lateral face.
"""

from __future__ import annotations

from geometry_msgs.msg import QuaternionStamped
import numpy as np
import rclpy
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile
from scipy.spatial.transform import Rotation
from triago_perception_msgs.msg import PerceivedObject

from triago_teleop_arms.handover_grasp_band import (
    clamp_to_range,
    cylinder_receiver_candidates,
    giver_axial_coordinate,
    receiver_axial_range,
)
from triago_teleop_arms.handover_task_coordinator_scene_runtime import (
    OperatorSynchronizedSceneHandoverTaskCoordinator,
)


class LearnedOrientationHandoverTaskCoordinator(
        OperatorSynchronizedSceneHandoverTaskCoordinator):
    """Choose the lateral candidate matching the learned terminal quaternion."""

    def __init__(self) -> None:
        self._learned_terminal_orientation = None
        super().__init__()

        self.declare_parameter(
            'learned_terminal_orientation_topic',
            f'/prodmp/learned_terminal_orientation/{self.receiver_arm}',
        )
        self.declare_parameter('learned_orientation_max_error_rad', 0.80)
        # Cylinder handover: fraction of the cylinder's length kept clear at
        # each end, and the minimum axial gap between the two hands (see
        # handover_grasp_band.py). Both hands never overlap, and the receiver
        # never grasps around mid-height.
        self.declare_parameter('cylinder_end_margin_fraction', 0.20)
        self.declare_parameter('receiver_min_grip_separation_m', 0.05)
        self.declare_parameter('cylinder_mid_guard_m', 0.02)
        self.declare_parameter('receiver_angle_samples', 72)
        self.learned_terminal_orientation_topic = str(
            self.get_parameter('learned_terminal_orientation_topic').value)
        self.cylinder_end_margin_fraction = float(
            self.get_parameter('cylinder_end_margin_fraction').value)
        self.receiver_min_grip_separation_m = float(
            self.get_parameter('receiver_min_grip_separation_m').value)
        self.cylinder_mid_guard_m = float(self.get_parameter('cylinder_mid_guard_m').value)
        self.receiver_angle_samples = max(
            8, int(self.get_parameter('receiver_angle_samples').value))
        self.learned_orientation_max_error_rad = max(
            0.0,
            float(self.get_parameter('learned_orientation_max_error_rad').value),
        )

        terminal_qos = QoSProfile(
            depth=1,
            history=HistoryPolicy.KEEP_LAST,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.sub_learned_terminal_orientation = self.create_subscription(
            QuaternionStamped,
            self.learned_terminal_orientation_topic,
            self._learned_terminal_orientation_callback,
            terminal_qos,
        )
        self.get_logger().info(
            "Learned-orientation grasp selection enabled: lateral candidates are "
            f"scored against '{self.learned_terminal_orientation_topic}', not "
            "against the receiver's current position or orientation.")

    def _learned_terminal_orientation_callback(self, msg: QuaternionStamped) -> None:
        if msg.header.frame_id and msg.header.frame_id != 'base_footprint':
            self.get_logger().error(
                f"Ignoring learned terminal orientation in frame "
                f"'{msg.header.frame_id}'; expected 'base_footprint'.")
            return

        quat = np.array([
            msg.quaternion.x,
            msg.quaternion.y,
            msg.quaternion.z,
            msg.quaternion.w,
        ], dtype=float)
        norm = float(np.linalg.norm(quat))
        if not np.all(np.isfinite(quat)) or norm < 1e-6:
            self.get_logger().error(
                "Ignoring invalid learned terminal EE orientation quaternion.")
            return
        self._learned_terminal_orientation = quat / norm
        self.get_logger().info(
            "Cached learned terminal EE orientation for lateral candidate "
            f"selection: q_xyzw="
            f"{np.round(self._learned_terminal_orientation, 5).tolist()}.")

        if self._pending_object_id is not None:
            self._try_activate_left_skill()

    def _try_activate_left_skill(self) -> None:
        if self._learned_terminal_orientation is None:
            return
        super()._try_activate_left_skill()

    def _select_lateral_candidate(
        self,
        object_position,
        object_orientation,
        ee_position,
    ):
        del ee_position  # Deliberately excluded from learned-skill selection.

        object_id = self._pending_object_id or self._held_object_id
        geometry = self._detected_geometry_by_object.get(object_id)
        if geometry is None:
            self.get_logger().error(
                f"Cannot select a learned handover pregrasp for '{object_id}': "
                "no valid detected dimensions were received from the canonical scene.")
            return None
        if self._learned_terminal_orientation is None:
            return None

        shape_type, dimensions = geometry
        if shape_type == PerceivedObject.SHAPE_CYLINDER:
            return self._select_cylinder_candidate(
                object_id, dimensions, object_position, object_orientation)
        if shape_type != PerceivedObject.SHAPE_BOX:
            self.get_logger().error(
                f"Cannot activate the learned left handover skill for '{object_id}': "
                f"detected shape={self._shape_name(shape_type)}; lateral candidate "
                "selection is defined for boxes and cylinders.")
            return None
        if object_orientation is None:
            return None

        x_size, y_size, z_size = dimensions
        self._box_dimensions = {
            'x': float(x_size),
            'y': float(y_size),
            'z': float(z_size),
        }

        object_position = np.asarray(object_position, dtype=float)
        object_orientation = np.asarray(object_orientation, dtype=float)

        # ee_position=None disables continuous-height projection.  The terminal
        # position is therefore the solver's nominal lateral pregrasp at the box
        # center height, matching a learned terminal pose rather than the current
        # receiver state.
        lateral_candidates = self._solver.solve(
            object_position,
            object_orientation,
            self._box_dimensions,
            ee_position=None,
        )[:self._lateral_candidate_count]
        if not lateral_candidates:
            return None

        orientation_errors = [
            self._orientation_distance(
                self._learned_terminal_orientation,
                candidate_orientation,
            )
            for _pregrasp, candidate_orientation, _grasp in lateral_candidates
        ]
        selected_index = int(np.argmin(orientation_errors))
        selected_error = float(orientation_errors[selected_index])
        if (not np.isfinite(selected_error)
                or selected_error > self.learned_orientation_max_error_rad):
            self.get_logger().error(
                f"No lateral candidate for '{object_id}' is compatible with the "
                "learned terminal EE orientation: best error="
                f"{selected_error:.3f} rad, allowed<="
                f"{self.learned_orientation_max_error_rad:.3f} rad.")
            return None

        pregrasp_base, orientation_base, grasp_base = lateral_candidates[selected_index]
        R_object = Rotation.from_quat(object_orientation)
        relative_position = R_object.inv().apply(
            np.asarray(pregrasp_base) - object_position)
        relative_orientation = (
            R_object.inv() * Rotation.from_quat(orientation_base)).as_quat()

        outward = np.asarray(pregrasp_base) - np.asarray(grasp_base)
        outward_norm = float(np.linalg.norm(outward))
        outward_direction = (
            outward / outward_norm if outward_norm > 1e-9 else np.zeros(3))

        self._candidate_counter += 1
        candidate = {
            'candidate_id': self._candidate_counter,
            'relative_position': relative_position,
            'relative_orientation': relative_orientation,
        }
        self.get_logger().info(
            f"Locked learned-orientation lateral pregrasp for '{object_id}': "
            f"object_center={np.round(object_position, 4).tolist()}, "
            f"detected_full_dimensions={np.round(dimensions, 4).tolist()}, "
            f"candidate_id={candidate['candidate_id']}, "
            f"solver_index={selected_index}, "
            f"orientation_error_rad={selected_error:.4f}, "
            f"outward_direction_base={np.round(outward_direction, 4).tolist()}, "
            f"world_pregrasp_goal={np.round(pregrasp_base, 4).tolist()}, "
            f"object_to_pregrasp={np.round(relative_position, 4).tolist()}.")
        return candidate

    def _select_cylinder_candidate(
        self,
        object_id,
        dimensions,
        object_position,
        object_orientation,
    ):
        """Lock a lateral pregrasp on the part of the cylinder the giver leaves free.

        The axial height comes from the giver/receiver compatibility rule in
        ``handover_grasp_band``; only the yaw around the axis (and the wrist
        Z sign) is then chosen, by closeness to the learned terminal EE
        orientation.
        """
        if object_orientation is None or self._giver_ee_position is None:
            self.get_logger().error(
                f"Cannot lock a receiver grasp for '{object_id}': giver hand "
                "pose or object orientation not available yet.")
            return None

        diameter, length = float(dimensions[0]), float(dimensions[1])
        object_position = np.asarray(object_position, dtype=float)
        object_orientation = np.asarray(object_orientation, dtype=float)

        giver_axial = giver_axial_coordinate(
            self._giver_ee_position, object_position, object_orientation, length)
        band = receiver_axial_range(
            giver_axial,
            length,
            self.cylinder_end_margin_fraction,
            self.receiver_min_grip_separation_m,
            self.cylinder_mid_guard_m,
        )
        if band is None:
            self.get_logger().error(
                f"No safe receiver grasp on '{object_id}': giver hand at axial "
                f"{giver_axial:+.3f} m leaves less than "
                f"{self.receiver_min_grip_separation_m:.3f} m of free axis "
                f"(length {length:.3f} m, end margin "
                f"{self.cylinder_end_margin_fraction:.0%}).")
            return None
        # Anywhere in the free half is allowed; take the point of it nearest the
        # receiver's own hand, so an object that is not lifted high can still be
        # taken above the part that is too close to the table.
        hand_axial = (
            giver_axial_coordinate(
                self._receiver_ee_position, object_position, object_orientation, length)
            if getattr(self, '_receiver_ee_position', None) is not None else 0.5 * (band[0] + band[1]))
        axial = clamp_to_range(hand_axial, band)

        pregrasp_distance = max(
            float(self._solver.pregrasp_distance), 0.5 * diameter + 0.02)
        candidates = cylinder_receiver_candidates(
            object_position, object_orientation, diameter, axial,
            pregrasp_distance, self.receiver_angle_samples)
        orientation_errors = [
            self._orientation_distance(
                self._learned_terminal_orientation, candidate_orientation)
            for _pregrasp, candidate_orientation, _grasp in candidates
        ]
        selected_index = int(np.argmin(orientation_errors))
        selected_error = float(orientation_errors[selected_index])
        if (not np.isfinite(selected_error)
                or selected_error > self.learned_orientation_max_error_rad):
            self.get_logger().error(
                f"No lateral candidate for '{object_id}' at axial {axial:+.3f} m "
                "is compatible with the learned terminal EE orientation: best "
                f"error={selected_error:.3f} rad, allowed<="
                f"{self.learned_orientation_max_error_rad:.3f} rad.")
            return None

        pregrasp_base, orientation_base, _grasp = candidates[selected_index]
        R_object = Rotation.from_quat(object_orientation)
        relative_position = R_object.inv().apply(
            np.asarray(pregrasp_base) - object_position)
        relative_orientation = (
            R_object.inv() * Rotation.from_quat(orientation_base)).as_quat()

        self._candidate_counter += 1
        candidate = {
            'candidate_id': self._candidate_counter,
            'relative_position': relative_position,
            'relative_orientation': relative_orientation,
        }
        self.get_logger().info(
            f"Locked cylinder receiver pregrasp for '{object_id}': "
            f"giver_axial={giver_axial:+.3f} m, receiver_axial={axial:+.3f} m, "
            f"candidate_id={candidate['candidate_id']}, "
            f"orientation_error_rad={selected_error:.4f}, "
            f"object_to_pregrasp={np.round(relative_position, 4).tolist()}.")
        return candidate


def main(args=None) -> None:
    rclpy.init(args=args)
    node = LearnedOrientationHandoverTaskCoordinator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
