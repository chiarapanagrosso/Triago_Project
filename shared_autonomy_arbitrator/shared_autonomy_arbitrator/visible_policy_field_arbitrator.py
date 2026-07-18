#!/usr/bin/env python3
"""Shared-autonomy arbitrator with deterministic RViz marker visibility.

In addition to the runtime arbitration behavior inherited from
``policy_field_arbitrator``, this wrapper publishes the nominal terminal EE
orientation encoded by each loaded ProDMP model.  The handover coordinator uses
that startup-known orientation to select the lateral grasp candidate compatible
with the demonstrated motion, before any left-arm generalization is requested.
"""

from __future__ import annotations

from time import perf_counter

from geometry_msgs.msg import QuaternionStamped
import rclpy
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile
from scipy.spatial.transform import Rotation
from visualization_msgs.msg import Marker, MarkerArray

from shared_autonomy_arbitrator.policy_field_arbitrator import (
    SharedAutonomyArbitrator as PolicyFieldSharedAutonomyArbitrator,
)


class VisiblePolicyFieldArbitrator(PolicyFieldSharedAutonomyArbitrator):
    """Remove stale markers and expose model-terminal orientation metadata."""

    def __init__(self) -> None:
        super().__init__()
        self._rviz_markers_cleared = {arm: False for arm in self.contexts}

        terminal_qos = QoSProfile(
            depth=1,
            history=HistoryPolicy.KEEP_LAST,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.pub_learned_terminal_orientation: dict[str, object] = {}
        for arm, ctx in self.contexts.items():
            topic = f'/prodmp/learned_terminal_orientation/{arm}'
            publisher = self.create_publisher(QuaternionStamped, topic, terminal_qos)
            self.pub_learned_terminal_orientation[arm] = publisher
            self._publish_learned_terminal_orientation(arm, ctx)

    def _publish_learned_terminal_orientation(self, arm, ctx) -> None:
        """Publish q_goal_nom = q0_nom * Exp(g_ori_nom) for one learned model."""
        if (not ctx.has_orientation
                or ctx.q0_nom is None
                or ctx.g_ori_nom is None):
            self.get_logger().warn(
                f"[{arm}] Learned model has no orientation channel; no terminal "
                "orientation will be published for grasp-candidate selection.")
            return

        q0 = Rotation.from_quat(ctx.q0_nom)
        q_goal = (q0 * Rotation.from_rotvec(ctx.g_ori_nom)).as_quat()
        msg = QuaternionStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_footprint'
        msg.quaternion.x = float(q_goal[0])
        msg.quaternion.y = float(q_goal[1])
        msg.quaternion.z = float(q_goal[2])
        msg.quaternion.w = float(q_goal[3])
        self.pub_learned_terminal_orientation[arm].publish(msg)
        self.get_logger().info(
            f"[{arm}] Published learned nominal terminal EE orientation on "
            f"/prodmp/learned_terminal_orientation/{arm}: "
            f"q_xyzw={[round(float(v), 5) for v in q_goal]}.")

    def _generalization_callback(self, arm, msg) -> None:
        """Time the synchronous trajectory reconstruction preceding readiness."""
        started = perf_counter()
        self.get_logger().info(
            f"[{arm}] Received ProDMPGeneralization generation_id="
            f"{msg.generation_id}, trajectory_frame={msg.trajectory_frame}, "
            f"anchor_id='{msg.anchor_id}', candidate_id={msg.candidate_id}, "
            f"tau={msg.tau:.2f}s. Building trajectory tables synchronously.")
        super()._generalization_callback(arm, msg)
        elapsed = perf_counter() - started
        ctx = self.contexts.get(arm)
        ready = bool(ctx is not None and ctx.tables_ready)
        object_ready = bool(ctx is not None and ctx.skill_ready)
        self.get_logger().info(
            f"[{arm}] ProDMP generalization callback completed in {elapsed:.3f}s: "
            f"tables_ready={ready}, object_skill_ready={object_ready}. "
            "A matching HandoverSkillReady is published only after this callback "
            "successfully installs the object-frame tables.")

    def _arm_marker_is_current(self, arm, ctx) -> bool:
        if ctx.human_target is None or ctx.ee_position is None:
            return False
        if ctx.grasp_active or not ctx.tables_ready:
            return False
        if self.task_assistance_arm != arm or self.active_arm != arm:
            return False
        if ctx.trajectory_frame == 'object' and not self._validate_live_anchor(ctx):
            return False
        return True

    def _delete_arm_markers(self, arm: str) -> None:
        if self._rviz_markers_cleared.get(arm, False):
            return
        marker = Marker()
        marker.header.frame_id = 'base_footprint'
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.action = Marker.DELETEALL
        self.pub_markers[arm].publish(MarkerArray(markers=[marker]))
        self._rviz_markers_cleared[arm] = True

    def _timer_callback(self):
        for arm, ctx in self.contexts.items():
            if self._arm_marker_is_current(arm, ctx):
                self._rviz_markers_cleared[arm] = False
            else:
                self._delete_arm_markers(arm)
        super()._timer_callback()


def main(args=None):
    rclpy.init(args=args)
    node = VisiblePolicyFieldArbitrator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
