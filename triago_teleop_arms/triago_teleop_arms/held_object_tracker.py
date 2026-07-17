#!/usr/bin/env python3

"""
held_object_tracker.py

ROS 2 node implementing the "live held-object pose" tracker described in the
left-arm handover shared-autonomy handoff (Section 5). It continuously
reconstructs the pose of whichever object is currently rigidly attached to
one arm ("the giver"), so a second arm's shared-autonomy handover-approach
skill can track a moving handover target instead of relying on a one-time
post-lift snapshot.

--------------------------------------------------------------------------
WHY A SEPARATE NODE (rather than reading grasp_module_manager's internal
state directly)
--------------------------------------------------------------------------
grasp_module_manager.py already captures the rigid EE<->object attachment
transform at attach time and republishes the reconstructed object pose on
every control tick via GraspStateUpdate(phase=ATTACHED) (see
_capture_attach_transform / _attached_object_pose in that file). This node is
a thin, ROS-topic-level re-publisher of that same information, decoupled from
target_manager's internal Python state:

  * it gives any consumer (the left ProDMP reference generator, the left
    arbitrator, RViz, diagnostics) a single well-known topic contract
    (/handover/held_object_pose, _twist, _valid, _id, _owner) instead of a
    dependency on triago_teleop_arms internals;
  * it derives an OWNERSHIP notion (which arm currently holds which object)
    purely from the GraspStateUpdate phase stream, so a consumer never has to
    special-case "was this ATTACHED update from the giver or the receiver of
    a handover".
  * it estimates a held-object TWIST (via filtered pose differencing) that
    grasp_module_manager does not publish, needed for the "bounded
    anchor-motion feedforward" term the handoff describes for the left
    arbitrator (Section 6.5).

--------------------------------------------------------------------------
OWNERSHIP AND VALIDITY
--------------------------------------------------------------------------
Ownership follows the object_id, not a fixed arm: whichever arm's
GraspStateUpdate stream most recently reported ATTACHED (or the later HOLDING
coordination event) for a given object_id is the current owner. On RELEASED
for that (arm, object_id) pair, or if no ATTACHED/HOLDING update has been
received within held_object_timeout_s, the tracker invalidates the object
(held_object_valid publishes false) so downstream consumers (the coordinator,
the left arbitrator) do not act on a stale anchor.

A handover transfer is handled transparently: while the object is being
transferred (receiver ATTACHED published, giver RELEASED not yet published),
the tracker follows the MOST RECENT ATTACHED update's arm, which will be the
receiver once its attach completes -- ownership "switches" automatically the
moment the receiver's ATTACHED update arrives, with no special-casing needed
here (see the handoff's "Pose ownership" note in Section 5.3).

--------------------------------------------------------------------------
TOPICS
--------------------------------------------------------------------------
Subscribed:
  * grasp_state_topic (/grasp_module/grasp_state, GraspStateUpdate) -- phase
    transitions and periodic ATTACHED pose republishes for both arms.

Published (see the handoff's Section 5.3 "Suggested tracker output"):
  * /handover/held_object_pose   (geometry_msgs/PoseStamped)
  * /handover/held_object_twist  (geometry_msgs/TwistStamped) -- filtered
        finite-difference estimate; zero while invalid or on the first sample
        after (re)validation.
  * /handover/held_object_valid  (std_msgs/Bool)
  * /handover/held_object_id     (std_msgs/String)
  * /handover/held_object_owner  (std_msgs/String) -- "left"/"right"/"" ; not
        in the handoff's minimal list but trivial to derive here and useful
        for diagnostics/coordinator logic without re-deriving it downstream.
"""

from __future__ import annotations

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TwistStamped
from rclpy.node import Node
from scipy.spatial.transform import Rotation
from std_msgs.msg import Bool, String
from triago_cbf_msgs.msg import GraspStateUpdate


class HeldObjectTracker(Node):
    def __init__(self):
        super().__init__('held_object_tracker')

        self.declare_parameter('grasp_state_topic', '/grasp_module/grasp_state')
        self.declare_parameter('pose_topic', '/handover/held_object_pose')
        self.declare_parameter('twist_topic', '/handover/held_object_twist')
        self.declare_parameter('valid_topic', '/handover/held_object_valid')
        self.declare_parameter('object_id_topic', '/handover/held_object_id')
        self.declare_parameter('owner_topic', '/handover/held_object_owner')
        self.declare_parameter('frame_id', 'base_footprint')
        # Invalidate the tracked object if no ATTACHED/HOLDING update for it
        # arrives within this many seconds (guards against a stale anchor if
        # grasp_module_manager stops publishing, e.g. on a crash/restart).
        self.declare_parameter('held_object_timeout_s', 0.5)
        # Twist estimate: simple filtered finite difference of consecutive
        # pose samples. cutoff_hz shapes a first-order low-pass on the raw
        # differenced velocity so a single noisy pose sample does not spike
        # the published twist (consumed downstream as a bounded feedforward
        # term -- see the handoff's Section 6.5).
        self.declare_parameter('twist_filter_cutoff_hz', 5.0)
        self.declare_parameter('publish_rate_hz', 100.0)

        gp = self.get_parameter
        self.grasp_state_topic = gp('grasp_state_topic').get_parameter_value().string_value
        self.pose_topic = gp('pose_topic').get_parameter_value().string_value
        self.twist_topic = gp('twist_topic').get_parameter_value().string_value
        self.valid_topic = gp('valid_topic').get_parameter_value().string_value
        self.object_id_topic = gp('object_id_topic').get_parameter_value().string_value
        self.owner_topic = gp('owner_topic').get_parameter_value().string_value
        self.frame_id = gp('frame_id').get_parameter_value().string_value
        self.held_object_timeout_s = float(
            gp('held_object_timeout_s').get_parameter_value().double_value)
        self.twist_filter_cutoff_hz = max(
            1e-3, float(gp('twist_filter_cutoff_hz').get_parameter_value().double_value))
        self.publish_rate_hz = max(
            1.0, float(gp('publish_rate_hz').get_parameter_value().double_value))

        # --- Tracked state ---------------------------------------------------
        self._owner: str | None = None          # 'left' / 'right' / None
        self._object_id: str = ''
        self._position = np.zeros(3)
        self._orientation = np.array([0.0, 0.0, 0.0, 1.0])  # xyzw
        self._linear_vel = np.zeros(3)
        self._angular_vel = np.zeros(3)
        self._last_update_stamp = None            # rclpy.time.Time of last ATTACHED/HOLDING
        self._prev_position = None
        self._prev_orientation = None
        self._prev_sample_stamp = None
        self._valid = False

        self.sub_grasp_state = self.create_subscription(
            GraspStateUpdate, self.grasp_state_topic, self._grasp_state_callback, 10)

        self.pub_pose = self.create_publisher(PoseStamped, self.pose_topic, 10)
        self.pub_twist = self.create_publisher(TwistStamped, self.twist_topic, 10)
        self.pub_valid = self.create_publisher(Bool, self.valid_topic, 10)
        self.pub_object_id = self.create_publisher(String, self.object_id_topic, 10)
        self.pub_owner = self.create_publisher(String, self.owner_topic, 10)

        self.timer = self.create_timer(1.0 / self.publish_rate_hz, self._timer_callback)

        self.get_logger().info(
            f"Held-object tracker ready: listening on '{self.grasp_state_topic}', "
            f"publishing pose/twist/valid/id/owner on '{self.pose_topic}' et al. "
            f"at {self.publish_rate_hz:.0f} Hz.")

    # ------------------------------------------------------------------
    def _grasp_state_callback(self, msg: GraspStateUpdate) -> None:
        if msg.grasp_phase == GraspStateUpdate.RELEASED:
            if self._owner == msg.arm and self._object_id == msg.object_id:
                self.get_logger().info(
                    f"Held object '{msg.object_id}' released by {msg.arm}; "
                    "invalidating tracker.")
                self._invalidate()
            return

        if msg.grasp_phase == GraspStateUpdate.HOLDING:
            # Coordination-only signal; ownership/pose is already tracked via
            # ATTACHED updates (which grasp_module_manager republishes at its
            # control rate). Nothing to update here beyond refreshing the
            # liveness stamp if this IS the current owner/object, so a
            # HOLDING-only stream (no further ATTACHED pose republishes) does
            # not spuriously time out.
            if msg.arm == self._owner and msg.object_id == self._object_id:
                self._last_update_stamp = self.get_clock().now()
            return

        if msg.grasp_phase != GraspStateUpdate.ATTACHED:
            return

        # A new (arm, object_id) pair reporting ATTACHED becomes the tracked
        # owner immediately -- this is what makes a handover transfer switch
        # ownership automatically: the receiver's first ATTACHED update simply
        # supersedes the giver's.
        self._owner = msg.arm
        self._object_id = msg.object_id
        self._position = np.array(msg.object_position, dtype=float)
        self._orientation = np.array(msg.object_orientation, dtype=float)
        self._last_update_stamp = self.get_clock().now()
        if not self._valid:
            self.get_logger().info(
                f"Held object '{msg.object_id}' now tracked (owner={msg.arm}).")
        self._valid = True

    def _invalidate(self) -> None:
        self._owner = None
        self._object_id = ''
        self._linear_vel = np.zeros(3)
        self._angular_vel = np.zeros(3)
        self._prev_position = None
        self._prev_orientation = None
        self._prev_sample_stamp = None
        self._valid = False

    # ------------------------------------------------------------------
    def _update_twist_estimate(self, now) -> None:
        """Filtered finite-difference twist from consecutive pose samples."""
        if self._prev_position is None or self._prev_sample_stamp is None:
            self._prev_position = self._position.copy()
            self._prev_orientation = self._orientation.copy()
            self._prev_sample_stamp = now
            return
        dt = (now - self._prev_sample_stamp).nanoseconds * 1e-9
        if dt <= 1e-6:
            return
        raw_linear = (self._position - self._prev_position) / dt
        q_prev = Rotation.from_quat(self._prev_orientation)
        q_curr = Rotation.from_quat(self._orientation)
        raw_angular = (q_prev.inv() * q_curr).as_rotvec() / dt
        # First-order low-pass: alpha = dt / (dt + RC), RC = 1 / (2*pi*fc).
        rc = 1.0 / (2.0 * np.pi * self.twist_filter_cutoff_hz)
        alpha = dt / (dt + rc)
        self._linear_vel = self._linear_vel + alpha * (raw_linear - self._linear_vel)
        self._angular_vel = self._angular_vel + alpha * (raw_angular - self._angular_vel)
        self._prev_position = self._position.copy()
        self._prev_orientation = self._orientation.copy()
        self._prev_sample_stamp = now

    def _timer_callback(self) -> None:
        now = self.get_clock().now()

        if self._valid and self._last_update_stamp is not None:
            elapsed = (now - self._last_update_stamp).nanoseconds * 1e-9
            if elapsed > self.held_object_timeout_s:
                self.get_logger().warn(
                    f"Held object '{self._object_id}' (owner={self._owner}) stale "
                    f"({elapsed:.2f}s > {self.held_object_timeout_s:.2f}s timeout); "
                    "invalidating tracker.")
                self._invalidate()

        if self._valid:
            self._update_twist_estimate(now)

        stamp = now.to_msg()

        pose_msg = PoseStamped()
        pose_msg.header.stamp = stamp
        pose_msg.header.frame_id = self.frame_id
        pose_msg.pose.position.x = float(self._position[0])
        pose_msg.pose.position.y = float(self._position[1])
        pose_msg.pose.position.z = float(self._position[2])
        pose_msg.pose.orientation.x = float(self._orientation[0])
        pose_msg.pose.orientation.y = float(self._orientation[1])
        pose_msg.pose.orientation.z = float(self._orientation[2])
        pose_msg.pose.orientation.w = float(self._orientation[3])
        self.pub_pose.publish(pose_msg)

        twist_msg = TwistStamped()
        twist_msg.header.stamp = stamp
        twist_msg.header.frame_id = self.frame_id
        twist_msg.twist.linear.x = float(self._linear_vel[0])
        twist_msg.twist.linear.y = float(self._linear_vel[1])
        twist_msg.twist.linear.z = float(self._linear_vel[2])
        twist_msg.twist.angular.x = float(self._angular_vel[0])
        twist_msg.twist.angular.y = float(self._angular_vel[1])
        twist_msg.twist.angular.z = float(self._angular_vel[2])
        self.pub_twist.publish(twist_msg)

        self.pub_valid.publish(Bool(data=bool(self._valid)))
        self.pub_object_id.publish(String(data=self._object_id))
        self.pub_owner.publish(String(data=self._owner or ''))


def main(args=None):
    rclpy.init(args=args)
    node = HeldObjectTracker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
