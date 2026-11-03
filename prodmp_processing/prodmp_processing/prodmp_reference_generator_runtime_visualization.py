#!/usr/bin/env python3
"""Runtime-correct RViz visualization for the ProDMP reference generator."""

from __future__ import annotations

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from rclpy.qos import (
    DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy)
from scipy.spatial.transform import Rotation
from std_msgs.msg import String
from visualization_msgs.msg import MarkerArray

from prodmp_processing.prodmp_reference_generator_with_arbitrator_phase import (
    ProDMPReferenceGeneratorWithArbitratorPhase,
)


class RuntimeVisualizationProDMPReferenceGenerator(
        ProDMPReferenceGeneratorWithArbitratorPhase):
    """Track the active arm and reproject all object-relative visuals."""

    def __init__(self) -> None:
        self._runtime_active_arm: str | None = None
        self._arrow_pose_object: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        super().__init__()

        self.declare_parameter('active_arm_topic', '/teleop/active_arm')
        self.active_arm_topic = str(self.get_parameter('active_arm_topic').value)
        active_arm_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.sub_runtime_active_arm = self.create_subscription(
            String, self.active_arm_topic, self._active_arm_callback,
            active_arm_qos)
        self.get_logger().info(
            f"RViz marker visibility follows active arm on "
            f"'{self.active_arm_topic}'.")

    def _active_arm_callback(self, msg: String) -> None:
        value = str(msg.data).strip().lower()
        if value not in ('left', 'right'):
            return
        self._runtime_active_arm = value

    def _build_static_markers(self) -> None:
        super()._build_static_markers()
        self._arrow_pose_object = {}
        if not (
            self.grasp_goal_source == 'held_object'
            and self._anchor_object_position is not None
            and self._anchor_object_orientation is not None
        ):
            return

        R_anchor = Rotation.from_quat(self._anchor_object_orientation)
        R_anchor_inv = R_anchor.inv()
        for marker in self._static_markers:
            if not (100 <= marker.id < 200):
                continue
            position_base = np.array([
                marker.pose.position.x,
                marker.pose.position.y,
                marker.pose.position.z,
            ])
            orientation_base = np.array([
                marker.pose.orientation.x,
                marker.pose.orientation.y,
                marker.pose.orientation.z,
                marker.pose.orientation.w,
            ])
            position_object = R_anchor_inv.apply(
                position_base - self._anchor_object_position)
            orientation_object = (
                R_anchor_inv * Rotation.from_quat(orientation_base)).as_quat()
            self._arrow_pose_object[marker.id] = (
                position_object, orientation_object)

    def _live_object_pose_available(self) -> bool:
        return bool(
            self.grasp_goal_source == 'held_object'
            and self._plan_position_object is not None
            and self._held_object_position is not None
            and self._held_object_orientation is not None)

    def publish_reference_markers(self) -> None:
        """Publish trajectory, tube and arrows in live coordinates."""
        arr = MarkerArray()
        stamp = self.get_clock().now().to_msg()

        live_transform_available = self._live_object_pose_available()
        if live_transform_available:
            R_live = Rotation.from_quat(self._held_object_orientation)
            plan_position_live = (
                self._held_object_position[None, :]
                + R_live.apply(self._plan_position_object))
        else:
            R_live = None
            plan_position_live = None

        for marker in self._static_markers:
            marker.header.stamp = stamp
            if plan_position_live is not None and marker.ns == f"prodmp_{self.arm}":
                if marker.id == 0 and self._plan_line_idxs is not None:
                    marker.points = [
                        Point(
                            x=float(plan_position_live[i][0]),
                            y=float(plan_position_live[i][1]),
                            z=float(plan_position_live[i][2]),
                        )
                        for i in self._plan_line_idxs
                    ]
                elif (
                    self._plan_tube_idxs is not None
                    and 10 <= marker.id < 10 + len(self._plan_tube_idxs)
                ):
                    i = self._plan_tube_idxs[marker.id - 10]
                    marker.pose.position = Point(
                        x=float(plan_position_live[i][0]),
                        y=float(plan_position_live[i][1]),
                        z=float(plan_position_live[i][2]),
                    )
                elif marker.id in self._arrow_pose_object and R_live is not None:
                    position_object, orientation_object = self._arrow_pose_object[marker.id]
                    position_live = (
                        self._held_object_position + R_live.apply(position_object))
                    orientation_live = (
                        R_live * Rotation.from_quat(orientation_object)).as_quat()
                    marker.pose.position = Point(
                        x=float(position_live[0]),
                        y=float(position_live[1]),
                        z=float(position_live[2]),
                    )
                    marker.pose.orientation.x = float(orientation_live[0])
                    marker.pose.orientation.y = float(orientation_live[1])
                    marker.pose.orientation.z = float(orientation_live[2])
                    marker.pose.orientation.w = float(orientation_live[3])
            arr.markers.append(marker)

        self._travelled.clear()
        self.rviz_pub.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    node = RuntimeVisualizationProDMPReferenceGenerator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
