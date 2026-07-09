#!/usr/bin/env python3
"""Shared-autonomy arbitrator entry point with in-node RViz markers.

This module deliberately starts only one ROS node: the same arbitrator node that
computes the phase-locked guidance target also publishes the RViz visualization.
The marker phase is captured from the node's own j_star publication, so it cannot
run ahead of or behind /arbitrator/guidance_target/<arm>.
"""

from __future__ import annotations

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile
from visualization_msgs.msg import Marker, MarkerArray

from .arbitrator_node import SharedAutonomyArbitrator


class SharedAutonomyArbitratorWithMarkers(SharedAutonomyArbitrator):
    """Same arbitrator node, extended with RViz marker publication."""

    DEFAULT_GRIPPER_PARTS = [
        -0.05, 0.0, 0.0, 0.04, 0.09, 0.04,
        -0.003, 0.04, 0.0, 0.06, 0.01, 0.02,
        -0.003, -0.04, 0.0, 0.06, 0.01, 0.02,
    ]

    def __init__(self):
        # This is updated when the base class publishes /arbitrator/j_star.
        self._rviz_j_star = None
        super().__init__()
        self._setup_rviz_markers()

    def _setup_rviz_markers(self):
        self.declare_parameter('rviz_markers.enabled', True)
        self.declare_parameter('rviz_markers.frame_id', 'base_footprint')
        self.declare_parameter('rviz_markers.topic', '')
        self.declare_parameter('rviz_markers.path_line_width', 0.012)
        self.declare_parameter('rviz_markers.path_decimation', 1)
        self.declare_parameter('rviz_markers.path_color_rgba', [1.0, 0.55, 0.0, 0.9])
        self.declare_parameter('rviz_markers.expected_gripper_color_rgba', [0.0, 0.75, 1.0, 0.85])
        self.declare_parameter('rviz_markers.gripper_parts', self.DEFAULT_GRIPPER_PARTS)

        self._rviz_enabled = bool(self.get_parameter('rviz_markers.enabled').value)
        self._rviz_frame_id = str(self.get_parameter('rviz_markers.frame_id').value)
        topic = str(self.get_parameter('rviz_markers.topic').value or '')
        self._rviz_topic = topic or f'/arbitrator/rviz/{self.arm}/markers'
        self._rviz_path_width = float(self.get_parameter('rviz_markers.path_line_width').value)
        self._rviz_path_decimation = max(1, int(self.get_parameter('rviz_markers.path_decimation').value))
        self._rviz_path_rgba = self._as_rgba(
            self.get_parameter('rviz_markers.path_color_rgba').value,
            [1.0, 0.55, 0.0, 0.9])
        self._rviz_expected_rgba = self._as_rgba(
            self.get_parameter('rviz_markers.expected_gripper_color_rgba').value,
            [0.0, 0.75, 1.0, 0.85])
        self._rviz_gripper_parts = self._parse_gripper_parts(
            self.get_parameter('rviz_markers.gripper_parts').value)

        latched = QoSProfile(
            depth=1,
            history=HistoryPolicy.KEEP_LAST,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_rviz_markers = self.create_publisher(MarkerArray, self._rviz_topic, latched)
        self.get_logger().info(
            f"Arbitrator RViz markers enabled={self._rviz_enabled}; publishing on {self._rviz_topic}")

    @staticmethod
    def _as_rgba(value, fallback):
        try:
            rgba = [float(v) for v in value]
            if len(rgba) == 4:
                return rgba
        except TypeError:
            pass
        return fallback

    def _parse_gripper_parts(self, value):
        try:
            parts = np.asarray(value, dtype=float).reshape(-1, 6)
            if parts.shape[0] > 0:
                return parts
        except Exception:
            pass
        self.get_logger().warn('Invalid rviz_markers.gripper_parts; using default gripper marker shape.')
        return np.asarray(self.DEFAULT_GRIPPER_PARTS, dtype=float).reshape(-1, 6)

    def _timer_callback(self):
        # The base callback computes j_star, publishes /arbitrator/guidance_target/<arm>,
        # and then publishes /arbitrator/j_star.  Our _publish_float override captures
        # that j_star before this function returns.
        super()._timer_callback()
        self._publish_rviz_markers()

    def _publish_float(self, publisher, value: float):
        # Capture the exact phase/index emitted by the arbitrator node itself.
        # The RViz gripper below uses this value, so it is synchronized with the
        # current phase s used for /arbitrator/guidance_target/<arm>.
        if getattr(self, 'pub_j_star', None) is not None and publisher is self.pub_j_star:
            self._rviz_j_star = int(round(float(value)))
        return SharedAutonomyArbitrator._publish_float(publisher, value)

    def _publish_rviz_markers(self):
        if not getattr(self, '_rviz_enabled', False):
            return
        if not hasattr(self, 'pub_rviz_markers'):
            return

        stamp = self.get_clock().now().to_msg()
        marker_array = MarkerArray()
        marker_array.markers.append(self._learned_trajectory_marker(stamp))

        if self._rviz_j_star is not None:
            j_star = max(0, min(self._n_traj - 1, int(self._rviz_j_star)))
            marker_array.markers.extend(self._expected_gripper_markers(stamp, j_star))

        self.pub_rviz_markers.publish(marker_array)

    def _learned_trajectory_marker(self, stamp):
        marker = Marker()
        marker.header.frame_id = self._rviz_frame_id
        marker.header.stamp = stamp
        marker.ns = f'{self.arm}_learned_trajectory'
        marker.id = 0
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.scale.x = float(self._rviz_path_width)
        marker.color.r = float(self._rviz_path_rgba[0])
        marker.color.g = float(self._rviz_path_rgba[1])
        marker.color.b = float(self._rviz_path_rgba[2])
        marker.color.a = float(self._rviz_path_rgba[3])
        for point in self.mu_t[::self._rviz_path_decimation]:
            marker.points.append(Point(x=float(point[0]), y=float(point[1]), z=float(point[2])))
        return marker

    def _expected_gripper_markers(self, stamp, j_star: int):
        position = self.mu_t[j_star]
        orientation = self._guidance_quaternion(j_star)
        orientation = orientation / max(float(np.linalg.norm(orientation)), 1e-12)
        q_vec = orientation[:3]
        q_w = orientation[3]

        markers = []
        for marker_id, part in enumerate(self._rviz_gripper_parts):
            offset, size = part[:3], part[3:]
            rotated = offset + 2.0 * q_w * np.cross(q_vec, offset) + 2.0 * np.cross(
                q_vec, np.cross(q_vec, offset))

            marker = Marker()
            marker.header.frame_id = self._rviz_frame_id
            marker.header.stamp = stamp
            marker.ns = f'{self.arm}_expected_gripper_at_phase'
            marker.id = marker_id
            marker.type = Marker.CUBE
            marker.action = Marker.ADD
            marker.pose.position.x = float(position[0] + rotated[0])
            marker.pose.position.y = float(position[1] + rotated[1])
            marker.pose.position.z = float(position[2] + rotated[2])
            marker.pose.orientation.x = float(orientation[0])
            marker.pose.orientation.y = float(orientation[1])
            marker.pose.orientation.z = float(orientation[2])
            marker.pose.orientation.w = float(orientation[3])
            marker.scale.x = float(size[0])
            marker.scale.y = float(size[1])
            marker.scale.z = float(size[2])
            marker.color.r = float(self._rviz_expected_rgba[0])
            marker.color.g = float(self._rviz_expected_rgba[1])
            marker.color.b = float(self._rviz_expected_rgba[2])
            marker.color.a = float(self._rviz_expected_rgba[3])
            markers.append(marker)
        return markers


def main(args=None):
    rclpy.init(args=args)
    node = SharedAutonomyArbitratorWithMarkers()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
