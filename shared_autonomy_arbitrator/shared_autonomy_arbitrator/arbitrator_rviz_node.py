#!/usr/bin/env python3
"""Shared-autonomy arbitrator with the requested RViz marker layout."""

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from shared_autonomy_arbitrator.arbitrator_node import SharedAutonomyArbitrator


class SharedAutonomyArbitratorRViz(SharedAutonomyArbitrator):
    """Render x_ref as a gripper plus point, with the path attractor and arrow."""

    _GRIPPER_PARTS = (
        ((-0.05, 0.0, 0.0), (0.04, 0.09, 0.04)),
        ((-0.003, 0.04, 0.0), (0.06, 0.01, 0.02)),
        ((-0.003, -0.04, 0.0), (0.06, 0.01, 0.02)),
    )

    def _publish_debug_markers(self, _x_near, x_attractor):
        """Publish the gripper, yellow x_ref, red attractor and alignment arrow."""
        stamp = self.get_clock().now().to_msg()
        frame_id = "base_footprint"
        namespace = f"arbitrator_{self.arm}"

        clear = Marker()
        clear.header.frame_id = frame_id
        clear.header.stamp = stamp
        clear.ns = namespace
        clear.action = Marker.DELETEALL
        markers = [clear]

        q = np.asarray(self._q_ref, dtype=float)
        q /= max(float(np.linalg.norm(q)), 1e-12)
        q_vec, q_w = q[:3], q[3]

        # Match target_manager's three-cuboid gripper visualization exactly.
        for marker_id, (offset_values, size) in enumerate(self._GRIPPER_PARTS):
            offset = np.asarray(offset_values, dtype=float)
            rotated = (
                offset
                + 2.0 * q_w * np.cross(q_vec, offset)
                + 2.0 * np.cross(q_vec, np.cross(q_vec, offset))
            )
            position = self._x_ref + rotated

            marker = Marker()
            marker.header.frame_id = frame_id
            marker.header.stamp = stamp
            marker.ns = namespace
            marker.id = marker_id
            marker.type = Marker.CUBE
            marker.action = Marker.ADD
            marker.pose.position.x = float(position[0])
            marker.pose.position.y = float(position[1])
            marker.pose.position.z = float(position[2])
            marker.pose.orientation.x = float(q[0])
            marker.pose.orientation.y = float(q[1])
            marker.pose.orientation.z = float(q[2])
            marker.pose.orientation.w = float(q[3])
            marker.scale.x = float(size[0])
            marker.scale.y = float(size[1])
            marker.scale.z = float(size[2])
            marker.color = ColorRGBA(r=1.0, g=0.85, b=0.0, a=0.35)
            markers.append(marker)

        markers.append(self._sphere_marker(
            marker_id=10,
            position=self._x_ref,
            rgba=(1.0, 1.0, 0.0, 1.0),
            diameter=0.04,
            frame_id=frame_id,
            namespace=namespace,
            stamp=stamp,
        ))
        markers.append(self._sphere_marker(
            marker_id=11,
            position=x_attractor,
            rgba=(1.0, 0.0, 0.0, 0.95),
            diameter=0.05,
            frame_id=frame_id,
            namespace=namespace,
            stamp=stamp,
        ))

        # Preserve the existing alignment arrow, now from x_ref to the red
        # look-ahead attractor that the assistive spring actually follows.
        arrow = Marker()
        arrow.header.frame_id = frame_id
        arrow.header.stamp = stamp
        arrow.ns = namespace
        arrow.id = 12
        arrow.type = Marker.ARROW
        arrow.action = Marker.ADD
        arrow.pose.orientation.w = 1.0
        arrow.points = [
            Point(
                x=float(self._x_ref[0]),
                y=float(self._x_ref[1]),
                z=float(self._x_ref[2]),
            ),
            Point(
                x=float(x_attractor[0]),
                y=float(x_attractor[1]),
                z=float(x_attractor[2]),
            ),
        ]
        arrow.scale.x = 0.008
        arrow.scale.y = 0.02
        arrow.scale.z = 0.03
        arrow.color = ColorRGBA(r=0.0, g=0.9, b=1.0, a=0.9)
        markers.append(arrow)

        self.pub_markers.publish(MarkerArray(markers=markers))

    @staticmethod
    def _sphere_marker(marker_id, position, rgba, diameter,
                       frame_id, namespace, stamp):
        marker = Marker()
        marker.header.frame_id = frame_id
        marker.header.stamp = stamp
        marker.ns = namespace
        marker.id = marker_id
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = float(position[0])
        marker.pose.position.y = float(position[1])
        marker.pose.position.z = float(position[2])
        marker.pose.orientation.w = 1.0
        marker.scale.x = marker.scale.y = marker.scale.z = float(diameter)
        marker.color = ColorRGBA(
            r=float(rgba[0]), g=float(rgba[1]),
            b=float(rgba[2]), a=float(rgba[3]))
        return marker


def main(args=None):
    rclpy.init(args=args)
    node = SharedAutonomyArbitratorRViz()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
