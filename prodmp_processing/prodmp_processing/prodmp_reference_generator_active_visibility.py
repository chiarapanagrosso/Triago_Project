#!/usr/bin/env python3
"""Active-arm-gated RViz visualization for the ProDMP reference generator.

The underlying runtime visualizer already reprojects the held-object trajectory,
covariance tube and orientation arrows with the live object pose.  This wrapper adds the missing visibility contract: no ProDMP markers for
an arm remain visible while that arm is inactive, and the held-object skill is
also hidden before activation or after deactivation.
"""

from __future__ import annotations

import rclpy
from visualization_msgs.msg import Marker, MarkerArray

from prodmp_processing.prodmp_reference_generator_runtime_visualization import (
    RuntimeVisualizationProDMPReferenceGenerator,
)


class ActiveArmVisibleProDMPReferenceGenerator(
        RuntimeVisualizationProDMPReferenceGenerator):
    """Publish the complete reference visualization only for the active arm."""

    def __init__(self) -> None:
        self._all_reference_markers_hidden = False
        super().__init__()

    def _delete_all_reference_markers(self) -> None:
        if self._all_reference_markers_hidden:
            return
        marker = Marker()
        marker.header.frame_id = 'base_footprint'
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.action = Marker.DELETEALL
        self.rviz_pub.publish(MarkerArray(markers=[marker]))
        self._all_reference_markers_hidden = True

    def _reference_should_be_visible(self) -> bool:
        if not self.publish_rviz:
            return False
        if self._runtime_active_arm != self.arm:
            return False
        if self.grasp_goal_source == 'held_object' and not self._skill_active:
            return False
        return bool(self.initialized)

    def _active_arm_callback(self, msg) -> None:
        super()._active_arm_callback(msg)
        if not self._reference_should_be_visible():
            self._delete_all_reference_markers()
            return

        self._all_reference_markers_hidden = False
        self.publish_reference_markers()

    def _skill_activation_callback(self, msg) -> None:
        super()._skill_activation_callback(msg)
        if not self._reference_should_be_visible():
            self._delete_all_reference_markers()

    def publish_reference_markers(self) -> None:
        if not self._reference_should_be_visible():
            self._delete_all_reference_markers()
            return

        self._all_reference_markers_hidden = False
        super().publish_reference_markers()


def main(args=None):
    rclpy.init(args=args)
    node = ActiveArmVisibleProDMPReferenceGenerator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
