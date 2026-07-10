#!/usr/bin/env python3
"""RViz-only view for the ProDMP reference generator.

Keeps the grasp-goal/generalized-rollout behavior from
``ProDMPReferenceGeneratorWithArbitratorPhase`` while restricting
``/rviz/prodmp_reference_<arm>`` to the expected mean trajectory and its
variance tube.
"""

import rclpy
from visualization_msgs.msg import Marker, MarkerArray

from prodmp_processing.prodmp_reference_generator_with_arbitrator_phase import (
    ProDMPReferenceGeneratorWithArbitratorPhase,
)


class ProDMPReferenceRVizOnly(ProDMPReferenceGeneratorWithArbitratorPhase):
    """Publish only the expected path and covariance tube on the RViz topic."""

    def _build_static_markers(self):
        super()._build_static_markers()
        # Marker 0 is the expected mean path. Variance-tube markers are spheres
        # with IDs >= 10. Start/goal markers (1/2) and orientation arrows are
        # deliberately excluded.
        self._static_markers = [
            marker for marker in self._static_markers
            if marker.id == 0 or (marker.type == Marker.SPHERE and marker.id >= 10)
        ]

    def publish_reference_markers(self):
        """Publish the expected trajectory and variance tube, and nothing else."""
        now = self.get_clock().now().to_msg()
        clear = Marker()
        clear.header.frame_id = "base_footprint"
        clear.header.stamp = now
        clear.ns = f"prodmp_{self.arm}"
        clear.action = Marker.DELETEALL

        markers = [clear]
        for marker in self._static_markers:
            marker.header.stamp = now
            markers.append(marker)

        # The base timer still records the travelled target; discard it so this
        # visualization mode does not accumulate an unused history indefinitely.
        self._travelled.clear()
        self.rviz_pub.publish(MarkerArray(markers=markers))


def main(args=None):
    rclpy.init(args=args)
    node = ProDMPReferenceRVizOnly()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
