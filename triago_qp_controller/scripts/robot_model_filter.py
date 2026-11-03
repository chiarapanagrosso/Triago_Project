#!/usr/bin/env python3
"""Publishes a URDF copy with selected links' visuals stripped, for RViz.

RViz's own per-link "Links" Value/Alpha overrides on a RobotModel display
are just view-state toggles on top of whatever geometry the URDF already
describes -- they don't remove anything from the model RViz keeps loading on
every launch, so a link that keeps reappearing after being unchecked and
saved is expected, not a bug in the .rviz file.

This node fetches the live URDF from robot_state_publisher (via its
get_parameters service, not a file -- xacro is already expanded there),
deletes the <visual> elements of every link whose name contains any one of
`remove_link_substrings` (a plain substring search, not anchored to a
prefix -- e.g. 'head' also matches arm_head_1_link and
torso_arm_head_link, not just links starting with it), and republishes the
result as a std_msgs/String on `filtered_topic` (default
/robot_description_filtered). Point a RobotModel display's Description
Source at "Topic" and Description Topic at that topic name (in the .rviz
file, or interactively then save) to use it; leave other displays on the
real /robot_description untouched -- this is a display-only copy,
/robot_description itself and TF/planning are never touched.

Run one instance per distinct filter you want (different `filtered_topic`
+ `remove_link_substrings` per instance -- see the two `robot_model_filter`
Node entries in launch/simulation.launch.py for the "head+camera" and
"head+camera+torso" filters this project uses).

RUN:
    ros2 run triago_qp_controller robot_model_filter.py
    ros2 run triago_qp_controller robot_model_filter.py --ros-args \
        -p remove_link_substrings:="['head', 'camera']" \
        -p filtered_topic:=/robot_description_no_head
"""
import xml.etree.ElementTree as ET

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rcl_interfaces.srv import GetParameters
from std_msgs.msg import String

FILTERED_TOPIC = '/robot_description_filtered'
REPUBLISH_PERIOD_S = 1.0
# Comfortably past this launch's tuck_arm-triggered RViz startup, so a
# late-joining RobotModel display's Volatile subscription still catches a
# republish rather than depending on TRANSIENT_LOCAL history replay.
REPUBLISH_WINDOW_S = 20.0


class RobotModelFilter(Node):
    def __init__(self):
        super().__init__('robot_model_filter')
        self.declare_parameter('remove_link_substrings', ['torso_'])
        self.declare_parameter('filtered_topic', FILTERED_TOPIC)
        self.remove_link_substrings = tuple(
            self.get_parameter('remove_link_substrings').value)
        filtered_topic = self.get_parameter('filtered_topic').value

        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.pub = self.create_publisher(String, filtered_topic, qos)
        self.filtered_urdf = None
        self._elapsed_s = 0.0
        self._republish_timer = None

    def get_urdf(self):
        client = self.create_client(GetParameters, '/robot_state_publisher/get_parameters')
        if not client.wait_for_service(timeout_sec=30.0):
            self.get_logger().error('robot_state_publisher not available after 30s!')
            return None
        request = GetParameters.Request()
        request.names = ['robot_description']
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future)
        return future.result().values[0].string_value

    def build_filtered_urdf(self, urdf_str):
        root = ET.fromstring(urdf_str)
        n_removed = 0
        for link in root.findall('link'):
            name = link.get('name', '')
            if not any(substring in name for substring in self.remove_link_substrings):
                continue
            for visual in link.findall('visual'):
                link.remove(visual)
                n_removed += 1
        self.get_logger().info(
            f"Removed {n_removed} <visual> element(s) from links matching "
            f"{self.remove_link_substrings}; publishing filtered URDF.")
        return ET.tostring(root, encoding='unicode')

    def publish_once(self):
        if self.filtered_urdf is not None:
            self.pub.publish(String(data=self.filtered_urdf))

    def _republish_tick(self):
        self.publish_once()
        self._elapsed_s += REPUBLISH_PERIOD_S
        if self._elapsed_s >= REPUBLISH_WINDOW_S:
            self._republish_timer.cancel()


def main():
    rclpy.init()
    node = RobotModelFilter()

    urdf_str = node.get_urdf()
    if urdf_str is None:
        node.destroy_node()
        rclpy.shutdown()
        return

    node.filtered_urdf = node.build_filtered_urdf(urdf_str)
    node.publish_once()
    node._republish_timer = node.create_timer(REPUBLISH_PERIOD_S, node._republish_tick)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
