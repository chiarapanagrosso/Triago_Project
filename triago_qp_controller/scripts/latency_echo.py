#!/usr/bin/env python3
"""Round-trip latency ECHO node -- runs ON THE REAL ROBOT.

This node is part of the ``triago_qp_controller`` package so it is built and
deployed to the robot by the normal ``colcon build`` / deploy flow (no loose
files needed). After deployment, run it on the robot with:

    ros2 run triago_qp_controller latency_echo.py
    # match the control topics' QoS to be representative:
    ros2 run triago_qp_controller latency_echo.py --reliability reliable --depth 10

It listens for probe pings on ``/latency/ping`` and immediately re-publishes
them on ``/latency/pong``, preserving the original send timestamp and appending
the robot-side receive/send timestamps. Paired with the ``latency_probe`` node
(``ros2 run triago_teleop_arms latency_probe.py`` inside Docker) it implements the
NTP four-timestamp algorithm, yielding BOTH the one-way network+DDS latency and
the clock offset between the two machines WITHOUT requiring synced clocks.

The transport carries a ``std_msgs/Header``:
  * ``header.stamp``    = t0, the probe send time (probe clock). Preserved.
  * ``header.frame_id`` = CSV payload: "seq=<n>;t1=<robot_recv>;t2=<robot_send>;
                          pad=<...>".
"""

import argparse
import sys

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from std_msgs.msg import Header


def build_qos(reliability: str, depth: int) -> QoSProfile:
    qos = QoSProfile(depth=depth)
    qos.history = HistoryPolicy.KEEP_LAST
    qos.reliability = (
        ReliabilityPolicy.RELIABLE
        if reliability == "reliable"
        else ReliabilityPolicy.BEST_EFFORT
    )
    return qos


class LatencyEcho(Node):
    def __init__(self, args):
        super().__init__("latency_echo")
        qos = build_qos(args.reliability, args.depth)
        self.pub = self.create_publisher(Header, args.pong_topic, qos)
        self.sub = self.create_subscription(
            Header, args.ping_topic, self.on_ping, qos
        )
        self.count = 0
        self.get_logger().info(
            f"Echo ready: {args.ping_topic} -> {args.pong_topic} "
            f"[{args.reliability}, depth={args.depth}]"
        )

    def on_ping(self, msg: Header):
        # Stamp robot receive time (t1) as early as possible.
        t1 = self.get_clock().now().nanoseconds
        out = Header()
        out.stamp = msg.stamp  # preserve t0 (probe clock)
        seq = ""
        pad = ""
        for part in msg.frame_id.split(";"):
            if part.startswith("seq="):
                seq = part
            elif part.startswith("pad="):
                pad = part
        # Stamp robot send time (t2) as late as possible before publishing.
        t2 = self.get_clock().now().nanoseconds
        out.frame_id = f"{seq};t1={t1};t2={t2};{pad}"
        self.pub.publish(out)
        self.count += 1
        if self.count % 200 == 0:
            self.get_logger().info(f"Echoed {self.count} pings")


def parse_args(argv):
    p = argparse.ArgumentParser(description="Round-trip latency echo (robot side).")
    p.add_argument("--ping-topic", default="/latency/ping")
    p.add_argument("--pong-topic", default="/latency/pong")
    p.add_argument(
        "--reliability",
        choices=["reliable", "best_effort"],
        default="best_effort",
        help="Match this to the topic you want to characterise.",
    )
    p.add_argument("--depth", type=int, default=10)
    # Ignore ROS args injected by `ros2 run` (e.g. --ros-args ...).
    args, _ = p.parse_known_args(argv)
    return args


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    rclpy.init(args=sys.argv)
    node = LatencyEcho(parse_args(argv))
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
