#!/usr/bin/env python3
"""Round-trip latency ECHO node (run on the REAL ROBOT).

This node listens for probe pings on ``/latency/ping`` and immediately
re-publishes them on ``/latency/pong``, preserving the original send
timestamp and appending the robot-side receive/send timestamps.

Together with ``latency_probe.py`` (run inside the Docker container) it
implements the NTP four-timestamp algorithm, which yields BOTH:

  * the one-way network + DDS latency between the two machines, and
  * the clock offset between the two machines,

WITHOUT requiring the clocks to be synchronised first. That makes it the
most reliable way to measure delay across two computers.

The transport carries a ``std_msgs/Header``:
  * ``header.stamp``    = t0, the probe send time (probe clock). Preserved.
  * ``header.frame_id`` = a small CSV payload: "seq=<n>;t1=<robot_recv>;
                          t2=<robot_send>;pad=<...>".

Run (on the robot, same ROS_DOMAIN_ID / DDS as the QP controller):

    python3 latency_echo.py
    # match the control topics' QoS to be representative:
    python3 latency_echo.py --reliability reliable --depth 10
"""

import argparse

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
        # Stamp robot send time (t2) as late as possible before publishing.
        t2 = self.get_clock().now().nanoseconds
        # Keep any padding the probe added so message size is symmetric.
        pad = ""
        for part in msg.frame_id.split(";"):
            if part.startswith("pad="):
                pad = part
        seq = ""
        for part in msg.frame_id.split(";"):
            if part.startswith("seq="):
                seq = part
        out.frame_id = f"{seq};t1={t1};t2={t2};{pad}"
        self.pub.publish(out)
        self.count += 1
        if self.count % 200 == 0:
            self.get_logger().info(f"Echoed {self.count} pings")


def main():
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
    args = p.parse_args()

    rclpy.init()
    node = LatencyEcho(args)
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
