#!/usr/bin/env python3
"""Round-trip latency PROBE node (run inside the DOCKER container).

Publishes timestamped pings on ``/latency/ping`` at a fixed rate and listens
for the echoed replies on ``/latency/pong`` produced by ``latency_echo.py``
running on the real robot.

Using the four NTP timestamps (t0..t3) it reports, with a SINGLE clock as the
reference for each derived quantity, so no prior clock synchronisation is
needed:

    t0 = probe send time        (probe clock)
    t1 = robot receive time     (robot clock)
    t2 = robot send time        (robot clock)
    t3 = probe receive time     (probe clock)

    round-trip delay   = (t3 - t0) - (t2 - t1)      # remote processing removed
    one-way latency    ~= round-trip / 2            # assumes a symmetric path
    clock offset       = ((t1 - t0) + (t2 - t3)) / 2  # robot clock - probe clock

The clock offset is what biases ``ros2 topic delay`` on stamped topics such as
``/qp_debug/ee_real``: if offset is +5 ms, a one-way ``ros2 topic delay``
reading is wrong by 5 ms. This tool tells you that bias directly.

Run (inside Docker, after starting latency_echo.py on the robot):

    python3 latency_probe.py --rate 100 --count 1000
    # match the control topics' QoS / size to be representative:
    python3 latency_probe.py --rate 100 --reliability reliable --payload-bytes 400
"""

import argparse
import statistics

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from std_msgs.msg import Header

NS_TO_MS = 1e-6


def build_qos(reliability: str, depth: int) -> QoSProfile:
    qos = QoSProfile(depth=depth)
    qos.history = HistoryPolicy.KEEP_LAST
    qos.reliability = (
        ReliabilityPolicy.RELIABLE
        if reliability == "reliable"
        else ReliabilityPolicy.BEST_EFFORT
    )
    return qos


def pct(sorted_vals, q):
    """Linear-interpolated percentile of an already-sorted list."""
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = q / 100.0 * (len(sorted_vals) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


class LatencyProbe(Node):
    def __init__(self, args):
        super().__init__("latency_probe")
        self.args = args
        qos = build_qos(args.reliability, args.depth)
        self.pub = self.create_publisher(Header, args.ping_topic, qos)
        self.sub = self.create_subscription(
            Header, args.pong_topic, self.on_pong, qos
        )
        self.seq = 0
        self.sent = 0
        self.recv = 0
        self.rtts = []        # round-trip delay, ms (processing removed)
        self.one_ways = []    # one-way latency, ms
        self.offsets = []     # clock offset, ms (robot - probe)
        self.pad = "pad=" + ("x" * max(0, args.payload_bytes))
        self.done_sending_at = None  # wall-clock ns when last ping was sent
        self.drain_s = 1.0           # wait this long for in-flight replies
        self.timer = self.create_timer(1.0 / args.rate, self.on_tick)
        self.get_logger().info(
            f"Probe started: {args.ping_topic} -> (robot) -> {args.pong_topic} "
            f"[{args.reliability}, depth={args.depth}, rate={args.rate} Hz, "
            f"count={args.count}, payload~{args.payload_bytes}B]"
        )

    def on_tick(self):
        if self.sent >= self.args.count:
            # All pings sent: drain in-flight replies, then report.
            if self.done_sending_at is None:
                self.done_sending_at = self.get_clock().now().nanoseconds
            drained = (
                self.get_clock().now().nanoseconds - self.done_sending_at
            ) * 1e-9 >= self.drain_s
            if self.recv >= self.sent or drained:
                self.report_and_exit()
            return
        msg = Header()
        msg.stamp = self.get_clock().now().to_msg()  # t0
        msg.frame_id = f"seq={self.seq};{self.pad}"
        self.pub.publish(msg)
        self.seq += 1
        self.sent += 1

    def on_pong(self, msg: Header):
        t3 = self.get_clock().now().nanoseconds
        t0 = msg.stamp.sec * 1_000_000_000 + msg.stamp.nanosec
        t1 = t2 = None
        for part in msg.frame_id.split(";"):
            if part.startswith("t1="):
                t1 = int(part[3:])
            elif part.startswith("t2="):
                t2 = int(part[3:])
        if t1 is not None and t2 is not None:
            # Full NTP mode (latency_echo.py on the robot): remote processing
            # time (t2 - t1) is removed, and the clock offset is recoverable.
            round_trip = (t3 - t0) - (t2 - t1)
            offset = ((t1 - t0) + (t2 - t3)) / 2.0
            self.offsets.append(offset * NS_TO_MS)
        else:
            # Relay mode (e.g. `ros2 run topic_tools relay`): the reply carries
            # no robot-side stamps. Round-trip is timed entirely on the probe
            # clock, so it is still clock-offset-free; we just cannot subtract
            # the (tiny) relay processing time or recover the offset.
            round_trip = t3 - t0
        one_way = round_trip / 2.0
        self.rtts.append(round_trip * NS_TO_MS)
        self.one_ways.append(one_way * NS_TO_MS)
        self.recv += 1

    def report_and_exit(self):
        self.timer.cancel()
        self.print_report()
        rclpy.shutdown()

    def print_report(self):
        n = len(self.one_ways)
        loss = self.sent - self.recv
        loss_pct = (loss / self.sent * 100.0) if self.sent else 0.0
        print("\n" + "=" * 64)
        print("  CROSS-MACHINE LATENCY REPORT (round-trip method)")
        print("=" * 64)
        print(f"  sent={self.sent}  received={self.recv}  "
              f"lost={loss} ({loss_pct:.2f}%)")
        if n == 0:
            print("  No replies received. Check that the responder is running")
            print("  on the robot (latency_echo.py OR `ros2 run topic_tools")
            print("  relay /latency/ping /latency/pong`) and that both machines")
            print("  share the same ROS_DOMAIN_ID / RMW / DDS config.")
            print("=" * 64)
            return

        def block(title, vals, note=""):
            s = sorted(vals)
            jitter = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            print(f"\n  {title}{note}")
            print(f"    min={s[0]:.3f}  mean={statistics.mean(vals):.3f}  "
                  f"median={pct(s,50):.3f}  ms")
            print(f"    p95={pct(s,95):.3f}  p99={pct(s,99):.3f}  "
                  f"max={s[-1]:.3f}  ms")
            print(f"    jitter (std)={jitter:.3f} ms")

        block("ONE-WAY latency", self.one_ways,
              "  <- delay from publish on one machine to receive on the other")
        block("ROUND-TRIP delay", self.rtts)
        if self.offsets:
            off_mean = statistics.mean(self.offsets)
            off_med = pct(sorted(self.offsets), 50)
            print(f"\n  CLOCK OFFSET (robot clock - probe clock)")
            print(f"    mean={off_mean:.3f} ms  median={off_med:.3f} ms")
            print(f"    -> 'ros2 topic delay' on stamped topics is biased by ~this.")
        else:
            print(f"\n  CLOCK OFFSET: not available in relay mode")
            print(f"    (round-trip is still offset-free; one-way assumes a")
            print(f"     symmetric path. Use latency_echo.py to also get offset.)")
        print("=" * 64 + "\n")


def main():
    p = argparse.ArgumentParser(description="Round-trip latency probe (docker side).")
    p.add_argument("--ping-topic", default="/latency/ping")
    p.add_argument("--pong-topic", default="/latency/pong")
    p.add_argument("--rate", type=float, default=100.0, help="pings per second")
    p.add_argument("--count", type=int, default=1000, help="number of pings to send")
    p.add_argument(
        "--reliability",
        choices=["reliable", "best_effort"],
        default="best_effort",
        help="Match this to the topic you want to characterise.",
    )
    p.add_argument("--depth", type=int, default=10)
    p.add_argument(
        "--payload-bytes",
        type=int,
        default=0,
        help="Pad each message to mimic QpState/QpTarget size (~300-450 B).",
    )
    args = p.parse_args()

    rclpy.init()
    node = LatencyProbe(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.print_report()
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
