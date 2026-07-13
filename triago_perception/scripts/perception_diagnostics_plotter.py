#!/usr/bin/env python3
"""
Perception pipeline diagnostics plotter.

This live plotter inspects the *externally observable* behaviour of the
``tabletop_perception_node`` (it does not require any modification of the C++
node). It subscribes to the node input/output topics and derives four classes
of health metrics:

  1. Throughput        -- update rate (Hz) of the input cloud vs. the published
                          outputs. A healthy node mirrors the input rate; a
                          growing gap means the callback can't keep up.
  2. Segmentation      -- point counts of the input cloud, the RANSAC table
                          inliers and the object outliers. The table/object
                          split tells you whether plane segmentation is healthy.
  3. Tracking          -- number of ADDed target/obstacle bounding boxes per
                          frame plus marker DELETE churn. Stable tracking shows
                          a flat object count and ~zero DELETEs.
  4. End-to-end latency-- wall-clock delay between an input cloud and the
                          matching output (correlated by header stamp). This is
                          the true per-frame processing cost as seen downstream.

Usage:
    ros2 run triago_perception perception_diagnostics_plotter.py
    # or, if not installed:
    python3 perception_diagnostics_plotter.py

Topics (override with ROS params or edit the constants below):
    in   /filtered_cloud                 sensor_msgs/PointCloud2
    in   /perception/table_cloud         sensor_msgs/PointCloud2
    in   /perception/objects_cloud       sensor_msgs/PointCloud2
    in   /perception/bounding_boxes      visualization_msgs/MarkerArray
"""

import threading
import time
from collections import deque

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import PointCloud2
from visualization_msgs.msg import Marker, MarkerArray

import matplotlib.pyplot as plt
import matplotlib.animation as animation

# --- Topic configuration -----------------------------------------------------
TOPIC_INPUT_CLOUD = "/filtered_cloud"
TOPIC_TABLE_CLOUD = "/perception/table_cloud"
TOPIC_OBJECTS_CLOUD = "/perception/objects_cloud"
TOPIC_BBOXES = "/perception/bounding_boxes"

# Namespaces published by the C++ node. Target/obstacle namespaces now carry a
# unique per-track suffix ("target_17", "obstacle_3", ...) as of the Phase-1
# identity fix (see tabletop_perception_node.cpp::trackNamespace), so match by
# prefix rather than exact string.
NS_TARGET_PREFIX = "target_"
NS_OBSTACLE_PREFIX = "obstacle_"

WINDOW_SECONDS = 20.0      # visible sliding window
RATE_WINDOW_SECONDS = 2.0  # window used to estimate Hz
MAX_POINTS = 3000          # ring-buffer cap per series


def stamp_to_ns(stamp) -> int:
    """Convert a builtin_interfaces/Time to an integer nanosecond key."""
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def point_count(msg: PointCloud2) -> int:
    """Number of points encoded in a PointCloud2 (handles unordered clouds)."""
    return int(msg.width) * int(msg.height)


class PerceptionDiagnostics(Node):
    def __init__(self):
        super().__init__("perception_diagnostics_plotter")

        self._lock = threading.Lock()
        self.t0 = time.monotonic()

        # Time/value ring buffers (each entry is (t, value)).
        self.input_count = deque(maxlen=MAX_POINTS)
        self.table_count = deque(maxlen=MAX_POINTS)
        self.objects_count = deque(maxlen=MAX_POINTS)

        self.n_targets = deque(maxlen=MAX_POINTS)
        self.n_obstacles = deque(maxlen=MAX_POINTS)
        self.n_deletes = deque(maxlen=MAX_POINTS)

        self.latency_ms = deque(maxlen=MAX_POINTS)

        # Arrival-time stamps used to compute Hz (wall clock).
        self.input_arrivals = deque(maxlen=MAX_POINTS)
        self.objects_arrivals = deque(maxlen=MAX_POINTS)
        self.bbox_arrivals = deque(maxlen=MAX_POINTS)

        # stamp_ns -> input arrival monotonic time, for latency correlation.
        self.pending_stamps = {}

        self.create_subscription(
            PointCloud2, TOPIC_INPUT_CLOUD, self.input_cb, qos_profile_sensor_data)
        self.create_subscription(
            PointCloud2, TOPIC_TABLE_CLOUD, self.table_cb, 10)
        self.create_subscription(
            PointCloud2, TOPIC_OBJECTS_CLOUD, self.objects_cb, 10)
        self.create_subscription(
            MarkerArray, TOPIC_BBOXES, self.bbox_cb, 10)

        self.get_logger().info("Perception diagnostics plotter initialized.")

    def now(self) -> float:
        return time.monotonic() - self.t0

    # --- Callbacks -----------------------------------------------------------
    def input_cb(self, msg: PointCloud2):
        t = self.now()
        with self._lock:
            self.input_count.append((t, point_count(msg)))
            self.input_arrivals.append(time.monotonic())
            # Record arrival keyed by stamp so an output can match it later.
            key = stamp_to_ns(msg.header.stamp)
            if key != 0:
                self.pending_stamps[key] = time.monotonic()
                # Bound the dict so it never grows without limit.
                if len(self.pending_stamps) > 200:
                    oldest = sorted(self.pending_stamps.keys())[:100]
                    for k in oldest:
                        self.pending_stamps.pop(k, None)

    def table_cb(self, msg: PointCloud2):
        t = self.now()
        with self._lock:
            self.table_count.append((t, point_count(msg)))

    def objects_cb(self, msg: PointCloud2):
        t = self.now()
        recv = time.monotonic()
        with self._lock:
            self.objects_count.append((t, point_count(msg)))
            self.objects_arrivals.append(recv)
            key = stamp_to_ns(msg.header.stamp)
            start = self.pending_stamps.pop(key, None)
            if start is not None:
                self.latency_ms.append((t, (recv - start) * 1000.0))

    def bbox_cb(self, msg: MarkerArray):
        t = self.now()
        n_tgt = 0
        n_obs = 0
        n_del = 0
        for m in msg.markers:
            if m.action == Marker.DELETE or m.action == Marker.DELETEALL:
                n_del += 1
                continue
            if m.ns.startswith(NS_TARGET_PREFIX):
                n_tgt += 1
            elif m.ns.startswith(NS_OBSTACLE_PREFIX):
                n_obs += 1
        with self._lock:
            self.n_targets.append((t, n_tgt))
            self.n_obstacles.append((t, n_obs))
            self.n_deletes.append((t, n_del))
            self.bbox_arrivals.append(time.monotonic())

    # --- Snapshot helpers ----------------------------------------------------
    def snapshot(self):
        with self._lock:
            return {
                "input": list(self.input_count),
                "table": list(self.table_count),
                "objects": list(self.objects_count),
                "targets": list(self.n_targets),
                "obstacles": list(self.n_obstacles),
                "deletes": list(self.n_deletes),
                "latency": list(self.latency_ms),
                "rate_input": self._rate(self.input_arrivals),
                "rate_objects": self._rate(self.objects_arrivals),
                "rate_bbox": self._rate(self.bbox_arrivals),
            }

    @staticmethod
    def _rate(arrivals_deque) -> float:
        """Hz estimated over the last RATE_WINDOW_SECONDS of arrivals."""
        now = time.monotonic()
        recent = [a for a in arrivals_deque if now - a <= RATE_WINDOW_SECONDS]
        if len(recent) < 2:
            return 0.0
        span = recent[-1] - recent[0]
        if span <= 0.0:
            return 0.0
        return (len(recent) - 1) / span


def _split(series):
    if not series:
        return [], []
    t = [p[0] for p in series]
    v = [p[1] for p in series]
    return t, v


def _autoscale_x(axes, t_now):
    lo = max(0.0, t_now - WINDOW_SECONDS)
    for ax in axes:
        ax.set_xlim(lo, lo + WINDOW_SECONDS)


def _autoscale_y(ax, *value_lists, floor=0.0, pad_frac=0.1, min_span=1.0):
    vals = [v for vl in value_lists for v in vl]
    if not vals:
        return
    vmin = min(min(vals), floor)
    vmax = max(vals)
    span = max(vmax - vmin, min_span)
    ax.set_ylim(vmin - span * pad_frac, vmax + span * pad_frac)


def update(_frame, node, lines, axes, texts):
    snap = node.snapshot()
    t_now = node.now()
    _autoscale_x(axes, t_now)

    # --- Panel 0: throughput rates (text + rolling marker count proxy) -------
    ti, vi = _split(snap["input"])
    tt, vt = _split(snap["table"])
    to, vo = _split(snap["objects"])

    # --- Panel 1: segmentation point counts ----------------------------------
    lines["in"].set_data(ti, vi)
    lines["tab"].set_data(tt, vt)
    lines["obj"].set_data(to, vo)
    _autoscale_y(axes[1], vi, vt, vo, min_span=100.0)

    # --- Panel 2: tracked-object counts + delete churn ------------------------
    ttg, vtg = _split(snap["targets"])
    tob, vob = _split(snap["obstacles"])
    tdl, vdl = _split(snap["deletes"])
    lines["tgt"].set_data(ttg, vtg)
    lines["obs"].set_data(tob, vob)
    lines["del"].set_data(tdl, vdl)
    _autoscale_y(axes[2], vtg, vob, vdl, min_span=4.0)

    # --- Panel 3: latency -----------------------------------------------------
    tl, vl = _split(snap["latency"])
    lines["lat"].set_data(tl, vl)
    _autoscale_y(axes[3], vl, min_span=20.0)

    # --- Panel 0 text dashboard ----------------------------------------------
    avg_lat = sum(vl[-30:]) / len(vl[-30:]) if vl else 0.0
    dropped = snap["rate_input"] - snap["rate_objects"]
    texts["rates"].set_text(
        f"Input cloud   : {snap['rate_input']:5.2f} Hz\n"
        f"Objects out   : {snap['rate_objects']:5.2f} Hz\n"
        f"BBox out      : {snap['rate_bbox']:5.2f} Hz\n"
        f"Rate gap      : {dropped:5.2f} Hz  (input - output)\n"
        f"Avg latency   : {avg_lat:6.1f} ms  (last 30 frames)\n"
        f"Tracked now   : {vtg[-1] if vtg else 0} target / "
        f"{vob[-1] if vob else 0} obstacle")

    return list(lines.values())


def main(args=None):
    rclpy.init(args=args)
    node = PerceptionDiagnostics()

    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    fig.canvas.manager.set_window_title("Triago Perception - Pipeline Diagnostics")

    lines = {}
    texts = {}

    # Panel 0: text dashboard (no lines).
    axes[0].set_title("Throughput Dashboard")
    axes[0].axis("off")
    texts["rates"] = axes[0].text(
        0.02, 0.95, "", va="top", ha="left", family="monospace",
        fontsize=11, transform=axes[0].transAxes)

    axes[1].set_title("Segmentation: point counts (input vs table vs objects)")
    axes[1].set_ylabel("points")
    lines["in"], = axes[1].plot([], [], label="input cloud", color="gray")
    lines["tab"], = axes[1].plot([], [], label="table inliers", color="green")
    lines["obj"], = axes[1].plot([], [], label="object outliers", color="orange")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    axes[2].set_title("Tracking: bounding-box counts per frame + DELETE churn")
    axes[2].set_ylabel("count")
    lines["tgt"], = axes[2].plot([], [], label="targets (ADD)", color="red")
    lines["obs"], = axes[2].plot([], [], label="obstacles (ADD)", color="blue")
    lines["del"], = axes[2].plot(
        [], [], label="DELETEs", color="magenta", linestyle=":")
    axes[2].legend(loc="upper right", fontsize=8)
    axes[2].grid(True, linestyle="--", alpha=0.5)

    axes[3].set_title("End-to-end latency (input cloud -> objects_cloud, by stamp)")
    axes[3].set_ylabel("ms")
    axes[3].set_xlabel("Time (s)")
    lines["lat"], = axes[3].plot([], [], color="purple")
    axes[3].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()

    _ani = animation.FuncAnimation(
        fig, update, fargs=(node, lines, axes, texts),
        interval=100, blit=False, cache_frame_data=False)

    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
