#!/usr/bin/env python3
"""Live diagnostics for the externally visible perception pipeline.

The plotter subscribes to the canonical topics exposed to downstream modules.
In RGB-D mode these topics are now normalized by ``scene_contract_adapter``;
in direct/legacy debugging they may still come directly from the C++ node.
Both namespace conventions are supported.

Health panels:

1. Throughput: input/output rates and end-to-end rate gap.
2. Segmentation: input, table and retained-object point counts.
3. Tracking: graspable/obstacle marker counts and DELETE churn.
4. Latency: wall-clock input-cloud to objects-cloud latency by header stamp.

Usage:
    ros2 run triago_perception perception_diagnostics_plotter.py
"""

import threading
import time
from collections import deque

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from visualization_msgs.msg import Marker, MarkerArray


TOPIC_INPUT_CLOUD = "/filtered_cloud"
TOPIC_TABLE_CLOUD = "/perception/table_cloud"
TOPIC_OBJECTS_CLOUD = "/perception/objects_cloud"
TOPIC_BBOXES = "/perception/bounding_boxes"

# The canonical adapter publishes role-independent object_<track_id>
# namespaces. Legacy prefixes remain accepted when the C++ node is launched
# directly without the adapter.
NS_OBJECT_PREFIX = "object_"
NS_TARGET_PREFIX = "target_"
NS_OBSTACLE_PREFIX = "obstacle_"

WINDOW_SECONDS = 20.0
RATE_WINDOW_SECONDS = 2.0
MAX_POINTS = 3000


def stamp_to_ns(stamp) -> int:
    """Convert builtin_interfaces/Time to an integer nanosecond key."""

    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def point_count(message: PointCloud2) -> int:
    """Return the number of points encoded by an organized or flat cloud."""

    return int(message.width) * int(message.height)


def canonical_marker_role(marker: Marker):
    """Classify a canonical RGB-D object marker from its published color.

    The C++ node currently colors graspable targets red and below-table
    obstacles orange. The adapter changes only the namespace, preserving these
    colors. Returning ``None`` for unknown markers avoids counting the table or
    future debug geometry as tracked objects.
    """

    if not marker.ns.startswith(NS_OBJECT_PREFIX):
        return None

    # Target: (r=1, g=0, b=0). Obstacle: (r=1, g=0.5, b=0).
    return "obstacle" if float(marker.color.g) >= 0.25 else "target"


class PerceptionDiagnostics(Node):
    def __init__(self):
        super().__init__("perception_diagnostics_plotter")

        self._lock = threading.Lock()
        self.t0 = time.monotonic()

        self.input_count = deque(maxlen=MAX_POINTS)
        self.table_count = deque(maxlen=MAX_POINTS)
        self.objects_count = deque(maxlen=MAX_POINTS)

        self.n_targets = deque(maxlen=MAX_POINTS)
        self.n_obstacles = deque(maxlen=MAX_POINTS)
        self.n_deletes = deque(maxlen=MAX_POINTS)

        self.latency_ms = deque(maxlen=MAX_POINTS)

        self.input_arrivals = deque(maxlen=MAX_POINTS)
        self.objects_arrivals = deque(maxlen=MAX_POINTS)
        self.bbox_arrivals = deque(maxlen=MAX_POINTS)

        # Header stamp -> wall-clock receipt time. Matching output stamps give
        # externally observed processing latency without modifying the C++ node.
        self.pending_stamps = {}

        self.create_subscription(
            PointCloud2,
            TOPIC_INPUT_CLOUD,
            self.input_cb,
            qos_profile_sensor_data,
        )
        self.create_subscription(PointCloud2, TOPIC_TABLE_CLOUD, self.table_cb, 10)
        self.create_subscription(
            PointCloud2,
            TOPIC_OBJECTS_CLOUD,
            self.objects_cb,
            10,
        )
        self.create_subscription(MarkerArray, TOPIC_BBOXES, self.bbox_cb, 10)

        self.get_logger().info(
            "Perception diagnostics initialized for canonical output topics."
        )

    def now(self) -> float:
        return time.monotonic() - self.t0

    def input_cb(self, message: PointCloud2):
        t = self.now()
        with self._lock:
            self.input_count.append((t, point_count(message)))
            self.input_arrivals.append(time.monotonic())

            key = stamp_to_ns(message.header.stamp)
            if key != 0:
                self.pending_stamps[key] = time.monotonic()
                if len(self.pending_stamps) > 200:
                    oldest = sorted(self.pending_stamps.keys())[:100]
                    for old_key in oldest:
                        self.pending_stamps.pop(old_key, None)

    def table_cb(self, message: PointCloud2):
        with self._lock:
            self.table_count.append((self.now(), point_count(message)))

    def objects_cb(self, message: PointCloud2):
        t = self.now()
        received = time.monotonic()
        with self._lock:
            self.objects_count.append((t, point_count(message)))
            self.objects_arrivals.append(received)

            key = stamp_to_ns(message.header.stamp)
            started = self.pending_stamps.pop(key, None)
            if started is not None:
                self.latency_ms.append((t, (received - started) * 1000.0))

    def bbox_cb(self, message: MarkerArray):
        t = self.now()
        targets = 0
        obstacles = 0
        deletes = 0

        for marker in message.markers:
            if marker.action in (Marker.DELETE, Marker.DELETEALL):
                deletes += 1
                continue

            # Direct/legacy C++ output.
            if marker.ns.startswith(NS_TARGET_PREFIX):
                targets += 1
                continue
            if marker.ns.startswith(NS_OBSTACLE_PREFIX):
                obstacles += 1
                continue

            # Canonical scene_contract_adapter output.
            role = canonical_marker_role(marker)
            if role == "target":
                targets += 1
            elif role == "obstacle":
                obstacles += 1

        with self._lock:
            self.n_targets.append((t, targets))
            self.n_obstacles.append((t, obstacles))
            self.n_deletes.append((t, deletes))
            self.bbox_arrivals.append(time.monotonic())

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
    def _rate(arrivals) -> float:
        now = time.monotonic()
        recent = [arrival for arrival in arrivals if now - arrival <= RATE_WINDOW_SECONDS]
        if len(recent) < 2:
            return 0.0
        span = recent[-1] - recent[0]
        return 0.0 if span <= 0.0 else (len(recent) - 1) / span


def _split(series):
    if not series:
        return [], []
    return [point[0] for point in series], [point[1] for point in series]


def _autoscale_x(axes, now_seconds):
    lower = max(0.0, now_seconds - WINDOW_SECONDS)
    for axis in axes:
        axis.set_xlim(lower, lower + WINDOW_SECONDS)


def _autoscale_y(axis, *value_lists, floor=0.0, pad_frac=0.1, min_span=1.0):
    values = [value for values_list in value_lists for value in values_list]
    if not values:
        return
    value_min = min(min(values), floor)
    value_max = max(values)
    span = max(value_max - value_min, min_span)
    axis.set_ylim(value_min - span * pad_frac, value_max + span * pad_frac)


def update(_frame, node, lines, axes, texts):
    data = node.snapshot()
    _autoscale_x(axes, node.now())

    input_t, input_v = _split(data["input"])
    table_t, table_v = _split(data["table"])
    objects_t, objects_v = _split(data["objects"])

    lines["input"].set_data(input_t, input_v)
    lines["table"].set_data(table_t, table_v)
    lines["objects"].set_data(objects_t, objects_v)
    _autoscale_y(axes[1], input_v, table_v, objects_v, min_span=100.0)

    target_t, target_v = _split(data["targets"])
    obstacle_t, obstacle_v = _split(data["obstacles"])
    delete_t, delete_v = _split(data["deletes"])
    lines["targets"].set_data(target_t, target_v)
    lines["obstacles"].set_data(obstacle_t, obstacle_v)
    lines["deletes"].set_data(delete_t, delete_v)
    _autoscale_y(axes[2], target_v, obstacle_v, delete_v, min_span=4.0)

    latency_t, latency_v = _split(data["latency"])
    lines["latency"].set_data(latency_t, latency_v)
    _autoscale_y(axes[3], latency_v, min_span=20.0)

    average_latency = (
        sum(latency_v[-30:]) / len(latency_v[-30:]) if latency_v else 0.0
    )
    rate_gap = data["rate_input"] - data["rate_objects"]
    texts["rates"].set_text(
        f"Input cloud   : {data['rate_input']:5.2f} Hz\n"
        f"Objects out   : {data['rate_objects']:5.2f} Hz\n"
        f"BBox out      : {data['rate_bbox']:5.2f} Hz\n"
        f"Rate gap      : {rate_gap:5.2f} Hz  (input - output)\n"
        f"Avg latency   : {average_latency:6.1f} ms  (last 30 frames)\n"
        f"Tracked now   : {target_v[-1] if target_v else 0} graspable / "
        f"{obstacle_v[-1] if obstacle_v else 0} obstacle"
    )

    return list(lines.values())


def main(args=None):
    rclpy.init(args=args)
    node = PerceptionDiagnostics()

    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    figure, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    figure.canvas.manager.set_window_title(
        "Triago Perception - Pipeline Diagnostics"
    )

    lines = {}
    texts = {}

    axes[0].set_title("Throughput Dashboard")
    axes[0].axis("off")
    texts["rates"] = axes[0].text(
        0.02,
        0.95,
        "",
        va="top",
        ha="left",
        family="monospace",
        fontsize=11,
        transform=axes[0].transAxes,
    )

    axes[1].set_title("Segmentation: input, table and retained-object points")
    axes[1].set_ylabel("points")
    lines["input"], = axes[1].plot([], [], label="input cloud", color="gray")
    lines["table"], = axes[1].plot([], [], label="table inliers", color="green")
    lines["objects"], = axes[1].plot(
        [], [], label="object outliers", color="orange"
    )
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    axes[2].set_title("Tracking: canonical bounding boxes and DELETE churn")
    axes[2].set_ylabel("count")
    lines["targets"], = axes[2].plot(
        [], [], label="graspable ADD", color="red"
    )
    lines["obstacles"], = axes[2].plot(
        [], [], label="obstacle ADD", color="blue"
    )
    lines["deletes"], = axes[2].plot(
        [], [], label="DELETEs", color="magenta", linestyle=":"
    )
    axes[2].legend(loc="upper right", fontsize=8)
    axes[2].grid(True, linestyle="--", alpha=0.5)

    axes[3].set_title("End-to-end latency: filtered cloud to objects cloud")
    axes[3].set_ylabel("ms")
    axes[3].set_xlabel("Wall time (s)")
    lines["latency"], = axes[3].plot([], [], color="purple")
    axes[3].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()

    _animation = animation.FuncAnimation(
        figure,
        update,
        fargs=(node, lines, axes, texts),
        interval=100,
        blit=False,
        cache_frame_data=False,
    )

    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
