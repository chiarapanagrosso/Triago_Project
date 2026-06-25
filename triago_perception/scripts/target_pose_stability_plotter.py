#!/usr/bin/env python3
"""
Target-pose stability diagnostics plotter.

The ``tabletop_perception_node`` publishes ``/perception/target_pose`` as the
ProDMP attractor for the manipulation pipeline. Because the orientation comes
from a *2D PCA* of the cluster (eigenvectors are sign/axis ambiguous), the
yaw can flip by 90/180 degrees between frames even when the physical object is
perfectly still. This plotter is built to expose exactly that class of failure.

Panels:
  1. Position (x, y, z)   -- absolute attractor position in base_footprint.
  2. Yaw                  -- attractor heading (deg), where PCA flips show up
                             as sudden +-90/180 jumps.
  3. Per-update jitter    -- ||delta position|| (mm) and |delta yaw| (deg)
                             between consecutive messages. For a static object
                             these should sit near zero; spikes indicate the
                             tracker re-seeding or the OBB swapping axes.

A small text panel reports running jitter statistics (mean/max) so you can
quantify "how steady" the attractor is without eyeballing the curves.

Usage:
    ros2 run triago_perception target_pose_stability_plotter.py
    python3 target_pose_stability_plotter.py
"""

import math
import threading
import time
from collections import deque

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped

import matplotlib.pyplot as plt
import matplotlib.animation as animation

TOPIC_TARGET_POSE = "/perception/target_pose"
WINDOW_SECONDS = 20.0
MAX_POINTS = 3000


def quat_to_yaw(qx, qy, qz, qw) -> float:
    """Yaw (rotation about Z) in degrees from a quaternion."""
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.degrees(math.atan2(siny_cosp, cosy_cosp))


def yaw_delta_wrapped(a: float, b: float) -> float:
    """Smallest absolute yaw difference in degrees, wrapped to [0, 180]."""
    d = abs(a - b) % 360.0
    return d if d <= 180.0 else 360.0 - d


class TargetPoseStability(Node):
    def __init__(self):
        super().__init__("target_pose_stability_plotter")

        self._lock = threading.Lock()
        self.t0 = time.monotonic()

        self.px = deque(maxlen=MAX_POINTS)
        self.py = deque(maxlen=MAX_POINTS)
        self.pz = deque(maxlen=MAX_POINTS)
        self.yaw = deque(maxlen=MAX_POINTS)
        self.jit_pos = deque(maxlen=MAX_POINTS)  # mm
        self.jit_yaw = deque(maxlen=MAX_POINTS)  # deg

        self._last = None  # (x, y, z, yaw)

        self.create_subscription(
            PoseStamped, TOPIC_TARGET_POSE, self.pose_cb, 10)

        self.get_logger().info("Target-pose stability plotter initialized.")

    def now(self) -> float:
        return time.monotonic() - self.t0

    def pose_cb(self, msg: PoseStamped):
        t = self.now()
        p = msg.pose.position
        o = msg.pose.orientation
        yaw = quat_to_yaw(o.x, o.y, o.z, o.w)

        with self._lock:
            self.px.append((t, p.x))
            self.py.append((t, p.y))
            self.pz.append((t, p.z))
            self.yaw.append((t, yaw))

            if self._last is not None:
                lx, ly, lz, lyaw = self._last
                dpos = math.sqrt((p.x - lx) ** 2 + (p.y - ly) ** 2 +
                                 (p.z - lz) ** 2) * 1000.0
                dyaw = yaw_delta_wrapped(yaw, lyaw)
                self.jit_pos.append((t, dpos))
                self.jit_yaw.append((t, dyaw))
            self._last = (p.x, p.y, p.z, yaw)

    def snapshot(self):
        with self._lock:
            return {
                "px": list(self.px), "py": list(self.py), "pz": list(self.pz),
                "yaw": list(self.yaw),
                "jit_pos": list(self.jit_pos), "jit_yaw": list(self.jit_yaw),
            }


def _split(series):
    if not series:
        return [], []
    return [p[0] for p in series], [p[1] for p in series]


def _autoscale_x(axes, t_now):
    lo = max(0.0, t_now - WINDOW_SECONDS)
    for ax in axes:
        ax.set_xlim(lo, lo + WINDOW_SECONDS)


def _autoscale_y(ax, *value_lists, pad_frac=0.15, min_span=0.05, floor=None):
    vals = [v for vl in value_lists for v in vl]
    if not vals:
        return
    vmin = min(vals) if floor is None else min(min(vals), floor)
    vmax = max(vals)
    span = max(vmax - vmin, min_span)
    ax.set_ylim(vmin - span * pad_frac, vmax + span * pad_frac)


def update(_frame, node, lines, axes, texts):
    snap = node.snapshot()
    t_now = node.now()
    _autoscale_x(axes, t_now)

    tx, vx = _split(snap["px"])
    ty, vy = _split(snap["py"])
    tz, vz = _split(snap["pz"])
    lines["x"].set_data(tx, vx)
    lines["y"].set_data(ty, vy)
    lines["z"].set_data(tz, vz)
    _autoscale_y(axes[0], vx, vy, vz, min_span=0.05)

    tya, vya = _split(snap["yaw"])
    lines["yaw"].set_data(tya, vya)
    _autoscale_y(axes[1], vya, min_span=20.0)

    tjp, vjp = _split(snap["jit_pos"])
    tjy, vjy = _split(snap["jit_yaw"])
    lines["jp"].set_data(tjp, vjp)
    lines["jy"].set_data(tjy, vjy)
    _autoscale_y(axes[2], vjp, vjy, floor=0.0, min_span=5.0)

    # Running jitter statistics over the visible window.
    recent_p = [v for (tt, v) in snap["jit_pos"] if t_now - tt <= WINDOW_SECONDS]
    recent_y = [v for (tt, v) in snap["jit_yaw"] if t_now - tt <= WINDOW_SECONDS]
    mp = sum(recent_p) / len(recent_p) if recent_p else 0.0
    my = sum(recent_y) / len(recent_y) if recent_y else 0.0
    xp = max(recent_p) if recent_p else 0.0
    xy = max(recent_y) if recent_y else 0.0
    texts["stats"].set_text(
        f"pos jitter  mean {mp:6.1f} mm   max {xp:6.1f} mm\n"
        f"yaw jitter  mean {my:6.1f} deg  max {xy:6.1f} deg")

    return list(lines.values())


def main(args=None):
    rclpy.init(args=args)
    node = TargetPoseStability()

    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    fig.canvas.manager.set_window_title("Triago Perception - Target Pose Stability")

    lines = {}
    texts = {}

    axes[0].set_title("Attractor position (base_footprint)")
    axes[0].set_ylabel("position (m)")
    lines["x"], = axes[0].plot([], [], label="x", color="r")
    lines["y"], = axes[0].plot([], [], label="y", color="g")
    lines["z"], = axes[0].plot([], [], label="z", color="b")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].set_title("Attractor yaw  (PCA axis flips show as +-90/180 jumps)")
    axes[1].set_ylabel("yaw (deg)")
    lines["yaw"], = axes[1].plot([], [], color="purple")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    axes[2].set_title("Per-update jitter (should be ~0 for a static object)")
    axes[2].set_ylabel("jitter")
    axes[2].set_xlabel("Time (s)")
    lines["jp"], = axes[2].plot([], [], label="pos delta (mm)", color="orange")
    lines["jy"], = axes[2].plot([], [], label="yaw delta (deg)", color="brown")
    axes[2].legend(loc="upper right", fontsize=8)
    axes[2].grid(True, linestyle="--", alpha=0.5)
    texts["stats"] = axes[2].text(
        0.02, 0.95, "", va="top", ha="left", family="monospace",
        fontsize=10, transform=axes[2].transAxes,
        bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.8))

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
