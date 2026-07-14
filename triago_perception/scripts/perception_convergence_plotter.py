#!/usr/bin/env python3
"""
Perception convergence / confidence / lifecycle plotter.

This is the plotter to use when debugging "why hasn't /perception/
world_snapshot published anything yet?" (Phase 4's convergence monitor).
It subscribes ONLY to /perception/tracked_scene (PerceivedScene), which is
published every frame regardless of convergence state, and visualizes the
internal fields that are otherwise only visible via `ros2 topic echo
/perception/tracked_scene --field objects` -- namely each object's
`confidence` and `lifecycle_state`, plus the scene-level `converged` flag.

Where to find confidence and lifecycle_state without this plotter:
    ros2 topic echo /perception/tracked_scene
  Each entry under `objects:` has a `confidence` (float, 0-1) and a
  `lifecycle_state` (uint8): 0=TENTATIVE, 1=CONFIRMED, 2=OCCLUDED, 3=STALE.
  (DELETED tracks are removed from the array entirely, they are never
  published with lifecycle_state=DELETED.)

What this plotter shows, and what to check:

  Panel 1: Scene-level convergence flag over time (0/1 step plot) plus a
           text readout of scene_version, stale, and source. Convergence
           should eventually settle at 1 and stay there once the scene is
           stable. If it flickers between 0/1, objects are still drifting
           (position/dimension) more than convergence.max_*_drift_m allows.

  Panel 2: Per-object confidence over time, one line per object_id. Check
           whether confidence climbs toward 1.0 and plateaus. If it plateaus
           BELOW convergence.min_object_confidence (default 0.60), that
           object will block convergence forever -- look at whether it's
           stuck in a lifecycle state that caps confidence (see Panel 3).

  Panel 3: Per-object lifecycle state over time (step plot, one line per
           object_id, y-axis = TENTATIVE/CONFIRMED/OCCLUDED/STALE). Healthy
           objects go TENTATIVE -> CONFIRMED and stay there. An object that
           oscillates between CONFIRMED and OCCLUDED usually means the
           one-to-one assignment gate (tracking.assignment_position_gate_m)
           is too tight for the object's actual frame-to-frame jitter, or
           the object is genuinely intermittently occluded.

  Panel 4 (text): live summary -- for the object with the LOWEST current
           confidence, prints its confidence, lifecycle state, and which
           convergence sub-check is currently failing for it (as best this
           plotter can infer from the published fields alone; the exact
           gating logic lives in tabletop_perception_node.cpp::
           evaluateConvergence()).

Usage:
    ros2 run triago_perception perception_convergence_plotter.py
    # or, if not installed:
    python3 perception_convergence_plotter.py
"""

import threading
import time
from collections import deque, defaultdict

import rclpy
from rclpy.node import Node

from triago_perception_msgs.msg import PerceivedScene, PerceivedObject

import matplotlib.pyplot as plt
import matplotlib.animation as animation

TOPIC_TRACKED_SCENE = "/perception/tracked_scene"

WINDOW_SECONDS = 30.0
MAX_POINTS = 4000

LIFECYCLE_NAMES = {
    PerceivedObject.STATE_TENTATIVE: "TENTATIVE",
    PerceivedObject.STATE_CONFIRMED: "CONFIRMED",
    PerceivedObject.STATE_OCCLUDED: "OCCLUDED",
    PerceivedObject.STATE_STALE: "STALE",
}

# A small, stable color cycle so a given object_id keeps the same color
# across the whole run (matplotlib's default cycler would reassign colors
# as lines are added/removed, which is confusing when tracks come and go).
_COLOR_CYCLE = [
    "tab:red", "tab:blue", "tab:green", "tab:orange", "tab:purple",
    "tab:brown", "tab:pink", "tab:gray", "tab:olive", "tab:cyan",
]


class ConvergencePlotter(Node):
    def __init__(self):
        super().__init__("perception_convergence_plotter")

        self._lock = threading.Lock()
        self.t0 = time.monotonic()

        self.converged_series = deque(maxlen=MAX_POINTS)  # (t, 0/1)
        self.scene_meta = {"scene_version": 0, "stale": False, "source": "?"}

        # object_id -> deque[(t, confidence)]
        self.confidence_series = defaultdict(lambda: deque(maxlen=MAX_POINTS))
        # object_id -> deque[(t, lifecycle_state)]
        self.lifecycle_series = defaultdict(lambda: deque(maxlen=MAX_POINTS))
        # object_id -> assigned color index (stable across the run)
        self.color_index = {}
        self._next_color = 0

        # Latest full snapshot of objects, for the text panel.
        self.latest_objects = []

        self.create_subscription(
            PerceivedScene, TOPIC_TRACKED_SCENE, self.scene_cb, 10)

        self.get_logger().info(
            "Perception convergence plotter initialized. Waiting for "
            f"{TOPIC_TRACKED_SCENE} ...")

    def now(self) -> float:
        return time.monotonic() - self.t0

    def color_for(self, object_id: str) -> str:
        if object_id not in self.color_index:
            self.color_index[object_id] = self._next_color % len(_COLOR_CYCLE)
            self._next_color += 1
        return _COLOR_CYCLE[self.color_index[object_id]]

    def scene_cb(self, msg: PerceivedScene):
        t = self.now()
        with self._lock:
            self.converged_series.append((t, 1 if msg.converged else 0))
            self.scene_meta = {
                "scene_version": msg.scene_version,
                "stale": msg.stale,
                "source": msg.source,
            }
            seen_ids = set()
            for obj in msg.objects:
                seen_ids.add(obj.object_id)
                self.confidence_series[obj.object_id].append((t, obj.confidence))
                self.lifecycle_series[obj.object_id].append((t, obj.lifecycle_state))
            self.latest_objects = [
                (o.object_id, o.confidence, o.lifecycle_state) for o in msg.objects
            ]
            # Drop bookkeeping for object_ids that disappeared a while ago,
            # so the legend doesn't grow forever over a long session.
            stale_ids = [
                oid for oid in self.confidence_series
                if oid not in seen_ids
                and self.confidence_series[oid]
                and t - self.confidence_series[oid][-1][0] > WINDOW_SECONDS * 2
            ]
            for oid in stale_ids:
                del self.confidence_series[oid]
                del self.lifecycle_series[oid]

    def snapshot(self):
        with self._lock:
            return {
                "converged": list(self.converged_series),
                "meta": dict(self.scene_meta),
                "confidence": {k: list(v) for k, v in self.confidence_series.items()},
                "lifecycle": {k: list(v) for k, v in self.lifecycle_series.items()},
                "latest_objects": list(self.latest_objects),
            }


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


def update(_frame, node, axes, artists):
    snap = node.snapshot()
    t_now = node.now()
    _autoscale_x(axes[:3], t_now)

    # --- Panel 1: convergence flag -------------------------------------------
    tc, vc = _split(snap["converged"])
    artists["converged_line"].set_data(tc, vc)
    axes[0].set_ylim(-0.2, 1.2)
    meta = snap["meta"]
    artists["meta_text"].set_text(
        f"scene_version={meta['scene_version']}   stale={meta['stale']}   "
        f"source={meta['source']}")

    # --- Panel 2: per-object confidence ---------------------------------------
    for object_id, series in snap["confidence"].items():
        if object_id not in artists["confidence_lines"]:
            (line,) = axes[1].plot(
                [], [], label=object_id, color=node.color_for(object_id))
            artists["confidence_lines"][object_id] = line
        t, v = _split(series)
        artists["confidence_lines"][object_id].set_data(t, v)
    # Remove lines for objects no longer tracked at all.
    for object_id in list(artists["confidence_lines"].keys()):
        if object_id not in snap["confidence"]:
            artists["confidence_lines"][object_id].remove()
            del artists["confidence_lines"][object_id]
    if artists["confidence_lines"]:
        axes[1].legend(loc="lower right", fontsize=7, ncol=2)
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].axhline(0.60, color="black", linestyle="--", linewidth=1, alpha=0.6)

    # --- Panel 3: per-object lifecycle state ----------------------------------
    for object_id, series in snap["lifecycle"].items():
        if object_id not in artists["lifecycle_lines"]:
            (line,) = axes[2].plot(
                [], [], label=object_id, color=node.color_for(object_id),
                drawstyle="steps-post", marker=".", markersize=3)
            artists["lifecycle_lines"][object_id] = line
        t, v = _split(series)
        artists["lifecycle_lines"][object_id].set_data(t, v)
    for object_id in list(artists["lifecycle_lines"].keys()):
        if object_id not in snap["lifecycle"]:
            artists["lifecycle_lines"][object_id].remove()
            del artists["lifecycle_lines"][object_id]
    axes[2].set_ylim(-0.5, 3.5)

    # --- Panel 4: text summary for the lowest-confidence object --------------
    latest = snap["latest_objects"]
    if latest:
        worst = min(latest, key=lambda o: o[1])
        oid, conf, life = worst
        life_name = LIFECYCLE_NAMES.get(life, f"UNKNOWN({life})")
        hint = ""
        if life == PerceivedObject.STATE_TENTATIVE:
            hint = "Not yet CONFIRMED -- needs tracking.confirmation_hits consecutive detections."
        elif conf < 0.60:
            hint = "Confidence below convergence.min_object_confidence (0.60 default)."
        else:
            hint = "Meets confidence threshold; check position/dimension drift instead."
        summary = (
            f"Lowest-confidence object right now:\n"
            f"  object_id   = {oid}\n"
            f"  confidence  = {conf:.3f}  (threshold: 0.60)\n"
            f"  lifecycle   = {life_name}\n"
            f"  hint        = {hint}\n\n"
            f"All tracked objects ({len(latest)}):\n" +
            "\n".join(
                f"  {o[0]:<16s} conf={o[1]:.3f}  "
                f"state={LIFECYCLE_NAMES.get(o[2], o[2])}"
                for o in sorted(latest, key=lambda o: o[0])
            )
        )
    else:
        summary = "No objects currently tracked."
    artists["summary_text"].set_text(summary)

    return []


def main(args=None):
    rclpy.init(args=args)
    node = ConvergencePlotter()

    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    fig = plt.figure(figsize=(11, 11))
    fig.canvas.manager.set_window_title(
        "Triago Perception - Convergence / Confidence / Lifecycle")
    gs = fig.add_gridspec(4, 1, height_ratios=[1, 2, 2, 2.5])
    ax0 = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1], sharex=ax0)
    ax2 = fig.add_subplot(gs[2], sharex=ax0)
    ax3 = fig.add_subplot(gs[3])
    axes = [ax0, ax1, ax2, ax3]

    artists = {"confidence_lines": {}, "lifecycle_lines": {}}

    ax0.set_title("Scene convergence flag (1 = converged, world_snapshot publishing)")
    ax0.set_ylabel("converged")
    (artists["converged_line"],) = ax0.plot([], [], color="darkgreen", drawstyle="steps-post")
    ax0.grid(True, linestyle="--", alpha=0.5)
    artists["meta_text"] = ax0.text(
        0.99, 0.5, "", transform=ax0.transAxes, ha="right", va="center",
        family="monospace", fontsize=8)

    ax1.set_title("Per-object confidence (dashed line = convergence.min_object_confidence)")
    ax1.set_ylabel("confidence")
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.set_title("Per-object lifecycle state (0=TENTATIVE 1=CONFIRMED 2=OCCLUDED 3=STALE)")
    ax2.set_ylabel("state")
    ax2.set_xlabel("Time (s)")
    ax2.set_yticks([0, 1, 2, 3])
    ax2.set_yticklabels(["TENTATIVE", "CONFIRMED", "OCCLUDED", "STALE"])
    ax2.grid(True, linestyle="--", alpha=0.5)

    ax3.set_title("Live summary")
    ax3.axis("off")
    artists["summary_text"] = ax3.text(
        0.02, 0.98, "", va="top", ha="left", family="monospace", fontsize=9,
        transform=ax3.transAxes)

    plt.tight_layout()

    _ani = animation.FuncAnimation(
        fig, update, fargs=(node, axes, artists),
        interval=200, blit=False, cache_frame_data=False)

    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
