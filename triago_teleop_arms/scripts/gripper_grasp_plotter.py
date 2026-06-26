#!/usr/bin/env python3
"""
gripper_grasp_plotter.py - Live dashboard for the real-hardware gripper grasp.

Subscribes to ``/gripper_grasp/status`` published by RealGripperController and
visualises, per arm, what the incremental effort-/stall-based closure is doing.
It is the tuning companion for the real grasp: you watch the commanded vs.
measured finger position and the contact signal to pick good thresholds.

The status message is a std_msgs/Float64MultiArray with:
    data = [state, commanded, measured, following_error, effort,
            stall_threshold, effort_threshold, side]
    state : 0 OPEN, 1 CLOSING, 2 HOLDING, 3 GRASPED, 4 CLOSED
    side  : 0 left, 1 right

PLOTS (2 rows = left/right arm, 2 cols):
    col 0  commanded vs measured finger position [joint units]
    col 1  contact signal: following error vs the stall threshold
           (and effort vs its threshold when the robot exposes effort)

RUN:  ros2 run triago_teleop_arms gripper_grasp_plotter.py
      python3 gripper_grasp_plotter.py
"""

import threading
import time
from collections import deque

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation

TOPIC = "/gripper_grasp/status"
WINDOW_S = 30.0
MAXLEN = 4000

STATE_NAME = {0: "OPEN", 1: "CLOSING", 2: "HOLDING", 3: "GRASPED", 4: "CLOSED"}
STATE_COLOR = {0: "tab:gray", 1: "tab:orange", 2: "gold",
               3: "tab:green", 4: "tab:red"}


class GripperGraspPlotter(Node):
    def __init__(self):
        super().__init__("gripper_grasp_plotter")
        self.lock = threading.Lock()
        self.t0 = time.monotonic()

        # Per-side ring buffers.
        self.data = {
            side: {k: deque(maxlen=MAXLEN)
                   for k in ("t", "commanded", "measured", "error",
                             "effort", "stall_thr", "effort_thr", "state")}
            for side in ("left", "right")
        }
        self.create_subscription(Float64MultiArray, TOPIC, self._cb, 10)
        self.get_logger().info(f"Gripper grasp plotter listening on {TOPIC}.")

    def now(self):
        return time.monotonic() - self.t0

    def _cb(self, msg: Float64MultiArray):
        if len(msg.data) < 8:
            return
        side = "right" if msg.data[7] >= 0.5 else "left"
        t = self.now()
        d = self.data[side]
        with self.lock:
            d["t"].append(t)
            d["state"].append(msg.data[0])
            d["commanded"].append(msg.data[1])
            d["measured"].append(msg.data[2])
            d["error"].append(msg.data[3])
            d["effort"].append(msg.data[4])
            d["stall_thr"].append(msg.data[5])
            d["effort_thr"].append(msg.data[6])

    def snapshot(self):
        with self.lock:
            return {side: {k: list(v) for k, v in self.data[side].items()}
                    for side in ("left", "right")}


def _finite(values):
    return [v for v in values if v == v]  # drop NaN


def main():
    rclpy.init()
    node = GripperGraspPlotter()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

    fig, axs = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    fig.canvas.manager.set_window_title("TRIAGo - Gripper Grasp Status")

    lines = {}
    state_text = {}
    for row, side in enumerate(("left", "right")):
        ax_pos = axs[row, 0]
        ax_sig = axs[row, 1]
        ax_pos.set_title(f"{side} finger position")
        ax_pos.set_ylabel("joint units")
        ax_pos.grid(True, linestyle="--", alpha=0.5)
        lines[(side, "commanded")], = ax_pos.plot([], [], color="tab:blue", label="commanded")
        lines[(side, "measured")], = ax_pos.plot([], [], color="tab:green", label="measured")
        ax_pos.legend(loc="upper left", fontsize=8)
        state_text[side] = ax_pos.text(
            0.98, 0.95, "", transform=ax_pos.transAxes, ha="right", va="top",
            fontsize=11, fontweight="bold",
            bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.8))

        ax_sig.set_title(f"{side} contact signal")
        ax_sig.set_ylabel("following error")
        ax_sig.grid(True, linestyle="--", alpha=0.5)
        lines[(side, "error")], = ax_sig.plot([], [], color="tab:purple", label="following error")
        lines[(side, "stall_thr")], = ax_sig.plot(
            [], [], color="tab:red", linestyle="--", label="stall threshold")
        lines[(side, "effort")], = ax_sig.plot(
            [], [], color="tab:orange", label="effort (if any)")
        ax_sig.legend(loc="upper left", fontsize=8)

    axs[1, 0].set_xlabel("time [s]")
    axs[1, 1].set_xlabel("time [s]")
    fig.tight_layout()

    def update(_frame):
        snap = node.snapshot()
        now_t = node.now()
        lo = max(0.0, now_t - WINDOW_S)

        for row, side in enumerate(("left", "right")):
            d = snap[side]
            t = d["t"]
            lines[(side, "commanded")].set_data(t, d["commanded"])
            lines[(side, "measured")].set_data(t, d["measured"])
            lines[(side, "error")].set_data(t, d["error"])
            lines[(side, "stall_thr")].set_data(t, d["stall_thr"])
            # Effort only if the robot actually reports it (else all-NaN).
            if _finite(d["effort"]):
                lines[(side, "effort")].set_data(t, d["effort"])
            else:
                lines[(side, "effort")].set_data([], [])

            ax_pos = axs[row, 0]
            ax_sig = axs[row, 1]
            ax_pos.set_xlim(lo, now_t + 1)
            ax_sig.set_xlim(lo, now_t + 1)

            pos_vals = _finite(d["commanded"]) + _finite(d["measured"])
            if pos_vals:
                lo_v, hi_v = min(pos_vals), max(pos_vals)
                pad = max((hi_v - lo_v) * 0.1, 0.02)
                ax_pos.set_ylim(lo_v - pad, hi_v + pad)
            sig_vals = _finite(d["error"]) + _finite(d["stall_thr"]) + _finite(d["effort"])
            if sig_vals:
                hi_v = max(sig_vals)
                ax_sig.set_ylim(-0.05 * hi_v if hi_v > 0 else -0.01, hi_v * 1.2 + 1e-6)

            # Current state badge.
            if d["state"]:
                code = int(round(d["state"][-1]))
                state_text[side].set_text(STATE_NAME.get(code, "?"))
                state_text[side].set_color(STATE_COLOR.get(code, "black"))

        return []

    _ani = animation.FuncAnimation(
        fig, update, interval=100, blit=False, cache_frame_data=False)

    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
