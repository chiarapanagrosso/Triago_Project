#!/usr/bin/env python3
"""
gripper_grasp_plotter.py - Live dashboard for the real-hardware gripper grasp.

Subscribes to ``/gripper_grasp/status`` published by RealGripperController and
shows, per arm, what the incremental contact-stopped closure is doing AND which
condition would (or did) trigger a grasp:

  * BLOCKED / following-error path  -> trips when the following error
    |commanded - measured| rises ABOVE its threshold while the finger has not
    started moving (object blocking from the very start).
  * STALL / no-progress path        -> trips when the finger, after it started
    moving, advances LESS than the progress floor over the stall window
    (it pressed on something and stopped).

The status message (std_msgs/Float64MultiArray) carries:
    data = [state, commanded, measured, following_error,
            following_error_threshold, finger_progress, progress_floor,
            has_moved, trigger_reason, side]
    state         : 0 OPEN, 1 CLOSING, 2 HOLDING, 3 GRASPED, 4 CLOSED
    trigger_reason: 0 none, 1 STALL, 2 BLOCKED(error), 3 EFFORT
    side          : 0 left, 1 right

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
REASON_NAME = {0: "", 1: "STALL", 2: "ERROR", 3: "EFFORT"}
REASON_COLOR = {1: "tab:blue", 2: "tab:red", 3: "tab:purple"}


class GripperGraspPlotter(Node):
    def __init__(self):
        super().__init__("gripper_grasp_plotter")
        self.lock = threading.Lock()
        self.t0 = time.monotonic()
        self._announced = False
        self._warned_short = False

        keys = ("t", "commanded", "measured", "error", "error_thr",
                "progress", "progress_floor", "has_moved", "state", "reason")
        self.data = {side: {k: deque(maxlen=MAXLEN) for k in keys}
                     for side in ("left", "right")}
        self.create_subscription(Float64MultiArray, TOPIC, self._cb, 10)
        self.get_logger().info(f"Gripper grasp plotter listening on {TOPIC}.")

    def now(self):
        return time.monotonic() - self.t0

    def _cb(self, msg: Float64MultiArray):
        n = len(msg.data)
        if not self._announced:
            self._announced = True
            self.get_logger().info(f"Receiving {TOPIC} with {n} fields.")
        if n < 10:
            if not self._warned_short:
                self._warned_short = True
                self.get_logger().warn(
                    f"{TOPIC} has {n} fields (<10): the running target_manager is "
                    "an older build. Rebuild and RESTART it to get the full "
                    "diagnostic status, otherwise the plots stay empty.")
            return
        side = "right" if msg.data[9] >= 0.5 else "left"
        d = self.data[side]
        with self.lock:
            d["t"].append(self.now())
            d["state"].append(msg.data[0])
            d["commanded"].append(msg.data[1])
            d["measured"].append(msg.data[2])
            d["error"].append(msg.data[3])
            d["error_thr"].append(msg.data[4])
            d["progress"].append(msg.data[5])
            d["progress_floor"].append(msg.data[6])
            d["has_moved"].append(msg.data[7])
            d["reason"].append(msg.data[8])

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

    fig, axs = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
    fig.canvas.manager.set_window_title("TRIAGo - Gripper Grasp Status")

    lines = {}
    sig2_axes = {}        # twin axes for the finger-progress signal
    state_text = {}
    for row, side in enumerate(("left", "right")):
        ax_pos = axs[row, 0]
        ax_sig = axs[row, 1]

        # --- Position panel -------------------------------------------------
        ax_pos.set_title(f"{side} finger position")
        ax_pos.set_ylabel("joint units")
        ax_pos.grid(True, linestyle="--", alpha=0.5)
        lines[(side, "commanded")], = ax_pos.plot([], [], color="tab:blue", label="commanded")
        lines[(side, "measured")], = ax_pos.plot([], [], color="tab:green", label="measured")
        ax_pos.legend(loc="upper left", fontsize=8)
        state_text[side] = ax_pos.text(
            0.98, 0.95, "", transform=ax_pos.transAxes, ha="right", va="top",
            fontsize=12, fontweight="bold",
            bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.85))

        # --- Contact-signal panel: the TWO trigger conditions ---------------
        # Left axis: following error (BLOCKED trips when it goes ABOVE thr).
        ax_sig.set_title(f"{side} contact conditions")
        ax_sig.set_ylabel("following error [joint units]", color="tab:red")
        ax_sig.tick_params(axis="y", labelcolor="tab:red")
        ax_sig.grid(True, linestyle="--", alpha=0.5)
        lines[(side, "error")], = ax_sig.plot([], [], color="tab:red", label="following error")
        lines[(side, "error_thr")], = ax_sig.plot(
            [], [], color="tab:red", linestyle="--", label="error thr (BLOCKED if above)")
        ax_sig.legend(loc="upper left", fontsize=7)

        # Right axis: finger progress over the window (STALL trips when it goes
        # BELOW the floor, once the finger has started moving).
        ax_sig2 = ax_sig.twinx()
        sig2_axes[side] = ax_sig2
        ax_sig2.set_ylabel("finger progress / window [joint units]", color="tab:blue")
        ax_sig2.tick_params(axis="y", labelcolor="tab:blue")
        lines[(side, "progress")], = ax_sig2.plot([], [], color="tab:blue", label="finger progress")
        lines[(side, "progress_floor")], = ax_sig2.plot(
            [], [], color="tab:blue", linestyle="--", label="progress floor (STALL if below)")
        ax_sig2.legend(loc="upper right", fontsize=7)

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
            lines[(side, "error_thr")].set_data(t, d["error_thr"])
            lines[(side, "progress")].set_data(t, d["progress"])
            lines[(side, "progress_floor")].set_data(t, d["progress_floor"])

            ax_pos = axs[row, 0]
            ax_sig = axs[row, 1]
            ax_sig2 = sig2_axes[side]
            ax_pos.set_xlim(lo, now_t + 1)
            ax_sig.set_xlim(lo, now_t + 1)

            pos_vals = _finite(d["commanded"]) + _finite(d["measured"])
            if pos_vals:
                lo_v, hi_v = min(pos_vals), max(pos_vals)
                pad = max((hi_v - lo_v) * 0.1, 0.02)
                ax_pos.set_ylim(lo_v - pad, hi_v + pad)

            err_vals = _finite(d["error"]) + _finite(d["error_thr"])
            if err_vals:
                ax_sig.set_ylim(0.0, max(err_vals) * 1.2 + 1e-6)
            prog_vals = _finite(d["progress"]) + _finite(d["progress_floor"])
            if prog_vals:
                ax_sig2.set_ylim(min(0.0, min(prog_vals)), max(prog_vals) * 1.2 + 1e-6)

            # State + trigger-reason badge.
            if d["state"]:
                code = int(round(d["state"][-1]))
                label = STATE_NAME.get(code, "?")
                color = STATE_COLOR.get(code, "black")
                reason = int(round(d["reason"][-1])) if d["reason"] else 0
                if code == 3 and reason in REASON_NAME and REASON_NAME[reason]:
                    label = f"GRASPED via {REASON_NAME[reason]}"
                    color = REASON_COLOR.get(reason, color)
                state_text[side].set_text(label)
                state_text[side].set_color(color)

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
