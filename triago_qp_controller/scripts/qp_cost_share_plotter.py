#!/usr/bin/env python3
"""Live plotter for QP objective-term contribution shares.

The preferred input is /qp_debug/cost_terms with this Float64MultiArray layout:
    [velocity, posture, clf_pos_slack, clf_rot_slack, vision_slack, damping]

Until that exact topic is available, the node falls back to the existing QP debug and
command topics and estimates the observable terms from the same weights used in
triago_qp_controller::QPControllerNode::initCasadiSolver(). The fallback cannot
recover the null-space posture/manipulability reference term because that reference
is internal to the controller unless it is explicitly published.
"""

from collections import deque
import math
import time

import matplotlib.pyplot as plt
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray


class QPCostSharePlotter(Node):
    """Subscribe to QP cost debug data and render live contribution shares."""

    EXACT_LABELS = [
        "velocity",
        "posture",
        "CLF pos slack",
        "CLF rot slack",
        "vision slack",
        "damping",
    ]

    FALLBACK_LABELS = [
        "velocity",
        "CLF pos slack",
        "CLF rot slack",
        "vision slack",
        "damping",
    ]

    def __init__(self):
        super().__init__("qp_cost_share_plotter")

        self.declare_parameter("cost_terms_topic", "/qp_debug/cost_terms")
        self.declare_parameter("head_cmd_topic", "/arm_head_joint_space_controller_vel/joint_velocity_cmd")
        self.declare_parameter("left_cmd_topic", "/arm_left_joint_space_controller_vel/joint_velocity_cmd")
        self.declare_parameter("right_cmd_topic", "/arm_right_joint_space_controller_vel/joint_velocity_cmd")
        self.declare_parameter("slack_topic", "/qp_debug/slack_scalar")
        self.declare_parameter("slack_vision_topic", "/qp_debug/slack_vision")

        self.declare_parameter("window_seconds", 30.0)
        self.declare_parameter("plot_rate_hz", 10.0)

        # Mirror the objective weights in qp_controller.cpp.
        self.declare_parameter("weight_vel", 5.0)
        self.declare_parameter("weight_posture", 1.0)  # shown only with exact topic
        self.declare_parameter("weight_damping", 1.0)
        self.declare_parameter("weight_slack_pos", 10000.0)
        self.declare_parameter("weight_slack_rot", 5000.0)
        self.declare_parameter("weight_vis_slack", 100.0)

        self.window_seconds = float(self.get_parameter("window_seconds").value)
        self.plot_period = 1.0 / max(float(self.get_parameter("plot_rate_hz").value), 1e-6)

        self.weight_vel = float(self.get_parameter("weight_vel").value)
        self.weight_damping = float(self.get_parameter("weight_damping").value)
        self.weight_slack_pos = float(self.get_parameter("weight_slack_pos").value)
        self.weight_slack_rot = float(self.get_parameter("weight_slack_rot").value)
        self.weight_vis_slack = float(self.get_parameter("weight_vis_slack").value)

        self.history = deque()
        self.last_plot_time = 0.0
        self.t0 = time.monotonic()
        self.exact_mode = False
        self.last_exact_time = None
        self.last_warn_time = 0.0

        self.head_cmd = None
        self.left_cmd = None
        self.right_cmd = None
        self.prev_u = None
        self.slack = None
        self.slack_vis = np.zeros(2, dtype=float)

        self.create_subscription(
            Float64MultiArray,
            str(self.get_parameter("cost_terms_topic").value),
            self.cost_terms_callback,
            10,
        )
        self.create_subscription(
            Float64MultiArray,
            str(self.get_parameter("head_cmd_topic").value),
            lambda msg: self._cmd_callback("head", msg),
            10,
        )
        self.create_subscription(
            Float64MultiArray,
            str(self.get_parameter("left_cmd_topic").value),
            lambda msg: self._cmd_callback("left", msg),
            10,
        )
        self.create_subscription(
            Float64MultiArray,
            str(self.get_parameter("right_cmd_topic").value),
            lambda msg: self._cmd_callback("right", msg),
            10,
        )
        self.create_subscription(
            Float64MultiArray,
            str(self.get_parameter("slack_topic").value),
            self.slack_callback,
            10,
        )
        self.create_subscription(
            Float64MultiArray,
            str(self.get_parameter("slack_vision_topic").value),
            self.slack_vision_callback,
            10,
        )

        self.fig, (self.share_ax, self.value_ax) = plt.subplots(2, 1, figsize=(11, 8))
        self.fig.canvas.manager.set_window_title("TRIAGO QP cost contribution shares")
        plt.ion()
        self.get_logger().info(
            "QP cost share plotter ready. Exact mode waits for /qp_debug/cost_terms; "
            "fallback mode uses command and slack topics."
        )

    def cost_terms_callback(self, msg):
        data = np.asarray(msg.data, dtype=float)
        if data.size < len(self.EXACT_LABELS):
            self.get_logger().warn(
                f"Ignoring cost_terms message with {data.size} values; expected at least {len(self.EXACT_LABELS)}."
            )
            return

        terms = self._sanitize_terms(data[: len(self.EXACT_LABELS)])
        self.exact_mode = True
        self.last_exact_time = time.monotonic()
        self._append_sample(self.EXACT_LABELS, terms, exact=True)

    def _cmd_callback(self, arm, msg):
        data = np.asarray(msg.data, dtype=float)
        if arm == "head":
            self.head_cmd = data
        elif arm == "left":
            self.left_cmd = data
        elif arm == "right":
            self.right_cmd = data

    def slack_callback(self, msg):
        data = np.asarray(msg.data, dtype=float)
        if data.size >= 4:
            self.slack = data[:4]

    def slack_vision_callback(self, msg):
        data = np.asarray(msg.data, dtype=float)
        if data.size >= 2:
            self.slack_vis = data[:2]

    @staticmethod
    def _sanitize_terms(values):
        values = np.asarray(values, dtype=float)
        values[~np.isfinite(values)] = 0.0
        values = np.maximum(values, 0.0)
        return values

    def _append_sample(self, labels, terms, exact):
        now = time.monotonic()
        rel_t = now - self.t0
        terms = self._sanitize_terms(terms)
        total = float(np.sum(terms))
        shares = np.zeros_like(terms) if total <= 1e-12 else 100.0 * terms / total
        self.history.append({"t": rel_t, "labels": list(labels), "terms": terms, "shares": shares, "exact": exact})
        while self.history and rel_t - self.history[0]["t"] > self.window_seconds:
            self.history.popleft()

    def _sample_fallback_if_ready(self):
        if self.exact_mode and self.last_exact_time is not None:
            # If the exact stream is active, do not mix fallback samples into the plot.
            if time.monotonic() - self.last_exact_time < 2.0:
                return

        if self.head_cmd is None or self.left_cmd is None or self.right_cmd is None or self.slack is None:
            return

        u = np.concatenate((self.head_cmd, self.left_cmd, self.right_cmd))
        if u.size == 0:
            return

        if self.prev_u is None or self.prev_u.size != u.size:
            self.prev_u = np.copy(u)

        delta_pos_left, delta_rot_left, delta_pos_right, delta_rot_right = self.slack[:4]
        vel_term = 0.5 * self.weight_vel * float(np.dot(u, u))
        slack_pos_term = 0.5 * self.weight_slack_pos * float(delta_pos_left**2 + delta_pos_right**2)
        slack_rot_term = 0.5 * self.weight_slack_rot * float(delta_rot_left**2 + delta_rot_right**2)
        vision_term = 0.5 * self.weight_vis_slack * float(np.dot(self.slack_vis, self.slack_vis))
        damping_term = 0.5 * self.weight_damping * float(np.dot(u - self.prev_u, u - self.prev_u))

        terms = np.array([vel_term, slack_pos_term, slack_rot_term, vision_term, damping_term], dtype=float)
        self._append_sample(self.FALLBACK_LABELS, terms, exact=False)
        self.prev_u = np.copy(u)

        now = time.monotonic()
        if now - self.last_warn_time > 10.0:
            self.get_logger().warn(
                "Using fallback observable terms. The posture/manipulability reference contribution is unavailable "
                "unless the controller publishes /qp_debug/cost_terms."
            )
            self.last_warn_time = now

    def update_plot(self):
        now = time.monotonic()
        if now - self.last_plot_time < self.plot_period:
            return
        self.last_plot_time = now

        self._sample_fallback_if_ready()
        if not self.history:
            return

        latest = self.history[-1]
        labels = latest["labels"]
        times = np.array([sample["t"] for sample in self.history if sample["labels"] == labels])
        share_rows = np.array([sample["shares"] for sample in self.history if sample["labels"] == labels])
        latest_terms = latest["terms"]
        latest_shares = latest["shares"]

        self.share_ax.clear()
        self.value_ax.clear()

        if times.size > 0 and share_rows.size > 0:
            self.share_ax.stackplot(times, share_rows.T, labels=labels, alpha=0.85)
        self.share_ax.set_ylim(0.0, 100.0)
        self.share_ax.set_ylabel("objective share [%]")
        self.share_ax.set_xlabel("time [s]")
        self.share_ax.grid(True, alpha=0.3)
        self.share_ax.legend(loc="upper left", ncol=3, fontsize=8)

        mode = "exact /qp_debug/cost_terms" if latest["exact"] else "fallback observable terms"
        total = float(np.sum(latest_terms))
        title = f"QP objective contribution shares — {mode} — total cost {total:.3e}"
        if not latest["exact"]:
            title += " (posture term unavailable)"
        self.share_ax.set_title(title)

        x = np.arange(len(labels))
        self.value_ax.bar(x, latest_terms)
        self.value_ax.set_xticks(x)
        self.value_ax.set_xticklabels(labels, rotation=25, ha="right")
        self.value_ax.set_ylabel("weighted cost term")
        self.value_ax.grid(True, axis="y", alpha=0.3)

        for idx, (term, share) in enumerate(zip(latest_terms, latest_shares)):
            if math.isfinite(term):
                self.value_ax.text(idx, term, f"{share:.1f}%", ha="center", va="bottom", fontsize=8)

        self.fig.tight_layout()
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()


def main(args=None):
    rclpy.init(args=args)
    node = QPCostSharePlotter()
    try:
        while rclpy.ok() and plt.fignum_exists(node.fig.number):
            rclpy.spin_once(node, timeout_sec=0.01)
            node.update_plot()
            plt.pause(0.001)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
