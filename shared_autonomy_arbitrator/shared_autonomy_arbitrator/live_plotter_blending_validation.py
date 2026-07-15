#!/usr/bin/env python3

"""
live_plotter_blending_validation.py

Comprehensive live plotter for validating the shared-autonomy blending policy.
Visualizes the convex combination v_cmd = alpha*v_prodmp + (1-alpha)*v_human in
both time-series and 3D vector form.

Layout:
  Row 1 (2 subplots): Authority allocation alpha_lin and alpha_ang as animated
         vertical bars moving between HUMAN (0, blue) and ROBOT (1, red).

  Row 2 (3 subplots): Time-series comparison of the three velocity signals
         per linear axis (X, Y, Z):
           - BLUE  : v_human (operator's commanded twist)
           - RED   : v_prodmp (ProDMP reference velocity at current phase)
           - GREEN : v_blended (the actual blended command = alpha*v_prodmp + (1-alpha)*v_human)

  Row 3 (1 subplot, 3D): Real-time 3D visualization of the convex combination.
         At each tick, three arrows from the origin show:
           - BLUE arrow  : v_human direction & magnitude
           - RED arrow   : v_prodmp direction & magnitude
           - GREEN arrow : v_blended (the resulting combination)
         The arrows let you see the geometric relationship: the green arrow
         always lies between the blue and red arrows (convex combination), and
         its closeness to either shows the current authority allocation.

Topics subscribed:
  /teleop/target_state/<arm>            (QpTarget) - human velocity (twist)
  /arbitrator/guidance_target/<arm>     (QpTarget) - ProDMP velocity (twist)
  /arbitrator/blended_reference/<arm>   (QpTarget) - blended velocity (twist)
  /arbitrator/<arm>/alpha_lin           (Float64)  - linear authority weight
  /arbitrator/<arm>/alpha_ang           (Float64)  - angular authority weight

Usage:
  ros2 run shared_autonomy_arbitrator live_plotter_blending_validation --ros-args \
      -p arm:=right

  # Or standalone:
  python3 live_plotter_blending_validation.py --arm right
"""
from __future__ import annotations

import argparse
import threading
from collections import deque

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 - needed for 3D projection

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64
from triago_qp_msgs.msg import QpTarget


# ---------------------------------------------------------------------------
# ROS 2 data collector node
# ---------------------------------------------------------------------------

class BlendingValidationCollector(Node):
    """Subscribes to the three velocity signals + alpha and stores history."""

    def __init__(self, arm: str, max_points: int = 500):
        super().__init__('live_plotter_blending_validation_node')
        self.arm = arm
        self.max_points = max_points

        # Latest values (for the 3D arrow plot)
        self.v_human = np.zeros(3)
        self.v_prodmp = np.zeros(3)
        self.v_blended = np.zeros(3)
        self.alpha_lin = 0.0
        self.alpha_ang = 0.0

        # Time-series deques (for the per-axis comparison plots)
        self.times = deque(maxlen=max_points)
        self.hist_v_human = deque(maxlen=max_points)    # each entry is (3,)
        self.hist_v_prodmp = deque(maxlen=max_points)
        self.hist_v_blended = deque(maxlen=max_points)
        self.hist_alpha_lin = deque(maxlen=max_points)
        self.hist_alpha_ang = deque(maxlen=max_points)

        self.start_time = self.get_clock().now().nanoseconds / 1e9

        # Subscriptions
        self.create_subscription(
            QpTarget, f'/teleop/target_state/{arm}',
            self._human_cb, 10)
        self.create_subscription(
            QpTarget, f'/arbitrator/guidance_target/{arm}',
            self._prodmp_cb, 10)
        self.create_subscription(
            QpTarget, f'/arbitrator/blended_reference/{arm}',
            self._blended_cb, 10)
        # Per-arm topics (single-arbitrator-dual-arm refactor): this
        # collector already has 'arm', so it reads THAT arm's authority
        # rather than the legacy unqualified topics.
        self.create_subscription(
            Float64, f'/arbitrator/{arm}/alpha_lin', self._alpha_lin_cb, 10)
        self.create_subscription(
            Float64, f'/arbitrator/{arm}/alpha_ang', self._alpha_ang_cb, 10)

        self.get_logger().info(
            f"Blending validation plotter collector ready (arm={arm}).")

    def _human_cb(self, msg: QpTarget):
        self.v_human = np.array([
            msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z])

    def _prodmp_cb(self, msg: QpTarget):
        self.v_prodmp = np.array([
            msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z])

    def _blended_cb(self, msg: QpTarget):
        self.v_blended = np.array([
            msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z])
        # Record a time-series snapshot on each blended update (it's the
        # fastest-updating signal at 200 Hz).
        t = (self.get_clock().now().nanoseconds / 1e9) - self.start_time
        self.times.append(t)
        self.hist_v_human.append(self.v_human.copy())
        self.hist_v_prodmp.append(self.v_prodmp.copy())
        self.hist_v_blended.append(self.v_blended.copy())
        self.hist_alpha_lin.append(self.alpha_lin)
        self.hist_alpha_ang.append(self.alpha_ang)

    def _alpha_lin_cb(self, msg: Float64):
        self.alpha_lin = msg.data

    def _alpha_ang_cb(self, msg: Float64):
        self.alpha_ang = msg.data


# ---------------------------------------------------------------------------
# Matplotlib helpers
# ---------------------------------------------------------------------------

def _alpha_to_color(alpha: float):
    """Interpolate bar color: blue (alpha=0, human) to red (alpha=1, robot)."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    blue = np.array([0.10, 0.35, 0.95])
    red = np.array([0.95, 0.30, 0.10])
    return tuple((1.0 - alpha) * blue + alpha * red)


def _draw_alpha_bar(ax, alpha_val: float, title: str):
    """Draw an authority-allocation bar (vertical, 0=human to 1=robot)."""
    ax.cla()
    ax.set_ylim(0.0, 1.0)
    ax.set_xlim(-0.8, 0.8)
    ax.set_xticks([])
    ax.set_title(title, fontsize=10, fontweight='bold')
    ax.axhline(0.0, color='blue', linestyle='--', linewidth=0.8)
    ax.axhline(0.5, color='gray', linestyle=':', linewidth=0.8)
    ax.axhline(1.0, color='red', linestyle='--', linewidth=0.8)
    ax.text(-0.95, 0.0, "HUMAN", va='center', ha='right', fontsize=8, color='blue')
    ax.text(-0.95, 1.0, "ROBOT", va='center', ha='right', fontsize=8, color='red')
    val = float(np.clip(alpha_val, 0.0, 1.0))
    ax.bar([0.0], [val], width=0.5, color=_alpha_to_color(val), edgecolor='black',
           linewidth=0.5)
    ax.text(0.0, val + 0.04, f"{val:.3f}", ha='center', fontsize=10, fontweight='bold')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Live plotter for blending policy validation (velocity vectors + alpha).')
    parser.add_argument('--arm', type=str, default='right',
                        help="Which arm to visualize (default: right)")
    parser.add_argument('--max-points', type=int, default=400,
                        help="Sliding window size for time-series")
    parser.add_argument('--arrow-scale', type=float, default=1.0,
                        help="Scale factor for 3D arrows (increase if arrows too small)")
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # ROS 2 setup
    # ------------------------------------------------------------------
    rclpy.init()
    ros_node = BlendingValidationCollector(arm=args.arm, max_points=args.max_points)
    spin_thread = threading.Thread(target=rclpy.spin, args=(ros_node,), daemon=True)
    spin_thread.start()

    # ------------------------------------------------------------------
    # Matplotlib figure
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(16, 11), constrained_layout=True)
    fig.canvas.manager.set_window_title("Blending Policy Validation")

    gs = GridSpec(3, 4, figure=fig, height_ratios=[0.8, 1.5, 2.0])

    # Row 1: Alpha bars (position and orientation)
    ax_bar_lin = fig.add_subplot(gs[0, 0:2])
    ax_bar_ang = fig.add_subplot(gs[0, 2:4])

    # Row 2: Per-axis velocity comparison (X, Y, Z) + speed norms
    ax_vx = fig.add_subplot(gs[1, 0])
    ax_vy = fig.add_subplot(gs[1, 1])
    ax_vz = fig.add_subplot(gs[1, 2])
    ax_norms = fig.add_subplot(gs[1, 3])
    vel_axes = [ax_vx, ax_vy, ax_vz]
    dim_labels = ['X', 'Y', 'Z']

    for d, (ax, lbl) in enumerate(zip(vel_axes, dim_labels)):
        ax.set_title(f'Velocity {lbl}', fontsize=10)
        ax.set_xlabel('Time (s)', fontsize=8)
        ax.set_ylabel('m/s', fontsize=8)
        ax.grid(True, linestyle='--', alpha=0.4)

    ax_norms.set_title('Speed (norm)', fontsize=10)
    ax_norms.set_xlabel('Time (s)', fontsize=8)
    ax_norms.set_ylabel('m/s', fontsize=8)
    ax_norms.grid(True, linestyle='--', alpha=0.4)

    # Create empty line objects for each velocity signal per axis
    lines_human = []
    lines_prodmp = []
    lines_blended = []
    for ax in vel_axes:
        lh, = ax.plot([], [], 'b-', linewidth=1.2, alpha=0.8, label='v_human')
        lp, = ax.plot([], [], 'r-', linewidth=1.2, alpha=0.8, label='v_prodmp')
        lb, = ax.plot([], [], 'g-', linewidth=1.8, label='v_blended')
        lines_human.append(lh)
        lines_prodmp.append(lp)
        lines_blended.append(lb)
        ax.legend(loc='upper left', fontsize=7)

    # Norm lines
    ln_h, = ax_norms.plot([], [], 'b-', linewidth=1.2, alpha=0.8, label='||v_human||')
    ln_p, = ax_norms.plot([], [], 'r-', linewidth=1.2, alpha=0.8, label='||v_prodmp||')
    ln_b, = ax_norms.plot([], [], 'g-', linewidth=1.8, label='||v_blended||')
    ax_norms.legend(loc='upper left', fontsize=7)

    # Row 3: 3D vector visualization (the convex combination geometry)
    ax_3d = fig.add_subplot(gs[2, :], projection='3d')
    ax_3d.set_title('3D Velocity Vectors  (convex combination)', fontsize=11,
                    fontweight='bold')
    ax_3d.set_xlabel('Vx (m/s)')
    ax_3d.set_ylabel('Vy (m/s)')
    ax_3d.set_zlabel('Vz (m/s)')

    # ------------------------------------------------------------------
    # Animation update
    # ------------------------------------------------------------------
    arrow_scale = args.arrow_scale

    def update(frame):
        # ---- Row 1: alpha bars ----
        _draw_alpha_bar(ax_bar_lin, ros_node.alpha_lin,
                        f'alpha_lin = {ros_node.alpha_lin:.3f}')
        _draw_alpha_bar(ax_bar_ang, ros_node.alpha_ang,
                        f'alpha_ang = {ros_node.alpha_ang:.3f}')

        # ---- Row 2: time-series velocity comparison ----
        times = list(ros_node.times)
        n = len(times)
        if n >= 2:
            vh = np.array(list(ros_node.hist_v_human)[:n])    # (n,3)
            vp = np.array(list(ros_node.hist_v_prodmp)[:n])
            vb = np.array(list(ros_node.hist_v_blended)[:n])

            for d in range(3):
                lines_human[d].set_data(times, vh[:, d])
                lines_prodmp[d].set_data(times, vp[:, d])
                lines_blended[d].set_data(times, vb[:, d])
                vel_axes[d].set_xlim(times[0], times[-1] + 0.1)
                vel_axes[d].relim()
                vel_axes[d].autoscale_view(scalex=False, scaley=True)

            # Speed norms
            norm_h = np.linalg.norm(vh, axis=1)
            norm_p = np.linalg.norm(vp, axis=1)
            norm_b = np.linalg.norm(vb, axis=1)
            ln_h.set_data(times, norm_h)
            ln_p.set_data(times, norm_p)
            ln_b.set_data(times, norm_b)
            ax_norms.set_xlim(times[0], times[-1] + 0.1)
            ax_norms.relim()
            ax_norms.autoscale_view(scalex=False, scaley=True)

        # ---- Row 3: 3D arrows ----
        ax_3d.cla()
        ax_3d.set_title(
            f'3D Velocity Vectors   |   '
            f'alpha_lin={ros_node.alpha_lin:.2f}',
            fontsize=11, fontweight='bold')
        ax_3d.set_xlabel('Vx (m/s)')
        ax_3d.set_ylabel('Vy (m/s)')
        ax_3d.set_zlabel('Vz (m/s)')

        vh = ros_node.v_human * arrow_scale
        vp = ros_node.v_prodmp * arrow_scale
        vb = ros_node.v_blended * arrow_scale

        origin = [0, 0, 0]

        # Draw arrows from origin
        if np.linalg.norm(vh) > 1e-6:
            ax_3d.quiver(*origin, *vh, color='blue', linewidth=2.5,
                         arrow_length_ratio=0.12, label='v_human')
        if np.linalg.norm(vp) > 1e-6:
            ax_3d.quiver(*origin, *vp, color='red', linewidth=2.5,
                         arrow_length_ratio=0.12, label='v_prodmp')
        if np.linalg.norm(vb) > 1e-6:
            ax_3d.quiver(*origin, *vb, color='green', linewidth=3.0,
                         arrow_length_ratio=0.12, label='v_blended')

        # Draw the "interpolation arc" — a dashed line from v_human tip to
        # v_prodmp tip, showing the convex combination line the blend lives on.
        if np.linalg.norm(vh) > 1e-6 and np.linalg.norm(vp) > 1e-6:
            ax_3d.plot([vh[0], vp[0]], [vh[1], vp[1]], [vh[2], vp[2]],
                       'k--', linewidth=0.8, alpha=0.5)

        # Auto-scale the axes symmetrically
        all_pts = np.array([vh, vp, vb, [0, 0, 0]])
        max_val = max(np.abs(all_pts).max(), 0.01)
        ax_3d.set_xlim(-max_val, max_val)
        ax_3d.set_ylim(-max_val, max_val)
        ax_3d.set_zlim(-max_val, max_val)
        ax_3d.legend(loc='upper left', fontsize=9)

    # ------------------------------------------------------------------
    # Start animation
    # ------------------------------------------------------------------
    _ani = FuncAnimation(  # noqa: F841
        fig, update, interval=80, blit=False, cache_frame_data=False)

    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        ros_node.get_logger().info("Shutting down blending validation plotter...")
        ros_node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
