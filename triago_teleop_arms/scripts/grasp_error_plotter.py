#!/usr/bin/env python3
"""Live plotter for grasp pose error (position + orientation).

Subscribes to /grasp_module/error/{left,right} (Float64MultiArray):
  data[0] = position_error (m)
  data[1] = orientation_error (rad)
  data[2] = feasible (1.0 = GRASP READY, 0.0 = not ready)
  data[3] = object_found (1.0 = object within activation radius)

Shows:
  - Position error over time with ENTER/STAY thresholds
  - Orientation error over time with ENTER/STAY thresholds
  - Feasibility state (green band when GRASP READY)

Run: ros2 run triago_teleop_arms grasp_error_plotter.py
"""
import threading
import time
from collections import deque

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray


class GraspErrorPlotter(Node):
    def __init__(self):
        super().__init__('grasp_error_plotter')
        self.lock = threading.Lock()
        self.WINDOW = 30.0  # seconds of history
        self.MAXLEN = 3000  # ~100Hz * 30s

        self.data = {
            'left': {'t': deque(maxlen=self.MAXLEN),
                     'pos': deque(maxlen=self.MAXLEN),
                     'ori': deque(maxlen=self.MAXLEN),
                     'feasible': deque(maxlen=self.MAXLEN),
                     'found': deque(maxlen=self.MAXLEN)},
            'right': {'t': deque(maxlen=self.MAXLEN),
                      'pos': deque(maxlen=self.MAXLEN),
                      'ori': deque(maxlen=self.MAXLEN),
                      'feasible': deque(maxlen=self.MAXLEN),
                      'found': deque(maxlen=self.MAXLEN)},
        }
        self.start_time = time.time()

        # Thresholds (match the defaults in grasp configs)
        self.pos_enter = 0.10
        self.pos_stay = 0.15
        self.ori_enter = 0.6
        self.ori_stay = 0.8

        self.create_subscription(
            Float64MultiArray, '/grasp_module/error/left', self._left_cb, 10)
        self.create_subscription(
            Float64MultiArray, '/grasp_module/error/right', self._right_cb, 10)

        self.get_logger().info('Grasp error plotter started. Waiting for data...')

    def _left_cb(self, msg):
        self._store('left', msg)

    def _right_cb(self, msg):
        self._store('right', msg)

    def _store(self, arm, msg):
        if len(msg.data) < 4:
            return
        t = time.time() - self.start_time
        with self.lock:
            self.data[arm]['t'].append(t)
            self.data[arm]['pos'].append(msg.data[0])
            self.data[arm]['ori'].append(msg.data[1])
            self.data[arm]['feasible'].append(msg.data[2])
            self.data[arm]['found'].append(msg.data[3])


def main():
    rclpy.init()
    node = GraspErrorPlotter()

    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    plt.ion()
    fig, axs = plt.subplots(2, 2, figsize=(14, 8))
    fig.canvas.manager.set_window_title('Grasp Pose Error - Live')

    ax_pos_l, ax_pos_r = axs[0, 0], axs[0, 1]
    ax_ori_l, ax_ori_r = axs[1, 0], axs[1, 1]

    for ax, title in [(ax_pos_l, 'LEFT - Position Error'),
                      (ax_pos_r, 'RIGHT - Position Error'),
                      (ax_ori_l, 'LEFT - Orientation Error'),
                      (ax_ori_r, 'RIGHT - Orientation Error')]:
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

    ax_pos_l.set_ylabel('Position [m]')
    ax_ori_l.set_ylabel('Orientation [rad]')
    ax_ori_l.set_xlabel('Time [s]')
    ax_ori_r.set_xlabel('Time [s]')

    # Threshold lines
    for ax in (ax_pos_l, ax_pos_r):
        ax.axhline(node.pos_enter, color='green', linestyle='--', alpha=0.7, label=f'ENTER ({node.pos_enter}m)')
        ax.axhline(node.pos_stay, color='orange', linestyle=':', alpha=0.7, label=f'STAY ({node.pos_stay}m)')
        ax.legend(loc='upper right', fontsize=8)
    for ax in (ax_ori_l, ax_ori_r):
        ax.axhline(node.ori_enter, color='green', linestyle='--', alpha=0.7, label=f'ENTER ({node.ori_enter}rad)')
        ax.axhline(node.ori_stay, color='orange', linestyle=':', alpha=0.7, label=f'STAY ({node.ori_stay}rad)')
        ax.legend(loc='upper right', fontsize=8)

    line_pos_l, = ax_pos_l.plot([], [], 'b-', linewidth=1.5)
    line_pos_r, = ax_pos_r.plot([], [], 'b-', linewidth=1.5)
    line_ori_l, = ax_ori_l.plot([], [], 'r-', linewidth=1.5)
    line_ori_r, = ax_ori_r.plot([], [], 'r-', linewidth=1.5)

    fig.tight_layout()
    plt.show(block=False)

    try:
        while rclpy.ok():
            with node.lock:
                for arm, (line_pos, line_ori, ax_p, ax_o) in [
                    ('left', (line_pos_l, line_ori_l, ax_pos_l, ax_ori_l)),
                    ('right', (line_pos_r, line_ori_r, ax_pos_r, ax_ori_r)),
                ]:
                    d = node.data[arm]
                    t = list(d['t'])
                    if not t:
                        continue
                    line_pos.set_data(t, list(d['pos']))
                    line_ori.set_data(t, list(d['ori']))

                    current_t = t[-1]
                    window_lo = max(0, current_t - node.WINDOW)
                    ax_p.set_xlim(window_lo, current_t + 1)
                    ax_o.set_xlim(window_lo, current_t + 1)
                    ax_p.relim()
                    ax_p.autoscale_view(scalex=False, scaley=True)
                    ax_o.relim()
                    ax_o.autoscale_view(scalex=False, scaley=True)

                    # Color background green when feasible
                    feasible = list(d['feasible'])
                    if feasible and feasible[-1] > 0.5:
                        ax_p.set_facecolor((0.9, 1.0, 0.9))
                        ax_o.set_facecolor((0.9, 1.0, 0.9))
                    else:
                        ax_p.set_facecolor('white')
                        ax_o.set_facecolor('white')

            fig.canvas.draw_idle()
            fig.canvas.flush_events()
            plt.pause(0.1)

    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
