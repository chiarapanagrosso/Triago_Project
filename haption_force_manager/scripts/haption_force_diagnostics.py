#!/usr/bin/env python3
"""Live force-component dashboard for Haption tuning experiments."""

from collections import deque
import math
import os
import site
import sys
import threading

# A user-installed NumPy can shadow the Ubuntu NumPy against which the system
# Matplotlib extension modules were compiled.  ROS normally uses the system
# Python stack, so prefer it here as well.  Set the opt-out variable only when
# the complete plotting stack is intentionally supplied from the user site.
if os.environ.get('HAPTION_DIAGNOSTICS_ALLOW_USER_SITE', '').lower() not in (
        '1', 'true', 'yes'):
    user_sites = site.getusersitepackages()
    if isinstance(user_sites, str):
        user_sites = [user_sites]
    normalized_user_sites = {os.path.realpath(path) for path in user_sites}
    sys.path[:] = [
        path for path in sys.path
        if os.path.realpath(path) not in normalized_user_sites
    ]

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

import rclpy
from geometry_msgs.msg import Twist, Wrench, WrenchStamped
from rclpy.node import Node
from std_msgs.msg import String
from triago_qp_msgs.msg import QpState, QpTarget


AXIS_COLORS = ('tab:red', 'tab:green', 'tab:blue')

# One row per requested force/velocity pair.  Wrench samples are laid out as
# [Fx, Fy, Fz, Tx, Ty, Tz], and velocity samples as [Vx, Vy, Vz, Wx, Wy, Wz].
# The synchronization and guidance debug topics are intentionally labelled as
# robot-frame signals: they are published before HapticStrategyBase applies the
# robot-to-Haption rotation and the global continuous-force limit.
#
# 'position_error' and 'ee_actual' expose the INPUTS to SyncFeedbackComponent
# itself (executed_reference vs actual_robot from /qp_debug/ee_real, for
# whichever arm is currently active) -- as opposed to 'velocity', which is
# the Haption DEVICE's own measured speed (/virtuose/velocity, the operator's
# hand). These are two different physical signals: a burst that appears in
# 'command'/'sync' force but NOT in 'ee_actual' velocity points at the
# position term (Kp*(actual-ref)) or a reference/actual discontinuity, not at
# noise in the velocity used by the damping term.
PANEL_SPECS = (
    ('command', 'force', 0,
     'Final command force sent to Virtuose (Haption frame)', 'Force (N)', 'F'),
    ('command', 'torque', 3,
     'Final command torque sent to Virtuose (Haption frame)', 'Torque (N m)', 'T'),
    ('sync', 'force', 0,
     'Synchronization force (robot frame, pre-transform)', 'Force (N)', 'F'),
    ('sync', 'torque', 3,
     'Synchronization torque (robot frame, pre-transform)', 'Torque (N m)', 'T'),
    ('guidance', 'force', 0,
     'Guidance force (robot frame, pre-transform)', 'Force (N)', 'F'),
    ('guidance', 'torque', 3,
     'Guidance torque (robot frame, pre-transform)', 'Torque (N m)', 'T'),
    ('velocity', 'linear', 0,
     'Virtuose linear velocity (configured observation frame)',
     'Velocity (m/s)', 'v'),
    ('velocity', 'angular', 3,
     'Virtuose angular velocity (configured observation frame)',
     'Velocity (rad/s)', 'ω'),
    ('position_error', 'error', 0,
     'W_sync position error: actual EE - executed reference '
     '(robot frame, active arm)', 'Position (m)', 'e'),
    ('ee_actual', 'linear', 0,
     'Actual EE velocity fed to W_sync damping (ee_real, active arm, '
     'UNFILTERED)', 'Velocity (m/s)', 'v'),
)


def _norm(values):
    return math.sqrt(sum(value * value for value in values))


class SignalBuffer:
    """Thread-safe timestamped fixed-width signal buffer."""

    def __init__(self, max_points, width):
        self._samples = deque(maxlen=max_points)
        self._width = width
        self._lock = threading.Lock()

    def append(self, stamp, values):
        values = tuple(float(value) for value in values)
        if len(values) != self._width:
            raise ValueError(
                f'Expected {self._width} values, got {len(values)}')
        with self._lock:
            self._samples.append((float(stamp), values))

    def snapshot(self):
        with self._lock:
            return list(self._samples)

class HaptionForceDiagnostics(Node):
    """Collect all signals needed to tune and diagnose force rendering."""

    WRENCH_SIGNALS = {
        'sync': ('/haption_force_manager/debug/sync_wrench', WrenchStamped),
        'guidance': (
            '/haption_force_manager/debug/guidance_wrench', WrenchStamped),
        'command': ('/virtuose/force_cmd', Wrench),
    }

    def __init__(self):
        super().__init__('haption_force_diagnostics')
        self.window_seconds = float(
            self.declare_parameter('window_seconds', 15.0).value)
        max_points = int(self.declare_parameter('max_points', 5000).value)
        self.refresh_ms = int(self.declare_parameter('refresh_ms', 50).value)
        if self.window_seconds <= 0.0 or max_points < 2 or self.refresh_ms < 1:
            raise ValueError(
                'window_seconds must be positive, max_points >= 2, and '
                'refresh_ms >= 1')

        qp_state_topic = self.declare_parameter(
            'qp_state_topic', 'qp_debug/ee_real').value
        target_left_topic = self.declare_parameter(
            'target_left_topic', 'qp/target_state/left').value
        target_right_topic = self.declare_parameter(
            'target_right_topic', 'qp/target_state/right').value
        active_arm_topic = self.declare_parameter(
            'active_arm_topic', 'virtuose/active_arm').value

        self._start_ns = self.get_clock().now().nanoseconds
        self.buffers = {
            name: SignalBuffer(max_points, 6)
            for name in self.WRENCH_SIGNALS
        }
        self.buffers['velocity'] = SignalBuffer(max_points, 6)
        self.buffers['position_error'] = SignalBuffer(max_points, 3)
        self.buffers['ee_actual'] = SignalBuffer(max_points, 6)

        # Latest QpTarget pose per arm, so the ee_real callback (whatever
        # rate it arrives at) can pair itself with the freshest reference for
        # the CURRENTLY active arm -- mirroring what SyncForceFeedback
        # actually does inside compute_feedback_force().
        self._active_arm = 'right'
        self._latest_target = {'left': None, 'right': None}

        self._diagnostic_subscriptions = []
        for name, (topic, message_type) in self.WRENCH_SIGNALS.items():
            self._diagnostic_subscriptions.append(self.create_subscription(
                message_type, topic,
                lambda message, signal=name: self._wrench_callback(
                    signal, message),
                10))
        self._diagnostic_subscriptions.extend([
            self.create_subscription(
                Twist, '/virtuose/velocity', self._velocity_callback, 10),
            self.create_subscription(
                String, active_arm_topic, self._active_arm_callback, 10),
            self.create_subscription(
                QpTarget, target_left_topic,
                lambda message: self._target_callback('left', message), 10),
            self.create_subscription(
                QpTarget, target_right_topic,
                lambda message: self._target_callback('right', message), 10),
            self.create_subscription(
                QpState, qp_state_topic, self._ee_state_callback, 10),
        ])
        self.get_logger().info(
            'Haption force diagnostics ready; waiting for force topics.')

    def elapsed(self):
        return (self.get_clock().now().nanoseconds - self._start_ns) * 1e-9

    @staticmethod
    def _wrench_values(message):
        wrench = (message.wrench
                  if isinstance(message, WrenchStamped) else message)
        return (
            wrench.force.x, wrench.force.y, wrench.force.z,
            wrench.torque.x, wrench.torque.y, wrench.torque.z,
        )

    def _wrench_callback(self, name, message):
        stamp = self.elapsed()
        values = self._wrench_values(message)
        self.buffers[name].append(stamp, values)

    def _velocity_callback(self, message):
        self.buffers['velocity'].append(self.elapsed(), (
            message.linear.x, message.linear.y, message.linear.z,
            message.angular.x, message.angular.y, message.angular.z,
        ))

    def _active_arm_callback(self, message):
        if message.data in ('left', 'right'):
            self._active_arm = message.data

    def _target_callback(self, arm, message):
        self._latest_target[arm] = message.pose

    def _ee_state_callback(self, message):
        arm = self._active_arm
        pose = message.ee_pose_left if arm == 'left' else message.ee_pose_right
        twist = message.ee_twist_left if arm == 'left' else message.ee_twist_right
        stamp = self.elapsed()
        self.buffers['ee_actual'].append(stamp, (
            twist.linear.x, twist.linear.y, twist.linear.z,
            twist.angular.x, twist.angular.y, twist.angular.z,
        ))
        target_pose = self._latest_target[arm]
        if target_pose is None:
            return
        # actual - reference, matching SyncFeedbackComponent's own sign
        # convention (see sync_feedback_component.hpp).
        self.buffers['position_error'].append(stamp, (
            pose.position.x - target_pose.position.x,
            pose.position.y - target_pose.position.y,
            pose.position.z - target_pose.position.z,
        ))

    def snapshot(self):
        return {name: buffer.snapshot()
                for name, buffer in self.buffers.items()}


def _configure_axes(axes):
    for axis, specification in zip(axes, PANEL_SPECS):
        title, ylabel = specification[3], specification[4]
        axis.set_title(title, fontsize=10)
        axis.set_ylabel(ylabel)
        axis.grid(True, linestyle='--', alpha=0.35)
        axis.axhline(0.0, color='black', linewidth=0.7, alpha=0.5)
    for axis in axes[-2:]:
        axis.set_xlabel('Time (s)')


def _line(axis, label, color=None, linestyle='-'):
    result, = axis.plot([], [], label=label, color=color,
                        linestyle=linestyle, linewidth=1.1)
    return result


def _make_lines(axes):
    lines = {}
    for axis, specification in zip(axes, PANEL_SPECS):
        signal, quantity, offset, _title, _ylabel, symbol = specification
        for component, color in zip(range(3), AXIS_COLORS):
            key = f'{signal}/{quantity}/{component}'
            lines[key] = _line(
                axis, f'{symbol}{"xyz"[component]}', color)
        lines[f'{signal}/{quantity}/norm'] = _line(
            axis, f'|{symbol}|', 'black', '--')

    # Keep this interface stable: the headless render smoke test checks that
    # the dashboard contains all intended live traces. 10 panels * 4 lines
    # each (3 axes + norm) = 40 (was 32/8 panels before position_error and
    # ee_actual were added).
    assert len(lines) == 40
    for axis in axes:
        axis.legend(loc='upper left', fontsize=7, ncol=2)
    return lines


def _series(samples, transform):
    if not samples:
        return [], []
    return ([sample[0] for sample in samples],
            [transform(sample[1]) for sample in samples])


def _set_line(line, samples, transform):
    timestamps, values = _series(samples, transform)
    line.set_data(timestamps, values)


def _backend_is_interactive():
    backend = matplotlib.get_backend().lower()
    interactive_backends = {
        name.lower() for name in matplotlib.rcsetup.interactive_bk
    }
    return backend in interactive_backends


def update_plot(_frame, node, lines, axes):
    buffers = node.snapshot()
    now = node.elapsed()
    window_start = max(0.0, now - node.window_seconds)

    for specification in PANEL_SPECS:
        signal, quantity, offset = specification[:3]
        samples = buffers[signal]
        for component in range(3):
            _set_line(
                lines[f'{signal}/{quantity}/{component}'], samples,
                lambda values, c=offset + component: values[c])
        _set_line(
            lines[f'{signal}/{quantity}/norm'], samples,
            lambda values, start=offset: _norm(values[start:start + 3]))

    for axis in axes:
        axis.set_xlim(window_start, max(node.window_seconds, now))
        axis.relim()
        axis.autoscale_view(scalex=False, scaley=True)

    return list(lines.values())


def main(args=None):
    rclpy.init(args=args)
    node = HaptionForceDiagnostics()
    spin_thread = threading.Thread(
        target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    figure, grid = plt.subplots(
        5, 2, figsize=(15, 13.5), constrained_layout=True)
    try:
        figure.canvas.manager.set_window_title(
            'Haption Force Component Diagnostics')
    except AttributeError:
        pass
    axes = list(grid.flat)
    _configure_axes(axes)
    lines = _make_lines(axes)

    animation = FuncAnimation(
        figure, update_plot, fargs=(node, lines, axes),
        interval=node.refresh_ms, blit=False, cache_frame_data=False)

    try:
        if _backend_is_interactive():
            plt.show()
        else:
            update_plot(0, node, lines, axes)
            figure.canvas.draw()
    except KeyboardInterrupt:
        pass
    finally:
        # Retain the animation until shutdown and avoid a false deletion
        # warning.
        animation._draw_was_started = True
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        spin_thread.join(timeout=1.0)


if __name__ == '__main__':
    main()
