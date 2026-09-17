#!/usr/bin/env python3

"""Stage 7: records one arm's end-effector demonstrations to CSV, ready for
`learning/demos.py::load_demonstrations`.

[Addition]: not part of any of the three trusted sources. Deliberately a
close cousin of prodmp_processing's own data_recorder_node.py -- same CSV
row layout for time/pose, same one-file-per-take convention -- but
independent code (this package touches nothing in prodmp_processing) and a
simpler trigger: manual start/stop services only, not tied to this
project's grasp-module confirmation logic, so this node has no dependency
on it and stays meaningful for any reach, not only a pick approach.

Two extra column groups are written that the old recorder's format does not
have: vel_x/y/z and ang_vel_x/y/z, read straight from the live state's own
twist (Chiara, 15 Sep) -- see learning/demos.py's Demonstration docstring
for why: letting the forcing route (learning/fit_forcing.py) use a real
measured velocity removes one of its two differentiations of noisy data.
Files recorded by the *old* node (8 columns, no velocity) still load fine
through the same loader; the two are not required to match.

Usage:
    ros2 run prodmp_learning demo_recorder --ros-args \\
        -p arm:=left -p output_dir:=/path/to/demos

Services (std_srvs/Trigger):
    ~/start_recording
    ~/stop_recording
"""
import csv
import os
from datetime import datetime

import rclpy
from rclpy.node import Node
from std_srvs.srv import Trigger
from triago_qp_msgs.msg import QpState


class DemoRecorderNode(Node):
    def __init__(self):
        super().__init__('demo_recorder')

        self.arm = self.declare_parameter(
            'arm', 'left').get_parameter_value().string_value
        self.output_dir = os.path.expanduser(self.declare_parameter(
            'output_dir', '/tmp/prodmp_learning_demos').get_parameter_value().string_value)
        self.state_topic = self.declare_parameter(
            'state_topic', '/qp_debug/ee_real').get_parameter_value().string_value
        # Minimum recording duration (s) to discard accidental micro-takes.
        self.min_duration = self.declare_parameter(
            'min_duration', 1.0).get_parameter_value().double_value

        if self.arm not in ('left', 'right', 'head'):
            self.get_logger().warn(f"Unexpected arm '{self.arm}'; expected left/right/head.")

        self._pose_field = f'ee_pose_{self.arm}'
        self._twist_field = f'ee_twist_{self.arm}'
        os.makedirs(self.output_dir, exist_ok=True)

        self._recording = False
        self._csv_file = None
        self._csv_writer = None
        self._row_count = 0
        self._start_time = None
        self._current_path = None

        self.sub = self.create_subscription(QpState, self.state_topic, self.state_callback, 50)
        self.start_srv = self.create_service(Trigger, '~/start_recording', self.handle_start)
        self.stop_srv = self.create_service(Trigger, '~/stop_recording', self.handle_stop)

        self.get_logger().info(
            f"Demo recorder ready for arm '{self.arm}' on '{self.state_topic}'. "
            f"Call ~/start_recording and ~/stop_recording to take a demonstration. "
            f"Output: '{self.output_dir}'.")

    def _open_take(self) -> str:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'demo_{self.arm}_{timestamp}.csv'
        self._current_path = os.path.join(self.output_dir, filename)
        self._csv_file = open(self._current_path, 'w', newline='')
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow([
            'time', 'pos_x', 'pos_y', 'pos_z',
            'quat_x', 'quat_y', 'quat_z', 'quat_w',
            'vel_x', 'vel_y', 'vel_z',
            'ang_vel_x', 'ang_vel_y', 'ang_vel_z',
        ])
        self._row_count = 0
        self._start_time = self.get_clock().now()
        self._recording = True
        self.get_logger().info(f'Recording started -> {self._current_path}')
        return self._current_path

    def _close_take(self) -> int:
        if self._csv_file is not None:
            self._csv_file.flush()
            self._csv_file.close()
        rows = self._row_count
        path = self._current_path
        self._recording = False
        self._csv_file = None
        self._csv_writer = None

        if rows > 0 and self._start_time is not None:
            duration = (self.get_clock().now() - self._start_time).nanoseconds * 1e-9
            if duration < self.min_duration:
                self.get_logger().warn(
                    f'Discarding short take ({duration:.1f}s < {self.min_duration}s): {path}')
                try:
                    os.remove(path)
                except OSError:
                    pass
                return 0

        self.get_logger().info(f'Recording stopped. Saved {rows} samples to {path}')
        return rows

    def state_callback(self, msg: QpState):
        if not self._recording:
            return

        now = self.get_clock().now()
        t_rel = (now - self._start_time).nanoseconds * 1e-9

        pose = getattr(msg, self._pose_field)
        twist = getattr(msg, self._twist_field)

        self._csv_writer.writerow([
            f'{t_rel:.6f}',
            f'{pose.position.x:.6f}', f'{pose.position.y:.6f}', f'{pose.position.z:.6f}',
            f'{pose.orientation.x:.6f}', f'{pose.orientation.y:.6f}',
            f'{pose.orientation.z:.6f}', f'{pose.orientation.w:.6f}',
            f'{twist.linear.x:.6f}', f'{twist.linear.y:.6f}', f'{twist.linear.z:.6f}',
            f'{twist.angular.x:.6f}', f'{twist.angular.y:.6f}', f'{twist.angular.z:.6f}',
        ])
        self._row_count += 1

    def handle_start(self, _request, response):
        if self._recording:
            response.success = False
            response.message = 'Already recording; stop the current take first.'
            return response
        path = self._open_take()
        response.success = True
        response.message = f"Recording started for arm '{self.arm}': {path}"
        return response

    def handle_stop(self, _request, response):
        if not self._recording:
            response.success = False
            response.message = 'Not currently recording.'
            return response
        rows = self._close_take()
        response.success = True
        response.message = f"Recording stopped. Saved {rows} samples for arm '{self.arm}'."
        return response

    def destroy_node(self):
        if self._recording:
            self._close_take()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = DemoRecorderNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
