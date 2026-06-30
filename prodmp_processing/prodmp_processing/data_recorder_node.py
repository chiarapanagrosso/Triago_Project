#!/usr/bin/env python3

"""
data_recorder_node.py

ROS 2 node that records end-effector demonstrations for ONE arm at a time and
writes them to CSV files, ready to train the ProDMP (prodmp_extractor).

Per the project requirement, the left and right arms are recorded SEPARATELY:
run one instance with ``arm:=left`` and another (or later) with ``arm:=right``.
Each recording ("take") is written to its own timestamped CSV file so you can
collect the >= 5 demonstrations per arm needed for training.

CSV format (one row per control tick), directly loadable by the extractor:
    time, pos_x, pos_y, pos_z, quat_x, quat_y, quat_z, quat_w, vel_x, vel_y, vel_z
where ``time`` is seconds relative to the start of that take.

Control:
  * Service ~/start_recording (std_srvs/Trigger): opens a new CSV take.
  * Service ~/stop_recording  (std_srvs/Trigger): closes the current take.
  * Optional parameter ``auto_stop_duration`` (> 0): automatically stops a take
    after that many seconds (useful for fixed-length demonstrations).

Example:
    ros2 run prodmp_processing data_recorder_node --ros-args -p arm:=right \
        -p output_dir:=/path/to/demos
    ros2 service call /data_recorder/start_recording std_srvs/srv/Trigger
    # ... perform the demonstration via teleoperation ...
    ros2 service call /data_recorder/stop_recording std_srvs/srv/Trigger
"""

import csv
import os
from datetime import datetime

import rclpy
from rclpy.node import Node
from std_srvs.srv import Trigger

from triago_qp_msgs.msg import QpState


class DataRecorderNode(Node):
    def __init__(self):
        super().__init__('data_recorder')

        # ---- Parameters ----
        self.arm = self.declare_parameter('arm', 'left').get_parameter_value().string_value
        self.output_dir = self.declare_parameter(
            'output_dir', '/tmp/prodmp_demos').get_parameter_value().string_value
        self.state_topic = self.declare_parameter(
            'state_topic', '/qp_debug/ee_real').get_parameter_value().string_value
        self.auto_stop_duration = self.declare_parameter(
            'auto_stop_duration', 0.0).get_parameter_value().double_value
        self.start_immediately = self.declare_parameter(
            'start_immediately', False).get_parameter_value().bool_value

        if self.arm not in ('left', 'right', 'head'):
            self.get_logger().warn(f"Unexpected arm '{self.arm}'; expected left/right/head.")

        self._pose_field = f"ee_pose_{self.arm}"
        self._twist_field = f"ee_twist_{self.arm}"
        os.makedirs(self.output_dir, exist_ok=True)

        # ---- Recording state ----
        self._recording = False
        self._csv_file = None
        self._csv_writer = None
        self._row_count = 0
        self._start_time = None        # rclpy.time.Time at take start
        self._current_path = None

        # ---- Interfaces ----
        self.sub = self.create_subscription(QpState, self.state_topic, self.state_callback, 50)
        self.start_srv = self.create_service(Trigger, '~/start_recording', self.handle_start)
        self.stop_srv = self.create_service(Trigger, '~/stop_recording', self.handle_stop)

        self.get_logger().info(
            f"Data recorder ready for arm '{self.arm}'. Listening on '{self.state_topic}', "
            f"writing to '{self.output_dir}'. Call ~/start_recording to begin.")

        if self.start_immediately:
            self._open_take()

    # ----------------------------------------------------------- recording ---
    def _open_take(self) -> str:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"demo_{self.arm}_{timestamp}.csv"
        self._current_path = os.path.join(self.output_dir, filename)
        self._csv_file = open(self._current_path, 'w', newline='')
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow([
            'time', 'pos_x', 'pos_y', 'pos_z',
            'quat_x', 'quat_y', 'quat_z', 'quat_w',
            'vel_x', 'vel_y', 'vel_z',
        ])
        self._row_count = 0
        self._start_time = self.get_clock().now()
        self._recording = True
        self.get_logger().info(f"Recording started -> {self._current_path}")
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
        self.get_logger().info(f"Recording stopped. Saved {rows} samples to {path}")
        return rows

    def state_callback(self, msg: QpState):
        if not self._recording:
            return

        now = self.get_clock().now()
        t_rel = (now - self._start_time).nanoseconds * 1e-9

        pose = getattr(msg, self._pose_field)
        # ee_twist_* may not always be populated; fall back to zeros if absent.
        twist = getattr(msg, self._twist_field, None)
        if twist is not None:
            vx, vy, vz = twist.linear.x, twist.linear.y, twist.linear.z
        else:
            vx = vy = vz = 0.0

        self._csv_writer.writerow([
            f"{t_rel:.6f}",
            f"{pose.position.x:.6f}", f"{pose.position.y:.6f}", f"{pose.position.z:.6f}",
            f"{pose.orientation.x:.6f}", f"{pose.orientation.y:.6f}",
            f"{pose.orientation.z:.6f}", f"{pose.orientation.w:.6f}",
            f"{vx:.6f}", f"{vy:.6f}", f"{vz:.6f}",
        ])
        self._row_count += 1

        if self.auto_stop_duration > 0.0 and t_rel >= self.auto_stop_duration:
            self._close_take()

    # ------------------------------------------------------------ services ---
    def handle_start(self, request, response):
        if self._recording:
            response.success = False
            response.message = "Already recording; stop the current take first."
            return response
        path = self._open_take()
        response.success = True
        response.message = f"Recording started for arm '{self.arm}': {path}"
        return response

    def handle_stop(self, request, response):
        if not self._recording:
            response.success = False
            response.message = "Not currently recording."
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
    node = DataRecorderNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
