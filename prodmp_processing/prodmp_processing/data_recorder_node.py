#!/usr/bin/env python3

"""
data_recorder_node.py

ROS 2 node that records end-effector demonstrations for ONE arm at a time and
writes them to CSV files, ready to train the ProDMP (prodmp_extractor).

Per the project requirement, the left and right arms are recorded SEPARATELY:
run one instance with ``arm:=right`` (default).  Each recording ("take") is
written to its own timestamped CSV file so you can collect the >= 5
demonstrations per arm needed for training.

CSV format (one row per control tick), directly loadable by the extractor:
    time, pos_x, pos_y, pos_z, quat_x, quat_y, quat_z, quat_w, vel_x, vel_y, vel_z
where ``time`` is seconds relative to the start of that take.

Automatic recording — NO second terminal / service calls needed:
  * Starts recording automatically when QpTarget messages begin flowing on the
    arm's target topic (i.e. the target manager is active and the user is
    teleoperating).
  * Stops recording automatically when the user presses the gripper button on
    the haption (``virtuose/buttons``), which fires the approach/grasp sequence
    via the GraspModuleManager. That final EE pose becomes the DMP goal.
  * After stopping, the node is ready for the next take (another start will be
    triggered on the next QpTarget after the grasp completes and teleoperation
    resumes).

Manual fallback (still works):
  * Service ~/start_recording (std_srvs/Trigger)
  * Service ~/stop_recording  (std_srvs/Trigger)

Example:
    ros2 run prodmp_processing data_recorder_node --ros-args -p arm:=right \\
        -p output_dir:=/path/to/demos
    # That's it — just start teleoperating.
"""

import csv
import os
from datetime import datetime

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int8MultiArray
from std_srvs.srv import Trigger

from triago_qp_msgs.msg import QpState, QpTarget


class DataRecorderNode(Node):
    def __init__(self):
        super().__init__('data_recorder')

        # ---- Parameters ----
        self.arm = self.declare_parameter('arm', 'right').get_parameter_value().string_value
        self.output_dir = self.declare_parameter(
            'output_dir', '/tmp/prodmp_demos').get_parameter_value().string_value
        self.state_topic = self.declare_parameter(
            'state_topic', '/qp_debug/ee_real').get_parameter_value().string_value
        self.target_topic = self.declare_parameter(
            'target_topic', '').get_parameter_value().string_value
        self.buttons_topic = self.declare_parameter(
            'buttons_topic', 'virtuose/buttons').get_parameter_value().string_value
        self.gripper_button = self.declare_parameter(
            'gripper_button', 1).get_parameter_value().integer_value
        self.auto_stop_duration = self.declare_parameter(
            'auto_stop_duration', 0.0).get_parameter_value().double_value
        # Minimum recording duration (s) to discard accidental micro-takes.
        self.min_duration = self.declare_parameter(
            'min_duration', 1.0).get_parameter_value().double_value

        if not self.target_topic:
            self.target_topic = f'/qp/target_state/{self.arm}'

        if self.arm not in ('left', 'right', 'head'):
            self.get_logger().warn(f"Unexpected arm '{self.arm}'; expected left/right/head.")

        self._pose_field = f"ee_pose_{self.arm}"
        self._twist_field = f"ee_twist_{self.arm}"
        os.makedirs(self.output_dir, exist_ok=True)

        # ---- Recording state ----
        self._recording = False
        self._take_done = False         # True after one take completes (no auto-restart)
        self._csv_file = None
        self._csv_writer = None
        self._row_count = 0
        self._start_time = None        # rclpy.time.Time at take start
        self._current_path = None
        self._previous_buttons = []

        # ---- Interfaces ----
        self.sub = self.create_subscription(QpState, self.state_topic, self.state_callback, 50)
        # Auto-start trigger: first QpTarget message on the arm's target topic.
        self.sub_target = self.create_subscription(
            QpTarget, self.target_topic, self.target_callback, 10)
        # Auto-stop trigger: haption gripper button (fires approach sequence).
        self.sub_buttons = self.create_subscription(
            Int8MultiArray, self.buttons_topic, self.buttons_callback, 10)
        # Manual fallback services.
        self.start_srv = self.create_service(Trigger, '~/start_recording', self.handle_start)
        self.stop_srv = self.create_service(Trigger, '~/stop_recording', self.handle_stop)

        self.get_logger().info(
            f"Data recorder ready for arm '{self.arm}'. Auto-start on first "
            f"QpTarget on '{self.target_topic}'; auto-stop on gripper button "
            f"(button {self.gripper_button}) on '{self.buttons_topic}'. "
            f"Output: '{self.output_dir}'.")

    # ----------------------------------------------------------- triggers ---
    def target_callback(self, msg: QpTarget):
        """Auto-start: begin a take on the first QpTarget (teleop active).

        Only triggers ONCE per node lifetime. To record another take, restart
        the node (which also means restarting the simulation).
        """
        if not self._recording and not self._take_done:
            self._open_take()

    def buttons_callback(self, msg: Int8MultiArray):
        """Auto-stop: gripper button press fires the approach -> stop recording."""
        buttons = list(msg.data)
        if not self._previous_buttons:
            self._previous_buttons = buttons
            return
        # Detect rising edge on the gripper button.
        if (self.gripper_button < len(buttons) and
                self.gripper_button < len(self._previous_buttons)):
            was_pressed = self._previous_buttons[self.gripper_button]
            is_pressed = buttons[self.gripper_button]
            if is_pressed and not was_pressed:
                if self._recording:
                    self.get_logger().info(
                        "Gripper button pressed -> approach triggered, stopping recording.")
                    self._close_take()
        self._previous_buttons = buttons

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
        # Discard very short takes (accidental button presses).
        if rows > 0 and self._start_time is not None:
            duration = (self.get_clock().now() - self._start_time).nanoseconds * 1e-9
            if duration < self.min_duration:
                self.get_logger().warn(
                    f"Discarding short take ({duration:.1f}s < {self.min_duration}s): {path}")
                try:
                    os.remove(path)
                except OSError:
                    pass
                return 0
        self.get_logger().info(f"Recording stopped. Saved {rows} samples to {path}")
        self._take_done = True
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
