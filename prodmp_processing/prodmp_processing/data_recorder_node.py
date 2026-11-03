#!/usr/bin/env python3

"""
data_recorder_node.py

ROS 2 node that records end-effector demonstrations for ONE arm at a time and
writes them to CSV files, ready to train the ProDMP (prodmp_extractor).

The left and right arms are recorded separately. Each recording ("take") is
written to its own timestamped CSV file.

CSV format (one row per control tick):
    time, pos_x, pos_y, pos_z, quat_x, quat_y, quat_z, quat_w,
    vel_x, vel_y, vel_z

Automatic recording:
  * Starts on the first QpTarget received for the selected arm.
  * Stops when the grasp module accepts a GRASP READY action and publishes
    GraspStateUpdate.APPROACHING on /grasp_module/grasp_state.
  * A raw gripper-button press that is rejected because no object is grasp-ready
    does not stop or save the demonstration.
  * One automatic take is recorded per node lifetime. Restart only this recorder
    node for the next take; the simulation/robot stack can remain running.

Optional legacy fallback:
  * stop_on_gripper_button_fallback:=true restores stopping on the raw Haption
    gripper-button rising edge. This is useful only when the grasp module is not
    publishing GraspStateUpdate messages.

Manual fallback services:
  * ~/start_recording (std_srvs/Trigger)
  * ~/stop_recording  (std_srvs/Trigger)

Example:
    ros2 run prodmp_processing data_recorder_node --ros-args \
        -p arm:=right -p output_dir:=/path/to/demos

--------------------------------------------------------------------------
LEFT-HANDOVER DEMONSTRATIONS
--------------------------------------------------------------------------
Record the left-arm handover approach the SAME way as any other arm's demos
(-p arm:=left), with the standard time/pos/quat/vel schema above. The
left-handover skill assumes the held object is stationary during the
demonstrated approach (start the take once the right arm is already holding
the object, before moving it again); no object-pose columns are needed in
training data. Object motion AFTER training is handled entirely at runtime
by prodmp_reference_generator_with_arbitrator_phase.py's held_object goal
source, which retargets the goal from the live held-object pose without
touching the learned trajectory shape -- see the left-handover steering
note for the full split between train-time and run-time responsibilities.
"""

import csv
import os
from datetime import datetime

import rclpy
from rclpy.node import Node
from std_msgs.msg import Int8MultiArray
from std_srvs.srv import Trigger
from triago_cbf_msgs.msg import GraspStateUpdate
from triago_qp_msgs.msg import QpState, QpTarget


class DataRecorderNode(Node):
    def __init__(self):
        super().__init__('data_recorder')

        # ---- Parameters ----
        self.arm = self.declare_parameter(
            'arm', 'right').get_parameter_value().string_value
        self.output_dir = os.path.expanduser(self.declare_parameter(
            'output_dir', '/tmp/prodmp_demos').get_parameter_value().string_value)
        self.state_topic = self.declare_parameter(
            'state_topic', '/qp_debug/ee_real').get_parameter_value().string_value
        self.target_topic = self.declare_parameter(
            'target_topic', '').get_parameter_value().string_value
        self.grasp_state_topic = self.declare_parameter(
            'grasp_state_topic', '/grasp_module/grasp_state'
        ).get_parameter_value().string_value

        # Optional legacy fallback for stacks without grasp-state messages.
        self.stop_on_gripper_button_fallback = self.declare_parameter(
            'stop_on_gripper_button_fallback', False
        ).get_parameter_value().bool_value
        self.buttons_topic = self.declare_parameter(
            'buttons_topic', 'virtuose/buttons').get_parameter_value().string_value
        self.gripper_button = self.declare_parameter(
            'gripper_button', 0).get_parameter_value().integer_value

        self.auto_stop_duration = self.declare_parameter(
            'auto_stop_duration', 0.0).get_parameter_value().double_value
        # Minimum recording duration (s) to discard accidental micro-takes.
        self.min_duration = self.declare_parameter(
            'min_duration', 1.0).get_parameter_value().double_value

        if not self.target_topic:
            self.target_topic = f'/qp/target_state/{self.arm}'

        if self.arm not in ('left', 'right', 'head'):
            self.get_logger().warn(
                f"Unexpected arm '{self.arm}'; expected left/right/head.")

        self._pose_field = f'ee_pose_{self.arm}'
        self._twist_field = f'ee_twist_{self.arm}'
        os.makedirs(self.output_dir, exist_ok=True)

        # ---- Recording state ----
        self._recording = False
        # Prevent automatic restart while the grasp transaction continues to
        # publish QpTarget messages after the demonstration has ended.
        self._take_done = False
        self._csv_file = None
        self._csv_writer = None
        self._row_count = 0
        self._start_time = None
        self._current_path = None
        self._previous_buttons = []

        # ---- Interfaces ----
        self.sub = self.create_subscription(
            QpState, self.state_topic, self.state_callback, 50)
        self.sub_target = self.create_subscription(
            QpTarget, self.target_topic, self.target_callback, 10)
        self.sub_grasp_state = self.create_subscription(
            GraspStateUpdate, self.grasp_state_topic,
            self.grasp_state_callback, 10)

        self.sub_buttons = None
        if self.stop_on_gripper_button_fallback:
            self.sub_buttons = self.create_subscription(
                Int8MultiArray, self.buttons_topic, self.buttons_callback, 10)

        self.start_srv = self.create_service(
            Trigger, '~/start_recording', self.handle_start)
        self.stop_srv = self.create_service(
            Trigger, '~/stop_recording', self.handle_stop)

        fallback_text = (
            f" Raw-button fallback enabled on '{self.buttons_topic}' "
            f"(button {self.gripper_button})."
            if self.stop_on_gripper_button_fallback else '')
        self.get_logger().info(
            f"Data recorder ready for arm '{self.arm}'. Auto-start on first "
            f"QpTarget on '{self.target_topic}'; stop on accepted GRASP READY "
            f"action ({self.grasp_state_topic}: APPROACHING). "
            f"Output: '{self.output_dir}'.{fallback_text}")

    # ----------------------------------------------------------- triggers ---
    def target_callback(self, _msg: QpTarget):
        """Begin the single automatic take on the first target message."""
        if not self._recording and not self._take_done:
            self._open_take()

    def grasp_state_callback(self, msg: GraspStateUpdate):
        """Stop only when this arm's GRASP READY action is accepted.

        For a normal pick, the grasp module publishes APPROACHING only after the
        arm is grasp-ready and the operator triggers the grasp action. Therefore
        an invalid/raw button press does not truncate the demonstration.
        """
        if msg.arm != self.arm:
            return
        if (msg.grasp_phase == GraspStateUpdate.APPROACHING
                and self._recording):
            self.get_logger().info(
                f"GRASP READY action accepted for '{msg.object_id}' -> "
                "stopping demonstration before autonomous approach.")
            self._close_take()

    def buttons_callback(self, msg: Int8MultiArray):
        """Optional legacy stop on the raw Haption gripper-button edge."""
        buttons = list(msg.data)
        if not self._previous_buttons:
            self._previous_buttons = buttons
            return
        if (self.gripper_button < len(buttons)
                and self.gripper_button < len(self._previous_buttons)):
            was_pressed = self._previous_buttons[self.gripper_button]
            is_pressed = buttons[self.gripper_button]
            if is_pressed and not was_pressed and self._recording:
                self.get_logger().warn(
                    "Raw gripper-button fallback triggered -> stopping recording.")
                self._close_take()
        self._previous_buttons = buttons

    # ----------------------------------------------------------- recording ---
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
        ])
        self._row_count = 0
        self._last_t_rel = -1.0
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
            duration = (
                self.get_clock().now() - self._start_time
            ).nanoseconds * 1e-9
            if duration < self.min_duration:
                self.get_logger().warn(
                    f'Discarding short take ({duration:.1f}s < '
                    f'{self.min_duration}s): {path}')
                try:
                    os.remove(path)
                except OSError:
                    pass
                self._take_done = True
                return 0

        self.get_logger().info(
            f'Recording stopped. Saved {rows} samples to {path}')
        self._take_done = True
        return rows

    def state_callback(self, msg: QpState):
        if not self._recording:
            return

        now = self.get_clock().now()
        t_rel = (now - self._start_time).nanoseconds * 1e-9
        # With use_sim_time the same stamp can arrive twice; a repeated time
        # value breaks interpolation downstream, so log each stamp once.
        if self._row_count > 0 and t_rel <= self._last_t_rel:
            return
        self._last_t_rel = t_rel

        pose = getattr(msg, self._pose_field)
        twist = getattr(msg, self._twist_field, None)
        if twist is not None:
            vx, vy, vz = twist.linear.x, twist.linear.y, twist.linear.z
        else:
            vx = vy = vz = 0.0

        self._csv_writer.writerow([
            f'{t_rel:.6f}',
            f'{pose.position.x:.6f}',
            f'{pose.position.y:.6f}',
            f'{pose.position.z:.6f}',
            f'{pose.orientation.x:.6f}',
            f'{pose.orientation.y:.6f}',
            f'{pose.orientation.z:.6f}',
            f'{pose.orientation.w:.6f}',
            f'{vx:.6f}', f'{vy:.6f}', f'{vz:.6f}',
        ])
        self._row_count += 1

        if self.auto_stop_duration > 0.0 and t_rel >= self.auto_stop_duration:
            self._close_take()

    # ------------------------------------------------------------ services ---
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
        response.message = (
            f"Recording stopped. Saved {rows} samples for arm '{self.arm}'.")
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
