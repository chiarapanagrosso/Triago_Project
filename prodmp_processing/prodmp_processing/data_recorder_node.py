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
LEFT-HANDOVER DEMONSTRATION RECORDING (handoff Section 8)
--------------------------------------------------------------------------
Set record_held_object:=true (with arm:=left) to record the extended schema
needed to train the left-handover skill:

    time,
    left_pos_x, left_pos_y, left_pos_z,
    left_quat_x, left_quat_y, left_quat_z, left_quat_w,
    left_vel_x, left_vel_y, left_vel_z,
    right_pos_x, right_pos_y, right_pos_z,
    right_quat_x, right_quat_y, right_quat_z, right_quat_w,
    object_pos_x, object_pos_y, object_pos_z,
    object_quat_x, object_quat_y, object_quat_z, object_quat_w,
    object_id,
    right_grasp_state, left_grasp_state

This mode changes the START/STOP conditions from the default (first QpTarget
/ this arm's APPROACHING):
  * Start: the FIRST sample where the held-object tracker reports a valid
    object (handoff Section 8.1: "right arm has completed LIFT and is
    holding the object"), NOT the first QpTarget -- recording a
    static/irrelevant lead-in before the object is even held would corrupt
    the object-relative training transform.
  * Stop: unchanged -- this arm's (left's) GRASP READY action accepted
    (GraspStateUpdate.APPROACHING for arm==self.arm), i.e. before the
    autonomous/contact-rich final transfer states.

Every row also carries the CURRENT giver/receiver grasp phase (right_grasp_
state / left_grasp_state) so a later re-processing pass can validate/segment
takes without re-subscribing to the live topics.
"""

import csv
import os
from datetime import datetime

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from std_msgs.msg import Bool, Int8MultiArray, String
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
            'gripper_button', 1).get_parameter_value().integer_value

        self.auto_stop_duration = self.declare_parameter(
            'auto_stop_duration', 0.0).get_parameter_value().double_value
        # Minimum recording duration (s) to discard accidental micro-takes.
        self.min_duration = self.declare_parameter(
            'min_duration', 1.0).get_parameter_value().double_value

        # --- Left-handover recording mode (handoff Section 8) ---------------
        self.record_held_object = self.declare_parameter(
            'record_held_object', False).get_parameter_value().bool_value
        self.held_object_pose_topic = self.declare_parameter(
            'held_object_pose_topic', '/handover/held_object_pose'
        ).get_parameter_value().string_value
        self.held_object_valid_topic = self.declare_parameter(
            'held_object_valid_topic', '/handover/held_object_valid'
        ).get_parameter_value().string_value
        self.held_object_id_topic = self.declare_parameter(
            'held_object_id_topic', '/handover/held_object_id'
        ).get_parameter_value().string_value
        # Right EE pose comes from the SAME QpState message as this arm's own
        # state (state_topic), just a different pose field -- recorded
        # alongside for debugging/reconstructing the attachment transform
        # (handoff Section 8.2). Right velocity is not part of the recorded
        # schema (only position is needed downstream).
        self.right_ee_pose_field = 'ee_pose_right'

        if not self.target_topic:
            self.target_topic = f'/qp/target_state/{self.arm}'

        if self.arm not in ('left', 'right', 'head'):
            self.get_logger().warn(
                f"Unexpected arm '{self.arm}'; expected left/right/head.")

        self._pose_field = f'ee_pose_{self.arm}'
        self._twist_field = f'ee_twist_{self.arm}'
        os.makedirs(self.output_dir, exist_ok=True)

        # Held-object goal-source state (only used when record_held_object).
        self._held_object_valid = False
        self._held_object_id = ''
        self._held_object_position = None
        self._held_object_orientation = None
        self._right_grasp_phase = GraspStateUpdate.IDLE
        self._left_grasp_phase = GraspStateUpdate.IDLE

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
        if not self.record_held_object:
            # Default mode: auto-start on the first QpTarget for this arm.
            # In record_held_object mode, starting is instead gated on the
            # held-object tracker's validity (see
            # _held_object_valid_callback), so this subscription is skipped
            # entirely -- an early QpTarget (e.g. the left arm idling at its
            # handover-ready start region before the right arm has even
            # picked up the object) must NOT start the take.
            self.sub_target = self.create_subscription(
                QpTarget, self.target_topic, self.target_callback, 10)
        self.sub_grasp_state = self.create_subscription(
            GraspStateUpdate, self.grasp_state_topic,
            self.grasp_state_callback, 10)

        self.sub_buttons = None
        if self.stop_on_gripper_button_fallback:
            self.sub_buttons = self.create_subscription(
                Int8MultiArray, self.buttons_topic, self.buttons_callback, 10)

        if self.record_held_object:
            self.sub_held_object_pose = self.create_subscription(
                PoseStamped, self.held_object_pose_topic,
                self._held_object_pose_callback, 10)
            self.sub_held_object_valid = self.create_subscription(
                Bool, self.held_object_valid_topic,
                self._held_object_valid_callback, 10)
            self.sub_held_object_id = self.create_subscription(
                String, self.held_object_id_topic,
                self._held_object_id_callback, 10)

        self.start_srv = self.create_service(
            Trigger, '~/start_recording', self.handle_start)
        self.stop_srv = self.create_service(
            Trigger, '~/stop_recording', self.handle_stop)

        fallback_text = (
            f" Raw-button fallback enabled on '{self.buttons_topic}' "
            f"(button {self.gripper_button})."
            if self.stop_on_gripper_button_fallback else '')
        if self.record_held_object:
            self.get_logger().info(
                f"Data recorder ready for arm '{self.arm}' in HELD-OBJECT mode. "
                f"Auto-start on the first valid held-object pose on "
                f"'{self.held_object_pose_topic}' (via "
                f"'{self.held_object_valid_topic}'); stop on this arm's accepted "
                f"GRASP READY action ({self.grasp_state_topic}: APPROACHING). "
                f"Output: '{self.output_dir}'.{fallback_text}")
        else:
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

    def _held_object_valid_callback(self, msg: Bool) -> None:
        was_valid = self._held_object_valid
        self._held_object_valid = bool(msg.data)
        if (self.record_held_object and self._held_object_valid and not was_valid
                and not self._recording and not self._take_done):
            self.get_logger().info(
                "Held object became valid -> starting left-handover demonstration take.")
            self._open_take()

    def _held_object_id_callback(self, msg: String) -> None:
        self._held_object_id = msg.data

    def _held_object_pose_callback(self, msg: PoseStamped) -> None:
        self._held_object_position = (
            msg.pose.position.x, msg.pose.position.y, msg.pose.position.z)
        self._held_object_orientation = (
            msg.pose.orientation.x, msg.pose.orientation.y,
            msg.pose.orientation.z, msg.pose.orientation.w)

    def grasp_state_callback(self, msg: GraspStateUpdate):
        """Stop only when this arm's GRASP READY action is accepted.

        For a normal pick, the grasp module publishes APPROACHING only after the
        arm is grasp-ready and the operator triggers the grasp action. Therefore
        an invalid/raw button press does not truncate the demonstration.
        """
        if self.record_held_object:
            # Track both arms' current phase for the extended CSV schema
            # (right_grasp_state / left_grasp_state columns).
            if msg.arm == 'right':
                self._right_grasp_phase = msg.grasp_phase
            elif msg.arm == 'left':
                self._left_grasp_phase = msg.grasp_phase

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
        if self.record_held_object:
            self._csv_writer.writerow([
                'time',
                'left_pos_x', 'left_pos_y', 'left_pos_z',
                'left_quat_x', 'left_quat_y', 'left_quat_z', 'left_quat_w',
                'left_vel_x', 'left_vel_y', 'left_vel_z',
                'right_pos_x', 'right_pos_y', 'right_pos_z',
                'right_quat_x', 'right_quat_y', 'right_quat_z', 'right_quat_w',
                'object_pos_x', 'object_pos_y', 'object_pos_z',
                'object_quat_x', 'object_quat_y', 'object_quat_z', 'object_quat_w',
                'object_id', 'right_grasp_state', 'left_grasp_state',
            ])
        else:
            self._csv_writer.writerow([
                'time', 'pos_x', 'pos_y', 'pos_z',
                'quat_x', 'quat_y', 'quat_z', 'quat_w',
                'vel_x', 'vel_y', 'vel_z',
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

        pose = getattr(msg, self._pose_field)
        twist = getattr(msg, self._twist_field, None)
        if twist is not None:
            vx, vy, vz = twist.linear.x, twist.linear.y, twist.linear.z
        else:
            vx = vy = vz = 0.0

        if self.record_held_object:
            right_pose = getattr(msg, self.right_ee_pose_field)
            object_position = self._held_object_position or (0.0, 0.0, 0.0)
            object_orientation = self._held_object_orientation or (0.0, 0.0, 0.0, 1.0)
            self._csv_writer.writerow([
                f'{t_rel:.6f}',
                f'{pose.position.x:.6f}', f'{pose.position.y:.6f}', f'{pose.position.z:.6f}',
                f'{pose.orientation.x:.6f}', f'{pose.orientation.y:.6f}',
                f'{pose.orientation.z:.6f}', f'{pose.orientation.w:.6f}',
                f'{vx:.6f}', f'{vy:.6f}', f'{vz:.6f}',
                f'{right_pose.position.x:.6f}', f'{right_pose.position.y:.6f}',
                f'{right_pose.position.z:.6f}',
                f'{right_pose.orientation.x:.6f}', f'{right_pose.orientation.y:.6f}',
                f'{right_pose.orientation.z:.6f}', f'{right_pose.orientation.w:.6f}',
                f'{object_position[0]:.6f}', f'{object_position[1]:.6f}',
                f'{object_position[2]:.6f}',
                f'{object_orientation[0]:.6f}', f'{object_orientation[1]:.6f}',
                f'{object_orientation[2]:.6f}', f'{object_orientation[3]:.6f}',
                self._held_object_id,
                int(self._right_grasp_phase), int(self._left_grasp_phase),
            ])
        else:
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
