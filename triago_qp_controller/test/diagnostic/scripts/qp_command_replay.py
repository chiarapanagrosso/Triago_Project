#!/usr/bin/env python3
"""Replay the late case-6 QP velocity commands directly into TSID.

This is a simulation-only diagnostic.  Start simulation with the QP disabled,
then run this node once in ``constant`` mode and once in ``alternating`` mode.
The two modes have the same midpoint; only the 50 Hz branch-to-branch component
changes.
"""

import math
import sys
from typing import Iterable, List

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray


HEAD_ZERO = [0.0] * 7

# Mean commands on the two row-0 CBF branches over the final 500 cycles of
# case6_qp_command_velocity.  Joint order is arm_<side>_1 ... _7.
CASE6_BINDING_LEFT = [
    0.001130392259,
    0.000763866650582,
    0.00145870242791,
    0.000295955177974,
    -0.0000453845222422,
    0.0000702778426282,
    0.00160459255387,
]
CASE6_FREE_LEFT = [
    0.000188238035434,
    0.000542767360032,
    0.0014423843068,
    0.000241575133474,
    0.0000828896103528,
    0.0000359955052224,
    0.00151000404569,
]
CASE6_BINDING_RIGHT = [
    -0.00113047429533,
    0.000762527606288,
    -0.00145918156678,
    0.000297968920742,
    0.0000468634751516,
    0.0000809352072602,
    -0.00160543542996,
]
CASE6_FREE_RIGHT = [
    -0.000188026074631,
    0.000542187696408,
    -0.00144292656898,
    0.000241600481155,
    -0.0000821774791019,
    0.0000459799511236,
    -0.00151068931412,
]


def midpoint(first: Iterable[float], second: Iterable[float]) -> List[float]:
    return [0.5 * (a + b) for a, b in zip(first, second)]


class QPCommandReplay(Node):
    def __init__(self) -> None:
        super().__init__("qp_command_replay")

        self.declare_parameter("mode", "constant")
        self.declare_parameter("publish_rate_hz", 100.0)
        self.declare_parameter("start_delay", 2.0)
        self.declare_parameter("duration", 10.0)
        self.declare_parameter("zero_hold_duration", 0.5)
        self.declare_parameter("allow_other_publishers", False)
        self.declare_parameter("binding_left", CASE6_BINDING_LEFT)
        self.declare_parameter("free_left", CASE6_FREE_LEFT)
        self.declare_parameter("binding_right", CASE6_BINDING_RIGHT)
        self.declare_parameter("free_right", CASE6_FREE_RIGHT)

        self.mode = self.get_parameter("mode").value
        self.publish_rate_hz = float(
            self.get_parameter("publish_rate_hz").value
        )
        self.start_delay = float(self.get_parameter("start_delay").value)
        self.duration = float(self.get_parameter("duration").value)
        self.zero_hold_duration = float(
            self.get_parameter("zero_hold_duration").value
        )
        self.allow_other_publishers = bool(
            self.get_parameter("allow_other_publishers").value
        )

        self.binding_left = list(self.get_parameter("binding_left").value)
        self.free_left = list(self.get_parameter("free_left").value)
        self.binding_right = list(self.get_parameter("binding_right").value)
        self.free_right = list(self.get_parameter("free_right").value)

        self._validate_parameters()
        self.constant_left = midpoint(self.binding_left, self.free_left)
        self.constant_right = midpoint(self.binding_right, self.free_right)

        self.head_pub = self.create_publisher(
            Float64MultiArray,
            "/arm_head_joint_space_controller_vel/joint_velocity_cmd",
            10,
        )
        self.left_pub = self.create_publisher(
            Float64MultiArray,
            "/arm_left_joint_space_controller_vel/joint_velocity_cmd",
            10,
        )
        self.right_pub = self.create_publisher(
            Float64MultiArray,
            "/arm_right_joint_space_controller_vel/joint_velocity_cmd",
            10,
        )
        self.sample_pub = self.create_publisher(
            Float64MultiArray, "/qp_replay/sample", 10
        )

        # With use_sim_time, get_clock().now() can still be zero here because
        # the first /clock sample may not have arrived.  Arm the experiment on
        # the first timer callback instead of measuring from construction.
        self.start_time_ns = None
        self.sequence = 0
        self.started = False
        self.finished = False
        self.aborted = False
        self.timer = self.create_timer(1.0 / self.publish_rate_hz, self._tick)

        self.get_logger().info(
            f"Ready: mode={self.mode}, rate={self.publish_rate_hz:.3f} Hz, "
            f"start_delay={self.start_delay:.2f} s, "
            f"duration={self.duration:.2f} s"
        )

    def _validate_parameters(self) -> None:
        if self.mode not in ("constant", "alternating"):
            raise ValueError("mode must be 'constant' or 'alternating'")
        for name, vector in (
            ("binding_left", self.binding_left),
            ("free_left", self.free_left),
            ("binding_right", self.binding_right),
            ("free_right", self.free_right),
        ):
            valid = len(vector) == 7 and all(
                math.isfinite(value) for value in vector
            )
            if not valid:
                raise ValueError(f"{name} must contain seven finite values")
        if self.publish_rate_hz <= 0.0:
            raise ValueError("publish_rate_hz must be positive")
        if self.start_delay < 0.0 or self.duration <= 0.0:
            raise ValueError(
                "start_delay must be non-negative and duration positive"
            )
        if self.zero_hold_duration < 0.0:
            raise ValueError("zero_hold_duration must be non-negative")

    def _elapsed(self) -> float:
        now_ns = self.get_clock().now().nanoseconds
        if self.start_time_ns is None:
            return 0.0
        return (now_ns - self.start_time_ns) * 1.0e-9

    @staticmethod
    def _message(values: Iterable[float]) -> Float64MultiArray:
        message = Float64MultiArray()
        message.data = list(values)
        return message

    def _publish(
        self, left: List[float], right: List[float], branch: int
    ) -> None:
        self.head_pub.publish(self._message(HEAD_ZERO))
        self.left_pub.publish(self._message(left))
        self.right_pub.publish(self._message(right))

        sample = Float64MultiArray()
        sample.data = [
            float(self.sequence),
            self._elapsed(),
            float(branch),
            *HEAD_ZERO,
            *left,
            *right,
        ]
        self.sample_pub.publish(sample)

    def _foreign_command_publishers(self) -> List[str]:
        foreign = []
        for topic in (
            "/arm_head_joint_space_controller_vel/joint_velocity_cmd",
            "/arm_left_joint_space_controller_vel/joint_velocity_cmd",
            "/arm_right_joint_space_controller_vel/joint_velocity_cmd",
        ):
            endpoints = self.get_publishers_info_by_topic(topic)
            for endpoint in endpoints:
                if endpoint.node_name != self.get_name():
                    foreign.append(
                        f"{topic}: "
                        f"{endpoint.node_namespace}/{endpoint.node_name}"
                    )
        return foreign

    def _controllers_ready(self) -> bool:
        return all(
            publisher.get_subscription_count() > 0
            for publisher in (self.head_pub, self.left_pub, self.right_pub)
        )

    def _abort(self, reason: str) -> None:
        self.get_logger().error(reason)
        self.aborted = True
        self.finished = True
        self.timer.cancel()

    def _tick(self) -> None:
        now_ns = self.get_clock().now().nanoseconds
        if self.start_time_ns is None or now_ns < self.start_time_ns:
            self.start_time_ns = now_ns
            self.get_logger().info(
                "Replay clock armed; waiting for the configured start delay."
            )
            return

        elapsed = self._elapsed()
        if elapsed < self.start_delay:
            return

        if not self.started:
            foreign = self._foreign_command_publishers()
            if foreign and not self.allow_other_publishers:
                self._abort(
                    "Refusing replay because another command publisher is "
                    "active: "
                    + "; ".join(foreign)
                )
                return
            if not self._controllers_ready():
                self._abort(
                    "Refusing replay because one or more TSID command topics "
                    "have no subscribers. Start simulation and wait for "
                    "controller switching."
                )
                return
            self.started = True
            self.get_logger().info(
                "Replay started. Do not start qp_controller_node during this "
                "run."
            )

        active_elapsed = elapsed - self.start_delay
        if active_elapsed < self.duration:
            if self.mode == "constant":
                left = self.constant_left
                right = self.constant_right
                branch = 0
            elif self.sequence % 2 == 0:
                left = self.binding_left
                right = self.binding_right
                branch = 1
            else:
                left, right, branch = self.free_left, self.free_right, 2
            self._publish(left, right, branch)
            self.sequence += 1
            return

        self._publish([0.0] * 7, [0.0] * 7, -1)
        if active_elapsed >= self.duration + self.zero_hold_duration:
            self.finished = True
            self.timer.cancel()
            self.get_logger().info(
                "Replay complete; zero command is being held."
            )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    exit_code = 0
    try:
        node = QPCommandReplay()
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.1)
        if node.aborted:
            exit_code = 2
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except ValueError as error:
        if node is not None:
            node.get_logger().error(str(error))
        else:
            print(f"Invalid replay configuration: {error}", file=sys.stderr)
        exit_code = 2
    finally:
        if node is not None:
            if node.started:
                node._publish([0.0] * 7, [0.0] * 7, -1)
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
