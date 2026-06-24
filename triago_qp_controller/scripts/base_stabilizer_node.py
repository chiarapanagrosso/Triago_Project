#!/usr/bin/env python3
"""Hold the simulated TRIAGo mobile base at a configured world pose."""

import math

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node


class BaseStabilizer(Node):
    """Proportional SE(2) controller used only by the Gazebo simulation launch."""

    def __init__(self):
        super().__init__('base_stabilizer')
        self.declare_parameter('odom_topic', '/mobile_base_controller/odom')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('target_x', 0.0)
        self.declare_parameter('target_y', 0.0)
        self.declare_parameter('target_yaw', 0.0)
        self.declare_parameter('k_x', 20.0)
        self.declare_parameter('k_y', 20.0)
        self.declare_parameter('k_yaw', 30.0)
        self.declare_parameter('max_linear_speed', 0.5)
        self.declare_parameter('max_angular_speed', 1.5)

        self.target_x = float(self.get_parameter('target_x').value)
        self.target_y = float(self.get_parameter('target_y').value)
        self.target_yaw = float(self.get_parameter('target_yaw').value)
        self.k_x = float(self.get_parameter('k_x').value)
        self.k_y = float(self.get_parameter('k_y').value)
        self.k_yaw = float(self.get_parameter('k_yaw').value)
        self.max_linear_speed = float(self.get_parameter('max_linear_speed').value)
        self.max_angular_speed = float(self.get_parameter('max_angular_speed').value)

        self.cmd_pub = self.create_publisher(
            Twist, str(self.get_parameter('cmd_vel_topic').value), 10)
        self.odom_sub = self.create_subscription(
            Odometry, str(self.get_parameter('odom_topic').value), self.odom_callback, 10)
        self.get_logger().info(
            f'Base stabilizer active: target=({self.target_x:.3f}, {self.target_y:.3f}, '
            f'{self.target_yaw:.3f} rad).')

    @staticmethod
    def _yaw(quaternion):
        siny = 2.0 * (quaternion.w * quaternion.z + quaternion.x * quaternion.y)
        cosy = 1.0 - 2.0 * (quaternion.y * quaternion.y + quaternion.z * quaternion.z)
        return math.atan2(siny, cosy)

    @staticmethod
    def _clamp(value, limit):
        return max(-limit, min(limit, value))

    def odom_callback(self, msg):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        yaw = self._yaw(msg.pose.pose.orientation)

        # Correct in the world frame, then express the planar command in the
        # robot body frame expected by cmd_vel.
        error_x = self.target_x - x
        error_y = self.target_y - y
        vx_world = self._clamp(self.k_x * error_x, self.max_linear_speed)
        vy_world = self._clamp(self.k_y * error_y, self.max_linear_speed)
        vx_body = vx_world * math.cos(yaw) + vy_world * math.sin(yaw)
        vy_body = -vx_world * math.sin(yaw) + vy_world * math.cos(yaw)

        yaw_error = math.atan2(math.sin(self.target_yaw - yaw), math.cos(self.target_yaw - yaw))
        command = Twist()
        command.linear.x = vx_body
        command.linear.y = vy_body
        command.angular.z = self._clamp(self.k_yaw * yaw_error, self.max_angular_speed)
        self.cmd_pub.publish(command)


def main(args=None):
    rclpy.init(args=args)
    node = BaseStabilizer()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
