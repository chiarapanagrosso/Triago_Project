#!/usr/bin/env python3
"""Randomize the handover-world graspable object poses at Gazebo startup."""

from __future__ import annotations

import math
import os
import random
import time

import rclpy
from gazebo_msgs.msg import EntityState
from gazebo_msgs.srv import GetEntityState, SetEntityState
from geometry_msgs.msg import Quaternion
from rclpy.node import Node


DEFAULT_OBJECT_NAMES = [
    'red_cylinder',
    'orange_box',
    'black_box',
    'purple_box',
    'turquoise_cylinder',
]

# Keep each object just above the table, matching the original SDF center z.
DEFAULT_OBJECT_Z = [0.56, 0.53, 0.53, 0.54, 0.56]

# Approximate footprint radii used only to avoid spawning objects on top of
# each other. They intentionally include a little slack for grasp usability.
DEFAULT_OBJECT_RADIUS = [0.035, 0.045, 0.050, 0.045, 0.035]


def yaw_to_quaternion(yaw: float) -> Quaternion:
    quat = Quaternion()
    quat.z = math.sin(yaw * 0.5)
    quat.w = math.cos(yaw * 0.5)
    return quat


class HandoverObjectRandomizer(Node):
    def __init__(self) -> None:
        super().__init__('handover_object_randomizer')

        self.declare_parameter('world_name', 'handover')
        self.declare_parameter('object_names', DEFAULT_OBJECT_NAMES)
        self.declare_parameter('object_z', DEFAULT_OBJECT_Z)
        self.declare_parameter('object_radius', DEFAULT_OBJECT_RADIUS)
        self.declare_parameter('x_min', 0.62)
        self.declare_parameter('x_max', 0.98)
        self.declare_parameter('y_min', -0.22)
        self.declare_parameter('y_max', 0.22)
        self.declare_parameter('edge_margin_m', 0.0)
        self.declare_parameter('object_clearance_m', 0.025)
        self.declare_parameter('max_sampling_attempts', 200)
        self.declare_parameter('seed', -1)
        self.declare_parameter('startup_delay_s', 4.0)
        self.declare_parameter('service_name', '/set_entity_state')
        self.declare_parameter('get_service_name', '/get_entity_state')
        self.declare_parameter('service_timeout_s', 60.0)

        self.world_name = str(self.get_parameter('world_name').value)
        self.object_names = [str(name) for name in self.get_parameter('object_names').value]
        self.object_z = [float(z) for z in self.get_parameter('object_z').value]
        self.object_radius = [float(radius) for radius in self.get_parameter('object_radius').value]
        self.x_min = float(self.get_parameter('x_min').value)
        self.x_max = float(self.get_parameter('x_max').value)
        self.y_min = float(self.get_parameter('y_min').value)
        self.y_max = float(self.get_parameter('y_max').value)
        self.edge_margin_m = max(0.0, float(self.get_parameter('edge_margin_m').value))
        self.object_clearance_m = max(0.0, float(self.get_parameter('object_clearance_m').value))
        self.max_sampling_attempts = max(1, int(self.get_parameter('max_sampling_attempts').value))
        self.seed = int(self.get_parameter('seed').value)
        self.startup_delay_s = max(0.0, float(self.get_parameter('startup_delay_s').value))
        self.service_name = str(self.get_parameter('service_name').value)
        self.get_service_name = str(self.get_parameter('get_service_name').value)
        self.service_timeout_s = max(0.1, float(self.get_parameter('service_timeout_s').value))

        if not (len(self.object_names) == len(self.object_z) == len(self.object_radius)):
            raise ValueError(
                'object_names, object_z, and object_radius must have the same length')

        self.rng = random.Random()
        if self.seed >= 0:
            self.rng.seed(self.seed)
            self.get_logger().info(f'Using deterministic random seed: {self.seed}')
        else:
            self.rng.seed()
            self.get_logger().info('Using non-deterministic random seed because seed < 0.')

        self.client = self.create_client(SetEntityState, self.service_name)
        self.get_client = self.create_client(GetEntityState, self.get_service_name)

    def run_once(self) -> bool:
        normalized_world_name = os.path.splitext(
            os.path.basename(self.world_name.rstrip('/'))
        )[0]
        if normalized_world_name != 'handover':
            self.get_logger().info(
                f'world_name resolves to "{normalized_world_name}", not "handover"; '
                'skipping object randomization.')
            return True

        if not self.client.wait_for_service(timeout_sec=self.service_timeout_s):
            self.get_logger().error(
                f'Gazebo entity-state service "{self.service_name}" was not available '
                f'within {self.service_timeout_s:.1f}s.')
            return False

        if not self.get_client.wait_for_service(timeout_sec=self.service_timeout_s):
            self.get_logger().error(
                f'Gazebo entity-state service "{self.get_service_name}" was not available '
                f'within {self.service_timeout_s:.1f}s.')
            return False

        if not self._wait_for_objects():
            return False

        if self.startup_delay_s > 0.0:
            self.get_logger().info(
                f'All objects are available; waiting {self.startup_delay_s:.1f}s '
                'for Gazebo to settle...')
            time.sleep(self.startup_delay_s)

        placements = self._sample_non_overlapping_placements()
        if placements is None:
            self.get_logger().error(
                'Could not sample a non-overlapping handover object layout. '
                'Increase table bounds, lower object_clearance_m, or reduce object count.')
            return False

        all_ok = True
        for name, x, y, z, yaw in placements:
            ok = self._set_entity_pose(name, x, y, z, yaw)
            all_ok = all_ok and ok

        if all_ok:
            self.get_logger().info('Handover object randomization complete.')
        return all_ok

    def _wait_for_objects(self) -> bool:
        deadline = time.monotonic() + self.service_timeout_s
        missing = list(self.object_names)
        self.get_logger().info('Waiting for handover objects to be available in Gazebo...')

        while time.monotonic() < deadline:
            missing = [
                name for name in self.object_names
                if not self._entity_exists(name)
            ]
            if not missing:
                return True
            time.sleep(0.5)

        self.get_logger().error(
            'Timed out waiting for Gazebo objects: ' + ', '.join(missing))
        return False

    def _entity_exists(self, name: str) -> bool:
        request = GetEntityState.Request()
        request.name = name
        request.reference_frame = 'world'

        future = self.get_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=1.0)
        if not future.done() or future.result() is None:
            return False
        return bool(future.result().success)

    def _sample_non_overlapping_placements(self):
        x_min = self.x_min + self.edge_margin_m
        x_max = self.x_max - self.edge_margin_m
        y_min = self.y_min + self.edge_margin_m
        y_max = self.y_max - self.edge_margin_m

        objects = list(zip(self.object_names, self.object_z, self.object_radius))
        black_objects = [obj for obj in objects if obj[0] == 'black_box']
        if len(black_objects) != 1:
            self.get_logger().error(
                'Exactly one "black_box" is required to place it in the middle.')
            return None

        black_name, black_z, black_radius = black_objects[0]
        surrounding_objects = [obj for obj in objects if obj[0] != black_name]

        for _ in range(self.max_sampling_attempts):
            placed = []
            for name, z, radius in surrounding_objects:
                accepted = None
                for _ in range(self.max_sampling_attempts):
                    x = self.rng.uniform(x_min, x_max)
                    y = self.rng.uniform(y_min, y_max)
                    yaw = self.rng.uniform(-math.pi, math.pi)
                    if self._is_clear(x, y, radius, placed):
                        accepted = (name, x, y, z, yaw, radius)
                        break
                if accepted is None:
                    break
                placed.append(accepted)

            if len(placed) != len(surrounding_objects):
                continue

            black_x = sum(item[1] for item in placed) / len(placed)
            black_y = sum(item[2] for item in placed) / len(placed)
            if not self._is_clear(black_x, black_y, black_radius, placed):
                continue

            placed.append((
                black_name,
                black_x,
                black_y,
                black_z,
                self.rng.uniform(-math.pi, math.pi),
                black_radius,
            ))
            placement_by_name = {item[0]: item for item in placed}
            return [
                placement_by_name[name][:5]
                for name in self.object_names
            ]

        return None

    def _is_clear(self, x: float, y: float, radius: float, placed) -> bool:
        for _, other_x, other_y, _, _, other_radius in placed:
            distance = math.hypot(x - other_x, y - other_y)
            minimum = radius + other_radius + self.object_clearance_m
            if distance < minimum:
                return False
        return True

    def _set_entity_pose(self, name: str, x: float, y: float, z: float, yaw: float) -> bool:
        request = SetEntityState.Request()
        request.state = EntityState()
        request.state.name = name
        request.state.reference_frame = 'world'
        request.state.pose.position.x = x
        request.state.pose.position.y = y
        request.state.pose.position.z = z
        request.state.pose.orientation = yaw_to_quaternion(yaw)

        future = self.client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)
        if not future.done():
            self.get_logger().error(f'Timed out while setting pose for "{name}".')
            return False

        response = future.result()
        if response is None:
            self.get_logger().error(f'No response while setting pose for "{name}".')
            return False

        if not response.success:
            self.get_logger().error(
                f'Failed to set pose for "{name}": {response.status_message}')
            return False

        self.get_logger().info(
            f'{name}: x={x:.3f}, y={y:.3f}, z={z:.3f}, yaw={yaw:.2f} rad')
        return True


def main(args=None) -> int:
    rclpy.init(args=args)
    node = HandoverObjectRandomizer()
    try:
        return 0 if node.run_once() else 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
