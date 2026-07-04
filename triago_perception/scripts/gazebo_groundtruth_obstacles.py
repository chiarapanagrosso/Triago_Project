#!/usr/bin/env python3
"""gazebo_groundtruth_obstacles.py - Simulation stand-in for real perception.

The CBF's obstacle interface is `/perception/bounding_boxes`
(visualization_msgs/MarkerArray), populated in reality by
`tabletop_perception_node` from a point cloud. That perception pipeline is
still being developed, so this node injects the SAME message type but built
from Gazebo ground truth (`/model_states`) instead of sensing: it looks up
the configured static obstacles (e.g., tables, platforms) by their Gazebo
model name, converts their pose into the QP/CBF reference frame, and
publishes them as CUBE markers.

This is a temporary, TOGGLEABLE crutch:
    - Set `enabled:=false` to turn this node off entirely once the real
      perception pipeline (or another obstacle source) is ready.
    - Nothing else needs to change: the CBF only cares about the topic and
      message shape, not who publishes it.

Marker convention consumed by CBFConstructor::obstacleCallback
(triago_cbf_constructor/src/cbf_optimizer.cpp):
    - obstacle name = f"{marker.ns}_{marker.id}"
    - obstacle shape = Box with FULL side lengths (marker.scale.x/y/z),
      matching the CUBE marker convention (NOT half-extents).
    - obstacle pose = marker.pose, expressed in marker.header.frame_id,
      which must match the CBF/QP reference frame (base_footprint).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import rclpy
import yaml
from gazebo_msgs.msg import ModelStates
from rclpy.node import Node
from scipy.spatial.transform import Rotation
from visualization_msgs.msg import Marker, MarkerArray


class GazeboGroundTruthObstacles(Node):
    """Publishes Gazebo ground-truth obstacle boxes on the perception topic."""

    def __init__(self) -> None:
        super().__init__('gazebo_groundtruth_obstacles')

        self.declare_parameter('enabled', True)
        self.declare_parameter('robot_model', 'triago')
        self.declare_parameter('model_states_topic', '/model_states')
        self.declare_parameter('reference_frame', 'base_footprint')
        self.declare_parameter('bounding_boxes_topic', '/perception/bounding_boxes')
        self.declare_parameter('publish_rate_hz', 5.0)
        # Fixed transform from the Gazebo model origin of `robot_model` to
        # the QP/CBF reference frame, mirroring grasp_module's convention
        # (triago_teleop_arms/grasp_module_manager.py::_world_to_base_pose).
        self.declare_parameter('model_to_base_translation', [0.0, 0.0, 0.0])
        self.declare_parameter('model_to_base_rpy', [0.0, 0.0, 0.0])
        # YAML list of static obstacles for the current world. Each entry:
        #   gazebo_model: <string>   Gazebo model name to look up in /model_states
        #   ns: <string>             Marker namespace (defaults to 'table_bbox')
        #   id: <int>                Marker id (defaults to list index)
        #   dimensions: [sx, sy, sz] FULL box side lengths [m] (matches the SDF
        #                            <box><size>, NOT half-extents)
        self.declare_parameter('obstacles_yaml', '')

        self.enabled = bool(self.get_parameter('enabled').value)
        self.robot_model = str(self.get_parameter('robot_model').value)
        self.reference_frame = str(self.get_parameter('reference_frame').value)
        self.model_to_base_translation = np.asarray(
            self.get_parameter('model_to_base_translation').value, dtype=float)
        self.model_to_base_rotation = Rotation.from_euler(
            'xyz', self.get_parameter('model_to_base_rpy').value).as_matrix()

        self.obstacles = self._load_obstacles(str(self.get_parameter('obstacles_yaml').value))
        self.model_states: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        if not self.enabled:
            self.get_logger().info(
                'gazebo_groundtruth_obstacles: disabled (enabled:=false). '
                'No ground-truth obstacles will be published; the CBF will '
                'only see obstacles from another source (e.g. real perception).')
            return

        if not self.obstacles:
            self.get_logger().warn(
                'gazebo_groundtruth_obstacles: enabled but obstacles_yaml is '
                'empty for this world; nothing will be published.')

        model_states_topic = str(self.get_parameter('model_states_topic').value)
        self.create_subscription(ModelStates, model_states_topic, self._model_states_cb, 10)

        bbox_topic = str(self.get_parameter('bounding_boxes_topic').value)
        self.bbox_pub = self.create_publisher(MarkerArray, bbox_topic, 10)

        rate_hz = max(0.1, float(self.get_parameter('publish_rate_hz').value))
        self.timer = self.create_timer(1.0 / rate_hz, self._publish_obstacles)

        self.get_logger().info(
            f'gazebo_groundtruth_obstacles: ENABLED. Publishing '
            f'{len(self.obstacles)} ground-truth obstacle(s) from Gazebo on '
            f'"{bbox_topic}" at {rate_hz:.1f} Hz. This is a simulation-only '
            f'stand-in for real perception; disable with enabled:=false '
            f'once tabletop_perception_node covers these obstacles.')

    @staticmethod
    def _load_obstacles(raw_yaml: str) -> list[dict[str, Any]]:
        if not raw_yaml.strip():
            return []
        try:
            data = yaml.safe_load(raw_yaml)
        except yaml.YAMLError:
            return []
        if not isinstance(data, list):
            return []
        return [entry for entry in data if isinstance(entry, dict)]

    def _model_states_cb(self, msg: ModelStates) -> None:
        self.model_states.clear()
        for name, pose in zip(msg.name, msg.pose):
            position = np.array([pose.position.x, pose.position.y, pose.position.z], dtype=float)
            orientation = np.array(
                [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w],
                dtype=float)
            self.model_states[name] = (position, orientation)

    def _world_to_base_pose(self, world_position, world_orientation):
        """Convert a Gazebo world pose into the QP/CBF reference frame."""
        robot_state = self.model_states.get(self.robot_model)
        if robot_state is None:
            # Before TRIAGo appears in /model_states there is no valid mapping.
            return None
        world_model_position, world_model_orientation = robot_state
        world_model_rotation = Rotation.from_quat(world_model_orientation).as_matrix()
        world_base_rotation = world_model_rotation @ self.model_to_base_rotation
        world_base_position = (
            world_model_position + world_model_rotation @ self.model_to_base_translation)
        base_world_rotation = world_base_rotation.T
        base_position = base_world_rotation @ (world_position - world_base_position)
        base_rotation = base_world_rotation @ Rotation.from_quat(world_orientation).as_matrix()
        return base_position, Rotation.from_matrix(base_rotation).as_quat()

    def _publish_obstacles(self) -> None:
        if not self.obstacles:
            return

        markers = MarkerArray()
        stamp = self.get_clock().now().to_msg()

        for index, obstacle in enumerate(self.obstacles):
            model_name = str(obstacle.get('gazebo_model', ''))
            if not model_name:
                continue
            state = self.model_states.get(model_name)
            if state is None:
                continue  # Model not spawned in this world (or not yet seen).
            pose = self._world_to_base_pose(*state)
            if pose is None:
                continue  # Robot not yet reported in /model_states.
            position, orientation = pose

            dimensions = obstacle.get('dimensions', None)
            if not dimensions or len(dimensions) != 3:
                self.get_logger().warn(
                    f"gazebo_groundtruth_obstacles: obstacle '{model_name}' is "
                    "missing a valid 3-element 'dimensions' entry; skipping.",
                    once=True)
                continue

            marker = Marker()
            marker.header.frame_id = self.reference_frame
            marker.header.stamp = stamp
            marker.ns = str(obstacle.get('ns', 'table_bbox'))
            marker.id = int(obstacle.get('id', index))
            marker.type = Marker.CUBE
            marker.action = Marker.ADD
            marker.pose.position.x = float(position[0])
            marker.pose.position.y = float(position[1])
            marker.pose.position.z = float(position[2])
            marker.pose.orientation.x = float(orientation[0])
            marker.pose.orientation.y = float(orientation[1])
            marker.pose.orientation.z = float(orientation[2])
            marker.pose.orientation.w = float(orientation[3])
            # Full side lengths, matching the CBF's Box(sx, sy, sz) convention.
            marker.scale.x, marker.scale.y, marker.scale.z = (float(d) for d in dimensions)
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = 0.6, 0.3, 0.0, 0.35

            markers.markers.append(marker)

        if markers.markers:
            self.bbox_pub.publish(markers)


def main():
    rclpy.init()
    node = GazeboGroundTruthObstacles()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
