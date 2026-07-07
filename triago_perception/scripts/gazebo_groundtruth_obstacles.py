#!/usr/bin/env python3
"""gazebo_groundtruth_obstacles.py - Simulation stand-in for real perception.

The CBF's obstacle interface is `/perception/bounding_boxes`
(visualization_msgs/MarkerArray), populated in reality by
`tabletop_perception_node` from a point cloud. That perception pipeline is
still being developed, so this node injects the SAME message type but built
from Gazebo ground truth (`/model_states`) instead of sensing: it looks up
all objects in the world by their Gazebo model name, converts their pose into
the QP/CBF reference frame, and publishes them as CUBE/CYLINDER markers.

This node's ONLY job is: publish what exists in the world. It has no
knowledge of grasp phases or CBF collision pair management — that
coordination is handled entirely between the grasp module and the CBF
via the GraspStateUpdate message on a separate topic.

This is a temporary, TOGGLEABLE crutch:
    - Set `enabled:=false` to turn this node off entirely once the real
      perception pipeline (or another obstacle source) is ready.
    - Nothing else needs to change: the CBF only cares about the topic and
      message shape, not who publishes it.

Marker convention consumed by CBFConstructor::obstacleCallback
(triago_cbf_constructor/src/cbf_optimizer.cpp):
    - obstacle name = marker.ns (the gazebo_model name)
    - obstacle shape = Box with FULL side lengths (marker.scale.x/y/z),
      matching the CUBE marker convention (NOT half-extents).
    - For CYLINDER: marker.scale.x = marker.scale.y = diameter, marker.scale.z = length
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
from triago_perception.sdf_world_parser import parse_world_sdf
from visualization_msgs.msg import Marker, MarkerArray


class GazeboGroundTruthObstacles(Node):
    """Publishes Gazebo ground-truth obstacle poses on the perception topic."""

    def __init__(self) -> None:
        super().__init__('gazebo_groundtruth_obstacles')

        self.declare_parameter('enabled', True)
        self.declare_parameter('robot_model', 'triago')
        self.declare_parameter('model_states_topic', '/model_states')
        self.declare_parameter('reference_frame', 'base_footprint')
        self.declare_parameter('bounding_boxes_topic', '/perception/bounding_boxes')
        self.declare_parameter('publish_rate_hz', 5.0)
        self.declare_parameter('model_to_base_translation', [0.0, 0.0, 0.0])
        self.declare_parameter('model_to_base_rpy', [0.0, 0.0, 0.0])
        # Primary: parse the world SDF file to auto-discover all obstacles.
        self.declare_parameter('world_sdf_path', '')
        # Fallback: YAML list of obstacles (deprecated, for backward compat).
        self.declare_parameter('obstacles_yaml', '')

        self.enabled = bool(self.get_parameter('enabled').value)
        self.robot_model = str(self.get_parameter('robot_model').value)
        self.reference_frame = str(self.get_parameter('reference_frame').value)
        self.model_to_base_translation = np.asarray(
            self.get_parameter('model_to_base_translation').value, dtype=float)
        self.model_to_base_rotation = Rotation.from_euler(
            'xyz', self.get_parameter('model_to_base_rpy').value).as_matrix()

        self.obstacles = self._load_obstacles_auto()
        self.model_states: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        if not self.enabled:
            self.get_logger().info(
                'gazebo_groundtruth_obstacles: DISABLED. No obstacles will be '
                'published. The CBF will only see obstacles from another source.')
            return

        if not self.obstacles:
            self.get_logger().warn(
                'gazebo_groundtruth_obstacles: enabled but no obstacles were '
                'discovered (check world_sdf_path or obstacles_yaml).')
            return

        model_states_topic = str(self.get_parameter('model_states_topic').value)
        self.create_subscription(ModelStates, model_states_topic, self._model_states_cb, 10)

        bbox_topic = str(self.get_parameter('bounding_boxes_topic').value)
        self.bbox_pub = self.create_publisher(MarkerArray, bbox_topic, 10)

        rate_hz = max(0.1, float(self.get_parameter('publish_rate_hz').value))
        self.timer = self.create_timer(1.0 / rate_hz, self._publish_obstacles)

        self.get_logger().info(
            f'gazebo_groundtruth_obstacles: ENABLED. Publishing '
            f'{len(self.obstacles)} obstacle(s) from Gazebo on '
            f'"{bbox_topic}" at {rate_hz:.1f} Hz.')

    def _load_obstacles_auto(self) -> list[dict[str, Any]]:
        """Load obstacles from SDF world file or fall back to obstacles_yaml."""
        world_sdf_path = str(self.get_parameter('world_sdf_path').value)
        if world_sdf_path:
            self.get_logger().info(
                f'Loading obstacles from SDF world file: {world_sdf_path}')
            return self._build_obstacles_from_sdf(world_sdf_path)
        obstacles_yaml = str(self.get_parameter('obstacles_yaml').value)
        if obstacles_yaml.strip():
            return self._load_obstacles_from_yaml(obstacles_yaml)
        return []

    @staticmethod
    def _load_obstacles_from_yaml(raw_yaml: str) -> list[dict[str, Any]]:
        """Fallback: load obstacle list from YAML string parameter."""
        try:
            data = yaml.safe_load(raw_yaml)
        except yaml.YAMLError:
            return []
        if not isinstance(data, list):
            return []
        return [entry for entry in data if isinstance(entry, dict)]

    def _build_obstacles_from_sdf(self, sdf_path: str) -> list[dict[str, Any]]:
        """Build obstacle list by parsing the SDF world file.

        All models with collision geometry become obstacles. The SDF is the
        single source of truth for shapes and dimensions.
        """
        try:
            models = parse_world_sdf(sdf_path)
        except Exception as e:
            self.get_logger().error(f'Failed to parse SDF world file: {e}')
            return []

        obstacles = []
        for model in models:
            entry: dict[str, Any] = {
                'gazebo_model': model['model_name'],
                'ns': model['model_name'],
            }

            dims = model['dimensions']
            if model['shape_type'] == 'cylinder':
                entry['shape'] = 'cylinder'
                entry['dimensions'] = [dims['radius'] * 2.0, dims['length']]
            elif model['shape_type'] == 'box':
                entry['shape'] = 'box'
                entry['dimensions'] = [dims['x'], dims['y'], dims['z']]
            else:
                continue

            obstacles.append(entry)

        return obstacles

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
                continue
            pose = self._world_to_base_pose(*state)
            if pose is None:
                continue
            position, orientation = pose

            shape = str(obstacle.get('shape', 'box')).lower()
            dimensions = obstacle.get('dimensions', None)
            if not dimensions:
                continue

            marker = Marker()
            marker.header.frame_id = self.reference_frame
            marker.header.stamp = stamp
            marker.ns = str(obstacle.get('ns', model_name))
            marker.id = index
            marker.action = Marker.ADD
            marker.pose.position.x = float(position[0])
            marker.pose.position.y = float(position[1])
            marker.pose.position.z = float(position[2])
            marker.pose.orientation.x = float(orientation[0])
            marker.pose.orientation.y = float(orientation[1])
            marker.pose.orientation.z = float(orientation[2])
            marker.pose.orientation.w = float(orientation[3])
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = 0.6, 0.3, 0.0, 0.35

            if shape == 'cylinder':
                marker.type = Marker.CYLINDER
                if len(dimensions) >= 2:
                    marker.scale.x = float(dimensions[0])
                    marker.scale.y = float(dimensions[0])
                    marker.scale.z = float(dimensions[1])
                else:
                    continue
            else:
                marker.type = Marker.CUBE
                if len(dimensions) >= 3:
                    marker.scale.x = float(dimensions[0])
                    marker.scale.y = float(dimensions[1])
                    marker.scale.z = float(dimensions[2])
                else:
                    continue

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
