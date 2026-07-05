#!/usr/bin/env python3
"""gazebo_groundtruth_obstacles.py - Simulation stand-in for real perception.

The CBF's obstacle interface is `/perception/bounding_boxes`
(visualization_msgs/MarkerArray), populated in reality by
`tabletop_perception_node` from a point cloud. That perception pipeline is
still being developed, so this node injects the SAME message type but built
from Gazebo ground truth (`/model_states`) instead of sensing: it looks up
the configured obstacles (tables, platforms, AND graspable objects) by their
Gazebo model name, converts their pose into the QP/CBF reference frame, and
publishes them as CUBE/CYLINDER markers.

Grasp coordination:
    This node subscribes to `/grasp_module/grasp_state` (GraspStateUpdate).
    When an object transitions to APPROACHING or ATTACHED, this node STOPS
    publishing it as an obstacle. The grasp module's GraspStateUpdate messages
    then take over collision management for that specific object in the CBF
    (relaxing gripper pairs during approach, removing arm pairs when attached).
    When the object is RELEASED, this node resumes publishing it.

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
from triago_cbf_msgs.msg import GraspStateUpdate
from triago_teleop_arms.sdf_world_parser import parse_world_sdf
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
        self.declare_parameter('grasp_state_topic', '/grasp_module/grasp_state')
        self.declare_parameter('publish_rate_hz', 5.0)
        # Fixed transform from the Gazebo model origin of `robot_model` to
        # the QP/CBF reference frame, mirroring grasp_module's convention
        # (triago_teleop_arms/grasp_module_manager.py::_world_to_base_pose).
        self.declare_parameter('model_to_base_translation', [0.0, 0.0, 0.0])
        self.declare_parameter('model_to_base_rpy', [0.0, 0.0, 0.0])
        # YAML list of obstacles for the current world. Each entry:
        #   gazebo_model: <string>   Gazebo model name to look up in /model_states
        #   ns: <string>             Marker namespace (defaults to 'obstacle_bbox')
        #   id: <int>                Marker id (defaults to list index)
        #   shape: <string>          "box" or "cylinder" (defaults to "box")
        #   dimensions: [...]        For box: [sx, sy, sz] FULL side lengths [m]
        #                            For cylinder: [diameter, length]
        #   graspable: <bool>        If true, this obstacle will be suppressed
        #                            from publication when the grasp module
        #                            reports APPROACHING or ATTACHED for it.
        #                            (defaults to false)
        self.declare_parameter('obstacles_yaml', '')
        self.declare_parameter('world_sdf_path', '')

        self.enabled = bool(self.get_parameter('enabled').value)
        self.robot_model = str(self.get_parameter('robot_model').value)
        self.reference_frame = str(self.get_parameter('reference_frame').value)
        self.model_to_base_translation = np.asarray(
            self.get_parameter('model_to_base_translation').value, dtype=float)
        self.model_to_base_rotation = Rotation.from_euler(
            'xyz', self.get_parameter('model_to_base_rpy').value).as_matrix()

        self.obstacles = self._load_obstacles_auto()
        self.model_states: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        # Track which graspable objects are currently being handled by the
        # grasp module (APPROACHING or ATTACHED). These are EXCLUDED from
        # publication — the grasp module's GraspStateUpdate takes over their
        # collision management in the CBF directly.
        self.suppressed_objects: set[str] = set()

        if not self.enabled:
            self.get_logger().info(
                'gazebo_groundtruth_obstacles: disabled (enabled:=false). '
                'No ground-truth obstacles will be published; the CBF will '
                'only see obstacles from another source (e.g. real perception).')
            return

        if not self.obstacles:
            self.get_logger().warn(
                'gazebo_groundtruth_obstacles: enabled but no obstacles were '
                'discovered (check world_sdf_path or obstacles_yaml); '
                'nothing will be published.')

        model_states_topic = str(self.get_parameter('model_states_topic').value)
        self.create_subscription(ModelStates, model_states_topic, self._model_states_cb, 10)

        # Subscribe to grasp state to suppress objects being grasped.
        grasp_state_topic = str(self.get_parameter('grasp_state_topic').value)
        self.create_subscription(GraspStateUpdate, grasp_state_topic, self._grasp_state_cb, 10)

        bbox_topic = str(self.get_parameter('bounding_boxes_topic').value)
        self.bbox_pub = self.create_publisher(MarkerArray, bbox_topic, 10)

        rate_hz = max(0.1, float(self.get_parameter('publish_rate_hz').value))
        self.timer = self.create_timer(1.0 / rate_hz, self._publish_obstacles)

        n_graspable = sum(1 for o in self.obstacles if o.get('graspable', False))
        n_static = len(self.obstacles) - n_graspable
        self.get_logger().info(
            f'gazebo_groundtruth_obstacles: ENABLED. Publishing '
            f'{n_static} static + {n_graspable} graspable obstacle(s) from '
            f'Gazebo on "{bbox_topic}" at {rate_hz:.1f} Hz. Graspable objects '
            f'will be suppressed when grasp module reports APPROACHING/ATTACHED.')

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

    def _load_obstacles_auto(self) -> list[dict[str, Any]]:
        """Load obstacles from SDF world file or fall back to obstacles_yaml."""
        world_sdf_path = str(self.get_parameter('world_sdf_path').value)
        if world_sdf_path:
            self.get_logger().info(
                f'Loading obstacles from SDF world file: {world_sdf_path}')
            return self._build_obstacles_from_sdf(world_sdf_path)
        # Backward compatibility: load from obstacles_yaml parameter.
        obstacles_yaml = str(self.get_parameter('obstacles_yaml').value)
        if obstacles_yaml.strip():
            self.get_logger().warn(
                'Using deprecated obstacles_yaml parameter. Prefer passing '
                'world_sdf_path for automatic obstacle discovery.')
        return self._load_obstacles(obstacles_yaml)

    def _build_obstacles_from_sdf(self, sdf_path: str) -> list[dict[str, Any]]:
        """Build obstacle list by parsing the SDF world file."""
        try:
            models = parse_world_sdf(sdf_path)
        except Exception as e:
            self.get_logger().error(f'Failed to parse SDF world file: {e}')
            return []

        obstacles = []
        for model in models:
            # All models from SDF are obstacles for the CBF.
            # static=True -> never graspable, static=False -> graspable (suppressed during grasp)
            entry: dict[str, Any] = {
                'gazebo_model': model['model_name'],
                'ns': model['model_name'],  # ns MUST equal gazebo_model for CBF/grasp coordination
                'graspable': not model['static'],
            }

            dims = model['dimensions']
            if model['shape_type'] == 'cylinder':
                entry['shape'] = 'cylinder'
                entry['dimensions'] = [dims['radius'] * 2.0, dims['length']]  # [diameter, length]
            elif model['shape_type'] == 'box':
                entry['shape'] = 'box'
                entry['dimensions'] = [dims['x'], dims['y'], dims['z']]  # full side lengths
            else:
                continue  # skip unknown shapes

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

    def _grasp_state_cb(self, msg: GraspStateUpdate) -> None:
        """Track which objects the grasp module is handling."""
        object_id = msg.object_id
        if not object_id:
            return

        if msg.grasp_phase in (GraspStateUpdate.APPROACHING, GraspStateUpdate.ATTACHED):
            if object_id not in self.suppressed_objects:
                self.suppressed_objects.add(object_id)
                self.get_logger().info(
                    f'Suppressing obstacle "{object_id}" (grasp module handling it).')
        elif msg.grasp_phase in (GraspStateUpdate.RELEASED, GraspStateUpdate.IDLE):
            if object_id in self.suppressed_objects:
                self.suppressed_objects.discard(object_id)
                self.get_logger().info(
                    f'Resuming obstacle "{object_id}" (grasp module released it).')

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

            # Skip objects currently being handled by the grasp module.
            # Match by gazebo_model name (same identifier used in grasp registry).
            is_graspable = bool(obstacle.get('graspable', False))
            if is_graspable and model_name in self.suppressed_objects:
                # Publish DELETE marker so CBF removes the obstacle geometry.
                del_marker = Marker()
                del_marker.header.frame_id = self.reference_frame
                del_marker.header.stamp = stamp
                del_marker.ns = str(obstacle.get('ns', 'obstacle_bbox'))
                del_marker.id = int(obstacle.get('id', index))
                del_marker.action = Marker.DELETE
                markers.markers.append(del_marker)
                continue

            state = self.model_states.get(model_name)
            if state is None:
                continue  # Model not spawned in this world (or not yet seen).
            pose = self._world_to_base_pose(*state)
            if pose is None:
                continue  # Robot not yet reported in /model_states.
            position, orientation = pose

            shape = str(obstacle.get('shape', 'box')).lower()
            dimensions = obstacle.get('dimensions', None)
            if not dimensions:
                self.get_logger().warn(
                    f"gazebo_groundtruth_obstacles: obstacle '{model_name}' is "
                    "missing 'dimensions' entry; skipping.", once=True)
                continue

            marker = Marker()
            marker.header.frame_id = self.reference_frame
            marker.header.stamp = stamp
            marker.ns = str(obstacle.get('ns', 'obstacle_bbox'))
            marker.id = int(obstacle.get('id', index))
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
                # dimensions: [diameter, length]
                if len(dimensions) >= 2:
                    marker.scale.x = float(dimensions[0])  # diameter
                    marker.scale.y = float(dimensions[0])  # diameter
                    marker.scale.z = float(dimensions[1])  # length
                else:
                    continue
            else:
                # Default: box. dimensions: [sx, sy, sz] full side lengths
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
