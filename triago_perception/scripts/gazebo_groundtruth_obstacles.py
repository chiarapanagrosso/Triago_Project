#!/usr/bin/env python3
"""Gazebo-backed implementation of the canonical perceived-scene contract.

This node is the simulation counterpart of the RGB-D tabletop perception
pipeline.  SDF supplies immutable primitive geometry and attachment metadata;
``/model_states`` supplies live poses.  Both downstream products are derived
from the same in-memory :class:`PerceivedScene`:

* ``/perception/tracked_scene`` for semantic consumers such as grasp planning;
* ``/perception/bounding_boxes`` for the existing CBF collision interface.

Only one external-scene provider may run at a time.  In particular, do not run
this node together with the RGB-D ``scene_contract_adapter`` on the canonical
scene/bounding-box topics.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import rclpy
import yaml
from gazebo_msgs.msg import ModelStates
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from scipy.spatial.transform import Rotation
from triago_perception.sdf_world_parser import parse_world_sdf
from triago_perception_msgs.msg import PerceivedObject, PerceivedScene
from visualization_msgs.msg import Marker, MarkerArray


class GazeboGroundTruthObstacles(Node):
    """Publish one authoritative Gazebo scene for both CBF and grasping."""

    def __init__(self) -> None:
        super().__init__('gazebo_groundtruth_obstacles')

        self.declare_parameter('enabled', True)
        self.declare_parameter('robot_model', 'triago')
        self.declare_parameter('model_states_topic', '/model_states')
        self.declare_parameter('reference_frame', 'base_footprint')
        self.declare_parameter('tracked_scene_topic', '/perception/tracked_scene')
        self.declare_parameter('world_snapshot_topic', '/perception/world_snapshot')
        self.declare_parameter('bounding_boxes_topic', '/perception/bounding_boxes')
        self.declare_parameter('publish_rate_hz', 5.0)
        self.declare_parameter('model_to_base_translation', [0.0, 0.0, 0.0])
        self.declare_parameter('model_to_base_rpy', [0.0, 0.0, 0.0])
        self.declare_parameter('world_sdf_path', '')
        # Deprecated fallback retained for old launch files.
        self.declare_parameter('obstacles_yaml', '')

        self.enabled = bool(self.get_parameter('enabled').value)
        self.robot_model = str(self.get_parameter('robot_model').value)
        self.reference_frame = str(self.get_parameter('reference_frame').value)
        self.model_to_base_translation = np.asarray(
            self.get_parameter('model_to_base_translation').value, dtype=float)
        self.model_to_base_rotation = Rotation.from_euler(
            'xyz', self.get_parameter('model_to_base_rpy').value).as_matrix()

        self.objects = self._load_objects()
        self.model_states: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.scene_version = 1

        if not self.enabled:
            self.get_logger().info(
                'Gazebo scene provider disabled; no canonical scene or CBF '
                'bounding boxes will be published by this node.')
            return

        if not self.objects:
            self.get_logger().warn(
                'Gazebo scene provider enabled but no collision objects were '
                'discovered (check world_sdf_path or obstacles_yaml).')
            return

        self.create_subscription(
            ModelStates,
            str(self.get_parameter('model_states_topic').value),
            self._model_states_cb,
            10,
        )
        self.scene_pub = self.create_publisher(
            PerceivedScene,
            str(self.get_parameter('tracked_scene_topic').value),
            10,
        )
        snapshot_qos = QoSProfile(depth=1)
        snapshot_qos.reliability = ReliabilityPolicy.RELIABLE
        snapshot_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self.snapshot_pub = self.create_publisher(
            PerceivedScene,
            str(self.get_parameter('world_snapshot_topic').value),
            snapshot_qos,
        )
        self.bbox_pub = self.create_publisher(
            MarkerArray,
            str(self.get_parameter('bounding_boxes_topic').value),
            10,
        )

        rate_hz = max(0.1, float(self.get_parameter('publish_rate_hz').value))
        self.timer = self.create_timer(1.0 / rate_hz, self._publish_scene)
        self.get_logger().info(
            'Gazebo canonical scene provider enabled: %d SDF object(s), '
            'scene=%s, CBF boxes=%s, rate=%.1f Hz.'
            % (
                len(self.objects),
                self.get_parameter('tracked_scene_topic').value,
                self.get_parameter('bounding_boxes_topic').value,
                rate_hz,
            )
        )

    def _load_objects(self) -> list[dict[str, Any]]:
        world_sdf_path = str(self.get_parameter('world_sdf_path').value)
        if world_sdf_path:
            self.get_logger().info(
                f'Loading canonical Gazebo scene geometry from: {world_sdf_path}')
            try:
                return parse_world_sdf(world_sdf_path)
            except Exception as error:
                self.get_logger().error(f'Failed to parse SDF world file: {error}')
                return []

        raw_yaml = str(self.get_parameter('obstacles_yaml').value)
        if not raw_yaml.strip():
            return []
        try:
            entries = yaml.safe_load(raw_yaml)
        except yaml.YAMLError as error:
            self.get_logger().error(f'Invalid obstacles_yaml: {error}')
            return []
        if not isinstance(entries, list):
            return []

        converted = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            shape = str(entry.get('shape', 'box')).lower()
            dimensions = entry.get('dimensions', [])
            if shape == 'cylinder' and len(dimensions) >= 2:
                dims = {'radius': 0.5 * float(dimensions[0]), 'length': float(dimensions[1])}
            elif shape == 'sphere' and dimensions:
                dims = {'radius': 0.5 * float(dimensions[0])}
            elif len(dimensions) >= 3:
                shape = 'box'
                dims = {
                    'x': float(dimensions[0]),
                    'y': float(dimensions[1]),
                    'z': float(dimensions[2]),
                }
            else:
                continue
            converted.append({
                'model_name': str(entry.get('gazebo_model', entry.get('ns', ''))),
                'link_name': str(entry.get('gazebo_link', 'link')),
                'static': bool(entry.get('static', False)),
                'shape_type': shape,
                'dimensions': dims,
                'material_name': None,
            })
        return [entry for entry in converted if entry['model_name']]

    def _model_states_cb(self, msg: ModelStates) -> None:
        self.model_states.clear()
        for name, pose in zip(msg.name, msg.pose):
            position = np.array(
                [pose.position.x, pose.position.y, pose.position.z], dtype=float)
            orientation = np.array(
                [pose.orientation.x, pose.orientation.y,
                 pose.orientation.z, pose.orientation.w], dtype=float)
            self.model_states[name] = (position, orientation)

    def _world_to_base_pose(self, world_position, world_orientation):
        robot_state = self.model_states.get(self.robot_model)
        if robot_state is None:
            return None
        world_model_position, world_model_orientation = robot_state
        world_model_rotation = Rotation.from_quat(world_model_orientation).as_matrix()
        world_base_rotation = world_model_rotation @ self.model_to_base_rotation
        world_base_position = (
            world_model_position
            + world_model_rotation @ self.model_to_base_translation)
        base_world_rotation = world_base_rotation.T
        base_position = base_world_rotation @ (world_position - world_base_position)
        base_rotation = (
            base_world_rotation
            @ Rotation.from_quat(world_orientation).as_matrix())
        return base_position, Rotation.from_matrix(base_rotation).as_quat()

    @staticmethod
    def _shape_and_dimensions(model: dict[str, Any]):
        shape = str(model['shape_type']).lower()
        dims = model['dimensions']
        if shape == 'cylinder':
            return (
                PerceivedObject.SHAPE_CYLINDER,
                [2.0 * float(dims['radius']), float(dims['length'])],
            )
        if shape == 'sphere':
            return (
                PerceivedObject.SHAPE_SPHERE,
                [2.0 * float(dims['radius'])],
            )
        if shape == 'box':
            return (
                PerceivedObject.SHAPE_BOX,
                [float(dims['x']), float(dims['y']), float(dims['z'])],
            )
        return PerceivedObject.SHAPE_UNKNOWN, []

    def _build_scene(self) -> PerceivedScene:
        scene = PerceivedScene()
        scene.header.frame_id = self.reference_frame
        scene.header.stamp = self.get_clock().now().to_msg()
        scene.scene_version = self.scene_version
        scene.converged = True
        scene.stale = False
        scene.source = 'gazebo_groundtruth'

        for track_id, model in enumerate(self.objects, start=1):
            model_name = str(model['model_name'])
            state = self.model_states.get(model_name)
            if state is None:
                continue
            pose = self._world_to_base_pose(*state)
            if pose is None:
                continue
            position, orientation = pose
            shape_type, dimensions = self._shape_and_dimensions(model)
            if shape_type == PerceivedObject.SHAPE_UNKNOWN or not dimensions:
                continue

            obj = PerceivedObject()
            obj.object_id = model_name
            obj.track_id = track_id
            obj.role = (
                PerceivedObject.ROLE_OBSTACLE
                if bool(model.get('static', False))
                else PerceivedObject.ROLE_GRASPABLE)
            obj.shape_type = shape_type
            obj.shape_confidence = 1.0
            obj.shape_fit_rms = 0.0
            obj.shape_inlier_ratio = 1.0
            obj.pose.position.x = float(position[0])
            obj.pose.position.y = float(position[1])
            obj.pose.position.z = float(position[2])
            obj.pose.orientation.x = float(orientation[0])
            obj.pose.orientation.y = float(orientation[1])
            obj.pose.orientation.z = float(orientation[2])
            obj.pose.orientation.w = float(orientation[3])
            obj.dimensions = dimensions
            obj.confidence = 1.0
            obj.dimension_variance = [0.0] * len(dimensions)
            obj.last_seen = scene.header.stamp
            obj.lifecycle_state = PerceivedObject.STATE_CONFIRMED
            obj.attachment_model = model_name
            obj.attachment_link = str(model.get('link_name', 'link'))
            scene.objects.append(obj)

        return scene

    @staticmethod
    def _scene_to_markers(scene: PerceivedScene) -> MarkerArray:
        markers = MarkerArray()
        for index, obj in enumerate(scene.objects):
            marker = Marker()
            marker.header = scene.header
            marker.ns = obj.object_id
            marker.id = index
            marker.action = Marker.ADD
            marker.pose = obj.pose
            marker.color.r = 0.6
            marker.color.g = 0.3
            marker.color.b = 0.0
            marker.color.a = 0.35

            if obj.shape_type == PerceivedObject.SHAPE_CYLINDER:
                if len(obj.dimensions) < 2:
                    continue
                marker.type = Marker.CYLINDER
                marker.scale.x = float(obj.dimensions[0])
                marker.scale.y = float(obj.dimensions[0])
                marker.scale.z = float(obj.dimensions[1])
            elif obj.shape_type == PerceivedObject.SHAPE_SPHERE:
                if not obj.dimensions:
                    continue
                marker.type = Marker.SPHERE
                marker.scale.x = float(obj.dimensions[0])
                marker.scale.y = float(obj.dimensions[0])
                marker.scale.z = float(obj.dimensions[0])
            else:
                if len(obj.dimensions) < 3:
                    continue
                marker.type = Marker.CUBE
                marker.scale.x = float(obj.dimensions[0])
                marker.scale.y = float(obj.dimensions[1])
                marker.scale.z = float(obj.dimensions[2])
            markers.markers.append(marker)
        return markers

    def _publish_scene(self) -> None:
        scene = self._build_scene()
        if not scene.objects:
            return
        self.scene_pub.publish(scene)
        self.snapshot_pub.publish(scene)
        self.bbox_pub.publish(self._scene_to_markers(scene))


def main() -> None:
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
