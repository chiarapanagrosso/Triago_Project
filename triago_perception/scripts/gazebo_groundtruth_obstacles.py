#!/usr/bin/env python3
"""Gazebo-backed implementation of the canonical perceived-scene contract.

This node is the simulation counterpart of the RGB-D tabletop perception
pipeline.  SDF supplies immutable primitive geometry and attachment metadata;
``/model_states`` supplies live poses.  Both downstream products are derived
from the same in-memory :class:`PerceivedScene`:

* ``/perception/tracked_scene`` for semantic consumers such as grasp planning;
* ``/perception/bounding_boxes`` for the existing CBF collision interface.
* ``/perception/world_snapshot`` and ``/perception/world_snapshot_markers`` as
  durable semantic and RViz snapshots for late-joining consumers.

Only one external-scene provider may run at a time.  In particular, do not run
this node together with the RGB-D classifier on the canonical
scene/bounding-box topics.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Any, Optional

import numpy as np
import rclpy
from gazebo_msgs.msg import ModelStates
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from triago_perception.head_motion_geometry import (
    matrix_to_quaternion_xyzw,
    quaternion_xyzw_to_matrix,
)
from triago_perception_msgs.msg import PerceivedObject, PerceivedScene
from visualization_msgs.msg import Marker, MarkerArray


_SKIP_MODEL_NAMES = {"ground_plane", "sun"}


def _geometry_dimensions(
    geometry: ET.Element,
) -> tuple[Optional[str], Optional[dict[str, float]]]:
    """Extract the primitive type and dimensions from one SDF geometry."""

    cylinder = geometry.find("cylinder")
    if cylinder is not None:
        radius = cylinder.find("radius")
        length = cylinder.find("length")
        if radius is not None and length is not None:
            return "cylinder", {
                "radius": float(radius.text.strip()),
                "length": float(length.text.strip()),
            }

    box = geometry.find("box")
    if box is not None:
        size = box.find("size")
        values = size.text.strip().split() if size is not None else []
        if len(values) == 3:
            return "box", dict(zip(("x", "y", "z"), map(float, values)))

    sphere = geometry.find("sphere")
    if sphere is not None:
        radius = sphere.find("radius")
        if radius is not None:
            return "sphere", {"radius": float(radius.text.strip())}

    return None, None


def parse_world_sdf(sdf_path: str) -> list[dict[str, Any]]:
    """Read local collision primitives from a Gazebo SDF world."""

    root = ET.parse(sdf_path).getroot()
    world = root if root.tag == "world" else root.find("world")
    if world is None:
        return []

    objects = []
    for model in world.findall("model"):
        model_name = model.get("name", "")
        link = model.find("link")
        if model_name in _SKIP_MODEL_NAMES or link is None:
            continue
        collision = link.find("collision")
        geometry = collision.find("geometry") if collision is not None else None
        if geometry is None:
            continue
        shape_type, dimensions = _geometry_dimensions(geometry)
        if shape_type is None:
            continue
        static_element = model.find("static")
        objects.append(
            {
                "model_name": model_name,
                "static": (
                    static_element is not None
                    and static_element.text is not None
                    and static_element.text.strip().lower() == "true"
                ),
                "link_name": link.get("name", ""),
                "shape_type": shape_type,
                "dimensions": dimensions,
            }
        )
    return objects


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
        self.declare_parameter(
            'world_snapshot_markers_topic',
            '/perception/world_snapshot_markers')
        self.declare_parameter('bounding_boxes_topic', '/perception/bounding_boxes')
        self.declare_parameter('publish_rate_hz', 5.0)
        self.declare_parameter('model_to_base_translation', [0.0, 0.0, 0.0])
        self.declare_parameter('model_to_base_rpy', [0.0, 0.0, 0.0])
        self.declare_parameter('world_sdf_path', '')

        self.enabled = bool(self.get_parameter('enabled').value)
        self.robot_model = str(self.get_parameter('robot_model').value)
        self.reference_frame = str(self.get_parameter('reference_frame').value)
        self.model_to_base_translation = np.asarray(
            self.get_parameter('model_to_base_translation').value, dtype=float)
        self.model_to_base_rotation = self._rotation_from_rpy(
            self.get_parameter('model_to_base_rpy').value)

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
                'discovered (check world_sdf_path).')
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
        self.snapshot_markers_pub = self.create_publisher(
            MarkerArray,
            str(self.get_parameter('world_snapshot_markers_topic').value),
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

        return []

    def _model_states_cb(self, msg: ModelStates) -> None:
        self.model_states.clear()
        for name, pose in zip(msg.name, msg.pose):
            position = np.array(
                [pose.position.x, pose.position.y, pose.position.z], dtype=float)
            orientation = np.array(
                [pose.orientation.x, pose.orientation.y,
                 pose.orientation.z, pose.orientation.w], dtype=float)
            self.model_states[name] = (position, orientation)

    @staticmethod
    def _rotation_from_rpy(rpy) -> np.ndarray:
        roll, pitch, yaw = np.asarray(rpy, dtype=float)
        cr, sr = np.cos(roll), np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw), np.sin(yaw)
        return np.asarray(
            [
                [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                [-sp, cp * sr, cp * cr],
            ],
            dtype=float,
        )

    def _world_to_base_pose(self, world_position, world_orientation):
        robot_state = self.model_states.get(self.robot_model)
        if robot_state is None:
            return None
        world_model_position, world_model_orientation = robot_state
        world_model_rotation = quaternion_xyzw_to_matrix(world_model_orientation)
        world_base_rotation = world_model_rotation @ self.model_to_base_rotation
        world_base_position = (
            world_model_position
            + world_model_rotation @ self.model_to_base_translation)
        base_world_rotation = world_base_rotation.T
        base_position = base_world_rotation @ (world_position - world_base_position)
        base_rotation = base_world_rotation @ quaternion_xyzw_to_matrix(
            world_orientation
        )
        return base_position, matrix_to_quaternion_xyzw(base_rotation)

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
    def _scene_to_markers(
        scene: PerceivedScene,
        namespace: str | None = None,
    ) -> MarkerArray:
        markers = MarkerArray()
        for index, obj in enumerate(scene.objects):
            marker = Marker()
            marker.header = scene.header
            marker.ns = obj.object_id if namespace is None else namespace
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
        live_markers = self._scene_to_markers(scene)
        snapshot_markers = self._scene_to_markers(
            scene, namespace='world_snapshot/objects')
        self.scene_pub.publish(scene)
        self.snapshot_pub.publish(scene)
        self.snapshot_markers_pub.publish(snapshot_markers)
        self.bbox_pub.publish(live_markers)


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
