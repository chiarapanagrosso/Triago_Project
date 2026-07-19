"""Perceived-scene-backed grasp geometry for TRIAGo.

The base :mod:`grasp_module_manager` owns the grasp transaction state machine,
attachment backend and pose solvers. This focused extension replaces only its
external geometry source:

* no SDF parsing inside grasping;
* no direct ``/model_states`` geometry subscription;
* subscriptions to the live and frozen canonical ``PerceivedScene`` contract
  used by both Gazebo ground truth and RGB-D perception.

Per-shape grasp strategy YAML remains local configuration because it describes
*how* to grasp a primitive, not the primitive geometry itself.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import yaml
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from triago_perception_msgs.msg import PerceivedObject, PerceivedScene

from .grasp_module_manager import (
    ContinuousGraspManifold,
    DiscreteBoxGraspSolver,
    GraspModuleManager,
    TopDownGraspSolver,
)


class SceneGraspModuleManager(GraspModuleManager):
    """Consume graspable geometry exclusively from ``PerceivedScene``."""

    def __init__(self, manager):
        self._declare_scene_parameters(manager)
        self._scene_signature: tuple | None = None
        self._shape_strategies: dict[str, list[dict[str, Any]]] = {}
        self._scene_stale = True

        # The base constructor calls the virtual methods overridden below.
        # Returning empty registries prevents its legacy SDF discovery, and the
        # overridden model-state callback prevents direct Gazebo geometry use.
        super().__init__(manager)

        raw_strategies = str(manager.param('grasp_module.grasp_strategies_yaml'))
        self._shape_strategies = self._parse_strategies(raw_strategies)

        # The base class created this subscription unconditionally. Remove it:
        # canonical scene messages are the sole runtime geometry source.
        if self.model_states_sub is not None:
            manager.destroy_subscription(self.model_states_sub)
            self.model_states_sub = None

        self.scene_subscription = manager.create_subscription(
            PerceivedScene,
            str(manager.get_parameter('grasp_module.scene_topic').value),
            self._scene_callback,
            10,
        )
        snapshot_qos = QoSProfile(depth=1)
        snapshot_qos.reliability = ReliabilityPolicy.RELIABLE
        snapshot_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self.snapshot_subscription = manager.create_subscription(
            PerceivedScene,
            str(manager.get_parameter('grasp_module.snapshot_topic').value),
            self._scene_callback,
            snapshot_qos,
        )
        manager.get_logger().info(
            "Grasp geometry sources: live '%s', frozen '%s'. Legacy SDF "
            'parsing and /model_states geometry are disabled.'
            % (manager.get_parameter('grasp_module.scene_topic').value,
               manager.get_parameter('grasp_module.snapshot_topic').value)
        )

    @staticmethod
    def _declare_scene_parameters(manager) -> None:
        defaults = {
            'grasp_module.scene_topic': '/perception/tracked_scene',
            'grasp_module.snapshot_topic': '/perception/world_snapshot',
            # Zero preserves compatibility with the current RGB-D tracker while
            # its primitive-confidence estimator is still being tuned.
            'grasp_module.scene_min_object_confidence': 0.0,
            'grasp_module.scene_min_shape_confidence': 0.0,
            'grasp_module.scene_accept_occluded': True,
        }
        for name, default in defaults.items():
            if not manager.has_parameter(name):
                manager.declare_parameter(name, default)

    # ------------------------------------------------------------------
    # Disable the legacy independent geometry providers.
    # ------------------------------------------------------------------
    def _load_registry_auto_or_manual(self, manager) -> dict[str, dict[str, Any]]:
        legacy_sdf = str(manager.param('grasp_module.world_sdf_path')).strip()
        legacy_registry = str(manager.param('grasp_module.registry_yaml')).strip()
        if legacy_sdf or legacy_registry:
            manager.get_logger().info(
                'Ignoring grasp_module.world_sdf_path/registry_yaml: '
                'PerceivedScene is authoritative for object geometry.')
        return {}

    def _load_scene_auto_or_manual(self, manager) -> dict[str, dict[str, Any]]:
        return {}

    def _model_states_callback(self, _msg) -> None:
        # Intentionally unused. The subscription is destroyed after the base
        # constructor returns, but retaining this override also closes any race
        # during construction under a custom executor.
        return

    @staticmethod
    def _world_to_base_pose(position, orientation):
        """Scene poses already use the grasp/QP reference frame."""
        return np.asarray(position, dtype=float), np.asarray(orientation, dtype=float)

    # ------------------------------------------------------------------
    # Canonical scene ingestion.
    # ------------------------------------------------------------------
    def _scene_callback(self, scene: PerceivedScene) -> None:
        if scene.header.frame_id and scene.header.frame_id != self.reference_frame:
            self.manager.get_logger().error(
                "Ignoring PerceivedScene in frame '%s'; grasp module requires '%s'."
                % (scene.header.frame_id, self.reference_frame)
            )
            return

        if scene.stale:
            if not self._scene_stale:
                self.manager.get_logger().warn(
                    'PerceivedScene became stale; preserving the last valid '
                    'grasp geometry but not accepting structural updates.')
            self._scene_stale = True
            return

        self._scene_stale = False
        min_object_confidence = float(
            self.manager.get_parameter(
                'grasp_module.scene_min_object_confidence').value)
        min_shape_confidence = float(
            self.manager.get_parameter(
                'grasp_module.scene_min_shape_confidence').value)
        accept_occluded = bool(
            self.manager.get_parameter('grasp_module.scene_accept_occluded').value)

        registry: dict[str, dict[str, Any]] = {}
        states: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        for obj in scene.objects:
            if obj.role != PerceivedObject.ROLE_GRASPABLE:
                continue
            if obj.lifecycle_state == PerceivedObject.STATE_TENTATIVE:
                continue
            if obj.lifecycle_state == PerceivedObject.STATE_STALE:
                continue
            if (obj.lifecycle_state == PerceivedObject.STATE_OCCLUDED
                    and not accept_occluded):
                continue
            if float(obj.confidence) < min_object_confidence:
                continue
            if float(obj.shape_confidence) < min_shape_confidence:
                continue

            entry = self._registry_entry(obj)
            if entry is None:
                continue
            registry[obj.object_id] = entry

            pose = (
                np.asarray([
                    obj.pose.position.x,
                    obj.pose.position.y,
                    obj.pose.position.z,
                ], dtype=float),
                np.asarray([
                    obj.pose.orientation.x,
                    obj.pose.orientation.y,
                    obj.pose.orientation.z,
                    obj.pose.orientation.w,
                ], dtype=float),
            )
            # Candidate tracking indexes poses through gazebo_model for legacy
            # compatibility. In simulation this is attachment_model; in real
            # perception it falls back to the stable object ID.
            states[entry['gazebo_model']] = pose
            states[obj.object_id] = pose

        # Once attached, perception can temporarily lose/occlude the object.
        # Preserve its last trusted geometry until the transaction publishes
        # RELEASED; the held-object pose itself is reconstructed from the EE.
        protected_ids = {
            candidate.object_id
            for candidate in [*self.attached.values(), *self.context.values()]
            if candidate is not None
        }
        for object_id in protected_ids:
            if object_id in registry:
                continue
            old_entry = self.registry.get(object_id)
            if old_entry is None:
                continue
            registry[object_id] = old_entry
            model = str(old_entry.get('gazebo_model', object_id))
            old_pose = self.model_states.get(model) or self.model_states.get(object_id)
            if old_pose is not None:
                states[model] = old_pose
                states[object_id] = old_pose

        signature = self._registry_signature(registry)
        self.registry = registry
        self.model_states = states
        if signature != self._scene_signature:
            self._scene_signature = signature
            self._rebuild_solvers()
            self.manager.get_logger().info(
                'Updated grasp registry from PerceivedScene: %d graspable object(s).'
                % len(self.registry)
            )

    @staticmethod
    def _parse_strategies(raw_yaml: str) -> dict[str, list[dict[str, Any]]]:
        if not raw_yaml.strip():
            return {}
        try:
            data = yaml.safe_load(raw_yaml) or {}
        except yaml.YAMLError:
            return {}
        strategies = data.get('grasp_strategies', {})
        if not isinstance(strategies, dict):
            return {}
        normalized: dict[str, list[dict[str, Any]]] = {}
        for shape, entries in strategies.items():
            if isinstance(entries, dict):
                entries = [entries]
            if isinstance(entries, list):
                normalized[str(shape).lower()] = [
                    entry for entry in entries if isinstance(entry, dict)]
        return normalized

    def _registry_entry(self, obj: PerceivedObject):
        dimensions = [float(value) for value in obj.dimensions]
        if obj.shape_type == PerceivedObject.SHAPE_CYLINDER:
            if len(dimensions) < 2 or dimensions[0] <= 0.0 or dimensions[1] <= 0.0:
                return None
            shape = 'cylinder'
            diameter, height = dimensions[:2]
            visualization_dimensions = [0.5 * diameter, height]
            collision_dimensions = [0.5 * diameter, 0.5 * height, 0.0]
            collision_type = 'cylinder'
        elif obj.shape_type == PerceivedObject.SHAPE_BOX:
            if len(dimensions) < 3 or any(value <= 0.0 for value in dimensions[:3]):
                return None
            shape = 'box'
            x_size, y_size, z_size = dimensions[:3]
            visualization_dimensions = [x_size, y_size, z_size]
            collision_dimensions = [0.5 * x_size, 0.5 * y_size, 0.5 * z_size]
            collision_type = 'box'
        else:
            # UNKNOWN geometry remains a conservative CBF obstacle but is not
            # eligible for grasp generation until perception selects a primitive.
            return None

        strategies = self._shape_strategies.get(shape, [])
        if not strategies:
            return None

        grasps = []
        for strategy in strategies:
            generator = str(strategy.get('generator', 'cylinder_lateral'))
            if generator == 'cylinder_lateral':
                radius = collision_dimensions[0]
                grasps.append({
                    'name': f'lateral_{len(grasps)}',
                    'generator': generator,
                    'cylinder_axis_object': strategy.get(
                        'cylinder_axis_object', [0.0, 0.0, 1.0]),
                    'ee_z_direction_object': strategy.get(
                        'ee_z_direction_object', [0.0, 0.0, -1.0]),
                    'position': [
                        radius * float(strategy.get('grasp_offset_radius_scale', 0.0)),
                        0.0,
                        0.0,
                    ],
                    'approach_axis_grasp': strategy.get(
                        'approach_axis_grasp', [1.0, 0.0, 0.0]),
                })
            elif generator in ('top_down', 'discrete_box', 'top_down_only'):
                grasps.append({
                    'name': f'{generator}_{len(grasps)}',
                    'generator': generator,
                })

        if not grasps:
            return None

        attachment_model = str(obj.attachment_model).strip() or obj.object_id
        attachment_link = str(obj.attachment_link).strip() or 'link'
        return {
            'gazebo_model': attachment_model,
            'gazebo_link': attachment_link,
            'attachment_model': attachment_model,
            'attachment_link': attachment_link,
            'visualization': {
                'shape': 'cylinder' if shape == 'cylinder' else 'cube',
                'dimensions': visualization_dimensions,
                'color': self._gazebo_material_to_color(None, shape),
            },
            'collision_shape': {
                'type': collision_type,
                'dimensions': collision_dimensions,
            },
            'grasps': grasps,
        }

    @staticmethod
    def _registry_signature(registry: dict[str, dict[str, Any]]) -> tuple:
        signature = []
        for object_id, entry in sorted(registry.items()):
            collision = entry.get('collision_shape', {})
            signature.append((
                object_id,
                str(collision.get('type', '')),
                tuple(round(float(value), 6)
                      for value in collision.get('dimensions', [])),
                str(entry.get('gazebo_model', '')),
                str(entry.get('gazebo_link', '')),
                tuple(str(grasp.get('generator', ''))
                      for grasp in entry.get('grasps', [])),
            ))
        return tuple(signature)

    # ------------------------------------------------------------------
    # Rebuild the base class's primitive-specific solvers after a scene
    # structural change. Pose-only updates do not rebuild these objects.
    # ------------------------------------------------------------------
    def _rebuild_solvers(self) -> None:
        self._manifolds = {}
        self._box_solvers = {}
        self._top_down_solvers = {}
        self._locked_tracking = {'left': None, 'right': None}
        self._locked_object_orientation = {'left': None, 'right': None}

        for object_id, object_config in self.registry.items():
            visualization = object_config.get('visualization', {})
            dimensions = visualization.get('dimensions')
            if (dimensions is not None and len(dimensions) >= 2
                    and visualization.get('shape', '').lower() == 'cylinder'):
                half_height = float(dimensions[1]) / 2.0
                margin = min(self.manifold_height_margin, max(0.0, half_height))
                height_range = (-half_height + margin, half_height - margin)
            else:
                height_range = (0.0, 0.0)

            for grasp in object_config.get('grasps', []):
                generator = grasp.get('generator', '')
                if generator == 'cylinder_lateral':
                    try:
                        cylinder_axis = self._unit_vector(
                            grasp.get('cylinder_axis_object', [0.0, 0.0, 1.0]))
                        ee_z_direction = self._unit_vector(
                            grasp.get('ee_z_direction_object', cylinder_axis))
                        approach_axis = self._unit_vector(
                            grasp.get('approach_axis_grasp', [1.0, 0.0, 0.0]))
                        grasp_offset = np.asarray(
                            grasp.get('position', [0.0, 0.0, 0.0]), dtype=float)
                    except (TypeError, ValueError):
                        continue
                    manifold = ContinuousGraspManifold(
                        cylinder_axis_object=cylinder_axis,
                        ee_z_direction_object=ee_z_direction,
                        grasp_offset=grasp_offset,
                        approach_axis_grasp=approach_axis,
                        pregrasp_distance=self.pregrasp_distance,
                        height_range=height_range,
                    )
                    self._manifolds.setdefault(object_id, []).append(
                        (object_id, object_config, manifold))

                elif generator in ('top_down', 'discrete_box'):
                    collision_dims = object_config.get(
                        'collision_shape', {}).get(
                            'dimensions', [0.02, 0.02, 0.04])
                    box_dims = {
                        'x': 2.0 * float(collision_dims[0]),
                        'y': 2.0 * float(collision_dims[1]),
                        'z': 2.0 * float(collision_dims[2]),
                    }
                    if object_id not in self._box_solvers:
                        self._box_solvers[object_id] = (
                            object_config,
                            DiscreteBoxGraspSolver(
                                pregrasp_distance=self.pregrasp_distance,
                                top_down_pregrasp_distance=(
                                    self.top_down_pregrasp_distance)),
                            box_dims,
                        )

                elif generator == 'top_down_only':
                    if object_id in self._top_down_solvers:
                        continue
                    viz_dims = visualization.get('dimensions')
                    if (visualization.get('shape', '').lower() == 'cylinder'
                            and viz_dims and len(viz_dims) >= 2):
                        half_height = float(viz_dims[1]) / 2.0
                    elif viz_dims and len(viz_dims) >= 3:
                        half_height = float(viz_dims[2]) / 2.0
                    else:
                        half_height = 0.06
                    self._top_down_solvers[object_id] = (
                        object_config,
                        TopDownGraspSolver(
                            pregrasp_distance=self.top_down_pregrasp_distance,
                            half_height=half_height),
                    )
