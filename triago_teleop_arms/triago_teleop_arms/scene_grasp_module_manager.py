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
from scipy.spatial.transform import Rotation

from triago_cbf_msgs.msg import HandoverSkillActivation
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
        self._snapshot_received = False
        # The handover coordinator publishes the exact object-relative
        # pre-grasp used to generalize the receiver's learned ProDMP.  Cache it
        # per receiver so grasp execution cannot independently choose another
        # face, height, orientation branch, or standoff at button press.
        self._handover_candidate_locks: dict[str, dict[str, Any]] = {}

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
            self._live_scene_callback,
            10,
        )
        snapshot_qos = QoSProfile(depth=1)
        snapshot_qos.reliability = ReliabilityPolicy.RELIABLE
        snapshot_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self.snapshot_subscription = manager.create_subscription(
            PerceivedScene,
            str(manager.get_parameter('grasp_module.snapshot_topic').value),
            self._snapshot_callback,
            snapshot_qos,
        )
        handover_qos = QoSProfile(depth=1)
        handover_qos.reliability = ReliabilityPolicy.RELIABLE
        handover_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self.handover_skill_subscription = manager.create_subscription(
            HandoverSkillActivation,
            str(manager.get_parameter('grasp_module.handover_skill_topic').value),
            self._handover_skill_callback,
            handover_qos,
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
            'grasp_module.handover_skill_topic': 'handover/left_skill_command',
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

    def _refresh_attached_object_states(self) -> None:
        """Keep receiver grasp candidates on the live held-object pose."""
        for arm in ('left', 'right'):
            candidate = self.attached[arm]
            if candidate is None:
                continue
            position, orientation = self._attached_object_pose(arm)
            if position is None or orientation is None:
                continue
            pose = (
                np.asarray(position, dtype=float).copy(),
                np.asarray(orientation, dtype=float).copy(),
            )
            self.model_states[candidate.model] = pose
            self.model_states[candidate.object_id] = pose

    def _update_continuous_tracking(self) -> None:
        self._refresh_attached_object_states()
        # The task-level handover target follows the held object. Do not let
        # the base tracker's ordinary world-fixed hysteresis lock bypass the
        # candidate override on the next update.
        for arm in self._handover_candidate_locks:
            self._locked_tracking[arm] = None
            self._locked_object_orientation[arm] = None
        super()._update_continuous_tracking()

    def _handover_skill_callback(self, msg: HandoverSkillActivation) -> None:
        """Cache/clear the coordinator's immutable receiver pre-grasp."""
        arm = str(msg.receiver_arm).strip().lower()
        if arm not in ('left', 'right'):
            return
        if not msg.active:
            self._handover_candidate_locks.pop(arm, None)
            if hasattr(self, '_locked_tracking'):
                self._locked_tracking[arm] = None
                self._locked_object_orientation[arm] = None
            return

        transform = msg.candidate_object_to_pregrasp
        relative_position = np.array([
            transform.translation.x,
            transform.translation.y,
            transform.translation.z,
        ], dtype=float)
        relative_orientation = np.array([
            transform.rotation.x,
            transform.rotation.y,
            transform.rotation.z,
            transform.rotation.w,
        ], dtype=float)
        norm = float(np.linalg.norm(relative_orientation))
        if (not msg.object_id or not np.all(np.isfinite(relative_position))
                or not np.all(np.isfinite(relative_orientation)) or norm < 1e-6):
            self.manager.get_logger().error(
                'Ignoring invalid handover candidate lock for receiver %s.' % arm)
            return

        self._handover_candidate_locks[arm] = {
            'object_id': str(msg.object_id),
            'candidate_id': int(msg.candidate_id),
            'relative_position': relative_position,
            'relative_orientation': relative_orientation / norm,
        }
        if hasattr(self, '_locked_tracking'):
            self._locked_tracking[arm] = None
            self._locked_object_orientation[arm] = None
        self.manager.get_logger().info(
            "Locked handover candidate %d for %s/%s; the grasp tracker and "
            "left ProDMP now share the same object-relative pre-grasp."
            % (int(msg.candidate_id), arm, msg.object_id))

    def _compose_handover_candidate(self, arm: str) -> dict[str, Any] | None:
        """Compose one active handover candidate with the live object pose."""
        lock = self._handover_candidate_locks.get(arm)
        if lock is None or self.state.get(arm) != self.IDLE:
            return None
        object_id = lock['object_id']
        held_by = self._object_holder(object_id)
        if held_by is None or held_by == arm:
            return None

        solver_entry = self._box_solvers.get(object_id)
        cylinder_entries = getattr(self, '_manifolds', {}).get(object_id)
        object_config = self.registry.get(object_id)
        if object_config is None or (solver_entry is None and not cylinder_entries):
            return None
        model = str(object_config.get('gazebo_model', object_id))
        state = self.model_states.get(model)
        if state is None:
            state = self.model_states.get(object_id)
        if state is None:
            return None
        pose = self._world_to_base_pose(*state)
        if pose is None:
            return None
        object_position, object_orientation = pose

        object_rotation = Rotation.from_quat(object_orientation)
        pregrasp_position = (
            object_position + object_rotation.apply(lock['relative_position']))
        pregrasp_orientation = (
            object_rotation
            * Rotation.from_quat(lock['relative_orientation'])).as_quat()

        if solver_entry is None:
            # Cylinder: the locked pregrasp is authoritative; the contact
            # point is on the axis (plus the manifold's grasp radius) at the
            # pregrasp's own height, so it does not depend on the standoff
            # distance either side used.
            manifold = cylinder_entries[0][2]
            axis_world = object_rotation.apply(manifold.cylinder_axis)
            height = float(np.dot(pregrasp_position - object_position, axis_world))
            outward = -Rotation.from_quat(pregrasp_orientation).apply(
                manifold.approach_axis_grasp)
            grasp_position = (
                object_position + height * axis_world
                + manifold.grasp_radius * outward)
            return self._handover_candidate_result(
                arm, object_id, model, object_config, object_position,
                object_orientation, pregrasp_position, pregrasp_orientation,
                grasp_position, lock)

        _object_config, solver, box_dimensions = solver_entry
        candidates = solver.solve(
            object_position,
            object_orientation,
            box_dimensions,
            ee_position=pregrasp_position,
        )[:8]
        if not candidates:
            return None

        # The activation transform is authoritative. Candidate matching is
        # used only to recover the corresponding contact position.
        def candidate_error(candidate):
            candidate_pregrasp, candidate_orientation, _grasp = candidate
            position_error = float(np.linalg.norm(
                np.asarray(candidate_pregrasp) - pregrasp_position))
            orientation_error = float((
                Rotation.from_quat(pregrasp_orientation).inv()
                * Rotation.from_quat(candidate_orientation)).magnitude())
            return position_error + 0.1 * orientation_error

        _solver_pregrasp, _solver_orientation, grasp_position = min(
            candidates, key=candidate_error)
        return self._handover_candidate_result(
            arm, object_id, model, object_config, object_position,
            object_orientation, pregrasp_position, pregrasp_orientation,
            grasp_position, lock)

    def _handover_candidate_result(
        self, arm, object_id, model, object_config, object_position,
        object_orientation, pregrasp_position, pregrasp_orientation,
        grasp_position, lock,
    ) -> dict[str, Any] | None:
        ee_position = getattr(self.manager, f'p_real_{arm}')
        ee_orientation = getattr(self.manager, f'q_real_{arm}')
        if ee_position is None or ee_orientation is None:
            return None
        position_error = float(np.linalg.norm(
            ee_position - pregrasp_position))
        orientation_error = float((
            Rotation.from_quat(pregrasp_orientation).inv()
            * Rotation.from_quat(ee_orientation)).magnitude())

        return {
            'object_id': object_id,
            'model': model,
            'link': str(object_config.get('gazebo_link', 'link')),
            'object_position': object_position,
            'object_orientation': object_orientation,
            'pregrasp_position': pregrasp_position,
            'pregrasp_orientation': pregrasp_orientation,
            'grasp_position': np.asarray(grasp_position, dtype=float),
            'position_error': position_error,
            'orientation_error': orientation_error,
            'grasp_type': 'lateral',
            'handover_candidate_id': lock['candidate_id'],
        }

    def _override_continuous_tracking_candidate(
        self,
        arm: str,
        result: dict | None,
        object_orientation: np.ndarray | None,
        grasp_type: str,
    ) -> tuple[dict | None, np.ndarray | None, str]:
        if arm not in self._handover_candidate_locks:
            return result, object_orientation, grasp_type
        locked_result = self._compose_handover_candidate(arm)
        if locked_result is None:
            # Never silently fall back to a separately selected target while
            # an explicit learned-skill contract is active. Wait until the
            # held-object pose/geometry needed to compose it is available.
            return None, None, 'lateral'
        return locked_result, locked_result['object_orientation'], 'lateral'

    def _apply_handover_candidate_locks(self) -> None:
        """Apply active locks directly (used by focused contract tests).

        The ordinary tracker remains unchanged outside an active handover.  For
        the receiver, recompose the activation's object-relative pre-grasp with
        the live held-object pose every update, and use the box solver only to
        recover the matching contact point.  This prevents the tracker from
        reselecting a different face/Z branch or applying a different standoff.
        """
        for arm in tuple(self._handover_candidate_locks):
            locked_result = self._compose_handover_candidate(arm)
            if locked_result is None:
                continue
            self.continuous_tracking[arm] = locked_result

            object_position = locked_result['object_position']
            object_orientation = locked_result['object_orientation']
            ee_position = getattr(self.manager, f'p_real_{arm}')
            ee_orientation = getattr(self.manager, f'q_real_{arm}')
            position_error = locked_result['position_error']
            orientation_error = locked_result['orientation_error']

            axis_error, plane_error, centering_error = (
                self._check_lateral_grasp_alignment(
                    ee_position,
                    ee_orientation,
                    object_orientation,
                    object_position,
                ))
            self.continuous_feasible[arm] = bool(
                position_error <= self.grasp_position_threshold_enter
                and orientation_error <= self.grasp_orientation_threshold_enter
                and axis_error <= self.axis_alignment_threshold_enter
                and plane_error <= self.plane_perpendicularity_threshold_enter
                and centering_error <= self.centering_threshold_enter)

            error_msg = self._float64_multi_array_msg_type()
            error_msg.data = [
                position_error,
                orientation_error,
                1.0 if self.continuous_feasible[arm] else 0.0,
                1.0,
            ]
            self.grasp_error_pub[arm].publish(error_msg)

    # ------------------------------------------------------------------
    # Canonical scene ingestion.
    # ------------------------------------------------------------------
    def _live_scene_callback(self, scene: PerceivedScene) -> None:
        """Use live geometry only until the explorer publishes its snapshot."""
        if self._snapshot_received:
            return
        self._scene_callback(scene)

    def _snapshot_callback(self, scene: PerceivedScene) -> None:
        """Lock the final valid geometry against delayed live-scene samples."""
        if scene.stale:
            return
        if scene.header.frame_id and scene.header.frame_id != self.reference_frame:
            self._scene_callback(scene)
            return
        self._scene_callback(scene)
        self._snapshot_received = True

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
