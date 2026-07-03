"""Simulation grasp transaction manager shared by every teleoperation strategy.

The manager is deliberately owned by :class:`TargetManager`: it is the only
component allowed to publish QP targets and gripper trajectories.  Input
strategies merely request ``open`` or ``close`` for an arm.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import yaml
from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import TransformStamped
from linkattacher_msgs.srv import AttachLink, DetachLink
from scipy.spatial.transform import Rotation
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray


@dataclass
class GraspCandidate:
    """A configured object grasp expressed in the world frame."""

    object_id: str
    grasp_name: str
    model: str
    link: str
    grasp_position: np.ndarray
    grasp_orientation: np.ndarray
    pregrasp_position: np.ndarray
    score: float


class GraspModuleManager:
    """Execute select, approach, close, attach, lift, and release operations."""

    IDLE = 'IDLE'
    PREGRASP = 'PREGRASP'
    FINAL_APPROACH = 'FINAL_APPROACH'
    CLOSE = 'CLOSE'
    ATTACH = 'ATTACH'
    LIFT = 'LIFT'
    HOLD = 'HOLD'
    DETACH = 'DETACH'
    ERROR = 'ERROR'

    def __init__(self, manager):
        self.manager = manager
        self.enabled = bool(manager.param('grasp_module.enabled'))
        self.robot_model = str(manager.param('grasp_module.robot_model'))
        self.model_states: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.state = {'left': self.IDLE, 'right': self.IDLE}
        self.context: dict[str, GraspCandidate | None] = {'left': None, 'right': None}
        self.attached: dict[str, GraspCandidate | None] = {'left': None, 'right': None}
        self.deadline = {'left': 0.0, 'right': 0.0}
        self.close_ready_time = {'left': 0.0, 'right': 0.0}

        self.ee_links = {
            'left': str(manager.param('grasp_module.left.ee_link')),
            'right': str(manager.param('grasp_module.right.ee_link')),
        }
        self.pregrasp_distance = float(manager.param('grasp_module.pregrasp_distance_m'))
        self.lift_distance = float(manager.param('grasp_module.lift_distance_m'))
        self.position_tolerance = float(manager.param('grasp_module.position_tolerance_m'))
        self.orientation_tolerance = float(manager.param('grasp_module.orientation_tolerance_rad'))
        self.approach_duration = float(manager.param('grasp_module.approach_duration_s'))
        self.final_approach_duration = float(manager.param('grasp_module.final_approach_duration_s'))
        self.lift_duration = float(manager.param('grasp_module.lift_duration_s'))
        self.timeout_scale = max(0.1, float(manager.param('grasp_module.timeout_scale')))
        self.min_timeout_margin = max(0.0, float(manager.param('grasp_module.min_timeout_margin_s')))
        self.pregrasp_timeout = float(manager.param('grasp_module.pregrasp_timeout_s'))
        self.final_approach_timeout = float(manager.param('grasp_module.final_approach_timeout_s'))
        self.close_timeout = float(manager.param('grasp_module.close_timeout_s'))
        self.lift_timeout = float(manager.param('grasp_module.lift_timeout_s'))
        self.table_normal = self._unit_vector(manager.param('grasp_module.table_normal'))
        self.model_to_base_translation = np.asarray(
            manager.param('grasp_module.model_to_base_translation'), dtype=float)
        self.model_to_base_rotation = Rotation.from_euler(
            'xyz', manager.param('grasp_module.model_to_base_rpy')).as_matrix()
        self.registry = self._load_registry(str(manager.param('grasp_module.registry_yaml')))
        self.scene_registry = self._load_registry(str(manager.param('grasp_module.scene_yaml')))
        self.reference_frame = str(manager.param('grasp_module.reference_frame'))

        self.model_states_sub = manager.create_subscription(
            ModelStates,
            str(manager.param('grasp_module.model_states_topic')),
            self._model_states_callback,
            10,
        )
        self.attach_client = manager.create_client(
            AttachLink, str(manager.param('grasp_module.attach_service')))
        self.detach_client = manager.create_client(
            DetachLink, str(manager.param('grasp_module.detach_service')))
        self.marker_pub = manager.create_publisher(
            MarkerArray, str(manager.param('grasp_module.visualization_topic')), 10)
        self.tf_broadcaster = TransformBroadcaster(manager)

        if self.enabled:
            manager.get_logger().info(
                'Grasp module enabled: awaiting Gazebo model states and link-attacher services.')

    @staticmethod
    def _unit_vector(values: Any) -> np.ndarray:
        vector = np.asarray(values, dtype=float)
        if vector.shape != (3,) or np.linalg.norm(vector) < 1e-9:
            raise ValueError('A grasp-module direction must contain three non-zero values.')
        return vector / np.linalg.norm(vector)

    def _load_registry(self, raw_registry: str) -> dict[str, dict[str, Any]]:
        if not raw_registry.strip():
            return {}
        try:
            registry = yaml.safe_load(raw_registry)
        except yaml.YAMLError as error:
            self.manager.get_logger().error(f'Invalid grasp_module.registry_yaml: {error}')
            return {}
        if not isinstance(registry, dict):
            self.manager.get_logger().error('grasp_module.registry_yaml must contain an object-id mapping.')
            return {}
        return registry

    def _model_states_callback(self, msg: ModelStates) -> None:
        self.model_states.clear()
        for name, pose in zip(msg.name, msg.pose):
            position = np.array([pose.position.x, pose.position.y, pose.position.z], dtype=float)
            orientation = np.array(
                [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w], dtype=float)
            self.model_states[name] = (position, orientation)
        self._publish_scene_visualization()

    def _world_to_base_pose(self, world_position, world_orientation):
        """Convert a Gazebo world pose into the QP base_footprint frame."""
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

    def request_gripper(self, arm: str, command: str, source: str = 'unknown') -> bool:
        """Handle a generic peripheral request to open or close an arm gripper."""
        if arm not in ('left', 'right') or command not in ('open', 'close'):
            self.manager.get_logger().error(f'Invalid gripper request: {arm}/{command}.')
            return False
        self.manager.get_logger().info(f'[{source}] requested {command} for {arm} gripper.')

        if command == 'open':
            return self._request_open(arm)
        if not self.enabled:
            self.manager._command_gripper_fingers(arm, 'close')
            return True
        if self.state[arm] not in (self.IDLE, self.HOLD, self.ERROR):
            self.manager.get_logger().warn(f'{arm} grasp transaction is already in {self.state[arm]}.')
            return False
        if self.attached[arm] is not None:
            self.manager.get_logger().warn(f'{arm} is already holding an object; open it to release first.')
            return False

        candidate = self._select_candidate(arm)
        if candidate is None:
            self.manager.get_logger().info(f'No configured object is close enough to {arm}; closing fingers only.')
            self.manager._command_gripper_fingers(arm, 'close')
            return True

        if not self.manager.claim_motion(arm, 'grasp_module'):
            return False
        self.context[arm] = candidate
        self._send_pose_goal(arm, candidate.pregrasp_position, candidate.grasp_orientation,
                             self.approach_duration, self.pregrasp_timeout, self.PREGRASP)
        self.manager.get_logger().info(
            f'{arm} selected {candidate.object_id} (score={candidate.score:.3f}); moving to pregrasp.')
        return True

    def _request_open(self, arm: str) -> bool:
        if self.state[arm] == self.ATTACH:
            self.manager.get_logger().warn(
                f'{arm} attachment request is in flight; wait for its result before releasing.')
            return False
        if self.attached[arm] is None:
            self._abort_motion(arm)
            self.manager._command_gripper_fingers(arm, 'open')
            return True
        if not self.manager.claim_motion(arm, 'grasp_module'):
            return False
        if self.state[arm] == self.DETACH:
            return False
        candidate = self.attached[arm]
        if not self.detach_client.service_is_ready():
            self.manager.get_logger().error('Link-attacher detach service is not available; fingers remain closed.')
            return False
        request = DetachLink.Request()
        self._fill_link_request(request, arm, candidate)
        self.state[arm] = self.DETACH
        self.detach_client.call_async(request).add_done_callback(
            lambda future, selected_arm=arm: self._detach_done(selected_arm, future))
        return True

    def _select_candidate(self, arm: str) -> GraspCandidate | None:
        current_position = getattr(self.manager, f'p_real_{arm}')
        current_orientation = getattr(self.manager, f'q_real_{arm}')
        if current_position is None or current_orientation is None:
            return None

        acquisition_radius = float(self.manager.param('grasp_module.acquisition_radius_m'))
        candidates: list[GraspCandidate] = []
        for object_id, object_config in self.registry.items():
            if not isinstance(object_config, dict):
                continue
            model = str(object_config.get('gazebo_model', object_id))
            link = str(object_config.get('gazebo_link', 'link'))
            state = self.model_states.get(model)
            if state is None:
                continue
            object_position, object_orientation = self._world_to_base_pose(*state) or (None, None)
            if object_position is None:
                continue
            for grasp in self._expanded_grasps(object_config):
                candidate = self._make_candidate(
                    object_id, model, link, object_position, object_orientation, grasp,
                    current_position, current_orientation)
                if candidate is not None and np.linalg.norm(candidate.grasp_position - current_position) <= acquisition_radius:
                    candidates.append(candidate)
        return min(candidates, key=lambda candidate: candidate.score, default=None)

    def _make_candidate(self, object_id, model, link, object_position, object_orientation,
                        grasp, current_position, current_orientation) -> GraspCandidate | None:
        try:
            grasp_position_object = np.asarray(grasp['position'], dtype=float)
            if 'orientation_quat' in grasp:
                grasp_rotation_object = Rotation.from_quat(grasp['orientation_quat']).as_matrix()
            else:
                grasp_rotation_object = Rotation.from_euler('xyz', grasp['rpy']).as_matrix()
            approach_axis = self._unit_vector(grasp.get('approach_axis_grasp', [0.0, 0.0, -1.0]))
        except (KeyError, TypeError, ValueError) as error:
            self.manager.get_logger().error(f'Invalid grasp entry for {object_id}: {error}')
            return None
        if grasp_position_object.shape != (3,):
            self.manager.get_logger().error(f'Grasp position for {object_id} must contain three values.')
            return None

        object_rotation = Rotation.from_quat(object_orientation).as_matrix()
        world_rotation = object_rotation @ grasp_rotation_object
        world_position = object_position + object_rotation @ grasp_position_object
        # The approach vector points from pregrasp towards grasp in the grasp frame.
        pregrasp_position = world_position - world_rotation @ approach_axis * self.pregrasp_distance
        world_orientation = Rotation.from_matrix(world_rotation).as_quat()
        position_cost = np.linalg.norm(pregrasp_position - current_position)
        orientation_cost = Rotation.from_quat(world_orientation).inv() * Rotation.from_quat(current_orientation)
        score = position_cost + 0.15 * orientation_cost.magnitude()
        grasp_name = str(grasp.get('name', 'grasp'))
        return GraspCandidate(object_id, grasp_name, model, link, world_position, world_orientation,
                              pregrasp_position, float(score))

    def _expanded_grasps(self, object_config):
        """Expand simple cylinder-lateral grasp rings into concrete pose candidates.

        Every generated frame has local X/Y perpendicular to the configured
        cylinder axis; local Z is aligned with the cylinder axis.  Rotating
        around local Z gives equivalent lateral grasps without hard-coding a
        preferred yaw.
        """
        for grasp in object_config.get('grasps', []):
            if grasp.get('generator') != 'cylinder_lateral':
                yield grasp
                continue
            try:
                cylinder_axis = self._unit_vector(grasp.get('cylinder_axis_object', [0.0, 0.0, 1.0]))
                ee_z_direction = self._unit_vector(
                    grasp.get('ee_z_direction_object', cylinder_axis))
                if abs(float(np.dot(cylinder_axis, ee_z_direction))) < 0.999:
                    raise ValueError(
                        'ee_z_direction_object must be parallel or anti-parallel to cylinder_axis_object.')
                yaw_samples = max(1, int(grasp.get('yaw_samples', 8)))
                # Maps local +Z to the requested cylinder-axis direction,
                # leaving local X/Y in the cylinder's lateral plane.
                lateral_basis, _ = Rotation.align_vectors(
                    np.asarray([ee_z_direction]), np.asarray([[0.0, 0.0, 1.0]]))
            except (TypeError, ValueError) as error:
                self.manager.get_logger().error(f'Invalid cylinder lateral grasp generator: {error}')
                continue
            for index in range(yaw_samples):
                yaw = 2.0 * np.pi * index / yaw_samples
                generated = dict(grasp)
                generated['name'] = f"{grasp.get('name', 'lateral')}_{index:02d}"
                generated['orientation_quat'] = (
                    lateral_basis * Rotation.from_euler('z', yaw)).as_quat().tolist()
                generated.pop('rpy', None)
                yield generated

    def _send_pose_goal(self, arm, position, orientation, duration, timeout, state) -> None:
        duration = float(duration)
        if not self.manager.set_goal_pose(
                arm, *position, *orientation, duration_s=duration, source='grasp_module'):
            self._fail(arm, f'Unable to set the {state} target.')
            return
        self.state[arm] = state
        self.deadline[arm] = self.manager.now_seconds() + self._phase_timeout(timeout, duration)

    def _phase_timeout(self, timeout, duration=0.0) -> float:
        """Return a timeout with one global scale and a trajectory-time floor."""
        return max(float(timeout) * self.timeout_scale, float(duration) + self.min_timeout_margin)

    def tick(self) -> None:
        """Advance active grasp transactions; called by TargetManager's control loop."""
        if not self.enabled:
            return
        for arm in ('left', 'right'):
            state = self.state[arm]
            if state in (self.IDLE, self.HOLD, self.ATTACH, self.DETACH, self.ERROR):
                continue
            if self.manager.now_seconds() > self.deadline[arm]:
                self._fail(arm, f'{state} timed out. {self._target_error_summary(arm)}')
                continue
            candidate = self.context[arm]
            if state == self.PREGRASP and self._pose_reached(arm, candidate.pregrasp_position, candidate.grasp_orientation):
                self._send_pose_goal(arm, candidate.grasp_position, candidate.grasp_orientation,
                                     self.final_approach_duration, self.final_approach_timeout,
                                     self.FINAL_APPROACH)
            elif state == self.FINAL_APPROACH and self._pose_reached(arm, candidate.grasp_position, candidate.grasp_orientation):
                self.manager._command_gripper_fingers(arm, 'close')
                self.state[arm] = self.CLOSE
                now = self.manager.now_seconds()
                self.close_ready_time[arm] = now + float(self.manager.param('grippers.command_duration_s'))
                self.deadline[arm] = now + self._phase_timeout(
                    self.close_timeout, self.manager.param('grippers.command_duration_s'))
            elif state == self.CLOSE and self.manager.now_seconds() >= self.close_ready_time[arm]:
                self._attach(arm, candidate)
            elif state == self.LIFT and self._pose_reached(arm, getattr(self.manager, f'p_goal_{arm}'), candidate.grasp_orientation):
                self.state[arm] = self.HOLD
                self.manager.release_motion(arm, 'grasp_module')
                self.manager.get_logger().info(f'{arm} is holding {candidate.object_id}.')

    def _pose_reached(self, arm, position, orientation) -> bool:
        actual_position = getattr(self.manager, f'p_real_{arm}')
        actual_orientation = getattr(self.manager, f'q_real_{arm}')
        if actual_position is None or actual_orientation is None:
            return False
        position_error = np.linalg.norm(actual_position - position)
        orientation_error = (Rotation.from_quat(orientation).inv() * Rotation.from_quat(actual_orientation)).magnitude()
        return position_error <= self.position_tolerance and orientation_error <= self.orientation_tolerance

    def _target_error_summary(self, arm) -> str:
        actual_position = getattr(self.manager, f'p_real_{arm}')
        actual_orientation = getattr(self.manager, f'q_real_{arm}')
        goal_position = getattr(self.manager, f'p_goal_{arm}', None)
        goal_orientation = getattr(self.manager, f'q_goal_{arm}', None)
        if actual_position is None or actual_orientation is None or goal_position is None or goal_orientation is None:
            return 'Current or target pose is unavailable.'
        position_error = np.linalg.norm(actual_position - goal_position)
        orientation_error = (
            Rotation.from_quat(goal_orientation).inv() *
            Rotation.from_quat(actual_orientation)).magnitude()
        return (
            f'pos_err={position_error:.3f}m/{self.position_tolerance:.3f}m, '
            f'ori_err={orientation_error:.3f}rad/{self.orientation_tolerance:.3f}rad')

    def _attach(self, arm: str, candidate: GraspCandidate) -> None:
        if not self.attach_client.service_is_ready():
            self._fail(arm, 'Link-attacher attach service is not available.')
            return
        request = AttachLink.Request()
        self._fill_link_request(request, arm, candidate)
        self.state[arm] = self.ATTACH
        self.attach_client.call_async(request).add_done_callback(
            lambda future, selected_arm=arm: self._attach_done(selected_arm, future))

    def _fill_link_request(self, request, arm: str, candidate: GraspCandidate) -> None:
        request.model1_name = self.robot_model
        request.link1_name = self.ee_links[arm]
        request.model2_name = candidate.model
        request.link2_name = candidate.link

    def _attach_done(self, arm, future) -> None:
        try:
            response = future.result()
        except Exception as error:  # rclpy surfaces transport errors through the future.
            self._fail(arm, f'Attach service failed: {error}')
            return
        if not response.success:
            self._fail(arm, f'Attach rejected: {response.message}')
            return
        candidate = self.context[arm]
        self.attached[arm] = candidate
        current_position = getattr(self.manager, f'p_real_{arm}').copy()
        lift_position = current_position + self.table_normal * self.lift_distance
        self._send_pose_goal(arm, lift_position, candidate.grasp_orientation,
                             self.lift_duration, self.lift_timeout, self.LIFT)

    def _detach_done(self, arm, future) -> None:
        try:
            response = future.result()
        except Exception as error:
            self._fail(arm, f'Detach service failed: {error}')
            return
        if not response.success:
            self._fail(arm, f'Detach rejected: {response.message}')
            return
        self.attached[arm] = None
        self.context[arm] = None
        self.state[arm] = self.IDLE
        self.manager._command_gripper_fingers(arm, 'open')
        self.manager.release_motion(arm, 'grasp_module')

    def _abort_motion(self, arm: str) -> None:
        self.context[arm] = None
        if self.attached[arm] is None:
            self.state[arm] = self.IDLE
            self.manager.release_motion(arm, 'grasp_module')

    def _fail(self, arm: str, message: str) -> None:
        self.manager.get_logger().error(f'{arm} grasp transaction failed: {message}')
        self.context[arm] = None
        self.state[arm] = self.ERROR
        self.manager.release_motion(arm, 'grasp_module')

    def _publish_scene_visualization(self) -> None:
        """Publish configured Gazebo scene geometry and live candidate grasp frames."""
        if not self.enabled:
            return
        markers = MarkerArray()
        transforms = []
        stamp = self.manager.get_clock().now().to_msg()

        # Scene objects include static geometry such as the table.  /model_states
        # provides the current poses; YAML supplies the geometry unavailable on
        # that topic.
        for scene_index, (scene_id, scene_config) in enumerate(self.scene_registry.items()):
            if not isinstance(scene_config, dict):
                continue
            model = str(scene_config.get('gazebo_model', scene_id))
            world_position, world_orientation = self.model_states.get(
                model, self._fallback_pose(scene_config))
            pose = self._world_to_base_pose(world_position, world_orientation)
            if pose is None:
                continue
            position, orientation = pose
            markers.markers.append(self._object_marker(
                1000 + scene_index, scene_id, scene_config, position, orientation,
                stamp, namespace='gazebo_scene'))

        for object_index, (object_id, object_config) in enumerate(self.registry.items()):
            if not isinstance(object_config, dict):
                continue
            model = str(object_config.get('gazebo_model', object_id))
            state = self.model_states.get(model)
            if state is None:
                continue
            pose = self._world_to_base_pose(*state)
            if pose is None:
                continue
            object_position, object_orientation = pose
            markers.markers.append(self._object_marker(
                object_index * 10, object_id, object_config, object_position, object_orientation,
                stamp, namespace='grasp_objects'))
            for grasp_index, grasp in enumerate(self._expanded_grasps(object_config)):
                candidate = self._make_candidate(
                    object_id, model, str(object_config.get('gazebo_link', 'link')),
                    object_position, object_orientation, grasp,
                    np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))
                if candidate is None:
                    continue
                marker_id = object_index * 10 + grasp_index
                markers.markers.extend(self._grasp_markers(marker_id, candidate, stamp))
                transforms.extend(self._grasp_transforms(candidate, stamp))
        self.marker_pub.publish(markers)
        if transforms:
            self.tf_broadcaster.sendTransform(transforms)

    @staticmethod
    def _fallback_pose(config):
        pose = config.get('fallback_pose', {})
        position = np.asarray(pose.get('position', [0.0, 0.0, 0.0]), dtype=float)
        orientation = Rotation.from_euler('xyz', pose.get('rpy', [0.0, 0.0, 0.0])).as_quat()
        return position, orientation

    def _object_marker(self, marker_id, object_id, object_config, position, orientation, stamp,
                       namespace):
        visualization = object_config.get('visualization', {})
        shape = str(visualization.get('shape', 'cube')).lower()
        dimensions = visualization.get('dimensions', [0.04, 0.04, 0.04])
        color = visualization.get('color', [0.7, 0.7, 0.7, 0.65])
        marker = Marker()
        marker.header.frame_id, marker.header.stamp = self.reference_frame, stamp
        marker.ns, marker.id, marker.action = namespace, marker_id, Marker.ADD
        marker.type = Marker.CYLINDER if shape == 'cylinder' else Marker.CUBE
        marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = position
        marker.pose.orientation.x, marker.pose.orientation.y, marker.pose.orientation.z, marker.pose.orientation.w = orientation
        if marker.type == Marker.CYLINDER:
            marker.scale.x = marker.scale.y = 2.0 * float(dimensions[0])
            marker.scale.z = float(dimensions[1])
        else:
            marker.scale.x, marker.scale.y, marker.scale.z = dimensions
        marker.color.r, marker.color.g, marker.color.b, marker.color.a = color
        return marker

    def _grasp_markers(self, marker_id, candidate, stamp):
        result = []
        for suffix, position, color in (
                ('grasp', candidate.grasp_position, (0.1, 1.0, 0.1)),
                ('pregrasp', candidate.pregrasp_position, (0.1, 0.8, 1.0))):
            marker = Marker()
            marker.header.frame_id, marker.header.stamp = self.reference_frame, stamp
            marker.ns = f'grasp_{suffix}'
            marker.id = marker_id
            marker.type, marker.action = Marker.SPHERE, Marker.ADD
            marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = position
            marker.scale.x = marker.scale.y = marker.scale.z = 0.025
            marker.color.r, marker.color.g, marker.color.b = color
            marker.color.a = 0.95
            result.append(marker)
        return result

    def _grasp_transforms(self, candidate, stamp):
        prefix = self._frame_name(candidate.object_id, candidate.grasp_name)
        return [
            self._transform(f'{prefix}', candidate.grasp_position, candidate.grasp_orientation, stamp),
            self._transform(f'{prefix}_pregrasp', candidate.pregrasp_position,
                            candidate.grasp_orientation, stamp),
        ]

    def _transform(self, child_frame, position, orientation, stamp):
        transform = TransformStamped()
        transform.header.frame_id, transform.header.stamp = self.reference_frame, stamp
        transform.child_frame_id = child_frame
        transform.transform.translation.x, transform.transform.translation.y, transform.transform.translation.z = position
        transform.transform.rotation.x, transform.transform.rotation.y, transform.transform.rotation.z, transform.transform.rotation.w = orientation
        return transform

    @staticmethod
    def _frame_name(object_id, grasp_name):
        safe_object = ''.join(character if character.isalnum() or character == '_' else '_' for character in object_id)
        safe_grasp = ''.join(character if character.isalnum() or character == '_' else '_' for character in grasp_name)
        return f'grasp/{safe_object}/{safe_grasp}'
