"""Real-robot backend for the perceived-scene grasp transaction manager.

The motion state machine, grasp candidate generation, QP ownership and CBF
notifications are inherited unchanged. Only Gazebo's attach/detach service
calls are replaced: after the calibrated finger-close trajectory completes,
the object is assumed to be rigidly held; opening the fingers releases it.
"""
from __future__ import annotations

from triago_cbf_msgs.msg import GraspStateUpdate

from .grasp_module_manager import GraspCandidate
from .scene_grasp_module_manager import SceneGraspModuleManager


class RealSceneGraspModuleManager(SceneGraspModuleManager):
    """Execute the canonical grasp lifecycle on physical hardware."""

    attachment_backend_name = 'real gripper (commanded-grasp assumption)'

    def _update_continuous_tracking(self) -> None:
        if self._scene_stale:
            for arm in ('left', 'right'):
                if self.state[arm] == self.IDLE:
                    self.continuous_tracking[arm] = None
                    self.continuous_feasible[arm] = False
                    self._locked_tracking[arm] = None
                    self._locked_object_orientation[arm] = None
            return
        super()._update_continuous_tracking()

    def _attach(self, arm: str, candidate: GraspCandidate) -> None:
        """Commit the physical grasp after the close command has completed."""
        if candidate.held_by is not None and candidate.held_by != arm:
            self._complete_real_handover(arm, candidate)
            return
        self.manager.get_logger().info(
            f'{arm} assuming physical grasp of {candidate.object_id} succeeded.')
        self._complete_attachment(arm, candidate)

    def _request_open(self, arm: str) -> bool:
        if self.state[arm] == self.ATTACH:
            self.manager.get_logger().warn(
                f'{arm} grasp commit is in flight; wait before releasing.')
            return False
        candidate = self.attached[arm]
        if candidate is None:
            self._abort_motion(arm)
            self.manager._command_gripper_fingers(arm, 'open')
            return True
        if not self.manager.claim_motion(arm, 'grasp_module'):
            return False
        if self.state[arm] == self.DETACH:
            return False

        # Preserve the estimated placement pose before clearing the rigid
        # attachment. RELEASED and future local candidate tracking then use the
        # hand-derived pose rather than the old frozen camera observation.
        object_pose = self._attached_object_pose(arm)
        if object_pose[0] is not None:
            self.model_states[candidate.model] = object_pose
            self.model_states[candidate.object_id] = object_pose
        self.manager.get_logger().info(
            f'{arm} releasing physical object {candidate.object_id}.')
        self._initiate_release_retreat(arm, candidate)
        return True

    def _complete_real_handover(
            self, receiver: str, candidate: GraspCandidate) -> None:
        """Transfer assumed ownership after the receiver has closed."""
        giver = candidate.held_by
        self.state[receiver] = self.ATTACH
        self.state[giver] = self.DETACH
        self.attached[giver] = None
        self.attach_transform[giver] = None

        self.attached[receiver] = candidate
        self._capture_attach_transform(receiver, candidate)
        self._publish_grasp_state(
            receiver, candidate.object_id, GraspStateUpdate.ATTACHED)
        self._enter_hold(receiver, candidate)
        self.manager.release_motion(receiver, 'grasp_module')
        self.manager.get_logger().info(
            f'{receiver} assumed ownership of {candidate.object_id}; '
            f'{giver} will open and retreat.')
        self._initiate_handover_departure(giver, candidate)
