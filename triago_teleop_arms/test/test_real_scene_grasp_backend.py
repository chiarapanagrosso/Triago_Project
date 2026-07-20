"""Tests for the service-free physical grasp backend."""
from unittest.mock import MagicMock

import numpy as np

from triago_teleop_arms.grasp_module_manager import GraspCandidate
from triago_teleop_arms.real_scene_grasp_module_manager import (
    RealSceneGraspModuleManager,
)


def _candidate() -> GraspCandidate:
    return GraspCandidate(
        object_id='object_12',
        grasp_name='top_down',
        model='object_12',
        link='link',
        grasp_position=np.array([0.7, 0.0, 0.8]),
        grasp_orientation=np.array([0.0, 0.0, 0.0, 1.0]),
        pregrasp_position=np.array([0.7, 0.0, 0.98]),
        score=0.0,
    )


def test_real_attach_commits_without_gazebo_service() -> None:
    backend = RealSceneGraspModuleManager.__new__(RealSceneGraspModuleManager)
    backend.manager = MagicMock()
    backend._complete_attachment = MagicMock()
    candidate = _candidate()

    backend._attach('right', candidate)

    backend._complete_attachment.assert_called_once_with('right', candidate)


def test_real_release_preserves_hand_derived_object_pose() -> None:
    backend = RealSceneGraspModuleManager.__new__(RealSceneGraspModuleManager)
    backend.manager = MagicMock()
    backend.manager.claim_motion.return_value = True
    candidate = _candidate()
    backend.state = {'left': backend.IDLE, 'right': backend.HOLD}
    backend.attached = {'left': None, 'right': candidate}
    backend.model_states = {}
    pose = (
        np.array([0.75, -0.1, 0.9]),
        np.array([0.0, 0.0, 0.0, 1.0]),
    )
    backend._attached_object_pose = MagicMock(return_value=pose)
    backend._initiate_release_retreat = MagicMock()

    assert backend._request_open('right')
    assert backend.model_states['object_12'] is pose
    backend._initiate_release_retreat.assert_called_once_with('right', candidate)


def test_real_handover_transfers_assumed_owner_and_departs_giver() -> None:
    backend = RealSceneGraspModuleManager.__new__(RealSceneGraspModuleManager)
    backend.manager = MagicMock()
    candidate = _candidate()
    candidate.held_by = 'right'
    backend.state = {'left': backend.CLOSE, 'right': backend.HOLD}
    backend.attached = {'left': None, 'right': candidate}
    backend.attach_transform = {'left': None, 'right': object()}
    backend._capture_attach_transform = MagicMock()
    backend._publish_grasp_state = MagicMock()
    backend._enter_hold = MagicMock()
    backend._initiate_handover_departure = MagicMock()

    backend._complete_real_handover('left', candidate)

    assert backend.attached == {'left': candidate, 'right': None}
    assert backend.attach_transform['right'] is None
    backend._capture_attach_transform.assert_called_once_with('left', candidate)
    backend._enter_hold.assert_called_once_with('left', candidate)
    backend.manager.release_motion.assert_called_once_with(
        'left', 'grasp_module')
    backend._initiate_handover_departure.assert_called_once_with(
        'right', candidate)
