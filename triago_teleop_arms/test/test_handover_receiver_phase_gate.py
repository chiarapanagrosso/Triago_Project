from triago_teleop_arms.handover_task_coordinator_scene_runtime import (
    OperatorSynchronizedSceneHandoverTaskCoordinator,
)
from triago_teleop_arms.handover_task_coordinator_sdf_geometry import (
    SceneGeometryHandoverTaskCoordinator,
)


def _coordinator():
    node = OperatorSynchronizedSceneHandoverTaskCoordinator.__new__(
        OperatorSynchronizedSceneHandoverTaskCoordinator)
    node._pending_object_id = 'black_box'
    node._left_skill_active = False
    node._active_arm = 'left'
    node.receiver_arm = 'left'
    node._receiver_phase_request_stamp = object()
    node._post_receiver_selection_pose_seen = False
    return node


def test_activation_waits_for_pose_observed_after_receiver_selection(monkeypatch):
    node = _coordinator()
    calls = []

    monkeypatch.setattr(
        SceneGeometryHandoverTaskCoordinator,
        '_try_activate_left_skill',
        lambda self: calls.append('activate'),
    )

    node._try_activate_left_skill()
    assert calls == []

    node._post_receiver_selection_pose_seen = True
    node._try_activate_left_skill()
    assert calls == ['activate']


def test_activation_remains_blocked_when_receiver_is_not_active(monkeypatch):
    node = _coordinator()
    node._active_arm = 'right'
    node._post_receiver_selection_pose_seen = True
    calls = []

    monkeypatch.setattr(
        SceneGeometryHandoverTaskCoordinator,
        '_try_activate_left_skill',
        lambda self: calls.append('activate'),
    )

    node._try_activate_left_skill()
    assert calls == []
