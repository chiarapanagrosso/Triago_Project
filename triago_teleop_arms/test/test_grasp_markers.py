"""RViz markers: pregrasp gripper only for the active arm, blinking READY semaphore."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from triago_teleop_arms.grasp_module_manager import GraspModuleManager


def _grasp(active_arm='right', now=0.0):
    published = []
    manager = MagicMock()
    manager.param.return_value = [-0.05, 0.0, 0.0, 0.04, 0.09, 0.04]
    manager.active_arm = active_arm
    manager.now_seconds.return_value = now
    manager.get_clock.return_value.now.return_value.to_msg.return_value = \
        __import__('builtin_interfaces.msg', fromlist=['Time']).Time()
    grasp = GraspModuleManager.__new__(GraspModuleManager)
    grasp.manager = manager
    grasp.reference_frame = 'base_footprint'
    grasp.table_normal = np.array([0.0, 0.0, 1.0])
    grasp.ready_blink_hz = 2.0
    grasp.ready_sphere_diameter_m = 0.05
    grasp.registry = {'cup': {'visualization': {'shape': 'cylinder', 'dimensions': [0.04, 0.20]}}}
    grasp.marker_pub = SimpleNamespace(publish=lambda m: published.append(m))
    grasp.state = {'left': grasp.IDLE, 'right': grasp.IDLE}
    tracked = {
        'object_id': 'cup', 'object_position': np.array([0.6, 0.0, 0.8]),
        'pregrasp_position': np.array([0.4, 0.0, 0.8]),
        'pregrasp_orientation': np.array([0.0, 0.0, 0.0, 1.0]),
        'grasp_position': np.array([0.55, 0.0, 0.8]),
    }
    grasp.continuous_tracking = {'left': dict(tracked), 'right': dict(tracked)}
    grasp.continuous_feasible = {'left': True, 'right': True}
    return grasp, published


def _by_ns(published):
    result = {}
    for marker in published[-1].markers:
        result.setdefault(marker.ns, []).append(marker)
    return result


def _added(markers):
    return [m for m in markers if m.action == 0]  # Marker.ADD


def test_pregrasp_gripper_markers_only_for_the_active_arm():
    grasp, published = _grasp(active_arm='right')
    grasp._publish_continuous_tracking_visualization()
    by_ns = _by_ns(published)
    assert len(_added(by_ns['continuous_grasp_target_right'])) == 1
    assert _added(by_ns['continuous_grasp_target_left']) == []  # deleted, not shown


def test_switching_the_active_arm_moves_the_markers():
    grasp, published = _grasp(active_arm='left')
    grasp._publish_continuous_tracking_visualization()
    by_ns = _by_ns(published)
    assert len(_added(by_ns['continuous_grasp_target_left'])) == 1
    assert _added(by_ns['continuous_grasp_target_right']) == []


def test_grasp_ready_text_is_gone_and_a_green_sphere_sits_above_the_object():
    grasp, published = _grasp(now=0.0)  # blink phase "on"
    grasp._publish_continuous_tracking_visualization()
    by_ns = _by_ns(published)
    assert _added(by_ns['continuous_grasp_text_right']) == []
    (sphere,) = _added(by_ns['continuous_grasp_ready_right'])
    assert (sphere.color.g, sphere.color.r, sphere.color.b) == (1.0, 0.0, 0.0)
    # Above the cylinder top (centre z 0.8 + half height 0.10) plus clearance.
    assert sphere.pose.position.z > 0.8 + 0.10
    assert abs(sphere.pose.position.x - 0.6) < 1e-9


def test_semaphore_blinks_and_only_shows_while_ready():
    grasp, published = _grasp(now=0.0)
    grasp._publish_continuous_tracking_visualization()
    assert len(_added(_by_ns(published)['continuous_grasp_ready_right'])) == 1

    grasp.manager.now_seconds.return_value = 0.30  # 2 Hz: off for 0.25-0.5 s
    grasp._publish_continuous_tracking_visualization()
    assert _added(_by_ns(published)['continuous_grasp_ready_right']) == []

    grasp.manager.now_seconds.return_value = 0.60
    grasp.continuous_feasible['right'] = False  # not ready: no semaphore even in the "on" phase
    grasp._publish_continuous_tracking_visualization()
    assert _added(_by_ns(published)['continuous_grasp_ready_right']) == []


def test_no_semaphore_and_no_gripper_markers_for_the_inactive_arm_even_when_ready():
    grasp, published = _grasp(active_arm='right')
    grasp._publish_continuous_tracking_visualization()
    assert _added(_by_ns(published)['continuous_grasp_ready_left']) == []
