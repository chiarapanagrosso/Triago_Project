"""The LIFT after a table pick must leave the other hand room to grasp low."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from triago_teleop_arms.grasp_module_manager import GraspCandidate, GraspModuleManager
from triago_teleop_arms.lift_clearance import (
    lowest_grasp_height_above_bottom, required_lift_distance)

UP = [0.0, 0.0, 1.0]
CAPSULE, MARGIN, SLACK = 0.065, 0.03, 0.02


def _lift(shape, dims, orientation=None):
    return required_lift_distance(shape, dims, orientation, UP, CAPSULE, MARGIN, SLACK, 0.20)


def test_upright_cylinder_lowest_grasp_is_end_margin_above_bottom():
    # 0.15 m long: the band stops 20% of the half length short of the end.
    assert lowest_grasp_height_above_bottom(0, [0.02, 0.075], None, UP, 0.20) == pytest.approx(0.015)
    assert _lift(0, [0.02, 0.075]) == pytest.approx(0.065 + 0.03 + 0.02 - 0.015)


def test_upright_box_lowest_grasp_is_height_margin_above_bottom():
    # black_box is 0.10 m tall: lateral height clamped to 80% of the half height.
    assert lowest_grasp_height_above_bottom(1, [0.015, 0.025, 0.05], None, UP, 0.20) == pytest.approx(0.01)
    assert _lift(1, [0.015, 0.025, 0.05]) == pytest.approx(0.105)


def test_taller_object_needs_less_lift_and_never_negative():
    assert _lift(0, [0.02, 0.5]) < _lift(0, [0.02, 0.075])
    assert _lift(0, [0.02, 5.0]) == 0.0


def test_lying_cylinder_uses_its_radius_not_its_length():
    # Axis horizontal: bottom is one radius below the axis, the lowest grasp
    # point on the axis sits there.
    lying = [0.0, 0.7071068, 0.0, 0.7071068]
    assert lowest_grasp_height_above_bottom(0, [0.02, 0.075], lying, UP, 0.20) == pytest.approx(0.02)


def test_sphere_and_unknown_shapes_request_no_extra_lift():
    assert _lift(2, [0.03, 0.0, 0.0]) is None


def _grasp(shape, dims, lift_distance=0.05):
    grasp = GraspModuleManager.__new__(GraspModuleManager)
    grasp.manager = MagicMock()
    grasp.table_normal = np.array(UP)
    grasp.lift_distance = lift_distance
    grasp.gripper_capsule_radius = CAPSULE
    grasp.cbf_safety_margin = MARGIN
    grasp.pregrasp_clearance_slack = SLACK
    grasp.handover_end_margin_fraction = 0.20
    grasp._get_collision_shape = lambda _id: (shape, dims)
    grasp._attached_object_pose = lambda _arm: (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))
    return grasp


def _candidate():
    return GraspCandidate('obj', 'g', 'm', 'l', np.zeros(3), np.array([0, 0, 0, 1.0]),
                          np.zeros(3), 0.0)


def test_lift_is_raised_for_a_short_cylinder_and_logged():
    grasp = _grasp(0, [0.02, 0.075])
    assert grasp._lift_distance_for('right', _candidate()) == pytest.approx(0.10)
    grasp.manager.get_logger().info.assert_called_once()


def test_configured_lift_wins_when_already_enough():
    grasp = _grasp(0, [0.02, 0.075], lift_distance=0.20)
    assert grasp._lift_distance_for('right', _candidate()) == 0.20
    grasp.manager.get_logger().info.assert_not_called()


def test_shapes_without_a_rule_keep_the_configured_lift():
    grasp = _grasp(2, [0.03, 0.0, 0.0])
    assert grasp._lift_distance_for('right', _candidate()) == 0.05
