"""The lateral pregrasp must stay at the height of the grasp point (no descent in GRASP_ALIGN)."""

from unittest.mock import MagicMock

import numpy as np

from triago_teleop_arms.grasp_module_manager import (
    ContinuousGraspManifold, GraspModuleManager)


def _tracking_grasp(ee_position):
    grasp = GraspModuleManager.__new__(GraspModuleManager)
    manager = MagicMock()
    manager.p_real_left = None
    manager.q_real_left = None
    manager.p_real_right = np.asarray(ee_position, dtype=float)
    manager.q_real_right = np.array([0.0, 0.0, 0.0, 1.0])
    manager.active_arm = 'right'
    manager.now_seconds.return_value = 0.0
    grasp.manager = manager
    grasp.state = {'left': grasp.IDLE, 'right': grasp.IDLE}
    grasp.continuous_tracking = {'left': None, 'right': None}
    grasp.continuous_feasible = {'left': False, 'right': False}
    grasp._locked_tracking = {'left': None, 'right': None}
    grasp._locked_object_orientation = {'left': None, 'right': None}
    grasp._query_anchor = {'left': None, 'right': None}
    grasp._selected_key = {'left': None, 'right': None}
    grasp.candidate_leash = 0.0
    grasp.candidate_switch_margin = 0.0
    grasp.candidate_leash_release_position = 0.12
    grasp.candidate_leash_release_orientation = 0.6
    grasp.table_normal = np.array([0.0, 0.0, 1.0])
    grasp.pregrasp_height_offset = 0.05
    grasp.manifold_activation_radius = 1.0
    grasp.registry = {'cup': {'gazebo_model': 'cup', 'gazebo_link': 'link'}}
    grasp.model_states = {'cup': (np.array([0.6, 0.0, 0.8]), np.array([0.0, 0.0, 0.0, 1.0]))}
    grasp._world_to_base_pose = lambda position, orientation: (position, orientation)
    grasp._manifolds = {'cup': [('lateral', {}, ContinuousGraspManifold(
        cylinder_axis_object=np.array([0.0, 0.0, 1.0]),
        ee_z_direction_object=np.array([0.0, 0.0, -1.0]),
        grasp_offset=np.array([0.02, 0.0, 0.0]),
        approach_axis_grasp=np.array([1.0, 0.0, 0.0]),
        pregrasp_distance=0.25,
        height_range=(-0.05, 0.05)))]}
    grasp._box_solvers = {}
    grasp._top_down_solvers = {}
    grasp._float64_multi_array_msg_type = lambda: MagicMock()
    grasp.grasp_error_pub = {'left': MagicMock(), 'right': MagicMock()}
    grasp.grasp_solution_pub = {'left': MagicMock(), 'right': MagicMock()}
    grasp.grasp_solution_key_pub = {'left': MagicMock(), 'right': MagicMock()}
    grasp._string_msg_type = lambda: MagicMock()
    grasp._solution_label = {'left': None, 'right': None}
    grasp._publish_continuous_tracking_visualization = lambda: None
    grasp._note_readiness = lambda *args: None
    for name in ('grasp_position_threshold', 'grasp_orientation_threshold',
                 'axis_alignment_threshold', 'plane_perpendicularity_threshold',
                 'centering_threshold'):
        setattr(grasp, f'{name}_enter', 10.0)
        setattr(grasp, f'{name}_stay', 10.0)
    return grasp


def test_lateral_pregrasp_is_at_the_height_of_the_grasp_point():
    grasp = _tracking_grasp([0.3, 0.02, 0.83])

    grasp._update_continuous_tracking()

    tracked = grasp.continuous_tracking['right']
    assert tracked is not None
    assert abs(tracked['pregrasp_position'][2] - tracked['grasp_position'][2]) < 1e-9
    # The approach axis is horizontal for a lateral grasp.
    assert abs(tracked['pregrasp_position'][2] - 0.8) <= 0.05 + 1e-9


def test_top_down_pregrasp_is_still_lifted():
    grasp = _tracking_grasp([0.6, 0.0, 0.95])
    raised = grasp._raise_pregrasp(np.array([0.6, 0.0, 0.9]))
    assert abs(raised[2] - 0.95) < 1e-12
