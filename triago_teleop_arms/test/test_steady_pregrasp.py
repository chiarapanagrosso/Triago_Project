"""The pre-grasp must hold still while the operator lines up with it.

Covers the leashed solver query point (small EE corrections do not move the
cylinder-lateral pre-grasp, larger motions drag it along) and the sticky
candidate selection.
"""

from unittest.mock import MagicMock

import numpy as np
from scipy.spatial.transform import Rotation

from triago_teleop_arms.grasp_module_manager import (
    ContinuousGraspManifold, DiscreteBoxGraspSolver, GraspModuleManager)

CUP = np.array([0.6, 0.0, 0.8])


def _grasp(ee_position, leash=0.04, margin=0.03, objects=('cup',)):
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
    grasp.candidate_leash = leash
    grasp.candidate_switch_margin = margin
    grasp.candidate_leash_release_position = 0.12
    grasp.candidate_leash_release_orientation = 0.6
    grasp.table_normal = np.array([0.0, 0.0, 1.0])
    grasp.pregrasp_height_offset = 0.05
    grasp.manifold_activation_radius = 1.0
    grasp.registry = {name: {'gazebo_model': name, 'gazebo_link': 'link'} for name in objects}
    grasp.model_states = {'cup': (CUP.copy(), np.array([0.0, 0.0, 0.0, 1.0])),
                          'box': (CUP.copy(), np.array([0.0, 0.0, 0.0, 1.0]))}
    grasp._world_to_base_pose = lambda position, orientation: (position, orientation)
    grasp._manifolds = {}
    grasp._box_solvers = {}
    if 'cup' in objects:
        grasp._manifolds['cup'] = [('cup', {}, ContinuousGraspManifold(
            cylinder_axis_object=np.array([0.0, 0.0, 1.0]),
            ee_z_direction_object=np.array([0.0, 0.0, -1.0]),
            grasp_offset=np.array([0.0, 0.0, 0.0]),
            approach_axis_grasp=np.array([1.0, 0.0, 0.0]),
            pregrasp_distance=0.25,
            height_range=(-0.08, 0.08)))]
    if 'box' in objects:
        grasp._box_solvers['box'] = (
            grasp.registry['box'], DiscreteBoxGraspSolver(pregrasp_distance=0.25),
            {'x': 0.06, 'y': 0.06, 'z': 0.16})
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
        setattr(grasp, f'{name}_enter', 0.0)  # never READY: no lock involved
        setattr(grasp, f'{name}_stay', 0.0)
    grasp.grasp_position_threshold_stay = 0.06
    grasp.grasp_orientation_threshold_stay = 0.22
    return grasp


def _move(grasp, position):
    grasp.manager.p_real_right = np.asarray(position, dtype=float)
    grasp._update_continuous_tracking()
    return grasp.continuous_tracking['right']['pregrasp_position'].copy()


def _on_ring(angle, radius=0.25, height=0.8):
    return CUP + np.array([radius * np.cos(angle), radius * np.sin(angle), height - CUP[2]])


def test_small_corrections_do_not_move_the_lateral_pregrasp():
    grasp = _grasp(_on_ring(np.pi))
    first = _move(grasp, _on_ring(np.pi))
    # Sideways, vertical and radial corrections of a few centimetres.
    for offset in ([0.0, 0.03, 0.0], [0.0, -0.02, 0.02], [0.03, 0.0, -0.01]):
        assert np.allclose(_move(grasp, _on_ring(np.pi) + offset), first, atol=1e-9)


def test_large_motion_drags_the_pregrasp_along_trailing_by_the_leash():
    grasp = _grasp(_on_ring(np.pi))
    first = _move(grasp, _on_ring(np.pi))
    target = _on_ring(np.pi + 0.6)  # ~15 cm around the cylinder
    moved = _move(grasp, target)
    assert np.linalg.norm(moved - first) > 0.10
    # The pose trails the EE by at most the leash (plus the ring curvature).
    assert np.linalg.norm(moved - target) <= 0.04 + 1e-6


def test_zero_leash_keeps_the_old_follow_the_ee_behavior():
    grasp = _grasp(_on_ring(np.pi), leash=0.0)
    _move(grasp, _on_ring(np.pi))
    ee = _on_ring(np.pi + 0.1)
    assert np.allclose(_move(grasp, ee), ee, atol=1e-9)


def test_query_point_follows_a_moving_object():
    grasp = _grasp(_on_ring(np.pi))
    first = _move(grasp, _on_ring(np.pi))
    shift = np.array([0.05, 0.02, 0.0])
    grasp.model_states['cup'] = (CUP + shift, np.array([0.0, 0.0, 0.0, 1.0]))
    assert np.allclose(_move(grasp, _on_ring(np.pi) + shift), first + shift, atol=1e-9)


def test_box_face_does_not_flip_back_and_forth_at_the_corner():
    # EE diagonal to the box: the -x and -y faces are almost equally good.
    corner = CUP + 0.25 * np.array([-np.cos(0.8), -np.sin(0.8), 0.0])
    grasp = _grasp(corner, leash=0.0, objects=('box',))

    def aim_from(angle):
        # EE on the diagonal, pointing at the box centre.
        grasp.manager.q_real_right = Rotation.from_euler('z', angle).as_quat()
        return _move(grasp, CUP + 0.25 * np.array([-np.cos(angle), -np.sin(angle), 0.0]))

    aim_from(0.8)
    first_key = grasp._selected_key['right']
    # Jitter across the 45-degree boundary keeps the same face.
    for angle in (0.76, 0.80, 0.77, 0.81, 0.765):
        aim_from(angle)
        assert grasp._selected_key['right'] == first_key
    # Clearly on the other side it does switch.
    aim_from(0.3)
    assert grasp._selected_key['right'] != first_key


def test_box_face_flips_at_the_corner_without_the_switch_margin():
    grasp = _grasp(CUP, leash=0.0, margin=0.0, objects=('box',))
    keys = set()
    for angle in (0.76, 0.81):
        grasp.manager.q_real_right = Rotation.from_euler('z', angle).as_quat()
        _move(grasp, CUP + 0.25 * np.array([-np.cos(angle), -np.sin(angle), 0.0]))
        keys.add(grasp._selected_key['right'])
    assert len(keys) == 2


def test_busy_arm_forgets_its_steadied_candidate():
    grasp = _grasp(_on_ring(np.pi))
    _move(grasp, _on_ring(np.pi))
    grasp.state['right'] = grasp.GRASP_ALIGN
    grasp._update_continuous_tracking()
    assert grasp._query_anchor['right'] is None
    assert grasp._selected_key['right'] is None
    assert grasp.continuous_tracking['right'] is None


def test_a_misplaced_ee_gets_a_pregrasp_that_follows_it_closely():
    grasp = _grasp(_on_ring(np.pi))
    _move(grasp, _on_ring(np.pi))
    # ~10 cm around the ring: clearly off the shown pose, not yet unreachable.
    target = _on_ring(np.pi + 0.4)
    moved = _move(grasp, target)
    # The full leash would let it trail by 4 cm; misplaced, it is much tighter.
    assert np.linalg.norm(moved - target) < 0.02


def test_a_far_misplaced_ee_makes_the_pregrasp_follow_the_ee_exactly():
    grasp = _grasp(_on_ring(np.pi))
    _move(grasp, _on_ring(np.pi))
    target = _on_ring(np.pi + 0.9)
    assert np.allclose(_move(grasp, target), target, atol=1e-9)


def test_a_misplaced_orientation_alone_also_releases_the_leash():
    grasp = _grasp(_on_ring(np.pi))
    first = _move(grasp, _on_ring(np.pi))
    shift = np.array([0.0, 0.03, 0.0])
    assert np.allclose(_move(grasp, _on_ring(np.pi) + shift), first, atol=1e-9)
    # Same small position correction, but the wrist is now ~60 degrees off.
    grasp.manager.q_real_right = Rotation.from_euler('x', 1.05).as_quat()
    assert not np.allclose(
        _move(grasp, _on_ring(np.pi) + 2.0 * shift), first, atol=1e-6)


def test_the_shown_solution_is_published_with_its_candidate_label():
    from triago_teleop_arms import grasp_solution_layout as layout

    grasp = _grasp(_on_ring(np.pi))
    pregrasp = _move(grasp, _on_ring(np.pi))
    published = grasp.grasp_solution_pub['right'].publish.call_args.args[0].data
    values = layout.unpack(published)
    assert values['found'] == 1.0 and values['ready'] == 0.0
    assert np.allclose(values['pregrasp_position'], pregrasp)
    assert values['leash_scale'] == 1.0
    labels = [call.args[0].data for call in grasp.grasp_solution_key_pub['right'].publish.call_args_list]
    assert labels == ['lateral:cup:0']
    # Same candidate again: the label is only sent on change.
    _move(grasp, _on_ring(np.pi) + np.array([0.0, 0.01, 0.0]))
    assert grasp.grasp_solution_key_pub['right'].publish.call_count == 1
