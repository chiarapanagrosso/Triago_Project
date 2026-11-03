"""Arbitration (re)starts from the real EE: x_ref reseeds and the path is rebuilt from it."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
from scipy.spatial.transform import Rotation

from builtin_interfaces.msg import Time

from shared_autonomy_arbitrator.arbitrator_node import SharedAutonomyArbitrator


class _Node(SharedAutonomyArbitrator):
    def __init__(self):
        self.reanchor_tolerance_m = 1e-3
        self.rebuilt_start = None
        self.pub_reanchor = {'left': MagicMock()}
        self.get_clock = lambda: SimpleNamespace(
            now=lambda: SimpleNamespace(to_msg=Time))

    def __getattr__(self, name):
        mock = MagicMock()
        object.__setattr__(self, name, mock)
        return mock

    def _reconstruct_generalized_tables(self, ctx, msg):
        self.rebuilt_start = np.array(msg.start_position)
        return 'tables'

    def _install_base_frame_tables(self, ctx, msg, tables):
        ctx.gen_start = np.array(msg.start_position)
        ctx.installed_frame = 'base'
        return True

    def _install_object_frame_tables(self, ctx, msg, tables):
        ctx.gen_start = np.array(msg.start_position)
        ctx.installed_frame = 'object'
        return True


def _ctx(gen_start, ee, frame='base'):
    return SimpleNamespace(
        arm='left', trajectory_frame=frame, x_ref=np.ones(3), q_ref=np.ones(4),
        j_prev=7, M_Da_lin=1.0, M_Da_ang=1.0, alpha_lin=0.5, alpha_ang=0.5,
        terminal_target_locked=True, needs_reanchor=True, path_committed=False,
        last_generalization=SimpleNamespace(
            start_position=list(gen_start), preserve_arbitration_state=True),
        gen_start=np.array(gen_start, dtype=float),
        ee_position=np.array(ee, dtype=float), ee_quaternion=np.array([0, 0, 0, 1.0]))


def test_path_start_moves_to_current_ee():
    node, ctx = _Node(), _ctx([0.5, 0.2, 0.9], [0.6, 0.3, 1.0])
    node._reanchor_to_ee(ctx)
    assert np.allclose(node.rebuilt_start, [0.6, 0.3, 1.0])
    assert np.allclose(ctx.gen_start, [0.6, 0.3, 1.0])
    assert ctx.x_ref is None and ctx.q_ref is None and ctx.j_prev is None
    assert ctx.alpha_lin == 0.0 and ctx.M_Da_lin == 0.0 and not ctx.terminal_target_locked
    node.pub_reanchor['left'].publish.assert_called_once()


def test_path_already_at_ee_is_not_rebuilt_but_reference_reseeds():
    node, ctx = _Node(), _ctx([0.5, 0.2, 0.9], [0.5, 0.2, 0.9005])
    node._reanchor_to_ee(ctx)
    assert node.rebuilt_start is None
    assert ctx.x_ref is None and ctx.j_prev is None


def _object_ctx(gen_start, ee, anchor_position, anchor_rotation, object_position,
                object_rotation):
    ctx = _ctx(gen_start, ee, frame='object')
    ctx.anchor_object_position = np.array(anchor_position, dtype=float)
    ctx.anchor_object_orientation = anchor_rotation.as_quat()
    ctx.object_position = np.array(object_position, dtype=float)
    ctx.object_orientation = object_rotation.as_quat()
    return ctx


def test_object_frame_path_start_moves_to_current_ee_like_the_base_frame():
    """Object still at its generation pose: same rebuild as the base-frame arm."""
    still = Rotation.from_euler('z', 30, degrees=True)
    node = _Node()
    ctx = _object_ctx([0.5, 0.2, 0.9], [0.6, 0.3, 1.0],
                      [0.4, 0.0, 0.8], still, [0.4, 0.0, 0.8], still)
    node._reanchor_to_ee(ctx)
    assert ctx.installed_frame == 'object'
    assert np.allclose(node.rebuilt_start, [0.6, 0.3, 1.0])
    assert ctx.path_committed and ctx.x_ref is None
    node.pub_reanchor['left'].publish.assert_called_once()


def test_object_frame_start_is_the_ee_carried_to_the_generation_pose():
    """Object moved since the generation: the rebuilt start is the EE at the
    same place relative to the object, written at the generation pose."""
    anchor_R, now_R = Rotation.identity(), Rotation.from_euler('z', 90, degrees=True)
    anchor_p, now_p = np.array([0.4, 0.0, 0.8]), np.array([0.5, 0.0, 0.8])
    relative = np.array([0.2, 0.0, 0.0])                  # EE in the object frame
    ee = now_p + now_R.apply(relative)
    node = _Node()
    ctx = _object_ctx([0.0, 0.0, 0.0], ee, anchor_p, anchor_R, now_p, now_R)
    node._reanchor_to_ee(ctx)
    assert np.allclose(node.rebuilt_start, anchor_p + anchor_R.apply(relative))


def test_object_frame_path_at_ee_is_not_rebuilt():
    still = Rotation.identity()
    node = _Node()
    ctx = _object_ctx([0.6, 0.3, 1.0], [0.6, 0.3, 1.0005],
                      [0.4, 0.0, 0.8], still, [0.4, 0.0, 0.8], still)
    node._reanchor_to_ee(ctx)
    assert node.rebuilt_start is None and ctx.path_committed


def test_path_is_committed_after_first_reanchor_and_not_rebuilt_again():
    node, ctx = _Node(), _ctx([0.5, 0.2, 0.9], [0.6, 0.3, 1.0])
    node._reanchor_to_ee(ctx)
    assert ctx.path_committed
    committed_start = ctx.gen_start.copy()
    node.rebuilt_start = None
    node.pub_reanchor['left'].publish.reset_mock()

    # Release / abandoned grasp: the hand is now elsewhere and arbitration restarts.
    ctx.ee_position = np.array([0.9, -0.2, 1.2])
    ctx.x_ref = np.ones(3)
    ctx.j_prev = 5
    node._reanchor_to_ee(ctx)

    assert node.rebuilt_start is None
    assert np.allclose(ctx.gen_start, committed_start)
    node.pub_reanchor['left'].publish.assert_not_called()
    assert ctx.x_ref is None and ctx.j_prev is None


def test_path_at_ee_on_first_start_is_still_committed():
    node, ctx = _Node(), _ctx([0.5, 0.2, 0.9], [0.5, 0.2, 0.9005])
    node._reanchor_to_ee(ctx)
    assert ctx.path_committed
