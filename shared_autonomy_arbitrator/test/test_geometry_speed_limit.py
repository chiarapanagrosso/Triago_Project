"""Speed limit of the published haptic geometry (both renderers): the path
sample may jump (the projection of the operator onto a folding path does), the
published geometry morphs toward it at a bounded speed."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
from builtin_interfaces.msg import Time
from scipy.spatial.transform import Rotation

from shared_autonomy_arbitrator.arbitrator_node import SharedAutonomyArbitrator
from triago_qp_msgs.msg import GuidanceGeometry

_DT = 0.005
_N = 41
_PATH = np.column_stack([np.linspace(0.0, 1.0, _N), np.zeros(_N), np.zeros(_N)])
_SIGMA = np.tile(np.diag([1e-2, 1e-4, 4e-4]), (_N, 1, 1))
_Q = np.array([0.0, 0.0, 0.0, 1.0])
_COV = np.diag([1e-2, 1e-4, 4e-4])
_COV_ANG = np.eye(3) * 1e-3


class _Clock:
    def __init__(self):
        self.t = 100.0

    def now(self):
        t = self.t
        return SimpleNamespace(nanoseconds=int(t * 1e9), to_msg=lambda: Time())


def _node(mps=0.15, radps=0.8):
    node = SharedAutonomyArbitrator.__new__(SharedAutonomyArbitrator)
    node.guidance_point_max_speed_mps = mps
    node.guidance_point_max_speed_radps = radps
    node.guidance_renderer = 'impedance'
    node.dt = 0.01
    node.policy_tangent_half_window = 5
    node.policy_tangent_min_speed_lin = 0.0
    node.policy_tangent_min_speed_ang = 0.0
    node.nearest_search_window = 1000
    node.phase_forward_only = False
    node.clock = _Clock()
    node.get_clock = lambda: node.clock
    node.pub_guidance_geometry = {'right': MagicMock()}
    return node


def _ctx():
    return SimpleNamespace(
        arm='right', guidance_geometry_out=None, guidance_geometry_out_time=0.0,
        n_active=_N, mu_t=_PATH, sigma_t=_SIGMA,
        has_orientation=False, mu_t_ori=None, sigma_t_ori=None, q0_nom=None,
        q_ref=_Q, human_target=None)


def _publish(node, ctx, position, quaternion=_Q, tangent=(1.0, 0.0, 0.0),
             tangent_ang=(0.0, 0.0, 0.0), cov_lin=_COV, cov_ang=_COV_ANG, dt=_DT):
    node.clock.t += dt
    node._publish_guidance_geometry(
        ctx, GuidanceGeometry.RENDERER_IMPEDANCE, position, quaternion, tangent,
        tangent_ang, cov_lin, cov_ang)
    return node.pub_guidance_geometry['right'].publish.call_args[0][0]


def _position(msg):
    return np.array([msg.point.position.x, msg.point.position.y, msg.point.position.z])


def test_normal_tracking_below_the_limit_is_published_unchanged():
    node, ctx = _node(), _ctx()
    for k in range(200):
        target = np.array([0.1 * k * _DT * 0.5, 0.0, 0.0])          # 0.05 m/s
        np.testing.assert_allclose(_position(_publish(node, ctx, target)), target, atol=1e-12)


def test_a_jump_becomes_a_bounded_speed_ramp():
    node, ctx = _node(), _ctx()
    start = np.array([0.69, -0.207, 0.759])
    _publish(node, ctx, start)
    target = start + np.array([0.032, 0.017, 0.0])                    # 3.6 cm
    distance = np.linalg.norm(target - start)
    last, steps = start, []
    for _ in range(200):
        p = _position(_publish(node, ctx, target))
        steps.append(np.linalg.norm(p - last))
        last = p
        if np.linalg.norm(p - target) < 1e-12:
            break
    assert max(steps) <= 0.15 * _DT + 1e-8                           # never faster than the cap
    assert abs(len(steps) - distance / (0.15 * _DT)) <= 1             # ~49 ticks ~ 0.24 s
    np.testing.assert_allclose(last, target, atol=1e-12)


def test_tangent_and_covariance_morph_by_the_same_fraction():
    node, ctx = _node(), _ctx()
    _publish(node, ctx, np.zeros(3), tangent=(1.0, 0.0, 0.0), cov_lin=_COV)
    step = 0.15 * _DT
    tangent_b = np.array([0.0, 1.0, 0.0])
    cov_b = 3.0 * _COV
    msg = _publish(node, ctx, np.array([2.0 * step, 0.0, 0.0]), tangent=tangent_b, cov_lin=cov_b)
    np.testing.assert_allclose(_position(msg), [step, 0.0, 0.0], atol=1e-8)    # halfway
    np.testing.assert_allclose(
        [msg.tangent.x, msg.tangent.y, msg.tangent.z],
        np.array([0.5, 0.5, 0.0]) / np.sqrt(0.5), atol=1e-6)                   # unit, halfway
    np.testing.assert_allclose(np.array(msg.cov_lin).reshape(3, 3), 2.0 * _COV, atol=1e-8)


def test_an_unknown_tangent_is_not_blended_with_a_direction():
    node, ctx = _node(), _ctx()
    _publish(node, ctx, np.zeros(3), tangent=(1.0, 0.0, 0.0))
    msg = _publish(node, ctx, np.array([1.0, 0.0, 0.0]), tangent=(0.0, 0.0, 0.0))
    assert msg.tangent.x == 0.0 and msg.tangent.y == 0.0 and msg.tangent.z == 0.0


def test_an_orientation_jump_is_limited_in_rad_per_second():
    node, ctx = _node(), _ctx()
    _publish(node, ctx, np.zeros(3), quaternion=_Q)
    target = Rotation.from_rotvec([0.0, 0.0, 1.0]).as_quat()
    msg = _publish(node, ctx, np.zeros(3), quaternion=target)
    q = Rotation.from_quat([msg.point.orientation.x, msg.point.orientation.y,
                            msg.point.orientation.z, msg.point.orientation.w])
    assert abs(q.magnitude() - 0.8 * _DT) < 1e-7
    np.testing.assert_allclose(q.as_rotvec() / q.magnitude(), [0.0, 0.0, 1.0], atol=1e-9)


def test_the_first_geometry_after_a_gap_is_published_as_is():
    node, ctx = _node(), _ctx()
    _publish(node, ctx, np.zeros(3))
    target = np.array([0.5, 0.0, 0.0])
    np.testing.assert_allclose(_position(_publish(node, ctx, target, dt=0.5)), target)


def test_zero_limits_disable_the_limiter():
    node, ctx = _node(mps=0.0, radps=0.0), _ctx()
    _publish(node, ctx, np.zeros(3))
    target = np.array([0.5, 0.0, 0.0])
    np.testing.assert_allclose(_position(_publish(node, ctx, target)), target)


def test_missing_orientation_covariance_is_kept_through_the_morph():
    node, ctx = _node(), _ctx()
    _publish(node, ctx, np.zeros(3), cov_ang=None)
    msg = _publish(node, ctx, np.array([1.0, 0.0, 0.0]), cov_ang=None)
    assert msg.has_orientation is False


# ------------------------------------------------ both renderers go through it

def test_the_impedance_geometry_is_limited():
    node, ctx = _node(), _ctx()
    node._publish_impedance_geometry(ctx, 5)
    node.clock.t += _DT
    node._publish_impedance_geometry(ctx, 35)                         # 0.75 m away
    msg = node.pub_guidance_geometry['right'].publish.call_args[0][0]
    np.testing.assert_allclose(_position(msg), _PATH[5] + [0.15 * _DT, 0.0, 0.0], atol=1e-8)


def test_the_tube_geometry_is_limited():
    node, ctx = _node(), _ctx()
    node.guidance_renderer = 'vector_field'
    for j_star in (5, 35):                                            # j* jumps 30 samples
        node.clock.t += _DT
        node._publish_tube_geometry(ctx, j_star)
    msg = node.pub_guidance_geometry['right'].publish.call_args[0][0]
    assert msg.renderer == GuidanceGeometry.RENDERER_VECTOR_FIELD
    np.testing.assert_allclose(_position(msg), _PATH[5] + [0.15 * _DT, 0.0, 0.0], atol=1e-8)
