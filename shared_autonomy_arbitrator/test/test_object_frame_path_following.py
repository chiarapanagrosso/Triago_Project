"""Object-frame (receiving) arm uses the same path follower as the base-frame arm.

With the held object still, the receiving arm's linear command must equal the
picking arm's for the same path, reference, operator velocity and authority;
a moving object only adds the bounded velocity of the target point.
"""
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from test_base_frame_path_following import _Node, _ctx

OBJECT_ROTATION = Rotation.from_euler('xyz', [0.3, -0.2, 0.7])
OBJECT_POSITION = np.array([0.4, -0.1, 0.8])


class _Stamp:
    def __sub__(self, other):
        return SimpleNamespace(nanoseconds=0)


class _ObjectNode(_Node):
    """The real object-frame arbitration method with ROS plumbing mocked out."""

    def __init__(self, alpha):
        super().__init__(alpha)
        self.object_feedforward_enabled = True
        self.object_twist_timeout_s = 0.5
        self.max_object_feedforward_linear_mps = 0.5
        self.max_object_feedforward_angular_radps = 1.5

    def _validate_live_anchor(self, ctx):
        return True

    def _scale_alpha_for_tracking_speed(self, alpha, ctx, linear=True):
        return alpha

    def _publish_guidance_geometry_object(self, *args, **kwargs):
        pass

    def get_clock(self):
        return SimpleNamespace(now=lambda: _Stamp())


def _object_ctx(x_ref, user_lin):
    """The path of _ctx, stored relative to an object that has not moved."""
    ctx = _ctx(x_ref, user_lin)
    ctx.arm = 'left'
    ctx.object_orientation = OBJECT_ROTATION.as_quat()
    ctx.object_position = OBJECT_POSITION.copy()
    ctx.mu_t_object = OBJECT_ROTATION.inv().apply(ctx.mu_t - OBJECT_POSITION)
    R = OBJECT_ROTATION.as_matrix()
    ctx.sigma_t_object = np.einsum('ji,njk,kl->nil', R, ctx.sigma_t, R)
    ctx.mu_t_ori_object = None
    ctx.q0_object = None
    ctx.object_twist_stamp = None
    ctx.object_linear_velocity = np.zeros(3)
    ctx.object_angular_velocity = np.zeros(3)
    return ctx


def _both(alpha, x_ref, user_lin):
    base_node, object_node = _Node(alpha), _ObjectNode(alpha)
    base_node._run_base_frame_arbitration(_ctx(x_ref, user_lin))
    object_node._run_object_frame_arbitration(_object_ctx(x_ref, user_lin))
    return base_node.published_reference, object_node.published_reference


def test_still_object_gives_the_same_command_as_the_base_frame_arm():
    cases = [
        (0.5, [0.5, 0.01, 0.0], [0.02, 0.0, 0.0]),      # off the path, pushing along it
        (0.8, [0.5, 0.0, 0.0], [0.03, 0.0, 0.0]),       # on the path
        (1.0, [0.3, -0.04, 0.02], [-0.01, 0.02, 0.0]),  # backward, sideways push
        (1.0, [1.05, 0.0, 0.0], [0.05, 0.0, 0.0]),      # past the goal
        (0.6, [0.98, 0.01, 0.0], [0.04, 0.0, 0.01]),    # inside the end fade
    ]
    for alpha, x_ref, user_lin in cases:
        base, obj = _both(alpha, x_ref, user_lin)
        np.testing.assert_allclose(obj, base, atol=1e-9)


def test_receiver_command_never_exceeds_operator_speed_with_still_object():
    node = _ObjectNode(alpha=1.0)
    ctx = _object_ctx([0.5, 0.2, 0.0], [0.02, 0.0, 0.0])   # far off the path
    node._run_object_frame_arbitration(ctx)
    assert np.linalg.norm(node.published_reference) <= 0.02 + 1e-12


def test_moving_object_adds_only_the_target_point_velocity():
    x_ref, user_lin = [0.5, 0.01, 0.0], [0.02, 0.0, 0.0]
    base, _ = _both(1.0, x_ref, user_lin)
    node = _ObjectNode(alpha=1.0)
    ctx = _object_ctx(x_ref, user_lin)
    ctx.object_twist_stamp = object()
    ctx.object_linear_velocity = np.array([0.0, 0.03, 0.0])
    node._run_object_frame_arbitration(ctx)
    np.testing.assert_allclose(node.published_reference, base + [0.0, 0.03, 0.0], atol=1e-9)


def test_idle_operator_gets_no_assistance_even_if_the_object_moves():
    node = _ObjectNode(alpha=1.0)
    node.active = False
    ctx = _object_ctx([0.5, 0.05, 0.0], [0.0, 0.0, 0.0])
    ctx.object_twist_stamp = object()
    ctx.object_linear_velocity = np.array([0.0, 0.03, 0.0])
    node._run_object_frame_arbitration(ctx)
    np.testing.assert_allclose(node.published_reference, np.zeros(3), atol=1e-12)



class _CapturingObjectNode(_ObjectNode):
    def _publish_guidance_geometry_object(self, ctx, j_star, j_target, R_BO, p_BO,
                                          target_base, q_target_base, sigma_lin, sigma_ang):
        self.captured = SimpleNamespace(j_star=j_star, j_target=j_target,
                                        sigma_lin=sigma_lin, sigma_ang=sigma_ang)


def _graded_object_ctx(x_ref, user_lin):
    """Covariance and rotation-vector covariance that change along the path,
    so the sample they are read at matters."""
    ctx = _object_ctx(x_ref, user_lin)
    n = len(ctx.mu_t)
    scale = np.linspace(1.0, 5.0, n)[:, None, None]
    ctx.sigma_t = np.diag([1e-4, 4e-4, 9e-4])[None] * scale
    R = OBJECT_ROTATION.as_matrix()
    ctx.sigma_t_object = np.einsum('ji,njk,kl->nil', R, ctx.sigma_t, R)
    ctx.has_orientation = True
    ctx.mu_t_ori_object = np.zeros((n, 3))
    ctx.sigma_t_ori_object = np.diag([1e-3, 2e-3, 3e-3])[None] * scale
    ctx.q0_object = OBJECT_ROTATION.inv().as_quat()
    ctx.q_ref = np.array([0.0, 0.0, 0.0, 1.0])
    ctx.c_r_ang_min, ctx.c_r_ang_max, ctx.c_r_ang_med = -10.0, 10.0, 0.0
    return ctx


def test_receiver_guidance_covariance_is_read_like_the_picking_arm():
    """Impedance covariance at the look-ahead sample j_target (not at j*),
    position covariance in base, rotation-vector covariance as it is."""
    node = _CapturingObjectNode(alpha=0.5)
    ctx = _graded_object_ctx([0.5, 0.01, 0.0], [0.02, 0.0, 0.0])
    node._run_object_frame_arbitration(ctx)
    c = node.captured
    assert c.j_target > c.j_star                       # the look-ahead is ahead
    np.testing.assert_allclose(c.sigma_lin, ctx.sigma_t[c.j_target], atol=1e-15)
    np.testing.assert_allclose(c.sigma_ang, ctx.sigma_t_ori_object[c.j_target], atol=1e-15)
