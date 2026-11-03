"""The path geometry the arbitrator publishes for the haptic renderers
(/arbitrator/guidance_geometry/<arm>): which sample, which tangent, which
covariance, in which frame. The tube law that consumes it is tested in
haption_force_manager (test_guidance_vec_field_feedback.cpp)."""
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from shared_autonomy_arbitrator.arbitrator_node import SharedAutonomyArbitrator
from triago_qp_msgs.msg import GuidanceGeometry

_N = 41
_PATH = np.column_stack([np.linspace(0.0, 1.0, _N), np.zeros(_N), np.zeros(_N)])
_SIGMA = np.tile(np.diag([1e-2, 1e-4, 4e-4]), (_N, 1, 1))
_ROTVEC = np.column_stack([np.zeros(_N), np.zeros(_N), np.linspace(0.0, 1.0, _N)])
_SIGMA_ORI = np.tile(np.eye(3) * 1e-3, (_N, 1, 1))
_Q0 = np.array([0.0, 0.0, 0.0, 1.0])
_J = 20


def _node(renderer='vector_field'):
    node = SharedAutonomyArbitrator.__new__(SharedAutonomyArbitrator)
    node.guidance_renderer = renderer
    node.dt = 0.01
    node.policy_tangent_half_window = 5
    node.policy_tangent_min_speed_lin = 0.0
    node.policy_tangent_min_speed_ang = 0.0
    node.nearest_search_window = 1000
    node.phase_forward_only = False
    node.published = []
    node._publish_guidance_geometry = (
        lambda ctx, renderer, position, quaternion, tangent, tangent_ang, cov_lin, cov_ang:
        node.published.append(SimpleNamespace(
            renderer=renderer, position=np.asarray(position),
            quaternion=np.asarray(quaternion), tangent=np.asarray(tangent),
            tangent_ang=np.asarray(tangent_ang), cov_lin=np.asarray(cov_lin),
            cov_ang=None if cov_ang is None else np.asarray(cov_ang))))
    return node


def _human(position, quaternion=(0.0, 0.0, 0.0, 1.0)):
    return SimpleNamespace(pose=SimpleNamespace(
        position=SimpleNamespace(x=position[0], y=position[1], z=position[2]),
        orientation=SimpleNamespace(
            x=quaternion[0], y=quaternion[1], z=quaternion[2], w=quaternion[3])))


def _base_ctx(position, orientation=False):
    return SimpleNamespace(
        arm='right', human_target=_human(position), n_active=_N,
        mu_t=_PATH, sigma_t=_SIGMA, has_orientation=orientation,
        mu_t_ori=_ROTVEC if orientation else None,
        sigma_t_ori=_SIGMA_ORI if orientation else None,
        q0_nom=_Q0 if orientation else None, q_ref=np.array([0.0, 0.0, 0.0, 1.0]))


# ------------------------------------------------------------ tube geometry

def test_tube_geometry_is_the_sample_at_the_phase():
    node = _node()
    node._publish_tube_geometry(_base_ctx([0.5, 0.03, 0.0]), _J)
    (g,) = node.published
    assert g.renderer == GuidanceGeometry.RENDERER_VECTOR_FIELD
    np.testing.assert_allclose(g.position, _PATH[_J], atol=1e-12)
    np.testing.assert_allclose(g.tangent, [1.0, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(g.cov_lin, _SIGMA[_J])
    assert g.cov_ang is None            # no orientation channel


def test_tube_geometry_tangent_is_unknown_below_the_minimum_speed():
    node = _node()
    node.policy_tangent_min_speed_lin = 10.0      # path speed is 1 m/s / 1 s...
    node._publish_tube_geometry(_base_ctx([0.5, 0.0, 0.0]), _J)
    np.testing.assert_allclose(node.published[0].tangent, np.zeros(3))


def test_tube_geometry_carries_the_orientation_channel():
    node = _node()
    node._publish_tube_geometry(_base_ctx([0.5, 0.0, 0.0], orientation=True), _J)
    (g,) = node.published
    np.testing.assert_allclose(g.tangent_ang, [0.0, 0.0, 1.0], atol=1e-9)
    expected = Rotation.from_rotvec(_ROTVEC[_J]).as_quat()
    assert abs(abs(np.dot(g.quaternion, expected)) - 1.0) < 1e-9
    np.testing.assert_allclose(g.cov_ang, _SIGMA_ORI[_J])


def test_both_renderers_use_the_phase_of_the_reference_not_the_operator():
    """Same j* for both laws: the tube at j*, the impedance target at its
    look-ahead. The operator's own pose does not choose the sample."""
    j_star, j_target = 10, 15
    ctx = _base_ctx([0.9, 0.0, 0.0])      # operator far from sample j*
    tube, impedance = _node('vector_field'), _node('impedance')
    tube._publish_guidance_geometry_base(ctx, j_star, j_target)
    impedance._publish_guidance_geometry_base(ctx, j_star, j_target)
    np.testing.assert_allclose(tube.published[0].position, _PATH[j_star], atol=1e-12)
    np.testing.assert_allclose(impedance.published[0].position, _PATH[j_target], atol=1e-12)


def test_tube_geometry_in_object_frame_is_rotated_into_base():
    node = _node()
    R_BO = Rotation.from_euler('z', 90, degrees=True)
    p_BO = np.array([1.0, 2.0, 0.0])
    ctx = _base_ctx([0.0, 0.0, 0.0], orientation=True)
    ctx.mu_t_object, ctx.sigma_t_object = _PATH, _SIGMA
    ctx.mu_t_ori_object, ctx.sigma_t_ori_object = _ROTVEC, _SIGMA_ORI
    ctx.q0_object = _Q0
    ctx.object_orientation = R_BO.as_quat()
    # operator at the object-frame point (0.5, 0.03, 0) -> base frame
    ctx.human_target = _human(R_BO.apply([0.5, 0.03, 0.0]) + p_BO)
    node._publish_tube_geometry(ctx, _J, R_BO, p_BO)
    (g,) = node.published
    np.testing.assert_allclose(g.position, R_BO.apply(_PATH[_J]) + p_BO, atol=1e-9)
    np.testing.assert_allclose(g.tangent, R_BO.apply([1.0, 0.0, 0.0]), atol=1e-9)
    np.testing.assert_allclose(g.tangent_ang, R_BO.apply([0.0, 0.0, 1.0]), atol=1e-9)
    R = R_BO.as_matrix()
    np.testing.assert_allclose(g.cov_lin, R @ _SIGMA[_J] @ R.T, atol=1e-12)
    expected = (R_BO * Rotation.from_rotvec(_ROTVEC[_J])).as_quat()
    assert abs(abs(np.dot(g.quaternion, expected)) - 1.0) < 1e-9


# ------------------------------------------------------- impedance geometry

def test_impedance_geometry_is_the_look_ahead_sample_with_its_covariance():
    node = _node('impedance')
    ctx = _base_ctx([0.5, 0.0, 0.0], orientation=True)
    node._publish_impedance_geometry(ctx, 30)
    (g,) = node.published
    assert g.renderer == GuidanceGeometry.RENDERER_IMPEDANCE
    np.testing.assert_allclose(g.position, _PATH[30])
    np.testing.assert_allclose(g.cov_lin, _SIGMA[30])
    np.testing.assert_allclose(g.cov_ang, _SIGMA_ORI[30])


def test_impedance_geometry_without_orientation_model_has_no_angular_covariance():
    node = _node('impedance')
    node._publish_impedance_geometry(_base_ctx([0.5, 0.0, 0.0]), 30)
    assert node.published[0].cov_ang is None


def test_impedance_geometry_uses_the_base_frame_arguments_when_given():
    node = _node('impedance')
    ctx = _base_ctx([0.5, 0.0, 0.0])
    target = np.array([9.0, 8.0, 7.0])
    q = np.array([0.0, 0.0, 1.0, 0.0])
    sigma = np.eye(3) * 5.0
    node._publish_impedance_geometry(
        ctx, 30, target_position_base=target, q_target_base=q,
        sigma_lin_base=sigma, sigma_ang_base=sigma)
    g = node.published[0]
    np.testing.assert_allclose(g.position, target)
    np.testing.assert_allclose(g.quaternion, q)
    np.testing.assert_allclose(g.cov_lin, sigma)
    np.testing.assert_allclose(g.cov_ang, sigma)


# ------------------------------------------------------------- dispatching

def test_renderer_parameter_selects_the_geometry_that_is_published():
    for renderer, expected in (
            ('vector_field', GuidanceGeometry.RENDERER_VECTOR_FIELD),
            ('impedance', GuidanceGeometry.RENDERER_IMPEDANCE)):
        node = _node(renderer)
        node._publish_guidance_geometry_base(_base_ctx([0.5, 0.0, 0.0]), 20, 30)
        assert [g.renderer for g in node.published] == [expected]
