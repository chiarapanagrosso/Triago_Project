"""Base-frame arbitration uses the path follower; x_ref marker colour tracks alpha."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from shared_autonomy_arbitrator.arbitrator_node import SharedAutonomyArbitrator
from shared_autonomy_arbitrator.path_following_assist import PathFollowingParams

DT_LOOP = 0.005


class _Node(SharedAutonomyArbitrator):
    """The real base-frame arbitration method with ROS plumbing mocked out."""

    def __init__(self, alpha):
        self._alpha = alpha
        self.active = True
        self.published_reference = None
        self.guidance_mode = 'blending_only'
        self.dt = 0.01
        self._dt_loop = DT_LOOP
        self.path_tangent_half_window = 20
        self.path_following_params = PathFollowingParams()
        self.nearest_search_window = 200
        self.orientation_weight = 0.0
        self.phase_forward_only = False
        self.lookahead_steps = 30
        self.lookahead_distance_m = 0.0
        self.terminal_target_lock_enabled = False
        self.rviz_marker_hz = 1.0
        self._marker_decim = 10 ** 9
        self._arc_length_cache = {}
        self.q_lin = 3.0
        self.q_ang = 3.0
        self.T_f = 200
        self.alpha_max = 1.0
        self.spring_gain_ang = 3.0
        self.sigma_floor_m = 0.002
        self.sigma_floor_rad = 0.0349
        self.c_r_sigmoid_gain_lin = 10.0
        self.c_r_sigmoid_gain_ang = 10.0

    def __getattr__(self, name):                    # publishers, logger, clock
        mock = MagicMock()
        object.__setattr__(self, name, mock)
        return mock

    def _is_human_input_active(self, ctx):
        return self.active

    def _run_channel(self, x_r, mu_j, sigma_j, *args, **kwargs):
        return (self._alpha, 0.0, 0.0, 1.0, 0.0, 0.0, [0.0] * 11)

    def _publish_reference(self, ctx, v_lin, v_ang):
        self.published_reference = np.array(v_lin)

    def _publish_guidance_geometry_base(self, ctx, j_star, j_target):
        pass


def _ctx(x_ref, user_lin, length=1.0, n=1001):
    s = np.linspace(0.0, length, n)
    path = np.column_stack([s, np.zeros(n), np.zeros(n)])
    twist = SimpleNamespace(
        linear=SimpleNamespace(x=user_lin[0], y=user_lin[1], z=user_lin[2]),
        angular=SimpleNamespace(x=0.0, y=0.0, z=0.0))
    return SimpleNamespace(
        arm='right', x_ref=np.array(x_ref, dtype=float), x_user=None,
        q_ref=np.array([0.0, 0.0, 0.0, 1.0]), ee_position=np.zeros(3),
        ee_quaternion=None, human_target=SimpleNamespace(twist=twist),
        mu_t=path, sigma_t=np.tile(np.eye(3) * 1e-4, (n, 1, 1)),
        n_active=n, j_prev=None, has_orientation=False, mu_t_ori=None,
        c_r_lin_min=-10.0, c_r_lin_max=10.0, c_r_lin_med=0.0,
        M_Da_lin=0.0, M_Da_ang=0.0, alpha_lin=0.0, alpha_ang=0.0,
        j_log_counter=0, marker_tick=0, terminal_target_locked=False)


def test_operator_speed_paces_the_automation():
    node = _Node(alpha=0.5)
    ctx = _ctx([0.5, 0.01, 0.0], [0.02, 0.0, 0.0])
    node._run_base_frame_arbitration(ctx)
    # Old spring law would have moved x_ref at ~2.9x the operator's speed.
    assert np.linalg.norm(node.published_reference) < 0.021
    assert node.published_reference[1] < 0.0           # pulled back to the path


def test_transparent_when_on_path_and_aligned():
    node = _Node(alpha=0.8)
    ctx = _ctx([0.5, 0.0, 0.0], [0.03, 0.0, 0.0])
    node._run_base_frame_arbitration(ctx)
    np.testing.assert_allclose(node.published_reference, [0.03, 0.0, 0.0], atol=1e-9)


def test_reference_past_the_goal_is_called_back():
    node = _Node(alpha=1.0)
    ctx = _ctx([1.05, 0.0, 0.0], [0.05, 0.0, 0.0])
    node._run_base_frame_arbitration(ctx)
    assert node.published_reference[0] < 0.0


def test_no_operator_input_means_no_automation():
    node = _Node(alpha=0.8)
    ctx = _ctx([0.5, 0.05, 0.0], [0.0, 0.0, 0.0])
    node._run_base_frame_arbitration(ctx)
    np.testing.assert_allclose(node.published_reference, np.zeros(3), atol=1e-12)


def test_authority_colour_runs_green_to_red():
    rgb = SharedAutonomyArbitrator._authority_rgb
    assert rgb(0.0) == (0.0, 1.0, 0.0)
    assert rgb(0.5) == (1.0, 1.0, 0.0)
    assert rgb(1.0) == (1.0, 0.0, 0.0)
    assert rgb(-1.0) == rgb(0.0) and rgb(3.0) == rgb(1.0)
    reds = [rgb(a / 10)[0] for a in range(11)]
    greens = [rgb(a / 10)[1] for a in range(11)]
    assert reds == sorted(reds) and greens == sorted(greens, reverse=True)


# ------------------------------------------------- reference_debug / live q

def _last_debug(node):
    from shared_autonomy_arbitrator import reference_debug_layout as layout
    msg = node.pub_reference_debug['right'].publish.call_args[0][0]
    return layout.unpack(msg.data)


def test_reference_debug_carries_blended_and_operator_only_references():
    node = _Node(alpha=0.5)
    ctx = _ctx([0.5, 0.01, 0.0], [0.02, 0.0, 0.0])
    ctx.x_user = ctx.x_ref.copy()
    for _ in range(200):
        node._run_base_frame_arbitration(ctx)
    d = _last_debug(node)
    np.testing.assert_allclose(d['x_ref'], ctx.x_ref)
    np.testing.assert_allclose(d['x_user'], [0.5 + 0.02 * 200 * DT_LOOP, 0.01, 0.0])
    np.testing.assert_allclose(d['v_user'], [0.02, 0.0, 0.0])
    assert d['human_active'][0] == 1.0
    # blended reference moved toward the path, the operator-only one did not
    assert d['x_ref'][1] < 0.01 - 1e-4
    np.testing.assert_allclose(d['x_near'][1], 0.0, atol=1e-12)
    np.testing.assert_allclose(d['sigma_near'], [0.01, 0.01, 0.01])   # sqrt(1e-4)


def test_reference_debug_seeds_the_shadow_reference_when_missing():
    node = _Node(alpha=0.0)
    ctx = _ctx([0.5, 0.0, 0.0], [0.02, 0.0, 0.0])
    assert ctx.x_user is None
    node._run_base_frame_arbitration(ctx)
    np.testing.assert_allclose(_last_debug(node)['x_user'], [0.5 + 0.02 * DT_LOOP, 0.0, 0.0])


def test_q_is_live_tunable_and_validated():
    node = _Node(alpha=0.0)
    ok = node._on_set_parameters([SimpleNamespace(name='q_lin', value=1.5),
                                  SimpleNamespace(name='q_ang', value=0.8)])
    assert ok.successful and node.q_lin == 1.5 and node.q_ang == 0.8
    for bad in (0.0, -1.0, 'x', True):
        res = node._on_set_parameters([SimpleNamespace(name='q_lin', value=bad)])
        assert not res.successful
    assert node.q_lin == 1.5                        # rejected updates change nothing


# ------------------------------------------------- alpha is continuous at pauses

class _RealChannelNode(_Node):
    """Same node, but with the real confidence -> alpha computation."""
    _run_channel = SharedAutonomyArbitrator._run_channel


def test_alpha_does_not_drop_when_the_operator_pauses():
    node = _RealChannelNode(alpha=0.0)
    node.alpha_max = 1.0
    ctx = _ctx([0.5, 0.2, 0.0], [0.02, 0.0, 0.0])      # 20 cm off a 1 cm-wide tube
    ctx.sigma_t = np.tile(np.eye(3) * 1e-4, (len(ctx.mu_t), 1, 1))
    for _ in range(50):
        node._run_base_frame_arbitration(ctx)
    moving = ctx.alpha_lin
    assert moving > 0.3
    node.active = False
    idle = []
    for _ in range(50):
        node._run_base_frame_arbitration(ctx)
        idle.append(ctx.alpha_lin)
    assert min(idle) > 0.99 * moving                    # no step to zero
    assert max(np.abs(np.diff([moving] + idle))) < 5e-3 # and no jump either
    node.active = True
    node._run_base_frame_arbitration(ctx)
    assert abs(ctx.alpha_lin - idle[-1]) < 5e-3         # resuming is smooth too


def _oriented_ctx(user_lin):
    ctx = _ctx([0.5, 0.0, 0.0], user_lin)
    n = len(ctx.mu_t)
    ctx.has_orientation = True
    ctx.mu_t_ori = np.zeros((n, 3))
    ctx.sigma_t_ori = np.tile(np.eye(3) * 1e-2, (n, 1, 1))
    ctx.q0_nom = np.array([0.0, 0.0, 0.0, 1.0])
    ctx.q_ref = np.array([0.0, 0.0, np.sin(0.15), np.cos(0.15)])   # 0.3 rad off
    ctx.c_r_ang_min, ctx.c_r_ang_max, ctx.c_r_ang_med = -10.0, 10.0, 0.0
    return ctx


def test_idle_operator_gets_no_automation_even_though_alpha_is_nonzero():
    node = _Node(alpha=0.8)
    node.active = False
    ctx = _oriented_ctx([0.0, 0.0, 0.0])
    q_before = ctx.q_ref.copy()
    node._run_base_frame_arbitration(ctx)
    assert ctx.alpha_lin == 0.8 and ctx.alpha_ang == 0.8   # alpha not reset
    np.testing.assert_allclose(node.published_reference, np.zeros(3), atol=1e-12)
    np.testing.assert_allclose(ctx.q_ref, q_before)         # orientation frozen


def test_active_operator_still_gets_the_angular_spring():
    node = _Node(alpha=0.8)
    ctx = _oriented_ctx([0.02, 0.0, 0.0])
    q_before = ctx.q_ref.copy()
    node._run_base_frame_arbitration(ctx)
    assert not np.allclose(ctx.q_ref, q_before)            # rotating back toward the path
