"""Closed-loop and property tests for the path-following assistance velocity.

The closed-loop tests integrate x_ref exactly like the arbitrator does
(x_ref += v_out * dt), against a dense polyline standing in for the learned
mean, with a synthetic operator.
"""
import math

import numpy as np

from shared_autonomy_arbitrator.path_following_assist import (
    PathFollowingParams,
    approach_angle,
    blend_velocity,
    path_following_velocity,
)

P = PathFollowingParams()
DT = 0.005


def _line(n=4000, length=4.0):
    s = np.linspace(0.0, length, n)
    return np.column_stack([s, np.zeros(n), np.zeros(n)])


def _arc(radius=1.0, sweep=math.pi, n=4000):
    a = np.linspace(0.0, sweep, n)
    return np.column_stack([radius * np.sin(a), radius * (1 - np.cos(a)), np.zeros(n)])


def _nearest(path, x):
    j = int(np.argmin(np.linalg.norm(path - x, axis=1)))
    lo, hi = max(0, j - 1), min(len(path) - 1, j + 1)
    t = path[hi] - path[lo]
    return path[j], t / (np.linalg.norm(t) + 1e-12), j


def _simulate(path, x0, user, alpha, t_end, dt=DT):
    """user(t, x, t_hat) -> u.  Returns positions, lateral errors."""
    x = np.array(x0, dtype=float)
    xs, errs = [x.copy()], []
    for k in range(int(t_end / dt)):
        near, t_hat, _ = _nearest(path, x)
        u = user(k * dt, x, t_hat)
        v_auto = path_following_velocity(u, x, near, t_hat, P)
        x = x + blend_velocity(u, v_auto, alpha) * dt
        near, t_hat, _ = _nearest(path, x)
        off = near - x
        errs.append(float(np.linalg.norm(off - t_hat * np.dot(t_hat, off))))
        xs.append(x.copy())
    return np.array(xs), np.array(errs)


# ---------------------------------------------------------------- properties

def test_on_path_pushing_along_tangent_is_unchanged():
    t = np.array([1.0, 0.0, 0.0])
    u = 0.07 * t
    v = path_following_velocity(u, np.zeros(3), np.zeros(3), t, P)
    np.testing.assert_allclose(v, u, atol=1e-12)


def test_idle_user_gives_zero_automation():
    v = path_following_velocity(
        np.zeros(3), np.array([0.0, 0.1, 0.0]), np.zeros(3),
        np.array([1.0, 0.0, 0.0]), P)
    np.testing.assert_array_equal(v, np.zeros(3))


def test_automation_never_exceeds_user_speed_and_mix_never_speeds_up():
    rng = np.random.default_rng(0)
    for _ in range(500):
        u = rng.normal(size=3) * rng.uniform(0.001, 0.3)
        x = rng.normal(size=3) * 0.1
        near = rng.normal(size=3) * 0.1
        t = rng.normal(size=3)
        v = path_following_velocity(u, x, near, t, P)
        assert np.linalg.norm(v) <= np.linalg.norm(u) + 1e-12
        for alpha in (0.0, 0.3, 0.8, 1.0):
            out = blend_velocity(u, v, alpha)
            assert np.linalg.norm(out) <= np.linalg.norm(u) + 1e-12


def test_positive_homogeneity_the_path_is_followed_in_space_not_time():
    rng = np.random.default_rng(1)
    for _ in range(100):
        u = rng.normal(size=3) * 0.05
        x = rng.normal(size=3) * 0.1
        near = rng.normal(size=3) * 0.1
        t = rng.normal(size=3)
        v1 = path_following_velocity(u, x, near, t, P)
        v3 = path_following_velocity(3.0 * u, x, near, t, P)
        np.testing.assert_allclose(v3, 3.0 * v1, atol=1e-12)


def test_pull_toward_path_is_never_negative():
    """Lyapunov ingredient: at alpha = 1 the lateral error cannot grow."""
    rng = np.random.default_rng(2)
    for _ in range(500):
        u = rng.normal(size=3) * 0.1
        x = rng.normal(size=3) * 0.1
        near = rng.normal(size=3) * 0.1
        t = rng.normal(size=3)
        t_hat = t / np.linalg.norm(t)
        off = near - x
        e_n = off - t_hat * np.dot(t_hat, off)
        if np.linalg.norm(e_n) < 1e-6:
            continue
        v = path_following_velocity(u, x, near, t, P)
        toward = float(np.dot(v, e_n / np.linalg.norm(e_n)))
        assert toward >= -1e-12


def test_approach_angle_is_zero_on_path_and_saturates_below_ninety_degrees():
    assert approach_angle(0.0, P) == 0.0
    assert approach_angle(10.0, P) <= P.psi_max + 1e-12
    assert P.psi_max < math.pi / 2


def test_pure_sideways_push_invents_no_forward_progress():
    t = np.array([1.0, 0.0, 0.0])
    x = np.array([0.5, 0.08, 0.0])
    near = np.array([0.5, 0.0, 0.0])
    u = np.array([0.0, -0.05, 0.0])          # pushes toward the path, sideways
    v = path_following_velocity(u, x, near, t, P)
    assert abs(v[0]) < 1e-12                  # no along-path component invented
    assert v[1] < 0.0                         # still helps the return


def test_alpha_zero_is_exactly_transparent():
    u = np.array([0.03, -0.02, 0.01])
    v = path_following_velocity(
        u, np.array([0.0, 0.1, 0.0]), np.zeros(3), np.array([1.0, 0.0, 0.0]), P)
    np.testing.assert_array_equal(blend_velocity(u, v, 0.0), u)


def test_degenerate_tangent_is_transparent():
    u = np.array([0.03, -0.02, 0.01])
    v = path_following_velocity(u, np.zeros(3), np.ones(3), np.zeros(3), P)
    np.testing.assert_array_equal(v, u)


# --------------------------------------------------------------- closed loop

def test_alpha_one_converges_monotonically_without_overshoot_on_a_line():
    path = _line()
    x0 = [0.2, 0.10, 0.05]
    forward = lambda t, x, th: 0.08 * th
    _, errs = _simulate(path, x0, forward, alpha=1.0, t_end=30.0)
    assert errs[-1] < 1e-3
    assert np.all(np.diff(errs) <= 1e-9)      # monotone: no overshoot, no oscillation


def test_alpha_one_converges_on_a_curved_path():
    path = _arc()
    x0 = path[100] + np.array([0.0, -0.08, 0.04])
    forward = lambda t, x, th: 0.08 * th
    _, errs = _simulate(path, x0, forward, alpha=1.0, t_end=25.0)
    assert errs[-1] < 5e-3


def test_same_path_is_traced_at_half_the_speed():
    path = _line()
    x0 = [0.2, 0.10, 0.0]
    fast, _ = _simulate(path, x0, lambda t, x, th: 0.10 * th, 1.0, 10.0)
    slow, _ = _simulate(path, x0, lambda t, x, th: 0.05 * th, 1.0, 20.0)
    # compare the geometry: lateral offset as a function of along-path position
    grid = np.linspace(0.3, 0.9, 20)
    f = np.interp(grid, fast[:, 0], fast[:, 1])
    s = np.interp(grid, slow[:, 0], slow[:, 1])
    np.testing.assert_allclose(f, s, atol=2e-3)


def test_operator_can_reverse_along_the_path_and_still_converges():
    path = _line()
    x0 = [2.0, 0.08, 0.0]
    backward = lambda t, x, th: -0.06 * th
    xs, errs = _simulate(path, x0, backward, alpha=1.0, t_end=20.0)
    assert xs[-1, 0] < xs[0, 0] - 0.3          # moved backward
    assert errs[-1] < 1e-3


def test_stopped_operator_means_no_motion():
    path = _line()
    x0 = [0.5, 0.1, 0.0]
    xs, _ = _simulate(path, x0, lambda t, x, th: np.zeros(3), 1.0, 2.0)
    np.testing.assert_allclose(xs[-1], x0, atol=1e-12)


def test_low_alpha_keeps_the_operator_in_charge():
    path = _line()
    x0 = [0.2, 0.0, 0.0]
    drift = lambda t, x, th: 0.06 * th + np.array([0.0, 0.02, 0.0])
    xs_lo, _ = _simulate(path, x0, drift, alpha=0.1, t_end=10.0)
    xs_hi, _ = _simulate(path, x0, drift, alpha=0.6, t_end=10.0)
    assert abs(xs_hi[-1, 1]) < abs(xs_lo[-1, 1])     # more alpha -> smaller drift
    assert xs_lo[-1, 1] > 0.05                        # operator still wins at low alpha


# ---------------------------------------------------------------- path ends

def _ends_velocity(u, x_along, y=0.0, length=1.0):
    """v_auto on a straight path along +x of ``length`` metres.

    The nearest sample is the projection of x_ref clamped to the path, exactly
    as a nearest-sample search would return it.
    """
    x = np.array([x_along, y, 0.0])
    near = np.array([min(max(x_along, 0.0), length), 0.0, 0.0])
    t = np.array([1.0, 0.0, 0.0])
    return path_following_velocity(
        np.asarray(u, dtype=float), x, near, t, P,
        arc_at_nearest=float(near[0]), path_length=length)


def test_ends_are_inert_without_arc_information():
    t = np.array([1.0, 0.0, 0.0])
    u = np.array([0.05, 0.02, 0.0])
    x = np.array([1.3, 0.0, 0.0])
    near = np.array([1.0, 0.0, 0.0])
    plain = path_following_velocity(u, x, near, t, P)
    assert plain[0] > 0.0                      # infinite path: keeps pushing on


def test_interior_far_from_ends_matches_the_infinite_path():
    u = np.array([0.05, 0.02, 0.0])
    x = np.array([0.5, 0.03, 0.0])
    near = np.array([0.5, 0.0, 0.0])
    t = np.array([1.0, 0.0, 0.0])
    plain = path_following_velocity(u, x, near, t, P)
    with_ends = path_following_velocity(
        u, x, near, t, P, arc_at_nearest=0.5, path_length=1.0)
    np.testing.assert_allclose(with_ends, plain, atol=1e-12)


def test_forward_drive_fades_to_zero_at_the_goal():
    u = [0.05, 0.0, 0.0]
    x_at = [_ends_velocity(u, 1.0 - d)[0] for d in (0.5, 0.05, 0.025, 0.0)]
    assert abs(x_at[0] - 0.05) < 1e-12              # far from the goal: full
    assert x_at[1] > x_at[2] > x_at[3]
    assert abs(x_at[3]) < 1e-12


def test_beyond_the_goal_the_automation_pulls_back():
    for over in (0.005, 0.02, 0.1):
        v = _ends_velocity([0.05, 0.0, 0.0], 1.0 + over)
        assert v[0] < 0.0, over                # toward the goal, never onward
        assert np.linalg.norm(v) <= 0.05 + 1e-12


def test_beyond_the_goal_pull_is_continuous_across_the_goal():
    just_in = _ends_velocity([0.05, 0.0, 0.0], 1.0 - 1e-6)
    just_out = _ends_velocity([0.05, 0.0, 0.0], 1.0 + 1e-6)
    np.testing.assert_allclose(just_in, just_out, atol=1e-4)


def test_behind_the_start_the_automation_pulls_toward_the_start():
    v = _ends_velocity([-0.05, 0.0, 0.0], -0.03)   # pushing further behind
    assert v[0] > 0.0
    v = _ends_velocity([0.05, 0.0, 0.0], -0.03)    # pushing toward the start
    assert v[0] > 0.0


def test_backward_drive_fades_at_the_start():
    v = _ends_velocity([-0.05, 0.0, 0.0], 0.0)
    assert abs(v[0]) < 1e-12


def test_beyond_an_end_the_speed_never_exceeds_the_users():
    rng = np.random.default_rng(0)
    for _ in range(300):
        u = rng.normal(size=3) * 0.05
        x_along = rng.uniform(-0.3, 1.3)
        y = rng.normal() * 0.05
        v = _ends_velocity(u, x_along, y)
        assert np.linalg.norm(v) <= np.linalg.norm(u) + 1e-12


def test_reference_that_ran_past_the_goal_is_brought_back_at_full_alpha():
    L = 1.0
    x = np.array([1.08, 0.0, 0.0])
    for _ in range(int(3.0 / DT)):
        near = np.array([min(max(x[0], 0.0), L), 0.0, 0.0])
        u = np.array([0.05, 0.0, 0.0])                # operator keeps pushing on
        v_auto = path_following_velocity(
            u, x, near, np.array([1.0, 0.0, 0.0]), P,
            arc_at_nearest=float(near[0]), path_length=L)
        x = x + blend_velocity(u, v_auto, 1.0) * DT
    assert abs(x[0] - L) < 0.01
