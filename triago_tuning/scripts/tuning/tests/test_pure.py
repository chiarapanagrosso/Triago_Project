"""Off-line unit tests for the pure-logic tuning modules (no ROS needed).

Run:  python3 -m pytest tuning/tests/test_pure.py   (or execute directly)
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from tuning import params, scenarios, metrics, scoring  # noqa: E402


# ---------------------------------------------------------------------------
# params
# ---------------------------------------------------------------------------
def test_defaults_match_cpp():
    d = params.defaults()
    assert d["weight_slack_pos"] == 10000.0
    assert d["weight_slack_rot"] == 5000.0
    assert d["cbf_alpha"] == 0.5
    assert d["cbf_safety_margin"] == 0.03
    assert d["clf_gamma_type"] == "constant"


def test_split_overrides_conditionals():
    # atan mode: constant-mode gains must NOT be emitted, atan gains must be
    p = params.fill_defaults({"clf_gamma_type": "atan",
                              "clf_k_gamma1_pos": 3.0, "clf_k_gamma2_pos": 50.0,
                              "cbf_alpha": 1.2})
    ov = params.split_overrides(p)
    assert "clf_k_gamma1_pos" in ov["qp"]
    assert "clf_k_gamma_pos" not in ov["qp"]      # inactive in atan mode
    assert ov["cbf"]["cbf_alpha"] == 1.2
    # constant mode: the reverse
    p2 = params.fill_defaults({"clf_gamma_type": "constant"})
    ov2 = params.split_overrides(p2)
    assert "clf_k_gamma_pos" in ov2["qp"]
    assert "clf_k_gamma1_pos" not in ov2["qp"]


class _FakeTrial:
    """Minimal Optuna-like trial to exercise params.suggest deterministically."""
    def __init__(self):
        self.log = {}

    def suggest_categorical(self, name, choices):
        v = choices[0]
        self.log[name] = v
        return v

    def suggest_float(self, name, lo, hi, log=False):
        v = (lo * hi) ** 0.5 if log else 0.5 * (lo + hi)
        self.log[name] = v
        return v

    def suggest_int(self, name, lo, hi, log=False):
        v = int((lo + hi) // 2)
        self.log[name] = v
        return v


def test_suggest_respects_conditions():
    active = ["clf_gamma_type", "clf_k_gamma_pos", "clf_k_gamma1_pos",
              "clf_k_gamma2_pos", "cbf_alpha", "weight_slack_pos"]
    tr = _FakeTrial()
    chosen = params.suggest(tr, active)
    # clf_gamma_type resolves to "constant" (first choice) -> atan gains skipped
    assert chosen["clf_gamma_type"] == "constant"
    assert "clf_k_gamma_pos" in chosen
    assert "clf_k_gamma1_pos" not in chosen
    assert "cbf_alpha" in chosen and "weight_slack_pos" in chosen


# ---------------------------------------------------------------------------
# scenarios
# ---------------------------------------------------------------------------
def test_free_scenario_excites_all_six_channels():
    scn = scenarios.default_scenarios()["free"]
    start_pos = np.array([0.5, 0.35, 1.0])
    start_quat = scenarios.quat_from_rpy([3.14, 0.0, 0.0])
    tl = scenarios.build_arm_timeline(
        start_pos, start_quat, scn.left, scn.v_max, scn.w_max,
        scn.min_seg_duration, scn.settle_time, rate_hz=100.0)
    peaks = scenarios.excitation_report(tl, start_quat)
    # every position axis and every orientation axis must be meaningfully excited
    for ax in ("pos_x", "pos_y", "pos_z"):
        assert peaks[ax] > 0.02, (ax, peaks[ax])
    for ax in ("ori_roll", "ori_pitch", "ori_yaw"):
        assert peaks[ax] > 0.1, (ax, peaks[ax])
    # velocity limits respected (with small numerical margin)
    assert np.max(np.linalg.norm(tl.lin_vel, axis=1)) <= scn.v_max * 1.05
    assert np.max(np.linalg.norm(tl.ang_vel, axis=1)) <= scn.w_max * 1.20


def test_quintic_boundary_conditions():
    # s(0)=0, s(1)=1, zero velocity at the ends
    start = np.zeros(3)
    q = np.array([1.0, 0, 0, 0])
    wp = [scenarios.Waypoint((1.0, 0.0, 0.0), (0.0, 0.0, 0.0), False)]
    tl = scenarios.build_arm_timeline(start, q, wp, 1.0, 1.0, 2.0, 0.0, 100.0)
    assert np.linalg.norm(tl.lin_vel[-1]) < 1e-2   # ends at rest
    assert np.linalg.norm(tl.pos[-1] - np.array([1, 0, 0])) < 1e-6


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def _make_decaying_phase(rate=3.0, T=10.0, dt=0.01, noise=0.0, floor=0.0):
    t = np.arange(0, T, dt)
    e = (0.3 * np.exp(-rate * t) + floor)
    ep = np.stack([e, 0.3 * e, 0.2 * e], axis=1)  # (T,3)
    eo = np.stack([0.5 * e, 0.2 * e, 0.1 * e], axis=1)
    u = np.stack([0.2 * np.exp(-rate * t) * np.cos(2 * t) for _ in range(7)], axis=1)
    cbf = 0.2 + 0.0 * t
    slack = np.stack([e * 0.01] * 4, axis=1)
    return {
        "tp_l": t, "ep_l": ep, "eo_l": eo,
        "tp_r": t, "ep_r": ep, "eo_r": eo,
        "tu_l": t, "u_l": u, "tu_r": t, "u_r": u,
        "tc": t, "cbf": cbf,
        "ts": t, "slack": slack,
        "tf": t, "freq": 100 + 0 * t,
    }


def test_metrics_good_run_converges():
    ph = _make_decaying_phase(rate=4.0, floor=0.0)
    m = metrics.compute_phase_metrics(ph, metrics.MetricConfig(), traj_done_t=8.0)
    assert m["pos_rmse"] > 0 and np.isfinite(m["pos_rmse"])
    assert m["converged"] is True
    assert np.isfinite(m["settle"]) and m["settle"] < 5.0
    assert m["cbf_min"] == 0.2
    assert m["final_pos"] < 0.02


def test_metrics_bad_run_no_converge():
    ph = _make_decaying_phase(rate=0.1, floor=0.15)  # huge residual, slow
    m = metrics.compute_phase_metrics(ph, metrics.MetricConfig(), traj_done_t=8.0)
    assert m["converged"] is False
    assert np.isnan(m["settle"])
    assert m["final_pos"] > 0.05


def test_stall_detection():
    # distance-to-goal stuck at a large plateau while cbf is engaged -> high stall,
    # zero progress (never gets closer to the goal).
    t = np.arange(0, 10, 0.01)
    dgoal = 0.25 + 0.0 * t
    ep = np.stack([dgoal, 0 * dgoal, 0 * dgoal], axis=1)
    ph = {"tp_l": t, "ep_l": ep, "eo_l": 0 * ep, "dgoal_l": dgoal,
          "tp_r": t, "ep_r": ep, "eo_r": 0 * ep, "dgoal_r": dgoal,
          "tc": t, "cbf": 0.01 + 0 * t,
          "ts": t, "slack": np.stack([0.02 + 0 * dgoal] * 4, axis=1)}
    m = metrics.compute_phase_metrics(ph, metrics.MetricConfig())
    assert m["stall_frac"] > 0.8, m["stall_frac"]
    assert m["progress_frac"] == 0.0, m["progress_frac"]


def test_progress_and_slide():
    # distance-to-goal steadily shrinks (arm slides to the goal) -> high progress,
    # ~zero stall even though a barrier is active the whole time.
    t = np.arange(0, 10, 0.01)
    dgoal = np.linspace(0.3, 0.02, t.size)     # approaches the goal
    ep = np.stack([dgoal, 0 * dgoal, 0 * dgoal], axis=1)
    ph = {"tp_l": t, "ep_l": ep, "eo_l": 0 * ep, "dgoal_l": dgoal,
          "tp_r": t, "ep_r": ep, "eo_r": 0 * ep, "dgoal_r": dgoal,
          "tc": t, "cbf": 0.01 + 0 * t,
          "ts": t, "slack": np.stack([0.02 + 0 * dgoal] * 4, axis=1)}
    m = metrics.compute_phase_metrics(ph, metrics.MetricConfig())
    assert m["progress_frac"] > 0.85, m["progress_frac"]
    assert m["stall_frac"] < 0.1, m["stall_frac"]


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------
def test_goodness_monotone():
    s_min = scoring.MetricSpec("k", "min", 1.0, good=0.0, bad=0.1)
    assert abs(s_min.goodness(0.0) - 1.0) < 1e-9
    assert abs(s_min.goodness(0.1) - 0.0) < 1e-9
    assert 0.4 < s_min.goodness(0.06) < 0.6
    assert s_min.goodness(-1.0) == 1.0   # better than good -> clamped 1
    s_max = scoring.MetricSpec("k", "max", 1.0, good=0.03, bad=0.0)
    assert abs(s_max.goodness(0.03) - 1.0) < 1e-9
    assert abs(s_max.goodness(0.0) - 0.0) < 1e-9
    assert s_max.goodness(-0.05) == 0.0  # breach -> 0


def test_safety_gate_and_objective():
    cfg = scoring.default_scoring_config()
    safe = {"status": "ok", "free": {"pos_rmse": 0.02, "settle": 4.0, "final_pos": 0.01},
            "collide": {"cbf_min": 0.02, "stall_frac": 0.02, "progress_frac": 0.8}}
    unsafe = {"status": "ok", "free": {"pos_rmse": 0.02},
              "collide": {"cbf_min": -0.05}}
    assert scoring.is_safe(safe, cfg) is True
    assert scoring.is_safe(unsafe, cfg) is False
    obj_safe = scoring.optimiser_objective(safe, cfg)
    obj_unsafe = scoring.optimiser_objective(unsafe, cfg)
    assert 0.0 <= obj_safe <= 1.0
    assert obj_unsafe > 1.0                 # unsafe strictly worse than any safe


def test_feasibility_filter():
    cfg = scoring.default_scoring_config()
    ok_c, _ = scoring.check_feasibility({"clf_gamma_type": "constant",
                                         "clf_k_gamma_pos": 10.0, "clf_k_gamma_rot": 8.0}, cfg)
    assert ok_c
    bad, reason = scoring.check_feasibility({"clf_gamma_type": "atan",
                                             "clf_k_gamma1_pos": 0.012, "clf_k_gamma2_pos": 1.0,
                                             "clf_k_gamma1_rot": 0.008, "clf_k_gamma2_rot": 1.0}, cfg)
    assert not bad and "rate_too_low" in reason


def test_aggregate_worst_case_safety():
    cfg = scoring.default_scoring_config()
    runs = [
        {"status": "ok", "collide": {"cbf_min": 0.03}, "free": {"pos_rmse": 0.05}},
        {"status": "ok", "collide": {"cbf_min": -0.01}, "free": {"pos_rmse": 0.07}},
    ]
    agg = scoring.aggregate_runs(runs, cfg)
    assert agg["collide"]["cbf_min"] == -0.01     # worst case
    assert scoring.is_safe(agg, cfg) is False       # one unsafe -> aggregate unsafe


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for fn in fns:
        fn()
        print(f"  PASS  {fn.__name__}")
        passed += 1
    print(f"\n{passed}/{len(fns)} pure-logic tests passed.")
