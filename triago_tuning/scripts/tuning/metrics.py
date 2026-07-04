"""
metrics.py -- turn recorded traces into per-phase metrics (pure numpy).

The metrics recorder (a ROS node) samples the controller's debug topics during
each scenario and hands the arrays to :func:`compute_phase_metrics`, which
returns a flat dict. The keys are a **superset** of the historical schema (so old
reports keep working) plus the additional smoothness / convergence / sliding
metrics requested for a "golden" controller.

Aggregation convention: error metrics are reported per-arm *and* aggregated as
the **worst of the two arms** (``max``) so a good aggregate means *both* arms are
good. Safety (``cbf``) is a single robot-wide signal.

Everything here is deterministic and unit-testable off-line on synthetic traces.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

NAN = float("nan")


@dataclass
class MetricConfig:
    pos_tol: float = 0.02        # [m] settle position tolerance
    ori_tol: float = 0.05        # [rad] settle orientation tolerance
    settle_hold: float = 1.0     # [s] must stay within tol this long to "settle"
    cbf_active_thresh: float = 0.05   # [m] cbf below this => barrier "engaged"
    slack_active_thresh: float = 1e-3  # CLF slack considered active
    stall_progress_eps: float = 0.02   # [m/s] |d|e|/dt| below this => not progressing
    stall_far_factor: float = 3.0      # "far" from target => |e| > factor*pos_tol


# ---------------------------------------------------------------------------
# low-level helpers
# ---------------------------------------------------------------------------
def _norm_rows(a: np.ndarray) -> np.ndarray:
    a = np.atleast_2d(a)
    if a.shape[0] == 1 and a.ndim == 2 and a.shape[1] not in (1, 3):
        a = a.T
    return np.linalg.norm(a, axis=1)


def _as_norm(err: np.ndarray) -> np.ndarray:
    """Accept (T,) norms or (T,3) vectors, return (T,) norms."""
    err = np.asarray(err, float)
    if err.ndim == 1:
        return np.abs(err)
    return np.linalg.norm(err, axis=1)


def _rms(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return NAN
    return float(np.sqrt(np.mean(x * x)))


def _safe_diff(y: np.ndarray, t: np.ndarray) -> np.ndarray:
    if len(t) < 2:
        return np.zeros_like(y)
    dt = np.diff(t)
    dt[dt <= 0] = np.nan
    return np.diff(y, axis=0) / dt.reshape([-1] + [1] * (y.ndim - 1))


def _reversals_per_s(u: np.ndarray, t: np.ndarray) -> float:
    """Mean (over joints) sign-changes/s of the command derivative -> chatter."""
    if u is None or len(t) < 3:
        return NAN
    u = np.atleast_2d(np.asarray(u, float))
    if u.shape[0] != len(t):
        u = u.T
    if u.shape[0] != len(t) or u.shape[0] < 3:
        return NAN
    T = t[-1] - t[0]
    if T <= 0:
        return NAN
    du = _safe_diff(u, t)
    sign = np.sign(du)
    sign[sign == 0] = 0
    changes = np.sum(np.abs(np.diff(sign, axis=0)) > 1.5, axis=0)  # +->- or -->+
    return float(np.mean(changes) / T)


def _settle_time(t: np.ndarray, e_pos: np.ndarray, e_ori: np.ndarray,
                 cfg: MetricConfig) -> float:
    """First time (phase-relative) after which BOTH errors stay within tol for
    the rest of the recorded window (>= settle_hold). NaN if never."""
    if len(t) == 0:
        return NAN
    within = (e_pos <= cfg.pos_tol) & (e_ori <= cfg.ori_tol)
    t0 = t[0]
    for i in range(len(t)):
        if within[i] and np.all(within[i:]):
            # require the residual window to be at least settle_hold long
            if (t[-1] - t[i]) >= cfg.settle_hold - 1e-9:
                return float(t[i] - t0)
            return float(t[i] - t0)
    return NAN


def _progress_and_stall(t: np.ndarray, dgoal: np.ndarray, cbf: Optional[np.ndarray],
                        tcbf: Optional[np.ndarray], slack_norm: Optional[np.ndarray],
                        tslack: Optional[np.ndarray], cfg: MetricConfig):
    """
    From the distance-to-final-goal signal ``dgoal(t)`` compute:
      progress = clip((dgoal[0] - min(dgoal)) / dgoal[0], 0, 1)  -- how much closer
                 to the goal the EE got (1 = reached it, 0 = never got closer);
      stall    = time-fraction where the EE is NOT approaching the goal
                 (d(dgoal)/dt >= -eps) while still far from it AND a barrier/CLF
                 slack is active -- i.e. wedged against a constraint in a local
                 minimum instead of sliding around it.
    """
    dgoal = np.asarray(dgoal, float)
    d0 = float(dgoal[0])
    progress = float(np.clip((d0 - np.nanmin(dgoal)) / d0, 0.0, 1.0)) if d0 > 1e-6 else NAN
    if len(t) < 3:
        return progress, NAN
    dd = _safe_diff(dgoal, t)                    # d(distance-to-goal)/dt
    dmid = 0.5 * (dgoal[1:] + dgoal[:-1])
    tm = 0.5 * (t[1:] + t[:-1])
    far = dmid > cfg.stall_far_factor * cfg.pos_tol
    not_approaching = dd > -cfg.stall_progress_eps
    active = np.zeros_like(tm, dtype=bool)
    if cbf is not None and tcbf is not None and len(tcbf) > 1:
        active |= np.interp(tm, tcbf, cbf) < cfg.cbf_active_thresh
    if slack_norm is not None and tslack is not None and len(tslack) > 1:
        active |= np.interp(tm, tslack, slack_norm) > cfg.slack_active_thresh
    stuck = far & not_approaching & active
    w = np.diff(t)
    denom = float(np.sum(w))
    stall = float(np.sum(w[stuck]) / denom) if denom > 0 else NAN
    return progress, stall


# ---------------------------------------------------------------------------
# per-arm tracking metrics
# ---------------------------------------------------------------------------
def _arm_tracking(t: np.ndarray, ep: np.ndarray, eo: np.ndarray,
                  traj_done_t: Optional[float], cfg: MetricConfig) -> Dict[str, float]:
    if len(t) == 0:
        return dict(pos_rmse=NAN, ori_rmse=NAN, pos_max=NAN, ori_max=NAN,
                    final_pos=NAN, final_ori=NAN, settle=NAN, converged=False,
                    overshoot=NAN, ise_pos=NAN)
    e_pos = _as_norm(ep)
    e_ori = _as_norm(eo)
    t0 = t[0]
    out = {
        "pos_rmse": _rms(e_pos),
        "ori_rmse": _rms(e_ori),
        "pos_max": float(np.nanmax(e_pos)) if e_pos.size else NAN,
        "ori_max": float(np.nanmax(e_ori)) if e_ori.size else NAN,
    }
    settle = _settle_time(t, e_pos, e_ori, cfg)
    out["settle"] = settle
    out["converged"] = bool(np.isfinite(settle))
    # final error: mean over the last settle_hold seconds
    tail = t >= (t[-1] - max(cfg.settle_hold, 1e-3))
    out["final_pos"] = float(np.mean(e_pos[tail])) if np.any(tail) else NAN
    out["final_ori"] = float(np.mean(e_ori[tail])) if np.any(tail) else NAN
    # overshoot: peak position error during the settle window (after traj done)
    if traj_done_t is not None:
        seg = (t - t0) >= traj_done_t
        out["overshoot"] = float(np.nanmax(e_pos[seg])) if np.any(seg) else NAN
    else:
        out["overshoot"] = NAN
    # integral squared position error (tracking accuracy over the whole phase)
    out["ise_pos"] = float(np.trapz(e_pos * e_pos, t)) if len(t) > 1 else NAN
    return out


# ---------------------------------------------------------------------------
# public: one phase
# ---------------------------------------------------------------------------
def compute_phase_metrics(phase: Dict[str, np.ndarray],
                          cfg: Optional[MetricConfig] = None,
                          traj_done_t: Optional[float] = None) -> Dict[str, float]:
    """
    ``phase`` provides (any missing key -> that metric becomes NaN):
      tp_l, ep_l(T,3|T), eo_l(T,3|T), tp_r, ep_r, eo_r        (tracking)
      tu_l, u_l(T,Nl), tu_r, u_r(T,Nr)                        (commands)
      tc, cbf(T,)                                             (safety)
      ts, slack(T,4|T)                                        (CLF slack)
      tm, cbf_mult(T,K)   tj, joint_mult(T,K)                 (multipliers, opt.)
      tf, freq(T,)                                            (QP loop rate, opt.)
    """
    cfg = cfg or MetricConfig()
    g = phase.get

    left = _arm_tracking(np.asarray(g("tp_l", [])), g("ep_l", np.empty((0, 3))),
                         g("eo_l", np.empty((0, 3))), traj_done_t, cfg)
    right = _arm_tracking(np.asarray(g("tp_r", [])), g("ep_r", np.empty((0, 3))),
                          g("eo_r", np.empty((0, 3))), traj_done_t, cfg)

    m: Dict[str, float] = {}
    for k, v in left.items():
        m[f"{k}_left"] = v
    for k, v in right.items():
        m[f"{k}_right"] = v

    # aggregate = worse of the two arms (error metrics) / AND of converged
    def worst(key):
        a, b = left.get(key, NAN), right.get(key, NAN)
        vals = [x for x in (a, b) if isinstance(x, (int, float)) and np.isfinite(x)]
        return float(np.max(vals)) if vals else NAN
    m["pos_rmse"] = worst("pos_rmse")
    m["ori_rmse"] = worst("ori_rmse")
    m["pos_max"] = worst("pos_max")
    m["ori_max"] = worst("ori_max")
    m["final_pos"] = worst("final_pos")
    m["final_ori"] = worst("final_ori")
    m["overshoot"] = worst("overshoot")
    # settle = the later of the two (both arms must settle); NaN if either didn't
    sL, sR = left["settle"], right["settle"]
    m["settle"] = float(max(sL, sR)) if (np.isfinite(sL) and np.isfinite(sR)) else NAN
    m["converged"] = bool(left["converged"] and right["converged"])

    # smoothness (commands): combine both arms
    rev = [r for r in (_reversals_per_s(g("u_l"), np.asarray(g("tu_l", [])) if g("tu_l") is not None else np.array([])),
                       _reversals_per_s(g("u_r"), np.asarray(g("tu_r", [])) if g("tu_r") is not None else np.array([])))
           if np.isfinite(r)]
    m["cmd_reversals_per_s"] = float(np.mean(rev)) if rev else NAN
    m["cmd_rate_rms"] = _combined_deriv_rms(g("u_l"), g("tu_l"), g("u_r"), g("tu_r"), order=1)
    m["cmd_jerk_rms"] = _combined_deriv_rms(g("u_l"), g("tu_l"), g("u_r"), g("tu_r"), order=2)

    # safety
    tc = np.asarray(g("tc", []))
    cbf = np.asarray(g("cbf", []))
    if cbf.size:
        m["cbf_min"] = float(np.nanmin(cbf))
        m["cbf_mean"] = float(np.nanmean(cbf))
        m["cbf_active_frac"] = float(np.mean(cbf < cfg.cbf_active_thresh))
    else:
        m["cbf_min"] = m["cbf_mean"] = m["cbf_active_frac"] = NAN

    # CLF slack
    ts = np.asarray(g("ts", []))
    slack = g("slack")
    if slack is not None and np.asarray(slack).size:
        sl = _as_norm(np.asarray(slack, float))
        m["slack_mean"] = float(np.nanmean(sl))
        m["slack_max"] = float(np.nanmax(sl))
        m["slack_reversals_per_s"] = _reversals_per_s(sl.reshape(-1, 1), ts) if ts.size == sl.size else NAN
    else:
        m["slack_mean"] = m["slack_max"] = m["slack_reversals_per_s"] = NAN

    # multipliers (optional)
    m["cbf_mult_reversals_per_s"], m["cbf_mult_max"] = _mult_stats(g("cbf_mult"), g("tm"))
    m["joint_mult_reversals_per_s"], m["joint_mult_max"] = _mult_stats(g("joint_mult"), g("tj"))

    # stall / sliding / progress -- measured against the FINAL GOAL (fixed), NOT
    # the moving reference. The tracking error vs the moving reference starts at
    # ~0 and only reflects lag, so it cannot express "did the EE get closer to
    # where it was ultimately sent". ``dgoal_*`` = ||pos - final_goal|| is supplied
    # by the recorder. progress_frac = fractional reduction of distance-to-goal;
    # stall_frac = fraction of time not approaching the goal while still far and a
    # barrier/slack is active (the local-minimum failure we want to tune out).
    sl_norm = _as_norm(np.asarray(slack, float)) if (slack is not None and np.asarray(slack).size) else None
    prog_list, stall_list = [], []
    for tk, dk in (("tp_l", "dgoal_l"), ("tp_r", "dgoal_r")):
        tt = np.asarray(g(tk, []))
        dg = g(dk)
        if dg is None:
            continue
        dg = np.asarray(dg, float)
        if dg.size < 2 or tt.size != dg.size:
            continue
        p, s = _progress_and_stall(tt, dg, cbf if cbf.size else None,
                                   tc if tc.size else None, sl_norm,
                                   ts if ts.size else None, cfg)
        if np.isfinite(p):
            prog_list.append(p)
        if np.isfinite(s):
            stall_list.append(s)
    # worst arm: min progress, max stall
    m["progress_frac"] = float(min(prog_list)) if prog_list else NAN
    m["stall_frac"] = float(max(stall_list)) if stall_list else NAN

    # QP health
    freq = np.asarray(g("freq", []))
    if freq.size:
        m["freq_qp_mean"] = float(np.nanmean(freq))
        m["freq_qp_min"] = float(np.nanmin(freq))
    else:
        m["freq_qp_mean"] = m["freq_qp_min"] = NAN

    return m


def _combined_deriv_rms(uL, tL, uR, tR, order: int) -> float:
    vals = []
    for u, t in ((uL, tL), (uR, tR)):
        if u is None or t is None:
            continue
        u = np.atleast_2d(np.asarray(u, float))
        t = np.asarray(t, float)
        if u.shape[0] != len(t):
            u = u.T
        if u.shape[0] != len(t) or u.shape[0] < order + 1:
            continue
        d = u
        tt = t
        for _ in range(order):
            d = _safe_diff(d, tt)
            tt = 0.5 * (tt[1:] + tt[:-1])
        vals.append(_rms(d.reshape(-1)))
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else NAN


def _mult_stats(mult, tmult):
    if mult is None or tmult is None:
        return NAN, NAN
    mult = np.atleast_2d(np.asarray(mult, float))
    t = np.asarray(tmult, float)
    if mult.shape[0] != len(t):
        mult = mult.T
    if mult.shape[0] != len(t) or mult.shape[0] < 3:
        return NAN, NAN
    T = t[-1] - t[0]
    if T <= 0:
        return NAN, NAN
    dm = _safe_diff(mult, t)
    sign = np.sign(dm)
    changes = np.sum(np.abs(np.diff(sign, axis=0)) > 1.5, axis=0)
    return float(np.mean(changes) / T), float(np.nanmax(np.abs(mult)))
