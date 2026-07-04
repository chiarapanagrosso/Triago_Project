"""
scoring.py -- normalise metrics, gate on safety, and score a run.

Design principles (addressing the weaknesses of the old OAT framework):

1. **Safety is a hard gate, never traded for performance.** A run is *safe* only
   if it finished cleanly AND the collision barrier stayed above ``safety_min``
   in the collide phase *for every repeated seed*. Unsafe runs are excluded from
   ranking and get a large optimiser penalty.

2. **A-priori feasibility filter.** Configurations whose *effective near-origin
   CLF rate* is too low can never track well (this is exactly the regime the old
   "best" params fell into). We can reject them before spending simulation time.

3. **Stable, absolute normalisation.** Each metric is mapped to a ``goodness`` in
   [0,1] between fixed *good*/*bad* anchors (not min/max within a noisy sweep),
   so scores are comparable across the whole campaign and across iterations.

4. **Robust aggregation over repeats.** Contact simulation is nondeterministic;
   each configuration is evaluated over several seeds. Central metrics use the
   **median**; safety uses the **worst case** across seeds.

Both a scalar composite score (default optimiser objective) and a low-dimensional
multi-objective vector (for Pareto exploration) are provided.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# metric specification / normalisation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MetricSpec:
    key: str            # e.g. "free.pos_rmse"
    direction: str      # "min" or "max"
    weight: float
    good: float         # value mapping to goodness = 1
    bad: float          # value mapping to goodness = 0
    group: str = ""     # "tracking" | "smoothness" | "safety" | "progress"

    def goodness(self, value: float) -> float:
        """Map a raw metric to goodness in [0, 1] (1 == `good`, 0 == `bad`)."""
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            return float("nan")
        if self.good == self.bad:
            return 1.0
        # linear position of value along the bad->good axis, then clamp
        frac = (value - self.bad) / (self.good - self.bad)
        return float(min(1.0, max(0.0, frac)))


@dataclass
class ScoringConfig:
    metrics: List[MetricSpec]
    safety_key: str = "collide.cbf_min"
    safety_min: float = 0.0
    # feasibility pre-filter on the effective near-origin CLF convergence rate
    r0_min_pos: float = 2.0
    r0_min_rot: float = 1.5
    # objective grouping for the multi-objective vector
    mo_groups: Tuple[str, ...] = ("tracking", "smoothness", "safety_progress")
    unsafe_penalty: float = 10.0   # added to minimised objective when unsafe/failed


# ---------------------------------------------------------------------------
# defaults (anchors chosen from domain knowledge + historical ranges)
# ---------------------------------------------------------------------------
def default_metric_specs() -> List[MetricSpec]:
    return [
        # free-space tracking & convergence
        MetricSpec("free.pos_rmse", "min", 1.5, good=0.01, bad=0.20, group="tracking"),
        MetricSpec("free.ori_rmse", "min", 1.0, good=0.02, bad=0.40, group="tracking"),
        MetricSpec("free.final_pos", "min", 1.0, good=0.005, bad=0.05, group="tracking"),
        MetricSpec("free.final_ori", "min", 0.5, good=0.01, bad=0.10, group="tracking"),
        MetricSpec("free.settle", "min", 1.0, good=3.0, bad=20.0, group="tracking"),
        MetricSpec("free.overshoot", "min", 0.5, good=0.01, bad=0.15, group="tracking"),
        # free-space smoothness
        MetricSpec("free.cmd_reversals_per_s", "min", 0.75, good=2.0, bad=30.0, group="smoothness"),
        MetricSpec("free.cmd_rate_rms", "min", 0.25, good=0.3, bad=3.0, group="smoothness"),
        # collide safety margin adequacy (rewarded modestly; hard gate is separate)
        MetricSpec("collide.cbf_min", "max", 1.0, good=0.03, bad=0.0, group="safety_progress"),
        # collide sliding / anti-stall (safe but not over-conservative)
        MetricSpec("collide.stall_frac", "min", 1.0, good=0.0, bad=0.30, group="safety_progress"),
        # In the collide scenario the swapped goal is blocked by the other arm, so
        # even an ideal "sliding" controller cannot reach it -- reward getting a
        # meaningful fraction of the way there (vs. a pure staller at ~0).
        MetricSpec("collide.progress_frac", "max", 1.0, good=0.5, bad=0.05, group="safety_progress"),
        # collide smoothness
        MetricSpec("collide.cmd_reversals_per_s", "min", 0.75, good=5.0, bad=40.0, group="smoothness"),
        MetricSpec("collide.cbf_mult_reversals_per_s", "min", 0.5, good=1.0, bad=10.0, group="smoothness"),
        MetricSpec("collide.slack_max", "min", 0.5, good=0.01, bad=0.06, group="safety_progress"),
    ]


def default_scoring_config() -> ScoringConfig:
    return ScoringConfig(metrics=default_metric_specs())


def scoring_config_from_dict(d: Optional[dict]) -> ScoringConfig:
    if not d:
        return default_scoring_config()
    specs = []
    for m in d.get("metrics", []):
        specs.append(MetricSpec(
            key=m["key"], direction=m.get("dir", m.get("direction", "min")),
            weight=float(m.get("weight", 1.0)),
            good=float(m["good"]), bad=float(m["bad"]),
            group=m.get("group", "")))
    if not specs:
        specs = default_metric_specs()
    return ScoringConfig(
        metrics=specs,
        safety_key=d.get("safety_key", "collide.cbf_min"),
        safety_min=float(d.get("safety_min", 0.0)),
        r0_min_pos=float(d.get("r0_min_pos", 2.0)),
        r0_min_rot=float(d.get("r0_min_rot", 1.5)),
        unsafe_penalty=float(d.get("unsafe_penalty", 10.0)),
    )


# ---------------------------------------------------------------------------
# nested lookup
# ---------------------------------------------------------------------------
def get_metric(run: Dict[str, Any], key: str) -> float:
    node: Any = run
    for part in key.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return float("nan")
    try:
        return float(node)
    except (TypeError, ValueError):
        return float("nan")


# ---------------------------------------------------------------------------
# feasibility (a-priori, from params only)
# ---------------------------------------------------------------------------
def effective_clf_rates(params: Dict[str, Any]) -> Tuple[float, float]:
    """Near-origin convergence rate (1/s) for position and orientation."""
    gtype = params.get("clf_gamma_type", "constant")
    if gtype == "atan":
        rp = float(params.get("clf_k_gamma1_pos", 0.0)) * float(params.get("clf_k_gamma2_pos", 0.0))
        rr = float(params.get("clf_k_gamma1_rot", 0.0)) * float(params.get("clf_k_gamma2_rot", 0.0))
    else:
        rp = float(params.get("clf_k_gamma_pos", 0.0))
        rr = float(params.get("clf_k_gamma_rot", 0.0))
    return rp, rr


def check_feasibility(params: Dict[str, Any], cfg: ScoringConfig) -> Tuple[bool, str]:
    rp, rr = effective_clf_rates(params)
    if rp < cfg.r0_min_pos or rr < cfg.r0_min_rot:
        return False, f"rate_too_low (pos={rp:.2f}<{cfg.r0_min_pos}, rot={rr:.2f}<{cfg.r0_min_rot})"
    return True, ""


# ---------------------------------------------------------------------------
# safety gate
# ---------------------------------------------------------------------------
def is_safe(run: Dict[str, Any], cfg: ScoringConfig) -> bool:
    if run.get("status", "ok") not in ("ok", "OK", "done"):
        return False
    val = get_metric(run, cfg.safety_key)
    if not math.isfinite(val):
        return False
    return val > cfg.safety_min


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------
def composite_score(run: Dict[str, Any], cfg: ScoringConfig) -> Tuple[float, Dict[str, float]]:
    """Weighted mean goodness over available metrics -> [0,1]. NaN metrics skipped."""
    num = 0.0
    den = 0.0
    breakdown: Dict[str, float] = {}
    for spec in cfg.metrics:
        v = get_metric(run, spec.key)
        g = spec.goodness(v)
        breakdown[spec.key] = g
        if math.isfinite(g):
            num += spec.weight * g
            den += spec.weight
    score = (num / den) if den > 0 else 0.0
    return score, breakdown


def objective_vector(run: Dict[str, Any], cfg: ScoringConfig) -> List[float]:
    """Low-dim losses (to MINIMISE), one per mo_group: mean (1-goodness)."""
    out = []
    for grp in cfg.mo_groups:
        specs = [s for s in cfg.metrics if _grp_of(s, grp)]
        losses = []
        for s in specs:
            g = s.goodness(get_metric(run, s.key))
            if math.isfinite(g):
                losses.append(s.weight * (1.0 - g))
        wsum = sum(s.weight for s in specs
                   if math.isfinite(s.goodness(get_metric(run, s.key))))
        out.append(float(sum(losses) / wsum) if wsum > 0 else 1.0)
    return out


def _grp_of(spec: MetricSpec, grp: str) -> bool:
    if grp == "safety_progress":
        return spec.group == "safety_progress"
    return spec.group == grp


def optimiser_objective(run: Dict[str, Any], cfg: ScoringConfig) -> float:
    """
    Scalar to MINIMISE for single-objective optimisation:
      safe  -> (1 - composite_score)              in [0,1]
      unsafe/failed -> 1 + unsafe_penalty*(breach depth normalised)
    """
    if not is_safe(run, cfg):
        breach = cfg.safety_min - get_metric(run, cfg.safety_key)
        breach = breach if math.isfinite(breach) else 1.0
        return 1.0 + cfg.unsafe_penalty * float(np.clip(breach / 0.1, 0.1, 1.0))
    score, _ = composite_score(run, cfg)
    return 1.0 - score


# ---------------------------------------------------------------------------
# aggregation over repeats (seeds)
# ---------------------------------------------------------------------------
def aggregate_runs(runs: Sequence[Dict[str, Any]], cfg: ScoringConfig) -> Dict[str, Any]:
    """
    Combine repeated evaluations of the SAME configuration:
      * per-phase numeric metrics -> median across repeats,
      * the safety metric -> WORST (min) across repeats,
      * status -> "ok" only if all repeats ok,
      * adds n_repeats, <metric>_std for the key metrics, and safety worst-case.
    """
    runs = [r for r in runs if r]
    if not runs:
        return {"status": "empty"}
    phases = set()
    for r in runs:
        for k, v in r.items():
            if isinstance(v, dict):
                phases.add(k)
    agg: Dict[str, Any] = {"status": "ok" if all(r.get("status", "ok") in ("ok", "OK", "done") for r in runs) else "failed",
                           "n_repeats": len(runs)}
    for ph in phases:
        keys = set()
        for r in runs:
            keys.update(r.get(ph, {}).keys())
        pd: Dict[str, Any] = {}
        for key in keys:
            vals = [float(r.get(ph, {}).get(key, float("nan"))) for r in runs
                    if _is_num(r.get(ph, {}).get(key))]
            vals = [v for v in vals if math.isfinite(v)]
            if not vals:
                pd[key] = float("nan")
                continue
            pd[key] = float(np.median(vals))
            pd[key + "_std"] = float(np.std(vals))
        agg[ph] = pd
    # worst-case safety across repeats
    safe_vals = [get_metric(r, cfg.safety_key) for r in runs]
    safe_vals = [v for v in safe_vals if math.isfinite(v)]
    if safe_vals:
        ph, mk = cfg.safety_key.split(".", 1)
        agg.setdefault(ph, {})[mk + "_worst"] = float(min(safe_vals))
        agg[ph][mk] = float(min(safe_vals))  # gate on worst case
    return agg


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)
