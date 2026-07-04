"""
optimizer.py -- coupled, multi-objective parameter search with resume.

Replaces the old one-at-a-time (OAT) sweeps with a proper sampler that varies
**all active parameters jointly**, so interactions between (e.g.) the CLF rate,
the slack weights and the CBF gains are actually captured.

Two modes:

* ``single`` (default): TPE (Bayesian) minimisation of the scalar composite
  objective (``1 - score`` for safe runs, a penalty for unsafe/failed ones).
  Robust, gives a single "golden" configuration and a clean ranking.
* ``multi``: NSGA-II minimisation of a low-dimensional loss vector
  (tracking / smoothness / safety+progress) with safety as a hard constraint,
  producing a Pareto front to inspect trade-offs.

State lives in an Optuna **SQLite study**, so an 8h+ campaign can be killed and
resumed (``load_if_exists=True``) without losing a single evaluation. Every trial
stores its params, the aggregated metrics, the safe flag and the score as
``user_attrs`` so the report can be rebuilt entirely from the DB.

The class exposes a plain **ask()/tell()** loop; the actual (slow) simulation is
done by the caller (``run_tuning`` via ``sim_runner``), keeping this module free
of any ROS dependency.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

import optuna

from . import params as P
from . import scoring as S

optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass
class AskResult:
    trial: optuna.Trial
    params: Dict[str, Any]        # full param dict (active + registry defaults)
    active: Dict[str, Any]        # only the sampled active params
    feasible: bool
    reason: str


class Optimizer:
    def __init__(self,
                 active_params: Sequence[str],
                 scoring_cfg: Optional[S.ScoringConfig] = None,
                 mode: str = "single",
                 storage_path: str = "sqlite:///tuning_study.db",
                 study_name: str = "triago_qp",
                 sampler_seed: int = 0):
        self.active = list(active_params)
        self.cfg = scoring_cfg or S.default_scoring_config()
        self.mode = mode
        self.study_name = study_name

        storage = storage_path
        if storage and not storage.startswith(("sqlite://", "postgresql://", "mysql://")):
            storage = f"sqlite:///{storage}"

        if mode == "multi":
            sampler = optuna.samplers.NSGAIISampler(
                seed=sampler_seed, constraints_func=self._constraints_func)
            self.study = optuna.create_study(
                directions=["minimize"] * len(self.cfg.mo_groups),
                sampler=sampler, storage=storage,
                study_name=study_name, load_if_exists=True)
        else:
            sampler = optuna.samplers.TPESampler(
                seed=sampler_seed, multivariate=True, group=True,
                n_startup_trials=16, constant_liar=True)
            self.study = optuna.create_study(
                direction="minimize", sampler=sampler, storage=storage,
                study_name=study_name, load_if_exists=True)

    # -- constraints for NSGA-II (<=0 feasible) --------------------------------
    @staticmethod
    def _constraints_func(trial: optuna.trial.FrozenTrial) -> Sequence[float]:
        c = trial.user_attrs.get("constraint", [0.0])
        return c

    # -- seed the study with a specific configuration --------------------------
    def enqueue(self, param_values: Dict[str, Any]) -> None:
        """Force the study to evaluate a specific configuration next (e.g. the
        current C++ defaults, or a previous best)."""
        active_vals = {k: v for k, v in param_values.items() if k in self.active}
        # Optuna requires enqueued params to match what will be suggested; only
        # enqueue active, condition-consistent values.
        active_vals = self._condition_consistent(active_vals)
        if active_vals:
            self.study.enqueue_trial(active_vals, skip_if_exists=True)

    def _condition_consistent(self, vals: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(vals)
        for name in list(out):
            spec = P.get(name)
            if not spec.is_active(out):
                out.pop(name, None)
        return out

    # -- ask -------------------------------------------------------------------
    def ask(self) -> AskResult:
        trial = self.study.ask()
        active = P.suggest(trial, self.active)
        full = P.fill_defaults(active)
        feasible, reason = S.check_feasibility(full, self.cfg)
        return AskResult(trial=trial, params=full, active=active,
                         feasible=feasible, reason=reason)

    # -- tell ------------------------------------------------------------------
    def tell(self, ask: AskResult, run: Dict[str, Any]) -> Dict[str, Any]:
        """Record an (aggregated) evaluation and complete the trial.

        ``run`` is the aggregated run dict (see scoring.aggregate_runs) or a
        stub with ``status != 'ok'`` for infeasible/failed evaluations.
        """
        cfg = self.cfg
        safe = S.is_safe(run, cfg)
        score, breakdown = S.composite_score(run, cfg)
        vec = S.objective_vector(run, cfg)

        t = ask.trial
        t.set_user_attr("params", json.dumps(ask.params))
        t.set_user_attr("active", json.dumps(ask.active))
        t.set_user_attr("safe", bool(safe))
        t.set_user_attr("score", float(score))
        t.set_user_attr("feasible", bool(ask.feasible))
        t.set_user_attr("reason", ask.reason)
        t.set_user_attr("status", run.get("status", "ok"))
        t.set_user_attr("metrics", json.dumps(_json_safe(run)))
        # safety constraint value for NSGA-II (<=0 == safe)
        breach = cfg.safety_min - S.get_metric(run, cfg.safety_key)
        t.set_user_attr("constraint", [float(breach) if breach == breach else 1.0])

        if self.mode == "multi":
            # unsafe -> push the vector out so it is dominated
            if not safe:
                vec = [v + cfg.unsafe_penalty for v in vec]
            self.study.tell(t, vec)
            result_obj: Any = vec
        else:
            obj = S.optimiser_objective(run, cfg)
            self.study.tell(t, obj)
            result_obj = obj
        return {"safe": safe, "score": score, "objective": result_obj,
                "breakdown": breakdown}

    # -- results ---------------------------------------------------------------
    def completed_trials(self) -> List[optuna.trial.FrozenTrial]:
        return [t for t in self.study.get_trials(deepcopy=False)
                if t.state == optuna.trial.TrialState.COMPLETE]

    def best_safe(self) -> Optional[Dict[str, Any]]:
        best = None
        best_score = -1.0
        for t in self.completed_trials():
            if t.user_attrs.get("safe") and t.user_attrs.get("score", -1) > best_score:
                best_score = t.user_attrs["score"]
                best = t
        if best is None:
            return None
        return {
            "number": best.number,
            "score": best_score,
            "params": json.loads(best.user_attrs["params"]),
            "metrics": json.loads(best.user_attrs["metrics"]),
        }

    def n_done(self) -> int:
        return len(self.completed_trials())


def _json_safe(obj: Any) -> Any:
    """Recursively make a metrics dict JSON-serialisable (NaN -> None)."""
    import math
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (int, str, bool)) or obj is None:
        return obj
    try:
        f = float(obj)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return str(obj)
