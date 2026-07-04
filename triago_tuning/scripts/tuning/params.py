"""
params.py -- the single source of truth for every tunable knob.

Each :class:`ParamSpec` records:
  * the exact ROS parameter name (must match the C++ ``declare_parameter`` call),
  * which package/node owns it (``"qp"`` -> ``qp_controller_node``,
    ``"cbf"`` -> ``cbf_constructor_node``),
  * its search domain (float/int/categorical/bool, bounds, log-scale),
  * its default (== the historical hardcoded value, so an untouched run is a
    no-op), and
  * an optional *condition* making it active only for some value of another
    parameter (e.g. the ``atan`` gains only matter when ``clf_gamma_type ==
    "atan"``).

The optimizer samples the *active subset* declared in the campaign YAML; this
registry provides the domain/metadata for whatever is sampled and the machinery
to (a) suggest a value with Optuna and (b) split a full parameter dict into the
per-package override dicts that get written to the per-run YAMLs.

Pure module: depends only on the standard library (+ optuna at suggest time).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Parameter specification
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ParamSpec:
    name: str                      # exact ROS parameter name
    package: str                   # "qp" or "cbf"
    kind: str                      # "float" | "int" | "cat" | "bool"
    default: Any
    low: Optional[float] = None    # for float/int
    high: Optional[float] = None
    log: bool = False              # sample in log-space (float/int)
    choices: Optional[Sequence[Any]] = None  # for cat/bool
    group: str = ""                # semantic group (for reports)
    doc: str = ""
    # Conditional activation: this param is only meaningful when
    # params[cond_param] == cond_value (or in cond_values).
    cond_param: Optional[str] = None
    cond_values: Tuple[Any, ...] = field(default_factory=tuple)

    def is_active(self, current: Dict[str, Any]) -> bool:
        """True if this param is relevant given already-decided params."""
        if self.cond_param is None:
            return True
        if self.cond_param not in current:
            return True  # condition not yet decided -> treat as active
        return current[self.cond_param] in self.cond_values

    def clamp(self, value: Any) -> Any:
        if self.kind in ("float", "int") and self.low is not None and self.high is not None:
            value = max(self.low, min(self.high, value))
            if self.kind == "int":
                value = int(round(value))
        return value

    def suggest(self, trial, current: Dict[str, Any]) -> Any:
        """Ask an Optuna ``trial`` for a value (respects log-scale/choices)."""
        n = self.name
        if self.kind == "cat":
            return trial.suggest_categorical(n, list(self.choices))
        if self.kind == "bool":
            return trial.suggest_categorical(n, [True, False])
        if self.kind == "int":
            return trial.suggest_int(n, int(self.low), int(self.high), log=self.log)
        # float
        return trial.suggest_float(n, float(self.low), float(self.high), log=self.log)


# ---------------------------------------------------------------------------
# The registry.  Defaults MUST equal the C++ defaults (no-op when untouched).
# ---------------------------------------------------------------------------
_QP = "qp"
_CBF = "cbf"

_SPECS: List[ParamSpec] = [
    # --- CLF shape / rate (tracking & convergence) ---------------------------
    ParamSpec("clf_gamma_type", _QP, "cat", "constant", choices=["constant", "atan"],
              group="clf", doc="Shape of the CLF rate term gamma(V)."),
    ParamSpec("eps_err", _QP, "float", 0.05, 0.02, 0.40, log=False, group="clf",
              doc="Per-component tanh error saturation [m,rad]; caps V and demanded speed."),

    # constant-mode rates
    ParamSpec("clf_k_gamma_pos", _QP, "float", 10.0, 1.0, 30.0, group="clf",
              cond_param="clf_gamma_type", cond_values=("constant",),
              doc="Constant-mode position convergence rate [1/s]."),
    ParamSpec("clf_k_gamma_rot", _QP, "float", 8.0, 1.0, 25.0, group="clf",
              cond_param="clf_gamma_type", cond_values=("constant",),
              doc="Constant-mode orientation convergence rate [1/s]."),

    # atan-mode gains
    ParamSpec("clf_k_gamma1_pos", _QP, "float", 10.0, 0.005, 30.0, log=True, group="clf",
              cond_param="clf_gamma_type", cond_values=("atan",),
              doc="atan-mode position outer gain (rate ceiling = k1*pi/2)."),
    ParamSpec("clf_k_gamma2_pos", _QP, "float", 1.0, 1.0, 3000.0, log=True, group="clf",
              cond_param="clf_gamma_type", cond_values=("atan",),
              doc="atan-mode position inner gain (near-origin slope = k1*k2)."),
    ParamSpec("clf_k_gamma1_rot", _QP, "float", 8.0, 0.004, 25.0, log=True, group="clf",
              cond_param="clf_gamma_type", cond_values=("atan",),
              doc="atan-mode orientation outer gain."),
    ParamSpec("clf_k_gamma2_rot", _QP, "float", 1.0, 1.0, 3000.0, log=True, group="clf",
              cond_param="clf_gamma_type", cond_values=("atan",),
              doc="atan-mode orientation inner gain (near-origin slope = k1*k2)."),

    # --- Cost weights (relative priorities) ---------------------------------
    ParamSpec("weight_slack_pos", _QP, "float", 10000.0, 1.0e3, 3.0e4, log=True, group="weights",
              doc="Penalty on position CLF relaxation (tracking stiffness)."),
    ParamSpec("weight_slack_rot", _QP, "float", 5000.0, 5.0e2, 2.0e4, log=True, group="weights",
              doc="Penalty on orientation CLF relaxation."),
    ParamSpec("weight_vel", _QP, "float", 5.0, 0.5, 20.0, log=True, group="weights",
              doc="Penalty on joint-velocity magnitude (damping/smoothness)."),
    ParamSpec("weight_posture", _QP, "float", 1.0, 0.0, 5.0, group="weights",
              doc="Pull toward null-space posture / manipulability reference."),
    ParamSpec("weight_damping", _QP, "float", 1.0, 0.1, 5.0, log=True, group="weights",
              doc="Penalty on command change ||u-u_prev|| (temporal smoothness)."),

    # --- Null-space / secondary task ----------------------------------------
    ParamSpec("k_manip", _QP, "float", 10.0, 0.0, 30.0, group="nullspace",
              doc="Manipulability-gradient posture gain (singularity avoidance)."),
    ParamSpec("nullspace_damping", _QP, "float", 0.01, 1.0e-3, 0.1, log=True, group="nullspace",
              doc="Damped-pinv factor of the null-space projector."),

    # --- Controller-side safety ---------------------------------------------
    ParamSpec("alpha_joints", _QP, "float", 0.5, 0.2, 2.0, group="safety_qp",
              doc="Joint-limit CBF class-K gain."),

    # --- CBF safety layer (triago_cbf_constructor) --------------------------
    ParamSpec("cbf_alpha", _CBF, "float", 0.5, 0.3, 3.0, group="safety_cbf",
              doc="Collision CBF class-K gain (higher = less conservative / slides)."),
    ParamSpec("cbf_safety_margin", _CBF, "float", 0.03, 0.01, 0.08, group="safety_cbf",
              doc="Hard standoff distance from contact [m]."),
    ParamSpec("cbf_detection_horizon", _CBF, "float", 0.20, 0.10, 0.40, group="safety_cbf",
              doc="Distance at which a pair starts constraining [m]."),
    ParamSpec("cbf_k_brake", _CBF, "float", 0.5, 0.2, 1.0, group="safety_cbf",
              doc="Predictive braking lookahead [s]."),
    ParamSpec("cbf_grad_min_norm", _CBF, "float", 1.0e-4, 1.0e-5, 1.0e-2, log=True, group="safety_cbf",
              doc="Minimum controllable barrier-gradient norm to keep a constraint."),
]

REGISTRY: Dict[str, ParamSpec] = {s.name: s for s in _SPECS}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get(name: str) -> ParamSpec:
    if name not in REGISTRY:
        raise KeyError(
            f"Unknown tunable parameter '{name}'. Known: {sorted(REGISTRY)}")
    return REGISTRY[name]


def defaults(names: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    names = list(REGISTRY) if names is None else names
    return {n: get(n).default for n in names}


def fill_defaults(params: Dict[str, Any]) -> Dict[str, Any]:
    """Return a full param dict: given values + registry defaults for the rest."""
    out = defaults()
    out.update({k: v for k, v in params.items() if k in REGISTRY})
    return out


def suggest(trial, active: Sequence[str]) -> Dict[str, Any]:
    """
    Ask Optuna for values of the *active* params, honouring conditionals so we
    never sample a parameter that has no effect in the current configuration.
    Order matters: parents (e.g. ``clf_gamma_type``) are decided before their
    conditional children.
    """
    ordered = _order_by_condition(active)
    chosen: Dict[str, Any] = {}
    for name in ordered:
        spec = get(name)
        if spec.is_active(chosen):
            chosen[name] = spec.suggest(trial, chosen)
    return chosen


def _order_by_condition(active: Sequence[str]) -> List[str]:
    active = list(dict.fromkeys(active))  # de-dup, keep order
    active_set = set(active)
    parents = [n for n in active if get(n).cond_param is None
               or get(n).cond_param not in active_set]
    children = [n for n in active if n not in parents]
    # Ensure any parent referenced by a child comes first.
    parent_names = {get(n).cond_param for n in children if get(n).cond_param}
    head = [n for n in active if n in parent_names]
    rest_parents = [n for n in parents if n not in parent_names]
    return head + rest_parents + [c for c in children if c not in head]


def split_overrides(params: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """
    Split a (partial or full) param dict into per-package override dicts:
    ``{"qp": {...}, "cbf": {...}}``.  Inactive conditional params are dropped so
    we do not write, e.g., atan gains when in constant mode.
    """
    qp: Dict[str, Any] = {}
    cbf: Dict[str, Any] = {}
    for name, value in params.items():
        if name not in REGISTRY:
            continue
        spec = get(name)
        if not spec.is_active(params):
            continue
        (qp if spec.package == _QP else cbf)[name] = _coerce(spec, value)
    return {"qp": qp, "cbf": cbf}


def _coerce(spec: ParamSpec, value: Any) -> Any:
    if spec.kind == "float":
        return float(value)
    if spec.kind == "int":
        return int(round(value))
    if spec.kind == "bool":
        return bool(value)
    return value


def groups(active: Optional[Sequence[str]] = None) -> Dict[str, List[str]]:
    names = list(REGISTRY) if active is None else list(active)
    out: Dict[str, List[str]] = {}
    for n in names:
        out.setdefault(get(n).group, []).append(n)
    return out
