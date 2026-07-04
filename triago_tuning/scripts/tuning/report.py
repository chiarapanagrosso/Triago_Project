"""
report.py -- turn a finished (or in-progress) study into a documented report.

Consumes an Optuna study produced by :mod:`optimizer` and writes, into
``<out_dir>/report``:

* ``results.csv``            one row per trial: params + key metrics + safe + score
* ``top_runs.png``           ranked composite score of the best *safe* configs
* ``score_vs_safety.png``    composite score vs. worst-case collide barrier margin
* ``pareto.png``             (multi-objective) Pareto front of the loss vector
* ``importance.png``         parameter importance (Optuna fANOVA / correlation)
* ``effect_<param>.png``     each param vs. key metrics, safe/unsafe coloured
* ``report.md``              human-readable summary + ranked table + glossary
* ``GOLDEN_PARAMS.yaml``     the winning safe configuration, split into a ready
                             ``qp_controller_node`` + ``cbf_constructor_node``
                             ROS 2 parameter file, with provenance.

Depends on numpy + matplotlib (+ optuna, pyyaml). No ROS.
"""

from __future__ import annotations

import csv
import json
import math
import os
from typing import Any, Dict, List, Optional

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import optuna  # noqa: E402

from . import params as P  # noqa: E402
from . import scoring as S  # noqa: E402

# metrics surfaced in the CSV / effect plots
KEY_METRICS = [
    "free.pos_rmse", "free.ori_rmse", "free.settle", "free.final_pos",
    "free.overshoot", "free.cmd_reversals_per_s", "free.cmd_jerk_rms",
    "collide.cbf_min", "collide.stall_frac", "collide.progress_frac",
    "collide.cmd_reversals_per_s", "collide.cbf_mult_reversals_per_s",
    "collide.slack_max",
]


# ---------------------------------------------------------------------------
# extraction
# ---------------------------------------------------------------------------
def _trial_rows(study: optuna.Study) -> List[Dict[str, Any]]:
    rows = []
    for t in study.get_trials(deepcopy=False):
        if t.state != optuna.trial.TrialState.COMPLETE:
            continue
        ua = t.user_attrs
        if "params" not in ua:
            continue
        params = json.loads(ua["params"])
        metrics = json.loads(ua.get("metrics", "{}"))
        row = {
            "number": t.number,
            "safe": bool(ua.get("safe", False)),
            "feasible": bool(ua.get("feasible", True)),
            "status": ua.get("status", "ok"),
            "score": float(ua.get("score", float("nan"))),
            "reason": ua.get("reason", ""),
            "params": params,
            "metrics": metrics,
        }
        for mk in KEY_METRICS:
            row[mk] = S.get_metric(metrics, mk)
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# main entry
# ---------------------------------------------------------------------------
def build_report(study: optuna.Study, cfg: S.ScoringConfig, out_dir: str,
                 active_params: Optional[List[str]] = None,
                 mode: str = "single") -> Dict[str, Any]:
    rep_dir = os.path.join(out_dir, "report")
    os.makedirs(rep_dir, exist_ok=True)
    rows = _trial_rows(study)
    if active_params is None:
        active_params = _infer_active(rows)

    _write_csv(rows, active_params, os.path.join(rep_dir, "results.csv"))
    _plot_top_runs(rows, os.path.join(rep_dir, "top_runs.png"))
    _plot_score_vs_safety(rows, cfg, os.path.join(rep_dir, "score_vs_safety.png"))
    _plot_effects(rows, active_params, rep_dir)
    _plot_importance(study, rep_dir, mode)
    if mode == "multi":
        _plot_pareto(study, cfg, os.path.join(rep_dir, "pareto.png"))

    best = _best_safe(rows)
    golden_path = os.path.join(rep_dir, "GOLDEN_PARAMS.yaml")
    if best is not None:
        write_golden_params(best, cfg, golden_path)
    _write_markdown(rows, best, cfg, active_params, mode, os.path.join(rep_dir, "report.md"))
    return {"report_dir": rep_dir, "n_trials": len(rows),
            "n_safe": sum(1 for r in rows if r["safe"]),
            "best": best, "golden_params": golden_path if best else None}


def _infer_active(rows) -> List[str]:
    seen = []
    for r in rows:
        for k in r["params"]:
            if k in P.REGISTRY and k not in seen:
                seen.append(k)
    # keep only those that actually vary
    varying = []
    for k in seen:
        vals = {json.dumps(r["params"].get(k)) for r in rows}
        if len(vals) > 1:
            varying.append(k)
    return varying or seen


def _best_safe(rows) -> Optional[Dict[str, Any]]:
    safe = [r for r in rows if r["safe"] and math.isfinite(r["score"])]
    if not safe:
        return None
    return max(safe, key=lambda r: r["score"])


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------
def _write_csv(rows, active_params, path):
    param_cols = active_params
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        header = (["number", "safe", "feasible", "status", "score"]
                  + [f"param.{p}" for p in param_cols] + KEY_METRICS + ["reason"])
        w.writerow(header)
        for r in sorted(rows, key=lambda x: (-x["safe"], -_nan_to_neg(x["score"]))):
            line = [r["number"], int(r["safe"]), int(r["feasible"]), r["status"],
                    _fmt(r["score"])]
            line += [_fmt(r["params"].get(p)) for p in param_cols]
            line += [_fmt(r.get(mk)) for mk in KEY_METRICS]
            line += [r["reason"]]
            w.writerow(line)


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------
def _plot_top_runs(rows, path, top=15):
    safe = [r for r in rows if r["safe"] and math.isfinite(r["score"])]
    safe.sort(key=lambda r: -r["score"])
    safe = safe[:top]
    if not safe:
        _placeholder(path, "No safe runs yet")
        return
    labels = [f"#{r['number']}" for r in safe]
    scores = [r["score"] for r in safe]
    plt.figure(figsize=(10, 4.5))
    plt.bar(range(len(scores)), scores, color="tab:green")
    plt.xticks(range(len(scores)), labels, rotation=45, ha="right", fontsize=8)
    plt.ylabel("composite score (higher = better)")
    plt.title("Top safe configurations")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def _plot_score_vs_safety(rows, cfg, path):
    if not rows:
        _placeholder(path, "No trials yet")
        return
    xs = [r.get("collide.cbf_min") for r in rows]
    ys = [r["score"] for r in rows]
    safe = [r["safe"] for r in rows]
    plt.figure(figsize=(7, 5))
    for s, c, lbl in [(True, "tab:green", "safe"), (False, "tab:red", "unsafe/failed")]:
        xi = [x for x, r in zip(xs, rows) if r["safe"] == s and x is not None and math.isfinite(x)]
        yi = [y for y, r in zip(ys, rows) if r["safe"] == s and math.isfinite(y)]
        # align lengths
        pts = [(x, r["score"]) for x, r in zip(xs, rows)
               if r["safe"] == s and x is not None and math.isfinite(x) and math.isfinite(r["score"])]
        if pts:
            px, py = zip(*pts)
            plt.scatter(px, py, c=c, label=lbl, alpha=0.7, edgecolors="none")
    plt.axvline(cfg.safety_min, color="k", ls="--", lw=1, label=f"safety_min={cfg.safety_min}")
    plt.xlabel("collide barrier margin  cbf_min [m]  (worst case over seeds)")
    plt.ylabel("composite score")
    plt.title("Score vs. safety margin")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def _plot_effects(rows, active_params, rep_dir):
    metrics_to_show = ["free.pos_rmse", "collide.cbf_min", "collide.stall_frac"]
    for p in active_params:
        spec = P.REGISTRY.get(p)
        if spec is None or spec.kind in ("cat", "bool"):
            continue
        pts = [(r["params"].get(p), r) for r in rows if r["params"].get(p) is not None]
        if len(pts) < 3:
            continue
        fig, axes = plt.subplots(1, len(metrics_to_show), figsize=(4.2 * len(metrics_to_show), 3.6))
        if len(metrics_to_show) == 1:
            axes = [axes]
        for ax, mk in zip(axes, metrics_to_show):
            for s, c in [(True, "tab:green"), (False, "tab:red")]:
                xy = [(x, r.get(mk)) for x, r in pts
                      if r["safe"] == s and r.get(mk) is not None and math.isfinite(r.get(mk))]
                if xy:
                    xx, yy = zip(*xy)
                    ax.scatter(xx, yy, c=c, alpha=0.6, s=18, edgecolors="none")
            if spec.log:
                ax.set_xscale("log")
            ax.set_xlabel(p)
            ax.set_ylabel(mk)
            ax.grid(alpha=0.3)
        fig.suptitle(f"Effect of {p}  (green=safe, red=unsafe)")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(os.path.join(rep_dir, f"effect_{p}.png"), dpi=110)
        plt.close(fig)


def _plot_importance(study, rep_dir, mode):
    try:
        if mode == "multi":
            return  # per-objective importance is noisy; skip for clarity
        imp = optuna.importance.get_param_importances(study)
        if not imp:
            return
        names = list(imp.keys())[::-1]
        vals = [imp[n] for n in names]
        plt.figure(figsize=(8, max(3, 0.35 * len(names))))
        plt.barh(range(len(names)), vals, color="tab:blue")
        plt.yticks(range(len(names)), names, fontsize=8)
        plt.xlabel("importance (share of objective variance)")
        plt.title("Parameter importance (composite objective)")
        plt.tight_layout()
        plt.savefig(os.path.join(rep_dir, "importance.png"), dpi=120)
        plt.close()
    except Exception as e:  # importance can fail with too few trials
        _placeholder(os.path.join(rep_dir, "importance.png"),
                     f"importance unavailable\n({e})")


def _plot_pareto(study, cfg, path):
    try:
        best = study.best_trials
        groups = cfg.mo_groups
        # 2D projection: tracking vs safety_progress
        i, j = 0, min(2, len(groups) - 1)
        allv = [(t.values[i], t.values[j]) for t in study.get_trials(deepcopy=False)
                if t.state == optuna.trial.TrialState.COMPLETE and t.values]
        pv = [(t.values[i], t.values[j]) for t in best if t.values]
        plt.figure(figsize=(6.5, 5))
        if allv:
            ax, ay = zip(*allv)
            plt.scatter(ax, ay, c="lightgray", s=14, label="all")
        if pv:
            px, py = zip(*pv)
            plt.scatter(px, py, c="tab:green", s=30, label="Pareto front")
        plt.xlabel(f"loss[{groups[i]}]")
        plt.ylabel(f"loss[{groups[j]}]")
        plt.title("Pareto front (lower-left is better)")
        plt.legend(fontsize=8)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(path, dpi=120)
        plt.close()
    except Exception as e:
        _placeholder(path, f"pareto unavailable\n({e})")


def _placeholder(path, text):
    plt.figure(figsize=(6, 3))
    plt.text(0.5, 0.5, text, ha="center", va="center")
    plt.axis("off")
    plt.savefig(path, dpi=100)
    plt.close()


# ---------------------------------------------------------------------------
# golden params
# ---------------------------------------------------------------------------
def write_golden_params(best: Dict[str, Any], cfg: S.ScoringConfig, path: str):
    import yaml
    ov = P.split_overrides(best["params"])
    metrics = best["metrics"]
    header = (
        "# ============================================================\n"
        "# GOLDEN_PARAMS -- best safe configuration from the tuning campaign\n"
        f"# composite score : {best['score']:.4f}\n"
        f"# trial number    : {best['number']}\n"
        f"# free.pos_rmse   : {S.get_metric(metrics, 'free.pos_rmse'):.4f} m\n"
        f"# free.settle     : {S.get_metric(metrics, 'free.settle'):.2f} s\n"
        f"# collide.cbf_min : {S.get_metric(metrics, 'collide.cbf_min'):.4f} m (worst case, > {cfg.safety_min})\n"
        f"# collide.stall   : {S.get_metric(metrics, 'collide.stall_frac'):.3f}\n"
        "# Load the qp block into qp_controller_node and the cbf block into\n"
        "# cbf_constructor_node (see triago_tuning/README.md).\n"
        "# ============================================================\n"
    )
    doc = {
        "qp_controller_node": {"ros__parameters": ov["qp"]},
        "cbf_constructor_node": {"ros__parameters": ov["cbf"]},
    }
    with open(path, "w") as f:
        f.write(header)
        yaml.safe_dump(doc, f, default_flow_style=False, sort_keys=True)


# ---------------------------------------------------------------------------
# markdown
# ---------------------------------------------------------------------------
def _write_markdown(rows, best, cfg, active_params, mode, path):
    n = len(rows)
    n_safe = sum(1 for r in rows if r["safe"])
    n_infeas = sum(1 for r in rows if not r["feasible"])
    lines = []
    lines.append("# QP Controller Tuning Report\n")
    lines.append(f"- Total completed trials: **{n}**")
    lines.append(f"- Safe trials (barrier kept > {cfg.safety_min} in collide, all seeds): **{n_safe}**")
    lines.append(f"- Infeasible (rejected a-priori, e.g. CLF rate too low): **{n_infeas}**")
    lines.append(f"- Optimiser mode: **{mode}**")
    lines.append("\n> Safety is a hard gate: unsafe runs are excluded from the ranking.\n")
    lines.append("![top runs](top_runs.png)\n")
    lines.append("![score vs safety](score_vs_safety.png)\n")
    if os.path.exists(os.path.join(os.path.dirname(path), "importance.png")):
        lines.append("![importance](importance.png)\n")
    if mode == "multi":
        lines.append("![pareto](pareto.png)\n")

    lines.append("## Best safe configurations\n")
    safe = sorted([r for r in rows if r["safe"] and math.isfinite(r["score"])],
                  key=lambda r: -r["score"])[:15]
    if safe:
        cols = ["#", "score", "free.pos_rmse", "free.ori_rmse", "free.settle",
                "free.cmd_reversals_per_s", "collide.cbf_min",
                "collide.stall_frac", "collide.progress_frac"]
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("|" + "---|" * len(cols))
        for r in safe:
            lines.append("| " + " | ".join([
                str(r["number"]), f"**{r['score']:.3f}**",
                _fmt(r.get('free.pos_rmse')), _fmt(r.get('free.ori_rmse')),
                _fmt(r.get('free.settle')), _fmt(r.get('free.cmd_reversals_per_s')),
                _fmt(r.get('collide.cbf_min')), _fmt(r.get('collide.stall_frac')),
                _fmt(r.get('collide.progress_frac'))]) + " |")
    else:
        lines.append("_No safe runs yet._")

    if best is not None:
        lines.append("\n### Recommended parameters (see `GOLDEN_PARAMS.yaml`)\n")
        lines.append("```yaml")
        import yaml
        ov = P.split_overrides(best["params"])
        lines.append(yaml.safe_dump({"qp_controller_node": {"ros__parameters": ov["qp"]},
                                     "cbf_constructor_node": {"ros__parameters": ov["cbf"]}},
                                    default_flow_style=False, sort_keys=True).strip())
        lines.append("```")

    lines.append("\n## Per-parameter effect plots\n")
    for p in active_params:
        if os.path.exists(os.path.join(os.path.dirname(path), f"effect_{p}.png")):
            lines.append(f"### `{p}`\n\n![effect](effect_{p}.png)\n")

    lines.append("\n---\n")
    lines.append("**Metrics glossary** — `pos_rmse`/`ori_rmse`: task-space tracking RMSE "
                 "[m]/[rad]; `settle`: time both arms stay within tolerance [s]; "
                 "`final_pos`: residual error at the end [m]; `overshoot`: peak error "
                 "after the trajectory ends [m]; `cmd_reversals_per_s`: command-derivative "
                 "sign flips/s (chatter); `cmd_jerk_rms`: RMS command jerk; "
                 "`cbf_min`: worst collision-barrier value [m] (>0 = safe); "
                 "`stall_frac`: fraction of time stuck against a constraint without "
                 "progress; `progress_frac`: net error reduction achieved while sliding; "
                 "`slack_max`: peak CLF relaxation.\n")
    with open(path, "w") as f:
        f.write("\n".join(lines))


# ---------------------------------------------------------------------------
# small utils
# ---------------------------------------------------------------------------
def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        if not math.isfinite(v):
            return ""
        if abs(v) >= 1000 or (abs(v) < 0.001 and v != 0):
            return f"{v:.4g}"
        return f"{v:.4f}"
    return str(v)


def _nan_to_neg(v):
    return v if isinstance(v, (int, float)) and math.isfinite(v) else -1e9


# ---------------------------------------------------------------------------
# standalone regeneration
# ---------------------------------------------------------------------------
def load_study(storage_path: str, study_name: str) -> optuna.Study:
    if storage_path and not storage_path.startswith(("sqlite://", "postgresql://", "mysql://")):
        storage_path = f"sqlite:///{storage_path}"
    return optuna.load_study(study_name=study_name, storage=storage_path)
