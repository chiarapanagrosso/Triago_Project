#!/usr/bin/env python3
"""
run_tuning.py -- entry point for a full auto-tuning campaign.

Ties together the optimizer (coupled multi-objective search), the sim runner
(one Gazebo evaluation per configuration, repeated over seeds) and the report
builder. Designed for long unattended runs:

  * **Resumable** -- all optimiser state lives in an Optuna SQLite study, so the
    campaign can be stopped (Ctrl-C or a killed machine) and restarted with the
    same command; completed trials are kept.
  * **Budgeted** -- stop after ``n_trials`` or ``time_budget_hours`` (whichever
    first). Perfect for "run it for 8+ hours".
  * **Self-documenting** -- ``runs_index.json`` is updated after every trial and a
    full report (CSV + plots + GOLDEN_PARAMS.yaml) is regenerated periodically
    and at the end.

Usage:
  python3 run_tuning.py --config tuning_config.yaml
  python3 run_tuning.py --config tuning_config.yaml --time-budget-hours 8
  python3 run_tuning.py --config tuning_config.yaml --report-only   # rebuild report
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tuning import params as P            # noqa: E402
from tuning import scoring as S           # noqa: E402
from tuning import scenarios as SC        # noqa: E402
from tuning import optimizer as OPT       # noqa: E402
from tuning import report as RPT          # noqa: E402
from tuning.sim_runner import SimRunner, RunnerConfig  # noqa: E402

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
_STOP = {"flag": False}


def _resolve_base_qp(spec: str) -> str:
    if spec and spec != "AUTO":
        return os.path.expanduser(spec)
    try:
        from ament_index_python.packages import get_package_share_directory
        share = get_package_share_directory("triago_qp_controller")
        cand = os.path.join(share, "config", "qp_controller_sim.yaml")
        if os.path.exists(cand):
            return cand
    except Exception:
        pass
    # fall back to the in-tree config (repo layout)
    repo_cfg = os.path.normpath(os.path.join(
        SCRIPTS_DIR, "..", "..", "triago_qp_controller", "config", "qp_controller_sim.yaml"))
    return repo_cfg


def _default_scenarios_serialised() -> dict:
    out = {}
    for name, scn in SC.default_scenarios().items():
        out[name] = {
            "left": [{"pos": list(w.pos), "rpy": list(w.rpy), "rpy_relative": w.rpy_relative}
                     for w in scn.left],
            "right": [{"pos": list(w.pos), "rpy": list(w.rpy), "rpy_relative": w.rpy_relative}
                      for w in scn.right],
            "v_max": scn.v_max, "w_max": scn.w_max,
            "min_seg_duration": scn.min_seg_duration, "settle_time": scn.settle_time,
            "expect_cbf_active": scn.expect_cbf_active,
        }
    return out


def load_campaign(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_runner(camp: dict, scoring_cfg: S.ScoringConfig, output_dir: str,
                 dry_run: bool) -> SimRunner:
    scen = camp.get("scenarios") or _default_scenarios_serialised()
    rc = RunnerConfig(
        output_dir=output_dir,
        base_qp_config=_resolve_base_qp(camp.get("base_qp_config", "AUTO")),
        scripts_dir=SCRIPTS_DIR,
        launch_pkg=camp.get("launch_pkg", "triago_qp_controller"),
        launch_file=camp.get("launch_file", "simulation_tuning.launch.py"),
        world_name=camp.get("world_name", "tutorial"),
        gui=bool(camp.get("gui", False)),
        ros_setup=camp.get("ros_setup", ""),
        repeats=int(camp.get("repeats", 3)),
        ready_timeout=float(camp.get("ready_timeout", 150.0)),
        eval_timeout_margin=float(camp.get("eval_timeout_margin", 90.0)),
        startup_grace=float(camp.get("startup_grace", 12.0)),
        inter_run_sleep=float(camp.get("inter_run_sleep", 6.0)),
        graceful_sigint_timeout=float(camp.get("graceful_sigint_timeout", 15.0)),
        sigterm_timeout=float(camp.get("sigterm_timeout", 8.0)),
        domain_id_enabled=bool(camp.get("domain_id_enabled", True)),
        domain_id_min=int(camp.get("domain_id_min", 30)),
        domain_id_max=int(camp.get("domain_id_max", 59)),
        scenarios=scen,
        rate_hz=float(camp.get("rate_hz", 100.0)),
        pos_tol=float(camp.get("pos_tol", 0.02)),
        ori_tol=float(camp.get("ori_tol", 0.05)),
        settle_hold=float(camp.get("settle_hold", 1.0)),
        dry_run=dry_run,
    )
    return SimRunner(rc, scoring_cfg)


def main():
    ap = argparse.ArgumentParser(description="TRIAGo QP controller auto-tuning campaign")
    ap.add_argument("--config", required=True, help="campaign YAML")
    ap.add_argument("--output-dir", default=None, help="override output_dir")
    ap.add_argument("--n-trials", type=int, default=None)
    ap.add_argument("--time-budget-hours", type=float, default=None)
    ap.add_argument("--report-every", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=None,
                    help="override seeds-per-configuration (e.g. 1 for a fast smoke test)")
    ap.add_argument("--report-only", action="store_true",
                    help="just (re)build the report from the existing study and exit")
    ap.add_argument("--dry-run", action="store_true",
                    help="skip launching Gazebo (test plumbing only)")
    args = ap.parse_args()

    camp = load_campaign(args.config)
    if args.repeats is not None:
        camp["repeats"] = args.repeats
    output_dir = os.path.expanduser(args.output_dir or camp.get("output_dir", "./qp_tuning_results"))
    os.makedirs(output_dir, exist_ok=True)

    scoring_cfg = S.scoring_config_from_dict(camp.get("scoring"))
    active = camp.get("active_params")
    if not active:
        raise SystemExit("campaign config must list 'active_params'")
    for a in active:
        P.get(a)  # validate names early

    opt_cfg = camp.get("optimizer", {})
    mode = opt_cfg.get("mode", "single")
    study_name = opt_cfg.get("study_name", "triago_qp")
    storage = os.path.join(output_dir, opt_cfg.get("study_db", "study.db"))

    optimizer = OPT.Optimizer(active, scoring_cfg, mode=mode,
                              storage_path=storage, study_name=study_name,
                              sampler_seed=int(opt_cfg.get("sampler_seed", 0)))

    if args.report_only:
        res = RPT.build_report(optimizer.study, scoring_cfg, output_dir,
                               active_params=active, mode=mode)
        print(f"[report] {res['n_trials']} trials, {res['n_safe']} safe -> {res['report_dir']}")
        return

    runner = build_runner(camp, scoring_cfg, output_dir, dry_run=args.dry_run)

    # enqueue the current C++ defaults first (baseline), then optional seeds.
    if camp.get("enqueue_defaults", True):
        optimizer.enqueue(P.defaults(active))
    for seed_cfg in camp.get("enqueue", []):
        optimizer.enqueue(seed_cfg)

    n_trials = args.n_trials if args.n_trials is not None else int(camp.get("n_trials", 200))
    time_budget = (args.time_budget_hours if args.time_budget_hours is not None
                   else camp.get("time_budget_hours"))
    deadline = time.time() + float(time_budget) * 3600.0 if time_budget else None

    # graceful stop
    def _on_sigint(signum, frame):
        print("\n[run_tuning] stop requested -- finishing current trial then reporting...")
        _STOP["flag"] = True
    signal.signal(signal.SIGINT, _on_sigint)

    index_path = os.path.join(output_dir, "runs_index.json")
    index = _load_index(index_path)

    start_done = optimizer.n_done()
    print(f"[run_tuning] resuming with {start_done} completed trials; "
          f"target +{n_trials} (mode={mode}, repeats={runner.cfg.repeats})")

    made = 0        # feasible configurations actually simulated (counts toward budget)
    asked = 0       # total configurations proposed (incl. pruned ones)
    # Safety cap so a tiny feasible region can't loop forever pruning trials.
    max_asks = max(n_trials * 25, n_trials + 300)
    while not _STOP["flag"]:
        if made >= n_trials:
            print(f"[run_tuning] reached trial budget: {made} feasible evaluation(s) "
                  f"completed (--n-trials={n_trials}). Increase --n-trials or the "
                  f"n_trials in the config for a longer run.", flush=True)
            break
        if asked >= max_asks:
            print(f"[run_tuning] reached ask cap ({max_asks}) after {made} feasible "
                  f"evaluations -- the feasible region seems tiny; widen bounds or "
                  f"lower r0_min_* in the scoring config.", flush=True)
            break
        if deadline and time.time() > deadline:
            print("[run_tuning] time budget reached.")
            break

        ask = optimizer.ask()
        asked += 1
        tag = f"trial_{ask.trial.number:04d}"
        t0 = time.time()

        if not ask.feasible:
            # pruned a-priori: no simulation, no log, and does NOT consume --n-trials
            optimizer.tell(ask, {"status": "infeasible", "reason": ask.reason})
            index[tag] = {"number": ask.trial.number, "params": ask.params,
                          "status": "infeasible", "reason": ask.reason}
            print(f"  {tag}: INFEASIBLE ({ask.reason}) -- pruned (no sim)", flush=True)
            _save_index(index_path, index)
            continue
        else:
            print(f"  {tag}: launching sim, {runner.cfg.repeats} seed(s)... "
                  f"(live log: {output_dir}/logs/{tag}_s0_sim.log)", flush=True)
            agg, raw = runner.evaluate(ask.params, tag)
            info = optimizer.tell(ask, agg)
            index[tag] = {
                "number": ask.trial.number, "params": ask.params,
                "status": agg.get("status", "ok"),
                "safe": bool(info["safe"]), "score": float(info["score"]),
                "n_seeds": len(raw),
            }
            dt = time.time() - t0
            print(f"  {tag}: safe={info['safe']} score={info['score']:.3f} "
                  f"cbf_min={S.get_metric(agg, 'collide.cbf_min'):.4f} "
                  f"pos_rmse={S.get_metric(agg, 'free.pos_rmse'):.4f} ({dt:.0f}s)", flush=True)

        _save_index(index_path, index)
        made += 1

        if made % max(1, args.report_every) == 0:
            try:
                RPT.build_report(optimizer.study, scoring_cfg, output_dir,
                                 active_params=active, mode=mode)
            except Exception as e:
                print(f"  [report] interim report failed: {e}")

    # final report
    res = RPT.build_report(optimizer.study, scoring_cfg, output_dir,
                           active_params=active, mode=mode)
    print(f"\n[run_tuning] DONE. {res['n_trials']} trials, {res['n_safe']} safe.")
    if res["best"]:
        b = res["best"]
        print(f"  BEST safe trial #{b['number']}  score={b['score']:.4f}")
        print(f"  GOLDEN_PARAMS -> {res['golden_params']}")
    else:
        print("  No safe configuration found yet -- inspect report/ and widen the search.")


def _load_index(path):
    if os.path.exists(path):
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _save_index(path, index):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(index, f, indent=2, default=float)
    os.replace(tmp, path)


if __name__ == "__main__":
    main()
