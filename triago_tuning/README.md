# triago_tuning

Rigorous, documented, **multi-objective auto-tuning** for the TRIAGo CLF-CBF QP
controller (`triago_qp_controller`) and its safety layer
(`triago_cbf_constructor`).

It searches for a **"golden" controller** that, in headless Gazebo:

1. **tracks well and converges fast in free space** (low position/orientation
   RMSE, quick settle, reactive, *smooth* commands) whenever no CBF is active, and
2. **stays provably safe under a colliding trajectory** (collision barrier never
   breached) **without being over-conservative** — it should *slide along the
   constraint* toward the goal instead of stalling in a local minimum.

> Everything here was designed to run the long campaign **on your ROS 2 + Gazebo
> machine**. The pure-logic parts (parameter space, metrics, scoring, optimiser,
> report) are unit-tested off-line; the two ROS pieces (`evaluator_node.py`, the
> headless launch) run against your live simulation.

---

## 1. Why this replaces the previous framework

The earlier setup tuned **one parameter at a time** (OAT), ran **one simulation
per configuration**, and — critically — swept several **cost weights that the
controller never actually read** (they were hardcoded C++ literals, so the YAML
values were silently ignored). Under Gazebo's nondeterministic contact, single
noisy runs produced misleading "effects", and the search settled in a region with
poor tracking (free-space `pos_rmse` ≈ 0.1–0.26 m, never converging).

This framework fixes all of that:

| Problem (old) | Fix (new) |
|---|---|
| One-parameter-at-a-time | **Joint** search over all knobs (TPE / NSGA-II) so interactions are captured |
| Dead cost-weight knobs | The C++ now **exposes every knob as a ROS param**; the registry only tunes real ones |
| 1 run per config (noisy) | **Repeated seeds per config**, metrics aggregated (median; safety worst-case) |
| Safety mixed into a score | **Hard safety gate** + a-priori **feasibility filter** (min CLF rate) |
| Few metrics | Expanded: convergence, overshoot, jerk/reversals, sliding-vs-stall, barrier margin, QP rate |
| Static targets | **Error-exciting** free + collide trajectories (all 6 task-error channels) |
| Manual analysis | Auto **CSV + Pareto/effect/importance plots + `GOLDEN_PARAMS.yaml`** |

---

## 2. Prerequisites

- A ROS 2 workspace where **`triago_qp_controller` and `triago_cbf_constructor`
  have been rebuilt** from this branch (the exposed parameters are required):
  ```bash
  colcon build --packages-select triago_qp_controller triago_cbf_constructor triago_qp_msgs triago_cbf_msgs
  source install/setup.bash
  ```
- The full simulation stack you already use (`triago_gazebo`,
  `triago_controller_configuration`, PAL descriptions).
- Python deps for the tuner (host Python, same one that runs ROS 2):
  ```bash
  pip install optuna numpy matplotlib pyyaml
  ```

### Headless Gazebo
The headless launch maps its `gui` flag to your `triago_gazebo.launch.py`
`gzclient` argument (`gui:=false` -> `gzclient:=false` -> no Gazebo client
window), matching how this project is launched
(`ros2 launch triago_qp_controller simulation.launch.py gzclient:=False`). If you
ever change the Gazebo bring-up to use a different argument name, edit the single
marked line in `triago_qp_controller/launch/simulation_tuning.launch.py`.

---

## 3. Layout

```
triago_tuning/scripts/
├── run_tuning.py            # campaign entry point (ask -> simulate -> tell -> report)
├── evaluator_node.py        # ROS node: drives free+collide, records, computes metrics
├── tuning_config.yaml       # the campaign you edit (params, scenarios, scoring, budget)
└── tuning/                  # pure-logic package (no ROS import)
    ├── params.py            # registry of every tunable ROS param (bounds/scale/defaults)
    ├── scenarios.py         # multi-waypoint quintic trajectories (free / collide)
    ├── metrics.py           # trace -> per-phase metrics
    ├── scoring.py           # normalise, safety gate, feasibility, composite + MO score
    ├── optimizer.py         # Optuna TPE (single) / NSGA-II (multi), SQLite resume
    ├── report.py            # CSV + plots + GOLDEN_PARAMS.yaml + report.md
    ├── sim_runner.py        # one config -> launch sim, run evaluator, aggregate seeds
    └── tests/test_pure.py   # off-line unit tests (no ROS)
```

---

## 4. Running a campaign

```bash
cd triago_tuning/scripts
# 1. edit tuning_config.yaml: output_dir, ros_setup, active_params, scenarios, budget
# 2. (recommended) sanity-check the plumbing without Gazebo:
python3 run_tuning.py --config tuning_config.yaml --output-dir /tmp/dry --dry-run --n-trials 5
# 3. launch the real campaign (8+ hours, unattended):
python3 run_tuning.py --config tuning_config.yaml --time-budget-hours 8
```

- **Resume**: just re-run the same command. All state lives in
  `<output_dir>/study.db`; completed trials are kept and the search continues.
- **Stop early**: `Ctrl-C` finishes the current trial, writes the report, and exits.
- **Rebuild the report** any time (even while running from another shell):
  ```bash
  python3 run_tuning.py --config tuning_config.yaml --report-only
  ```

### What one trial does
1. The optimiser proposes a full parameter set (jointly sampled).
2. A quick **feasibility filter** rejects hopeless configs (e.g. CLF rate too low
   to ever track) without spending simulation time.
3. `sim_runner` writes a per-run QP YAML + CBF YAML + scenario JSON and, for each
   seed, launches the headless sim and the evaluator; the evaluator runs the
   **free** then **collide** scenario, recording all debug topics.
4. Metrics are computed per scenario and aggregated across seeds (median; safety
   = worst case).
5. The optimiser is told the result; `runs_index.json` and (periodically) the
   report are updated.

---

## 5. Outputs (`<output_dir>/`)

```
study.db                     # Optuna study (resume + full history)
runs_index.json              # per-trial params/status/safe/score
configs/trial_XXXX_qp.yaml   # exact QP params used for the trial
configs/trial_XXXX_cbf.yaml  # exact CBF params used
configs/trial_XXXX_scenario.json
runs/trial_XXXX_sN.json      # per-seed metrics
runs/trial_XXXX_sN_trace.npz # per-seed compact traces (for plots)
logs/                        # sim stdout per run
report/
├── report.md                # ranked safe configs, glossary, embedded plots
├── results.csv              # one row per trial: params + key metrics + safe + score
├── GOLDEN_PARAMS.yaml       # <-- the winning safe configuration (ready to use)
├── top_runs.png             # best safe configs
├── score_vs_safety.png      # score vs. worst-case barrier margin
├── importance.png           # which parameters matter most
├── pareto.png               # (multi-objective mode) trade-off front
└── effect_<param>.png       # each param vs. key metrics (safe/unsafe coloured)
```

### Applying the result
`report/GOLDEN_PARAMS.yaml` is split into a `qp_controller_node` block and a
`cbf_constructor_node` block. Point your production launch at it, e.g. load the
QP block as the controller's params file and the CBF block as the CBF node's
params file. (During tuning this is done automatically per run.)

---

## 6. Scenarios (what excites the error)

Defined in `tuning_config.yaml → scenarios` and generated by
`tuning/scenarios.py` as synchronized multi-segment quintics (position blend +
SLERP, velocity-limited by `v_max`/`w_max`, same peak factor as `send_target`).

- **free** — each arm follows a 3-waypoint path **on its own side**; positions
  move on all of x/y/z and orientation deltas cover roll/pitch/yaw at *different*
  times, so every task-error channel is stressed. No CBF should activate → this
  measures pure tracking + convergence + smoothness. (A unit test asserts all 6
  channels are meaningfully excited.)
- **collide** — the two arms are sent to **swapped goals** (left→right side and
  vice-versa) so their paths cross and the arm-vs-arm barrier must engage → this
  measures safety and whether the QP *slides* to make progress vs. *stalls*.

Positions are absolute in the base frame; `rpy_relative: true` applies the
orientation as a delta to the measured start pose (workspace-agnostic), `false`
uses an absolute base-frame orientation (matches the historical collide test).

---

## 7. Metrics & scoring

**Per phase** (`tuning/metrics.py`): `pos_rmse`, `ori_rmse`, `final_pos/ori`,
`settle`, `converged`, `overshoot`, `cmd_rate_rms`, `cmd_jerk_rms`,
`cmd_reversals_per_s` (chatter), `cbf_min/mean`, `cbf_active_frac`,
`slack_mean/max`, `cbf_mult_reversals_per_s`, `stall_frac` (stuck against a
constraint without progress), `progress_frac` (net error reduction while sliding),
`freq_qp_mean/min`. Error metrics are reported per arm and aggregated as the
**worse of the two arms**.

**Scoring** (`tuning/scoring.py`, configured under `scoring:` in the YAML):
- **Safety is a hard gate** — a run is *safe* only if it finished cleanly and
  `collide.cbf_min > safety_min` for *every seed*. Unsafe runs are excluded from
  ranking and heavily penalised for the optimiser.
- **Feasibility filter** — configs whose effective near-origin CLF rate is below
  `r0_min_pos`/`r0_min_rot` are rejected a-priori (they can never track well).
- Each metric maps to a `goodness` in [0,1] between fixed `good`/`bad` anchors;
  the **composite score** is their weighted mean. In `multi` mode the optimiser
  instead minimises a 3-way loss vector (tracking / smoothness / safety+progress)
  with safety as a hard constraint, yielding a Pareto front.

Tune priorities by editing the metric `weight`/`good`/`bad` anchors in the YAML.

---

## 8. Tips

- Start with `optimizer.mode: single` (robust, gives one golden config). Switch to
  `multi` if you want to inspect trade-offs on a Pareto front.
- `repeats: 3` is a good default against contact noise; raise to 5 for the final
  confirmation runs, lower to 2 for a fast first pass.
- Freeze a parameter by removing it from `active_params` (it stays at its C++
  default).
- The full meaning of every knob is documented in
  `triago_qp_controller/README.md` and `triago_cbf_constructor/README.md`.

## 9. Off-line tests

```bash
cd triago_tuning/scripts && python3 tuning/tests/test_pure.py
```
Covers the parameter registry/conditionals, trajectory excitation of all 6 error
channels, metric computation (incl. stall detection), and the scoring/safety/
feasibility/aggregation logic — none of which need ROS.

---

## 10. Reliability: teardown between runs

The full bring-up is heavy (Gazebo, TSID controllers, MoveIt's `move_group`, a
gripper service, twist relay/mux, base stabilizer, plus the CBF and QP nodes),
and third-party nodes have their own shutdown quirks — `move_group` in
particular can segfault in its C++ destructor on a plain SIGINT (a known
upstream MoveIt issue, not something a launch script controls). None of that is
a QP/CBF bug *by itself*, **but** if a straggler process from one run survives
into the next, it can make the next trial mysteriously fail (duplicate node
names, stale discovery state, a topic that never gets a fresh publisher) —
which looks like "the tuning got stuck" even though each individual crash was
harmless.

`sim_runner.py` defends against this in three ways, each visible in the per-run
log (`logs/<run_id>_sim.log`), which now also has a header (exact commands,
domain id, timeouts) and a `TEARDOWN START/END` block:

1. **Escalating, polled shutdown** of the whole launch process group: SIGINT
   (let nodes exit cleanly) → poll → SIGTERM → poll → SIGKILL, each step waiting
   only as long as needed (not a fixed sleep), controlled by
   `graceful_sigint_timeout` / `sigterm_timeout` in the campaign YAML.
2. **A broad, verified sweep** for every known node name in this bring-up
   (Gazebo, MoveIt, the gripper service, twist relay/mux, controller spawners,
   the CBF/QP/evaluator nodes, ...) after the main teardown, followed by a check
   that logs an explicit `WARNING: processes still alive...` line with PIDs if
   anything survived — so a broken next run is diagnosable, not mysterious.
3. **Per-run `ROS_DOMAIN_ID` rotation** (`domain_id_min`/`domain_id_max` in the
   YAML): even if a straggler somehow survives both of the above, the next run
   uses a different DDS domain and cannot collide with it.

### If a trial still looks stuck
- Check the **live log first**: `tail -f logs/<run_id>_sim.log`. Look for the
  `TEARDOWN` block of the *previous* run — a `WARNING: processes still alive`
  line tells you exactly what to `pkill` by hand and confirms the diagnosis.
- Raise `startup_grace` if trials are timing out with `no_ready` early in a
  campaign (this stack's bring-up, especially MoveIt, can take a while on a
  loaded machine).
- Raise `graceful_sigint_timeout`/`sigterm_timeout` if your machine is slow and
  processes need more time to exit before being force-killed.
- If you must, disable `domain_id_enabled` — but leave it on unless you have a
  specific reason (e.g. a network policy that reserves those domain IDs).
