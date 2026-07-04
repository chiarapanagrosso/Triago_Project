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

### How the tuner launches the simulation
The tuner does **not** use a separate/parallel launch file. It launches your
project's own `triago_qp_controller/launch/simulation.launch.py` unmodified in
its node graph, and injects the per-run configuration purely through three
environment variables that file now reads:

- `TRIAGO_QP_CONFIG` — path to the per-run QP controller parameter YAML.
- `TRIAGO_CBF_PARAMS` — path to the per-run CBF-node parameter YAML.
- `TRIAGO_RUN_RVIZ` — `"0"` skips RViz/the image visualiser for fast, headless
  batch runs (`run_rviz: false` in the campaign YAML, the default).

When none of these are set, `simulation.launch.py` behaves exactly as before —
so a normal `ros2 launch triago_qp_controller simulation.launch.py` is
unaffected by any of this.

The tuner also passes **`gzclient:=False`** on the `ros2 launch` command line —
the exact same argument you'd use by hand
(`ros2 launch triago_qp_controller simulation.launch.py gzclient:=False`) to
suppress the Gazebo GUI window (`show_gzclient: false` in the campaign YAML,
the default). This is a normal launch argument declared by the nested
`triago_gazebo.launch.py`, not an env var, so `simulation.launch.py` needs no
change for it. `gzserver` (the physics engine) always runs; only the
visualisation window is skipped, which is what actually speeds up back-to-back
batch runs.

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

`sim_runner.py`'s launch and teardown mechanism deliberately mirrors this
project's own proven tuning sweeps: launch the project's real
`simulation.launch.py` (not a parallel launch file — see §2 above), then tear it
down the same simple way that has been validated not to leak state between
runs:

1. **SIGINT the whole launch process group**, then poll for exit for up to
   `graceful_sigint_timeout` (default 8 s) — this lets Gazebo, TSID, the CBF/QP
   nodes, etc. shut down cleanly.
2. **SIGKILL** the group if it is still alive after that.
3. **A broad `pkill` sweep** over every process name this bring-up is known to
   spawn (`kill_patterns` in the campaign YAML — Gazebo, MoveIt's `move_group`,
   the gripper service, twist relay/mux, the base stabilizer, controller
   spawners, our own CBF/QP/evaluator nodes, ...), followed by a check that logs
   an explicit `WARNING: processes still alive...` line with PIDs if anything
   survived.

The sweep step matters because a few third-party nodes have their own shutdown
quirks — MoveIt's `move_group` in particular can raise/segfault in its C++
destructor on a plain SIGINT (a known upstream issue, not something a launch
script controls). That is not a QP/CBF bug by itself, but if such a straggler
survives into the *next* run it can leave stale ROS discovery/node-name state
and make that next trial silently fail to see its own controller — looking like
"the tuning gets stuck" even though the individual crash was harmless. The
sweep guarantees it cannot leak forward regardless of how any single node
exits.

Every run's log (`logs/<run_id>_sim.log`) has a header (exact launch/eval
commands, timeouts) and an explicit `=== TEARDOWN START/END ===` block, so you
can see directly what happened and whether anything survived.

### If a trial still looks stuck
- Check the **live log first**: `tail -f logs/<run_id>_sim.log`. A "stuck"
  console during the **collide** scenario is very often expected — the QP is
  correctly holding position against the arm-vs-arm barrier (`Command Norm:
  0.0000` in the dashboard) — the evaluator still ends that phase on its own
  fixed schedule; it does not wait for convergence.
- Look at the `TEARDOWN` block of the *previous* run for a
  `WARNING: processes still alive` line — that tells you exactly what to
  `pkill` by hand and confirms the diagnosis.
- Raise `startup_grace` if trials are timing out with `no_ready` early in a
  campaign (this stack's bring-up, especially MoveIt, can take a while on a
  loaded machine).
- Raise `graceful_sigint_timeout` if your machine is slow and processes need
  more time to exit gracefully before being force-killed.
- If your world/robot configuration spawns extra processes not covered by the
  default `kill_patterns`, add them under `kill_patterns:` in the campaign YAML.
