# QP Controller Tuning Report

- Total runs: **30**
- Safe runs (CBF stayed > 0.0 in the collide phase): **28**
- Unsafe / failed runs: **2**

> Safety is a hard gate: unsafe runs are excluded from the ranking.

![top runs](top_runs.png)

## Best safe combinations

| rank | label | pos_rmse | settle | cmd_reversals_per_s | cbf_min | cmd_reversals_per_s | slack_max | stall_frac | score |
|---|---|---|---|---|---|---|---|---|---|
| 1 | atan:clf_k_gamma1_pos=0.0045 | 0.282 | - | 28.69 | 0.1116 | 15.11 | 0.03895 | 0 | **0.529** |
| 2 | atan:eps_err=0.075 | 0.296 | - | 20.58 | 0.02903 | 31.44 | 0.03636 | 0 | **0.404** |
| 3 | atan:weight_slack_pos=200.0 | 0.3199 | - | 20.75 | 0.07809 | 24.83 | 0.06616 | 0.7518 | **0.388** |
| 4 | atan:weight_slack_pos=4275.0 | 0.1879 | - | 21.73 | 0.02001 | 37.07 | 0.04227 | 0 | **0.338** |
| 5 | atan:weight_damping=1.463 | 0.2579 | - | 24.16 | 0.0255 | 30.7 | 0.04429 | 0 | **0.333** |
| 6 | atan:eps_err=0.1125 | 0.2713 | - | 24.81 | 0.0271 | 36.49 | 0.04251 | 0 | **0.333** |
| 7 | atan:weight_damping=1.925 | 0.2555 | - | 23.63 | 0.02554 | 32.79 | 0.04435 | 0 | **0.328** |
| 8 | atan:clf_k_gamma2_pos=1625.0 | 0.2564 | - | 23.51 | 0.02541 | 33.21 | 0.04436 | 0 | **0.327** |
| 9 | atan:clf_k_gamma2_pos=975.0 | 0.2567 | - | 25.09 | 0.02553 | 34.71 | 0.0439 | 0 | **0.319** |
| 10 | atan:clf_k_gamma1_pos=0.01575 | 0.2387 | - | 21.15 | 0.02371 | 35.66 | 0.0506 | 0 | **0.318** |
| 11 | atan:baseline | 0.255 | - | 24.66 | 0.02566 | 33.31 | 0.04461 | 0 | **0.317** |
| 12 | atan:eps_err=0.1875 | 0.2459 | - | 25.16 | 0.02387 | 34.22 | 0.04391 | 0 | **0.316** |
| 13 | atan:weight_damping=0.5375 | 0.2553 | - | 24.59 | 0.02551 | 33 | 0.04438 | 0 | **0.315** |
| 14 | atan:clf_k_gamma1_pos=0.00825 | 0.2733 | - | 26.96 | 0.0275 | 33.41 | 0.0388 | 0 | **0.314** |
| 15 | atan:clf_k_gamma2_rot=1138.0 | 0.2552 | - | 24.51 | 0.02484 | 34.5 | 0.04407 | 0 | **0.311** |

### Recommended parameters (top-ranked safe run)

```yaml
    clf_gamma_type: atan
    clf_k_gamma1_pos: 0.0045
    clf_k_gamma2_pos: 1300.0
    clf_k_gamma1_rot: 0.008
    clf_k_gamma2_rot: 1450.0
    eps_err: 0.15
    weight_vel: 5.0
    weight_posture: 1.0
    weight_damping: 1.0
    weight_slack_pos: 2000.0
    weight_slack_rot: 5000.0
```

## Unsafe / failed runs (do NOT use)

| label | status | collide.cbf_min | free.cbf_min |
|---|---|---|---|
| atan:weight_slack_pos=12425.0 | ok | -0.1043 | 0.0166 |
| atan:weight_slack_pos=16500.0 | ok | -0.1048 | 0.01531 |

## Effect of each parameter

Pearson correlation between the parameter value and each metric (computed over that parameter's sweep). "up"/"down" = metric increases/decreases as the parameter increases.

### `clf_k_gamma1_pos`  (scenario: atan)

![effect](effect_atan_clf_k_gamma1_pos.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | down | -0.99 |
| free.settle | - | - |
| collide.cbf_min | down | -0.74 |
| collide.cmd_reversals_per_s | up | 0.82 |
| collide.slack_max | up | 0.96 |
| score | down | -0.77 |

### `clf_k_gamma1_rot`  (scenario: atan)

![effect](effect_atan_clf_k_gamma1_rot.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | up | 1.00 |
| free.settle | - | - |
| collide.cbf_min | up | 1.00 |
| collide.cmd_reversals_per_s | up | 0.61 |
| collide.slack_max | up | 0.72 |
| score | down | -0.67 |

### `clf_k_gamma2_pos`  (scenario: atan)

![effect](effect_atan_clf_k_gamma2_pos.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | flat | -0.12 |
| free.settle | - | - |
| collide.cbf_min | down | -0.73 |
| collide.cmd_reversals_per_s | up | 0.47 |
| collide.slack_max | up | 0.78 |
| score | up | 0.44 |

### `clf_k_gamma2_rot`  (scenario: atan)

![effect](effect_atan_clf_k_gamma2_rot.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | up | 0.91 |
| free.settle | - | - |
| collide.cbf_min | up | 0.99 |
| collide.cmd_reversals_per_s | up | 0.76 |
| collide.slack_max | up | 0.88 |
| score | down | -0.69 |

### `eps_err`  (scenario: atan)

![effect](effect_atan_eps_err.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | down | -0.98 |
| free.settle | - | - |
| collide.cbf_min | down | -1.00 |
| collide.cmd_reversals_per_s | up | 0.23 |
| collide.slack_max | up | 0.91 |
| score | down | -0.85 |

### `weight_damping`  (scenario: atan)

![effect](effect_atan_weight_damping.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | up | 0.48 |
| free.settle | - | - |
| collide.cbf_min | up | 0.39 |
| collide.cmd_reversals_per_s | down | -0.75 |
| collide.slack_max | flat | 0.09 |
| score | up | 0.87 |

### `weight_slack_pos`  (scenario: atan)

![effect](effect_atan_weight_slack_pos.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | down | -0.94 |
| free.settle | - | - |
| collide.cbf_min | down | -0.95 |
| collide.cmd_reversals_per_s | up | 0.64 |
| collide.slack_max | down | -0.22 |
| score | down | -0.78 |

## Parameter--metric correlation grids

One grid per scenario (e.g. **constant** and **atan**). Each cell = correlation between **increasing that parameter** and each metric within that scenario. **Red** = the metric *increases* as the parameter increases; **blue** = it *decreases*. The **`score`** column is the net effect (higher = better), so a red `score` cell means increasing that parameter helps overall, blue means it hurts. (Most other metrics are lower-is-better, so for those blue = improvement.)

### scenario: atan

![corr grid](corr_grid_atan.png)

## Error-vs-time traces

Per-run timelines: position error (both arms, with tolerance), CBF value (safety, must stay > 0), CLF slack, and command norm. Dashed verticals mark free-traj end / collide start / collide-traj end.

### Best safe runs

**atan:clf_k_gamma1_pos=0.0045**

![trace](trace_run_005.png)

**atan:eps_err=0.075**

![trace](trace_run_001.png)

**atan:weight_slack_pos=200.0**

![trace](trace_run_021.png)

**atan:weight_slack_pos=4275.0**

![trace](trace_run_022.png)

**atan:weight_damping=1.463**

![trace](trace_run_028.png)

**atan:eps_err=0.1125**

![trace](trace_run_002.png)

### Unsafe runs (barrier breached)

**atan:weight_slack_pos=12425.0**

![trace](trace_run_024.png)

**atan:weight_slack_pos=16500.0**

![trace](trace_run_025.png)


---

Metrics glossary: `pos_rmse` task-space position RMSE [m]; `settle` time to stay within tolerance [s]; `cmd_reversals_per_s` command-derivative sign changes/s (chatter); `cbf_min` minimum collision-barrier value [m] (>0 = safe); `slack_max` peak CLF relaxation (aggressiveness when infeasible); `stall_frac` fraction of time stalled near a constraint.
