# QP Controller Tuning Report

- Total runs: **29**
- Safe runs (CBF stayed > 0.0 in the collide phase): **22**
- Unsafe / failed runs: **7**

> Safety is a hard gate: unsafe runs are excluded from the ranking.

![top runs](top_runs.png)

## Best safe combinations

| rank | label | pos_rmse | settle | cmd_reversals_per_s | cbf_min | cmd_reversals_per_s | slack_max | stall_frac | score |
|---|---|---|---|---|---|---|---|---|---|
| 1 | atan:weight_slack_pos=2000.0 | 0.2573 | - | 23.78 | 0.02541 | 31.02 | 0.04413 | 0 | **0.514** |
| 2 | atan:clf_k_gamma1_pos=0.005 | 0.1843 | - | 22.1 | 0.02 | 35.99 | 0.03066 | 0 | **0.477** |
| 3 | atan:weight_slack_pos=5000.0 | 0.1799 | - | 20.4 | 0.01815 | 36.04 | 0.04276 | 0 | **0.467** |
| 4 | atan:eps_err=0.05 | 0.1959 | - | 21.37 | 0.02452 | 33.75 | 0.03201 | 0.005619 | **0.460** |
| 5 | atan:clf_k_gamma1_rot=0.02 | 0.1228 | - | 22.8 | 0.01519 | 34.96 | 0.05865 | 0 | **0.423** |
| 6 | atan:clf_k_gamma1_pos=0.008 | 0.1526 | - | 24.11 | 0.01393 | 35.54 | 0.03643 | 0 | **0.422** |
| 7 | atan:eps_err=0.1 | 0.1395 | - | 24.57 | 0.01454 | 33.9 | 0.03776 | 0 | **0.419** |
| 8 | atan:weight_damping=4.0 | 0.1136 | - | 21.91 | 0.006199 | 31.62 | 0.04891 | 0.001144 | **0.416** |
| 9 | atan:clf_k_gamma1_rot=0.012 | 0.1151 | - | 24.62 | 0.009752 | 36.4 | 0.05145 | 0 | **0.390** |
| 10 | atan:weight_damping=2.0 | 0.1143 | - | 22.27 | 0.006488 | 34.33 | 0.04797 | 0 | **0.365** |
| 11 | atan:clf_k_gamma2_rot=3000.0 | 0.1103 | - | 23.05 | 0.006967 | 37.47 | 0.04807 | 0 | **0.362** |
| 12 | atan:clf_k_gamma2_rot=2200.0 | 0.1131 | - | 22.07 | 0.006489 | 36.62 | 0.04755 | 0 | **0.361** |
| 13 | atan:clf_k_gamma2_pos=400.0 | 0.1355 | - | 24.07 | 0.007877 | 34.86 | 0.04421 | 0 | **0.352** |
| 14 | atan:clf_k_gamma2_pos=3000.0 | 0.1038 | - | 23.69 | 0.005216 | 38.53 | 0.04821 | 0 | **0.339** |
| 15 | atan:clf_k_gamma2_pos=800.0 | 0.1192 | - | 24.13 | 0.006824 | 36.64 | 0.04666 | 0 | **0.337** |

### Recommended parameters (top-ranked safe run)

```yaml
    clf_gamma_type: atan
    clf_k_gamma1_pos: 0.012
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
| atan:eps_err=0.25 | ok | -0.09052 | 0.01639 |
| atan:eps_err=0.35 | ok | -0.1053 | 0.01714 |
| atan:clf_k_gamma1_pos=0.02 | ok | -0.1042 | 0.01653 |
| atan:clf_k_gamma1_pos=0.035 | ok | -0.1032 | 0.01584 |
| atan:clf_k_gamma1_rot=0.004 | ok | -0.105 | 0.01667 |
| atan:weight_slack_pos=30000.0 | ok | -0.1033 | 0.01632 |
| atan:weight_slack_pos=60000.0 | ok | -0.1037 | 0.01571 |

## Effect of each parameter

Pearson correlation between the parameter value and each metric (computed over that parameter's sweep). "up"/"down" = metric increases/decreases as the parameter increases.

### `clf_k_gamma1_pos`  (scenario: atan)

![effect](effect_atan_clf_k_gamma1_pos.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | down | -0.89 |
| free.settle | - | - |
| collide.cbf_min | down | -0.88 |
| collide.cmd_reversals_per_s | up | 0.99 |
| collide.slack_max | up | 1.00 |
| score | down | -1.00 |

### `clf_k_gamma1_rot`  (scenario: atan)

![effect](effect_atan_clf_k_gamma1_rot.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | up | 0.55 |
| free.settle | - | - |
| collide.cbf_min | up | 0.61 |
| collide.cmd_reversals_per_s | down | -0.77 |
| collide.slack_max | up | 0.88 |
| score | up | 0.88 |

### `clf_k_gamma2_pos`  (scenario: atan)

![effect](effect_atan_clf_k_gamma2_pos.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | down | -0.59 |
| free.settle | - | - |
| collide.cbf_min | down | -0.89 |
| collide.cmd_reversals_per_s | up | 0.88 |
| collide.slack_max | up | 0.85 |
| score | down | -0.34 |

### `clf_k_gamma2_rot`  (scenario: atan)

![effect](effect_atan_clf_k_gamma2_rot.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | up | 0.20 |
| free.settle | - | - |
| collide.cbf_min | up | 0.87 |
| collide.cmd_reversals_per_s | down | -0.68 |
| collide.slack_max | up | 0.48 |
| score | up | 0.96 |

### `eps_err`  (scenario: atan)

![effect](effect_atan_eps_err.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | down | -0.77 |
| free.settle | - | - |
| collide.cbf_min | down | -0.96 |
| collide.cmd_reversals_per_s | up | 0.64 |
| collide.slack_max | up | 1.00 |
| score | down | -0.98 |

### `weight_damping`  (scenario: atan)

![effect](effect_atan_weight_damping.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | flat | -0.03 |
| free.settle | - | - |
| collide.cbf_min | up | 0.63 |
| collide.cmd_reversals_per_s | down | -0.95 |
| collide.slack_max | up | 0.98 |
| score | up | 0.94 |

### `weight_slack_pos`  (scenario: atan)

![effect](effect_atan_weight_slack_pos.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | down | -0.80 |
| free.settle | - | - |
| collide.cbf_min | down | -0.90 |
| collide.cmd_reversals_per_s | up | 0.72 |
| collide.slack_max | up | 0.99 |
| score | down | -0.99 |

## Parameter--metric correlation grids

One grid per scenario (e.g. **constant** and **atan**). Each cell = correlation between **increasing that parameter** and each metric within that scenario. **Red** = the metric *increases* as the parameter increases; **blue** = it *decreases*. The **`score`** column is the net effect (higher = better), so a red `score` cell means increasing that parameter helps overall, blue means it hurts. (Most other metrics are lower-is-better, so for those blue = improvement.)

### scenario: atan

![corr grid](corr_grid_atan.png)

## Error-vs-time traces

Per-run timelines: position error (both arms, with tolerance), CBF value (safety, must stay > 0), CLF slack, and command norm. Dashed verticals mark free-traj end / collide start / collide-traj end.

### Best safe runs

**atan:weight_slack_pos=2000.0**

![trace](trace_run_021.png)

**atan:clf_k_gamma1_pos=0.005**

![trace](trace_run_005.png)

**atan:weight_slack_pos=5000.0**

![trace](trace_run_022.png)

**atan:eps_err=0.05**

![trace](trace_run_001.png)

**atan:clf_k_gamma1_rot=0.02**

![trace](trace_run_016.png)

**atan:clf_k_gamma1_pos=0.008**

![trace](trace_run_006.png)

### Unsafe runs (barrier breached)

**atan:eps_err=0.25**

![trace](trace_run_003.png)

**atan:eps_err=0.35**

![trace](trace_run_004.png)

**atan:clf_k_gamma1_pos=0.02**

![trace](trace_run_007.png)

**atan:clf_k_gamma1_pos=0.035**

![trace](trace_run_008.png)

**atan:clf_k_gamma1_rot=0.004**

![trace](trace_run_013.png)

**atan:weight_slack_pos=30000.0**

![trace](trace_run_023.png)


---

Metrics glossary: `pos_rmse` task-space position RMSE [m]; `settle` time to stay within tolerance [s]; `cmd_reversals_per_s` command-derivative sign changes/s (chatter); `cbf_min` minimum collision-barrier value [m] (>0 = safe); `slack_max` peak CLF relaxation (aggressiveness when infeasible); `stall_frac` fraction of time stalled near a constraint.
