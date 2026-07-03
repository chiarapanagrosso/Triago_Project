# QP Controller Tuning Report

- Total runs: **30**
- Safe runs (CBF stayed > 0.0 in the collide phase): **30**
- Unsafe / failed runs: **0**

> Safety is a hard gate: unsafe runs are excluded from the ranking.

![top runs](top_runs.png)

## Best safe combinations

| rank | label | pos_rmse | settle | cmd_reversals_per_s | cbf_min | cmd_reversals_per_s | slack_max | stall_frac | score |
|---|---|---|---|---|---|---|---|---|---|
| 1 | atan:eps_err=0.1312 | 0.295 | - | 21.9 | 0.1116 | 14.92 | 0.03589 | 0 | **0.582** |
| 2 | atan:eps_err=0.1125 | 0.3019 | - | 21.23 | 0.1116 | 16.67 | 0.03369 | 0 | **0.572** |
| 3 | atan:weight_slack_pos=1534.0 | 0.3019 | - | 24.67 | 0.1116 | 16.69 | 0.04101 | 0 | **0.557** |
| 4 | atan:clf_k_gamma1_pos=0.002625 | 0.2976 | - | 22.74 | 0.1116 | 20.83 | 0.03968 | 0 | **0.556** |
| 5 | atan:clf_k_gamma2_pos=975.0 | 0.2881 | - | 28.8 | 0.05407 | 15.48 | 0.03777 | 0 | **0.469** |
| 6 | atan:clf_k_gamma1_rot=0.007 | 0.2838 | - | 28.67 | 0.04954 | 15.86 | 0.03735 | 0 | **0.452** |
| 7 | atan:weight_damping=1.462 | 0.2899 | - | 27.71 | 0.04671 | 16.18 | 0.03769 | 0 | **0.450** |
| 8 | atan:weight_damping=0.7687 | 0.2911 | - | 29.3 | 0.0499 | 16.61 | 0.03778 | 0 | **0.444** |
| 9 | atan:clf_k_gamma2_rot=1294.0 | 0.2886 | - | 28.41 | 0.04725 | 16.7 | 0.03765 | 0 | **0.441** |
| 10 | atan:clf_k_gamma2_pos=1138.0 | 0.29 | - | 29.56 | 0.04564 | 17.3 | 0.03765 | 0 | **0.441** |
| 11 | atan:clf_k_gamma2_rot=1762.0 | 0.2905 | - | 29.88 | 0.04775 | 17.55 | 0.03788 | 0 | **0.440** |
| 12 | atan:clf_k_gamma1_rot=0.009 | 0.2937 | - | 30.17 | 0.04682 | 17.2 | 0.03813 | 0 | **0.439** |
| 13 | atan:baseline | 0.2904 | - | 28.8 | 0.03928 | 17.62 | 0.03759 | 0 | **0.438** |
| 14 | atan:clf_k_gamma1_rot=0.006 | 0.2771 | - | 27.7 | 0.04889 | 16.25 | 0.037 | 0 | **0.438** |
| 15 | atan:clf_k_gamma2_rot=1606.0 | 0.2901 | - | 29.85 | 0.0472 | 17.23 | 0.03789 | 0 | **0.436** |

### Recommended parameters (top-ranked safe run)

```yaml
    clf_gamma_type: atan
    clf_k_gamma1_pos: 0.0045
    clf_k_gamma2_pos: 1300.0
    clf_k_gamma1_rot: 0.008
    clf_k_gamma2_rot: 1450.0
    eps_err: 0.1312
    weight_vel: 5.0
    weight_posture: 1.0
    weight_damping: 1.0
    weight_slack_pos: 2000.0
    weight_slack_rot: 5000.0
```

## Effect of each parameter

Pearson correlation between the parameter value and each metric (computed over that parameter's sweep). "up"/"down" = metric increases/decreases as the parameter increases.

### `clf_k_gamma1_pos`  (scenario: atan)

![effect](effect_atan_clf_k_gamma1_pos.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | down | -1.00 |
| free.settle | - | - |
| collide.cbf_min | down | -0.39 |
| collide.cmd_reversals_per_s | up | 0.78 |
| collide.slack_max | down | -0.81 |
| score | down | -0.57 |

### `clf_k_gamma1_rot`  (scenario: atan)

![effect](effect_atan_clf_k_gamma1_rot.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | up | 0.98 |
| free.settle | - | - |
| collide.cbf_min | down | -0.35 |
| collide.cmd_reversals_per_s | up | 0.80 |
| collide.slack_max | up | 0.99 |
| score | down | -0.71 |

### `clf_k_gamma2_pos`  (scenario: atan)

![effect](effect_atan_clf_k_gamma2_pos.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | up | 0.64 |
| free.settle | - | - |
| collide.cbf_min | down | -0.69 |
| collide.cmd_reversals_per_s | up | 0.75 |
| collide.slack_max | down | -0.50 |
| score | down | -0.96 |

### `clf_k_gamma2_rot`  (scenario: atan)

![effect](effect_atan_clf_k_gamma2_rot.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | up | 0.89 |
| free.settle | - | - |
| collide.cbf_min | up | 0.27 |
| collide.cmd_reversals_per_s | flat | 0.09 |
| collide.slack_max | up | 0.91 |
| score | up | 0.57 |

### `eps_err`  (scenario: atan)

![effect](effect_atan_eps_err.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | down | -1.00 |
| free.settle | - | - |
| collide.cbf_min | down | -0.90 |
| collide.cmd_reversals_per_s | up | 0.85 |
| collide.slack_max | up | 0.99 |
| score | down | -0.94 |

### `weight_damping`  (scenario: atan)

![effect](effect_atan_weight_damping.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | flat | 0.11 |
| free.settle | - | - |
| collide.cbf_min | flat | -0.10 |
| collide.cmd_reversals_per_s | down | -0.72 |
| collide.slack_max | down | -0.36 |
| score | up | 0.64 |

### `weight_slack_pos`  (scenario: atan)

![effect](effect_atan_weight_slack_pos.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | down | -0.99 |
| free.settle | - | - |
| collide.cbf_min | down | -0.38 |
| collide.cmd_reversals_per_s | up | 0.83 |
| collide.slack_max | down | -0.92 |
| score | down | -0.38 |

## Parameter--metric correlation grids

One grid per scenario (e.g. **constant** and **atan**). Each cell = correlation between **increasing that parameter** and each metric within that scenario. **Red** = the metric *increases* as the parameter increases; **blue** = it *decreases*. The **`score`** column is the net effect (higher = better), so a red `score` cell means increasing that parameter helps overall, blue means it hurts. (Most other metrics are lower-is-better, so for those blue = improvement.)

### scenario: atan

![corr grid](corr_grid_atan.png)

## Error-vs-time traces

Per-run timelines: position error (both arms, with tolerance), CBF value (safety, must stay > 0), CLF slack, and command norm. Dashed verticals mark free-traj end / collide start / collide-traj end.

### Best safe runs

**atan:eps_err=0.1312**

![trace](trace_run_002.png)

**atan:eps_err=0.1125**

![trace](trace_run_001.png)

**atan:weight_slack_pos=1534.0**

![trace](trace_run_022.png)

**atan:clf_k_gamma1_pos=0.002625**

![trace](trace_run_006.png)

**atan:clf_k_gamma2_pos=975.0**

![trace](trace_run_009.png)

**atan:clf_k_gamma1_rot=0.007**

![trace](trace_run_014.png)


---

Metrics glossary: `pos_rmse` task-space position RMSE [m]; `settle` time to stay within tolerance [s]; `cmd_reversals_per_s` command-derivative sign changes/s (chatter); `cbf_min` minimum collision-barrier value [m] (>0 = safe); `slack_max` peak CLF relaxation (aggressiveness when infeasible); `stall_frac` fraction of time stalled near a constraint.
