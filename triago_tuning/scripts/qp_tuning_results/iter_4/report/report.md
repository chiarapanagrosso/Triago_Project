# QP Controller Tuning Report

- Total runs: **29**
- Safe runs (CBF stayed > 0.0 in the collide phase): **29**
- Unsafe / failed runs: **0**

> Safety is a hard gate: unsafe runs are excluded from the ranking.

![top runs](top_runs.png)

## Best safe combinations

| rank | label | pos_rmse | settle | cmd_reversals_per_s | cbf_min | cmd_reversals_per_s | slack_max | stall_frac | score |
|---|---|---|---|---|---|---|---|---|---|
| 1 | atan:eps_err=0.1265 | 0.2952 | - | 21.04 | 0.1116 | 15.14 | 0.03517 | 0 | **0.622** |
| 2 | atan:clf_k_gamma2_pos=1260.0 | 0.2938 | - | 22 | 0.1116 | 14.98 | 0.03564 | 0 | **0.619** |
| 3 | atan:clf_k_gamma2_rot=1255.0 | 0.2948 | - | 21.39 | 0.1116 | 15.01 | 0.0356 | 0 | **0.613** |
| 4 | atan:clf_k_gamma2_pos=1219.0 | 0.2954 | - | 21.85 | 0.1116 | 15.16 | 0.03574 | 0 | **0.610** |
| 5 | atan:clf_k_gamma2_rot=1333.0 | 0.294 | - | 21.39 | 0.1116 | 14.87 | 0.03578 | 0 | **0.610** |
| 6 | atan:weight_damping=1.116 | 0.2948 | - | 21.61 | 0.1116 | 14.92 | 0.03573 | 0 | **0.610** |
| 7 | atan:weight_damping=0.8845 | 0.2944 | - | 21.86 | 0.1116 | 15.19 | 0.03577 | 0 | **0.603** |
| 8 | atan:clf_k_gamma2_pos=1381.0 | 0.2944 | - | 21.51 | 0.1116 | 14.95 | 0.03577 | 0 | **0.600** |
| 9 | atan:clf_k_gamma1_pos=0.004031 | 0.2952 | - | 21.82 | 0.1116 | 15.81 | 0.0358 | 0 | **0.600** |
| 10 | atan:weight_damping=1.058 | 0.2962 | - | 21.56 | 0.1116 | 15.02 | 0.03561 | 0 | **0.600** |
| 11 | atan:clf_k_gamma2_rot=1372.0 | 0.2983 | - | 21.9 | 0.1116 | 14.92 | 0.03567 | 0 | **0.597** |
| 12 | atan:weight_damping=0.9422 | 0.2948 | - | 21.46 | 0.1116 | 15.39 | 0.03571 | 0 | **0.596** |
| 13 | atan:eps_err=0.1219 | 0.2981 | - | 20.08 | 0.1116 | 16.3 | 0.03463 | 0 | **0.595** |
| 14 | atan:clf_k_gamma2_rot=1216.0 | 0.294 | - | 20.91 | 0.1116 | 15.1 | 0.03571 | 0 | **0.594** |
| 15 | atan:clf_k_gamma1_rot=0.00775 | 0.2951 | - | 21.58 | 0.1116 | 15.49 | 0.0356 | 0 | **0.589** |

### Recommended parameters (top-ranked safe run)

```yaml
    clf_gamma_type: atan
    clf_k_gamma1_pos: 0.0045
    clf_k_gamma2_pos: 1300.0
    clf_k_gamma1_rot: 0.008
    clf_k_gamma2_rot: 1294.0
    eps_err: 0.1265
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
| free.pos_rmse | down | -0.94 |
| free.settle | - | - |
| collide.cbf_min | down | -0.89 |
| collide.cmd_reversals_per_s | up | 0.58 |
| collide.slack_max | down | -0.80 |
| score | down | -0.88 |

### `clf_k_gamma1_rot`  (scenario: atan)

![effect](effect_atan_clf_k_gamma1_rot.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | up | 0.88 |
| free.settle | - | - |
| collide.cbf_min | up | 0.71 |
| collide.cmd_reversals_per_s | flat | 0.00 |
| collide.slack_max | up | 0.92 |
| score | down | -0.54 |

### `clf_k_gamma2_pos`  (scenario: atan)

![effect](effect_atan_clf_k_gamma2_pos.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | down | -0.39 |
| free.settle | - | - |
| collide.cbf_min | down | -0.71 |
| collide.cmd_reversals_per_s | down | -0.65 |
| collide.slack_max | up | 0.45 |
| score | down | -0.51 |

### `clf_k_gamma2_rot`  (scenario: atan)

![effect](effect_atan_clf_k_gamma2_rot.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | up | 0.66 |
| free.settle | - | - |
| collide.cbf_min | up | 0.29 |
| collide.cmd_reversals_per_s | down | -0.73 |
| collide.slack_max | up | 0.20 |
| score | flat | 0.04 |

### `eps_err`  (scenario: atan)

![effect](effect_atan_eps_err.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | down | -0.94 |
| free.settle | - | - |
| collide.cbf_min | down | -0.71 |
| collide.cmd_reversals_per_s | down | -0.83 |
| collide.slack_max | up | 1.00 |
| score | down | -0.83 |

### `weight_damping`  (scenario: atan)

![effect](effect_atan_weight_damping.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | up | 0.46 |
| free.settle | - | - |
| collide.cbf_min | down | -0.33 |
| collide.cmd_reversals_per_s | down | -0.81 |
| collide.slack_max | down | -0.38 |
| score | up | 0.23 |

### `weight_slack_pos`  (scenario: atan)

![effect](effect_atan_weight_slack_pos.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | down | -1.00 |
| free.settle | - | - |
| collide.cbf_min | down | -0.87 |
| collide.cmd_reversals_per_s | up | 0.29 |
| collide.slack_max | down | -0.99 |
| score | down | -0.52 |

## Parameter--metric correlation grids

One grid per scenario (e.g. **constant** and **atan**). Each cell = correlation between **increasing that parameter** and each metric within that scenario. **Red** = the metric *increases* as the parameter increases; **blue** = it *decreases*. The **`score`** column is the net effect (higher = better), so a red `score` cell means increasing that parameter helps overall, blue means it hurts. (Most other metrics are lower-is-better, so for those blue = improvement.)

### scenario: atan

![corr grid](corr_grid_atan.png)

## Error-vs-time traces

Per-run timelines: position error (both arms, with tolerance), CBF value (safety, must stay > 0), CLF slack, and command norm. Dashed verticals mark free-traj end / collide start / collide-traj end.

### Best safe runs

**atan:eps_err=0.1265**

![trace](trace_run_002.png)

**atan:clf_k_gamma2_pos=1260.0**

![trace](trace_run_010.png)

**atan:clf_k_gamma2_rot=1255.0**

![trace](trace_run_018.png)

**atan:clf_k_gamma2_pos=1219.0**

![trace](trace_run_009.png)

**atan:clf_k_gamma2_rot=1333.0**

![trace](trace_run_019.png)

**atan:weight_damping=1.116**

![trace](trace_run_028.png)


---

Metrics glossary: `pos_rmse` task-space position RMSE [m]; `settle` time to stay within tolerance [s]; `cmd_reversals_per_s` command-derivative sign changes/s (chatter); `cbf_min` minimum collision-barrier value [m] (>0 = safe); `slack_max` peak CLF relaxation (aggressiveness when infeasible); `stall_frac` fraction of time stalled near a constraint.
