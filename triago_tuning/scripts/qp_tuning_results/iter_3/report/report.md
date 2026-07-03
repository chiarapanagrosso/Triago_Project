# QP Controller Tuning Report

- Total runs: **29**
- Safe runs (CBF stayed > 0.0 in the collide phase): **29**
- Unsafe / failed runs: **0**

> Safety is a hard gate: unsafe runs are excluded from the ranking.

![top runs](top_runs.png)

## Best safe combinations

| rank | label | pos_rmse | settle | cmd_reversals_per_s | cbf_min | cmd_reversals_per_s | slack_max | stall_frac | score |
|---|---|---|---|---|---|---|---|---|---|
| 1 | atan:clf_k_gamma2_rot=1294.0 | 0.2933 | - | 21.74 | 0.1116 | 14.91 | 0.03574 | 0 | **0.603** |
| 2 | atan:clf_k_gamma2_rot=1606.0 | 0.295 | - | 22.41 | 0.1116 | 14.88 | 0.03577 | 0 | **0.603** |
| 3 | atan:baseline | 0.294 | - | 22.05 | 0.1116 | 15.06 | 0.03589 | 0 | **0.602** |
| 4 | atan:clf_k_gamma2_rot=1372.0 | 0.2947 | - | 21.58 | 0.1116 | 14.92 | 0.03578 | 0 | **0.596** |
| 5 | atan:clf_k_gamma2_pos=1462.0 | 0.2938 | - | 22.01 | 0.1116 | 15.11 | 0.03591 | 0 | **0.594** |
| 6 | atan:clf_k_gamma1_rot=0.0085 | 0.2972 | - | 22.08 | 0.1116 | 15.26 | 0.03609 | 0 | **0.593** |
| 7 | atan:weight_damping=1.231 | 0.2954 | - | 21.42 | 0.1116 | 14.93 | 0.03586 | 0 | **0.592** |
| 8 | atan:eps_err=0.1125 | 0.3029 | - | 21.3 | 0.1116 | 16.8 | 0.03347 | 0 | **0.592** |
| 9 | atan:clf_k_gamma2_pos=1138.0 | 0.2954 | - | 22.21 | 0.1116 | 14.99 | 0.03595 | 0 | **0.591** |
| 10 | atan:clf_k_gamma2_rot=1528.0 | 0.2935 | - | 21.62 | 0.1116 | 15.15 | 0.03603 | 0 | **0.589** |
| 11 | atan:weight_damping=0.8844 | 0.2937 | - | 21.63 | 0.1116 | 15.27 | 0.03577 | 0 | **0.586** |
| 12 | atan:clf_k_gamma1_rot=0.0075 | 0.2934 | - | 22.09 | 0.1116 | 15.05 | 0.0357 | 0 | **0.585** |
| 13 | atan:weight_damping=1.116 | 0.2949 | - | 22.42 | 0.1116 | 15.18 | 0.03593 | 0 | **0.583** |
| 14 | atan:clf_k_gamma1_rot=0.007 | 0.2913 | - | 20.91 | 0.1116 | 14.9 | 0.03559 | 0 | **0.581** |
| 15 | atan:clf_k_gamma1_pos=0.003562 | 0.3015 | - | 20.38 | 0.1116 | 17.83 | 0.03605 | 0 | **0.579** |

### Recommended parameters (top-ranked safe run)

```yaml
    clf_gamma_type: atan
    clf_k_gamma1_pos: 0.0045
    clf_k_gamma2_pos: 1300.0
    clf_k_gamma1_rot: 0.008
    clf_k_gamma2_rot: 1294.0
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
| free.pos_rmse | down | -0.97 |
| free.settle | - | - |
| collide.cbf_min | down | -0.87 |
| collide.cmd_reversals_per_s | up | 0.31 |
| collide.slack_max | down | -0.52 |
| score | down | -0.72 |

### `clf_k_gamma1_rot`  (scenario: atan)

![effect](effect_atan_clf_k_gamma1_rot.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | up | 0.98 |
| free.settle | - | - |
| collide.cbf_min | up | 0.58 |
| collide.cmd_reversals_per_s | up | 0.98 |
| collide.slack_max | up | 0.98 |
| score | down | -0.25 |

### `clf_k_gamma2_pos`  (scenario: atan)

![effect](effect_atan_clf_k_gamma2_pos.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | down | -0.72 |
| free.settle | - | - |
| collide.cbf_min | up | 0.58 |
| collide.cmd_reversals_per_s | up | 0.66 |
| collide.slack_max | flat | -0.01 |
| score | flat | 0.14 |

### `clf_k_gamma2_rot`  (scenario: atan)

![effect](effect_atan_clf_k_gamma2_rot.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | up | 0.47 |
| free.settle | - | - |
| collide.cbf_min | up | 0.29 |
| collide.cmd_reversals_per_s | up | 0.22 |
| collide.slack_max | up | 0.42 |
| score | down | -0.20 |

### `eps_err`  (scenario: atan)

![effect](effect_atan_eps_err.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | down | -0.98 |
| free.settle | - | - |
| collide.cbf_min | down | -0.82 |
| collide.cmd_reversals_per_s | down | -0.53 |
| collide.slack_max | up | 1.00 |
| score | down | -0.78 |

### `weight_damping`  (scenario: atan)

![effect](effect_atan_weight_damping.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | flat | 0.03 |
| free.settle | - | - |
| collide.cbf_min | up | 0.71 |
| collide.cmd_reversals_per_s | down | -0.72 |
| collide.slack_max | up | 0.74 |
| score | up | 0.70 |

### `weight_slack_pos`  (scenario: atan)

![effect](effect_atan_weight_slack_pos.png)

| metric | trend | corr |
|---|---|---|
| free.pos_rmse | down | -1.00 |
| free.settle | - | - |
| collide.cbf_min | down | -0.66 |
| collide.cmd_reversals_per_s | up | 0.56 |
| collide.slack_max | down | -0.99 |
| score | down | -0.36 |

## Parameter--metric correlation grids

One grid per scenario (e.g. **constant** and **atan**). Each cell = correlation between **increasing that parameter** and each metric within that scenario. **Red** = the metric *increases* as the parameter increases; **blue** = it *decreases*. The **`score`** column is the net effect (higher = better), so a red `score` cell means increasing that parameter helps overall, blue means it hurts. (Most other metrics are lower-is-better, so for those blue = improvement.)

### scenario: atan

![corr grid](corr_grid_atan.png)

## Error-vs-time traces

Per-run timelines: position error (both arms, with tolerance), CBF value (safety, must stay > 0), CLF slack, and command norm. Dashed verticals mark free-traj end / collide start / collide-traj end.

### Best safe runs

**atan:clf_k_gamma2_rot=1294.0**

![trace](trace_run_017.png)

**atan:clf_k_gamma2_rot=1606.0**

![trace](trace_run_020.png)

**atan:baseline**

![trace](trace_run_000.png)

**atan:clf_k_gamma2_rot=1372.0**

![trace](trace_run_018.png)

**atan:clf_k_gamma2_pos=1462.0**

![trace](trace_run_012.png)

**atan:clf_k_gamma1_rot=0.0085**

![trace](trace_run_015.png)


---

Metrics glossary: `pos_rmse` task-space position RMSE [m]; `settle` time to stay within tolerance [s]; `cmd_reversals_per_s` command-derivative sign changes/s (chatter); `cbf_min` minimum collision-barrier value [m] (>0 = safe); `slack_max` peak CLF relaxation (aggressiveness when infeasible); `stall_frac` fraction of time stalled near a constraint.
