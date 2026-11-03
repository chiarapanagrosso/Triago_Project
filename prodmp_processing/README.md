# prodmp_processing

Offline extraction, online rollout, and validation utilities for
Probabilistic Dynamic Movement Primitives (ProDMP) used by the TRIAGo
shared-autonomy stack. This package is the single source of truth for the
ProDMP math (`prodmp_core.ProDMP`): it is used both to train a model from
recorded demonstrations and, at runtime, to compute the learned
trajectory/covariance tables that `shared_autonomy_arbitrator` blends into
the teleoperation command.

## Pipeline overview

```
1. RECORD     data_recorder_node        -> demo_<arm>_*.csv  (per-take demonstrations)
2. EXTRACT    extractor_node            -> <data_dir>/<arm>/<output_filename>_<arm>.npz
                                             (mu_w, sigma_w, y0_nom, g_nom, tau_avg, ...)
3. VALIDATE   scripts/validate_bimanual_prodmp.py
4. GENERALIZE prodmp_reference_generator (+_with_arbitrator_phase)
                 -> rolls out the model online, anchored to the live EE pose
                    and a (possibly grasp-derived) goal
                 -> publishes /prodmp/generalization/<arm>     (latched generalization spec)
                 -> publishes /prodmp/generalization/<arm>     (latched; consumed by
                                                                 shared_autonomy_arbitrator)
                 -> publishes /rviz/prodmp_reference_<arm>     (MarkerArray, live view)
```

Steps 1–3 are run once per demonstrated task, offline, to produce the
`.npz` model. Step 4 runs online, every time the shared-autonomy pipeline is
launched.

## Nodes

| Node (executable) | Source | Purpose |
| --- | --- | --- |
| `data_recorder_node` | `data_recorder_node.py` | Records one arm's end-effector demonstrations to timestamped CSVs. Starts on the first `QpTarget` for the selected arm; stops automatically when the grasp module accepts a GRASP READY action (`GraspStateUpdate.APPROACHING`), or manually via the `~/start_recording` / `~/stop_recording` services. |
| `extractor_node` | `extractor_node.py` | Offline: loads `demo_<arm>_*.csv`, DTW-aligns and barycenter-averages them, fits a ProDMP weight distribution (`mu_w`, `sigma_w`, and the orientation equivalents), and writes the `.npz` model. Falls back to a synthetic dataset if fewer than 3 demo files are found — this is deliberate for the (currently un-recorded) left arm; do not extract for an arm you have not actually recorded. |
| `prodmp_reference_generator` | `prodmp_reference_generator_with_arbitrator_phase.py` (registered under this name; see "Which class actually runs" below) | Online: integrates the learned ProDMP in real time, anchored to the live end-effector pose, and publishes the position/velocity reference, the goal-generalization broadcast, and the RViz view. |
| `validate_bimanual_prodmp.py` | `scripts/validate_bimanual_prodmp.py` | The single validation entry point. Retrains from demonstrations (`--demo-dir`) to judge settings, or checks an already-saved model (`--model`) to judge the file you are about to deploy. `--arm left\|right\|both`; `--core-plots-only` for the routine six figures. Reports reconstruction error vs the DBA barycenter, retained demonstrated detour, terminal speed, tube calibration and coverage. |

### Which class actually runs `prodmp_reference_generator`

There are two closely related classes and the executable name stays the
same across both, so it is worth being explicit:

- `prodmp_reference_generator.py` defines `ProDMPReferenceGenerator`, the
  base online rollout: it delegates all ProDMP math to `prodmp_core.ProDMP`,
  handles the Cai & Liu (2023) spatial/temporal generalization (Eq. 4–6),
  integrates orientation as a parallel rotation-vector system when the model
  has one, and publishes the raw target, the RViz MarkerArray, and the
  goal-generalization broadcast.
- `prodmp_reference_generator_with_arbitrator_phase.py` defines
  `ProDMPReferenceGeneratorWithArbitratorPhase(ProDMPReferenceGenerator)`,
  which is what the `prodmp_reference_generator` executable actually runs
  (see `setup.py`). It adds on top of the base class the option of
  replacing the trained nominal goal with a live, perception-derived top-down
  pre-grasp pose for a configured object (see "Grasp-derived goal" below).

Keep any behavioral change to the base rollout in
`prodmp_reference_generator.py`; keep grasp-goal selection and RViz-only
additions in the `_with_arbitrator_phase` subclass. Do not fork the
rollout math into a second copy — both the arbitrator and the reference
generator must roll out from the *same* `prodmp_core.ProDMP` implementation
or their trajectories will silently diverge.

## The core math (`prodmp_core.py`, `prodmp_extractor.py`)

`prodmp_core.ProDMP` is the shared implementation of:

- the RBF forcing basis and canonical phase `s(t) = exp(-(alpha_s/tau) t)`;
- weight fitting (`solver='lwr'`, paper-exact locally-weighted regression, or
  `'ridge'`);
- the transformation-system rollout
  `tau^2 * y_ddot = K(g - y) - D*tau*y_dot + f(s)` (Eq. 4);
- spatial generalization `f(s) = gamma * R * f_d(s)` (Eq. 5), with
  `gamma = ||g - y0|| / ||g_d - y0_d||` (Eq. 6) and `R` the minimal rotation
  aligning the nominal reach direction to the live one;
- closed-form Gaussian covariance propagation through the (affine-in-weights)
  rollout, used to build the trajectory-distribution tables `mu_t`/`Sigma_t`
  that both the RViz tube and `shared_autonomy_arbitrator`'s confidence
  computation consume.

`prodmp_extractor.py` implements offline extraction: demonstration loading,
leading-dwell trimming, DTW alignment, DBA barycenter averaging, weight
fitting per demonstration, and the quaternion helpers
(`_quat_multiply`, `_quat_conjugate`, `_quat_to_rotvec`,
`rotvec_to_quaternion`, `rotvec_rate_to_angular_velocity`) used everywhere
orientation is expressed as a rotation vector relative to `q0_nom`.

`shared_autonomy_arbitrator` imports both modules directly as a library —
it does not reimplement or copy any of this math.

## Mean trajectory and covariance are different questions

For each DTW-aligned and padded demonstration, the extractor fits a DMP weight
vector

\[
w_i \in \mathbb{R}^{D \times K}, \qquad i=1,\ldots,M,
\]

where \(D=3\) Cartesian dimensions and \(K\) is the number of basis functions.

The DBA barycenter gives a nominal geometric trajectory

\[
y_{DBA}(s),
\]

and fitting a DMP to this barycenter gives the nominal weight matrix

\[
\mu_w^{DBA} = \operatorname{Encode}(y_{DBA}).
\]

This nominal weight is the trajectory that the autonomous ProDMP reference is
intended to reproduce. In other words, the primal or nominal shared-autonomy
reference is

\[
y_{nom}(s) = y(s; \mu_w^{DBA}).
\]

The empirical arithmetic mean of the aligned demonstration weights is instead

\[
\bar{w} = \frac{1}{M}\sum_{i=1}^{M} w_i.
\]

These two weight means answer different questions:

- \(\mu_w^{DBA}\) is the DMP encoding of the geometric DBA template.
- \(\bar{w}\) is the maximum-likelihood mean of the fitted weight vectors.

They may be close in trajectory space even when they are not close in weight
space, because DMP weights can be redundant or ill-conditioned.

### Two covariance modes

The extractor supports two covariance-centering modes and can compute both for
validation (`covariance_center: "sample" | "dba" | "both"`).

**Sample-centered covariance**

\[
\Sigma_w^{sample}
=
\frac{1}{M-1}
\sum_{i=1}^{M}
(w_i - \bar{w})(w_i - \bar{w})^T.
\]

This answers: *how different are the aligned demonstrated shapes from each
other?* It is the standard sample covariance of the fitted demonstration
weights.

**DBA-centered covariance**

\[
\Sigma_w^{DBA}
=
\frac{1}{M-1}
\sum_{i=1}^{M}
(w_i - \mu_w^{DBA})(w_i - \mu_w^{DBA})^T.
\]

This answers: *how different are the aligned demonstrated shapes from the
nominal DBA shape?* It is not the unbiased sample covariance around the
empirical weight mean; it is a covariance-like second moment around the
exact nominal trajectory that is used as the autonomous reference.

### Interpretation for shared autonomy

The desired confidence region is not only the variability of demonstrations
among themselves; it is the allowed region around the nominal DBA reference
`y_nom(s)` that the ProDMP reference generator actually rolls out and that
`shared_autonomy_arbitrator` guides toward. The intended behavior is:

- If demonstrations agree closely with the DBA trajectory at a phase `s`,
  the covariance tube should be narrow and the operator should be strongly
  guided toward the nominal motion.
- If demonstrations differ significantly from the DBA trajectory at a phase
  `s`, the tube should be wider and the operator should have more freedom.

Under this interpretation, `Sigma_w^DBA` is the more direct choice, because
`Sigma_w^sample` measures spread around `w_bar`, not necessarily around the
commanded reference `mu_w^DBA`:

\[
\frac{1}{M-1}\sum_i (w_i - \mu_w^{DBA})(w_i - \mu_w^{DBA})^T
=
\underbrace{\frac{1}{M-1}\sum_i (w_i - \bar{w})(w_i - \bar{w})^T}_{\text{demo spread around empirical mean}}
+
\underbrace{\frac{M}{M-1}(\bar{w}-\mu_w^{DBA})(\bar{w}-\mu_w^{DBA})^T}_{\text{offset of demo cloud from DBA reference}}.
\]

So `Sigma_w^DBA` contains both the spread of the aligned demonstrations *and*
the offset between the empirical demo-weight mean and the DBA nominal
weight — meaningful extra uncertainty when the demonstrations do not agree
with the chosen DBA reference.

### Practical observation from validation

```bash
python3 prodmp_processing/scripts/validate_bimanual_prodmp.py --plot --covariance-center both
```

produces, among others,
`prodmp_bimanual_<arm>_covariance_modes_position_phase.png` and
`prodmp_bimanual_<arm>_covariance_modes_heatmap.png`. In the current
real-data validation the two covariance modes were similar, suggesting the
DBA reference is not far from the empirical demonstration-weight cloud.

### Recommended usage

- `covariance_center: "dba"` (the current default) for the shared-autonomy
  objective above — the tube describes freedom around the nominal DBA
  trajectory used as the autonomous reference.
- `covariance_center: "both"` when validating, tuning, or comparing the two
  interpretations.
- `covariance_center: "sample"` when the goal is a purely statistical
  estimate of shape variability among the aligned demonstration weights,
  independent of the selected DBA nominal.

## Running it

### 1. Record demonstrations (per arm)

```bash
ros2 run prodmp_processing data_recorder_node --ros-args \
    -p arm:=right -p output_dir:=/path/to/demos
```

Recording starts on the first `QpTarget` published for the selected arm
(typically while teleoperating) and stops automatically when the grasp
module accepts a GRASP READY action. Restart the node for the next take.

### 2. Extract the model

```bash
ros2 run prodmp_processing extractor_node --ros-args \
    -p arm:=right -p demo_dir:=/path/to/demos
```

Defaults for every parameter come from `config/prodmp_params.yaml`'s
`prodmp_offline_extractor` section (merged with the `shared_prodmp_params`
YAML anchor). This writes
`<data_dir>/<arm>/<output_filename>_<arm>.npz`.

### 3. Validate

```bash
cd prodmp_processing/scripts
# check the model you are about to deploy
python3 validate_bimanual_prodmp.py --arm right \
    --model <data_dir>/right/prodmp_extracted_data_right.npz \
    --out-dir /tmp/prodmp_validation --plot --core-plots-only
```

### 4. Launch the online reference generator

```bash
ros2 launch prodmp_processing prodmp_reference.launch.py arm:=right
```

Normally this is started for you by
`triago_teleop_arms/launch/teleop_arms_sim.launch.py` (or
`teleop_arms_robot.launch.py`) with `mode:=shared`, alongside
`target_manager` and `shared_autonomy_arbitrator` — see
`triago_teleop_arms`'s README.

Key launch arguments:

| Argument | Default | Purpose |
| --- | --- | --- |
| `arm` | `right` | Which arm to drive (only `right` has recorded demonstrations today). |
| `both_arms` | `false` | Also start a second generator for the left arm. |
| `rviz_line_alpha` | `0.3` | Opacity (0-1) of the learned-trajectory line in RViz. |
| `rviz_tube_alpha` | `0.05` | Opacity (0-1) of each translucent sphere of the uncertainty tube. |
| `rviz_show_tube` | `false` | Draw the variance tube. Hidden for now. |
| `rviz_arrow_count` | `6` | Orientation arrows along the learned path (was 5-20, by path length). |
| `use_sim_time` | `true` | Must match the QP controller / `target_manager` / arbitrator clock policy. |
| `top_down_pregrasp_distance_m` | `0.07` | Forwarded to `grasp_goal.top_down_pregrasp_distance_m`; keep this equal to `triago_teleop_arms`'s `grasp_module.top_down_pregrasp_distance_m` (single source of truth — see below). |
| `pregrasp_distance_m` | `0.10` | Forwarded to `grasp_goal.pregrasp_distance_m`; keep this equal to `triago_teleop_arms`'s `grasp_module.pregrasp_distance_m` (single source of truth — see below). |

### Perception-derived box goal

With `grasp_goal.enabled: true`, the reference generator waits for a
converged canonical `PerceivedScene` on `grasp_goal.scene_topic`
(`/perception/world_snapshot`). It selects exactly one graspable
`SHAPE_BOX`, computes a top-down pre-grasp from its detected pose and full
dimensions using `DiscreteBoxGraspSolver`, and uses that pose as the ProDMP
goal instead of the trained nominal `g_nom`. The real launch uses
`pick_selection_mode:=single_box` because RGB-D `object_<id>` track IDs can
change between trials. The simulation launch and the standalone ProDMP
launch default use
`pick_selection_mode:=object_id pick_object_id:=black_box`, preserving its
deterministic world-specific target. Both modes consume the canonical scene;
neither depends on SDF geometry or `/model_states` inside the ProDMP.

`DiscreteBoxGraspSolver.solve()` returns 8 lateral candidates (4 faces × 2
Z-signs) followed by 4 top-down candidates; `grasp_goal.top_down_candidate_index`
selects among the *top-down* ones only (indices 8–11 of the full list).

**Pregrasp distances have one source of truth.** They are configured in
`triago_teleop_arms`'s teleop config (`grasp_module.pregrasp_distance_m`,
`grasp_module.top_down_pregrasp_distance_m`) because that is what the grasp
module itself uses to execute the grasp. `teleop_arms_sim.launch.py` forwards
`top_down_pregrasp_distance_m` down to this package's launch file, which
overrides the `grasp_goal.top_down_pregrasp_distance_m` parameter — do not
edit the value in `prodmp_params.yaml` and expect it to take effect when
launched through the teleop stack; edit it at the teleop config level (or
override the launch argument) instead.

## Configuration (`config/prodmp_params.yaml`)

One file, one `shared_prodmp_params` YAML anchor merged into three
`ros__parameters` sections (`prodmp_offline_extractor`,
`prodmp_reference_generator`, `prodmp_data_recorder`) so the model
hyperparameters (`alpha_z`, `alpha_s`, `num_basis`, `basis_width`, `dt`,
`data_dir`, `output_filename`, `arm`) are declared once and always agree
between extraction and rollout.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `alpha_z`, `alpha_s`, `num_basis`, `basis_width`, `dt` | `30.0`, `4.0`, `700`, `1.0`, `0.1` | ProDMP model hyperparameters; must be identical between extraction and every consumer (reference generator, arbitrator). Re-run `scripts/tune_prodmp_params.py` if the task duration changes significantly. |
| `weight_reg`, `lwr_reg` | `1e-2`, `1e-1` | Weight-fitting regularization (ridge L2 penalty, or LWR kernel-support floor). |
| `cov_shrinkage`, `cov_floor` | `0.1`, `1e-8` | Covariance shrinkage toward `(trace(S)/K) I`, plus a numerical floor. |
| `covariance_center` | `"dba"` | See "Two covariance modes" above. |
| `data_dir`, `output_filename`, `arm` | — | Model file location, `<data_dir>/<arm>/<output_filename>_<arm>.npz`. |
| `solver` (extractor only) | `"lwr"` | `"lwr"` (paper-exact) or `"ridge"`. |
| `demo_dir` (extractor only) | `""` | Demonstration CSV folder; empty defaults to `<data_dir>/bimanual_demos`. |
| `trim_dwell`, `dwell_speed_threshold`, `dwell_min_hold` (extractor only) | `true`, `0.005`, `0.15` | Trims the variable-length leading static segment before DTW/DBA. |
| `use_nominal_goal` (reference generator only) | `false` | `false` + `goal_position`/`goal_orientation` generalizes to a new pose; `true` reproduces the trained nominal. Overridden by `grasp_goal.*` when the grasp-derived goal is enabled. |
| `temporal_scaling_with_gamma` (reference generator only) | `false` | Scale `tau` by the spatial scaling factor `gamma`. |
| `publish_rviz`, `rviz_*` (reference generator only) | `true`, ... | Controls the `/rviz/prodmp_reference_<arm>` MarkerArray: rate, tube sample count, tube width in sigmas, orientation arrows, and the arbitrator phase-gripper marker. |
| `grasp_goal.*` (reference generator only) | see above | Grasp-derived goal selection; see "Grasp-derived goal" above. |

## Data layout

```
<data_dir>/
  <arm>/
    <output_filename>_<arm>.npz    # mu_w, sigma_w, y0_nom, g_nom, tau_avg,
                                    # mu_w_ori, sigma_w_ori, q0_nom, g_ori_nom
                                    # (orientation keys optional)
  bimanual_demos/                  # default demo_dir if not overridden
    demo_<arm>_<timestamp>.csv
```

## Diagnostic / offline scripts (`scripts/`)

| Script | Purpose |
| --- | --- |
| `validate_bimanual_prodmp.py` | Compares covariance-centering modes; the source of the plots referenced above. |
| `diagnose_forcing_variance.py` | Inspects per-basis forcing-term variance to spot ill-conditioned regions of the model. |
| `sweep_weight_regularization.py` | Sweeps `weight_reg`/`lwr_reg` to find a stable fitting regularization before tuning covariance shrinkage. |
| `tune_prodmp_params.py` | Helper for re-tuning `num_basis`/`basis_width`/`alpha_s` when the demonstrated task duration changes. |

## Design boundary

- All ProDMP math lives in `prodmp_core.py`; every consumer (offline
  extraction, the reference generator, `shared_autonomy_arbitrator`) imports
  it rather than reimplementing any part of the rollout, basis functions, or
  covariance propagation.
- Grasp-*execution* parameters (pregrasp distances, approach/lift durations,
  timeouts) belong to `triago_teleop_arms`'s grasp module; this package only
  ever *reads* the pregrasp distance it needs for goal selection, forwarded
  through the launch chain — see "Grasp-derived goal" above.
- Only the right arm has recorded demonstrations today. The extractor's
  synthetic-dataset fallback exists to keep the launch graph runnable for
  the left arm during development; it must never be relied on for anything
  that needs a real, trained trajectory.
