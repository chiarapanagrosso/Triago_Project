# shared_autonomy_arbitrator

Confidence-based shared-autonomy arbitration for the TRIAGo teleoperation
stack. This node sits between the operator's teleoperation input and the QP
controller: it blends the human's twist with an assistive spring toward a
learned ProDMP trajectory, weighted by how confident the robot and the human
each are at the current point on the path.

It depends on `prodmp_processing` for the ProDMP trajectory-distribution math
(`prodmp_core.ProDMP`) and for the live, goal-generalized path broadcast by
`prodmp_reference_generator`. It does **not** duplicate that math; it imports
it as a library.

## Where it sits in the pipeline

```
Haption / joypad / keyboard / RViz device
        |
        v
target_manager (triago_teleop_arms, teleop.mode='shared')
        |  publishes pose+twist on /teleop/target_state/<arm>
        v
shared_autonomy_arbitrator  <-- this package
        |  reads the generalized path from prodmp_reference_generator
        |  (prodmp_processing) via /prodmp/generalization/<arm>
        |  publishes the blended reference on /qp/target_state/<arm>
        v
triago_qp_controller
```

`target_manager` must be running with `teleop.mode='shared'` (see
`triago_teleop_arms`'s README) and `prodmp_reference_generator`
(`prodmp_processing`) must be running for the same arm, since the arbitrator's
trajectory tables are only built once the goal-generalization broadcast
arrives.

## The arbitration law

Per tick, at `rate_hz`, the node maintains a single reference `x_ref`
(pose + twist) that is the only thing published to the QP:

1. **`user_twist`** — the operator's twist, read directly from
   `/teleop/target_state/<arm>`. Because `target_manager` re-anchors its
   integration on the arbitrator's own output (`teleop.reanchor_blended`),
   this twist is already expressed relative to the current `x_ref`.
2. **`x_near`** — the nearest point on the learned path (`mu_t`) to `x_ref`,
   found by a windowed nearest-point search (see "Why the search is
   windowed" below).
3. **`assistive_twist`** — a spring toward a point a little *ahead* of
   `x_near` on the path (`x_target = mu_t[j* + lookahead_steps]`), so the
   assistance has a forward component instead of being purely a cross-track
   correction:
   ```
   assistive_twist = spring_gain * (x_target - x_ref)
   ```
4. **`alpha`** — the authority weight, from the paper's adaptive
   authority-allocation law, evaluated at the nearest point `j*`:
   ```
   C_R  = -log(trace(Sigma[j*]))          # robot confidence (tight tube -> high)
   C_H  = exp(-M_Da / q)                  # human confidence (on-path -> high)
   C_Rs = scale(C_R) in [-10, 10]
   C_Hs = 0.5 * (1 - C_H)                 # in [0, 0.5]
   alpha = min(0.5 * sigmoid(C_Rs) + C_Hs, alpha_max)
   ```
   `M_Da` is a running average of the Mahalanobis distance of `x_ref` from
   `N(mu_t[j*], Sigma_t[j*])`, floored (`sigma_floor_m`/`sigma_floor_rad`) so
   a razor-thin covariance at the trajectory boundaries cannot make the
   distance explode on a physically unavoidable tracking error.
5. **Blend and integrate**:
   ```
   v_blend = (1 - alpha) * user_twist + alpha * assistive_twist
   x_ref  += v_blend * dt
   ```
   The QP receives `x_ref` and `v_blend` together, as a `QpTarget`.

This runs as **two independent channels**: a linear (position, meters) and
an angular (orientation, rotation-vector) channel. Both use the *same*
nearest-point index `j*` (found from position only — see
`orientation_weight` below) but compute their own `alpha`, spring, and
blend. If the loaded model has no orientation data, the angular channel is a
pass-through of the operator's angular command (`alpha_ang = 0`).

When the operator is idle (device speed below `human_velocity_deadband`, or
no message within `human_input_timeout_s`), `alpha = 0` and `user_twist = 0`:
the reference freezes exactly where it is. The assistance never moves the
arm on its own.

### `guidance_mode`

Set from the launch file (or automatically by `triago_teleop_arms`'s
`condition:=C|CF|CB|CFB` selector), this selects what `x_ref` integrates and
whether it reaches the QP:

| Mode | `x_ref` integrates | Sent to QP |
| --- | --- | --- |
| `blending_only` (default) | `v_blend` | yes |
| `haptic_only` | `user_twist` only (pure teleop reference) | yes (unblended) |
| `haptic_and_blending` | `v_blend` | yes |

`guidance_mode` controls whether the QP's *executed reference* is human-only
or blended (the "B" axis of `haption_force_manager`'s C/CF/CB/CFB
experiment). It is independent of whether the operator *feels* explicit
haptic guidance (the "F" axis) -- see "Haptic guidance publishers" below.

## Haptic guidance publishers (for `haption_force_manager`)

Regardless of `guidance_mode`, this node ALSO publishes the assistive
target and twist it already computes internally for blending, so
`haption_force_manager`'s `ClutchSharedAutonomyStrategy` can render an
explicit haptic guidance force (W_guide) from the SAME source of truth --
no second ProDMP policy is computed anywhere:

| Topic | Type | Contents |
| --- | --- | --- |
| `/arbitrator/guidance_target/<arm>` | `triago_qp_msgs/QpTarget` | `pose` = the look-ahead attractor `mu_t[j_target]` (position) + look-ahead orientation; `twist` = `assist_lin`/`assist_ang`, the SAME assistive velocity used for `v_blend`; `duration` = the current generalized trajectory's `tau`. |
| `/arbitrator/<arm>/guidance_stiffness_scale_lin` | `geometry_msgs/Vector3` | Per-axis linear stiffness scale in `[0, 1]`, from the covariance at `j_target`. Namespaced per arm so two simultaneous instances (left + right) cannot clobber each other's value (see `haption_force_manager`'s `ClutchSharedAutonomyStrategy::ArmData`, which now subscribes to both arms' topics separately). |
| `/arbitrator/<arm>/guidance_stiffness_scale_ang` | `geometry_msgs/Vector3` | Per-axis angular stiffness scale in `[0, 1]`. Zero when no orientation model is loaded. Same per-arm namespacing as above. |

The covariance-to-stiffness mapping is:

```
scale_i = clamp(sigma_ref^2 / (sigma_ref^2 + variance_i), 0, 1)
```

where `variance_i` is the per-axis variance at `j_target` and `sigma_ref`
(`guidance_stiffness_sigma_ref_m` / `_rad`) is the reference std at which the
scale crosses 0.5. Small variance (demos agreed tightly) -> scale near 1
(firm guidance); large variance (demos varied) -> scale near 0 (compliant).

**Startup / invalid-state behavior:** nothing is published on any of these
three topics until the trajectory tables are built (first goal-generalization
broadcast received); nothing is published while this arm is inactive
(dual-arm switching) or while a grasp is `APPROACHING`/`ATTACHED` on this arm
(the same pass-through conditions that also skip the blended-reference
publish -- see "Pausing arbitration for full autonomy" below). This means the
guidance topics simply go stale in those states, which
`haption_force_manager` already handles safely by degrading to sync-only
feedback (see that package's README/CONTEXT.md). When no orientation model
is loaded, the angular assist and angular stiffness scale are both
explicitly published as zero (not merely left stale), so a haptic renderer
with torque enabled still receives a well-defined signal.

### Why the search is windowed, and why orientation is excluded from it

Two properties of the "nearest point on the path" search matter a lot in
practice and are worth understanding before tuning:

- **The search is windowed around the previous index**
  (`nearest_search_window`), not global. A global nearest-point search is
  non-monotone: whenever `x_ref` happens to be geometrically closest to the
  trajectory's *start* (or to its converged *goal tail* — see below), `j*`
  snaps there, and the look-ahead spring then drags `x_ref` toward that
  point. Restricting the search to a window around the last known index
  makes `j*` track the operator locally and prevents this.
- **The search also excludes the settle tail.** A generalized trajectory
  table spans `tau + settle`, and the settle portion (often hundreds of
  samples) is the DMP sitting converged at the goal — a large cluster of
  near-identical points. If `x_ref` is anywhere near the goal, those points
  are all ~equidistant, the windowed `argmin` degenerates, and `j*` can run
  away through the whole window every tick. `settle_motion_tol_m` marks
  where the path stops moving; only the *active* portion before that point
  participates in the search.
- **`orientation_weight` defaults to `0.0` (position-only nearest point).**
  Position distance is on the order of `1e-3 m^2`; a large orientation
  change is several `rad^2`. Any non-zero weight lets orientation dominate
  the search by orders of magnitude, so `j*` ends up tracking wherever the
  wrist orientation best matches — which can be a completely different part
  of the path from where the end-effector actually is. The "nearest point on
  the path" is a geometric statement about position; the orientation *at*
  that index is what drives the angular spring and confidence, but it should
  not decide *which* index that is. Only raise this (to a small value, e.g.
  `1e-3`) if the position-only path self-intersects and needs orientation to
  disambiguate.
- **`phase_forward_only`** (default `false`) optionally clamps `j*` to be
  monotone non-decreasing, for a hard guarantee that the assist target never
  rewinds. With the settle-tail exclusion above, bidirectional tracking
  (`false`) is safe and lets the assistance follow the operator both ways
  along the path.

### Pausing arbitration for full autonomy (grasping)

The grasp state machine in `triago_teleop_arms` (`GraspModuleManager`) runs
in full autonomy: it claims an arm from `target_manager` and drives its own
approach/insert/lift trajectory. The arbitrator must not blend that
trajectory with the spring. It subscribes to
`/grasp_module/grasp_state` (`triago_cbf_msgs/GraspStateUpdate`) and, while
the phase for its arm is `APPROACHING` or `ATTACHED`, passes the teleop
target straight through to the QP with no blending at all. When the grasp
finishes or releases, `x_ref` is reseeded from the current end-effector pose
and arbitration resumes.

The same pass-through applies when this arm is not the `active_arm`
reported on `virtuose/active_arm` (dual-arm Haption switching).

## Topics

| Topic | Type | Direction | Notes |
| --- | --- | --- | --- |
| `ee_state_topic` (`/qp_debug/ee_real`) | `triago_qp_msgs/QpState` | in | Used only to seed `x_ref` (and to reseed after a grasp or a new generalization); not used by the search or confidence. |
| `human_target_topic` (`/teleop/target_state/<arm>`) | `triago_qp_msgs/QpTarget` | in | Only the twist is consumed, as `user_twist`. |
| `active_arm_topic` (`virtuose/active_arm`) | `std_msgs/String` | in | Dual-arm Haption switching; pass-through when this arm is inactive. |
| `/grasp_module/grasp_state` | `triago_cbf_msgs/GraspStateUpdate` | in | Pauses arbitration during `APPROACHING`/`ATTACHED`. |
| `generalization_topic` (`/prodmp/generalization/<arm>`) | `std_msgs/Float64MultiArray`, latched | in | Resolved start/goal/orientation-goal/tau from `prodmp_reference_generator`; the arbitration loop no-ops until this arrives. |
| `blended_target_topic` (`/qp/target_state/<arm>`) | `triago_qp_msgs/QpTarget` | out | The only publisher on this topic while `teleop.mode='shared'` is active. |
| `/arbitrator/guidance_target/<arm>` | `triago_qp_msgs/QpTarget` | out | Explicit haptic guidance contract for `haption_force_manager` -- see "Haptic guidance publishers" below. |
| `/arbitrator/guidance_stiffness_scale_{lin,ang}` | `geometry_msgs/Vector3` | out | Per-axis covariance-derived guidance stiffness scale in `[0,1]`. |
| `/rviz/arbitrator_<arm>` | `visualization_msgs/MarkerArray` | out | Debug view — see below. |
| `/arbitrator/alpha_{lin,ang}`, `/arbitrator/C_{R,H}{,s}_{lin,ang}`, `/arbitrator/j_star`, `/arbitrator/confidence_debug_{lin,ang}` | `std_msgs/Float64`, `Float64MultiArray` | out | Diagnostics, consumed by the live plotters below. |

## RViz debug view (`/rviz/arbitrator_<arm>`)

Add a `MarkerArray` display on this topic to see the arbitration state
directly:

- A **yellow** translucent gripper at `x_ref` — the reference actually sent
  to the QP.
- A **blue/green** translucent gripper at `x_target` — the look-ahead
  attractor the assistive spring pulls toward.
- A **cyan arrow** from `x_ref` to `x_target` — the assist direction and, by
  its length, magnitude. It is short/zero whenever `x_ref` is already on
  the path; it lengthens as the operator deviates.

## Running it

Normally started together with `target_manager` (shared mode) and
`prodmp_reference_generator` via `triago_teleop_arms`'s
`teleop_arms_sim.launch.py` / `teleop_arms_robot.launch.py` with `mode:=shared`:

```bash
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py \
    strategy:=joypad mode:=shared guidance_mode:=blending_only
```

To start it standalone (e.g. against an already-running teleop + reference
generator):

```bash
ros2 launch shared_autonomy_arbitrator arbitrator.launch.py \
    guidance_mode:=blending_only use_sim_time:=true
```

Key launch arguments:

| Argument | Default | Purpose |
| --- | --- | --- |
| `params_file` | `config/arbitrator_params.yaml` | Full parameter file. |
| `guidance_mode` | `blending_only` | See table above. |
| `use_sim_time` | `true` | Must match the QP controller and `target_manager`; all four timer-driven nodes in the pipeline need the same clock or they desynchronize at simulation RTF != 1. |

## Key parameters (`config/arbitrator_params.yaml`)

| Parameter | Default | Meaning |
| --- | --- | --- |
| `data_dir`, `output_filename`, `arm` | — | Locate `<data_dir>/<arm>/<output_filename>_<arm>.npz`, the model written by `prodmp_processing`'s extractor. `alpha_z`/`alpha_s`/`num_basis`/`basis_width`/`dt` must match the values used to train it. |
| `rate_hz` | `200.0` | Arbitration loop rate. |
| `human_velocity_deadband` | `0.005` | Below this speed [m/s or rad/s] the operator counts as idle. |
| `human_input_timeout_s` | `0.2` | Stale teleop input is treated as idle. |
| `spring_gain_lin`, `spring_gain_ang` | `3.0` | Assistive spring gain [1/s]. |
| `lookahead_steps` | `20` | How far ahead of the nearest point the spring targets, in trajectory samples. `0` = pure cross-track spring with no forward pull. |
| `nearest_search_window` | `20` | Half-width of the windowed nearest-point search, in samples. |
| `settle_motion_tol_m` | `0.0001` | Per-sample motion below this marks the trajectory as converged; the settle tail beyond it is excluded from the search. |
| `phase_forward_only` | `false` | Clamp `j*` monotone non-decreasing. |
| `orientation_weight` | `0.0` | Weight of the orientation term in the nearest-point search. Keep at `0.0` (see above). |
| `q_lin`, `q_ang` | `15.0` | Mahalanobis-distance scale in `C_H = exp(-M_Da/q)`. |
| `T_f` | `20` | Running-average window (ticks) for `M_Da`. |
| `sigma_floor_m`, `sigma_floor_rad` | `0.01`, `0.175` | Minimum trusted covariance tube width, applied before the Mahalanobis distance. |
| `auto_calibrate_cr_bounds` | `true` | Rebuild `C_R_{lin,ang}_{min,max}` from the actual per-trajectory range of `C_R` on every generalization; disable to use the manual `C_R_*_min/max` values instead. |
| `alpha_max` | `0.8` | Hard cap on robot authority; the operator always keeps at least `1 - alpha_max`. |
| `guidance_mode` | `blending_only` | See table above. |
| `guidance_stiffness_sigma_ref_m`, `_rad` | `0.02`, `0.2618` | Reference std [m/rad] at which the guidance stiffness scale crosses 0.5 -- see "Haptic guidance publishers" above. |

## Live plotters

Several diagnostic plotters are installed as executables (built on top of
the topics above):

```bash
ros2 run shared_autonomy_arbitrator live_plotter_shared_autonomy --arm right --data-dir ~/prodmp_data
ros2 run shared_autonomy_arbitrator live_plotter_confidence_stiffness
ros2 run shared_autonomy_arbitrator live_plotter_canonical_phase
ros2 run shared_autonomy_arbitrator live_plotter_torque_diagnostic
ros2 run shared_autonomy_arbitrator live_plotter_blending_validation
ros2 run shared_autonomy_arbitrator live_plotter_confidence_debug
```

`live_plotter_shared_autonomy` reconstructs the goal-generalized trajectory
distribution and shows, side by side: the mean position/orientation
trajectory with its ±2σ envelope and the live `x_ref`/EE/phase markers on
it; the scaled robot confidence `C_Rs` (position + orientation) on its
`[-10, 10]` scale; the scaled human confidence `C_Hs` on its `[0, 0.5]`
scale; and the `alpha_lin`/`alpha_ang` authority bars.

## Design notes / boundaries

- This package only ever *reads* the ProDMP model and the generalized-path
  broadcast; the model is trained and the path is generalized entirely in
  `prodmp_processing`. Keep it that way — do not duplicate the ProDMP math
  here.
- The node is written for one arm per process (`arm` parameter); for two
  arms, launch two instances (as `teleop_arms_sim.launch.py` does when
  `both_arms:=true` is set on the reference-generator side).
- All grasp-specific parameters (pregrasp distances, etc.) live in
  `triago_teleop_arms`'s config and are passed down through the launch
  chain to `prodmp_processing`; this package should never hold its own copy
  of a grasp parameter.
