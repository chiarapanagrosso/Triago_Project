# Context: `feature/shared-autonomy-arbitrator`

> Living working-doc for Kiro + the developer. Keep this updated as we implement.
> Branch: `feature/shared-autonomy-arbitrator` (open PR
> [#1](https://github.com/chiarapanagrosso/Triago_Project/pull/1) — "Shared-autonomy
> arbitrator + ProDMP bimanual validation"). HEAD at analysis time: `992c809`.
> Repo root in sandbox: `/projects/sandbox/Triago_Project`.

_Last updated: 2026-07-08 (initial analysis)._

---

## 0. TL;DR

This branch adds a **shared-autonomy arbitration layer** for the bimanual TIAGo
teleoperation stack. A human teleoperates via a Haption device; a learned
**ProDMP** trajectory distribution provides an autonomous reference. The new
`shared_autonomy_arbitrator` node blends the two based on **confidence** and
renders **covariance-scaled haptic guidance** on the handle. It sits between the
teleop `target_manager` and the QP controller.

```
Haption device ─▶ target_manager (teleop.mode='shared')
                     │  publishes QpTarget(pose+twist)
                     ▼
              /teleop/target_state/<arm>
                     │
                     ▼
        ┌───────────────────────────────┐        /arbitrator/guidance_target/<arm> (QpTarget)
        │  shared_autonomy_arbitrator    │───────▶ + gain_lin/ang + stiffness_scale_lin/ang
        │  (ProDMP dist + confidence)    │        ──▶ haption_force_manager
        └───────────────────────────────┘             TrajectoryGuidanceStrategy (handle force)
                     │
                     ▼
              /qp/target_state/<arm>  ──▶ QP controller (triago_qp_controller)
```

**Environment caveat:** the sandbox has **no ROS 2 / colcon / Gazebo**, so we
**cannot build the C++ packages or run any node here**. Validate on the ROS 2
machine. Pure-Python logic can be unit-tested with `py_compile` / offline
scripts only.

**Git caveat:** direct `git fetch`/`pull` is blocked (gateway needs `AuthToken`).
Use the GitHub power tools (`pull_repository`, `push_to_remote`, etc.). The
shallow `main` clone shares **no merge-base** with this branch, so
`git diff main...HEAD` does not work.

---

## 1. Package under development: `shared_autonomy_arbitrator`

**Build type:** `ament_python` (note: PR #1's original text said `ament_cmake`
with gtest — the package was since rewritten to Python).

```
shared_autonomy_arbitrator/
├── package.xml                     # deps: rclpy, geometry_msgs, std_msgs,
│                                   #       triago_qp_msgs, prodmp_processing
├── setup.py                        # entry points (see below)
├── setup.cfg
├── config/
│   └── arbitrator_params.yaml      # ALL node params (loaded via --params-file)
├── launch/
│   ├── arbitrator.launch.py                    # launches arbitrator_node
│   ├── live_plotter_canonical_phase.launch.py
│   └── live_plotter_confidence_stiffness.launch.py
├── resource/shared_autonomy_arbitrator
├── scripts/                        # standalone plotters (installed to share/)
│   ├── live_plotter_arbitration_orientation.py
│   ├── live_plotter_arbitration_position.py
│   └── live_plotter_shared_autonomy.py
└── shared_autonomy_arbitrator/
    ├── __init__.py
    ├── arbitrator_node.py                  # ★ CORE, ~1453 lines
    ├── live_plotter_canonical_phase.py
    ├── live_plotter_confidence_stiffness.py
    └── live_plotter_shared_autonomy.py
```

**Console entry points (`setup.py`):**
`arbitrator_node`, `live_plotter_shared_autonomy`,
`live_plotter_confidence_stiffness`, `live_plotter_canonical_phase`.

---

## 2. Core node: `arbitrator_node.py` → `class SharedAutonomyArbitrator(Node)`

Runs a single timer loop at `rate_hz` (default **200 Hz**), decoupled from the
higher-frequency QP loop.

### 2.1 ROS interfaces

**Subscriptions**
| Topic (param) | Default | Type | Use |
|---|---|---|---|
| `ee_state_topic` | `/qp_debug/ee_real` | `QpState` | current EE pose → phase + Mahalanobis (NOT the blended cmd) |
| `human_target_topic` | `/teleop/target_state/<arm>` | `QpTarget` | operator's full desired target (pose+twist) |
| `active_arm_topic` | `virtuose/active_arm` | `String` | which arm the single Haption controls |

**Publications**
| Topic | Type | Use |
|---|---|---|
| `blended_target_topic` (`/qp/target_state/<arm>`) | `QpTarget` | FINAL command to QP |
| `guidance_target_topic` (`/arbitrator/guidance_target/<arm>`) | `QpTarget` | mu(s)/mu_dot(s) for haptic layer |
| `/arbitrator/guidance_gain_lin`, `/guidance_gain_ang` | `Float64` | C_R→[0,1] gain |
| `/arbitrator/guidance_stiffness_scale_lin`, `/..._ang` | `Vector3` | per-axis covariance stiffness scale |
| `/arbitrator/alpha_lin`, `alpha_ang` | `Float64` | authority weights (debug) |
| `/arbitrator/C_R_lin`, `C_H_lin`, `C_R_ang`, `C_H_ang` | `Float64` | confidences (debug) |
| `/arbitrator/j_star` | `Float64` | shared trajectory index (debug) |
| `/arbitrator/canonical_tau`, `canonical_error_norm`, `canonical_phase_s` | `Float64` | canonical-phase diagnostics |
| `/arbitrator/phase_method` | `String` | active phase method, @1 Hz |

> `prodmp_target_topic` param still exists but is **unused in the data path** —
> `v_prodmp` is looked up internally (phase-triggered), see §2.3. The separate
> `prodmp_reference_generator` node is only for RViz visualization now.

### 2.2 ProDMP model + precompute (in `__init__`)

- Imports from `prodmp_processing`:
  - `prodmp_core`: `ProDMP`, `ProDMPConfig`, `required_settle_time`
  - `prodmp_extractor`: `_quat_conjugate`, `_quat_multiply`, `_quat_to_rotvec`,
    `rotvec_rate_to_angular_velocity`
- Loads npz at `<data_dir>/<arm>/<output_filename>_<arm>.npz`.
  Position keys: `mu_w (3,num_basis)`, `sigma_w`, `tau_avg`, `y0_nom`, `g_nom`.
  Orientation (optional): `mu_w_ori`, `sigma_w_ori`, `q0_nom`, `g_ori_nom`.
  `sigma_w` is **required**; missing → hard error.
- Precomputes over `n_steps = (tau_avg + settle)/dt + 1`:
  - `mu_t (N,3)`, `sigma_t (N,3,3)` via `core.trajectory_distribution(...)`
  - `mu_dot_t (N,3)` via `core.velocity_distribution(...)` — the phase-triggered ref
  - orientation equivalents `mu_t_ori`, `sigma_t_ori`, `mu_dot_t_ori` if `has_orientation`
- `_report_confidence_range()` logs min/median/max of `C_R = -log(trace(Sigma))`
  and warns if `C_R_*_min/max` bounds don't bracket it (→ gain saturated).

### 2.3 Arbitration algorithm (per tick, two parallel channels)

Linear (position, m) and angular (orientation rotation-vector, rad) channels
share **one** nearest-point/phase index `j*`, then compute independently:

1. `j*` from the selected **phase method** (§2.4), evaluated on `phase_source`.
2. Robot confidence `C_R = -log(trace(Sigma_j*))`.
3. Mahalanobis `M_D = sqrt((x-mu_j*)ᵀ Sigma_j*⁻¹ (x-mu_j*))`.
4. Running avg `M_Da = (M_Da*(T_f-1) + M_D)/T_f`.
5. Human confidence `C_H = exp(-M_Da / q)`.
6. Scale `C_R→[-10,10]` (`C_Rs`), `C_H→[0,0.5]` (`C_Hs`).
7. `alpha = 0.5*sigmoid(C_Rs) + C_Hs`  ∈ [0,1].
8. Blend velocity: `v_cmd = alpha*v_prodmp + (1-alpha)*v_human`.

- `v_prodmp_linear = mu_dot_t[j*]` (phase-triggered lookup, no external clock).
- `v_prodmp_angular = rotvec_rate_to_angular_velocity(mu_t_ori[j*], mu_dot_t_ori[j*], q0_nom)`
  — **must** convert rotvec-rate → true ω via SO(3) right Jacobian (recent bugfix;
  raw rv̇ was wrong, worst near trajectory end, caused torque misalignment).
- **Blended pose is INTEGRATED from `v_cmd`** (not interpolated between ProDMP and
  human poses): `p += v_cmd_lin*dt`, `q = exp(v_cmd_ang*dt/2)⊗q`. Integrator seeded
  from current EE on first valid tick.
- Idle handling: `_is_human_input_active()` requires recent (`human_input_timeout_s`)
  AND non-trivial speed (`human_velocity_deadband`). Idle → `alpha=0` (human target
  passed through), `M_Da` reset.
- If `active_arm != arm` → pass human target through unmodified.
- No orientation model → `alpha_ang=0`, angular human command passes through.

### 2.4 Phase methods (`phase_method` param)

`_compute_phase_index()` dispatches:
- **`goal_distance`** (Cai & Liu 2023, Eq. 3): progress from distance-to-goal vs
  initial distance. Robust to pauses. (Node default.)
- **`tangent_projection`**: monotone phase advanced by human tangential velocity
  (`phase_gain`, `phase_arclength_normalize`).
- **`arc_length`**: project EE onto path via local windowed search
  (`arc_search_window_idx`); cumulative arc length = progress. **Current YAML default.**
- **`canonical`**: roll out DMP canonical decay `s(t)=exp(-(alpha_s/tau)*t)` online,
  tick-by-tick, in `_step_canonical_phase()`. `tau` starts inflated
  (`canonical_tau_inflation`) and is modulated by **Adaptive Timing for Recovery**
  (Eq. 13–14): `e_dot=alpha_e*(x_act - x_dmp - e)`, `tau=tau_nom + k_c*||e||²`,
  capped at `canonical_tau_max_multiplier*tau_nom`. Hard-freeze when human idle.
  Diagnostics on `/arbitrator/canonical_*`.

Shared modifiers: `phase_forward_only` (monotone clamp for goal_distance/arc_length);
`phase_source ∈ {teleop_target(default), robot_ee}` — evaluating on the imposed
teleop target keeps QP tracking lag out of the guidance loop.

### 2.5 Guidance / mode (`guidance_mode` param)

- **`haptic_only`** (default): QP receives the **raw human target** (pass-through);
  guidance is felt ONLY through the handle. `guidance_target` + gains/stiffness are
  published in BOTH modes.
- **`haptic_and_blending`**: additionally integrate the confidence-blended velocity
  into the QP target.

**Covariance → stiffness map** (published per-axis as `Vector3`):
`k_axis = sigma_ref² / (sigma_ref² + Var_axis(s))`, then remapped to
`[stiffness_scale_min, 1]`. Linear uses `stiffness_sigma_ref_m`, angular uses
`stiffness_sigma_ref_rad`. Tight where demos agreed, compliant where they varied.

---

## 3. Key parameters (`config/arbitrator_params.yaml`)

- **ProDMP model:** `data_dir`, `output_filename`, `arm`, `alpha_z`, `alpha_s`,
  `num_basis`, `basis_width`, `dt` — MUST match the trained model for that arm.
- **Behaviour:** `rate_hz`, `human_input_timeout_s`, `human_velocity_deadband`.
- **Confidence:** `q_lin`, `q_ang`, `T_f`, `C_R_{lin,ang}_{min,max}`, `orientation_weight`.
- **Phase:** `phase_method` (yaml=`arc_length`), `phase_source`, `phase_gain`,
  `phase_arclength_normalize`, `arc_search_window_idx`, `phase_forward_only`.
- **Canonical:** `canonical_tau_inflation`, `canonical_alpha_e`, `canonical_k_c`,
  `canonical_tau_max_multiplier` (reuses `orientation_weight` for mixed error norm).
- **Guidance:** `guidance_mode` (yaml=`haptic_only`), `guidance_target_topic`,
  `stiffness_sigma_ref_m`, `stiffness_sigma_ref_rad`, `stiffness_scale_min`.

> ⚠️ `data_dir` in the checked-in YAML points at an operator-specific absolute
> path (`/home/user/exchange/...`). Override per machine.

---

## 4. Integration points (other packages on this branch)

- **`prodmp_processing`** (ament_python): the ProDMP library + nodes.
  - `prodmp_core.py`: `ProDMP` (basis/phase/rollout), `trajectory_distribution`,
    `velocity_distribution` (exact closed-form covariance via affine `P/Pdot` bases),
    `condition_via_point`, `required_settle_time`.
  - `prodmp_extractor.py`: quaternion helpers + `rotvec_rate_to_angular_velocity`
    (line ~767). Offline extraction of `.npz` models.
  - `prodmp_reference_generator.py`: standalone rollout node (RViz viz only now).
  - `extractor_node.py`, `data_recorder_node.py`, `validate_prodmp_extraction.py`,
    `prodmp_visualizer.py`.
- **`haption_force_manager`** (ament_cmake, C++): strategy-based haptic feedback.
  - `strategies/trajectory_guidance_strategy.hpp` consumes the arbitrator's guidance
    outputs; renders attractive spring-damper toward `mu(s)`.
    Params under `feedback.trajectory_guidance.*` (`linear_stiffness_n_per_m=30`,
    `angular_stiffness_nm_per_rad=0.3`, `linear_damping`, `angular_damping`,
    `max_position_error_m`, `max_orientation_error_rad`, `force_sign`,
    `error_source=teleop_target`).
    **Torque path is DISABLED by default (`enable_torque=false`)** due to orientation
    oscillation.
  - Other strategies: `pose_error`, `pulse_only`, `qp_residual`, `workspace_boundaries`.
- **`triago_teleop_arms`** (ament_python): `target_manager.py` has
  `teleop.mode ∈ {pure, shared}`. In **shared** it publishes to
  `topics.teleop_target_{left,right}` (`/teleop/target_state/<arm>`) instead of
  `/qp/target_state/<arm>`, leaving the latter for the arbitrator. Also
  `grasp_module_manager.py`, `workspace_limiter.py`, `real_gripper_controller.py`.
- **`triago_qp_msgs`**: `QpTarget{Header header; Pose pose; Twist twist; float64 duration}`,
  `QpState{Header; Pose+Twist ee_pose/twist_{left,right,head}}`, `WorkspaceBoundaryEvent`.
- **`triago_qp_controller`**: consumes `/qp/target_state/<arm>`; publishes `/qp_debug/ee_real`.
- Other packages: `triago_cbf_constructor`/`triago_cbf_msgs` (CBF safety),
  `triago_perception`, `triago_dashboard`, `triago_tuning`, `haption_interface`.

---

## 5. Debug / visualization

Plotters (ROS nodes) subscribe to `/arbitrator/*`:
- `live_plotter_shared_autonomy.py` — alpha / confidences / blend overview.
- `live_plotter_confidence_stiffness.py` — C_R → delivered stiffness per axis vs phase.
- `live_plotter_canonical_phase.py` — canonical `s(t)`, `tau`, `||e||` diagnostics.
- `scripts/live_plotter_arbitration_{position,orientation}.py`.

---

## 6. Known state / open work / gotchas

- Orientation/torque haptics are **off by default** (oscillation); re-enabling needs
  the covariance-scaled stiffness + damping to be validated on hardware.
- ProDMP models linear Cartesian motion primarily; orientation channel is optional
  and degrades gracefully when absent.
- `data_dir` YAML path is machine-specific — override before launch.
- `C_R_*_min/max` bounds must bracket the real `C_R` range or the guidance gain
  saturates (node logs a warning at startup with the suggested range).
- Everything C++ / ROS-runtime must be built & tested on the ROS 2 machine
  (`colcon build`); not possible in this sandbox.

## 7. Working log (append as we go)

- 2026-07-08: Initial branch analysis; created this context file. No code changes yet.


### 7.1 Feature: input blending + `blended_guidance` haptic support (in progress)

Goal: (A) actually forward the confidence-blended command to the QP (previously
computed but bypassed via `guidance_mode: haptic_only`), and (B) a NEW haptic
strategy that renders a **simple proportional spring** pulling the operator's
handle toward the blended command (distinct from `trajectory_guidance`, which
springs toward the raw ProDMP mean `mu(s)` with covariance-scaled stiffness).

Changes made:
- **`arbitrator_node.py`**: new param `blended_reference_topic`
  (`/arbitrator/blended_reference/<arm>`); new publisher `pub_blended_ref`. The
  timer tail now **always** integrates `v_cmd` into a shadow pose (seeded once
  from EE) and publishes it on that topic in EVERY mode. QP forwarding is still
  gated by `guidance_mode` (`haptic_and_blending` -> blend to QP; `haptic_only`
  -> human pass-through, unchanged). So the blend can be FELT without driving
  the robot.
- **`haption_force_manager`**: new header-only strategy
  `strategies/blended_guidance_strategy.hpp` (`BlendedGuidanceStrategy`),
  registered in `feedback_node.cpp` (`feedback:=blended_guidance`). Constant
  stiffness spring-damper: `F = force_sign*(K*sat(p_blend - p_hand) + D*(v_blend
  - v_hand))`, anchor = teleop target (handle), target = blended reference.
  Torque disabled by default (matches trajectory_guidance oscillation
  workaround). Params under `feedback.blended_guidance.*` + topics
  `feedback.topics.blended_reference_{left,right}` in `haption_feedback.yaml`.
- Launch `feedback:=` help text updated (sim + robot) to list `blended_guidance`.

Design notes / rationale:
- Constant stiffness (not alpha-scaled): the authority-driven divergence
  between blend and handle already grows the force as alpha->1, so a plain
  spring already gives "more support when the robot is more sure".
- Blended reference is a shadow integrator (from `v_cmd`), separate from
  target_manager's own teleop-target integrator; absolute drift between the two
  is bounded by `max_position_error_m`. Acceptable for v1; revisit if drift
  bias is felt.

Intended run config: `mode:=shared` + arbitrator `guidance_mode: haptic_and_blending`
+ `feedback:=blended_guidance`.

NOT built/tested here (no ROS 2/colcon/Eigen in sandbox). Needs `colcon build`
of `haption_force_manager` + `shared_autonomy_arbitrator` and a sim retest.
Brace/paren balance of the new header verified; it mirrors the compiling
`trajectory_guidance` strategy.

- 2026-07-08: Implemented the above (arbitrator blended_reference publisher +
  new blended_guidance strategy + config/launch wiring). Python files
  py_compile clean; C++ not compilable in sandbox.
