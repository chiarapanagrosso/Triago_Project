# triago_qp_controller

Whole-body **CLF–CBF Quadratic Program** velocity controller for the bimanual
TRIAGo robot (head + left arm + right arm, 7 DoF each). At every 100 Hz tick it
solves one convex QP that:

- drives both end-effectors toward their Cartesian pose references
  (**Control Lyapunov Function**, one relaxed constraint per arm per
  position/orientation),
- keeps the robot safe against self/environment collision and joint limits
  (**Control Barrier Functions** — external barriers streamed by
  `triago_cbf_constructor`, plus per-joint limit barriers),
- optionally keeps the grasp targets inside the head-camera field of view
  (**vision CBF**, only when `use_vision:=true`),
- regularises the solution (velocity magnitude, posture / manipulability
  null-space task, command smoothness).

The node is a thin ROS 2 wrapper around a CasADi QP built once and solved with
OSQP. Kinematics/Jacobians come from Pinocchio using the URDF received on
`/robot_description`.

> **This document focuses on the full tunable parameter map.** Every knob that
> shapes tracking, safety and smoothness is a ROS 2 parameter. Historically
> several of these (all the cost weights, the null-space gains, the joint-limit
> gain and the OSQP tolerances) were **hardcoded C++ literals** — passing them
> through a YAML did nothing. They are now real parameters; the defaults below
> reproduce the previous hardcoded behaviour exactly, so nothing changes unless
> you override them.

---

## 1. QP formulation (what the parameters act on)

Decision vector: `x = [u (n_dof joint velocities), δ_pos_L, δ_rot_L, δ_pos_R, δ_rot_R, δ_vis(2)]`.

**Cost**

```
J(x) = ½·weight_vel     · uᵀ W u
     + ½·weight_posture  · ‖u − u_null‖²
     + ½·weight_slack_pos·(δ_pos_L² + δ_pos_R²)
     + ½·weight_slack_rot·(δ_rot_L² + δ_rot_R²)
     + ½·weight_vis_slack· ‖δ_vis‖²
     + ½·weight_damping  · ‖u − u_prev‖²
```

**Constraints**

- External CBF (collision):    `H·u ≤ d`      (streamed on `/triago/cbf_results`)
- CLF (per arm, pos & rot):    `V̇ − δ + γ(V) ≤ 0`, with `V = ½‖e‖²`
  - `e` is the task error, **saturated component-wise** by `eps_err`
    (`e ← eps_err·tanh(e/eps_err)`),
  - `γ(V)` is the class-K rate term, either `γ = k·V` (**constant**) or
    `γ = k₁·atan(k₂·V)` (**atan**, saturating rate).
- Vision CBF (per arm):        keeps the target in the camera super-ellipse FOV.
- Joint-limit CBF (per DoF):   `ḣ ≥ −alpha_joints·h`, `h = (q_max−q)(q−q_min)`.
- Box bounds:                  `−v_max ≤ u ≤ v_max`, `δ ≥ 0`.

A **hard safety gate** (`cbf_safety_gate`) re-checks `H·u ≤ d` on the solved
command and brakes to zero if it is violated by more than `cbf_violation_tol`.

---

## 2. Parameter map

Types: `double` unless noted. All parameters are declared with the default shown
and read once at start-up (weights/OSQP settings are baked into the QP when the
solver is lazily built on the first CBF message, so **they take effect for the
whole run but are not hot-reloadable** — restart the node to change them).

### 2.1 Tracking & convergence (CLF)

| Parameter | Default | Units | Meaning / effect | Suggested range |
|---|---|---|---|---|
| `clf_gamma_type` | `"constant"` | enum | Shape of the CLF rate term `γ(V)`: `"constant"` → `k·V` (linear rate), `"atan"` → `k₁·atan(k₂·V)` (rate saturates at `k₁·π/2`, gentler far from target). Fixed at solver-build time. | `constant` / `atan` |
| `eps_err` | `0.05` | m, rad | Per-component error saturation (tanh). Caps the error fed to the CLF, hence caps `V` and the demanded speed. **Small** → gentle, less overshoot, slower; **large** → more aggressive, risk of overshoot / barrier pressure. | `0.03 – 0.35` |
| `clf_k_gamma_pos` | `10.0` | 1/s | *constant mode* position convergence rate. Higher → faster/stiffer position tracking, more command effort. | `2 – 30` |
| `clf_k_gamma_rot` | `8.0` | 1/s | *constant mode* orientation convergence rate. | `2 – 25` |
| `clf_k_gamma1_pos` | `10.0` | 1/s | *atan mode* position outer gain (rate ceiling `= k₁·π/2`). | `0.005 – 30` |
| `clf_k_gamma2_pos` | `1.0` | 1/(m²) | *atan mode* position inner gain. Near-origin slope `= k₁·k₂`. Because `eps_err` keeps `V` tiny, `k₂` must be large to actually reach the saturating region. | `1 – 3000` |
| `clf_k_gamma1_rot` | `8.0` | 1/s | *atan mode* orientation outer gain. | `0.004 – 25` |
| `clf_k_gamma2_rot` | `1.0` | 1/(rad²) | *atan mode* orientation inner gain (near-origin slope `k₁·k₂`). | `1 – 3000` |

> **Effective near-origin convergence rate** (the "how fast do I actually track")
> is `clf_k_gamma_pos/rot` in constant mode and `k₁·k₂` in atan mode. Keep this
> comfortably above ~1–2 s⁻¹ or the arm will lag the reference badly (this is the
> main cause of the large historical `pos_rmse`).

### 2.2 Cost weights (relative priorities)  — *newly exposed*

| Parameter | Default | Meaning / effect | Suggested range |
|---|---|---|---|
| `weight_slack_pos` | `10000.0` | Penalty on **position** CLF relaxation `δ_pos`. Higher → the QP fights harder to meet position tracking (stiffer), but competes more with the CBF near obstacles (can push into the barrier → safety pressure). | `1e3 – 3e4` |
| `weight_slack_rot` | `5000.0` | Penalty on **orientation** CLF relaxation `δ_rot`. Lower than pos lets the solver sacrifice orientation near singularities to keep position. | `5e2 – 2e4` |
| `weight_vel` | `5.0` | Penalty on joint-velocity magnitude `uᵀWu`. Higher → slower, smoother, more damped; lower → snappier, noisier. | `0.5 – 20` |
| `weight_posture` | `1.0` | Pull of `u` toward the null-space posture / manipulability reference `u_null`. Higher → stronger secondary task (stays away from singularities) at some cost to primary tracking. | `0 – 5` |
| `weight_damping` | `1.0` | Penalty on command change `‖u − u_prev‖` (temporal smoothness). **Key smoothness/anti-chatter knob** — raise to suppress command reversals; too high adds lag. | `0.1 – 5` |
| `weight_vis_slack` | `100.0` | Penalty on vision-CBF relaxation. Only relevant when `use_vision:=true`. | `10 – 500` |

### 2.3 Null-space / secondary task  — *newly exposed*

| Parameter | Default | Meaning / effect | Suggested range |
|---|---|---|---|
| `k_manip` | `10.0` | Gain on the manipulability-gradient posture task projected into the null space. Higher → stronger drive away from singular configurations. | `0 – 30` |
| `nullspace_damping` | `0.01` | Damping factor of the damped pseudo-inverse used to build the null-space projector. Higher → more numerically robust near singularities, less accurate projection. | `1e-3 – 0.1` |

### 2.4 Safety (CBF side seen by the controller)

| Parameter | Default | Meaning / effect | Suggested range |
|---|---|---|---|
| `alpha_joints` | `0.5` | Class-K gain of the **joint-limit** CBF (`ḣ ≥ −α·h`). Higher → allows approaching joint limits faster (less conservative); lower → brakes earlier near limits. | `0.2 – 2.0` |
| `cbf_safety_gate` | `true` (bool) | If enabled, a solved command that still violates the external CBF by more than the tolerance triggers an emergency brake (zero velocity) instead of being published. **Keep enabled in any obstacle scenario.** | – |
| `cbf_violation_tol` | `0.001` | Tolerance (in the CBF constraint units) for the safety gate. | `1e-4 – 1e-2` |
| `alpha_vis` | `0.5` | Vision-CBF class-K gain (only when `use_vision:=true`). | `0.2 – 2.0` |

> The **collision** CBF gains (`cbf_alpha`, `cbf_safety_margin`,
> `cbf_detection_horizon`, `cbf_k_brake`) live in **`triago_cbf_constructor`**,
> which computes `H`/`d`. See that package's README — they are the main levers
> for "safe but not over-conservative / slide instead of stall".

### 2.5 OSQP backend  — *newly exposed*

| Parameter | Default | Meaning / effect | Suggested range |
|---|---|---|---|
| `osqp_eps_abs` | `1e-5` | Absolute convergence tolerance. Looser → faster solve, less accurate (more likely to hit the safety gate). | `1e-6 – 1e-4` |
| `osqp_eps_rel` | `1e-5` | Relative convergence tolerance. | `1e-6 – 1e-4` |
| `osqp_max_iter` | `4000` (int) | Max ADMM iterations before returning the best-so-far. | `1000 – 8000` |
| `osqp_polish` | `true` (bool) | Solution polishing (higher accuracy, small extra cost). | – |
| `osqp_adaptive_rho` | `true` (bool) | Adaptive step-size — improves robustness across problem scalings. | – |

### 2.6 Structural / robot description (not for tuning)

`use_vision`, frame names (`left_ee_frame_name`, `right_ee_frame_name`,
`camera_*`), `grasp_translation`/`grasp_rpy`, `optical_*`, and the joint-name
lists (`head_names`, `left_names`, `right_names`) describe the robot and mounting
geometry. Leave them at the values in `config/qp_controller_sim.yaml`.

---

## 3. Key topics

| Direction | Topic | Type | Notes |
|---|---|---|---|
| sub | `/robot_description` | `std_msgs/String` | URDF (transient local) |
| sub | `/joint_states` | `sensor_msgs/JointState` | robot state |
| sub | `/triago/cbf_results` | `triago_cbf_msgs/CBFParams` | external collision barriers `H`,`d` |
| sub | `/qp/target_state/{left,right}` | `triago_qp_msgs/QpTarget` | pose + feed-forward twist references |
| pub | `/arm_{left,right,head}_joint_space_controller_vel/joint_velocity_cmd` | `Float64MultiArray` | joint velocity commands |
| pub | `/qp_debug/ee_real` | `triago_qp_msgs/QpState` | measured EE pose/twist (used by trajectory senders & metrics) |
| pub | `/qp_debug/slack_scalar` | `Float64MultiArray` | 4 CLF slacks `[δ_pos_L, δ_rot_L, δ_pos_R, δ_rot_R]` |
| pub | `/qp_debug/clf_gamma` | `Float64MultiArray` | `γ(V)` values + effective rates |
| pub | `/qp_debug/lagrange_cbf_multipliers`, `/qp_debug/lagrange_joints_multipliers` | `Float64MultiArray` | active-constraint multipliers |
| pub | `/qp_debug/freq_qp` | `Float64` | control-loop frequency |
| pub | `/qp/cbf_haptic_wrench/{left,right}` | `geometry_msgs/Wrench` | barrier wrench for haptics |

---

## 4. Tuning cheat-sheet

- **Free-space tracking too soft / laggy** → raise the effective CLF rate
  (`clf_k_gamma_pos/rot`, or `k₁·k₂` in atan mode) and/or `weight_slack_pos`;
  raise `eps_err` a little. Watch for overshoot and chatter.
- **Chattering / noisy commands** → raise `weight_damping` (primary), raise
  `weight_vel`, tighten OSQP tolerances.
- **Unsafe near obstacles (barrier breached)** → this is governed mostly by
  `triago_cbf_constructor` (`cbf_alpha`, `cbf_safety_margin`,
  `cbf_detection_horizon`, `cbf_k_brake`); on the controller side, avoid making
  `weight_slack_pos` / effective CLF rate so high that the CLF overpowers the CBF.
- **Stalls in a local minimum on a colliding path** → reduce conservativeness
  (`cbf_alpha` up, `cbf_safety_margin`/`cbf_detection_horizon` down in the CBF
  package) and keep some `weight_posture`/`k_manip` so the null space helps the
  arm slide around the obstacle.

For a rigorous, automated, multi-objective search over all of the above, see the
`triago_tuning` package.
