# triago_cbf_constructor

Online **Control Barrier Function (CBF) constructor** for TRIAGo. It runs as a
high-rate ROS 2 node that, every tick, turns the robot's current proximity to
collision into a set of **linear velocity constraints** `H·u ≤ d` that the
`triago_qp_controller` QP must respect. This is the package that decides *how
safe vs. how conservative* the robot behaves near obstacles and near the other
arm.

Pipeline (active callback: `solveHyperplane`, runs on the control timer):

1. **Geometry model** — build simplified collision geometry from the URDF:
   auto-capsules for the arm links, bounding boxes for torso / base / grippers.
   Collision pairs are filtered so only pairs the arms can actually influence
   (arm↔arm, arm↔torso/base/head, etc.) are kept.
2. **Distance query** — Pinocchio FK + FCL/HPP-FCL compute the signed distance
   of every active pair; `h` is the minimum distance.
3. **Active set** — every pair closer than `cbf_detection_horizon` contributes a
   constraint; pairs whose gradient w.r.t. the *controlled* arm DoFs is below
   `cbf_grad_min_norm` are dropped (the arms cannot move them).
4. **Barrier constraint** — for each active pair with distance `d_pair`:

   ```
   approach_velocity = max(0, −ḣ_pair)                # only when closing in
   dynamic_margin    = cbf_safety_margin + cbf_k_brake · approach_velocity
   row of (H, d):  Hb = −∇d_pair ,  db = cbf_alpha · (d_pair − dynamic_margin)
   ```

5. **Publish** `H`,`d` on `/triago/cbf_results` (`triago_cbf_msgs/CBFParams`).

The constraint semantics: the QP may only move in directions that keep
`ḣ ≥ −cbf_alpha·(h − dynamic_margin)`. A **larger `cbf_alpha`** allows a faster
approach (less conservative); a **larger margin/horizon** brakes earlier and
farther (more conservative).

> There are two other solver variants in the source (`solveWLS`, `solve`) kept
> for research; **they are not the active callback** and their internal
> constants (`rho`, `W_MAX`, `Z_score`, …) do not affect normal operation.

---

## 1. Parameter map

All parameters are declared at construction with the defaults below (defaults
reproduce the historical hardcoded behaviour). Types are `double` unless noted.

### 1.1 Safety behaviour (the main tuning levers)

| Parameter | Default | Units | Meaning / effect | Suggested range |
|---|---|---|---|---|
| `cbf_alpha` | `0.5` | 1/s | Class-K gain. Allowed closing rate `= α·(h − margin)`. **Higher → less conservative** (arm may approach faster, better at *sliding* along a constraint toward the goal); **lower → more conservative** (brakes sooner, more likely to *stall*). | `0.3 – 3.0` |
| `cbf_safety_margin` | `0.03` | m | Hard standoff kept from contact. Larger → safer but more conservative (may never reach targets near obstacles). | `0.01 – 0.08` |
| `cbf_detection_horizon` | `0.20` | m | Distance at which a pair starts generating a constraint. Must be **large enough to brake from the max approach speed** (roughly `≥ v_approach · cbf_k_brake + cbf_safety_margin`), otherwise the arm "sees" the obstacle too late and the barrier can be breached. Too large → many constraints, more conservative & heavier QP. | `0.10 – 0.40` |
| `cbf_k_brake` | `0.5` | s | Predictive braking lookahead. The margin grows with approach speed (`+k_brake·v_approach`), so the robot starts slowing proportionally to how fast it is closing in. Higher → smoother, earlier braking (more conservative); lower → later, sharper braking. | `0.2 – 1.0` |

### 1.2 Constraint conditioning / rate  — *newly exposed*

| Parameter | Default | Units | Meaning / effect | Suggested range |
|---|---|---|---|---|
| `cbf_grad_min_norm` | `1e-4` | – | Minimum controllable barrier-gradient norm to keep a constraint. Pairs below this are dropped (arms can't influence them). Raise to prune weak/ill-conditioned constraints (cleaner QP, but risk of dropping a marginally-controllable one); lower to keep more. | `1e-5 – 1e-2` |
| `cbf_update_dt` | `0.005` | s | Control-timer period of this node (default 200 Hz). Sets how often barriers are recomputed and republished. Smaller → more reactive safety, more CPU. Overrides the executable's constructor argument. | `0.004 – 0.02` |
| `cbf_num_samples` | `800` | int | Sample count for the sampling-based solver variants (`solveWLS`). **No effect** on the active `solveHyperplane` path; exposed for completeness/experiments. | `200 – 1600` |

### 1.3 Not parameters (structural)

Collision-geometry definitions (capsule radii per arm link, torso/base/gripper
box sizes and offsets), collision-pair filtering rules, and mesh package paths
(`/opt/pal/alum/share`) are compiled in. They describe the robot and are not
meant to be tuned per run.

---

## 2. Topics

| Direction | Topic | Type | Notes |
|---|---|---|---|
| sub | `/robot_description` | `std_msgs/String` | URDF (transient local) |
| sub | `/joint_states` | `sensor_msgs/JointState` | robot state |
| sub | `/perception/bounding_boxes` | `visualization_msgs/MarkerArray` | dynamic box obstacles (added to the collision world) |
| pub | `/triago/cbf_results` | `triago_cbf_msgs/CBFParams` | `H`,`d`, `n_dof`, `num_constraints` for the QP |
| pub | `/triago/cbf_val` | `std_msgs/Float64` | current minimum distance `h` (safety monitor; **>0 = safe**) |
| pub | `/triago/freq_cbf` | `std_msgs/Float64` | node loop frequency |
| pub | `/triago/debug/capsules`, `/triago/debug/closest_distance` | `MarkerArray` | RViz visualisation |

The executable is `test1_cbf` (node name `cbf_constructor_node`). It constructs
the node with `dt=0.005, N=800`; both are overridable via `cbf_update_dt` /
`cbf_num_samples`.

---

## 3. How the QP controller consumes this

`triago_qp_controller` adds `H·u ≤ d` as **hard** constraints and additionally
runs a safety gate (`cbf_safety_gate`) that brakes if a solved command still
breaches `H·u ≤ d`. Therefore the *safety vs. conservativeness* trade-off is set
here (via `cbf_alpha`, `cbf_safety_margin`, `cbf_detection_horizon`,
`cbf_k_brake`), while the controller decides how hard to *push* against those
constraints (via its CLF rate and `weight_slack_*`). Tuning both together is the
job of the `triago_tuning` framework.

### Tuning cheat-sheet

- **Barrier gets breached (unsafe)** → lower `cbf_alpha`, raise
  `cbf_safety_margin` and/or `cbf_detection_horizon`, raise `cbf_k_brake`;
  make sure `cbf_update_dt` is small enough to react.
- **Too conservative / stalls far from a reachable goal** → raise `cbf_alpha`,
  lower `cbf_safety_margin`, lower `cbf_k_brake`. Combined with some
  null-space effort on the controller side this promotes *sliding* along the
  constraint instead of stopping.
