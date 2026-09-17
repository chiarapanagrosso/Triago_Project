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

## Single process, two arm contexts

**Exactly ONE `shared_autonomy_arbitrator` process runs**, regardless of
whether one or two arms are in use. It owns an independent `ArmContext` per
configured arm (model, generalized trajectory tables, and arbitration state
`x_ref`/`j*`/`alpha`/`M_Da`), and is the SOLE publisher on both
`/qp/target_state/right` and `/qp/target_state/left` at all times. A left-arm
generalization update, grasp event, or blending tick never touches the right
arm's context, and vice versa.

The confidence-weighted blending law described below runs for **at most one
arm per tick**, selected by two independent signals agreeing:

- **`task_assistance_arm`** (published by
  `triago_teleop_arms/handover_task_coordinator.py` on
  `/handover/assistance_arm`, `std_msgs/String`, values `right`/`left`/`none`)
  -- which arm the CURRENT TASK PHASE allows to receive assistance. This is
  the task-lifecycle source of truth (e.g. the right arm during pick
  approach; the left arm only after the right arm's LIFT has completed and
  the held-object tracker reports a valid pose).
- **`active_arm`** (`/teleop/active_arm`, teleoperation input strategy) -- which
  arm the OPERATOR is currently controlling.

Every arm/tick that does NOT have both signals equal to that arm degrades to
**pass-through**: the operator's teleop target is republished on
`/qp/target_state/<arm>` unchanged, with no state reset. This means the
operator switching to the task-selected arm too early, or the task not yet
having selected an arm, never produces autonomous motion -- see "Per-arm
command ownership and gating" below for the exact decision ladder.

This design replaces an earlier two-process approach (a second
`shared_autonomy_arbitrator_left` node toggled by a `both_arms` launch
argument), which duplicated model loading/arbitration state across
processes and left some diagnostics (a single global `/arbitrator/j_star`)
ambiguous between the two instances.

## Unified generalization interface

Every arm publishes the SAME typed message,
`triago_shared_autonomy_msgs/msg/ProDMPGeneralization`, on
`/prodmp/generalization/<arm>` -- there is no longer a separate
per-arm message type or topic for the object-relative case. The message's
`trajectory_frame` field (`TRAJECTORY_FRAME_BASE` or
`TRAJECTORY_FRAME_OBJECT`) tells this node which install path to use, and
carries a `generation_id` (monotonically increasing per publish, and
restart-safe: each generator process draws a random 32-bit session prefix
at startup and composites it with a per-process counter, so a restarted
generator's first fresh generalization is never mistaken for a stale
identity conflict) plus the message's own `header.stamp` so the arbitrator
can deduplicate/detect out-of-order redelivery without comparing
floating-point payloads. `trajectory_frame` is a `uint8` and is validated
STRICTLY against the two declared message constants before anything else
happens with the message -- any other numeric value (malformed publisher,
interface-version mismatch, future enum extension) is rejected outright
(logged as an error) rather than silently falling back to `base`; a
rejected message never touches the dedup fields, the installed tables, or
publishes readiness. Only once the value is confirmed to be one of the two
known constants does the deployment-level expectation check run: each
`ArmContext` still declares an `expected_trajectory_frame_by_arm` entry
(from `right_trajectory_frame`/`left_trajectory_frame` in
`arbitrator_params.yaml`); a validly-enumerated message whose
`trajectory_frame` doesn't match that expectation is likewise REJECTED
(logged, not installed) -- this deployment-level expectation is a safety
check, not a frame *selector*: the publisher (`prodmp_reference_generator`) alone decides
which frame it generalizes into, via its own `generalization.trajectory_frame`
parameter.

## Hybrid trajectory frames: base for the right arm, object-relative for the left

Each `ArmContext`'s expected frame drives a different install path in
`_generalization_callback`, independently per arm:

- **Right, expected frame `"base"`** (unchanged behavior): the trajectory
  tables (`mu_t`/`sigma_t`/...) are rebuilt in `base_footprint` on **every**
  `ProDMPGeneralization(trajectory_frame=TRAJECTORY_FRAME_BASE)` received on
  `/prodmp/generalization/right`, via `_install_base_frame_tables`.
- **Left, expected frame `"object"`**: the left ProDMP is generalized
  **exactly once per skill activation**, against the held-object pose
  observed at that moment, via a
  `ProDMPGeneralization(trajectory_frame=TRAJECTORY_FRAME_OBJECT)` message
  on the SAME `/prodmp/generalization/left` topic, carrying `anchor_id`/
  `candidate_id`/`anchor_pose` identifying the held-object anchor used at
  generation time. `_install_object_frame_tables` then rigidly converts
  that ONE base-frame trajectory distribution into the held-object frame
  and caches it there
  (`mu_t_object`/`sigma_t_object`/`mu_t_ori_object`/`sigma_t_ori_object`):
  ```
  mu_object       = R_anchor^T @ (mu_base - p_anchor)
  sigma_object[j] = R_anchor^T @ sigma_base[j] @ R_anchor
  ```
  where `p_anchor`/`R_anchor` are the held-object pose/orientation **at
  generation time** (carried in the message's `anchor_pose` field).

**The key property this buys**: ordinary held-object motion during the
handover (the giver arm translating/rotating the object it is holding)
**never** triggers another ProDMP generalization or trajectory-table
rebuild. Every held-object pose/twist update is an O(1) cache write on the
live anchor fields (`object_position`/`object_orientation`/
`object_linear_velocity`/`object_angular_velocity`); the arbitrator instead
transforms its **current** base-frame reference into the object frame every
arbitration tick, searches `j*`/confidence there against the cached tables,
and transforms the selected look-ahead target back into `base_footprint`
for blending, publication, and haptic guidance. `x_ref`/`q_ref` themselves
always remain base-frame quantities — only the phase search and confidence
evaluation happen in the object frame.

This is a strictly better regime for a moving anchor than repeatedly
re-generalizing the ProDMP toward a retargeted world-frame goal (the
previous "online-retargeting fallback" this design replaces): the learned
trajectory *shape* is invariant under the anchor's rigid motion by
construction, instead of being approximately preserved by a bounded,
rate-limited retarget.

### One-shot initialization and the readiness handshake

```
left ProDMP initialization        (once per skill activation)
        |
        v
left object-relative trajectory cached by THIS arbitrator
        |
        v
held_object_tracker -> live object pose/twist (O(1) cache updates only)
        |
        v
single arbitrator, every tick:
    transform left reference state to the object frame
    compute j* and confidence there
    transform the selected target back to the base frame
    blend and publish
```

Because the coordinator (`handover_task_coordinator.py`) previously
published `/handover/assistance_arm = "left"` immediately after activation
-- safe only because this node falls back to pass-through while its tables
are unavailable, but task-lifecycle-wise premature -- there is now an
explicit **readiness handshake**: once `_install_object_frame_tables`
successfully builds/caches a left `ArmContext`'s object-relative tables, this
node publishes `HandoverSkillReady(ready=true)` on
`left_skill_ready_topic` (`/handover/left_skill_ready`, matching that
activation's `object_id`/`candidate_id`). The coordinator only transitions
`LEFT_HANDOVER_PREPARING -> LEFT_HANDOVER_ASSISTED` (and only then publishes
`assistance_arm = "left"`) after receiving a matching ready message -- see
`triago_teleop_arms/handover_task_coordinator.py`'s docstring.

### Object-tracking safety (Section 11)

An object-frame arm's live anchor is validated every tick
(`_validate_live_anchor`) before arbitrating in that frame:

| Condition | Behavior |
| --- | --- |
| `held_object_valid` is false, object owned by this arm itself, or no pose received | Degrade to `alpha = 0` pass-through immediately; no stale guidance is published. |
| Pose older than `object_pose_timeout_s` | Same as above. |
| A single-tick pose jump exceeds `max_object_pose_jump_m` / `max_object_rotation_jump_rad` | **Invalidate** the cached skill package outright (never attempt to regenerate the trajectory in response) -- a new `HandoverSkillActivation` plus a fresh `ProDMPGeneralization` (new `generation_id`) is required. |
| Tracked object speed exceeds `max_trackable_object_linear/angular_speed_*` | **Smoothly** scale `alpha` toward 0 as speed grows past the limit (not a hard cutoff). |
| `held_object_id` changes mid-skill | Invalidate the cached skill package (object identity changed under an active skill). |

The object's tracked twist also contributes a **bounded anchor-motion
feedforward** to the assistive twist (`v_target = v_object + omega_object x
offset`, clipped to `max_object_feedforward_linear/angular_*`), so the
assist anticipates a continuously-moving anchor instead of only chasing its
current retargeted position; disable via `object_feedforward_enabled: false`.

## Where it sits in the pipeline

```
Haption / joypad / keyboard / RViz device
        |
        v
target_manager (triago_teleop_arms, teleop.mode='shared')
        |  publishes pose+twist on /teleop/target_state/right and /left
        v
shared_autonomy_arbitrator  <-- this package (ONE process, two ArmContexts)
        |  reads each arm's generalized path from its OWN
        |  prodmp_reference_generator (prodmp_processing) via a unified,
        |  typed triago_shared_autonomy_msgs/ProDMPGeneralization on
        |  /prodmp/generalization/<arm>
        |  reads /handover/assistance_arm (task selector) and
        |  /teleop/active_arm (operator gate)
        |  publishes the blended (or pass-through) reference on
        |  /qp/target_state/right AND /qp/target_state/left, every tick
        v
triago_qp_controller
```

`target_manager` must be running with `teleop.mode='shared'` (see
`triago_teleop_arms`'s README) and each arm's `prodmp_reference_generator`
(`prodmp_processing`) must be running for that arm's trajectory tables to be
built (that arm otherwise stays in pass-through indefinitely -- it is never
left without a command path).

## Per-arm command ownership and gating

For every timer tick, and for EVERY configured arm (not just the one
currently receiving assistance), the node runs this decision ladder and
always ends up publishing on `/qp/target_state/<arm>`:

```
for each arm in ["right", "left"]:
    if no human target yet for this arm:
        skip (nothing safe to publish yet)
    elif grasp transaction owns this arm:
        pass through the teleop target unchanged
    elif arm != task_assistance_arm:
        pass through the teleop target unchanged
    elif arm != active_arm:                 # STRICT equality: also
        pass through the teleop target unchanged   # pass-through before the
                                                     # FIRST active_arm message
                                                     # ever arrives (active_arm
                                                     # is None until then)
    elif this arm's trajectory tables are not ready:
        # base frame: no ProDMPGeneralization(trajectory_frame=BASE) received yet
        # object frame: no ProDMPGeneralization(trajectory_frame=OBJECT) received/cached yet
        pass through the teleop target unchanged
    else:
        (base frame)   seed x_ref if needed, compute j*/confidence/alpha
                        directly against the cached base-frame tables
        (object frame)  validate the live held-object anchor; on failure,
                        degrade to alpha=0 pass-through. Otherwise transform
                        x_ref/q_ref into the object frame, compute
                        j*/confidence there, transform the selected target
                        back to base_footprint
        publish the blended reference (base_footprint) either way
```

Pass-through NEVER resets `x_ref`/`j_prev`/authority state for that arm --
a transient mismatch (grasp active, task deselected, operator briefly on
the other arm, tables not ready yet) must not discard arbitration progress
that may become relevant again moments later.

## The arbitration law

Per tick, at `rate_hz`, for the ONE arm context currently satisfying the
gating above, the node maintains that context's reference `x_ref`
(pose + twist), which is the only thing published to the QP for that arm:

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
   C_R  = -log(trace(Sigma*[j*]))         # robot confidence (tight tube -> high)
   C_H  = exp(-M_Da / q)                  # human confidence (on-path -> high)
   C_Rs = scale_median(C_R) in [-gain, +gain]
   C_Hs = 0.5 * (1 - C_H)                 # in [0, 0.5]
   alpha = min(0.5 * sigmoid(C_Rs) + C_Hs, alpha_max)
   ```
   `Sigma*` is `Sigma` with its eigenvalues clamped at
   `sigma_floor_m`/`sigma_floor_rad`. **Both** confidence terms read the
   floored covariance — `C_H` through `_regularize_covariance`, `C_R`
   through `_floored_trace` — so the two describe the same tube at the same
   point. Flooring is load-bearing on each side: without it a razor-thin
   covariance at the trajectory boundaries makes the Mahalanobis distance
   explode on a physically unavoidable tracking error, and `-log(trace)`
   diverges outright at the start, where every demonstration coincides and
   `trace(Sigma)` is exactly `0`.

   `scale_median` is median-centred (`_scale_C_R_median`), not centred on
   the midpoint of `[C_R_min, C_R_max]`: `C_R` is right-skewed along a
   trajectory, so a midpoint centre puts the sigmoid's 50% point at a
   tighter tube width than most of the path ever reaches. It is the **only**
   `C_R -> C_Rs` mapping in the node — the haptic policy field calls the
   same one (see "Haptic guidance publishers"), so the two cannot drift
   apart. `gain` is
   `c_r_sigmoid_gain_lin`/`_ang` (default `10`, matching the paper's
   `[-10, 10]`).

   `M_Da` is a running average of `M_D` over `T_f` ticks.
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

Regardless of `guidance_mode`, this node ALSO publishes TWO explicit haptic
guidance contracts for `haption_force_manager`'s `ClutchSharedAutonomyStrategy`
to render (W_guide), depending on which renderer is selected
(`feedback.clutch_shared_autonomy.guidance.renderer:
impedance|vector_field`) -- both derived from the SAME source of truth
(this node's own generalized trajectory tables and arbitration state); no
second ProDMP policy is computed anywhere:

| Topic | Type | Contents | Consumed by renderer |
| --- | --- | --- | --- |
| `/arbitrator/guidance_target/<arm>` | `triago_qp_msgs/QpTarget` | `pose` = the look-ahead attractor `mu_t[j_target]` (position) + look-ahead orientation; `twist` = `assist_lin`/`assist_ang`, the SAME assistive velocity used for `v_blend`; `duration` = the current generalized trajectory's `tau`. | `impedance` |
| `/arbitrator/policy_field/<arm>` | `geometry_msgs/TwistStamped` | A DEDICATED anisotropic haptic TUNNEL field -- FREE along the trajectory's twist direction at the current nearest point `j*`, RESISTIVE perpendicular (lateral walls) and backward -- computed from the RAW operator target pose+twist (never `x_ref`). See "Haptic tunnel policy field" below for the full equation. `header.frame_id = "base_footprint"`; `twist.angular` is currently always zero (linear-only initial implementation). | `vector_field` |
| `/arbitrator/<arm>/guidance_stiffness_scale_lin` | `geometry_msgs/Vector3` | Per-axis linear stiffness scale in `[0, 1]`, from the covariance at `j_target`. Namespaced per arm so two simultaneous instances (left + right) cannot clobber each other's value (see `haption_force_manager`'s `ClutchSharedAutonomyStrategy::ArmData`, which now subscribes to both arms' topics separately). Consumed by `impedance` ONLY -- `vector_field` no longer accepts a separate covariance-scaling input; see below. |
| `/arbitrator/<arm>/guidance_stiffness_scale_ang` | `geometry_msgs/Vector3` | Per-axis angular stiffness scale in `[0, 1]`. Zero when no orientation model is loaded. Same per-arm namespacing and `impedance`-only consumption as above. |

**`guidance_target` and `policy_field` are separate contracts, not
interchangeable.** `guidance_target` retains its pre-existing
pose-plus-assistive-velocity semantics (used only by `impedance`);
`policy_field` carries the dedicated anisotropic tunnel cue described below
(used only by `vector_field`). Neither renderer reads the other's topic.

### Haptic tunnel policy field

The `vector_field` renderer's field is built from `shared_autonomy_arbitrator/
policy_field.py` (a pure, ROS-independent module -- no publishers,
subscriptions, or node state; see `compute_tunnel_field`'s docstring for the
full derivation), evaluated at a phase index found by a DEDICATED
nearest-point search (`_find_policy_nearest_point`, using
`ctx.policy_j_prev`) against the RAW operator target position
(`ctx.human_target`'s pose, NEVER `ctx.x_ref`). This independence from
`x_ref`/`ctx.j_prev` (the blending phase) is deliberate: `ctx.x_ref`
integrates different things depending on `guidance_mode` (the human command
in `haptic_only`, the blended command in `haptic_and_blending`), so using it
for the haptic policy would make the explicit haptic field depend on
whether upstream blending is enabled -- violating the requirement that
`W_guide^CF == W_guide^CFB`.

The field is an **anisotropic tunnel / virtual fixture**: free along the
trajectory's own twist direction at `j*`, resistive perpendicular and
backward. Given the raw operator position `x_h` and commanded linear
velocity `v_h`, the nearest trajectory-mean point `x_j`, and the local unit
tangent `t_j` at `j*` (the direction of the trajectory's twist at the
**current nearest point**, NOT `j*+lookahead` -- the tunnel's "free"
direction is where the trajectory is going right here, not where the
assistive blending spring pulls `x_ref`):

The field is **PURE DISSIPATIVE DAMPING -- there is NO position/centering
spring.** A position spring rendered against a haptic device is a virtual
wall that stores energy and oscillates (buzzes) under the discrete-time +
filter + device-dynamics loop; it was the source of the reported
oscillation. A velocity damper can only remove energy, so it is far more
stable. The two wall terms are each scaled by
`conf_factor = confidence_floor + (1 - confidence_floor) * robot_confidence`:

```
v_par  = v_h . t_j                     # signed speed ALONG the trajectory
v_perp = v_h - v_par * t_j             # lateral operator velocity
e_normal = (x_j - x_h) - t_j (t_j . (x_j - x_h))   # normal_error(), toward centerline
outward  = -e_normal / ||e_normal||    # away from centerline (undefined at center)
leaving_speed = v_perp . outward       # > 0 == moving away from the path

# LATERAL WALL -- resist ONLY outward (leaving) lateral motion:
lateral  = -lateral_damping_gain  * conf_factor * max(0, leaving_speed) * outward
           (or, exactly on the centerline, -lateral_damping_gain * conf_factor * v_perp)
# BACKWARD WALL -- resist ONLY backward motion:
backward = -backward_damping_gain * conf_factor * min(0, v_par) * t_j

field = lateral + backward
```

Resulting feel:
- **Forward, returning, or at rest**: the field is exactly zero -> **free**.
  Because the field is zero whenever the operator is not actively leaving,
  **W_sync is the only external force at steady state** (W_sync dominant by
  construction).
- **Pushing laterally OUTWARD** (away from the path): resisted -> you feel
  the **walls**. Softer where robot confidence is low, but never below
  `confidence_floor` of full strength, so the walls stay feelable
  (`robot_confidence` is a SCALAR sigmoid of the calibrated `C_R`,
  `_robot_confidence_scalar` -- a single scalar, never per-axis, so it never
  rotates the field direction). This is **the same law as the blending
  `C_Rs`**: same `-log(trace Sigma*)` on the same eigenvalue-floored
  covariance, same calibrated bounds, same median centring, same
  `c_r_sigmoid_gain_lin`. It differs only in use — the wall takes
  `sigmoid(C_Rs)` as a bare `[0, 1]` scalar, the blend takes
  `0.5 * sigmoid(C_Rs)` as one of `alpha`'s two terms — so the walls stiffen
  exactly where the robot takes authority. It was previously centred on the
  midpoint of `[C_R_min, C_R_max]` with a hardcoded `±10`, ignoring the
  configured gain; over the full right-arm traversal that left the walls at
  the `confidence_floor` for 67.6% of the motion, now 57.0%.
- **Moving laterally INWARD** (returning toward the path): **free** -- never
  resisted (the lateral damper is gated to outward motion only, and there is
  no spring to fight the return).
- **Pushing backward** (against the twist): resisted; forward is untouched
  (`min(0, v_par) = 0` when `v_par >= 0`).

The combined field is clipped to `max_field_magnitude` as a safety cap; the
operative force limit is the renderer's `max_force_n`. The wall damping
stiffness lives in the arbitrator's `policy_field.*` gains, which output the
field already in force-shaped units; the renderer's `linear_field_gain` is
now just a unitless master trim (default `1.0`).

For an object-frame context (left arm), the field is computed entirely in
the LIVE object frame (operator position AND velocity transformed via
`R_BO.inv().apply(...)`, against `ctx.mu_t_object`/`ctx.sigma_t_object`) and
the resulting vector is rotated (not translated) back to `base_footprint`
before publishing -- so the tunnel is rotation-equivariant with the object's
live orientation, without ever rebuilding the cached trajectory tables. When
`policy_field.include_anchor_feedforward` is `true`, the object's own tracked
linear velocity is subtracted from the operator velocity first, so the
tunnel resists motion **relative to the held object** (moving along with a
translating object feels free). This flag is independent of
`object_feedforward_enabled` (which only affects the autonomous BLENDING
path's assistive twist). The object-frame path is not yet validated on
hardware.

`ctx.policy_j_prev` (the haptic policy's phase state) is reset alongside
`ctx.j_prev` at every trajectory-invalidating event: a new ProDMP
generalization install (either frame), an object-relative skill
invalidation (large anchor jump / object-id change), and the grasp-release
reseed -- but NOT merely because one timer tick happened to be
pass-through.

The covariance-to-stiffness mapping is:

```
scale_i = clamp(sigma_ref^2 / (sigma_ref^2 + variance_i), 0, 1)
```

where `variance_i` is the per-axis variance at `j_target` and `sigma_ref`
(`guidance_stiffness_sigma_ref_m` / `_rad`) is the reference std at which the
scale crosses 0.5. Small variance (demos agreed tightly) -> scale near 1
(firm guidance); large variance (demos varied) -> scale near 0 (compliant).

**Startup / invalid-state behavior:** nothing is published on any of the
above topics -- including `/arbitrator/policy_field/<arm>` -- until the
trajectory tables are built (first goal-generalization broadcast received);
nothing is published while this arm is inactive (dual-arm switching) or
while a grasp is `APPROACHING`/`ATTACHED` on this arm (the same
pass-through conditions that also skip the blended-reference publish -- see
"Pausing arbitration for full autonomy" below). For an object-frame arm
(left, by default), `/arbitrator/policy_field/<arm>` additionally goes
stale whenever the live held-object anchor fails validation
(`_validate_live_anchor`) -- the SAME condition under which
`/arbitrator/guidance_target/<arm>` already goes stale for that context.
This means the guidance topics simply go stale in those states, which
`haption_force_manager` already handles safely by degrading to sync-only
feedback for whichever renderer is active (see that package's
README/CONTEXT.md). When no orientation model is loaded, the angular assist
and angular stiffness scale (for `impedance`) are explicitly published as
zero (not merely left stale); the policy field's angular component (for
`vector_field`) is always explicitly zero regardless of orientation-model
availability (linear-only initial implementation -- see "Haptic tunnel
policy field" above).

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
  rewinds. Bidirectional tracking (`false`) lets the geometric phase follow a
  deliberate retreat. Near the final grasp it is paired with the terminal
  target latch below, so a small alignment correction may move `j*` backward
  without making the commanded position or wrist orientation replay the path.
- **The terminal command target is hysteretically latched.** Once look-ahead
  reaches the active endpoint and `x_ref` is within
  `terminal_target_lock_radius_m`, the assist targets the exact last ProDMP
  sample (not the slightly pre-goal active endpoint). It remains there until a
  deliberate retreat exceeds `terminal_target_unlock_radius_m` or the skill
  resets. Position and orientation share this stable terminal target.

Angular assistance uses the shortest quaternion error on SO(3), rather than
subtracting principal rotation vectors. This prevents a physically small wrist
correction across the +/-pi coordinate branch from becoming a near-full roll.

### Pausing arbitration for full autonomy (grasping)

The grasp state machine in `triago_teleop_arms` (`GraspModuleManager`) runs
in full autonomy: it claims an arm from `target_manager` and drives its own
approach/insert/lift trajectory. The arbitrator must not blend that
trajectory with the spring. It subscribes to
`/grasp_module/grasp_state` (`triago_cbf_msgs/GraspStateUpdate`) and, while
the phase for an arm is `APPROACHING` or `ATTACHED`, passes that arm's teleop
target straight through to the QP with no blending at all -- a grasp event
for one arm never affects the other arm's context. When the grasp finishes
or releases, that arm's `x_ref` is reseeded from the current end-effector
pose and arbitration resumes for it.

The same per-arm pass-through applies when an arm is not currently selected
by BOTH `task_assistance_arm` and `active_arm` (see "Per-arm command
ownership and gating" above).

## Topics

| Topic | Type | Direction | Notes |
| --- | --- | --- | --- |
| `ee_state_topic` (`/qp_debug/ee_real`) | `triago_qp_msgs/QpState` | in | ONE subscription, shared by both contexts; updates BOTH arms' EE pose every callback from the corresponding message fields. |
| `/teleop/target_state/right`, `/teleop/target_state/left` | `triago_qp_msgs/QpTarget` | in | One subscription per arm; only the twist is consumed, as `user_twist`. |
| `assistance_arm_topic` (`/handover/assistance_arm`) | `std_msgs/String`, latched | in | Task-lifecycle assistance selector (`right`/`left`/`none`) -- see "Single process, two arm contexts" above. |
| `active_arm_topic` (`/teleop/active_arm`) | `std_msgs/String` | in | Device-independent runtime gate; pass-through when an arm is not the active arm. |
| `/grasp_module/grasp_state` | `triago_cbf_msgs/GraspStateUpdate` | in | Routed by `msg.arm` to the matching context; pauses arbitration for that arm during `APPROACHING`/`ATTACHED`. |
| `/prodmp/generalization/right`, `/prodmp/generalization/left` | `triago_shared_autonomy_msgs/ProDMPGeneralization` | in | ONE subscription per arm, unconditionally (same message type/topic pattern for every arm). `trajectory_frame` (`TRAJECTORY_FRAME_BASE`/`_OBJECT`) selects `_install_base_frame_tables` (right, by default -- rebuilt on every message) or `_install_object_frame_tables` (left, by default -- built/cached EXACTLY ONCE per skill activation, using the message's `anchor_id`/`candidate_id`/`anchor_pose`). Rejected if it doesn't match that arm's `expected_trajectory_frame_by_arm`. |
| `held_object_pose/twist/valid/id/owner_topic` (`/handover/held_object_*`) | `PoseStamped`/`TwistStamped`/`Bool`/`String`/`String` | in | Subscribed once; updates EVERY object-frame context's live anchor cache every tick (O(1); never rebuilds a trajectory table). |
| `left_skill_ready_topic` (`/handover/left_skill_ready`) | `triago_cbf_msgs/HandoverSkillReady`, TRANSIENT_LOCAL | out | Published once an object-frame context's tables are built/invalidated -- the readiness handshake consumed by `handover_task_coordinator`. |
| `/qp/target_state/right`, `/qp/target_state/left` | `triago_qp_msgs/QpTarget` | out | The sole publisher on BOTH topics while `teleop.mode='shared'` is active, at all times, for both arms. |
| `/arbitrator/guidance_target/<arm>` | `triago_qp_msgs/QpTarget` | out | Explicit haptic guidance contract for `haption_force_manager`'s `impedance` renderer, per arm -- see "Haptic guidance publishers" below. |
| `/arbitrator/policy_field/<arm>` | `geometry_msgs/TwistStamped` | out | Dedicated anisotropic haptic TUNNEL field for `haption_force_manager`'s `vector_field` renderer, per arm -- a SEPARATE contract from `guidance_target` above -- see "Haptic tunnel policy field" below. |
| `/arbitrator/<arm>/guidance_stiffness_scale_{lin,ang}` | `geometry_msgs/Vector3` | out | Per-axis covariance-derived guidance stiffness scale in `[0,1]`, namespaced per arm. |
| `/arbitrator/<arm>/alpha_{lin,ang}`, `/arbitrator/<arm>/j_star` | `std_msgs/Float64` | out | Per-arm authority/phase diagnostics -- the authoritative source for dual-arm-aware tooling. |
| `/rviz/arbitrator_<arm>` | `visualization_msgs/MarkerArray` | out | Debug view, per arm — see below. |
| `/arbitrator/alpha_{lin,ang}`, `/arbitrator/C_{R,H}{,s}_{lin,ang}`, `/arbitrator/j_star`, `/arbitrator/confidence_debug_{lin,ang}` | `std_msgs/Float64`, `Float64MultiArray` | out | LEGACY unqualified diagnostics, kept for existing single-arm `live_plotter_*.py` tooling: mirror whichever arm is CURRENTLY BLENDING this tick (there is at most one, by the gating above). New dual-arm-aware code must use the per-arm topics instead. |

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
simulation launch with `blending:=true`, or via the robot launch's existing
`mode:=shared` interface:

```bash
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py \
    teleop_device:=joypad blending:=true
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
| `initial_assistance_arm` | `right` | Seeds `task_assistance_arm` before the task coordinator's first publish on `assistance_arm_topic` is received. |
| `assistance_arm_topic` | `/handover/assistance_arm` | Where the task-lifecycle assistance selector is read from. |
| `guidance_mode` | `blending_only` | See table above. Applied identically to both arm contexts. |
| `use_sim_time` | `true` | Must match the QP controller and `target_manager`; all timer-driven nodes in the pipeline need the same clock or they desynchronize at simulation RTF != 1. |

There is no `arm`/`both_arms`/`node_name` launch argument any more: this
launch file always starts exactly one process. Which arm ArmContexts it
loads is controlled by the `arms` YAML parameter (default
`["right", "left"]`), set in `params_file`, not on the command line (a
launch-argument string substitution cannot express a proper string-array
ROS parameter -- see the launch file's inline comment).

## Key parameters (`config/arbitrator_params.yaml`)

| Parameter | Default | Meaning |
| --- | --- | --- |
| `data_dir`, `output_filename` | — | Locate `<data_dir>/<arm>/<output_filename>_<arm>.npz` for EACH configured arm, the model written by `prodmp_processing`'s extractor. `alpha_z`/`alpha_s`/`num_basis`/`basis_width` must match the values used to train it, and are shared across both arm contexts. `dt` must **not** — see its own row below. |
| `arms` | `["right", "left"]` | Which arm `ArmContext`s this single process loads/owns at startup. |
| `initial_assistance_arm` | `"right"` | See launch-arguments table above. |
| `assistance_arm_topic` | `"/handover/assistance_arm"` | See launch-arguments table above. |
| `rate_hz` | `200.0` | Arbitration loop rate. |
| `dt` | `0.01` | ProDMP **rollout sampling period** — NOT an extraction parameter. Basis centres depend only on `num_basis`/`alpha_s`, and `mu_w`/`sigma_w` are `dt`-independent, so a model can be resampled at any density without re-extracting. `dt` sets how finely the tube tables are discretised (`n_steps = int((tau+settle)/dt)+1`) and hence how many `rate_hz` ticks hold each tube sample. Lowered `0.1 → 0.01` to remove a visible staircase in `C_R`/`C_Rs`: at `0.1` each tube sample was held for ~24 ticks (~130 ms), giving `C_Rs` steps of 0.07–0.13; at `0.01` dwell is 2.0 ticks (12 ms) and the step is 0.016. **Every parameter expressed in trajectory samples scales inversely with `dt`** — see the warning below the table. |
| `human_velocity_deadband` | `0.001` | Below this speed [m/s or rad/s] the operator counts as idle. Only needs to filter genuine device noise while the handle IS held -- "not touching" publishes an exact hardcoded zero twist (see `haption_strategy_*.py`), not noise. |
| `human_input_timeout_s` | `0.2` | Stale teleop input is treated as idle. |
| `spring_gain_lin`, `spring_gain_ang` | `3.0` | Assistive spring gain [1/s]. |
| `lookahead_steps` | `30` | How far ahead of the nearest point the spring targets, in trajectory samples. `0` = pure cross-track spring with no forward pull. |
| `nearest_search_window` | `200` | Half-width of the windowed nearest-point search, in samples. |
| `settle_motion_tol_m` | `0.00001` | Per-sample motion below this marks the trajectory as converged; the settle tail beyond it is excluded from the search. |
| `phase_forward_only` | `false` | Clamp `j*` monotone non-decreasing. |
| `terminal_target_lock_enabled` | `true` | Hold the command at the exact final ProDMP position/orientation during local terminal grasp corrections while leaving geometric phase bidirectional elsewhere. |
| `terminal_target_lock_radius_m`, `terminal_target_unlock_radius_m` | `0.05`, `0.10` | Hysteretic distances for entering/leaving the terminal command lock. |
| `orientation_weight` | `0.0` | Weight of the orientation term in the nearest-point search. Keep at `0.0` (see above). |
| `q_lin`, `q_ang` | `3.0` | Mahalanobis-distance scale in `C_H = exp(-M_Da/q)`. Since `M_D` is unitless (error normalised by the local tube width), `q` is in units of **standard deviations** — the number of sigma of deviation at which `C_Hs` reaches 0.316. Lowered from `15.0` after measurement: recorded `M_Da` spans roughly 0.03–2.5, which `q=15` compressed into the bottom ~15% of the `[0, 0.5]` band (`C_Hs` never exceeded 0.076). One value serves both channels because the linear and angular `M_Da` distributions were measured to be near-identical. |
| `T_f` | `200` | Running-average window (**ticks**, not seconds) for `M_Da`. At `rate_hz = 200` this is a 1.0 s memory; it was `20`, i.e. 0.1 s, which is far shorter than the method intends and made `M_Da` track `M_D` almost instantaneously. `M_Da` now updates every tick regardless of `human_active` (idle just freezes `x_ref`, so the average resumes where it left off rather than resetting); `alpha` alone is still gated on `human_active`. |
| `c_r_sigmoid_gain_lin`, `c_r_sigmoid_gain_ang` | `10.0` | Steepness of the `C_Rs` sigmoid (`C_Rs` is scaled onto `[-gain, +gain]` before `sigmoid(C_Rs)`, centered on `C_R_med`). Lower for a more graded, less binary robot-confidence response across the trajectory. |
| `sigma_floor_m`, `sigma_floor_rad` | `0.002`, `0.0349` | Minimum trusted covariance **eigenvalue** (per-axis, along the demonstrations' own principal directions — not an isotropic add-everywhere floor), applied via eigenvalue clamping to **both** confidence terms — before the Mahalanobis distance (`_regularize_covariance`, feeding `C_H`) and before the trace (`_floored_trace`, feeding `C_R`) — so axes above the floor keep their real anisotropic shape. Both terms must read the same covariance, and `C_R = -log(trace Sigma)` diverges outright at the trajectory start where all demonstrations coincide and `trace(Sigma)` is exactly 0. Pure numerical/noise floor now, not "smallest acceptable tracking error" — keep well below any deviation you want the confidence law to register. |
| `auto_calibrate_cr_bounds` | `true` | Rebuild `C_R_{lin,ang}_{min,max}` from the actual per-trajectory range of `C_R` on every generalization; disable to use the manual `C_R_*_min/max` values instead. Calibration (and the matching `[C_R range:<arm>]` diagnostic) resolves its covariance arrays through `_confidence_covariances(ctx)`, which selects `sigma_t`/`sigma_t_ori` for a `"base"` context or `sigma_t_object`/`sigma_t_ori_object` for an `"object"` context -- required so the FIRST left object-frame activation calibrates successfully instead of reading the (intentionally cleared to `None`) base-frame arrays. |
| `cr_calibration_percentile` | `0.0` | Percentile used to clip the auto-calibration bounds instead of the strict min/max (`0.0` = strict min/max). Was `5.0`, to stop the divergent `C_R` head near the trajectory start from setting the ceiling for the whole path. That is now handled at its source by `sigma_floor_*` (see above), which removes the degenerate samples **by cause** rather than by rank — on the trained right-arm model the head is 4.15% of samples and flooring caps `C_R` at 11.33 where the raw value reached 46.05, within 0.08 of where the 5th percentile landed. Keeping both is the configuration to avoid: rank clipping also clamped the bottom 5%, manufacturing a hard floor on `C_Rs` exactly where the tube is widest. Measured over a full traversal, dropping it took `C_Rs` pinned at the `-10` rail from 17.6% of the run to 1.5%. Must be in `[0, 49]`. |
| `alpha_max` | `0.8` | Hard cap on robot authority; the operator always keeps at least `1 - alpha_max`. |
| `guidance_mode` | `blending_only` | See table above. |
| `guidance_stiffness_sigma_ref_m`, `_rad` | `0.02`, `0.2618` | Reference std [m/rad] at which the guidance stiffness scale crosses 0.5 -- see "Haptic guidance publishers" above. Consumed by `impedance` only. |
| `policy_field.tangent_half_window` | `20` | Half-width (trajectory samples) of the window used to estimate the local tangent (the tunnel's "free" direction) at `j*`. Must be `>= 1`. |
| `policy_field.lateral_damping_gain` | `40.0` | Resist LATERAL operator velocity (the tunnel walls) [N per m/s, before the renderer's `linear_field_gain` trim]. Primary "tunnelized" knob -- raise for firmer walls. NOT confidence-scaled. |
| `policy_field.backward_damping_gain` | `40.0` | Resist BACKWARD operator velocity (motion against the twist at `j*`) [N per m/s]. Forward motion is always free regardless. |
| `policy_field.confidence_floor` | `0.3` | The tunnel is pure damping (no centering spring). Wall strength = `confidence_floor + (1 - confidence_floor) * robot_confidence`, so low-confidence regions make the walls softer but never below this fraction of full strength (still feelable). Set `1.0` to disable confidence scaling entirely. Range `[0, 1]`. |
| `policy_field.max_field_magnitude` | `20.0` | Safety cap on the field vector magnitude before the renderer. Set generously above the renderer's `max_force_n` so the renderer's cap is the operative limit. |
| `policy_field.include_anchor_feedforward` | `false` | For object-frame trajectories (left arm): when `true`, resist the operator's motion RELATIVE TO THE HELD OBJECT (subtract the object's tracked linear velocity first). Off by default. Independent of `object_feedforward_enabled` (autonomous blending only). |
| `policy_field.angular_enabled`, `max_angular_speed_radps` | `false`, `0.0` | Initial implementation is linear only -- the angular policy field is always zero for now (an angular tunnel resisting wrist rotation not concordant with the trajectory's angular twist at `j*` is a follow-up). |
| `right_trajectory_frame`, `left_trajectory_frame` | `"base"`, `"object"` | Per-arm `expected_trajectory_frame_by_arm` entry -- the frame each arm's `/prodmp/generalization/<arm>` messages are expected to declare (validated, not selected) -- see "Hybrid trajectory frames" above. |
| `left_skill_ready_topic` | `"/handover/left_skill_ready"` | Readiness handshake publisher (object-frame arms only). |
| `held_object_pose/twist/valid/id/owner_topic` | `/handover/held_object_*` | Live held-object anchor topics (object-frame arms only). |
| `object_pose_timeout_s`, `object_twist_timeout_s` | `0.3`, `0.3` | Staleness guards on the live anchor. |
| `max_object_pose_jump_m`, `max_object_rotation_jump_rad` | `0.15`, `0.7854` (~45°) | Single-tick discontinuity guards; invalidate the skill package rather than regenerate. |
| `max_trackable_object_linear/angular_speed_*` | `1.0` m/s, `3.0` rad/s | Above this speed, `alpha` is smoothly scaled toward 0. |
| `object_feedforward_enabled` | `true` | Enable the bounded anchor-motion feedforward term. |
| `max_object_feedforward_linear/angular_*` | `0.5` m/s, `1.5` rad/s | Clip bounds on the anchor-motion feedforward. |

### `dt` and the sample-indexed parameters

Four parameters are counts of (or per-) **trajectory samples**, and the number
of samples describing the same physical motion is set by `dt`. All four
therefore have to move *inversely* with `dt`, or they silently change meaning:

| Parameter | Physical quantity | At the shipped `dt = 0.01` |
| --- | --- | --- |
| `lookahead_steps` | `steps * dt` = look-ahead horizon [s] | 0.3 s |
| `nearest_search_window` | `window * dt` = search half-width [s] | 2.0 s |
| `policy_field.tangent_half_window` | `window * dt` = tangent window [s] | 0.2 s |
| `settle_motion_tol_m` | `tol / dt` = settle speed threshold [m/s] | 0.001 m/s |

Nothing in ROS parameter typing enforces this, and getting it wrong **fails
silently**. The case that motivated the check: `dt` was lowered `0.1 → 0.01`
while `settle_motion_tol_m` was left at `1e-4`. Per-sample motion shrinks
tenfold with `dt`, so the unchanged threshold marked the trajectory
"converged" ten times too early and `n_active` collapsed from 2432 samples
(33.2% of the rollout) to 1626 (22.2%) — a third of the reference amputated,
with no error raised anywhere. Restoring `1e-5` restored `n_active`.

`_validate_dt_coupled_params()` now logs all four physical equivalents at
startup and warns (never blocks) when one falls outside a plausible band:

```
[dt coupling] dt=0.01: lookahead_steps->0.3 s look-ahead horizon, ...
```

If you change `dt`, scale all four and check that line.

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
`[-gain, +gain]` scale (`gain` = `c_r_sigmoid_gain_lin`/`_ang`, default `10`);
the scaled human confidence `C_Hs` on its `[0, 0.5]`
scale; and the `alpha_lin`/`alpha_ang` authority bars.

## Design notes / boundaries

- This package only ever *reads* the ProDMP model and the generalized-path
  broadcast; the model is trained and the path is generalized entirely in
  `prodmp_processing`. Keep it that way — do not duplicate the ProDMP math
  here.
- The node owns one `ArmContext` per configured arm within a SINGLE process
  (see "Single process, two arm contexts" above); it does not launch a
  second process for the second arm. Confidence/spring/covariance-mapping
  parameters remain shared across contexts unless per-arm tuning is
  intentionally added later -- do not add per-arm tuning blocks unless the
  two learned skills demonstrably need different tuning.
- The task coordinator (`triago_teleop_arms/handover_task_coordinator.py`)
  owns WHICH arm may be assisted (`task_assistance_arm`); this package never
  infers that from grasp messages or from `/teleop/active_arm` alone -- it
  only reads the explicit `/handover/assistance_arm` selector plus the
  teleoperation runtime gate.
- An OBJECT-FRAME arm's held-object pose/twist callbacks are O(1) cache
  writes ONLY. The single place a `trajectory_frame == "object"` context's
  `mu_t_object`/`sigma_t_object`/... are (re)built is
  `_install_object_frame_tables` (invoked from the unified
  `_generalization_callback` when `msg.trajectory_frame ==
  TRAJECTORY_FRAME_OBJECT`), triggered by a NEW skill activation's fresh
  `generation_id` -- never by ordinary object motion. Do not add a
  live-regeneralization call site to any held-object callback; that is
  exactly the design this hybrid-frame refactor replaces.
- All grasp-specific parameters (pregrasp distances, etc.) live in
  `triago_teleop_arms`'s config and are passed down through the launch
  chain to `prodmp_processing`; this package should never hold its own copy
  of a grasp parameter.
