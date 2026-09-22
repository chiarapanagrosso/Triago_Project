# CONTEXT.md — for agents working on `haption_force_manager`

This file is maintained for AI coding agents (and future maintainers) picking
up work on this package. Read it before making changes. Keep it updated after
every step of ongoing work — it is the single source of truth for *why* the
code looks the way it does, not just *what* it does (that's what the code and
README.md are for).

## Where this refactor came from

This refactor is driven by a handoff document titled *"Haption Force Manager
Refactor — Implementation Handoff"* (repo: `chiarapanagrosso/Triago_Project`,
base branch: `feature/shared-autonomy-arbitrator`). The document is not
committed to the repo (it was supplied out-of-band to the implementing
agent), so this CONTEXT.md is the durable record of its content and intent.

Working branch: `feature/haption-force-manager`, branched from
`feature/shared-autonomy-arbitrator`.

## The problem being solved

`haption_force_manager` is strategy-oriented: one runtime parameter
(`feedback.strategy`) selects exactly one complete `HapticStrategyBase`
subclass, and each strategy currently owns *both* its ROS wiring and its
force equation. That is fine for isolated experiments, but the project now
needs a **factorial shared-autonomy experiment** with two independent axes:

- **F (haptic guidance factor):** off or on — does the operator feel an
  explicit ProDMP guidance force on top of the baseline clutch-sync feedback?
- **B (blending factor):** human-only or blended — does the QP execute the
  raw human reference, or a reference blended with ProDMP assistance
  (owned by `shared_autonomy_arbitrator`)?

Crossed, these give four experimental conditions:

| Condition | Executed QP reference | Explicit guidance |
|---|---|---|
| C   | human reference   | off |
| CF  | human reference   | on  |
| CB  | blended reference | off |
| CFB | blended reference | on  |

**Core experimental invariant:** CF and CFB must use *exactly* the same
explicit guidance law. The only difference between them is that the executed
QP reference is human-only in CF and blended in CFB. So
`W_guide^CF == W_guide^CFB` for identical operator/guidance inputs.

The old approach of picking `trajectory_guidance` for CF and
`blended_guidance` for CFB would change F *and* B at once, confounding the
experiment. Hence the refactor.

## Target architecture

Component-oriented, not strategy-oriented:

- **`W_sync`** (`SyncFeedbackComponent`) -- the common clutch synchronization
  spring-damper: `actual robot EE` vs. `executed QP reference`
  (`/qp/target_state/<arm>`). This is what the operator feels in *every*
  condition (C, CF, CB, CFB).
- **`W_guide`** (`GuidanceImpedanceFeedback`) -- the single canonical explicit
  ProDMP guidance spring-damper: `operator's raw teleop target`
  (`/teleop/target_state/<arm>`) vs. `ProDMP guidance target`
  (`/arbitrator/guidance_target/<arm>`), with per-axis covariance-derived
  stiffness scaling.
- **`SyncForceFeedback`** — the new composite strategy:
  `W_external = W_sync + (guidance_enabled ? W_guide : 0)`. **No
  `blending_enabled` branch anywhere in this equation.** B is *automatically*
  reflected because `W_sync` reads whatever is currently published on
  `/qp/target_state/<arm>` — human-only in C/CF, blended in CB/CFB. The force
  manager does not know or care which.
- `HapticStrategyBase` keeps owning: robot→Haption frame rotation, global
  continuous-feedback limiting, boundary-pulse synthesis, and separate
  publication to `virtuose/external_force_cmd` and
  `virtuose/pulse_force_cmd`. Components never do frame conversion.
- `force_router_node.cpp` keeps being the *sole* publisher of
  `virtuose/force_cmd`. It limits external + joystick + optional deadman hold
  to the continuous budget before admitting the separately identified pulse
  under duration/retrigger/peak guards. The router never learns about
  C/CF/CB/CFB.

## Non-negotiable invariants (do not violate these while working here)

1. Do **not** create four separate strategy classes for C/CF/CB/CFB.
2. Do **not** put an `if (blending_enabled)` branch inside the force
   equation. Blending is already reflected in the executed reference
   (`/qp/target_state/<arm>`) and belongs to `shared_autonomy_arbitrator`.
3. `W_sync`'s reference input is always `/qp/target_state/<arm>` (the
   *executed* reference, whatever it is).
4. `W_guide`'s operator anchor is always `/teleop/target_state/<arm>` (the
   *raw* operator command), **never** `/qp/target_state/<arm>` — using the
   (possibly blended) executed reference as the guidance anchor would couple
   B into F and make the guidance force collapse as blending authority grows.
5. Exactly one `W_guide` implementation is used for both CF and CFB **for a
   given renderer selection**. (Two interchangeable renderer implementations
   now exist -- "impedance" and "vector_field", added by the second handoff
   -- but switching renderers is a config-time choice, never a per-tick or
   per-condition branch, and both satisfy CF==CFB independently.)
6. `force_router_node.cpp` remains the only publisher of
   `virtuose/force_cmd`. New strategies publish to
   `virtuose/external_force_cmd` only.
7. Preserve the existing robot→Haption rotation and existing global safety
   limits (`feedback.max_force_n`, `feedback.max_torque_nm`,
   `router.max_force_n`, `router.max_torque_nm`).
8. Preserve the current clutch behavior: `haption_strategy_clutch.py`
   disables external feedback (`feedback_enabled=false`) while the clutch
   button is held, and re-enables it on release. Do **not** change this in
   this refactor (no "freeze-at-half-wrench" behavior yet).
9. Missing/stale *guidance* input degrades to sync-only feedback (never total
   silence). Missing/stale *actual state or executed reference* degrades to
   zero external feedback (matches existing "invalid strategy state ⇒ zero"
   behavior in every existing strategy).
10. *(Superseded)* Legacy strategies (`qp_residual`, `pose_error`,
    `workspace_boundaries`, `pulse_only`, `trajectory_guidance`,
    `blended_guidance`) were removed during the package cleanup. Only
    `clutch_shared_autonomy` and `workspace_boundaries` remain.

## Anti-patterns explicitly called out by the handoff (do not do these)

- `ClutchCStrategy` / `ClutchCFStrategy` / `ClutchCBStrategy` /
  `ClutchCFBStrategy` — four separate classes.
- Recomputing the arbitrator's `alpha` or `v_blend` inside
  `haption_force_manager`.
- Using the blended QP reference as the operator anchor for `W_guide`.
- Using `TrajectoryGuidanceStrategy` for CF and `BlendedGuidanceStrategy` for
  CFB (this is exactly the confound the refactor removes).
- Applying the robot→Haption transform separately inside `W_sync`/`W_guide`
  components (it belongs solely in `HapticStrategyBase`).
- Publishing more than one final force command directly to
  `virtuose/force_cmd`.
- Zeroing *all* external feedback just because the guidance stream is stale.
- Changing clutch-button semantics in the same patch as this structural
  refactor.

## Sandbox / verification environment

ROS 2 Humble, colcon, Eigen3, and ament are installed, but the shell does not
source `/opt/ros/humble/setup.bash` automatically. Builds must source it
explicitly and use `/tmp` build/install/log bases because the workspace parent
is read-only. Both verification layers are used:

- Plain C++17, no-ROS mirror/property tests (`test/test_*_pbt.cpp`) compile
  directly with `g++` and exercise large randomized sweeps.
- A real ROS/Eigen build compiles the production headers and nodes, followed
  by the registered `ament_cmake_gtest` suite.

`pytest` is not installed as a standalone command in this environment, so
Python launch files are checked with `py_compile`; ROS launch smoke testing
still belongs on the hardware workstation.

## File map (kept in sync with actual repo state — update as you go)

| File | Status | Notes |
|---|---|---|
| `include/haption_force_manager/model/haptic_types.hpp` | done | `CartesianState`, `Wrench6d`, `GuidanceInput` — Eigen only, no ROS. Mirror-tested in `test/test_haptic_types_mirror.cpp` |
| `include/haption_force_manager/components/first_order_filter.hpp` | done | `FirstOrderVectorFilter`. Mirror-tested in `test/test_first_order_filter_pbt.cpp` |
| `include/haption_force_manager/components/sync_feedback_component.hpp` | done | canonical `W_sync`. Mirror-tested in `test/test_sync_feedback_component_pbt.cpp`, incl. numerical-equivalence check vs. legacy `PoseErrorStrategy` formula |
| `include/haption_force_manager/components/guidance_impedance_feedback.hpp` | done | canonical `W_guide`. Mirror-tested in `test/test_guidance_impedance_feedback_pbt.cpp` |
| `include/haption_force_manager/ros_conversions.hpp` | done | `to_ros_wrench`/`from_qp_target`/`from_qp_pose_twist` -- thin, ROS-message-including helpers used by the strategy wrappers (not compiled here; verified by side-by-side review) |
| `include/haption_force_manager/strategies/sync_force_feedback.hpp` | done | composite strategy: `W_sync + (guidance_enabled && fresh ? W_guide : 0)`, no `blending_enabled` branch, freshness-based fail-safe (Point 15), debug wrenches (Point 23). Third handoff: added `left/right_policy_field_sub_` (`/arbitrator/policy_field/<arm>`) + `ArmData::policy_field_linear/angular/stamp`; `guidance_ready` is now RENDERER-SPECIFIC (`vector_field` checks only `policy_field_stamp`, no longer reads `guidance_target`). Invariant-tested in `test/test_sync_force_feedback_pbt.cpp`, including the CORE INVARIANT `W_guide^CF == W_guide^CFB` (unaffected by the third handoff -- re-verified after the change) |
| `include/haption_force_manager/strategies/workspace_boundaries_strategy.hpp` | kept (future use, not yet wired into SyncForceFeedback) | forwards/scales per-arm workspace/CBF wrenches from the QP stack |
| `include/haption_force_manager/haption_strategy_base.hpp` | unchanged | publication/safety boundary — do not move logic out of here |
| `src/feedback_node.cpp` | done | registered `clutch_shared_autonomy`, updated error message |
| `src/force_router_node.cpp` | unchanged | sole owner of `virtuose/force_cmd` |
| `config/haption_feedback.yaml` | done | added `feedback.clutch_shared_autonomy.*` namespace with handoff Point 20 defaults; all legacy params untouched. Third handoff: added `feedback.topics.policy_field_left/right`; lowered `guidance.vector_field.*` gains to conservative starting points; removed `guidance.vector_field.use_covariance_scaling/use_authority_scaling` (fields no longer exist on the config struct) |
| `launch/haption_feedback.launch.py` | done | strategy argument description now lists `clutch_shared_autonomy` (and `blended_guidance`, which was missing from the description even before this refactor) |
| `include/haption_force_manager/components/guidance_vec_field_feedback.hpp` | done | canonical `W_guide` "vector_field" renderer. Originally added for Objective C (second handoff); REWRITTEN for the third handoff ("TRIAGo Trajectory-Flow Policy-Field Guidance") to render a dedicated trajectory-flow policy field via direction-preserving norm bounding, instead of re-rendering the arbitrator's blending spring. gtest-tested in `test/test_guidance_vec_field_feedback.cpp` (rewritten); mirror-tested in `test/test_guidance_vec_field_feedback_pbt.cpp` (rewritten) |
| `test/test_*_pbt.cpp` | done (8 tests total) | `test_haptic_types_mirror.cpp`, `test_first_order_filter_pbt.cpp`, `test_sync_feedback_component_pbt.cpp`, `test_guidance_impedance_feedback_pbt.cpp`, `test_sync_force_feedback_pbt.cpp`, `test_guidance_vec_field_feedback_pbt.cpp` added across both handoffs, plus the 2 pre-existing pulse tests. All PASS via `g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic` with zero warnings. |
| `test/test_first_order_filter.cpp`, `test_sync_feedback_component.cpp`, `test_guidance_impedance_feedback.cpp`, `test_guidance_renderer_invariants.cpp`, `test_guidance_vec_field_feedback.cpp` | done (5 files, Objective A + C) | real `ament_cmake_gtest` tests against the actual production headers (not mirrors); wired into `CMakeLists.txt`/`package.xml`. Compiled+run in this sandbox against a local, non-committed Eigen3+gtest shim (see "Additional sandbox constraint" below) -- ALL PASS. |
| `README.md` | done | rewritten with composable-component architecture, C/CF/CB/CFB table + condition-to-parameter mapping, guidance-renderer selector, debug topics, strategy catalog, legacy annotation, testing instructions |

## Commit sequence being followed (mirrors handoff Section 9)

1. Bootstrap docs (this commit). **Done.**
2. Haptic types + LPF + `W_sync` + `W_guide` components, pure unit tests. Low risk. **Done.**
3. Refactor `pose_error` / `trajectory_guidance` to use the components. Medium risk (regression-sensitive) — verified against legacy formulas. **Done.**
4. Add `SyncForceFeedback` with guidance disabled by default. Low/medium risk. **Done** (debug topics/config/launch/registration wiring, i.e. commit sequence item 5, still pending).
5. Debug topics, freshness watchdogs, config/launch wiring. Low risk. **Done.**
6. (Out of scope for this session — requires `shared_autonomy_arbitrator` to actually publish the guidance topics, which it does not yet) Wire arbitrator guidance publishers and validate CF/CFB end-to-end on real hardware/ROS.

This refactor session's work (commit sequence items 1-5 above) is complete.
Item 6 is explicitly deferred -- see "Known gaps" below.

Each commit in this sequence is kept small and independently checkable, per
the user's request. Do not squash steps together.

## Objective A launch-selector status (second handoff)

`condition:=C|CF|CB|CFB` is now implemented in BOTH
`triago_teleop_arms/launch/teleop_arms_robot.launch.py` and
`teleop_arms_sim.launch.py`, via a shared `OpaqueFunction`
(`_resolve_condition_launch_config`) that imports the single mapping
definition from `triago_teleop_arms/triago_teleop_arms/condition_mapping.py`
(so the mapping cannot drift out of sync between the two launch files). When
`condition` is left at its default empty string, this is a complete no-op
and the pre-existing manual `mode`/`guidance_mode`/`feedback` workflow is
unchanged (backward compatible). A `guidance_renderer:=impedance|vector_field`
argument was also added to both launch files, forwarded as
`feedback.clutch_shared_autonomy.guidance.renderer` only when non-empty (see
Objective C below for the renderer itself). Both launch files were verified
with `python3 -m py_compile` and `ast.parse` in this sandbox (no `ros2 launch
--show-args` dry-run possible without a ROS 2 install -- flagged as a
follow-up verification step, see "Known gaps").

## CMakeLists.txt / package.xml note

Neither file required changes for this refactor: all new/changed
force-computation code lives in header-only `include/` files (picked up by
the existing `install(DIRECTORY include/ DESTINATION include)` rule), and
`src/feedback_node.cpp` (already compiled via the existing
`haption_manager_node` target) just gained one more `#include` and one more
`else if` branch. The `test/*.cpp` files are standalone, ROS-independent
binaries (see "Sandbox / verification constraints" above) and are NOT wired
into `CMakeLists.txt`/`ament_cmake_gtest` -- this matches the pre-existing
convention already used by `test/test_pulse_force_pbt.cpp` and
`test/test_pulse_feedback_integration.cpp`, which were also never registered
as CMake tests. If real `ament_cmake_gtest` coverage is added later (e.g. to
run these checks automatically in CI on a ROS 2 machine), that would need
new `find_package(ament_cmake_gtest)` / `ament_add_gtest(...)` calls in
`CMakeLists.txt` and a corresponding `test_depend` in `package.xml` --
tracked as a known gap below, not done in this session.

## Second handoff: completion, upstream contract, and vector-field guidance

A second handoff document ("Haption Force Manager — Completion, Upstream
Contract, and Vector-Field Guidance Handoff") was supplied after the first
refactor above landed and PR #12 was opened. It explicitly states the
existing W_sync/W_guide/SyncForceFeedback architecture is correct
and must NOT be redesigned. It asks for three additional objectives:

- **Objective A — finish the refactor properly**: replace mirror-only
  verification with tests that compile and instantiate the real production
  headers (via `ament_cmake_gtest`), and add a single `condition:=C|CF|CB|CFB`
  launch selector so experimenters don't have to hand-coordinate `mode`,
  `guidance_mode`, `feedback.strategy`, and YAML overrides.
- **Objective B — complete the upstream guidance contract**: make
  `shared_autonomy_arbitrator` actually publish
  `/arbitrator/guidance_target/<arm>` (pose = ProDMP look-ahead target,
  twist = `assist_lin`/`assist_ang`) and the covariance-derived stiffness
  scale topics that `SyncForceFeedback` already subscribes to but
  that nothing currently publishes. Without this, CF and CFB structurally
  exist but never actually feel guidance.
- **Objective C — add a `vector_field` guidance renderer**: a second,
  alternative way to render the SAME arbitrator guidance signal (assistive
  velocity field, closest analogue of the original repository's `pi_blend`),
  as a bounded `tanh`-shaped feed-forward force rather than a spring-damper.
  Selectable via `feedback.clutch_shared_autonomy.guidance.renderer:
  impedance|vector_field`. Must obey the same B-independence and CF==CFB
  invariants as the existing impedance renderer, and must not introduce a
  second upstream policy stack (it reuses `assist_lin`/`assist_ang` computed
  by the arbitrator, does not recompute anything).

This second handoff is likewise not committed to the repo; this section is
the durable record of it. See the per-objective progress notes in the file
map and commit-sequence sections below (updated as this second round of work
proceeds).

### Additional sandbox constraint: local Eigen3 + gtest shim (not committed)

To write and sanity-verify the new `ament_cmake_gtest`-based production
tests required by Objective A, this session built a **minimal, throwaway
Eigen3 + gtest shim** at `/projects/sandbox/.devshim/` (a sibling of the
repo checkout, NOT inside `Triago_Project/`, and NOT committed to git). It
implements only the small subset of `Eigen::Vector3d`, `Eigen::Quaterniond`,
`Eigen::AngleAxisd`, and `TEST`/`EXPECT_*` used by the production headers
under test, matching the standard Eigen3/gtest API surface and conventions
(Hamilton quaternion product, `AngleAxisd(quat)` canonicalized to angle in
`[0, pi]`, etc. -- verified against known reference cases, e.g. a 180°
rotation about X). Test files written against this shim use nothing beyond
that standard subset, so they are expected to compile unchanged against a
real Eigen3 + `ament_cmake_gtest` install.

**This shim is a sandbox convenience only.** It does NOT replace a real
`colcon build && colcon test --packages-select haption_force_manager` on a
ROS 2 workstation, which remains required before merging to a robot-facing
branch (see the Definition of Done in README.md and the checklist in the
second handoff document, Section 17).

## Objective B status (second handoff): upstream guidance contract — DONE

`shared_autonomy_arbitrator/arbitrator_node.py` now publishes the full
guidance contract `SyncForceFeedback` was already built to
consume:

- `/arbitrator/guidance_target/<arm>` (`triago_qp_msgs/QpTarget`): pose =
  `mu_t[j_target]` (position) + look-ahead orientation
  (`rotvec_to_quaternion(mu_t_ori[j_target], q0_nom)` when an orientation
  model is loaded, else the current reference orientation with zero angular
  assist); twist = `assist_lin`/`assist_ang` -- the SAME assistive velocity
  the node already computes for its own `v_blend`, not a second policy;
  `duration` = `gen_tau`.
- `/arbitrator/guidance_stiffness_scale_lin` / `_ang`
  (`geometry_msgs/Vector3`): per-axis covariance-to-stiffness mapping
  `scale_i = clamp(sigma_ref^2 / (sigma_ref^2 + variance_i), 0, 1)`,
  implemented once as `SharedAutonomyArbitrator._covariance_to_stiffness_scale`
  (new `guidance_stiffness_sigma_ref_m`/`_rad` parameters control
  `sigma_ref`).
- Startup/invalid-state policy (handoff Section 5.6) is satisfied by
  construction: the new `_publish_guidance_target` call in
  `_timer_callback` is placed AFTER the three pre-existing early-returns
  (`not _tables_ready`, inactive arm, grasp active), so nothing is published
  in any of those states -- the guidance topics simply go stale, which
  `SyncForceFeedback` already degrades from safely. When no
  orientation model is loaded, angular assist and angular stiffness scale
  are explicitly published as zero (not left stale).

CF and CFB are now structurally end-to-end wired. **Not yet done in this
session:** actually running this on a real robot/ROS 2 install to observe
`ros2 topic echo /arbitrator/guidance_target/<arm>` producing sane values
during a live trajectory -- see "Known gaps" below.

## Objective C status (second handoff): vector_field guidance renderer — DONE, SUPERSEDED

**Note: the vector_field renderer described in this section was
SUPERSEDED by the third handoff ("TRIAGo Trajectory-Flow Policy-Field
Guidance") -- see that section below for the current behavior.** This
section is kept for historical context (why the renderer was originally
built to re-render `assist_lin`/`assist_ang`, and why that made it feel
similar to `impedance`), but the CURRENT `GuidanceVecFieldFeedback`
does NOT work the way described immediately below any more.

Added `include/haption_force_manager/components/guidance_vec_field_feedback.hpp`
(`GuidanceVecFieldFeedback`, `PolicyFieldGuidanceConfig`,
`PolicyFieldGuidanceInput`): the "vector_field" alternative rendering of
`W_guide`, alongside the pre-existing "impedance" (`GuidanceImpedanceFeedback`).

- Renders the arbitrator's assistive velocity field
  (`assist_lin`/`assist_ang`, carried as the twist of
  `/arbitrator/guidance_target/<arm>`) directly, as a bounded per-axis
  feed-forward force: `raw_force_i = max_force * tanh(linear_field_gain *
  field_i / max_force)`. No position/pose comparison, no damping against
  handle velocity -- direction and intensity come entirely from the field.
  This is the closest analogue of the original reference implementation's
  belief-weighted policy velocity `pi_blend`; no second upstream policy is
  computed anywhere (it consumes exactly what the arbitrator already
  publishes).
- `PolicyFieldGuidanceInput` is a SEPARATE type from `GuidanceInput` (not a
  reused/partially-ignored one), so it is structurally impossible to feed a
  position/target error into this renderer.
- Stays in the robot frame; no manual Haption axis mapping (matches every
  other component -- `HapticStrategyBase` performs that rotation once,
  centrally, for the composed wrench).
- `SyncForceFeedback` gained exactly ONE additional selector,
  `feedback.clutch_shared_autonomy.guidance.renderer` (`"impedance"`
  default, or `"vector_field"`), validated in the constructor
  (`std::invalid_argument` on anything else). `compute_feedback_force()`
  gained exactly one nested branch INSIDE the existing single
  `guidance_ready` modality branch -- selecting which renderer component to
  call -- not a new per-tick branch on B. Both renderer components are
  `reset()` whenever guidance is not ready OR the other renderer is active,
  so switching renderers or losing freshness never leaves stale LPF state
  behind.
- `config/haption_feedback.yaml`'s previously-flat
  `feedback.clutch_shared_autonomy.guidance.*` namespace is now nested:
  `guidance.renderer` (selector), `guidance.impedance.*` (same values,
  renamed/nested, no numeric changes), and new `guidance.vector_field.*`
  (original repository's gains, adjusted only for the 250 Hz vs. ~150 Hz
  loop-rate difference -- explicitly NOT validated for this hardware).
  Cross-verified with a text-extraction script that every
  `declare_parameter<>()` string in the header has an exact match in the
  YAML and vice versa (29/29 parameter paths agree).
- `test/test_guidance_renderer_invariants.cpp` gained two more cases proving
  `GuidanceVecFieldFeedback` also satisfies executed-reference
  independence and CF==CFB agreement, mirroring the pre-existing impedance
  cases in the same file.

**Verification gap:** the full `SyncForceFeedback` header
(depends on `rclcpp::Node`, ROS message types, publishers/subscriptions)
could NOT be compiled in this sandbox -- building a full `rclcpp` shim was
judged out of proportion given the underlying math is already covered by
direct component-level gtest+PBT tests. The renderer-selector integration
was instead verified by: (1) careful manual re-read of the complete file
diff, (2) the parameter-path cross-check script above, and (3) compiling and
running the two components it wires together (individually, and via the
renderer-invariant tests). **A real `colcon build` on a ROS 2 workstation is
required to confirm this header actually compiles** before merging to a
robot-facing branch -- flagged again below.

## Third handoff: TRIAGo Trajectory-Flow Policy-Field Guidance

A third handoff document ("TRIAGo Trajectory-Flow Policy-Field Guidance")
was supplied after Objectives A/B/C above landed. It observed that the
`vector_field` renderer, as implemented for Objective C, rendered the SAME
spring-like assistive velocity the arbitrator used for autonomous blending
(`assist_lin`/`assist_ang`, carried on `/arbitrator/guidance_target/<arm>`'s
twist) -- which made it feel almost identical to the `impedance` renderer
(both were ultimately "trajectory error -> assistive spring velocity ->
force"). It directs replacing that with a **genuinely distinct**
trajectory-flow policy field: tangential progression along the generalized
ProDMP trajectory, plus normal recovery toward the trajectory corridor,
scaled by robot confidence. This field is a NEW, dedicated haptic policy
projection -- not a second learned model, not a second autonomous-control
stack, and not a reuse of the existing assistive spring.

**Architectural decision (unchanged from the prior two handoffs): policy
construction stays in `shared_autonomy_arbitrator`,
`haption_force_manager` only renders.** `shared_autonomy_arbitrator` already
owns the generalized ProDMP trajectory distributions, nearest-point
tracking, phase continuity, and per-arm confidence -- it is the correct
place to construct the field. `GuidanceVecFieldFeedback` must NOT
reconstruct any trajectory geometry; it must remain Eigen-only, ROS-free.

### What changed in this package

- **`GuidanceVecFieldFeedback`'s role changed**: it used to compute
  `raw_force_i = max_force * tanh(linear_field_gain * assist_lin_i /
  max_force)` per axis (i.e. re-render the arbitrator's blending-spring
  velocity). It now computes a direction-preserving, norm-bounded rendering
  of whatever field it is handed:
  ```
  scaled       = gain * field
  bounded_norm = limit * tanh(||scaled|| / limit)
  result       = scaled * (bounded_norm / ||scaled||)
  ```
  This is a genuinely different bounding law (per-axis tanh could rotate a
  multi-axis vector's direction whenever different axes saturated by
  different amounts; the new norm-based law preserves the input direction
  exactly). `PolicyFieldGuidanceInput` was simplified to contain ONLY
  `linear_field`/`angular_field` -- the `stiffness_scale_linear/angular`
  and `authority_linear/angular` fields, and the corresponding
  `use_covariance_scaling`/`use_authority_scaling` config flags, were
  REMOVED from this renderer (confidence is already encoded semantically in
  the field's normal-recovery component upstream; applying Cartesian
  elementwise scaling again here could distort the field's direction and
  would double-gate the same confidence signal). This is a DIFFERENT
  decision from `GuidanceImpedanceFeedback` (`impedance`), which keeps both
  scaling options -- the two renderers are no longer symmetric in this
  respect, and that asymmetry is intentional.
- **`SyncForceFeedback` gained a dedicated subscription pair**
  (`left/right_policy_field_sub_`, `geometry_msgs/msg/TwistStamped` on
  `/arbitrator/policy_field/<arm>`) and a new `ArmData::policy_field_linear/
  angular/stamp`. The `vector_field` branch of `compute_feedback_force()`
  now builds its `PolicyFieldGuidanceInput` from this NEW signal instead of
  `arm.guidance_target`'s twist -- `vector_field` no longer reads
  `guidance_target` at all.
- **Renderer-specific freshness** (handoff Section 8.2): `guidance_ready`
  used to require BOTH `arm.operator_stamp` and `arm.guidance_target_stamp`
  fresh, for either renderer. It is now branched: `impedance` keeps that
  same two-stamp check; `vector_field` requires ONLY `arm.policy_field_stamp`
  fresh. Missing/stale policy-field input still degrades to sync-only
  (`W_external = W_sync`), never to total silence -- `W_sync` is never
  zeroed just because guidance is unavailable.
- **No `blending_enabled`-shaped branch was introduced.** The renderer
  selector remains config-time-only and orthogonal to `condition`,
  `guidance_enabled`, `guidance_mode`, and upstream blending -- this
  invariant is unchanged from the prior two handoffs.
- **Test files were rewritten, not merely patched**, to match the new
  contract: `test/test_guidance_vec_field_feedback.cpp` (gtest, real
  header) now checks zero-field, small-field linearity, force-norm-never-
  exceeds-max, saturated-force-preserves-direction, LPF reset, torque-
  disabled, and angular-norm-limiting -- the old covariance/authority-
  scaling test cases were removed since those inputs no longer exist.
  `test/test_guidance_vec_field_feedback_pbt.cpp` (standalone C++17
  mirror) was rewritten to mirror `smooth_norm_bounded` instead of the old
  per-axis `tanh_bounded`. `test/test_guidance_renderer_invariants.cpp`
  needed only a comment fix (it already only touched `linear_field`, which
  is unaffected).
- **`config/haption_feedback.yaml`** gained
  `feedback.topics.policy_field_left/right` (new, separate from
  `guidance_target_left/right`, which is unchanged) and the
  `guidance.vector_field.*` numeric defaults were lowered to conservative
  starting points (`linear_field_gain: 33.6 -> 15.0`,
  `angular_field_gain: 0.54 -> 0.5`, `max_force_n: 4.2 -> 2.0`) because the
  new field contains a PERSISTENT tangential term while the operator is
  anywhere near the trajectory, unlike the old spring-like signal which
  decayed to zero at the target. `use_covariance_scaling`/
  `use_authority_scaling` were removed from this section entirely (the
  corresponding config struct fields no longer exist).

### What did NOT change in this package

- `GuidanceImpedanceFeedback` (`impedance`) and its subscriptions/config are
  completely unchanged.
- `SyncFeedbackComponent` (`W_sync`) is unchanged.
- The single `guidance_ready` per-tick modality branch structure in
  `compute_feedback_force()` is unchanged in SHAPE (still exactly one
  branch on whether guidance is enabled+ready, plus a config-time-only
  branch on which renderer to call) -- only the CONTENTS of the
  `guidance_ready` computation and the `vector_field` input-building branch
  changed.
- At that historical handoff, `HapticStrategyBase`'s frame conversion/global
  limiting/pulse overlay and `force_router_node.cpp` were unchanged. This was
  subsequently superseded by the Desktop force-tuning redesign below, which
  separates pulse routing and adds two-budget limiting.
- All the trajectory-flow field CONSTRUCTION (the math itself: tangent
  estimation, normal-displacement projection, capture weighting, confidence
  scaling) lives entirely in `shared_autonomy_arbitrator`'s new
  `policy_field.py` module and `arbitrator_node.py`'s
  `_compute_and_publish_base_frame_policy_field`/
  `_compute_and_publish_object_frame_policy_field` -- none of that math was
  duplicated or reimplemented in this package.

### Sandbox verification for this handoff

Same constraints as before (see "Sandbox / verification constraints"
above): no real ROS 2/colcon/Eigen3 toolchain. The refactored
`guidance_vec_field_feedback.hpp` and both rewritten test files were
sanity-compiled and run against the SAME local, non-committed Eigen3+gtest
shim described above (extended slightly: added `Eigen::Quaterniond::
w()/x()/y()/z()` accessors and an `EXPECT_NE` macro, neither of which this
handoff's new code actually needed -- they were missing gaps in the
pre-existing shim, found while re-verifying the UNCHANGED
`test_sync_feedback_component.cpp`/`test_guidance_renderer_invariants.cpp`
still compile after this refactor). All resulting binaries pass:
`test_guidance_vec_field_feedback` (7/7), `test_guidance_renderer_
invariants` (4/4), `test_guidance_vec_field_feedback_pbt` (zero-field,
direction-preservation + cap over 2000 randomised trials, LPF first-step,
reset-clears-state), plus every pre-existing test re-run for regression
(`test_first_order_filter[_pbt]`, `test_sync_feedback_component[_pbt]`,
`test_guidance_impedance_feedback[_pbt]`, `test_clutch_shared_autonomy_pbt`,
`test_haptic_types_mirror`). A real `colcon build` on a ROS 2 workstation
remains required before merging to a robot-facing branch -- this is an
ADDITIONAL instance of the pre-existing "Known gaps" item, not a new
category of gap.

### Hardware-feedback refinement: flow field -> anisotropic TUNNEL

After the first hardware test of the third-handoff `vector_field` renderer,
the operator reported that (a) moving laterally away from the trajectory did
NOT feel restrictive, and (b) what they actually want is a "tunnel": FREE
along the trajectory's twist direction at `j*`, RESISTIVE in
non-concordant (lateral / backward) directions -- keyed to the twist at the
CURRENT nearest point `j*`, NOT `j*+lookahead`.

`shared_autonomy_arbitrator`'s `policy_field.py` was reworked from
`compute_trajectory_flow_field` to `compute_tunnel_field` (anisotropic
virtual fixture).

FIRST tunnel iteration (still had issues) used three terms, including a
`centering_gain * robot_confidence * e_normal` position-spring pull toward
the centerline. On hardware that oscillated: a POSITION SPRING rendered
against a haptic device is a virtual wall that stores energy and buzzes
under the discrete-time + filter + device-dynamics loop. The operator also
asked for (i) walls that resist ONLY leaving (returning always free), and
(ii) walls that soften with low confidence but stay feelable, with W_sync
always the dominant term.

CURRENT design (`compute_tunnel_field`) is therefore PURE DISSIPATIVE
DAMPING -- no position spring at all -- with asymmetric, confidence-floored
walls:

```
v_par, v_perp = decompose(operator_velocity, tangent_at_j_star)
conf_factor   = confidence_floor + (1 - confidence_floor) * robot_confidence
outward       = -e_normal / ||e_normal||          # away from centerline
leaving_speed = v_perp . outward                  # > 0 == moving away
lateral  = -lateral_damping_gain  * conf_factor * max(0, leaving_speed) * outward   # resist ONLY leaving
backward = -backward_damping_gain * conf_factor * min(0, v_par) * tangent           # resist ONLY backward
field    = lateral + backward
```

Consequences: (a) no position spring -> the reported oscillation source is
gone; (b) the field is EXACTLY ZERO whenever the operator is not actively
leaving (forward / returning / at rest) -> W_sync is the only external force
at steady state, i.e. W_sync dominant by construction; (c) returning toward
the path (inward lateral motion) is never resisted; (d) the walls scale with
confidence but never below `confidence_floor` (default 0.3) of full strength.

This is a CONSTRUCTION change in `shared_autonomy_arbitrator`, not this
package. In `haption_force_manager` the ONLY changes were config
(`config/haption_feedback.yaml`): `vector_field.linear_field_gain`
`15.0 -> 1.0` (the wall damping now lives in the arbitrator's
`policy_field.*` gains, which output force-shaped units; `linear_field_gain`
is now a unitless master trim), `max_force_n` `2.0 -> 4.0` (a 2 N wall is
imperceptible; kept below peak W_sync so W_sync dominates), and `lpf_alpha`
`0.09 -> 0.15`. `GuidanceVecFieldFeedback` itself is UNCHANGED across
both tunnel iterations -- it still just direction-preservingly bounds
whatever field it is handed, so its rewritten gtest/PBT tests still pass
unchanged.

Still deferred (flagged to the operator, who asked for it but wanted the
linear behavior fixed first): the torque/angular channel. The `vector_field`
renderer's angular field is still hard-zero, so no guidance torque is felt
-- an angular tunnel (resist wrist rotation not concordant with the
trajectory's angular twist at `j*`) is the natural next step. (`W_sync`
torque is a separate channel and is unaffected.)

## Field-testing note: torque is enabled by default

All three `enable_torque` parameters (`sync`, `guidance.impedance`,
`guidance.vector_field`) now default to `true` in both the C++ header
defaults and `config/haption_feedback.yaml`. The
`/haption_force_manager/debug/guidance_wrench` and `debug/sync_wrench`
topics will show non-zero torque components when the corresponding inputs
are active. To disable torque for stability debugging, override
`enable_torque: false` for the relevant channel via a parameter override at
launch.

## Package cleanup

The legacy/unused strategy files were removed from the package:

- `pose_error_strategy.hpp` (was a thin wrapper over SyncFeedbackComponent)
- `trajectory_guidance_strategy.hpp` (was a thin wrapper over GuidanceImpedanceFeedback)
- `blended_guidance_strategy.hpp` (legacy alternative experiment)
- `qp_residual_strategy.hpp`
- `pulse_only_strategy.hpp`

Only two strategies remain:
- `clutch_shared_autonomy` -- the canonical composite strategy for all
  C/CF/CB/CFB conditions.
- `workspace_boundaries` -- kept for future integration as a component but
  not yet wired into SyncForceFeedback.

The corresponding parameter blocks (`feedback.qp_residual.*`,
`feedback.pose_error.*`, `feedback.trajectory_guidance.*`,
`feedback.blended_guidance.*`) were removed from
`config/haption_feedback.yaml`. `feedback_node.cpp` now only registers the
two remaining strategies. `test/test_trajectory_guidance_regression_pbt.cpp`
was deleted (tested the now-removed strategy). `ros_conversions.hpp` was
cleaned to remove `from_ros_wrench()` and `from_qp_pose()` (only used by
deleted strategies).

## Virtuose Desktop force tuning

`config/haption_feedback_desktop.yaml` is the default hardware profile used
by the force-manager and robot teleoperation launches. Its translation-only
tuning is based on the Desktop's documented 3 N continuous / 10 N peak force,
0.2 Nm continuous / 0.8 Nm peak torque, 1000 N/m stiffness ceiling, and 350 g
apparent inertia. It deliberately treats the continuous rating as the command
budget; the peak rating is not an operating target.

Current settings:

- Every persistent source is contained by a 2.8 N combined continuous norm
  cap. The separately identified pulse has a 4 N source cap, an initial 6 N
  resulting-force operating peak, and a 10 N absolute hardware backstop.
- Torque is hard-disabled in every component and at the router; the inactive
  torque-cap backstops are no greater than the 0.2 Nm continuous rating.
- W_sync is 30 N/m + 3 Ns/m. This yields 0.3/1.5/2.7 N spring force at
  10/50/90 mm tracking error before damping and norm limiting, and uses only
  3% of the documented stiffness ceiling.
- Impedance W_guide is 20 N/m + 2 Ns/m, with a 40 mm position-error bound and
  a 1.2 N component cap.
- Vector-field W_guide uses a 0.20 master trim and a 1.2 N component cap. With
  the upstream default 40 Ns/m tunnel damping, the effective pre-cap damping
  is 8 Ns/m.
- Both guidance renderers use LPF alpha 0.12. At their 250 Hz computation
  rate this is approximately a 5 Hz cutoff / 31 ms time constant.
- The released-deadman hold uses 20 N/m + 3 Ns/m and is independently capped
  at 2.8 N before continuous-source composition.
- The Desktop boundary cue is a non-reversing 40 ms half-sine. Its direction
  is `robot_to_haption_rotation * (-event.outward_normal)`, so it pushes inward
  toward the valid workspace. The event frame must be `base_footprint` and the
  normal must be finite/non-zero or the pulse is suppressed. Magnitude is
  `min(2 N + 10 Ns/m * outward_speed, 4 N)`.
- Router watchdogs reject stale persistent inputs after 100 ms and pulse input
  after 80 ms. A pulse is admitted for at most 40 ms and no more than once per
  second. The 6 N operating peak can be raised independently toward the 10 N
  hardware backstop only after physical commissioning and confirmation of the
  device-specific permitted peak duty cycle.
- `haption_interface` is configured at 250 Hz to match the manager/router, so
  the 40 ms half-sine has ten requested command samples.
- The config-based Virtuose bridge is the last safety layer: it rejects
  non-finite commands, reapplies the 10 N / translation-only hardware limit,
  and sends zero if `virtuose/force_cmd` is stale for more than 25 ms. This
  closes the prior failure mode where a router crash could repeat its last
  peak command indefinitely. It also rejects `force_factor > 1.0`, preventing
  SDK-side amplification after the 10 N software clamp.

These are analytical baseline values, not proof of closed-loop stability on
a particular physical device: the robot/QP/network delays and operator grip
are part of the loop. The README therefore documents staged commissioning
(C first, then each CF renderer, then CB/CFB), small gain increments, command
norm monitoring, and stop conditions. `virtuose.force_factor` must remain
1.0 or the force budget is invalidated. The legacy
`config/haption_feedback.yaml` remains higher-force/torque-enabled and must
not be described as Desktop-safe.

Verification for this tuning: the Desktop YAML parsed successfully with
PyYAML; explicit envelope assertions for both force/torque boundaries,
torque-disable state, stiffness ceiling, and subordinate guidance caps all
passed. Eight standalone C++17 component/composition mirror tests compiled
warning-free and passed, including rewritten pulse-direction and two-budget
router property tests; the configured worst-case one-second Cartesian-force
RMS proxy was 2.936 N. Python syntax checks also passed. A real colcon build
was then run after sourcing ROS Humble: `triago_qp_msgs`,
`haption_force_manager`, and `haption_interface` all built successfully in
isolated `/tmp` directories, compiling the production strategy, router, and
device bridge. The registered gtest suite reported 31 tests, zero failures. A
physical-device trial is still required.

## Known gaps / follow-up work (deliberately out of scope here)

- No live Haption Desktop was connected in this session. Verify the inward
  direction at every workspace face with the 6 N operating cap before raising
  it, and obtain the permitted 10 N peak duration/duty cycle from Haption for
  the exact device revision.
- `arbitrator_node.py`'s new publisher code was verified with
  `python3 -m py_compile` and `ruff check --select F,E9` (no undefined
  names, no unused imports, no syntax errors) plus a standalone plain-Python
  re-derivation of the covariance-to-stiffness scalar math (monotonicity,
  bounds, the sigma_ref crossover point) -- but NOT run against a live
  `rclpy`/numpy install in this sandbox (neither is available here). Verify
  with `ros2 topic echo` on a real workstation before relying on it
  operationally.
- The new `condition:=`/`guidance_renderer:=` launch wiring in
  `triago_teleop_arms` has syntax-level verification via
  `python3 -m py_compile` and `ast.parse`; it has not been exercised as a full
  live launch graph with the robot and Haption device connected.
- The `test/test_*_pbt.cpp` mirror files are still not wired into
  `ament_cmake_gtest`/CMake (matching the pre-existing convention for the two
  original pulse tests) -- they remain supplementary regression checks per
  the second handoff. The NEW `test/test_*.cpp` production-header tests
  (added for Objective A, see below) ARE wired into `ament_cmake_gtest` in
  `CMakeLists.txt` and `package.xml`.

## Sync velocity filter: added, then reverted (superseded by the ringing diagnosis below)

`SyncFeedbackComponent` gained a `velocity_lpf_alpha` config (first-order LPF
on `actual_robot`'s velocity before the damping term, defaulting to `1.0` =
no filtering so legacy-default gains stay numerically exact) on the
hypothesis that raw `/joint_states`-derived velocity noise in `ee_real` was
being amplified by `sync.*_damping_ns_per_m` into audible buzz. The Desktop
profile initially shipped `velocity_lpf_alpha: 0.12` to match the guidance
renderers' cutoff. On hardware this made the operator's reported vibration
WORSE, not better.

A live capture with `haption_force_diagnostics.py` (see its two new panels
below) during a reproduced vibration event showed: the "actual EE velocity"
(`ee_real`, the exact signal the filter touches) stayed essentially flat and
uncorrelated with the burst, while `W_sync`'s position error swung from a
steady ~6 cm baseline to over 13 cm exactly when the burst hit, in sync with
a large spike in the Haption DEVICE's own measured velocity (a *different*
signal -- the operator's hand, not the robot). This is the signature of a
large, sustained tracking-error swing (the reference outrunning what the
robot can actually track) that rings at a direction reversal -- a
stored-spring-energy event, not sensor noise -- and adding phase lag to the
damping term's input made that ring worse, exactly as this file's own
"position spring... buzzes under the discrete-time + filter + device-dynamics
loop" note (the tunnel-field history above) already predicted for filters in
general. `velocity_lpf_alpha` was reverted to `1.0` in
`haption_feedback_desktop.yaml`. The component and parameter are kept (a
real, uncorrelated velocity-noise case would still want it), but the Desktop
default no longer applies it speculatively.

The `haption_force_diagnostics.py` dashboard gained two panels to
distinguish these cases without guessing: `position_error` (`actual_robot -
executed_reference`, reconstructed from `/qp_debug/ee_real` +
`/qp/target_state/<arm>` + `/virtuose/active_arm`) and `ee_actual`
(`ee_real`'s UNFILTERED velocity for the active arm -- explicitly NOT the
same signal as the pre-existing "Virtuose linear velocity" panel, which is
the device's own measured speed). See README.md's "Diagnosing vibration/buzz"
section.

Root-cause candidate for the underlying tracking-lag swing itself (not yet
fixed at the time of writing, tracked separately): `target_manager`'s
`haption.max_linear_speed_mps`/`max_angular_speed_radps` were `0.0`
(disabled) in both `teleop_sim.yaml` and `teleop_robot.yaml`, so nothing
capped how far the reference could run ahead of the robot's actual tracking
speed. Set to `0.3`/`1.5` as a starting point.

## Boundary pulse removed; replaced by an always-on proximity vibration warning

> **SUPERSEDED (2026-09-21):** the proximity vibration described here was
> removed and replaced by the grasp-module cues (see the last section of this
> file). `proximity_vibration_component.hpp` and the `/perception/bounding_boxes`
> subscription no longer exist.

The discrete workspace-boundary pulse (`feedback.pulse.*` on
`HapticStrategyBase`, `router.pulse.*`/`router.peak_max_force_n` on the
router, the `damped_sine`/`half_sine` waveform code, `on_boundary_event()`,
`WorkspaceBoundaryEvent` subscription, and the two dedicated pulse test
files) has been REMOVED ENTIRELY, per an explicit operator request: replace
it with a continuous, always-active-alongside-`W_sync` warning instead of a
discrete boundary-crossing transient. Everything this section's earlier
history describes about the pulse (waveform choice, the 2.8/6/10 N
three-tier budget, the router's peak-admission state machine, the `40 ms`
half-sine, `virtuose/pulse_force_cmd`) is HISTORICAL -- none of it exists in
the code anymore. `haption_force_router` now has a simple two-tier budget:
`router.continuous_max_force_n` (everything persistent, including the new
warning) then `router.max_force_n` (hardware backstop).

`ProximityVibrationComponent` (`components/proximity_vibration_component.hpp`)
is the replacement: a continuous sinusoidal buzz, amplitude ramping from 0 at
`warning_distance_m` to `max_amplitude_n` at `danger_distance_m`, along the
axis away from the nearest known obstacle. `SyncForceFeedback`
always calls it and sums its output directly into `sync.force` before
publishing `debug/sync_wrench` -- there is deliberately NO enable flag and NO
`guidance_enabled`-style gating, matching the request that it be "always
active with sync force." It resets on the same two occasions
`sync_component_`'s velocity filter does (arm switch, stale actual/reference
data) via a new `sync_filter_arm_` != `current_active_arm_` check at the top
of `compute_feedback_force()` -- note this check was ALSO necessary for the
pre-existing sync filter reset, which turned out not to fire on a plain arm
switch (both arms' topics stay continuously fresh regardless of which is
active; only a genuine stale gap tripped the old reset branch).

Obstacle geometry is read from `/perception/bounding_boxes`
(`visualization_msgs/msg/MarkerArray`), the SAME topic
`triago_cbf_constructor`'s `obstacleCallback` already consumes for collision
geometry (ns = obstacle name, `DELETEALL`/`DELETE` actions, `pose`+`scale`
per marker) -- deliberately NOT `PerceivedScene`'s `ROLE_OBSTACLE` field,
which nothing in this codebase actually populates or consumes for obstacles
today. Unlike the CBF's exact per-shape (box/cylinder/sphere) FCL geometry,
this is intentionally a single conservative bounding sphere (half the scale
diagonal) regardless of `marker.type`, per an explicit operator choice
("point-distance, reference EE only" -- simplest option) since this is a
warning cue, not a safety boundary. The proximity check runs on the
COMMANDED REFERENCE's position (`arm.executed_reference.position`, the same
input `W_sync` already reads), not the actual robot's position -- this is the
entire point: the QP/CBF filter may keep the real robot safe while the
operator is still steering the target into a collision, and this warning is
meant to be felt regardless of what the QP does downstream.

Verification: `sync_feedback_component.hpp`, `proximity_vibration_component.hpp`,
and the four pre-existing `test/test_*.cpp` gtest suites plus
`test_sync_feedback_component_pbt.cpp` were compiled/run standalone against
the real headers with system Eigen3 + gtest (`-Wall -Wextra -Wpedantic`,
zero warnings, all passing) -- this validates the sync-filter and
proximity-vibration MATH directly. `sync_force_feedback.hpp`
(the ROS-dependent wiring: the new obstacle subscription, member
declarations, and `compute_feedback_force()` integration) was reviewed by
hand rather than compiled in this sandbox: reconstructing a correct
multi-package `-I` include path for `rclcpp`/`geometry_msgs`/`triago_qp_msgs`
via shell globbing repeatedly produced glibc header corruption unrelated to
this package's own code, and was not worth further sandbox time given the
component-level math was already validated directly. **A real `colcon build
--packages-select haption_force_manager`, plus a live launch, is still
required before trusting this on hardware** -- the workspace's own build
cache also has stale cross-machine absolute paths from before a machine
switch (unrelated to this change, but blocking `colcon build` in this
session; a full rebuild is needed regardless of this change).

## Root cause of the vibration found: cross-process damping + wrong velocity API + no slew limit (2026-09-18)

Traced by comparing this workspace against the operator's separate reference
implementation (`/home/usainbot/exchange/ros2-ws/src`, NOT part of this
repo/workspace and not modified) -- `haption_interface` and
`haption_teleoperation` packages there implement the same C/CF/CB/CFB
conditions and are reported healthy (no vibration). Three concrete
mismatches found, all fixed here:

1. **Cross-process, non-passive damping (the primary cause).** The
   reference's every force-manager variant (`haptic_force_manager_C/CF/CB/
   CFB.py`) hardcodes damping OFF (`ENABLE_GLOBAL_DAMPING* = False`,
   `Kd_sync = 0.0`) with an identical comment in each: "a damper is only
   passive if applied in the same tick its velocity was measured, which a
   separate process cannot guarantee." ALL velocity-dependent damping in the
   reference lives inside `virtuose_server_node.cpp`'s single 150 Hz loop,
   applied using velocity read at the top of THAT SAME tick.
   `SyncFeedbackComponent`/`GuidanceImpedanceFeedback` here violated this
   directly: `linear_damping`/`angular_damping` were nonzero
   (`sync.linear_damping_ns_per_m: 3.0` etc. in both configs) and computed
   inside `haption_manager_node` -- a separate process from the device
   server -- using `actual_robot.linear_velocity` sourced from
   `/qp_debug/ee_real`, itself published by a THIRD process
   (`qp_controller_node`). That is at least one ROS-topic hop before the
   damping law even sees the velocity, plus more hops (`haption_manager_node`
   -> `force_router_node` -> `virtuose_server_node_config`) before the
   resulting force reaches the actuator. A damper with unbounded,
   non-deterministic delay between measurement and application can inject
   energy instead of dissipating it -- this fully explains the previously
   undiagnosed "burst concentrated at a position-error direction reversal,
   real device motion that isn't human" symptom (see live captures discussed
   in this session), and retroactively explains why adding filter lag via
   `sync.velocity_lpf_alpha` made it WORSE: it widened an already-nonpassive
   delay window further.
   **Fix**: zeroed `sync.*_damping_*` and `guidance.impedance.*_damping_*`
   in both `haption_feedback.yaml` and `haption_feedback_desktop.yaml`
   (computing damping here can never be passive regardless of the gain
   value); moved damping into `haption_interface/src/
   virtuose_server_node_config.cpp`'s `TimerCallback()`, applied using the
   DEVICE's own velocity reading in the same tick as `virtSetForce`, exactly
   mirroring the reference's `virtuose_server_node.cpp:279-296`. New
   live-tunable params: `virtuose.damping_lin_ns_per_m` (0.35, matches
   reference) / `virtuose.damping_ang_nms_per_rad` (0.01, scaled down from
   the reference's 0.025 by our smaller `max_torque_nm` envelope: 0.20 vs
   their 0.5 Nm) in `virtuose_config.yaml`.

2. **`virtGetSpeed` instead of `virtGetPhysicalSpeed`.** Every reference
   file (`haption_interface/src/virtuose_server_node.cpp:128`,
   `haption_teleoperation/src/virtuose_server_node.cpp:162`, both
   `virtuose_server_node_VIRTMECH.cpp` variants, in BOTH trees) calls
   `virtGetPhysicalSpeed` exclusively. Our active node,
   `virtuose_server_node_config.cpp`, called `virtGetSpeed` instead, with
   `virtGetPhysicalSpeed` left commented out immediately above it and no
   comment anywhere explaining the switch -- almost certainly an accidental
   change that was never reverted. **Fix**: reverted to `virtGetPhysicalSpeed`.

3. **No command slew-rate limiter.** The reference's `virtuose_server_node.cpp`
   rate-limits the incoming (possibly-discontinuous, cross-process) force
   command BEFORE damping/clipping, every tick (`SlewLimit`, capped at
   `slew_lin_`/`slew_ang_` N/s and Nm/s), specifically because "every force
   manager shares `current_force`, so a mode switch steps it in one tick."
   We only had a magnitude clamp (`LimitCommand`), which does nothing to
   prevent a step change in force -- exactly what excites mechanical
   resonance/ringing on a reversal, mode switch, or arm switch. **Fix**:
   added an identical `SlewLimit` helper and applied it in
   `virtuose_server_node_config.cpp` before damping/clipping. New
   live-tunable params: `virtuose.slew_lin_n_per_s` (10.0, matches
   reference) / `virtuose.slew_ang_nm_per_s` (2.4, scaled down from the
   reference's 6.0 by the same `max_torque_nm` ratio) in
   `virtuose_config.yaml`.

Verification: `virtuose_server_node_config.cpp` compiled clean via
standalone `g++ -fsyntax-only` against the real rclcpp/geometry_msgs headers
(zero errors, only the pre-existing rclcpp deprecation warning unrelated to
this change). All three edited YAML configs parse via `yaml.safe_load`.
**Not yet tested on real hardware** -- awaiting the operator's test run,
which is the actual validation this fix needs.

## Grasp-module cues replace the proximity vibration (2026-09-21)

Operator request: the device must be kept still while the grasp module owns the
arm, the vibration feature switches from obstacle proximity to signalling
ownership, and pulses announce the grasp-ready condition.

* While `triago_teleop_arms` reports the active arm as owned by a non-teleop
  owner (`virtuose/autonomous_motion`), `force_router_node.cpp` (the sole
  publisher of `virtuose/force_cmd`) suppresses external + joystick force
  (`W_sync = K (p_actual - p_ref)` would otherwise drag the handle against the
  gripper: the autonomous target leads the arm), parks the device with
  `router.ownership_hold.*` anchored at the handle pose when ownership starts,
  and adds a light constant vibration. The hold fades out over
  `release_ramp_s`; the vibration stops within `cue.ownership.ramp_s`.
* `ready` / `lost` one-shot cues (`virtuose/haptic_cue`) are pulses generated
  by `HapticCueComponent` (Eigen-only, `test/test_haptic_cue_component.cpp`).
  `lost` has a different rhythm (two weaker taps) so it cannot be mistaken for
  `ready`; both are rate-limited and suppressed while ownership is active.
* The bridge (`haption_interface/virtuose_server_node_config.cpp`) slew-limits the
  whole `virtuose/force_cmd` at `virtuose.slew_lin_n_per_s` = 10 N/s, which flattened
  the first cue version (0.3 N buzz, 2 N taps) to almost nothing. Cues therefore go on
  `virtuose/cue_force_cmd` (router `router.cue.separate_channel`) and are added in
  the bridge after the slew limit and before the 10 N clamp. Defaults were raised
  to 1.5 N buzz, 6 N READY, 4.5 N LOST -- which then proved too strong on the
  device (the unipolar taps also pushed the operator's hand out of the ready
  pose). Then tuned on the device to 0.5 N at 40 Hz buzz, 2.25 N READY, 2 x 1.25 N LOST, capped by
  `router.cue.max_force_n` = 4 N, and pulses are Hann-windowed whole-cycle
  bursts (`router.cue.pulse_frequency_hz` = 50) with zero net impulse.
* Fail-safe: a stale ownership flag means "not owned" (device released), never
  a permanent hold. Cues are transient and bounded by the router's hardware
  backstop.
* `proximity_vibration_component.hpp`, its parameters and the obstacle
  subscription in `SyncForceFeedback` were deleted.
* Verified: `colcon build` + `colcon test` of this package (39 tests) in a
  scratch overlay, and a live router integration run (ownership hold -3 N at
  5 cm with 60 N/m, ext force suppressed while owned, ready peak 2 N, lost = 2
  taps, retrigger guard, stale flag released). Not yet tried on the device.
