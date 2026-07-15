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

- **`W_sync`** (`SyncFeedbackComponent`) — the common clutch synchronization
  spring-damper: `actual robot EE` vs. `executed QP reference`
  (`/qp/target_state/<arm>`). This is what the operator feels in *every*
  condition (C, CF, CB, CFB). This is exactly what `PoseErrorStrategy`
  already computes — it becomes the regression anchor.
- **`W_guide`** (`GuidanceFeedbackComponent`) — the single canonical explicit
  ProDMP guidance spring-damper: `operator's raw teleop target`
  (`/teleop/target_state/<arm>`) vs. `ProDMP guidance target`
  (`/arbitrator/guidance_target/<arm>`), with per-axis covariance-derived
  stiffness scaling. This is what `TrajectoryGuidanceStrategy` already
  computes — it becomes the second regression anchor.
- **`ClutchSharedAutonomyStrategy`** — the new composite strategy:
  `W_external = W_sync + (guidance_enabled ? W_guide : 0)`. **No
  `blending_enabled` branch anywhere in this equation.** B is *automatically*
  reflected because `W_sync` reads whatever is currently published on
  `/qp/target_state/<arm>` — human-only in C/CF, blended in CB/CFB. The force
  manager does not know or care which.
- `HapticStrategyBase` keeps owning: robot→Haption frame rotation, global
  force/torque limiting, the boundary-pulse overlay, and publication to
  `virtuose/external_force_cmd`. Components never do frame conversion.
- `force_router_node.cpp` keeps being the *sole* publisher of
  `virtuose/force_cmd` (external + joystick + optional deadman hold, final
  limits). The router never learns about C/CF/CB/CFB.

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
10. Legacy strategies (`qp_residual`, `pose_error`, `workspace_boundaries`,
    `pulse_only`, `trajectory_guidance`, `blended_guidance`) must keep
    working exactly as before. `blended_guidance` is retained as a
    documented legacy/alternative experiment, not deleted.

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

## Sandbox / verification constraints for this session

**There is no ROS 2 / colcon / Eigen3 toolchain available in this sandbox**
(no `colcon`, no `ros2`, no `eigen3-devel`, no network access to install
either — `dnf` cannot reach package mirrors here). This means:

- New header-only components **cannot be compiled against real ROS 2/Eigen
  headers in this session**. They are written to compile *once ported to a
  ROS 2 workspace*, following the exact style/signatures specified in the
  handoff document (Eigen types, `rclcpp` in strategy headers only, never in
  `model/` or `components/` headers).
- Verification in this session instead follows the **existing repo
  convention** established by `test/test_pulse_force_pbt.cpp` and
  `test/test_pulse_feedback_integration.cpp`: a *plain C++17, no-Eigen,
  no-ROS* mirror of the new math, compiled directly with `g++`/`clang++` (both
  available in this sandbox) and run as a property-based/regression test with
  a fixed RNG seed. Each new component gets a `test/test_<component>_pbt.cpp`
  mirroring its math this way.
- These mirror tests are a **substitute for, not a replacement of**, real
  `colcon build` + `ament_cmake_gtest` verification. Anyone continuing this
  work on a machine with ROS 2 installed MUST additionally run a real
  `colcon build --packages-select triago_qp_msgs haption_force_manager` and
  the real gtest suite before merging. This is called out again in the
  Definition of Done section of README.md.

## File map (kept in sync with actual repo state — update as you go)

| File | Status | Notes |
|---|---|---|
| `include/haption_force_manager/model/haptic_types.hpp` | done | `CartesianState`, `Wrench6d`, `GuidanceInput` — Eigen only, no ROS. Mirror-tested in `test/test_haptic_types_mirror.cpp` |
| `include/haption_force_manager/components/first_order_filter.hpp` | done | `FirstOrderVectorFilter`. Mirror-tested in `test/test_first_order_filter_pbt.cpp` |
| `include/haption_force_manager/components/sync_feedback_component.hpp` | done | canonical `W_sync`. Mirror-tested in `test/test_sync_feedback_component_pbt.cpp`, incl. numerical-equivalence check vs. legacy `PoseErrorStrategy` formula |
| `include/haption_force_manager/components/guidance_feedback_component.hpp` | done | canonical `W_guide`. Mirror-tested in `test/test_guidance_feedback_component_pbt.cpp` |
| `include/haption_force_manager/ros_conversions.hpp` | done | `to_ros_wrench`/`from_ros_wrench`/`from_qp_target`/`from_qp_pose_twist`/`from_qp_pose` — thin, ROS-message-including helpers used by the strategy wrappers (not compiled here; verified by side-by-side review against the pre-existing per-strategy helpers it replaces) |
| `include/haption_force_manager/strategies/clutch_shared_autonomy_strategy.hpp` | done | new composite strategy: `W_sync + (guidance_enabled && fresh ? W_guide : 0)`, no `blending_enabled` branch, freshness-based fail-safe (Point 15), debug wrenches (Point 23). Invariant-tested in `test/test_clutch_shared_autonomy_pbt.cpp`, including the CORE INVARIANT `W_guide^CF == W_guide^CFB` |
| `include/haption_force_manager/strategies/pose_error_strategy.hpp` | done | refactored to a thin wrapper over `SyncFeedbackComponent`; topics/params/behavior unchanged, regression-anchored by `test/test_sync_feedback_component_pbt.cpp` |
| `include/haption_force_manager/strategies/trajectory_guidance_strategy.hpp` | done | refactored to a thin wrapper over `GuidanceFeedbackComponent`; topics/params/behavior unchanged INCLUDING the pre-existing dead `gain_lin_`/`gain_ang_` subscriptions and the linear-vs-angular covariance-scale default asymmetry (1.0 vs 0.0). Regression-tested in `test/test_trajectory_guidance_regression_pbt.cpp` |
| `include/haption_force_manager/strategies/blended_guidance_strategy.hpp` | done | annotated as legacy/non-canonical (comment only); math/subscriptions untouched |
| `include/haption_force_manager/haption_strategy_base.hpp` | unchanged | publication/safety boundary — do not move logic out of here |
| `src/feedback_node.cpp` | done | registered `clutch_shared_autonomy`, updated error message |
| `src/force_router_node.cpp` | unchanged | sole owner of `virtuose/force_cmd` |
| `config/haption_feedback.yaml` | done | added `feedback.clutch_shared_autonomy.*` namespace with handoff Point 20 defaults; all legacy params untouched |
| `launch/haption_feedback.launch.py` | done | strategy argument description now lists `clutch_shared_autonomy` (and `blended_guidance`, which was missing from the description even before this refactor) |
| `include/haption_force_manager/components/policy_field_guidance_component.hpp` | done | canonical `W_guide` "vector_field" renderer (Objective C, second handoff). gtest-tested in `test/test_policy_field_guidance_component.cpp`; mirror-tested in `test/test_policy_field_guidance_component_pbt.cpp` |
| `test/test_*_pbt.cpp` | done (9 tests total) | `test_haptic_types_mirror.cpp`, `test_first_order_filter_pbt.cpp`, `test_sync_feedback_component_pbt.cpp`, `test_guidance_feedback_component_pbt.cpp`, `test_trajectory_guidance_regression_pbt.cpp`, `test_clutch_shared_autonomy_pbt.cpp`, `test_policy_field_guidance_component_pbt.cpp` added across both handoffs, plus the 2 pre-existing pulse tests. All PASS via `g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic` with zero warnings. |
| `test/test_first_order_filter.cpp`, `test_sync_feedback_component.cpp`, `test_guidance_feedback_component.cpp`, `test_guidance_renderer_invariants.cpp`, `test_policy_field_guidance_component.cpp` | done (5 files, Objective A + C) | real `ament_cmake_gtest` tests against the actual production headers (not mirrors); wired into `CMakeLists.txt`/`package.xml`. Compiled+run in this sandbox against a local, non-committed Eigen3+gtest shim (see "Additional sandbox constraint" below) -- ALL PASS. |
| `README.md` | done | rewritten with composable-component architecture, C/CF/CB/CFB table + condition-to-parameter mapping, guidance-renderer selector, debug topics, strategy catalog, legacy annotation, testing instructions |

## Commit sequence being followed (mirrors handoff Section 9)

1. Bootstrap docs (this commit). **Done.**
2. Haptic types + LPF + `W_sync` + `W_guide` components, pure unit tests. Low risk. **Done.**
3. Refactor `pose_error` / `trajectory_guidance` to use the components. Medium risk (regression-sensitive) — verified against legacy formulas. **Done.**
4. Add `ClutchSharedAutonomyStrategy` with guidance disabled by default. Low/medium risk. **Done** (debug topics/config/launch/registration wiring, i.e. commit sequence item 5, still pending).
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
existing W_sync/W_guide/ClutchSharedAutonomyStrategy architecture is correct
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
  scale topics that `ClutchSharedAutonomyStrategy` already subscribes to but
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
guidance contract `ClutchSharedAutonomyStrategy` was already built to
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
  `ClutchSharedAutonomyStrategy` already degrades from safely. When no
  orientation model is loaded, angular assist and angular stiffness scale
  are explicitly published as zero (not left stale).

CF and CFB are now structurally end-to-end wired. **Not yet done in this
session:** actually running this on a real robot/ROS 2 install to observe
`ros2 topic echo /arbitrator/guidance_target/<arm>` producing sane values
during a live trajectory -- see "Known gaps" below.

## Objective C status (second handoff): vector_field guidance renderer — DONE

Added `include/haption_force_manager/components/policy_field_guidance_component.hpp`
(`PolicyFieldGuidanceComponent`, `PolicyFieldGuidanceConfig`,
`PolicyFieldGuidanceInput`): the "vector_field" alternative rendering of
`W_guide`, alongside the pre-existing "impedance" (`GuidanceFeedbackComponent`).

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
- `ClutchSharedAutonomyStrategy` gained exactly ONE additional selector,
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
  `PolicyFieldGuidanceComponent` also satisfies executed-reference
  independence and CF==CFB agreement, mirroring the pre-existing impedance
  cases in the same file.

**Verification gap:** the full `ClutchSharedAutonomyStrategy` header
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

## Field-testing note: torque reads zero on `debug/guidance_wrench` by default

Observed during manual sim testing of `condition:=CF` with both
`guidance_renderer:=impedance` and `guidance_renderer:=vector_field`: the
`torque` field of `/haption_force_manager/debug/guidance_wrench` is always
`{0, 0, 0}`. **This is expected, not a bug.** Both
`GuidanceFeedbackConfig::enable_torque` and
`PolicyFieldGuidanceConfig::enable_torque` default to `false` in
`config/haption_feedback.yaml`, matching the pre-existing
`trajectory_guidance`/`blended_guidance` strategies' own `enable_torque`
defaults (also `false`) -- an unvalidated stiff orientation term was a known
source of oscillation in those legacy strategies, so both new renderers
follow the handoff's explicit safety guidance to validate the linear channel
first (see "Safety and tuning constraints" in the second handoff:
"Start with translational guidance only; keep torque guidance disabled until
separately validated."). When `enable_torque` is false, `compute()` in both
components explicitly zeroes the torque and resets the angular LPF every
tick -- it is not merely "small", it is bit-exact zero by construction. To
observe non-zero torque, override
`feedback.clutch_shared_autonomy.guidance.<renderer>.enable_torque:=true`
explicitly at launch (see README.md, "Why the torque field on
`guidance_wrench` reads zero by default", for the exact command). Documented
in README.md so this doesn't get re-reported as a defect.

## Known gaps / follow-up work (deliberately out of scope here)

- **The full `ClutchSharedAutonomyStrategy` header has never been compiled**
  in this session (see "Objective C status" above) -- only its two
  constituent guidance-renderer components were compiled and tested
  directly. A real `colcon build --packages-select triago_qp_msgs
  haption_force_manager` is the first thing to run on a ROS 2 workstation.
- No real ROS 2 build/test has been run against this code in this session
  (see "Sandbox / verification constraints" above). Do this before merging
  to a robot-facing branch.
- `arbitrator_node.py`'s new publisher code was verified with
  `python3 -m py_compile` and `ruff check --select F,E9` (no undefined
  names, no unused imports, no syntax errors) plus a standalone plain-Python
  re-derivation of the covariance-to-stiffness scalar math (monotonicity,
  bounds, the sigma_ref crossover point) -- but NOT run against a live
  `rclpy`/numpy install in this sandbox (neither is available here). Verify
  with `ros2 topic echo` on a real workstation before relying on it
  operationally.
- The new `condition:=`/`guidance_renderer:=` launch wiring in
  `triago_teleop_arms` was verified only with `python3 -m py_compile` and
  `ast.parse` (syntax-level) in this sandbox -- there is no ROS 2 install to
  actually run `ros2 launch ... --show-args` or a real launch. Do this on a
  ROS 2 workstation before relying on it operationally.
- The `test/test_*_pbt.cpp` mirror files are still not wired into
  `ament_cmake_gtest`/CMake (matching the pre-existing convention for the two
  original pulse tests) -- they remain supplementary regression checks per
  the second handoff. The NEW `test/test_*.cpp` production-header tests
  (added for Objective A, see below) ARE wired into `ament_cmake_gtest` in
  `CMakeLists.txt` and `package.xml`.
