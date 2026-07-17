# Haption force manager

`haption_force_manager` owns haptic-force policy. It combines joystick
centering, optional feedback, and released-deadman hold into one final wrench
for the Virtuose bridge. It is normally started by `triago_teleop_arms`
(use `teleop_arms_robot.launch.py` on the real robot, or
`teleop_arms_sim.launch.py` in the Gazebo simulation):

```bash
ros2 launch triago_teleop_arms teleop_arms_robot.launch.py \
  strategy:=haption_clutch feedback:=clutch_shared_autonomy
```

It can also run independently:

```bash
ros2 launch haption_force_manager haption_feedback.launch.py strategy:=clutch_shared_autonomy
```

Feedback is off by default (`feedback.strategy: none`). All endpoints, rates,
gains, low-pass filters, and limits are in `config/haption_feedback.yaml`.
The force router (`haption_force_router`) is the only publisher of
`virtuose/force_cmd`; it accepts separate joystick and external-feedback
requests, combines them, optionally adds a released-deadman parking wrench,
and caps the final wrench. Topics are relative by default, so the package
works under ROS namespaces. A feedback wrench is zero until the selected
active arm and the strategy's required input messages are available.

When used with `haption_clutch`, feedback is automatically disabled while the
clutch button is held and resumes when it is released. This behavior is
unchanged by the architecture described below.

External feedback can be used with `haption_joystick`: the joystick spring and
the selected feedback strategy publish separate inputs, which the force router
combines and limits before commanding the bridge.

## Architecture: composable force components

Internally, `haption_force_manager` is built from a small library of
reusable, ROS-independent force components plus thin ROS strategy wrappers:

```
include/haption_force_manager/
├── model/
│   └── haptic_types.hpp             # CartesianState, Wrench6d, GuidanceInput
├── components/
│   ├── first_order_filter.hpp       # FirstOrderVectorFilter (LPF)
│   ├── sync_feedback_component.hpp  # W_sync: clutch synchronization spring
│   ├── guidance_feedback_component.hpp       # W_guide, "impedance" renderer
│   └── policy_field_guidance_component.hpp   # W_guide, "vector_field" renderer
├── ros_conversions.hpp              # ROS message <-> haptic_types.hpp helpers
├── haption_strategy_base.hpp        # frame conversion, limits, pulse overlay, publication
└── strategies/
    ├── clutch_shared_autonomy_strategy.hpp  # W_sync + optional W_guide, either renderer
    └── workspace_boundaries_strategy.hpp    # workspace/CBF wrench forwarding (future use)
```

`W_sync` has one canonical implementation. `W_guide` has **two** canonical,
interchangeable implementations -- see "Guidance renderers" below.

- **`SyncFeedbackComponent` (`W_sync`)**: a virtual spring-damper between the
  robot's *actual* end-effector pose and the QP's *executed* reference pose
  (whatever is currently on `/qp/target_state/<arm>`). This is the baseline
  "clutch synchronization" feedback felt in **every** experimental condition.
  It has no notion of blending or guidance -- it only ever compares actual vs.
  executed reference.
- **`GuidanceFeedbackComponent` (`W_guide`, renderer `"impedance"`)**: an
  attractive spring-damper from the operator's *raw* commanded pose
  (`/teleop/target_state/<arm>`, never the executed/blended reference) toward
  the ProDMP guidance target's *pose* (`/arbitrator/guidance_target/<arm>`),
  with per-axis covariance-derived stiffness scaling and optional authority
  scaling.
- **`PolicyFieldGuidanceComponent` (`W_guide`, renderer `"vector_field"`)**: a
  direction-preserving, norm-bounded rendering of a **dedicated anisotropic
  haptic tunnel field** -- FREE along the trajectory's twist direction at the
  current nearest point, RESISTIVE perpendicular (lateral walls) and
  backward -- computed entirely upstream in `shared_autonomy_arbitrator` and
  published on its own topic, `/arbitrator/policy_field/<arm>`
  (`geometry_msgs/msg/TwistStamped`). This component does not compare any
  pose/position error and does not reconstruct any trajectory geometry --
  it only renders the field it is handed as a bounded wrench.

`impedance` consumes `/arbitrator/guidance_target/<arm>` (the look-ahead
ProDMP attractor **pose**, used together with the raw operator pose).
`vector_field` consumes the **separate**
`/arbitrator/policy_field/<arm>` topic instead -- it no longer reads
`guidance_target`'s twist at all. Both are derived from the SAME underlying
generalized ProDMP trajectory distribution, but through different explicit
guidance contracts; both satisfy the same invariants (never reads the
executed QP reference, never knows whether B is enabled,
`W_guide^CF == W_guide^CFB` for identical inputs). Selecting between them is
a config-time choice (`feedback.clutch_shared_autonomy.guidance.renderer`),
never a per-tick branch tied to B.

`HapticStrategyBase` remains the sole owner of: robot→Haption frame rotation,
global force/torque limiting, the workspace-boundary pulse overlay, and
publication to `virtuose/external_force_cmd`. Components never touch frames
or apply global limits -- they only compute robot-frame force/torque intent.

## The C/CF/CB/CFB shared-autonomy experiment

The `clutch_shared_autonomy` strategy exists to support a clean **factorial**
experiment with two independent axes:

- **F (explicit haptic guidance):** off or on -- does the operator feel
  `W_guide` on top of the baseline `W_sync`?
- **B (reference blending):** human-only or blended -- does the QP execute
  the raw human reference, or a reference blended with ProDMP assistance
  (owned entirely by `shared_autonomy_arbitrator`, upstream of this
  package)?

| Condition | QP executed reference | Explicit guidance | External force composition |
|---|---|---|---|
| **C**   | Human reference   | Off | `W_sync(actual, human_ref)` |
| **CF**  | Human reference   | On  | `W_sync(actual, human_ref) + W_guide` |
| **CB**  | Blended reference | Off | `W_sync(actual, blended_ref)` |
| **CFB** | Blended reference | On  | `W_sync(actual, blended_ref) + W_guide` |

**Core experimental invariant:** CF and CFB use *exactly* the same `W_guide`
law for identical operator/guidance inputs
(`W_guide^CF == W_guide^CFB`, enforced by `test/test_clutch_shared_autonomy_pbt.cpp`).
The only difference between them is that `W_sync`'s reference input differs
(human-only vs. blended) -- **B is controlled entirely upstream, by whatever
`shared_autonomy_arbitrator` publishes on `/qp/target_state/<arm>`, not by a
parameter in this package.** `clutch_shared_autonomy` has exactly one
runtime branch, `guidance_enabled` (the F axis); there is no
`blending_enabled` parameter anywhere in this package's force equation.

### Recommended: the `condition` launch argument

`triago_teleop_arms`'s launch files expose a single
`condition:=C|CF|CB|CFB` argument that resolves the whole table below for
you (see `triago_teleop_arms/condition_mapping.py`, the single source of
truth for this mapping, and that package's README):

```bash
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py \
  strategy:=haption_clutch condition:=CFB guidance_renderer:=vector_field \
  world_name:=handover
```

| Condition | Arbitrator behavior (upstream) | `feedback.strategy` | `feedback.clutch_shared_autonomy.guidance_enabled` |
|---|---|---|---|
| C   | Human reference only (`guidance_mode:=haptic_only`)   | `clutch_shared_autonomy` | `false` |
| CF  | Human reference only (`guidance_mode:=haptic_only`)   | `clutch_shared_autonomy` | `true`  |
| CB  | Blended reference (`guidance_mode:=blending_only`)     | `clutch_shared_autonomy` | `false` |
| CFB | Blended reference (`guidance_mode:=haptic_and_blending`)| `clutch_shared_autonomy` | `true`  |

`guidance_renderer:=impedance|vector_field` (see "Guidance renderers" below)
is orthogonal to `condition` and can be combined freely with any of the four
cells above.

If you prefer to set the lower-level arguments directly instead of
`condition:=`, the manual equivalent is:

```bash
# Example: CFB, set manually
ros2 launch triago_teleop_arms teleop_arms_robot.launch.py \
  strategy:=haption_clutch feedback:=clutch_shared_autonomy \
  mode:=shared guidance_mode:=haptic_and_blending \
  clutch_guidance_enabled:=true
```

**Status:** `shared_autonomy_arbitrator` publishes BOTH guidance contracts
this package expects: `/arbitrator/guidance_target/<arm>` (a stable
`QpTarget`, plus the covariance-scale topics, for `impedance`) and the
dedicated `/arbitrator/policy_field/<arm>` (a `TwistStamped`, for
`vector_field`) -- see that package's README for the publisher semantics
and startup/invalid-state behavior of each. `clutch_shared_autonomy` is
still built to **fail safe to sync-only** (equivalent to C/CB) whenever
guidance input is missing or stale (e.g. before the trajectory tables are
ready, or during grasp autonomy), for EITHER renderer, so it remains always
safe to run with `guidance_enabled:=true`.

## Guidance renderers

`feedback.clutch_shared_autonomy.guidance.renderer` selects which of the two
`W_guide` implementations above is used when `guidance_enabled` (F) is on.
It is completely orthogonal to `condition`/`guidance_enabled`/`guidance_mode`
-- changing it never changes F on/off or B, and does not require re-deriving
any other argument:

```bash
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py \
  strategy:=haption_clutch condition:=CFB guidance_renderer:=vector_field
```

| `renderer` | Component | Input topic | What it renders | Nested config namespace |
|---|---|---|---|---|
| `impedance` (default) | `GuidanceFeedbackComponent` | `/arbitrator/guidance_target/<arm>` (pose) | operator raw pose vs. guidance target pose (spring-damper) | `feedback.clutch_shared_autonomy.guidance.impedance.*` |
| `vector_field` | `PolicyFieldGuidanceComponent` | `/arbitrator/policy_field/<arm>` (twist) | the dedicated anisotropic tunnel field (free along the trajectory tangent, resistive lateral/backward), direction-preservingly bounded | `feedback.clutch_shared_autonomy.guidance.vector_field.*` |

The tunnel is **pure dissipative damping** (no position spring), so the
field is zero whenever the operator is not actively leaving the corridor --
at steady state W_sync is the only external force. The wall DAMPING lives
upstream, in `shared_autonomy_arbitrator`'s `policy_field.*` gains
(`lateral_damping_gain`, `backward_damping_gain`, confidence-scaled with a
`confidence_floor`), which output the field already in force-shaped units.
The renderer's `linear_field_gain` is therefore now a unitless **master
trim** (default `1.0`), and `max_force_n` (default `4.0`) is the operative
force cap -- keep it comfortably below the peak `W_sync` magnitude so
`W_sync` stays dominant. `lpf_alpha` (default `0.15`) smooths the rendered
force; if you see oscillation, first lower `max_force_n` and the upstream
`lateral_damping_gain` (the position-spring oscillation source was removed
upstream). These are conservative starting points, not a validated tuning
for this hardware. `vector_field` has no
`use_covariance_scaling`/`use_authority_scaling` options: confidence is
already applied upstream (it scales the wall damping, with a floor); a
second, Cartesian elementwise scale here could distort the field's direction
and would double-gate the same confidence signal. `impedance` keeps both
options, off by default.

`vector_field` intentionally never applies its own robot→Haption frame
mapping -- like `impedance`, its output stays in the robot frame, and
`HapticStrategyBase` performs that rotation once, centrally, for the
composed wrench. It also never reconstructs any trajectory geometry itself
-- it only renders the field `shared_autonomy_arbitrator` already computed
and published.

### Torque enabled by default

**Both renderers ship with `enable_torque: true` by default**
(`feedback.clutch_shared_autonomy.sync.enable_torque`,
`feedback.clutch_shared_autonomy.guidance.impedance.enable_torque`, and
`...guidance.vector_field.enable_torque`, see `config/haption_feedback.yaml`).
Torque feedback is active in all channels (sync and guidance) out of the box.

If you need to disable torque for stability debugging, override the parameter
explicitly at launch:

```bash
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py \
  strategy:=haption_clutch condition:=CF guidance_renderer:=impedance \
  --ros-args \
  -p feedback.clutch_shared_autonomy.sync.enable_torque:=false \
  -p feedback.clutch_shared_autonomy.guidance.impedance.enable_torque:=false
```

## Debug topics

`clutch_shared_autonomy` publishes robot-frame, pre-Haption-transform
diagnostic wrenches (as `geometry_msgs/msg/WrenchStamped`, `frame_id:
base_footprint`) so tuning and sign errors are directly observable:

- `/haption_force_manager/debug/sync_wrench` — `W_sync` alone.
- `/haption_force_manager/debug/guidance_wrench` — `W_guide` alone (zero when
  disabled or degraded to sync-only). Both renderers ship with
  `enable_torque: true` by default (see "Torque enabled by default" above),
  so this topic's `torque` field is non-zero whenever the corresponding
  angular input is nonzero -- set `enable_torque: false` for the active
  renderer if you need to isolate the linear channel while debugging.
- `/haption_force_manager/debug/composed_wrench` — the exact sum returned to
  `HapticStrategyBase`, before the robot→Haption rotation and global limits.

## Feedback strategies

Choose exactly one `feedback.strategy`:

- **`clutch_shared_autonomy`** (canonical): composable `W_sync`
  (+ optional `W_guide`) strategy for the C/CF/CB/CFB experiment above. Use
  this for any new shared-autonomy clutch experiment.
- `workspace_boundaries`: forwards and scales per-arm workspace/CBF wrenches
  supplied by the QP stack. Kept for future use (not yet wired into
  `ClutchSharedAutonomyStrategy` as a component).

`clutch_shared_autonomy` (when `guidance_enabled:=true`) reads arbitrator
topics that differ by the selected renderer: `impedance` reads
`/arbitrator/guidance_target/<arm>` plus the associated stiffness-scale
topics; `vector_field` reads the dedicated
`/arbitrator/policy_field/<arm>` topic instead. `shared_autonomy_arbitrator`
publishes both contracts -- see that package's README for the publisher
contract and startup/invalid-state semantics of each. `clutch_shared_autonomy`
always degrades safely to sync-only feedback (either renderer) when its
respective input is missing or stale.

## Build order

This package depends on the shared `triago_qp_msgs` interfaces (notably
`WorkspaceBoundaryEvent`, used by the boundary-hit pulse overlay). Always rebuild
`triago_qp_msgs` before `haption_force_manager` so the generated headers are
available; a plain `colcon build` honours this automatically because the
`triago_qp_msgs` dependency is declared in `package.xml` and `CMakeLists.txt`,
which places it earlier in the topological build order.

## Testing

Two kinds of tests live in `test/`:

- **`test/test_<component>.cpp`** -- real `ament_cmake_gtest` tests that
  `#include` and instantiate the actual production headers (e.g.
  `test/test_sync_feedback_component.cpp` includes
  `components/sync_feedback_component.hpp` directly). These are wired into
  `CMakeLists.txt`/`package.xml` and run via:
  ```bash
  colcon build --packages-select triago_qp_msgs haption_force_manager
  colcon test --packages-select haption_force_manager --event-handlers console_direct+
  colcon test-result --verbose
  ```
- **`test/test_*_pbt.cpp`** -- standalone, ROS/Eigen-independent
  property-based tests that mirror the same force-computation math in plain
  C++ and can be compiled and run directly with any C++17 compiler (no
  `colcon`/ROS 2 required):
  ```bash
  g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic test/test_clutch_shared_autonomy_pbt.cpp -o /tmp/t && /tmp/t
  ```
  These are supplementary regression checks (matching the pre-existing
  convention for the original pulse-overlay tests) and remain useful even
  though the production-header tests now also exist -- they protect the
  math independently of whether the real headers happen to compile.

Neither replaces a real `colcon build` + integration test on a ROS 2
workstation/robot before deploying changes.

## For agents and maintainers

See `CONTEXT.md` in this directory for the full architecture rationale,
non-negotiable invariants, anti-patterns to avoid, and known gaps. Read it
before making further changes to this package.
