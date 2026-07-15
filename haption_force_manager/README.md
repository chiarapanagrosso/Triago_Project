# Haption force manager

`haption_force_manager` owns haptic-force policy. It combines joystick
centering, optional feedback, and released-deadman hold into one final wrench
for the Virtuose bridge. It is normally started by `triago_teleop_arms`
(use `teleop_arms_robot.launch.py` on the real robot, or
`teleop_arms_sim.launch.py` in the Gazebo simulation):

```bash
ros2 launch triago_teleop_arms teleop_arms_robot.launch.py \
  strategy:=haption_clutch feedback:=pose_error
```

It can also run independently:

```bash
ros2 launch haption_force_manager haption_feedback.launch.py strategy:=pose_error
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
    ├── pose_error_strategy.hpp            # thin wrapper over W_sync
    ├── trajectory_guidance_strategy.hpp   # thin wrapper over W_guide (impedance)
    ├── clutch_shared_autonomy_strategy.hpp  # W_sync + optional W_guide, either renderer
    ├── blended_guidance_strategy.hpp      # legacy/alternative, see below
    ├── qp_residual_strategy.hpp
    ├── workspace_boundaries_strategy.hpp
    └── pulse_only_strategy.hpp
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
  bounded, per-axis `tanh`-shaped feed-forward rendering of the ProDMP
  guidance target's *twist* (`assist_lin`/`assist_ang`), the closest analogue
  in this project of the original reference implementation's belief-weighted
  policy velocity `pi_blend`. It does not compare any pose/position error --
  the direction and intensity come entirely from the arbitrator's already-
  computed assistive velocity field.

Both `W_guide` implementations consume the exact same upstream signal
(`/arbitrator/guidance_target/<arm>` plus the covariance-scale topics) and
satisfy the same invariants (never reads the executed QP reference, never
knows whether B is enabled, `W_guide^CF == W_guide^CFB` for identical
inputs). Selecting between them is a config-time choice
(`feedback.clutch_shared_autonomy.guidance.renderer`), never a per-tick
branch tied to B.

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

**Status:** `shared_autonomy_arbitrator` now publishes the guidance
contract this package expects (`/arbitrator/guidance_target/<arm>` as a
stable `QpTarget`, plus the covariance-scale topics) -- see that package's
README for the publisher semantics and startup/invalid-state behavior.
`clutch_shared_autonomy` is still built to **fail safe to sync-only**
(equivalent to C/CB) whenever guidance input is missing or stale (e.g.
before the trajectory tables are ready, or during grasp autonomy), so it
remains always safe to run with `guidance_enabled:=true`.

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

| `renderer` | Component | What it compares | Nested config namespace |
|---|---|---|---|
| `impedance` (default) | `GuidanceFeedbackComponent` | operator raw pose vs. guidance target pose | `feedback.clutch_shared_autonomy.guidance.impedance.*` |
| `vector_field` | `PolicyFieldGuidanceComponent` | *(nothing -- renders the guidance target's twist directly)* | `feedback.clutch_shared_autonomy.guidance.vector_field.*` |

`vector_field`'s numeric gain defaults (`linear_field_gain: 33.6`,
`angular_field_gain: 0.54`, `max_force_n: 4.2`, `max_torque_nm: 0.10`,
`lpf_alpha: 0.09`) are the **original reference implementation's values**,
adjusted only for this project's 250 Hz control loop (vs. ~150 Hz
originally). They are a starting point, not a validated tuning for this
hardware -- start with lower gains and increase gradually. Both renderers
default `use_covariance_scaling`/`use_authority_scaling` off so each can be
characterized in isolation before combining scaling mechanisms (enable one
at a time).

`vector_field` intentionally never applies its own robot→Haption frame
mapping -- like `impedance`, its output stays in the robot frame, and
`HapticStrategyBase` performs that rotation once, centrally, for the
composed wrench.

### Why the torque field on `guidance_wrench` reads zero by default

**Both renderers ship with `enable_torque: false` by default**
(`feedback.clutch_shared_autonomy.guidance.impedance.enable_torque` and
`...guidance.vector_field.enable_torque`, see `config/haption_feedback.yaml`).
This is intentional, not a bug: the completion handoff explicitly calls for
starting with **translational guidance only** and validating that in
isolation before enabling angular guidance (a stiff/naively-tuned
orientation term was a known source of oscillation in the legacy
`trajectory_guidance`/`blended_guidance` strategies -- see their own
`enable_torque` defaults, also `false`).

So when you `ros2 topic echo /haption_force_manager/debug/guidance_wrench`
with the stock config, seeing `torque: {x: 0.0, y: 0.0, z: 0.0}` on every
message while `force` is non-zero is the **expected** result for both
`condition:=CF guidance_renderer:=impedance` and
`guidance_renderer:=vector_field` -- the component's `compute()` explicitly
returns an exactly-zeroed torque via `angular_filter_.reset()` +
`result.torque.setZero()` whenever `enable_torque` is false (see
`components/guidance_feedback_component.hpp` /
`components/policy_field_guidance_component.hpp`).

To exercise the torque channel, override it explicitly for whichever
renderer you're testing, e.g.:

```bash
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py \
  strategy:=haption_clutch condition:=CF guidance_renderer:=vector_field \
  --ros-args -p feedback.clutch_shared_autonomy.guidance.vector_field.enable_torque:=true
```

(or the `.impedance.enable_torque` path for the impedance renderer). Per the
handoff's safety guidance, do this only after the linear channel has been
validated, and start with low `angular_stiffness`/`angular_field_gain`
before increasing.

## Debug topics

`clutch_shared_autonomy` publishes robot-frame, pre-Haption-transform
diagnostic wrenches (as `geometry_msgs/msg/WrenchStamped`, `frame_id:
base_footprint`) so tuning and sign errors are directly observable:

- `/haption_force_manager/debug/sync_wrench` — `W_sync` alone.
- `/haption_force_manager/debug/guidance_wrench` — `W_guide` alone (zero when
  disabled or degraded to sync-only). **The `torque` field on this topic
  reads exactly zero by default for BOTH renderers** (`enable_torque: false`
  is the shipped default) -- see "Why the torque field on `guidance_wrench`
  reads zero by default" above before assuming this is a bug.
- `/haption_force_manager/debug/composed_wrench` — the exact sum returned to
  `HapticStrategyBase`, before the robot→Haption rotation and global limits.

## Feedback strategies

Choose exactly one `feedback.strategy`:

- **`clutch_shared_autonomy`** (new, canonical): composable `W_sync`
  (+ optional `W_guide`) strategy for the C/CF/CB/CFB experiment above. Use
  this for any new shared-autonomy clutch experiment.
- `pose_error`: virtual spring feedback from the difference between real and
  target end-effector pose. Internally a thin wrapper over the same
  `SyncFeedbackComponent` (`W_sync`) that `clutch_shared_autonomy` uses; this
  is the pre-refactor regression anchor for `W_sync`.
- `trajectory_guidance`: spring toward the ProDMP mean `mu(s)` published by
  `prodmp_processing`'s reference generator, with a covariance-derived
  stiffness scale. Internally a thin wrapper over the same
  `GuidanceFeedbackComponent` (`W_guide`) that `clutch_shared_autonomy` uses;
  this is the pre-refactor regression anchor for `W_guide`.
- `qp_residual`: damping feedback from the difference between QP output twist
  and requested target twist.
- `workspace_boundaries`: forwards and scales per-arm workspace/CBF wrenches
  supplied by the QP stack.
- `pulse_only`: one-shot vibration pulse on a workspace-boundary hit event
  (`teleop/workspace_boundary_event`); no continuous force.
- `blended_guidance` **(legacy/alternative experiment — not part of the
  canonical C/CF/CB/CFB design)**: springs the handle directly toward
  `shared_autonomy_arbitrator`'s blended reference (pair with
  `mode:=shared guidance_mode:=haptic_and_blending`). Do **not** use this for
  CFB in a clean C/CF/CB/CFB comparison: it defines its own force law that is
  different from the canonical `W_guide`, which would confound both the F
  and B axes in the same comparison. It remains fully supported as a
  standalone experiment outside that factorial design.

`trajectory_guidance`, `clutch_shared_autonomy` (when `guidance_enabled:=true`,
either renderer), and `blended_guidance` (when paired with
`guidance_mode:=haptic_and_blending`) read arbitrator topics
(`/arbitrator/guidance_target/<arm>`, `/arbitrator/blended_reference/<arm>`,
and the associated stiffness-scale topics). `shared_autonomy_arbitrator` now
publishes `/arbitrator/guidance_target/<arm>` and the stiffness-scale topics
-- see that package's README for the publisher contract and startup/
invalid-state semantics. `clutch_shared_autonomy` always degrades safely to
sync-only feedback (both renderers) when this input is missing or stale.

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
