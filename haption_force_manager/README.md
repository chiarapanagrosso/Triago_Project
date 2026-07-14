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
│   └── guidance_feedback_component.hpp  # W_guide: explicit ProDMP guidance
├── ros_conversions.hpp              # ROS message <-> haptic_types.hpp helpers
├── haption_strategy_base.hpp        # frame conversion, limits, pulse overlay, publication
└── strategies/
    ├── pose_error_strategy.hpp            # thin wrapper over W_sync
    ├── trajectory_guidance_strategy.hpp   # thin wrapper over W_guide
    ├── clutch_shared_autonomy_strategy.hpp  # W_sync + optional W_guide (NEW)
    ├── blended_guidance_strategy.hpp      # legacy/alternative, see below
    ├── qp_residual_strategy.hpp
    ├── workspace_boundaries_strategy.hpp
    └── pulse_only_strategy.hpp
```

The two components are the canonical, single-source-of-truth force laws:

- **`SyncFeedbackComponent` (`W_sync`)**: a virtual spring-damper between the
  robot's *actual* end-effector pose and the QP's *executed* reference pose
  (whatever is currently on `/qp/target_state/<arm>`). This is the baseline
  "clutch synchronization" feedback felt in **every** experimental condition.
  It has no notion of blending or guidance -- it only ever compares actual vs.
  executed reference.
- **`GuidanceFeedbackComponent` (`W_guide`)**: an attractive spring-damper
  from the operator's *raw* commanded pose
  (`/teleop/target_state/<arm>`, never the executed/blended reference) toward
  the ProDMP guidance target (`/arbitrator/guidance_target/<arm>`), with
  per-axis covariance-derived stiffness scaling and optional authority
  scaling. This is the single, canonical explicit-guidance force law.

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

## Debug topics

`clutch_shared_autonomy` publishes robot-frame, pre-Haption-transform
diagnostic wrenches (as `geometry_msgs/msg/WrenchStamped`, `frame_id:
base_footprint`) so tuning and sign errors are directly observable:

- `/haption_force_manager/debug/sync_wrench` — `W_sync` alone.
- `/haption_force_manager/debug/guidance_wrench` — `W_guide` alone (zero when
  disabled or degraded to sync-only).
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

`trajectory_guidance`, `blended_guidance`, and `clutch_shared_autonomy` (when
`guidance_enabled:=true`) read arbitrator topics
(`/arbitrator/guidance_target/<arm>`, `/arbitrator/blended_reference/<arm>`,
and the associated stiffness-scale topics) that
`shared_autonomy_arbitrator`'s current implementation does not fully publish
yet — see that package's README. `trajectory_guidance`/`blended_guidance`
will not produce force feedback until that topic wiring is added;
`clutch_shared_autonomy` degrades safely to sync-only feedback instead.

## Build order

This package depends on the shared `triago_qp_msgs` interfaces (notably
`WorkspaceBoundaryEvent`, used by the boundary-hit pulse overlay). Always rebuild
`triago_qp_msgs` before `haption_force_manager` so the generated headers are
available; a plain `colcon build` honours this automatically because the
`triago_qp_msgs` dependency is declared in `package.xml` and `CMakeLists.txt`,
which places it earlier in the topological build order.

## Testing

`test/*_pbt.cpp` are standalone, ROS/Eigen-independent property-based tests
that mirror the force-computation math in plain C++ and can be compiled and
run directly with any C++17 compiler (no `colcon`/ROS 2 required):

```bash
g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic test/test_clutch_shared_autonomy_pbt.cpp -o /tmp/t && /tmp/t
```

These are **not** currently wired into `ament_cmake_gtest`/CMake (matching
the pre-existing convention for the original pulse-overlay tests). They are
a regression safety net for the force-computation math, not a substitute for
a real `colcon build` + integration test on a ROS 2 workstation/robot before
deploying changes.

## For agents and maintainers

See `CONTEXT.md` in this directory for the full architecture rationale,
non-negotiable invariants, anti-patterns to avoid, and known gaps. Read it
before making further changes to this package.
