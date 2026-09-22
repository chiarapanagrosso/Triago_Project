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

Feedback is off by default (`feedback.strategy: none`). The launches use
`config/haption_feedback_desktop.yaml`, a conservative commissioning profile
for the Virtuose Desktop. The previous higher-force settings remain in
`config/haption_feedback.yaml` as an explicit rollback/reference profile.
The force router (`haption_force_router`) is the only publisher of
`virtuose/force_cmd`; it accepts separate joystick and continuous-feedback
requests, combining every sustained source with the released-deadman parking
wrench under one continuous-force limit, then an independent hardware
backstop. Topics are relative by default, so the package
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
│   ├── haptic_cue_component.hpp              # ownership vibration + READY/LOST pulses (used by the router)
│   ├── guidance_impedance_feedback.hpp       # W_guide, "impedance" renderer
│   └── guidance_vec_field_feedback.hpp   # W_guide, "vector_field" renderer
├── ros_conversions.hpp              # ROS message <-> haptic_types.hpp helpers
├── haption_strategy_base.hpp        # frame conversion, continuous force publication
└── strategies/
    └── sync_force_feedback.hpp  # W_sync + optional W_guide, either renderer
```

`W_sync` has one canonical implementation. `W_guide` has **two** canonical,
interchangeable implementations -- see "Guidance renderers" below.

- **`SyncFeedbackComponent` (`W_sync`)**: a virtual spring-damper between the
  robot's *actual* end-effector pose and the QP's *executed* reference pose
  (whatever is currently on `/qp/target_state/<arm>`). This is the baseline
  "clutch synchronization" feedback felt in **every** experimental condition.
  It has no notion of blending or guidance -- it only ever compares actual vs.
  executed reference.
- **`GuidanceImpedanceFeedback` (`W_guide`, renderer `"impedance"`)**: an
  attractive spring-damper from the operator's *raw* commanded pose
  (`/teleop/target_state/<arm>`, never the executed/blended reference) toward
  the ProDMP guidance target's *pose* (`/arbitrator/guidance_target/<arm>`),
  with per-axis covariance-derived stiffness scaling and optional authority
  scaling.
- **`GuidanceVecFieldFeedback` (`W_guide`, renderer `"vector_field"`)**: a
  direction-preserving, norm-bounded rendering of a **dedicated anisotropic
  haptic tunnel field** -- FREE along the trajectory's twist direction at the
  current nearest point, RESISTIVE perpendicular (lateral walls) and
  backward -- computed entirely upstream in `shared_autonomy_arbitrator` and
  published on its own topic, `/arbitrator/policy_field/<arm>`
  (`geometry_msgs/msg/TwistStamped`). This component does not compare any
  pose/position error and does not reconstruct any trajectory geometry --
  it only renders the field it is handed as a bounded wrench.
- **`HapticCueComponent`** (used by the force router, not by the strategy):
  the vibration/pulse cues that tell the operator what the grasp module is
  doing -- see "Grasp-module cues" below.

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

`HapticStrategyBase` remains the sole owner of robot→Haption frame rotation
and component-independent force/torque limiting. It publishes steady feedback
to `virtuose/external_force_cmd`; the router (`haption_force_router`) is the
sole owner of the continuous-vs-hardware-backstop composition. Components
never touch frames or apply global limits -- they only compute robot-frame
force/torque intent.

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
(`W_guide^CF == W_guide^CFB`, enforced by `test/test_sync_force_feedback_pbt.cpp`).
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
  teleop_device:=haption haption_mode:=clutch \
  condition:=CFB guidance_renderer:=vector_field \
  world_name:=tutorial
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
  teleop_device:=haption haption_mode:=clutch \
  condition:=CFB guidance_renderer:=vector_field
```

| `renderer` | Component | Input topic | What it renders | Nested config namespace |
|---|---|---|---|---|
| `impedance` (default) | `GuidanceImpedanceFeedback` | `/arbitrator/guidance_target/<arm>` (pose) | operator raw pose vs. guidance target pose (spring-damper) | `feedback.clutch_shared_autonomy.guidance.impedance.*` |
| `vector_field` | `GuidanceVecFieldFeedback` | `/arbitrator/policy_field/<arm>` (twist) | the dedicated anisotropic tunnel field (free along the trajectory tangent, resistive lateral/backward), direction-preservingly bounded | `feedback.clutch_shared_autonomy.guidance.vector_field.*` |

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

### Desktop commissioning and torque safety

The default Desktop profile is translation-only and uses a `2.8 N` continuous
force cap, `30 N/m` sync stiffness with `3 Ns/m` damping, and a `1.2 N`
per-renderer guidance cap. Impedance guidance uses `20 N/m`, `2 Ns/m`, and a
`0.04 m` position-error cap; vector-field guidance uses a `0.20` master trim.
Both guidance renderers use `lpf_alpha: 0.12`, approximately a 5 Hz cutoff at
the 250 Hz update rate.

### Grasp-module cues

The old obstacle-proximity vibration was removed; the vibration feature now
tells the operator what the **grasp module** (or any other autonomous
component) is doing with the arm of the active device. `triago_teleop_arms`
publishes two topics for the active arm; `haption_force_router` turns them into
forces (`HapticCueComponent`, all cue forces along `router.cue.axis` in the
device frame):

| Signal | Topic | Effect at the handle |
| --- | --- | --- |
| Arm owned by an autonomous component | `virtuose/autonomous_motion` (`Bool`, heartbeat) | Device parked with a stiffer hold (`router.ownership_hold.*`), **all feedback forces suppressed** (W_sync would drag the handle against the gripper), and a **constant vibration** (`router.cue.ownership.*`). All of it stops when ownership returns; the hold fades out over `release_ramp_s`. A silent publisher counts as "not owned" (`router.ownership.timeout_s`). |
| `ready` | `virtuose/haptic_cue` (`String`) | One vibration burst when GRASP READY is reached. |
| `lost` | `virtuose/haptic_cue` (`String`) | Double burst when GRASP READY is left before the grasp button was pressed (a different rhythm from `ready`). |

Cue forces travel on their **own topic**, `virtuose/cue_force_cmd`, and
`haption_interface` adds them **after** its command slew limit
(`virtuose.slew_lin_n_per_s`, 10 N/s): through that limit a 35 Hz buzz would be
capped at about `slew / (4 f)` = 0.07 N and a 50 ms tap at 0.5 N, whatever
the requested amplitude, so they would not be felt. They stay outside the
continuous force budget, are bounded by `router.cue.max_force_n` (4 N) and the
bridge's 10 N hardware clamp, are never played while the ownership vibration is
active, and are rate-limited by `router.cue.retrigger_s`. Defaults: ownership
buzz 0.5 N at 40 Hz, READY burst 2 N / 240 ms, LOST 2 × 2 N / 160 ms (80 ms gap).
Pulses are Hann-windowed bursts of whole (at least 2) 50 Hz cosine cycles
(`router.cue.pulse_frequency_hz`), so their **net impulse and first moment are
zero**: a unipolar tap of the same peak pushes the hand and can pull it out of the
ready pose, and a sine burst leaves a small residual displacement (a bump in the
device pose, hence in the reference and the robot); the centred cosine burst is
only felt. Starting a grasp with the button does
not send `lost`. Tune `router.cue.*` in the yaml profiles.

These values are derived from the Virtuose Desktop envelope (3 N continuous,
10 N peak, 1000 N/m maximum translation stiffness, and 350 g apparent
inertia). All persistent sources -- sync, guidance, joystick centering, the
released-deadman hold and the ownership hold -- are summed and norm-limited to 2.8 N continuously. An independent 10 N norm
limit is the absolute router backstop. Immediately before `virtSetForce`, the
Desktop bridge independently rejects non-finite commands, reapplies the 10 N
cap, hard-zeros torque, and zeros a command not refreshed within 25 ms. The
sync stiffness is only 3% of the device stiffness ceiling and gives about
`0.3 N`, `1.5 N`, and `2.7 N` at
`10 mm`, `50 mm`, and `90 mm` tracking error respectively, before damping and
norm limiting. Guidance is capped below half the continuous-force rating so
it remains a cue while synchronization remains the dominant channel.

This is a physics-based baseline, not a substitute for commissioning the
specific device, operator, network, and robot. Keep
`virtuose.force_factor: 1.0`; increasing that scale invalidates the force
budget, and the Desktop bridge now rejects values above 1.0 to prevent
post-clamp amplification. Commission in this order:

1. Run condition C with the robot idle (no grasp in progress, so
   the cues stay silent) and confirm each axis sign at low speed; verify
   `/virtuose/force_cmd` never exceeds 2.8 N.
2. If C is stable but too weak, raise sync stiffness in 5 N/m increments up
   to 40 N/m. If it rings or buzzes, return to the last stable value first
   and see "Diagnosing vibration/buzz" below -- damping now lives in
   `virtuose_config.yaml` (device-facing, same-tick), not here, so reach for
   `damping_lin_ns_per_m`/`damping_ang_nms_per_rad` there instead of
   `sync.velocity_lpf_alpha`, which no longer feeds a damping term.
3. Run CF with one renderer at a time. Adjust only its master strength
   (`impedance.linear_stiffness_n_per_m` or
   `vector_field.linear_field_gain`) and keep its 1.2 N cap unchanged during
   initial trials.
4. Test CB and CFB only after C and both CF renderer variants are stable.
   Stop immediately on self-excited oscillation, unexpected axis direction,
   or repeated saturation.
5. Cues: with the robot idle, publish `ros2 topic pub --once virtuose/haptic_cue std_msgs/msg/String "{data: ready}"`
   (one burst), then `lost` (two bursts); publish `virtuose/autonomous_motion`
   `true` at 10 Hz and verify the handle is held and buzzes lightly, and that
   both stop when it goes `false` (or when publishing stops). Tune
   `router.cue.*` amplitudes first.

### Diagnosing vibration/buzz

**Root cause found and fixed** (by comparison against the reference
`haption_teleoperation` implementation, not present in this workspace): the
device-measured velocity bursts driving these vibrations were real physical
handle motion caused by a **non-passive, cross-process damping term**, not
sensor noise and not the operator's hand. `SyncFeedbackComponent`'s
`linear_damping`/`angular_damping` used to compute a velocity-proportional
force inside `haption_manager_node` -- a separate process from the device
server -- using a velocity sample (`/qp_debug/ee_real`) that had already
crossed a ROS topic hop from a *third* process (`qp_controller_node`). A
damper is only passive if applied in the same tick its velocity was
measured; one computed across multiple inter-process hops and independent
timer loops can inject energy into the system instead of dissipating it --
exactly the "high-frequency burst at a direction reversal" signature
previously (mis)diagnosed here as a spring-release ring. The reference
implementation encodes this as a hard rule (damping disabled in every
force-manager variant, applied only inside `virtuose_server_node`'s single
same-tick loop) and was missing here. Fixed by:
1. Zeroing `sync.*_damping_*`/`guidance.impedance.*_damping_*` in this
   package (damping computed here can never be passive regardless of value).
2. Moving damping into `haption_interface`'s
   `virtuose_server_node_config.cpp`, applied using the DEVICE's own
   velocity (`virtGetPhysicalSpeed`, not `virtGetSpeed` -- also a mismatch
   against the reference, which uses `virtGetPhysicalSpeed` exclusively) in
   the same tick as `virtSetForce`. Tune `virtuose.damping_lin_ns_per_m`/
   `damping_ang_nms_per_rad` in `virtuose_config.yaml` (live-tunable via
   `ros2 param set`).
3. Adding a command slew-rate limiter (`virtuose.slew_lin_n_per_s`/
   `slew_ang_nm_per_s`) in the same device-facing loop, so a discontinuous
   upstream command (mode switch, arm switch, a spring discharging) can
   never reach the actuator as an instantaneous step.

Use the live dashboard (`ros2 run haption_force_manager
haption_force_diagnostics.py`) to verify: after this fix, a burst
correlated with a `position_error` swing reversing direction should no
longer appear, since the device-facing loop now damps and rate-limits
regardless of what the strategy process computed or how late it arrived.

Torque is always computed and felt whenever its owning force is active --
there is no per-force-type or pipeline-stage enable/disable toggle for it
(sync, impedance, and vector_field each always render torque; the router and
`virtuose_server_node_config` no longer have a kill switch either). The only
remaining torque limits are the positive `max_torque_nm` caps at each stage
(component config, `router.max_torque_nm`, `virtuose.max_torque_nm`). Do not
use a zero torque cap to try to silence torque: the router's norm limiter
treats a non-positive cap as unlimited, not as zero.

In joystick mode, `virtuose/joystick_force_cmd` is a master-frame centering
spring-damper, `F_joystick = -K_j (p - p_neutral) - D_j v`. The Desktop robot
profile source-limits it to 2.8 N, and the router still includes it in the
combined 2.8 N continuous budget. In direct/clutch mode with the deadman
released, the router records the current device position `p_hold` and applies
`F_hold = -K_h (p - p_hold) - D_h v`. `F_hold` is independently limited before
composition; it is disabled in joystick mode because the joystick spring owns
centering there. Stale external, joystick, pose, or velocity inputs are removed
from these computations by the Desktop profile's 100 ms watchdogs.

The original `haption_feedback.yaml` retains torque and commands above the
Desktop continuous ratings for compatibility. Select it only when you
intentionally want that legacy/high-force profile:

```bash
ros2 launch triago_teleop_arms teleop_arms_robot.launch.py \
  feedback_config:=$(ros2 pkg prefix haption_force_manager)/share/\
haption_force_manager/config/haption_feedback.yaml
```

## Debug topics

`clutch_shared_autonomy` publishes robot-frame, pre-Haption-transform
diagnostic wrenches (as `geometry_msgs/msg/WrenchStamped`, `frame_id:
base_footprint`) so tuning and sign errors are directly observable:

- `/haption_force_manager/debug/sync_wrench` — `W_sync` alone (the
  ownership/ready/lost cues are generated in the router and are not part of
  this topic).
- `/haption_force_manager/debug/guidance_wrench` — `W_guide` alone (zero when
  disabled or degraded to sync-only). The Desktop profile disables torque,
  so this topic's torque field should remain zero with that profile. The
  legacy/high-force profile enables torque and may produce non-zero values.
- `/haption_force_manager/debug/composed_wrench` — the exact sum returned to
  `HapticStrategyBase`, before the robot→Haption rotation and global limits.
- `/virtuose/external_force_cmd` — transformed and globally limited external
  continuous feedback before routing.
- `/virtuose/force_cmd` — the final wrench sent to `virtSetForce()`.

The installed tuning dashboard presents ten focused panels: final Virtuose
command force/torque, synchronization force/torque, guidance force/torque,
Virtuose linear/angular velocity, W_sync's position error, and the actual EE
velocity that feeds W_sync's damping term. Every panel shows X/Y/Z and the
vector norm. The synchronization and guidance panels are robot-frame,
pre-transform components; the final command panels show the Haption-frame
wrench sent to the device. The impedance-mode bridge deliberately does not
call `virtGetForce()`: the Haption API only permits that function in
VIRTMECH mode, so no measured-wrench topic is available in this setup.

The last two panels are reconstructed from `/qp_debug/ee_real`,
`/qp/target_state/<arm>`, and `/virtuose/active_arm` (whichever arm is
currently active) rather than a dedicated debug topic, so they mirror
`SyncFeedbackComponent`'s actual inputs:

- **Position error** (`actual EE - executed reference`, robot frame) is the
  direct input to `sync.linear_stiffness_n_per_m` -- a large, slow-varying
  error here (not just a spike) means the robot is genuinely lagging the
  operator's target, which is a different problem than device buzz and is
  usually a control/velocity-limit issue upstream, not a feedback-tuning one.
- **Actual EE velocity** is `ee_real`'s velocity for the active arm, i.e. the
  UNFILTERED signal that `sync.velocity_lpf_alpha` filters before it reaches
  the damping term. Note this is NOT the same signal as the "Virtuose linear
  velocity" panel above, which is the Haption DEVICE's own measured speed
  (the operator's hand) -- if a force burst appears in `sync`/`command` at a
  moment when THIS panel is clean, the burst is not being driven by noise in
  the damping term's input.

```bash
ros2 run haption_force_manager haption_force_diagnostics.py
```

Change the rolling window with a ROS parameter, for example:

```bash
ros2 run haption_force_manager haption_force_diagnostics.py --ros-args \
  -p window_seconds:=30.0
```

For initial commissioning, test `C` first and tune `W_sync`, then test the
impedance and vector-field `CF` variants separately. Move to `CB` and `CFB`
only after both force renderers are stable.

## Feedback strategies

`feedback.strategy` has one option:

- **`clutch_shared_autonomy`** (canonical): composable `W_sync`
  (+ optional `W_guide`) strategy for the C/CF/CB/CFB experiment above. Use
  this for any shared-autonomy clutch experiment.

(`workspace_boundaries` -- a separate strategy that forwarded/scaled per-arm
CBF wrenches -- was removed; it was never wired into
`SyncForceFeedback` and had no active users.)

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
`QpTarget`/`QpState`, used throughout `SyncForceFeedback`). Always
rebuild `triago_qp_msgs` before `haption_force_manager` so the generated headers are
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
  g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic test/test_sync_force_feedback_pbt.cpp -o /tmp/t && /tmp/t
  ```
  These are supplementary regression checks and remain useful even though
  the production-header tests now also exist -- they protect the math
  independently of whether the real headers happen to compile.

Neither replaces a real `colcon build` + integration test on a ROS 2
workstation/robot before deploying changes.

## For agents and maintainers

See `CONTEXT.md` in this directory for the full architecture rationale,
non-negotiable invariants, anti-patterns to avoid, and known gaps. Read it
before making further changes to this package.
