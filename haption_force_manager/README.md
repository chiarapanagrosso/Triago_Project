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

When used with `haption_clutch`, feedback computation is automatically
disabled while the clutch button is held (`virtuose/feedback_enabled` goes
`false`) and resumes when it is released. **2026-09-30:** while disabled,
the force no longer drops to zero. **2026-10-01:** during the hold the SYNC
force stays constant and the GUIDANCE force fades out over
`feedback.clutch_guidance_fade_s` (default 0.25 s), then fades back in on
release (`HapticStrategyBase`) -- a frozen guidance
force would be a stale bias while the operator only repositions the handle. This is unchanged by the architecture
described below; only the destructor (node shutdown) and an unexpected
`compute_feedback_parts()` exception still fall back to a hard zero, since
those are genuine "stop everything" conditions, not a normal clutch hold.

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
│   └── guidance_vec_field_feedback.hpp      # W_guide, "vector_field" renderer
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
  attractive **spring** (since 2026-10-02: no damping, no velocity terms, no
  error saturation, no authority scaling) from the operator's *raw* commanded
  pose (`/teleop/target_state/<arm>`, never the executed/blended reference)
  toward the ProDMP look-ahead *pose* (the `point` of
  `/arbitrator/guidance_geometry/<arm>`), with per-axis covariance-derived
  stiffness scaling (computed here from the geometry's covariance). Only the
  final force/torque norm is limited, followed by one first-order filter.
- **`GuidanceVecFieldFeedback` (`W_guide`, renderer `"vector_field"`)**:
  the **tube strategy** itself -- the operator *feels* a tube around the
  learned path, whose width is the learned trajectory covariance. The force
  always points back toward the path, never acts along it, and its magnitude
  is a bounded profile of the distance in tube widths,
  `F = F_max * u^n / (1 + u^n)` (0 on the path, `F_max/2` at the edge,
  saturating); not a spring, and no velocity enters. The arbitrator only
  supplies the path geometry at the phase `j*` of the reference sent to
  the QP (`point`, `tangent`, covariance on `/arbitrator/guidance_geometry/<arm>`);
  the law runs here at 250 Hz against the operator's own pose, followed by a
  low-pass filter. It receives no trajectory table and never reads the
  executed reference.
- **`HapticCueComponent`** (used by the force router, not by the strategy):
  the vibration/pulse cues that tell the operator what the grasp module is
  doing -- see "Grasp-module cues" below.

Both renderers read the SAME topic, `/arbitrator/guidance_geometry/<arm>`
(`GuidanceGeometry`), together with the raw operator pose. The message's
`renderer` field -- set by the arbitrator's `guidance_renderer` parameter
(launch argument `guidance_renderer:=impedance|vector_field`) -- selects the
law, so the renderer is chosen in exactly one place and the arbitrator sends
the path sample that renderer needs. Both renderers satisfy the same
invariants (never reads the executed QP reference, never knows whether B is
enabled, `W_guide^CFI == W_guide^CFBI` and `W_guide^CFV == W_guide^CFBV` for identical inputs).

`HapticStrategyBase` remains the sole owner of robot→Haption frame rotation
and component-independent force/torque limiting. It publishes steady feedback
to `virtuose/external_force_cmd`; the router (`haption_force_router`) is the
sole owner of the continuous-vs-hardware-backstop composition. Components
never touch frames or apply global limits -- they only compute robot-frame
force/torque intent.

## The C/CFI/CFV/CB/CFBI/CFBV shared-autonomy experiment

The `clutch_shared_autonomy` strategy exists to support a clean **factorial**
experiment with two independent axes (plus the guidance renderer when F is on):

- **F (explicit haptic guidance):** off or on -- does the operator feel
  `W_guide` on top of the baseline `W_sync`?
- **B (reference blending):** human-only or blended -- does the QP execute
  the raw human reference, or a reference blended with ProDMP assistance
  (owned entirely by `shared_autonomy_arbitrator`, upstream of this
  package)?

| Condition | QP executed reference | Explicit guidance | External force composition |
|---|---|---|---|
| **C**    | Human reference   | Off | `W_sync(actual, human_ref)` |
| **CFI**  | Human reference   | On, impedance renderer | `W_sync(actual, human_ref) + W_guide^impedance` |
| **CFV**  | Human reference   | On, tube / vector-field renderer | `W_sync(actual, human_ref) + W_guide^vector_field` |
| **CB**   | Blended reference | Off | `W_sync(actual, blended_ref)` |
| **CFBI** | Blended reference | On, impedance renderer | `W_sync(actual, blended_ref) + W_guide^impedance` |
| **CFBV** | Blended reference | On, tube / vector-field renderer | `W_sync(actual, blended_ref) + W_guide^vector_field` |

Naming: **F** = explicit haptic guidance, **B** = blending, last letter = the
guidance renderer (**I**mpedance, tube / **V**ector field).

**Core experimental invariant:** for a given renderer, CFI and CFBI (impedance),
and CFV and CFBV (vector field), use *exactly* the same `W_guide` law for
identical operator/guidance inputs
(`W_guide^CFI == W_guide^CFBI`, `W_guide^CFV == W_guide^CFBV`, enforced by
`test/test_sync_force_feedback_pbt.cpp`).
The only difference between them is that `W_sync`'s reference input differs
(human-only vs. blended) -- **B is controlled entirely upstream, by whatever
`shared_autonomy_arbitrator` publishes on `/qp/target_state/<arm>`, not by a
parameter in this package.** `clutch_shared_autonomy` has exactly one
runtime branch, `guidance_enabled` (the F axis); there is no
`blending_enabled` parameter anywhere in this package's force equation.

### Recommended: the `condition` launch argument

`triago_teleop_arms`'s launch files expose a single
`condition:=C|CFI|CFV|CB|CFBI|CFBV` argument that resolves the whole table below for
you (see `triago_teleop_arms/condition_mapping.py`, the single source of
truth for this mapping, and that package's README):

```bash
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py \
  teleop_device:=haption haption_mode:=clutch \
  condition:=CFBV world_name:=tutorial
```

| Condition | Arbitrator behavior (upstream) | `feedback.strategy` | `feedback.clutch_shared_autonomy.guidance_enabled` | `guidance_renderer` |
|---|---|---|---|---|
| C    | Human reference only (`guidance_mode:=haptic_only`)   | `clutch_shared_autonomy` | `false` | inert |
| CFI  | Human reference only (`guidance_mode:=haptic_only`)   | `clutch_shared_autonomy` | `true`  | `impedance` |
| CFV  | Human reference only (`guidance_mode:=haptic_only`)   | `clutch_shared_autonomy` | `true`  | `vector_field` |
| CB   | Blended reference (`guidance_mode:=blending_only`)     | `clutch_shared_autonomy` | `false` | inert |
| CFBI | Blended reference (`guidance_mode:=haptic_and_blending`)| `clutch_shared_autonomy` | `true`  | `impedance` |
| CFBV | Blended reference (`guidance_mode:=haptic_and_blending`)| `clutch_shared_autonomy` | `true`  | `vector_field` |

The guidance renderer is part of the condition name, so `condition:=` resolves
it too; `guidance_renderer:=` need not be passed and a contradicting value is
rejected by the launch. Without `condition:=`, `guidance_renderer:=impedance|vector_field`
(see "Guidance renderers" below) keeps its manual meaning and can be combined
freely with `guidance_mode`/`clutch_guidance_enabled`.

If you prefer to set the lower-level arguments directly instead of
`condition:=`, the manual equivalent is:

```bash
# Example: CFBI, set manually (guidance_renderer defaults to the launch default)
ros2 launch triago_teleop_arms teleop_arms_robot.launch.py \
  strategy:=haption_clutch feedback:=clutch_shared_autonomy \
  mode:=shared guidance_mode:=haptic_and_blending \
  clutch_guidance_enabled:=true guidance_renderer:=impedance
```

**Status:** `shared_autonomy_arbitrator` publishes the guidance contract this
package expects, `/arbitrator/guidance_geometry/<arm>` (`GuidanceGeometry`) --
see that package's README for the publisher semantics and startup/invalid-
state behavior. `clutch_shared_autonomy` is
still built to **fail safe to sync-only** (equivalent to C/CB) whenever
guidance input is missing or stale (e.g. before the trajectory tables are
ready, or during grasp autonomy), for EITHER renderer, so it remains always
safe to run with `guidance_enabled:=true`.

## Guidance renderers

The `guidance_renderer` launch argument (forwarded to the arbitrator, which
names the renderer in every `GuidanceGeometry` message) selects which of the
two `W_guide` implementations above is used when `guidance_enabled` (F) is on.
It never changes F on/off or B. In the experiment it is not chosen by hand:
the condition name fixes it (`CFI`/`CFBI`: `impedance`, `CFV`/`CFBV`:
`vector_field`), so the two renderers are compared as separate conditions.
For manual runs (no `condition:=`) it is a free argument:

```bash
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py \
  teleop_device:=haption feedback_mode:=shared_guidance \
  blending:=true guidance_renderer:=vector_field
```

| `renderer` | Component | Geometry sample (`point`) | What it renders | Nested config namespace |
|---|---|---|---|---|
| `impedance` | `GuidanceImpedanceFeedback` | look-ahead sample on `x_ref` | operator raw pose vs. look-ahead pose (spring) | `feedback.clutch_shared_autonomy.guidance.impedance.*` |
| `vector_field` | `GuidanceVecFieldFeedback` | sample at the phase `j*` of the QP reference + tangent | the tube: free inside, a ratchet spring opposing leaving, a wall outside, nothing along the path | `feedback.clutch_shared_autonomy.guidance.vector_field.*` |

The tube profile runs in this package. Its knobs are under
`guidance.vector_field.*`: `max_force_n` (saturation, N), `min_width_m`
(smallest tube half-width the profile uses: it caps the steepest slope, about
`0.65 * max_force_n / width`, where the tube is narrow -- start/goal),
`tube_m0` (half-width in sigmas), `profile_exponent` (sharpness), `lpf_alpha`,
and the angular `max_torque_nm` (0 = angular channel off) / `min_width_rad`.
The steepest slope closes a loop through the operator's handle, so too much
of it is a direct route to a limit cycle (a 2 Hz one was recorded at 300 N/m
with an earlier law). Keep `max_force_n` below the peak `W_sync` magnitude so
`W_sync` stays dominant.
`vector_field` has no `use_covariance_scaling` option: the covariance already
shapes the tube width, so a second elementwise scale would double-gate the
same confidence signal. `impedance` keeps `use_covariance_scaling`.

`vector_field` intentionally never applies its own robot→Haption frame
mapping -- like `impedance`, its output stays in the robot frame, and
`HapticStrategyBase` performs that rotation once, centrally, for the
composed wrench. It also never reconstructs any trajectory geometry itself
-- it only renders the field `shared_autonomy_arbitrator` already computed
and published.

### Desktop commissioning and torque safety

The Desktop profile's exact numbers have moved several times during tuning
(see `haption_force_manager/config/haption_feedback_desktop.yaml`'s own
comments for the current, dated values and the reasoning behind each
change) -- read that file directly rather than this paragraph for current
numbers. Both guidance renderers use a similar `lpf_alpha` (~5 Hz cutoff at
the 250 Hz update rate).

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
continuous force budget, are never played while the ownership vibration is
active, and are rate-limited by `router.cue.retrigger_s`.

**The cues have their own force budget.** `haption_interface` clamps the
sustained force (guidance, holds, damping) to `virtuose.max_force_n -
virtuose.cue_budget_n` and the cues to `virtuose.cue_budget_n`, then adds them,
so the sum never exceeds the hardware limit and neither side clips the other:
a strong guidance force can no longer cut a buzz or tap, and every cue is
rendered at its configured strength. The router bounds the cue by
`router.cue.max_force_n`, which must stay at or below the bridge's
`virtuose.cue_budget_n` (Desktop profile: 1 N both; legacy 6D profile: 2 N).
Desktop defaults: ownership buzz 0.2 N at 40 Hz, READY burst 0.8 N / 240 ms,
LOST 2 × 0.8 N / 160 ms (80 ms gap).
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
3. Run CFI and CFV one at a time (one renderer each). For `impedance`, adjust only
   `impedance.linear_stiffness_n_per_m`, keeping its `max_force_n` unchanged
   during initial trials. For `vector_field`, adjust only
   `vector_field.linear_wall_stiffness_n_per_m`/`tube_m0`, keeping
   `max_force_n`/`max_torque_nm` unchanged.
4. Test CB, CFBI and CFBV only after C, CFI and CFV are stable.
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

**Under investigation (2026-09-22): continuous small-amplitude vibration
with no grasp/teleop action.** Ruled out: `router.deadman_hold`/
`router.ownership_hold` -- `deadman` is always true on Desktop hardware (no
physical deadman), so that park branch never executes (a fix here was tried,
found not to reproduce on retest, reverted -- do not re-suspect these). Also
weakened as a primary explanation: raw `virtGetPhysicalSpeed` sensor noise
in `virtuose_server_node_config.cpp`'s same-tick damping -- plausible in
isolation (see `damping_velocity_lpf_alpha`, still available as a secondary
knob below), but the reported trace is clean at first and only rings up
*after* a transient (clutch release / fast motion), which plain sensor noise
being present at a roughly constant level throughout would not explain.

**Current leading hypothesis: `W_sync` is a nearly-undamped spring at the
device.** `feedback.clutch_shared_autonomy.sync.linear_stiffness_n_per_m`
is 30 N/m; against this device's own stated "350 g apparent inertia" (this
file's Desktop envelope, above) and the old `virtuose.damping_lin_ns_per_m`
of 0.35 Ns/m, that's a mass-spring-damper with a ~1.5 Hz natural frequency
and a damping ratio of only ~0.05 -- a resonance that takes roughly
`4/(zeta*omega_n)` =~ 8 seconds to visibly settle once excited. That matches
the reported shape exactly: quiet, then a transient kicks the spring, then
several seconds that look like continuous vibration but are really a slow
ring, not noise and not a new bug -- and it explains why commanded force
looked smooth while velocity looked buzzy (`v = omega*x` amplifies the same
small motion far more visibly than `F = k*x` does at the plot's N-scale).
`0.35` has no derivation comment in `virtuose_config.yaml` (unlike
`damping_ang_nms_per_rad`, scaled from a reference implementation by torque
ratio) -- it looks like it was simply carried over from the reference
implementation and never checked against this project's own `sync.
linear_stiffness_n_per_m`. Raised to `2.0` (targets damping ratio ~0.31).
**Not yet confirmed on the device** -- may feel heavier/more sluggish than
before, retune from there; if angular buzz (also reported, smaller
amplitude) persists, `damping_ang_nms_per_rad` likely needs the same
treatment, but this device's angular apparent inertia isn't documented
anywhere in this repo, so no number is guessed for it yet.

Torque is always computed and felt whenever its owning force is active --
there is no per-force-type or pipeline-stage enable/disable toggle for it
(sync, impedance, and vector_field each always render torque; the router and
`virtuose_server_node` no longer have a kill switch either). The only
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
impedance (`CFI`) and vector-field (`CFV`) variants separately. Move to `CB`,
`CFBI` and `CFBV` only after both force renderers are stable.

## Feedback strategies

`feedback.strategy` has one option:

- **`clutch_shared_autonomy`** (canonical): composable `W_sync`
  (+ optional `W_guide`) strategy for the C/CFI/CFV/CB/CFBI/CFBV experiment above. Use
  this for any shared-autonomy clutch experiment.

(`workspace_boundaries` -- a separate strategy that forwarded/scaled per-arm
CBF wrenches -- was removed; it was never wired into
`SyncForceFeedback` and had no active users.)

`clutch_shared_autonomy` (when `guidance_enabled:=true`) reads the raw operator
target and `/arbitrator/guidance_geometry/<arm>`, for either renderer.
`shared_autonomy_arbitrator` publishes all of these -- see that package's
README for the publisher contract and startup/invalid-state semantics of
each. `clutch_shared_autonomy`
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
