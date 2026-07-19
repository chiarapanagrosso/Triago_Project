# TRIAGo arm teleoperation

`triago_teleop_arms` turns input from a Haption Virtuose, joystick, keyboard,
or RViz into the left and right `triago_qp_msgs/QpTarget` commands consumed by
the QP controller. It is configuration-driven: robot endpoints, grippers,
visualization, safety behaviour, and device calibration are YAML parameters.

Haption is the primary supported device and the default launch profile.

## Start teleoperation

`triago_teleop_arms` ships **two explicit entry points** — pick the one that
matches where you are running:

| Launch file | Use it for |
| --- | --- |
| `teleop_arms_robot.launch.py` | the **real hardware** (loads `teleop_robot.yaml`) |
| `teleop_arms_sim.launch.py` | the **Gazebo grasp simulation** (loads `teleop_sim.yaml`) |

Build and source the workspace, then start teleoperation on the real robot:

```bash
ros2 launch triago_teleop_arms teleop_arms_robot.launch.py
```

The robot launch declares `use_sim_time:=false` and forwards that clock policy
to the target manager, grasp/held-object tracking, ProDMP generator,
arbitrator, Haption feedback nodes and optional input nodes. The simulation
launch forwards `use_sim_time:=true` to the same coordinated components.

For the Gazebo grasp simulation, use its dedicated entry point instead:

```bash
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py
```

Each entry point selects its TargetManager configuration automatically
(`teleop_arms_robot.launch.py` → `teleop_robot.yaml`, `teleop_arms_sim.launch.py` →
`teleop_sim.yaml`) and exposes the same launch arguments (`strategy`, `config`,
`feedback`, `start_haption_server`, ...), including an optional `config:=...`
override. The gripper `close_mode` is derived from `strategy` so it always
matches the device (keyboard/joypad → hold, Haption/RViz → latched).

The launch also loads `haption_interface/config/virtuose_config.yaml`. Override
it with `virtuose_config:=/path/to/your.yaml` when needed.

The launch argument always selects the strategy; if it is omitted, the default
is `haption_clutch`. Select another Haption behaviour explicitly with:

```bash
ros2 launch triago_teleop_arms teleop_arms_robot.launch.py strategy:=haption_clutch
ros2 launch triago_teleop_arms teleop_arms_robot.launch.py strategy:=haption_joystick
```

If a Haption server is already running, do not start a second server:

```bash
ros2 launch triago_teleop_arms teleop_arms_robot.launch.py start_haption_server:=false
```

Other inputs remain available:

```bash
ros2 launch triago_teleop_arms teleop_arms_robot.launch.py strategy:=rviz
ros2 launch triago_teleop_arms teleop_arms_robot.launch.py strategy:=joypad
ros2 launch triago_teleop_arms teleop_arms_robot.launch.py strategy:=keyboard
```

The keyboard strategy needs a terminal. Launch it in a terminal which accepts
keyboard input; its existing bindings are unchanged.

For experiment bags covering RGB-D perception, QP/CBF, Haption, arbitration,
grasp and handover, see [`EXPERIMENT_RECORDING.md`](EXPERIMENT_RECORDING.md) and
launch `experiment_record.launch.py`.

## Configuration

The shipped files are deliberately small and editable:

| File | Purpose |
| --- | --- |
| `config/teleop_robot.yaml` | Real-hardware TargetManager profile: robot endpoints, RGB-D scene grasping, calibrated gripper positions, safety, and joystick tuning. |
| `config/teleop_sim.yaml` | Standalone simulation TargetManager profile: grasp module, object registry, and all teleoperation settings for any Gazebo world. This is also the single source of truth for grasp *execution* distances (`grasp_module.pregrasp_distance_m`, `grasp_module.top_down_pregrasp_distance_m`); `prodmp_processing`'s grasp-derived goal reads the top-down one via a forwarded launch argument rather than its own copy. |
| `config/grasp_strategies.yaml` | Per-shape grasp generator selection (`cylinder_lateral`, `top_down_only`, `discrete_box`, ...), applied to every dynamic object of that shape discovered in the SDF world, plus default visualization colors. |
| `config/joypad.yaml` | Parameters for the external `joy_node`. |

Each launcher already selects the right TargetManager profile, so you normally
don't pass `config:=...` at all: `teleop_arms_robot.launch.py` loads `teleop_robot.yaml`
and `teleop_arms_sim.launch.py` loads `teleop_sim.yaml`. `joypad.yaml`
is separate only because it configures the `joy_node`, not TargetManager.
You can still override the profile explicitly if needed, for example:

```bash
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py \
  strategy:=haption_clutch \
  config:=$PWD/src/triago_teleop_arms/config/teleop_sim.yaml
```

The `/**` YAML root intentionally applies the file even if the node is launched
in a namespace.

The parameters you will normally tune are:

```yaml
haption.linear_scale: 1.0
haption.angular_scale: 1.0
haption.master_to_robot_rotation: [-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0]
haption.max_linear_speed_mps: 0.0
haption.max_angular_speed_radps: 0.0
```

For Gazebo grasp simulation, `grasp_sim.yaml` also keeps the timing knobs in
one place:

```yaml
use_sim_time: true
grasp_module.approach_duration_s: 1.0
grasp_module.final_approach_duration_s: 0.5
grasp_module.lift_duration_s: 0.6
grasp_module.pregrasp_timeout_s: 30.0
grasp_module.final_approach_timeout_s: 20.0
grasp_module.lift_timeout_s: 20.0
grasp_module.timeout_scale: 1.0
```

Keep `use_sim_time` enabled when Gazebo runs with a low real-time factor;
otherwise wall-clock deadlines can expire before the simulated robot has had
enough simulated time to reach the target.

`master_to_robot_rotation` is a row-major 3×3 rotation matrix. Its default is
a 180-degree rotation around Z, matching the previous Haption X/Y inversion.
Set a non-zero speed limit only after verifying the direction and scale of the
device in the intended robot workspace.

For direct and clutch modes, `haption.require_deadman` defaults to `true`.
Motion is forwarded only while the physical handle deadman is pressed and its
`virtuose/deadman` topic is fresh. Releasing the handle—or losing that topic
for longer than `haption.deadman_timeout_s`—immediately commands zero velocity.
Released-handle holding and force limits are implemented by the force router in
`haption_force_manager`, not by the hardware bridge.

For `haption_joystick`, the `haption.joystick.*` group defines the neutral
device pose, deadbands, gains, spring/damping values, homing thresholds, and
optional force/torque limits. Button `clutch` is a **hold-to-release** button:
while held, the haptic spring is disabled and robot motion is stopped.
While the device is homing, no `QpTarget` messages are published. Publication
begins only after a real Haption pose reaches the neutral tolerance.
Joystick homing is position-only by default. Set
`haption.joystick.require_homing_orientation: true` only when the device's
neutral orientation is calibrated and you explicitly require full 6D homing.
If homing is too weak, tune `haption.joystick.linear_stiffness_n_per_m` and
`linear_damping_ns_per_m` together; keep `max_force_n` at or below the router's
`router.max_force_n` limit.

## Shared autonomy mode

Both entry points accept `mode:=shared` to route the teleoperation command
through `shared_autonomy_arbitrator` instead of driving the QP directly:

```bash
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py \
    strategy:=joypad mode:=shared guidance_mode:=blending_only world_name:=handover
```

| Mode | `target_manager` publishes on | QP receives |
| --- | --- | --- |
| `pure` (default) | `/qp/target_state/<arm>` directly | the operator's raw target (unchanged legacy behaviour) |
| `shared` | `/teleop/target_state/<arm>` | the confidence-blended reference computed by `shared_autonomy_arbitrator` |

`mode:=shared` automatically starts `prodmp_processing`'s
`prodmp_reference_generator` and `shared_autonomy_arbitrator` for
`arbitrator_arm` (default `right`, the only arm with a trained ProDMP model
today). `guidance_mode` (default `haptic_only`; `shared_autonomy_arbitrator`
itself defaults to `blending_only` when launched standalone — pass it
explicitly here) selects whether the blend reaches the QP, is only felt on
the Haption handle, or both — see that package's README for the full
authority-blending law and `prodmp_processing`'s README for how the
reference is trained and generalized to the live start/goal.

`use_sim_time` (default `true` in `teleop_arms_sim.launch.py`) is forwarded
to every node this launch file starts, including the reference generator and
the arbitrator, so the whole shared-autonomy pipeline stays on one clock.

Grasping is unaffected by `mode:=shared`: the grasp module always runs in
full autonomy, and the arbitrator pauses blending (passes the teleop target
straight through) whenever a grasp is `APPROACHING` or `ATTACHED` on its arm.

## The C/CF/CB/CFB shared-autonomy experiment

Both entry points accept a single `condition:=C|CF|CB|CFB` argument that
selects the complete clutch shared-autonomy factorial condition, instead of
having to hand-coordinate `mode`, `guidance_mode`, `feedback`, and
`feedback.clutch_shared_autonomy.guidance_enabled` yourself:

```bash
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py \
  strategy:=haption_clutch condition:=CFB guidance_renderer:=vector_field \
  world_name:=handover
```

| Condition | `mode` | `guidance_mode` | `feedback` | `guidance_enabled` |
| --- | --- | --- | --- | --- |
| `C`   | `shared` | `haptic_only`         | `clutch_shared_autonomy` | `false` |
| `CF`  | `shared` | `haptic_only`         | `clutch_shared_autonomy` | `true`  |
| `CB`  | `shared` | `blending_only`       | `clutch_shared_autonomy` | `false` |
| `CFB` | `shared` | `haptic_and_blending` | `clutch_shared_autonomy` | `true`  |

`condition` is case-insensitive and validated: an unrecognized value fails
the launch with a clear error rather than silently falling back to a
default. `feedback` is always `clutch_shared_autonomy` for every condition
-- only `guidance_mode` (the **B**lending axis, owned entirely by
`shared_autonomy_arbitrator`) and `guidance_enabled` (the explicit haptic
**F**eedback axis, owned entirely by `haption_force_manager`) vary between
conditions. This mapping is defined once, in
`triago_teleop_arms/condition_mapping.py`, and imported by both launch
files, so it cannot drift out of sync between them.

`condition:=` is purely additive: leaving it at its default empty string
falls back to the pre-existing manual workflow (`mode`/`guidance_mode`/
`feedback` set individually), so this does not change any existing
behaviour. `guidance_renderer:=impedance|vector_field` is orthogonal to
`condition` and selects how the explicit guidance force (F) is physically
rendered when it's on -- see `haption_force_manager`'s README.

## Optional force feedback

Feedback is disabled by default. For a Haption direct or clutch session, select
one feedback type with the `feedback` launch argument:

```bash
ros2 launch triago_teleop_arms teleop_arms_robot.launch.py \
  strategy:=haption_clutch feedback:=clutch_shared_autonomy
```

Available types are `clutch_shared_autonomy` (canonical, composable W_sync +
optional W_guide for the C/CF/CB/CFB experiment) and `workspace_boundaries`
(kept for future use, forwards CBF wrenches from the QP stack). They are
implemented by `haption_force_manager`; its single configuration file is
`haption_force_manager/config/haption_feedback.yaml`.
`feedback:=none` sends no force feedback.
In `haption_clutch` mode, holding the clutch button disables external feedback
until the button is released, so repositioning the device feels unresisted.
Feedback can also be selected with `haption_joystick`; its internal centering
spring and external feedback use separate topics and are safely combined by
`haption_interface`.
The Virtuose applies haptic forces only while its physical deadman is held.
Joystick therefore homes with the deadman held and publishes no QP targets
until neutral is reached. Releasing the deadman immediately suppresses targets
and requires a new deadman-held homing cycle before teleoperation resumes.
The joystick spring button also starts this neutral check: releasing that
button recentres the handle without moving the robot reference.

The common configuration groups are:

- `topics.*`: QP, marker, and device ROS names. Names are relative by default,
  so ROS namespaces work naturally.
- `grippers.left.*` / `grippers.right.*`: controller topic, joint name, and
  calibrated open/closed positions.
- `control.*`: target publication rate and RViz minimum-jerk duration.
- `safety.*`: target-to-real end-effector coupling checks. `disabled` preserves
  the former behaviour; `hold` stops virtual-target integration beyond either
  configured error limit.
- `visualization.*`: marker enable flag, frame, opacity, and gripper geometry.

## Haption modes and buttons

`haption_direct` maps Haption velocity directly to the active arm.
`haption_clutch` freezes the active arm while the clutch button is held.
`haption_joystick` applies a spring about a configured neutral device pose and
turns displacement into robot velocity.

`haption.buttons.gripper` is interpreted as a single click; the same button
can be used for `haption.buttons.arm_switch` as a double click, which is the
default. Configure distinct indices if your device layout is more convenient.

## Grasp module (`grasp_module_manager`)

`GraspModuleManager` turns a single "close the gripper" request into a full
autonomous grasp (and, between the two arms, a hand-to-hand handover). It is
**owned by `TargetManager`**: it is the only
component allowed to publish QP targets and gripper trajectories while a grasp
is running. Input strategies (Haption, keyboard, ...) only ever call
`request_gripper(arm, 'open'|'close')`; the manager decides what that means.

Both backends consume the same `PerceivedScene` geometry. Simulation commits
`ATTACH`/`DETACH` through Gazebo link-attacher services. The physical backend
assumes the calibrated close command grasped the selected `object_<id>` and
keeps the same approach, lift, hold, release, QP-ownership and CBF lifecycle.
It consumes both live `/perception/tracked_scene` and transient-local
`/perception/world_snapshot`, so it may start after exploration has frozen.

### Continuous grasp tracking ("GRASP READY")

While an arm is `IDLE`, `_update_continuous_tracking()` runs in the background:
for every graspable object within `grasp_module.manifold_activation_radius_m`
it computes the closest valid grasp pose (cylinder-lateral manifold, discrete
box faces, or top-down) and the position/orientation error to it. When that
error crosses the entry threshold it marks the arm **GRASP READY** (with
hysteresis so the RViz marker doesn't flicker) — the cue that a button press
will grasp.

### Per-arm grasp state machine

Each arm runs an independent state machine, advanced every control tick by
`tick()`:

| State | Meaning / exit condition |
| --- | --- |
| `IDLE` | Teleop. A `close` request that is GRASP READY starts a grasp. |
| `PREGRASP` | Move to the standoff pose (only used when a grasp/handover is started from farther out). Exits when the pose is reached. |
| `GRASP_ALIGN` | Center precisely on the object's approach axis (null the lateral miss-distance, square up orientation) at a small standoff, so the fingers straddle the object instead of sweeping into it. Exits when centered. |
| `FINAL_APPROACH` | Straight-line insertion to the grasp pose. Exits when the configured position and orientation tolerances are reached. |
| `CLOSE` | Arm frozen at its achieved pose; fingers close. Exits after the close duration. |
| `ATTACH` | Commit ownership: Gazebo calls `AttachLink`; hardware assumes the completed close command succeeded. |
| `LIFT` | Raise the object clear of the surface. Exits at the lift pose. |
| `HOLD` | Object held; the arm is returned to teleop (the operator can move it). |
| `DETACH` | Release ownership: Gazebo calls `DetachLink`; hardware opens the fingers. |
| `HANDOVER_DEPART` | The giver backs out along its approach axis after a handover, then restores its CBF pairs. |
| `ABORT_RETREAT` | A phase timed out; back out to the pregrasp pose, then restore the CBF and return to `IDLE`. |

**Simple grasp:** `IDLE` →(button, GRASP READY)→ `GRASP_ALIGN` →
`FINAL_APPROACH` → `CLOSE` → `ATTACH` → `LIFT` → `HOLD`; releasing
(`open`) runs `DETACH` and returns to `IDLE`.

### Handover (object already held by the other arm)

If the tracked object is already held by the other arm, a button press starts a
handover instead of a normal pick. Because the CBF initially keeps the empty
(receiver) arm away from the held object, the transfer is *armed* as soon as
the receiver is within `grasp_module.handover_trigger_radius_m` — it does not
have to reach the tight GRASP READY threshold first. The approach then runs the
same `GRASP_ALIGN` → `FINAL_APPROACH` → `CLOSE` phases, after which the object
is **detached from the giver first and then attached to the receiver** (the
link-attacher forbids attaching an already-attached link). The receiver goes to
`HOLD`; the giver runs `HANDOVER_DEPART` (retreat) and only then reports the
object released. If the receiver attach ever fails mid-transfer, the object is
re-attached to the giver so it is not dropped.

### CBF coordination

The manager publishes `triago_cbf_msgs/GraspStateUpdate` on
`grasp_module.grasp_state_topic` so the CBF can relax/restore exactly the right
collision pairs at each stage:

- **`APPROACHING`** — relax the grasping gripper ↔ target object (so the QP may
  drive into it). During a handover it also relaxes the two arms'
  end-effector ↔ end-effector pairs (gripper + wrist) so the grippers can meet.
- **`ATTACHED`** — the object becomes part of the holding arm (no self-collision
  with it) while still avoiding the other arm and world obstacles. Its pose is
  republished every tick so the CBF tracks it as the arm moves.
- **`RELEASED`** — restore the object as a full obstacle (and, after a handover,
  restore the gripper ↔ gripper pairs — done only after the giver has retreated
  clear, to avoid a barrier spike).

### Robustness details

- **Fingers open before approaching**, so the object passes between them rather
  than colliding with the gripper body in Gazebo.
- **Freeze on close**: the arm is re-commanded to its achieved pose before the
  fingers close, so the QP holds a reachable target and stays quiet.
- **Abort-retreat** on any phase timeout, keeping the object-collision relaxed
  until the arm is clear.

### Key parameters

| Parameter | Purpose |
| --- | --- |
| `grasp_module.enabled` | Master switch for the grasp module. |
| `grasp_module.manifold_activation_radius_m` | Only track objects within this radius of the EE. |
| `grasp_module.grasp_position_threshold_m` / `_stay_m` | GRASP READY enter/stay position thresholds. |
| `grasp_module.grasp_orientation_threshold_rad` / `_stay_rad` | GRASP READY enter/stay orientation thresholds. |
| `grasp_module.handover_trigger_radius_m` | How close the receiver must be to arm a handover (before GRASP READY). |
| `grasp_module.align_centering_tol_m` / `align_orientation_tol_rad` / `align_standoff_m` | `GRASP_ALIGN` centering tolerances and standoff. |
| `grasp_module.pregrasp_distance_m`, `lift_distance_m` | Approach standoff and lift height. |
| `grasp_module.*_duration_s`, `*_timeout_s`, `timeout_scale` | Phase trajectory durations and deadlines. |
| `grasp_module.scene_topic` / `snapshot_topic` | Live and frozen perceived-scene inputs. |
| `grasp_module.attach_service` / `detach_service` | Gazebo-only link-attacher service names. |
| `grasp_module.grasp_state_topic` | Topic for `GraspStateUpdate` to the CBF. |

## Design boundary

The package is reusable across namespaces, controller names, gripper models,
and input-device calibrations. It intentionally remains a two-arm manager
with `left` and `right` semantics, because its `QpState` input and QP target
interface are defined that way. Supporting arbitrary arm counts would require
an interface/message redesign outside this package.
