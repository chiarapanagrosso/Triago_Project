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
`teleop_sim.yaml`). The robot launch retains its low-level launch arguments.
The simulation launch instead exposes the operator-facing `teleop_device`,
`haption_mode`, `blending`, `feedback_mode`, `condition`,
`guidance_renderer`, and `world_name` interface described below.

Both launches load `haption_interface/config/virtuose_config.yaml` when using
Haption.

Simulation inputs are selected by device. `haption_mode` defaults to
`clutch` and is ignored for other devices:

```bash
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py teleop_device:=rviz
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py teleop_device:=keyboard
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py teleop_device:=joypad
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py \
  teleop_device:=haption haption_mode:=clutch
```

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

Operator arm selection uses the device-independent, retained
`/teleop/active_arm` topic (`left` or `right`, initially `right`). With a
joypad, holding only LB selects the left arm and holding only RB selects the
right arm; holding both preserves the last selection while retaining the
existing dual-arm command behavior. Haption arm switching updates the same
generic topic and continues publishing `virtuose/active_arm` for the force
manager and legacy device-specific tools.

The experiment manager owns both structured user-study recording and the
standalone bag launcher covering RGB-D perception, QP/CBF, Haption,
arbitration, grasp and handover. See the experiment manager's
[`EXPERIMENT_RECORDING.md`](../triago_experiment_manager/EXPERIMENT_RECORDING.md)
and launch `triago_experiment_manager experiment_record.launch.py`.

### Complete real RGB-D pick and handover

Build the packages that own the installed models, launch wiring and grasp
runtime, then source the resulting overlay:

```bash
colcon build --packages-select prodmp_processing shared_autonomy_arbitrator \
  triago_teleop_arms triago_experiment_manager --symlink-install
source install/setup.bash
```

Start these commands in separate sourced terminals. The recorder is started
before perception so the exploration and frozen scene are part of the bag.

```bash
# 1. Real QP/controller stack and RealSense camera.
ros2 launch triago_qp_controller robot.launch.py use_vision:=true

# 2. Complete low-bandwidth trial recorder (set include_rgbd:=true when needed).
ros2 launch triago_experiment_manager experiment_record.launch.py \
  trial_id:=T001 condition:=CFI \
  include_rgbd:=false notes:="real RGB-D right pick, left handover"

# 3. Detect the single parallelepiped, inspect it, return the head and freeze.
ros2 launch triago_perception world_exploration.launch.py \
  environment:=real expected_objects:=1

# 4. After /perception/world_state reports FROZEN, start the full task.
ros2 launch triago_teleop_arms teleop_arms_robot.launch.py \
  strategy:=haption_clutch condition:=CFI left_handover:=true \
  use_sim_time:=false
```

Use `condition:=CFBI` (or `CFBV`) in both the recorder metadata and
teleoperation command for the blended-motion trial. `CFI`/`CFV` retain
learned-trajectory haptic guidance but pass the human target to the QP;
`CFBI`/`CFBV` also send the blended target.
On real hardware the pick target is selected as the only graspable box, so its
RGB-D track ID is deliberately not configured.

The shipped left model contains both position and orientation ProDMP channels.
After the operator selects the receiver, the coordinator compares the learned
terminal quaternion with the valid lateral box-grasp orientations and locks
the compatible object-relative candidate. The arbitrator then provides both
linear and angular learned assistance; the grasp manager retains ownership of
the final alignment, closing and transfer transaction.

The operator sequence is:

1. With the right arm active, approach until `GRASP READY`, then single-click
   the gripper button. Wait for the right arm to close, lift and enter `HOLD`.
2. Move the held object to a comfortable transfer region. Double-click the
   arm-switch button to select the left arm.
3. Wait for `/handover/left_skill_ready.ready=true` and
   `/handover/assistance_arm: left`, then follow the learned left-arm approach.
4. Once the receiver is within the handover trigger region, single-click its
   gripper button. The left gripper closes, ownership changes to `left`, the
   right gripper opens and the right arm retreats.

Completion is observable on `/handover/held_object_owner` (`left`) and
`/grasp_module/grasp_state` (left `HOLDING`). Stop the recorder only after
those events. The hardware backend currently verifies commanded state, not
physical contact: gripper calibration and a supervised dry run remain required
before handling a valuable object.

## Configuration

The shipped files are deliberately small and editable:

| File | Purpose |
| --- | --- |
| `config/teleop_robot.yaml` | Real-hardware TargetManager profile: robot endpoints, RGB-D scene grasping, calibrated gripper positions, safety, and joystick tuning. |
| `config/teleop_sim.yaml` | Standalone simulation TargetManager profile: grasp module, object registry, and all teleoperation settings for any Gazebo world. |
| `config/grasp_strategies.yaml` | Per-shape grasp generator selection (`cylinder_lateral`, `top_down_only`, `discrete_box`, ...), applied to every dynamic object of that shape discovered in the SDF world, plus default visualization colors. |
| `config/joypad.yaml` | Parameters for the external `joy_node`. |

Each launcher selects the right TargetManager profile:
`teleop_arms_robot.launch.py` loads `teleop_robot.yaml` and
`teleop_arms_sim.launch.py` loads `teleop_sim.yaml`. `joypad.yaml` is separate
because it configures `joy_node`, not TargetManager. The simulation profiles
are intentionally fixed by the launch; edit the YAML when commissioning a
different simulation configuration.

The parent teleop launches own the shared `pregrasp_distance_m` and
`top_down_pregrasp_distance_m` arguments. They pass those values to the grasp
manager, ProDMP generator and handover coordinator together (simulation
defaults: `0.10 m`; hardware defaults: `0.18 m`). During an active learned
handover, the coordinator's `candidate_object_to_pregrasp` transform is the
stronger contract: the receiver tracker composes that exact transform with the
live held-object pose, so its readiness gate, marker and grasp transaction
cannot independently select a different face, wrist branch, height or standoff.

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
grasp_module.align_timeout_s: 5.0
grasp_module.final_approach_timeout_s: 10.0
grasp_module.lift_timeout_s: 3.0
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

In simulation, `blending:=true` routes any teleoperation device through the
shared-autonomy handover pipeline instead of driving the QP directly:

```bash
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py \
    teleop_device:=joypad blending:=true world_name:=tutorial
```

| Mode | `target_manager` publishes on | QP receives |
| --- | --- | --- |
| `pure` (default) | `/qp/target_state/<arm>` directly | the operator's raw target (unchanged legacy behaviour) |
| `shared` | `/teleop/target_state/<arm>` | the confidence-blended reference computed by `shared_autonomy_arbitrator` |

`blending:=true` starts the right pick generator, left handover generator,
single dual-arm arbitrator, held-object tracker, and handover task coordinator.
The low-level `teleop.mode`, `guidance_mode`, arm selection, and handover
switches are derived internally.

Simulation time is fixed to `true` and forwarded to every node this launch
starts, including both reference generators and the arbitrator.

Grasping is unaffected by shared execution: the grasp module always runs in
full autonomy, and the arbitrator pauses blending (passes the teleop target
straight through) whenever a grasp is `APPROACHING` or `ATTACHED` on its arm.

## The C/CFI/CFV/CB/CFBI/CFBV shared-autonomy experiment

Both entry points accept a single `condition:=C|CFI|CFV|CB|CFBI|CFBV` argument that
selects the complete clutch shared-autonomy factorial condition, instead of
having to hand-coordinate `mode`, `guidance_mode`, `feedback`, and
`feedback.clutch_shared_autonomy.guidance_enabled` yourself:

```bash
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py \
  teleop_device:=haption haption_mode:=clutch \
  condition:=CFBV world_name:=tutorial
```

The condition name also fixes the guidance renderer, so no
`guidance_renderer:=` is needed (see below).

| Condition | `mode` | `guidance_mode` | `feedback` | `guidance_enabled` | renderer |
| --- | --- | --- | --- | --- | --- |
| `C`    | `shared` | `haptic_only`         | `clutch_shared_autonomy` | `false` | none |
| `CFI`  | `shared` | `haptic_only`         | `clutch_shared_autonomy` | `true`  | `impedance` |
| `CFV`  | `shared` | `haptic_only`         | `clutch_shared_autonomy` | `true`  | `vector_field` (tube) |
| `CB`   | `shared` | `blending_only`       | `clutch_shared_autonomy` | `false` | none |
| `CFBI` | `shared` | `haptic_and_blending` | `clutch_shared_autonomy` | `true`  | `impedance` |
| `CFBV` | `shared` | `haptic_and_blending` | `clutch_shared_autonomy` | `true`  | `vector_field` (tube) |

Reading the names: **F** = explicit haptic guidance, **B** = blending, and the
last letter is the guidance renderer (**I**mpedance, tube / **V**ector field).
`C` and `CB` render no guidance, so they have no renderer.

Pure teleoperation (`C`) also **draws no learned trajectory**, in every world:
the ProDMP generators run with `publish_rviz:=false` (no planned path, tube,
start/goal or live target) and the arbitrator drops its look-ahead arrow
(`rviz_guidance_arrow:=false`). Only the reference (x_ref) marker and the grasp
pose solution stay on screen. The pipeline itself is unchanged; the decision
is `condition_mapping.shows_learned_trajectory()`.

`condition` is case-insensitive and validated: an unrecognized value fails
the launch with a clear error rather than silently falling back to a
default. `feedback` is always `clutch_shared_autonomy` for every condition
-- only `guidance_mode` (the **B**lending axis, owned entirely by
`shared_autonomy_arbitrator`) and `guidance_enabled` (the explicit haptic
**F**eedback axis, owned entirely by `haption_force_manager`) vary between
conditions. This mapping is defined once, in
`triago_teleop_arms/condition_mapping.py`, and imported by both launch
files, so it cannot drift out of sync between them.

In simulation, a condition requires `teleop_device:=haption` and
`haption_mode:=clutch`, starts the complete handover stack for every
experimental cell, and overrides `blending` and `feedback_mode`.
The guidance renderer is part of the condition name and is resolved
automatically (`CFI`/`CFBI`: `impedance`, `CFV`/`CFBV`: `vector_field`), so
`guidance_renderer:=` must be left empty or agree with the condition: a
contradicting value (e.g. `condition:=CFI guidance_renderer:=vector_field`)
fails the launch. For `C` and `CB` no guidance is rendered and the renderer is
inert. Without `condition:=`, `guidance_renderer:=impedance|vector_field` keeps
its manual meaning. The old names `CF` and `CFB` no longer identify a single
condition and are rejected with a hint.

## Optional force feedback

Feedback is disabled by default. For a Haption direct or clutch session, select
one feedback type. Simulation uses the semantic `feedback_mode` interface:

```bash
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py \
  teleop_device:=haption feedback_mode:=shared_guidance
```

The robot launch retains its existing low-level `feedback` argument:

```bash
ros2 launch triago_teleop_arms teleop_arms_robot.launch.py \
  strategy:=haption_clutch feedback:=clutch_shared_autonomy
```

Available types are `clutch_shared_autonomy` (canonical, composable W_sync +
optional W_guide for the C/CFI/CFV/CB/CFBI/CFBV experiment) and `workspace_boundaries`
(kept for future use, forwards CBF wrenches from the QP stack). They are
implemented by `haption_force_manager`. Robot, simulation, and standalone
feedback launches default to the conservative Virtuose Desktop profile,
`haption_force_manager/config/haption_feedback_desktop.yaml`. The previous
higher-force profile remains available as `haption_feedback.yaml` through the
robot launch's `feedback_config:=...` override.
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
After attachment, the frozen object's pose is replaced on every grasp-tracking
update by the stored gripper-to-object transform composed with the live
end-effector pose. Receiver grasp candidates, held-object tracking, collision
updates and the object-relative left ProDMP therefore all follow the moving
object.

### Continuous grasp tracking ("GRASP READY")

While an arm is `IDLE`, `_update_continuous_tracking()` runs in the background:
for every graspable object within `grasp_module.manifold_activation_radius_m`
it computes the closest valid grasp pose (cylinder-lateral manifold, discrete
box faces, or top-down) and the position/orientation error to it. When that
error crosses the entry threshold it marks the arm **GRASP READY** (with
hysteresis so the RViz marker doesn't flicker) — the cue that a button press
will grasp.

The pre-grasp is steadied so it does not slide away while the operator lines
up with it. The solvers place the candidate's free parameters (cylinder yaw and
height, box height) at a *query point*, not at the raw EE: the point stays
still while the EE moves within `grasp_module.candidate_leash_m` of it, and is
dragged along, trailing by the leash, only by larger motions. So small
corrections see a fixed target, and walking around the object still moves it
smoothly. Another candidate (face, grasp type, object) must also beat the
shown one by `grasp_module.candidate_switch_margin` to replace it. Both at `0`
restore the old follow-the-EE behavior.

The leash is only for lining up, so it shrinks when the EE is *misplaced*
with respect to the shown pose: it is full up to the GRASP READY stay
thresholds (`grasp_position_threshold_stay_m`,
`grasp_orientation_threshold_stay_rad`), and gone at
`grasp_module.candidate_leash_release_position_m` /
`candidate_leash_release_orientation_rad` (position and orientation error to
the shown pre-grasp; the worse of the two decides). Beyond that the solvers
follow the raw EE, so a far-off hand gets a pose that adapts to it at once.

### Per-arm grasp state machine

Each arm runs an independent state machine, advanced every control tick by
`tick()`:

| State | Meaning / exit condition |
| --- | --- |
| `IDLE` | Teleop. A `close` request that is GRASP READY starts a grasp. |
| `GRASP_ALIGN` | Center precisely on the object's approach axis (null the lateral miss-distance, square up orientation) at a small standoff, so the fingers straddle the object instead of sweeping into it. Exits when centered. |
| `FINAL_APPROACH` | Straight-line insertion to the grasp pose. Exits when the configured position and orientation tolerances are reached. |
| `CLOSE` | Arm frozen at its achieved pose; fingers close. Exits after the close duration. |
| `ATTACH` | Commit ownership: Gazebo calls `AttachLink`; hardware assumes the completed close command succeeded. |
| `LIFT` | Raise the object clear of the surface. Exits at the lift pose. |
| `HOLD` | Object held; the arm is returned to teleop (the operator can move it). |
| `DETACH` | Release ownership: Gazebo calls `DetachLink`; hardware opens the fingers. |
| `HANDOVER_DEPART` | The giver backs out along its approach axis after a handover, then restores its CBF pairs. |
| `ABORT_RETREAT` | A phase timed out; back out along the approach axis, then restore the CBF and return to `IDLE`. |

**Simple grasp:** `IDLE` →(button, GRASP READY)→ `GRASP_ALIGN` →
`FINAL_APPROACH` → `CLOSE` → `ATTACH` → `LIFT` → `HOLD`; releasing
(`open`) runs `DETACH` and returns to `IDLE`.

### Handover (object already held by the other arm)

If the tracked object is already held by the other arm, a button press starts a
handover instead of a normal pick. Like a normal pick it requires GRASP READY:
without it the button only closes the fingers. The approach runs the same
`GRASP_ALIGN` → `FINAL_APPROACH` → `CLOSE` phases, after which the object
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
| `grasp_module.candidate_leash_m` / `candidate_switch_margin` | Pre-grasp steadiness: dead zone before the pose follows the EE, and selection hysteresis between candidates. |
| `grasp_module.candidate_leash_release_position_m` / `_orientation_rad` | EE error to the shown pre-grasp at which the leash is fully gone (it shrinks from the READY stay thresholds). |
| `grasp_module.align_centering_tol_m` / `align_orientation_tol_rad` / `align_standoff_m` | `GRASP_ALIGN` centering tolerances and standoff. |
| `grasp_module.pregrasp_distance_m`, `lift_distance_m` | Approach standoff and lift height. |
| `grasp_module.*_speed_mps`, `track_*`, `*_timeout_s`, `timeout_scale` | TRACK-mode speed caps/gains (`GRASP_ALIGN`, `FINAL_APPROACH`, `LIFT`, retreats) and phase deadlines. |
| `grasp_module.scene_topic` / `snapshot_topic` | Live and frozen perceived-scene inputs. |
| `grasp_module.attach_service` / `detach_service` | Gazebo-only link-attacher service names. |
| `grasp_module.grasp_state_topic` | Topic for `GraspStateUpdate` to the CBF. |

## Design boundary

The package is reusable across namespaces, controller names, gripper models,
and input-device calibrations. It intentionally remains a two-arm manager
with `left` and `right` semantics, because its `QpState` input and QP target
interface are defined that way. Supporting arbitrary arm counts would require
an interface/message redesign outside this package.
