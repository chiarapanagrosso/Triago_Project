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
| `teleop_arms_robot.launch.py` | the **real hardware** (loads `robot.yaml`) |
| `teleop_arms_sim.launch.py` | the **Gazebo grasp simulation** (loads `grasp_sim.yaml`) |

Build and source the workspace, then start teleoperation on the real robot:

```bash
ros2 launch triago_teleop_arms teleop_arms_robot.launch.py
```

For the Gazebo grasp simulation, use its dedicated entry point instead:

```bash
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py
```

Each entry point selects its TargetManager configuration automatically
(`teleop_arms_robot.launch.py` → `robot.yaml`, `teleop_arms_sim.launch.py` →
`grasp_sim.yaml`) and exposes the same launch arguments (`strategy`, `config`,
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

## Configuration

The shipped files are deliberately small and editable:

| File | Purpose |
| --- | --- |
| `config/robot.yaml` | Standalone real-hardware TargetManager profile: robot endpoints, Haption calibration, grippers (incremental contact-stopped closure), safety, and joystick tuning. |
| `config/grasp_sim.yaml` | Standalone simulation TargetManager profile: all normal teleoperation settings plus the Gazebo grasp module and object registry. |
| `config/joypad.yaml` | Parameters for the external `joy_node`. |

Each launcher already selects the right TargetManager profile, so you normally
don't pass `config:=...` at all: `teleop_arms_robot.launch.py` loads `robot.yaml`
and `teleop_arms_sim.launch.py` loads `grasp_sim.yaml`. `joypad.yaml`
is separate only because it configures the `joy_node`, not TargetManager.
You can still override the profile explicitly if needed, for example:

```bash
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py \
  strategy:=haption_clutch \
  config:=$PWD/src/triago_teleop_arms/config/grasp_sim.yaml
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

## Optional force feedback

Feedback is disabled by default. For a Haption direct or clutch session, select
one feedback type with the `feedback` launch argument:

```bash
ros2 launch triago_teleop_arms teleop_arms_robot.launch.py \
  strategy:=haption_clutch feedback:=pose_error
```

Available types are `pose_error`, `qp_residual`, and
`workspace_boundaries`. They are implemented by `haption_force_manager`; its
single configuration file is `haption_force_manager/config/haption_feedback.yaml`.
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

## Design boundary

The package is reusable across namespaces, controller names, gripper models,
and input-device calibrations. It intentionally remains a two-arm manager
with `left` and `right` semantics, because its `QpState` input and QP target
interface are defined that way. Supporting arbitrary arm counts would require
an interface/message redesign outside this package.
