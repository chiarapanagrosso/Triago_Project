# haption_interface

ROS 2 bridge to the Haption Virtuose haptic device, built on Haption's
Virtuose API (shipped in `include/` and `lib/`). The node
`virtuose_server_node`:
- publishes the handle's pose, velocity and buttons;
- renders the wrench commanded on `virtuose/force_cmd`, after its own
  safety layer: watchdog, slew limit, damping and force limits.

Everything that decides *which* force the operator feels lives upstream in
`haption_force_manager`. This package only makes the last hop to the
hardware safe.

```
haption_force_router ─ virtuose/force_cmd ─────┐
                     └ virtuose/cue_force_cmd ─┤
                                               v
                                   virtuose_server_node ── Virtuose API ──> device
                                               │
     virtuose/pose, velocity, buttons, deadman ┘──> triago_teleop_arms, haption_force_manager
```

## Run it

The teleop launches of `triago_teleop_arms` start the node (as
`virtuose_server`) with `config/virtuose_config_desktop.yaml`, whenever the
device is the Haption. If a bridge is already running, they reuse it. So
you can also start the bridge once, on its own, and leave it running
between trials:

```bash
ros2 launch haption_interface virtuose_config.launch.py
```

| Argument | Default | Purpose |
| --- | --- | --- |
| `config_file` | `config/virtuose_config_desktop.yaml` | Parameter file. |
| `debug` | `false` | `true` prints the node output on screen instead of the log. |

The node connects to the device at start-up and then waits
`startup_delay_seconds` for the motor relays. If the connection fails, it
logs the API error and shuts down.

## Node and interfaces

Executable and node `virtuose_server_node`.

| | Topic | Type | Notes |
| --- | --- | --- | --- |
| in | `virtuose/force_cmd` | `geometry_msgs/Wrench` | Sustained wrench, from `haption_force_router`. Device frame. |
| in | `virtuose/cue_force_cmd` | `geometry_msgs/Wrench` | Vibration cues (force only), from the router. |
| out | `/virtuose/pose` | `geometry_msgs/Pose` | Handle pose, device frame. |
| out | `/virtuose/velocity` | `geometry_msgs/Twist` | Handle velocity (`virtGetPhysicalSpeed`), device frame. |
| out | `virtuose/buttons` | `std_msgs/Int8MultiArray` | `[button 1, button 2]`, 1 = pressed. |
| out | `virtuose/deadman` | `std_msgs/Bool` | Deadman switch state. |

Everything is published once per control tick. `/virtuose/pose` and
`/virtuose/velocity` are absolute names; the others are relative to the
node's namespace.

The device frame is the device's native frame: the frame parameters below
are left at identity. The 180° rotation to the robot frame is applied
upstream: `haption.master_to_robot_rotation` in `triago_teleop_arms` for
motion, and `feedback.robot_to_haption_rotation` in
`haption_force_manager` for forces.

### Bench tools

```bash
ros2 run haption_interface haption_force_gui.py        # sliders that publish virtuose/force_cmd
ros2 run haption_interface haption_plotter.py          # live plot of pose, velocity and force_cmd
ros2 run haption_interface haption_workspace_mapper.py # records the handle's reachable box
```

Use the force GUI only with no router running, since both publish
`virtuose/force_cmd`.

## Configuration

Two profiles in `config/`, with the same keys under `virtuose.`:
- **`virtuose_config_desktop.yaml`:** the Virtuose Desktop, used by every
  launch.
- **`virtuose_config_6d.yaml`:** the Virtuose 6D. Its `ip_address` is
  empty: set it before use.

| Parameter | Meaning |
| --- | --- |
| `ip_address` | Address passed to `virtOpen`, as `host#port`. |
| `frequency_hz` | Control loop rate, 1–1000 Hz. Also the device time step. |
| `command_type` | SDK control mode. Keep `COMMAND_TYPE_IMPEDANCE`: the node only sends forces. |
| `indexing_mode` | SDK indexing mode; `2` = none, so the deadman must be held. |
| `force_factor`, `speed_factor` | SDK scale factors. `force_factor` must be ≤ 1.0 (it would act after the limits below); keep both at 1.0. |
| `max_force_n`, `max_torque_nm` | Hardware limit on the norm of the final force and torque. |
| `cue_budget_n` | Part of `max_force_n` reserved for the cues. Must be ≥ `router.cue.max_force_n` in `haption_force_manager`. |
| `force_command_timeout_s` | A command older than this is replaced by zero (watchdog). Cues use the same timeout. |
| `damping_lin_ns_per_m`, `damping_ang_nms_per_rad` | Damping on the handle's own velocity. |
| `damping_velocity_lpf_alpha` | Low-pass filter on the velocity used by the damping only; 1.0 = no filter. |
| `slew_lin_n_per_s`, `slew_ang_nm_per_s` | Maximum rate of change of the commanded force and torque; 0 = no limit. |
| `base_frame`, `observation_frame`, `observation_frame_speed` | SDK frames, `[x, y, z]` + `[qx, qy, qz, qw]`. Identity. |
| `motors_enabled`, `startup_delay_seconds` | Power on the motors at start-up, and how long to wait for them. |
| `debug_mode` | Logs the configuration, the incoming force, API errors, and motor power and failure state every 0.5 s. The teleop launches set it to `false`. |
| `subscription_queue_depth` | Queue depth of the topics. |

The damping, slew and filter parameters are read again on every tick, so
they can be tuned live with `ros2 param set`. The others are read once at
start-up. An invalid rate, scale factor, limit or timeout stops the node
with an error. An unknown `command_type` falls back to
`COMMAND_TYPE_IMPEDANCE`.

`max_force_n` is the last limit in a chain. The force the operator can
actually get is the smallest of this and the limits in
`haption_force_manager` (`feedback.max_force_n`,
`router.continuous_max_force_n`); change them together.

## How it works

On each tick (`TimerCallback`), the node:
1. reads the pose, velocity, buttons and deadman from the device;
2. takes the latest `force_cmd` and cue, or zero if they are older than
   `force_command_timeout_s`;
3. moves the applied wrench toward the command by at most the slew limit,
   keeping its direction, so the handle never feels a step;
4. subtracts the damping, `damping × velocity`;
5. limits the force to `max_force_n - cue_budget_n` and the torque to
   `max_torque_nm`;
6. adds the cue, limited to `cue_budget_n`. Cues skip the slew limit,
   which would flatten them;
7. publishes the device state and sends the wrench with `virtSetForce`.

**Why damping is here.** A damper is passive only if it uses a velocity
measured in the same tick. This node reads the velocity from the device
and applies the damping before the tick ends. A node in another process
would always act on an older velocity, so `haption_force_manager` leaves
its damping at zero.

**Timing.** The device assumes the fixed time step `1/frequency_hz`. A tick
that arrives more than twice as late is logged as a warning.

**Shutdown.** The node switches the motors off and closes the connection.

## Dependencies outside rosdep

- `libtirpc-dev` (`sudo apt install libtirpc-dev`), needed by the Virtuose
  API.
- The Virtuose API itself is in the package (`lib/libVirtuoseAPI.so`,
  x86-64 Linux).
