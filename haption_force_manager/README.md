# haption_force_manager

Haptic feedback for the Haption Virtuose. The package computes the force the
operator feels on the handle and sends one wrench command to the device
bridge in `haption_interface`.

```
/qp/target_state/<arm>, /qp_debug/ee_real ──┐
/teleop/target_state/<arm>                  ├─> haption_manager_node ─ virtuose/external_force_cmd ─┐
/arbitrator/guidance_geometry/<arm> ────────┘                                                     │
virtuose/joystick_force_cmd (joystick mode) ──────────────────────────────────────────────────────┤
virtuose/deadman, pose, velocity, autonomous_motion, haptic_cue ──────────────────────────────────┤
                                                                                                  v
                                       haption_force_router ─> virtuose/force_cmd ─────> haption_interface
                                                             └> virtuose/cue_force_cmd ─┘
```

- **`haption_manager_node`** computes the feedback wrench:
  - `W_sync`, a synchronization spring felt in every condition;
  - plus, when guidance is enabled, `W_guide` toward the learned ProDMP path.
- **`haption_force_router`** is the only node that publishes
  `virtuose/force_cmd`. It adds the joystick centering spring and the
  parking springs, applies the force limits, and generates the vibration
  cues of the grasp module.

In the thesis, `W_guide` is called assistive feedback. Its `impedance`
renderer is the guidance feedback, and its `vector_field` renderer is the
forbidden-region feedback.

## Run it

`triago_teleop_arms` starts both nodes with
`config/haption_feedback_desktop.yaml`. The router runs whenever the
device is the Haption. The feedback node runs in simulation unless
`feedback_mode:=none`, and on the robot with
`feedback:=clutch_shared_autonomy` or a `condition:=`. The usual way to run
an experimental condition:

```bash
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py \
    teleop_device:=haption haption_mode:=clutch condition:=CFBV world_name:=shield_world
```

Standalone, next to a running `haption_interface` bridge:

```bash
ros2 launch haption_force_manager haption_feedback.launch.py
```

| Argument | Default | Purpose |
| --- | --- | --- |
| `config` | `config/haption_feedback_desktop.yaml` | Parameter file for both nodes. |

### The experimental conditions

Two independent switches, set by `condition:=` in the teleop launches
(`triago_teleop_arms/condition_mapping.py`):

| Condition | QP follows | Guidance felt (`guidance_enabled`) | Renderer |
| --- | --- | --- | --- |
| C | operator's reference | no | – |
| CFI | operator's reference | yes | `impedance` |
| CFV | operator's reference | yes | `vector_field` |
| CB | blended reference | no | – |
| CFBI | blended reference | yes | `impedance` |
| CFBV | blended reference | yes | `vector_field` |

Blending (B) is decided upstream by `shared_autonomy_arbitrator`. This
package has no blending switch: `W_sync` compares the robot with whatever
reference is on `/qp/target_state/<arm>`. Guidance (F) is the parameter
`feedback.clutch_shared_autonomy.guidance_enabled`. The renderer is named in
each `GuidanceGeometry` message, which the arbitrator fills according to its
`guidance_renderer` parameter.

## Nodes and interfaces

Topic names without a leading `/` are relative, so the nodes work under a
namespace.

### `haption_manager_node` (node name `haption_force_manager`)

| | Topic | Type | Notes |
| --- | --- | --- | --- |
| in | `qp_debug/ee_real` | `triago_qp_msgs/QpState` | Measured hand poses and twists. |
| in | `qp/target_state/<arm>` | `triago_qp_msgs/QpTarget` | Reference the QP executes (`W_sync`). |
| in | `/teleop/target_state/<arm>` | `triago_qp_msgs/QpTarget` | Operator's own reference (`W_guide`). |
| in | `/arbitrator/guidance_geometry/<arm>` | `triago_qp_msgs/GuidanceGeometry` | Path sample, tangent and covariance (`W_guide`). |
| in | `virtuose/active_arm` | `std_msgs/String` | Arm the device controls; no feedback for anything else. |
| in | `virtuose/feedback_enabled` | `std_msgs/Bool` | False while the clutch is held. |
| out | `virtuose/external_force_cmd` | `geometry_msgs/Wrench` | Feedback wrench in the Haption frame. |
| out | `/haption_force_manager/debug/{sync,guidance,composed}_wrench` | `geometry_msgs/WrenchStamped` | `W_sync`, `W_guide` and their sum in `base_footprint`, before rotation and limits. |

### `haption_force_router`

| | Topic | Type | Notes |
| --- | --- | --- | --- |
| in | `virtuose/external_force_cmd` | `geometry_msgs/Wrench` | From `haption_manager_node`. |
| in | `virtuose/joystick_force_cmd` | `geometry_msgs/Wrench` | Centering spring of the joystick strategy (`triago_teleop_arms`). |
| in | `virtuose/deadman`, `virtuose/joystick_mode_active` | `std_msgs/Bool` | Decide whether to park the released handle. |
| in | `virtuose/pose`, `virtuose/velocity` | `geometry_msgs/Pose`, `Twist` | Device state, for the parking springs. |
| in | `virtuose/autonomous_motion` | `std_msgs/Bool` | Heartbeat from `target_manager`: the grasp module owns the active arm. |
| in | `virtuose/haptic_cue` | `std_msgs/String` | `ready` or `lost`, from the grasp module. |
| out | `virtuose/force_cmd` | `geometry_msgs/Wrench` | Final sustained wrench for the device. |
| out | `virtuose/cue_force_cmd` | `geometry_msgs/Wrench` | Vibration cues, on their own channel. |

### `haption_force_diagnostics.py`

```bash
ros2 run haption_force_manager haption_force_diagnostics.py --ros-args -p window_seconds:=30.0
```

A live dashboard with ten panels:
- the final force and torque sent to the device;
- `W_sync` and `W_guide`, force and torque;
- the device's linear and angular velocity;
- the `W_sync` position error and the robot hand's velocity, for the
  active arm.

## Configuration

Two profiles in `config/`, each holding the parameters of both nodes:

- **`haption_feedback_desktop.yaml`:** used by every launch, sized for the
  Virtuose Desktop. Its comments give the reasoning behind each value.
- **`haption_feedback.yaml`:** a higher-force profile with the same
  structure. It is chosen on the robot with
  `feedback_config:=<path>/haption_feedback.yaml`.

Parameter groups:

- `feedback.*`: topics, rate (250 Hz), the force and torque limits of the
  feedback node, `robot_to_haption_rotation`, and `clutch_guidance_fade_s`.
- `feedback.clutch_shared_autonomy.sync.*`: `W_sync` stiffness and damping.
  Damping is zero here on purpose; it is applied in `haption_interface` (see
  below).
- `feedback.clutch_shared_autonomy.guidance.impedance.*`: spring stiffness,
  force and torque limits, filter, covariance scaling (`sigma_ref_*`,
  `covariance_scale_floor`).
- `feedback.clutch_shared_autonomy.guidance.vector_field.*`: tube strength
  (`max_force_n`, `max_torque_nm`), minimum width, `tube_m0`,
  `profile_exponent`, filter.
- `feedback.clutch_shared_autonomy.{guidance_enabled,input_timeout_s,guidance_timeout_s}`.
- `router.*`:
  - topics;
  - `continuous_max_force_n` (budget of all sustained forces) and
    `max_force_n` / `max_torque_nm` (hardware backstop);
  - input timeouts;
  - `deadman_hold.*`, `ownership.*`, `ownership_hold.*`;
  - `cue.*`.

`router.cue.max_force_n` must not exceed the bridge's `virtuose.cue_budget_n`
in `haption_interface`.

## How it works

**`W_sync`** (`SyncFeedbackComponent`) is a spring between the robot hand's
measured pose and the reference the QP executes: `K (x_actual - x_ref)`, for
position and orientation. The operator feels the robot lagging behind the
command.

**`W_guide`** is computed only when guidance is enabled and both the
operator's reference and the path geometry are fresh. Otherwise it is
simply left out, and the operator still feels `W_sync`. It acts on the
operator's own reference, never on the executed (blended) reference, so for
a given renderer it is the same law with and without blending.
- `impedance` (`GuidanceImpedanceFeedback`): a spring toward the look-ahead
  pose on the path. Its stiffness is scaled per axis by the path covariance,
  so it is weaker where the demonstrations varied.
- `vector_field` (`GuidanceVecFieldFeedback`): a tube around the path, as
  wide as the learned covariance. The force points back toward the path,
  never along it, and grows smoothly with the distance in tube widths up to
  `max_force_n`. `min_width_*` stops the narrow parts of the tube (start
  and goal) from becoming a stiff wall.

**Clutch.** While the clutch is held, `W_sync` stays at its last value and
`W_guide` fades out over `clutch_guidance_fade_s`. On release both blend back
to their live values over the same time.

**Frames and limits.** The components work in the robot frame. The base
class (`HapticStrategyBase`) limits the sum and rotates it into the Haption
frame once. The router then:
1. adds the joystick spring and the parking springs;
2. limits all sustained forces together to `continuous_max_force_n`;
3. applies the hardware backstop `max_force_n` / `max_torque_nm`.

Stale inputs are dropped by the timeouts. A missing robot state or executed
reference gives zero feedback.

**Parking and ownership.** With the deadman released (direct or clutch
mode), the router holds the handle where it was released with a soft spring.
While the grasp module owns the active arm (`virtuose/autonomous_motion`),
the router:
- suppresses all feedback;
- holds the handle with a stiffer spring;
- plays a light constant vibration.

The hold fades out when ownership ends.

**Cues.** `ready` plays one burst and `lost` two. A burst is a few cycles of
a Hann-windowed 50 Hz cosine, so it is felt but does not push the hand out of
position. Cues go on `virtuose/cue_force_cmd`, and the bridge adds them
after its slew limit, which would otherwise flatten them.

**Damping lives in the bridge.** A damper is passive only if it uses the
velocity measured in the same control tick. This package runs in another
process and sees the robot's velocity through ROS topics, so its damping
terms are zero. `haption_interface` damps with the device's own velocity
(`virtuose.damping_lin_ns_per_m`, `damping_ang_nms_per_rad`).

## Dependencies outside rosdep

None. Build `triago_qp_msgs` first; colcon orders it automatically.
