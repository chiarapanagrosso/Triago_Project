# triago_teleop_arms

Teleoperation of the two TRIAGo arms. The package turns input from a Haption
Virtuose, a joypad, the keyboard or RViz into one `triago_qp_msgs/QpTarget`
per arm for the QP controller. It also runs the autonomous grasp: when the
operator presses the gripper button near an object, the grasp module takes
the arm, grasps the object (or takes it from the other hand) and gives the
arm back.

```
device ─> input strategy ─> target_manager ─┬─ pure:   /qp/target_state/<arm> ──────────────> QP controller
                              (grasp module)  └─ shared: /teleop/target_state/<arm> ─> arbitrator ─┘
```

The two launch files are also the entry point of the whole teleoperation
side. Depending on the arguments they start:
- the Haption bridge (`haption_interface`) and the force nodes
  (`haption_force_manager`);
- the ProDMP reference generators (`prodmp_processing`);
- the arbitrator (`shared_autonomy_arbitrator`);
- this package's handover nodes.

## Run it

Start the QP controller first (`triago_qp_controller`, `simulation.launch.py`
or `robot.launch.py`), then one of these.

### Simulation: `teleop_arms_sim.launch.py`

```bash
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py teleop_device:=joypad feedback_mode:=none
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py teleop_device:=joypad blending:=true feedback_mode:=none
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py \
    teleop_device:=haption haption_mode:=clutch condition:=CFBV
```

| Argument | Default | Purpose |
| --- | --- | --- |
| `teleop_device` | `haption` | `rviz`, `keyboard`, `joypad` or `haption`. |
| `haption_mode` | `clutch` | `direct`, `clutch` or `joystick` (Haption only). |
| `blending` | `false` | Start the shared-autonomy handover task and send the blended reference to the QP. Works with every device. |
| `feedback_mode` | `sync` | `none`, `sync` (synchronization force only) or `shared_guidance` (plus ProDMP guidance; also starts the handover task). `sync` and `shared_guidance` need the Haption, so every other device must pass `feedback_mode:=none`. |
| `condition` | empty | `C`, `CFI`, `CFV`, `CB`, `CFBI` or `CFBV`. Needs `teleop_device:=haption haption_mode:=clutch` and overrides `blending` and `feedback_mode`. |
| `guidance_renderer` | empty (`impedance`) | `impedance` or `vector_field`. With `condition:=` it comes from the condition name, and a contradicting value fails the launch. |
| `world_name` | `world_name` in `qp_controller_sim.yaml` | `tutorial`, `shield_world` or `rack_world`. Picks the ProDMP models (`prodmp_processing/data/<world>`), the handover object and which arm gives and which receives. |

Simulation time is always on. The configuration is `config/teleop_sim.yaml`.

### Real robot: `teleop_arms_robot.launch.py`

```bash
ros2 launch triago_teleop_arms teleop_arms_robot.launch.py \
    strategy:=haption_clutch condition:=CFI left_handover:=true
```

| Argument | Default | Purpose |
| --- | --- | --- |
| `strategy` | `rviz` | `rviz`, `keyboard`, `joypad`, `haption_direct`, `haption_clutch` or `haption_joystick`. A Haption strategy starts the Virtuose bridge unless one is already running. |
| `condition` | empty | As in simulation. Sets `mode`, `guidance_mode`, `feedback`, `clutch_guidance_enabled` and `guidance_renderer`. |
| `mode` | `pure` | `pure` or `shared`. `shared` starts the reference generators and the arbitrator. |
| `guidance_mode` | `haptic_only` | Passed to the arbitrator (see its README). |
| `feedback` | `none` | `none` or `clutch_shared_autonomy`: starts the Haption feedback node. |
| `clutch_guidance_enabled` | empty | `true`/`false` overrides `guidance_enabled` of the feedback node; empty keeps the YAML value. |
| `guidance_renderer` | empty (`vector_field`) | As in simulation. |
| `left_handover` | `false` | With `mode:=shared`, start the handover coordinator (right arm picks, left arm receives). |
| `left_handover_object_id` | empty | Object to hand over; empty follows the box the right arm holds. |
| `arbitrator_arm` | `right` | Arm assisted first. |
| `config`, `joy_config`, `virtuose_config`, `feedback_config` | package defaults | Parameter files: `teleop_robot.yaml`, `joypad.yaml`, `haption_interface`'s `virtuose_config_desktop.yaml`, `haption_force_manager`'s `haption_feedback_desktop.yaml`. |
| `use_sim_time` | `false` | |

On the robot the scene comes from RGB-D perception. Start the exploration
(`triago_perception`, `world_exploration.launch.py environment:=real`) and
wait until `/perception/world_state` reports `FROZEN` before starting
teleoperation. To record a trial, see `triago_experiment_manager`.

### The handover task, from the operator's side

1. With the giver arm active, approach the object until the grasp marker
   shows GRASP READY, then click the gripper button. The arm grasps, lifts
   and returns to the operator holding the object.
2. Move the object to a comfortable place, then switch to the receiving arm
   (double click on the Haption).
3. When `/handover/assistance_arm` names the receiving arm, its learned
   approach is assisted. At GRASP READY, click the gripper button: the
   receiver grasps, the giver opens and backs away.

The task is finished when `/handover/held_object_owner` names the receiver.

## Nodes and interfaces

| Executable | Node | Started by | Role |
| --- | --- | --- | --- |
| `target_manager` | `target_manager` | sim launch | Teleoperation and grasp module, scene from `/perception/*`, Gazebo attach/detach. |
| `real_target_manager` | `target_manager` | robot launch | Same, but a grasp is assumed to hold once the fingers have closed. |
| `held_object_tracker` | `held_object_tracker` | both (sim: with the handover task) | Publishes the pose of the object a hand holds. |
| `handover_task_coordinator` | `handover_task_coordinator` | handover task | Decides which arm may be assisted and activates the receiver's skill. |
| `pick_assistance_gate` | `pick_assistance_gate` | sim, pick-only assistance | Assists one arm's approach to a pick, then turns assistance off. |
| `grasp_error_plotter.py` | `grasp_error_plotter` | by hand | Live plot of `/grasp_module/error/<arm>`. |

### `target_manager`

| | Topic | Type | Notes |
| --- | --- | --- | --- |
| in | `/qp_debug/ee_real` | `triago_qp_msgs/QpState` | Measured hand poses. |
| in | `virtuose/*`, `joy`, keyboard, RViz markers | | Device input, depending on `strategy`. |
| in | `/perception/tracked_scene`, `/perception/world_snapshot` | `triago_perception_msgs/PerceivedScene` | Live and frozen scene: the graspable objects. |
| in | `handover/left_skill_command` | `triago_cbf_msgs/HandoverSkillActivation` | The receiver's locked grasp candidate during a handover. |
| in | `/qp/target_state/<arm>` | `triago_qp_msgs/QpTarget` | Shared mode only: the blended command, to re-anchor the operator's integration on it. |
| out | `/qp/target_state/<arm>` (pure) or `/teleop/target_state/<arm>` (shared) | `triago_qp_msgs/QpTarget` | Pose and twist target per arm. |
| out | `/teleop/active_arm` | `std_msgs/String` | Arm the operator controls (transient local). |
| out | `/grasp_module/grasp_state` | `triago_cbf_msgs/GraspStateUpdate` | Grasp phase per arm, for the CBF, the arbitrator and the handover nodes. |
| out | `/grasp_module/markers` | `visualization_msgs/MarkerArray` | Grasp candidate, GRASP READY marker. |
| out | `/grasp_module/error/<arm>`, `/grasp_module/solution/<arm>`, `/grasp_module/solution_key/<arm>` | `Float64MultiArray`, `String` | Distance to the grasp candidate and the candidate itself (layout in `grasp_solution_layout.py`). |
| out | gripper command topics (`grippers.<arm>.command_topic`) | `trajectory_msgs/JointTrajectory` | Finger open/close. |
| out | `virtuose/autonomous_motion`, `virtuose/haptic_cue` | `Bool`, `String` | Grasp-module ownership and `ready`/`lost` cues for the Haption. |
| out | `/rviz/arbitrator_<arm>` | `visualization_msgs/MarkerArray` | Pure mode only: the target marker the arbitrator draws in shared mode. |
| client | `/ATTACHLINK`, `/DETACHLINK` | `IFRA_LinkAttacher` | Simulation only. |

A Haption strategy also publishes `virtuose/active_arm`,
`virtuose/feedback_enabled` and `virtuose/joystick_mode_active` for the force
nodes.

### Handover nodes

| Node | In | Out |
| --- | --- | --- |
| `held_object_tracker` | `/grasp_module/grasp_state` | `/handover/held_object_{pose,twist,valid,id,owner}` |
| `handover_task_coordinator` | grasp state, held object, `/qp_debug/ee_real`, `/teleop/active_arm`, the perceived scene, `/handover/left_skill_ready`, `/prodmp/learned_terminal_orientation/<receiver>` | `handover/left_skill_command`, `/handover/assistance_arm` (both transient local) |
| `pick_assistance_gate` | `/grasp_module/grasp_state` | `/handover/assistance_arm` |

## Configuration

| File | Content |
| --- | --- |
| `config/teleop_sim.yaml` | `target_manager` in simulation. |
| `config/teleop_robot.yaml` | `target_manager` on the robot (calibrated gripper positions, RGB-D scene). |
| `config/joypad.yaml` | `joy_node`. |

Parameter groups of the two `teleop_*.yaml` files:
- `teleop.*`: `mode` (`pure`/`shared`, set by the launch), the active-arm
  topic and the initial arm.
- `topics.*`: QP target, teleop target and QP state topics.
- `control.*`: target rate and RViz trajectory duration.
- `safety.*`: what happens when the target runs away from the real hand:
  `disabled` or `hold`.
- `grippers.<arm>.*`: controller topic, joint and open/closed positions.
- `haption.*`: topics, `linear_scale`/`angular_scale`,
  `master_to_robot_rotation`, speed limits, `require_deadman`, buttons, and
  `haption.joystick.*` for the joystick mode.
- `joypad.*`, `keyboard.*`, `rviz.*`: the other devices.
- `grasp_module.*`:
  - the scene topics and the attach/detach services;
  - the GRASP READY thresholds (enter and stay);
  - the candidate leash;
  - the pre-grasp and lift distances;
  - the speeds and gains of each phase, and the timeouts;
  - `grasp_strategies_yaml`, which says how each shape is grasped:
    `cylinder_lateral`, `top_down_only`, `discrete_box`.
- `visualization.*`, `debug.*`.

The pre-grasp distances are used by three nodes: the grasp module, the
reference generators and the coordinator. The launch files pass the same
values to the generators and the coordinator. If you change
`grasp_module.pregrasp_distance_m` or `top_down_pregrasp_distance_m`,
change the launch values too.

## How it works

**Input strategies** (`strategies/`). Each device is a strategy that
integrates the operator's velocity into the arm's target pose. The arm is
chosen with LB/RB on the joypad, with a double click on the Haption, and so
on.
- `haption_direct` maps the handle velocity to the active arm.
- `haption_clutch` freezes the arm while the clutch button is held.
- `haption_joystick` turns the handle's displacement from a neutral pose into
  velocity, with a centering spring.

Haption motion is forwarded only while the deadman is pressed. A single
click on the gripper button asks the grasp module to close; a double click
switches arm.

**Pure and shared mode.** In pure mode `target_manager` publishes straight
to the QP. In shared mode it publishes on `/teleop/target_state/<arm>` and
the arbitrator publishes the QP command. To keep the operator's target from
drifting away from what the robot follows, each tick integrates the
operator's twist on top of the last command the arbitrator sent
(`teleop.reanchor_blended`).

**Grasp module** (`grasp_module_manager.py`, with the scene version in
`scene_grasp_module_manager.py`).

*GRASP READY.* While an arm is idle, the module looks for the closest
valid grasp pose on every object within `manifold_activation_radius_m`. The
candidate types are a cylinder's side, a box face, or top-down. When the
hand is within the thresholds, the arm is GRASP READY: the marker blinks
and the Haption gives a `ready` cue. The candidate is steadied by a short
leash, so it does not slide while the operator lines up.

*The grasp.* A gripper click at GRASP READY takes the arm from the operator
and runs:

`GRASP_ALIGN` (center on the approach axis) → `FINAL_APPROACH` →
`CLOSE` → `ATTACH` → `LIFT` → `HOLD` (arm returned to the operator)

Opening the gripper runs `DETACH` → `RELEASE_RETREAT`. A timeout in any
phase runs `ABORT_RETREAT`. Without GRASP READY the button only moves the
fingers.

*Handover.* If the object is held by the other arm, the same click starts a
handover. The object is detached from the giver, then attached to the
receiver; if that attach fails, it goes back to the giver. The giver then
backs away (`HANDOVER_DEPART`).

*CBF coordination.* Each phase is published on `/grasp_module/grasp_state`
so the CBF constructor can relax and restore the right collision pairs:
- `APPROACHING`: gripper and object, plus the two grippers during a handover;
- `ATTACHED`: the object moves with the hand;
- `RELEASED`: the object is an obstacle again;
- `HOLDING`: the lift is complete. The handover nodes use it; the CBF
  ignores it.

**Handover coordinator.** The executable is
`handover_task_coordinator_learned_orientation.py`. It builds on
`handover_task_coordinator.py` through the `_sdf_geometry` and
`_scene_runtime` subclasses. It first assists the giver. After the giver is
`HOLDING` and the operator selects the receiver, it locks the receiver's
grasp candidate. That is the lateral face compatible with the learned final
orientation. It then publishes `HandoverSkillActivation` and waits for the
arbitrator's `HandoverSkillReady`. Only then does it set
`/handover/assistance_arm` to the receiver.

**Condition mapping.** `condition_mapping.py` is the one place that turns
a condition name into `guidance_mode`, `guidance_enabled` and the renderer.
Both launch files use it. Condition `C` also hides the learned trajectory
in RViz.

## Dependencies outside rosdep

- Simulation: `IFRA_LinkAttacher` (attach/detach services), a submodule of
  this repository.
- ProDMP models for both arms of the chosen world in
  `prodmp_processing/data/<world>/`; the sim launch fails with a clear error
  if one is missing.
