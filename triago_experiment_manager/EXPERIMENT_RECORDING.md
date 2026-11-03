# Simple perception, shared-autonomy, grasp and handover recording

Build and source the workspace, then start the recorder before scene
exploration. Stop it with `Ctrl-C` only after the handover is complete.

```bash
ros2 launch triago_experiment_manager experiment_record.launch.py \
  trial_id:=T001 condition:=CFI \
  include_rgbd:=true notes:="right pick then left handover"
```

For the blended trial use `condition:=CFBI` (or `CFBV` for the tube / vector-field
renderer; `CFV` is the unblended tube variant). The output defaults to
`~/triago_bags/<timestamp>_<condition>_<trial>` and a neighboring
`*_trial.yaml` records the trial labels and exact topic list.

After the real RGB-D explorer reports `FROZEN`, launch the matching task in a
separate terminal:

```bash
# Human motion with learned-trajectory haptic feedback (impedance renderer)
ros2 launch triago_teleop_arms teleop_arms_robot.launch.py \
  strategy:=haption_clutch condition:=CFI left_handover:=true \
  use_sim_time:=false

# Blended motion with the same feedback law
ros2 launch triago_teleop_arms teleop_arms_robot.launch.py \
  strategy:=haption_clutch condition:=CFBI left_handover:=true \
  use_sim_time:=false
```

Do not pass `left_handover_object_id` on the robot: the RGB-D track ID may vary
between trials, and the real profile deterministically selects the single
graspable box. Simulation retains its explicit `black_box` contract.

`include_rgbd:=false` keeps the control/perception-result bag relatively small.
Use `true` for perception validation: it adds raw RGB-D, throttled/filtered
clouds, segmented table/object clouds, and internal detector messages. Check
free disk space first. For simulation, pass
`camera_prefix:=camera_head_camera_rgbd`.

## Trial interpretation

For the requested experiment, both conditions provide trajectory haptics:

| Trial | Launch condition | Robot command | Haptic signal |
| --- | --- | --- | --- |
| Human-only motion + feedback | `CFI` / `CFV` | operator target passes through the arbitrator | synchronization + learned-trajectory guidance |
| Blended motion + feedback | `CFBI` / `CFBV` | operator and learned targets are blended | the same synchronization + learned-trajectory guidance law |

This is preferable to comparing `mode:=pure` against `mode:=shared`: the
trajectory-guidance haptics consume arbitrator outputs, so `CFI`/`CFV` keep the
arbitrator running but makes the robot motion human-only. That isolates the
effect of blending while retaining haptic feedback in both trials.

## What is recorded

The topic list lives in one place, `config/experiment_topics.yaml`. The
experiment-manager GUI records its `recording_profile` (default `full`) and this
launch file records `profile:=full_with_logs` by default (`full` plus `/rosout`),
so both produce the same bag. `lightweight` drops perception, QP and ProDMP.

Pressing **Start Trial** in the GUI starts `ros2 bag record` immediately; the
reproducibility snapshot (ROS graph, parameter dumps, git state) is captured in
the background afterwards. `ros2 bag record` only captures a topic once it has
discovered it, so the first moment of the bag can miss data: the manager emits a
`RECORDING_READY` event (in `events.jsonl` and in the bag) as soon as the
recorder has subscribed, with the delay in `latency_s`.

## Topic groups

- **Scene recognition:** canonical boxes, tracked scene, frozen snapshot,
  classifier diagnostics, exploration state, integration gate and head owner.
- **Robot/control:** TF, joints, controller commands, raw teleop targets,
  executed QP targets, measured end-effector state, CLF/CBF slacks,
  multipliers and rates.
- **Shared autonomy:** both ProDMP generalizations and targets, per-arm phase,
  authority, confidence, guidance target, policy field and stiffness scaling.
- **Haption:** pose, velocity, buttons, deadman, active arm, enable gates,
  synchronization/guidance/composed debug wrenches and final device wrench.
- **Pick/handover:** grasp phases, grasp errors, held-object pose/twist/identity,
  assistance-arm selection and left-skill activation/readiness handshake.

After recording:

```bash
ros2 bag info ~/triago_bags/<bag-directory>
ros2 bag play ~/triago_bags/<bag-directory> --clock
```
