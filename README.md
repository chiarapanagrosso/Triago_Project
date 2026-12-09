# Triago_Project

ROS 2 workspace for the TRIAGo dual-arm mobile manipulator: a QP-based whole
-body controller with CBF safety constraints, multi-device teleoperation
(Haption, joypad, keyboard, RViz), autonomous grasping, vision-based
control-barrier functions, and — the focus of ongoing work — a
shared-autonomy layer that blends the operator's teleoperation input with an
assistive spring toward trajectories learned from demonstration (ProDMP).

## Architecture at a glance

```
                     ┌───────────────────────────────────────────────┐
                     │            Teleoperation device                │
                     │   Haption / joypad / keyboard / RViz            │
                     └───────────────────┬───────────────────────────┘
                                         v
┌────────────────────────────────────────────────────────────────────┐
│ triago_teleop_arms :: target_manager                                │
│  - device strategy -> desired EE pose+twist per arm                 │
│  - grasp_module_manager: full-autonomy grasp/handover state machine  │
│  - teleop.mode = 'pure' | 'shared'                                   │
└───────────────┬───────────────────────────────┬─────────────────────┘
                │ pure                          │ shared
                │ /qp/target_state/<arm>         │ /teleop/target_state/<arm>
                │ (direct)                      v
                │                 ┌──────────────────────────────────────┐
                │                 │ prodmp_processing ::                  │
                │                 │   prodmp_reference_generator          │
                │                 │  - learned-trajectory rollout, live-  │
                │                 │    anchored, goal-generalized          │
                │                 │  - /prodmp/generalization/<arm>       │
                │                 └───────────────┬────────────────────────┘
                │                                 v
                │                 ┌──────────────────────────────────────┐
                │                 │ shared_autonomy_arbitrator            │
                │                 │  - confidence-weighted blend of the   │
                │                 │    operator's twist and an assistive  │
                │                 │    spring toward the learned path     │
                │                 └───────────────┬────────────────────────┘
                │                                 │ /qp/target_state/<arm>
                v                                 v
┌────────────────────────────────────────────────────────────────────┐
│ triago_qp_controller                                                 │
│  - whole-body QP tracking the position+twist reference               │
│  - joint-limit CBFs                                                  │
│  - triago_cbf_constructor: collision-avoidance CBFs                  │
│  - vision CBF keeping the hands in the camera's field of view        │
└────────────────────────────────────────────────────────────────────┘
```

`triago_teleop_arms` publishes on **either** the direct QP topic (`pure`
mode: the operator drives the arms alone) **or** an intermediate topic that feeds
`shared_autonomy_arbitrator` (`shared` mode). The arbitrator is the only
node allowed to publish the final QP target while `shared` mode is active.
Grasping always runs in full autonomy: both `target_manager`'s grasp module
and the arbitrator pause any blending while a grasp is in progress (see
`shared_autonomy_arbitrator`'s README).

## Package index

| Package | Role |
| --- | --- |
| [`triago_teleop_arms`](triago_teleop_arms/README.md) | Multi-device teleoperation (`target_manager`), the autonomous grasp/handover state machine (`grasp_module_manager`) and the handover task nodes. Entry point for both real-hardware and simulation teleoperation. |
| [`triago_experiment_manager`](triago_experiment_manager/README.md) | User-study GUI: Williams Latin-square allocation, one rosbag per trial attempt, QR links to the Google Forms questionnaires, ranking and participant report; plus `analyze_trial` and a GUI-free recorder launch. |
| [`prodmp_processing`](prodmp_processing/README.md) | Learns Probabilistic DMPs from recorded demonstrations (extraction, DTW/DBA alignment, covariance estimation) and rolls them out online as a live, goal-generalized reference. Owns all ProDMP math. |
| [`shared_autonomy_arbitrator`](shared_autonomy_arbitrator/README.md) | Confidence-based shared-autonomy arbitration: blends the operator's teleoperation twist with an assistive spring toward the ProDMP path, per the adaptive authority-allocation law, before the command reaches the QP. |
| `triago_qp_controller` | The whole-body QP controller (C++): tracks the pose+twist reference from either teleop or the arbitrator, subject to CBF constraints. Also hosts the `simulation`, `robot` and `send_target` launch files. See [`triago_qp_controller/README.md`](triago_qp_controller/README.md). |
| [`triago_cbf_constructor`](triago_cbf_constructor/README.md) | Builds the collision-avoidance CBF rows (self-collision and obstacles, coordinated with the grasp module) consumed by the QP controller. |
| `triago_perception` | Scene for the CBF and the grasp module: Gazebo ground truth in simulation, or an RGB-D table/object pipeline with a head explorer that freezes a close-view snapshot. |
| [`triago_perception_msgs`](triago_perception_msgs/README.md) | The perceived scene (`PerceivedScene` with its `PerceivedObject`s and `SupportSurface`s), live and frozen. |
| `haption_interface` | Bridge to the Haption Virtuose (`virtuose_server_node`): publishes the handle's pose, velocity and buttons, and renders the force command with a watchdog, slew limit, same-tick damping and force limits. |
| [`haption_force_manager`](haption_force_manager/README.md) | Haptic feedback on the Haption: the `W_sync` synchronization spring, the optional `W_guide` ProDMP guidance (`impedance` or `vector_field` renderer), and the force router that limits the final wrench and plays the grasp-module cues. |
| [`triago_qp_msgs`](triago_qp_msgs/README.md) | The QP interface: `QpTarget` (reference per arm), `QpState` (measured hand poses) and `GuidanceGeometry` (learned-path geometry for the haptic guidance). |
| [`triago_cbf_msgs`](triago_cbf_msgs/README.md) | CBF constraints (`CBFParams`), grasp phases (`GraspStateUpdate`) and the handover handshake (`HandoverSkillActivation`, `HandoverSkillReady`). |
| [`triago_shared_autonomy_msgs`](triago_shared_autonomy_msgs/README.md) | `ProDMPGeneralization`: the learned trajectory each generator asks the arbitrator to follow, on `/prodmp/generalization/<arm>`. |
| [`triago_dashboard`](triago_dashboard/README.md) | Matplotlib plotters for the QP controller: a live monitor, and recorders that save one run (live or from a replayed bag) as PDF figures, for the arms and for the head's vision CBF. |
| `IFRA_LinkAttacher` | Gazebo link-attacher service used by the grasp module to rigidly attach/detach objects during simulated grasping. Submodule: branch `triago-customizations` of the fork, changes listed in its `LOCAL_MODIFICATIONS.txt`. |
| `pal-packages` | PAL's TRIAGo robot, gripper, simulation and launch packages. Submodule from the lab's INRIA GitLab (needs an INRIA account). |
| `tsid_ros2` | PAL Robotics' TSID joint controllers that drive the arms (`*_joint_space_controller_vel`). Included as plain files, Apache 2.0. |

## Typical launch sequences

### Pure teleoperation (no shared autonomy)

```bash
# Simulation
ros2 launch triago_qp_controller simulation.launch.py
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py \
    teleop_device:=haption haption_mode:=direct

# Real hardware
ros2 launch triago_qp_controller robot.launch.py
ros2 launch triago_teleop_arms teleop_arms_robot.launch.py strategy:=haption_direct
```

### Shared autonomy (teleoperation + ProDMP-blended assistance)

```bash
ros2 launch triago_qp_controller simulation.launch.py world_name:=shield_world
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py \
    teleop_device:=joypad blending:=true feedback_mode:=none world_name:=shield_world
```

The second command starts `target_manager` in shared mode, both handover
reference generators, the single dual-arm arbitrator, and the handover
coordination nodes. A trained ProDMP model must exist for both handover arms.
Blending is device-independent; `rviz`, `keyboard`, `joypad`, and `haption`
all use the same assistance path.

| `guidance_mode` | QP receives |
| --- | --- |
| `blending_only` (default) | the confidence-blended reference |
| `haptic_only` | the operator's raw teleop reference (unblended) |
| `haptic_and_blending` | the confidence-blended reference |

### Recording and training a new ProDMP model

Learning a model needs one extra Python package that `rosdep` does not
install. Install it once, in the Python that ROS uses (inside the Docker
container if you build there):

```bash
python3 -m pip install dtaidistance
```

```bash
# 1. record demonstrations, one arm at a time, while teleoperating in pure mode
ros2 run prodmp_processing data_recorder_node --ros-args -p arm:=right -p output_dir:=/path/to/<world>/right_demos
# 2. extract the model (DBA alignment + position fit) into the package's data folder
ros2 run prodmp_processing extract_model --demos /path/to/<world>/right_demos \
    --out src/prodmp_processing/data/<world>/right/prodmp_model_right.npz
# 3. rebuild, so the new model is installed
colcon build --packages-select prodmp_processing
```

Repeat for the other arm. `prodmp_processing`'s README ("Learning a new
model") explains how to record good takes, how to check the result, and the
grasp-derived goal.

## Clock policy

All timer-driven nodes in the shared-autonomy pipeline —
`triago_qp_controller`, `target_manager`, `prodmp_reference_generator`, and
`shared_autonomy_arbitrator` — must share the same `use_sim_time` setting.
In simulation this is fixed to `true` for all four; a mismatch desynchronizes
the reference stream from the QP loop whenever Gazebo's real-time factor is
not exactly 1. `teleop_arms_sim.launch.py` forwards `true` to every node it
starts.

## Documentation

The per-package READMEs linked in the table above cover configuration,
topics, and design notes in depth; this file only covers how the packages
fit together.
