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
│  - triago_cbf_constructor: collision-avoidance / joint-limit CBFs    │
│  - vision-based head-servoing CBF (triago_perception)                │
└────────────────────────────────────────────────────────────────────┘
```

`triago_teleop_arms` publishes on **either** the direct QP topic (`pure`
mode, unchanged legacy behaviour) **or** an intermediate topic that feeds
`shared_autonomy_arbitrator` (`shared` mode). The arbitrator is the only
node allowed to publish the final QP target while `shared` mode is active.
Grasping always runs in full autonomy: both `target_manager`'s grasp module
and the arbitrator pause any blending while a grasp is in progress (see
`shared_autonomy_arbitrator`'s README).

## Package index

| Package | Role |
| --- | --- |
| [`triago_teleop_arms`](triago_teleop_arms/README.md) | Multi-device teleoperation (`target_manager`), the autonomous grasp/handover state machine (`grasp_module_manager`), and the teleop workspace limiter. Entry point for both real-hardware and simulation launches. |
| [`triago_experiment_manager`](triago_experiment_manager/README.md) | Experiment recording: the full randomized participant-session GUI plus the standalone real-robot/simulation rosbag launcher and trial metadata. |
| [`prodmp_processing`](prodmp_processing/README.md) | Learns Probabilistic DMPs from recorded demonstrations (extraction, DTW/DBA alignment, covariance estimation) and rolls them out online as a live, goal-generalized reference. Owns all ProDMP math. |
| [`shared_autonomy_arbitrator`](shared_autonomy_arbitrator/README.md) | Confidence-based shared-autonomy arbitration: blends the operator's teleoperation twist with an assistive spring toward the ProDMP path, per the adaptive authority-allocation law, before the command reaches the QP. |
| `triago_qp_controller` | The whole-body QP controller (C++): tracks the pose+twist reference from either teleop or the arbitrator, subject to CBF constraints. Also hosts `send_target`/`simulation`/`robot` launch files and the latency-measurement responder. See `triago_qp_controller/README.txt`. |
| `triago_cbf_constructor` | Builds the control-barrier-function constraints (collision pairs, joint limits) consumed by the QP controller. |
| `triago_perception` | Vision pipeline and the bearing-angle head-servoing CBF that keeps a tracked target in the camera field of view. |
| `triago_perception_msgs` | Shared message/service definitions for the perception pipeline (`PerceivedObject`, `PerceivedScene`, `SupportSurface`). |
| `haption_interface` | Low-level bridge to the Haption Virtuose 6D device (`virtuose_server_node`), publishing device pose/velocity and forwarding force commands. |
| `haption_force_manager` | Haptic-feedback policy on top of `haption_interface`: a component-oriented `clutch_shared_autonomy` strategy (`W_sync` clutch-sync spring-damper + optional `W_guide` ProDMP guidance component) for the C/CFI/CFV/CB/CFBI/CFBV shared-autonomy experiment, plus a `workspace_boundaries` strategy for CBF wrench forwarding, joystick centering, and released-deadman hold — combined into one wrench. See `haption_force_manager/README.md`. |
| `triago_qp_msgs` | Shared ROS 2 message definitions for the QP interface (`QpTarget`, `QpState`, `WorkspaceBoundaryEvent`, ...). |
| `triago_cbf_msgs` | Shared message definitions for CBF/grasp-state coordination (`CBFParams`, `CBFVision`, `GraspStateUpdate`, `HandoverSkillActivation`, `HandoverSkillReady`, ...). |
| `triago_shared_autonomy_msgs` | Shared-autonomy interfaces: the unified `ProDMPGeneralization` message published on `/prodmp/generalization/<arm>` by both base- and object-relative install paths. |
| `triago_dashboard` | Offline/replay plotting tools for recorded bags (QP metrics, vision metrics, teleop workspace limiting). |
| `latency_tools` | Cross-machine latency measurement between the real robot and the Docker teleoperation container. See `latency_tools/README.md`. |
| `haption_interface`/`IFRA_LinkAttacher` | Gazebo link-attacher service used by the grasp module to rigidly attach/detach objects during simulated grasping. |
| `pal-packages`, `tsid_ros2` | Third-party / vendored dependencies. |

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
ros2 launch triago_qp_controller simulation.launch.py world_name:=tutorial
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py \
    teleop_device:=joypad blending:=true world_name:=tutorial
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

```bash
# 1. record demonstrations while teleoperating normally (pure mode)
ros2 run prodmp_processing data_recorder_node --ros-args -p arm:=right -p output_dir:=/path/to/demos
# 2. extract the model
ros2 run prodmp_processing extractor_node --ros-args -p arm:=right -p demo_dir:=/path/to/demos
# 3. validate before using it for shared autonomy
cd prodmp_processing/scripts
# check the model you are about to deploy
python3 validate_bimanual_prodmp.py --arm right \
    --model <data_dir>/right/prodmp_extracted_data_right.npz \
    --out-dir /tmp/prodmp_validation --plot --core-plots-only
```

See `prodmp_processing`'s README for the full pipeline, the two covariance
-centering modes, and the grasp-derived-goal feature.

## Clock policy

All timer-driven nodes in the shared-autonomy pipeline —
`triago_qp_controller`, `target_manager`, `prodmp_reference_generator`, and
`shared_autonomy_arbitrator` — must share the same `use_sim_time` setting.
In simulation this is fixed to `true` for all four; a mismatch desynchronizes
the reference stream from the QP loop whenever Gazebo's real-time factor is
not exactly 1. `teleop_arms_sim.launch.py` forwards `true` to every node it
starts.

## Documentation

- [`Documentation_API_EN.pdf`](Documentation_API_EN.pdf) — API reference.
- Per-package READMEs linked in the table above cover configuration,
  topics, and design notes in depth; this file only covers how the packages
  fit together.
