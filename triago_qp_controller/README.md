# triago_qp_controller

The whole-body velocity controller of TRIAGo. At every control tick it solves
one quadratic program (QP) that chooses the joint velocities of the three
7-joint arms (left, right, and the head arm that carries the camera). The
solution moves each hand toward its target and keeps the head camera on the
operated hand, while never violating the collision, joint-limit and
joint-velocity constraints.

The package also holds the bring-up launch files for the simulation and the
real robot, the Gazebo worlds and models, and the RViz layouts.

```
target_manager / shared_autonomy_arbitrator ──/qp/target_state/<arm>──┐
triago_cbf_constructor ─────────────────────────/triago/cbf_results────┤
triago_perception (head exploration) ─/qp/head_tracking/target─────────┤
                                                                       ▼
                                                            qp_controller_node
                                                                       │
        /arm_{left,right,head}_joint_space_controller_vel/joint_velocity_cmd
                                                                       ▼
                                          TSID joint-velocity controllers (tsid_ros2)
```

`/qp_debug/ee_real` (the measured pose and twist of both hands and of the
camera) is what the teleoperation, haptics, ProDMP and arbitrator nodes read
as the robot's current end-effector state.

## Run it

### Simulation

```bash
ros2 launch triago_qp_controller simulation.launch.py world_name:=shield_world
```

Then start the teleoperation stack in a second terminal
(`triago_teleop_arms`, `teleop_arms_sim.launch.py`).

The launch runs in this order:

1. Gazebo with TRIAGo (PAL's `triago_gazebo`), which tucks the arms with
   PAL's `tuck_arm`.
2. When `tuck_arm` exits: the three arms are switched from PAL's trajectory
   controllers to the TSID joint-velocity controllers; RViz, the camera
   overlay and the base stabilizer start.
3. When the controller switch is done: the CBF constructor
   (`triago_cbf_constructor`, executable `test1_cbf`), the ground-truth
   obstacle publisher (`triago_perception`), and, 2 s later, the QP node.

| Argument | Default | Purpose |
| --- | --- | --- |
| `world_name` | `world_name` in `config/qp_controller_sim.yaml` | `tutorial`, `shield_world` or `rack_world`. `teleop_arms_sim.launch.py` reads the same YAML field, so the two launches agree without passing it twice. |
| `use_vision` | `false` | Enable the camera field-of-view constraint and publish the camera optical frame. |
| `multi_view_rviz` | `true` | Open the left-arm and right-arm RViz views next to the rear teleoperation view. |
| `start_base_stabilizer` | `true` | Hold the simulated mobile base at its operating pose (see below). |
| `start_groundtruth_obstacles` | `true` | Publish the world's tables and platforms on `/perception/bounding_boxes` from the SDF, as a stand-in for perception. Only one node may publish that topic. |
| `randomize_handover_objects` | `false` | Shuffle the graspable objects on the table at startup. |
| `handover_random_seed` | `-1` | Seed for that shuffle; negative means a new seed every run. |

### Real robot

```bash
ros2 launch triago_qp_controller robot.launch.py
```

It starts the RealSense head camera (when `use_vision` is true), the static
frames for the grasping points and the camera, and RViz. It loads the TSID
controllers if they are not loaded yet, switches the arms to them, and then
starts the CBF constructor and the QP node with `config/qp_controller_real.yaml`.

| Argument | Default | Purpose |
| --- | --- | --- |
| `use_vision` | `true` | Start the camera and enable the field-of-view constraint. |
| `camera_name` | `camera_name_prefix` in `config/qp_controller_real.yaml` | RealSense camera name; also builds the camera frame and topic names. |
| `multi_view_rviz` | `true` | As in simulation. |

### Send a test target

```bash
ros2 launch triago_qp_controller send_target.launch.py use_sim_time:=true \
    right_pos:="[0.6, -0.5, 1.0]" right_rpy:="[3.14, 0.0, 0.0]" \
    left_pos:="[0.6, 0.5, 1.0]" left_rpy:="[3.14, 0.0, 0.0]" \
    duration:=5.0 v_max:=0.15 w_max:=0.3
```

`send_target` reads the current hand poses from `/qp_debug/ee_real` and
streams a minimum-jerk (quintic) trajectory to `/qp/target_state/<arm>`,
with orientation interpolated by slerp. The duration is stretched when
needed so that the linear and angular speeds stay under `v_max` and `w_max`.
Any argument left at `auto` is taken from `config/send_target.yaml`. With
`record_bag:=true bag_output:=<dir>` it also records the topics listed in
that file; `triago_dashboard`'s `replay_bag_static_plotter.launch.py` plots
such a bag.

Use `use_sim_time:=true` in simulation.

## Nodes and interfaces

### `qp_controller_node` (C++)

| Direction | Topic | Type | Content |
| --- | --- | --- | --- |
| in | `/robot_description` | `std_msgs/String` | URDF; the node waits for it and builds its Pinocchio model from it. |
| in | `/joint_states` | `sensor_msgs/JointState` | Measured joint positions and velocities. |
| in | `/qp/target_state/left`, `/qp/target_state/right` | `triago_qp_msgs/QpTarget` | Target pose and feed-forward twist of each hand. |
| in | `/triago/cbf_results` | `triago_cbf_msgs/CBFParams` | Collision constraints `H u ≤ d` from `triago_cbf_constructor`. |
| in | `/teleop/active_arm` | `std_msgs/String` | `left`/`right`: which hand the camera follows. |
| in | `/perception/head_control_owner` | `std_msgs/String` | `EXPLORING` while `triago_perception` owns the head. |
| in | `/qp/head_tracking/target` | `geometry_msgs/PoseStamped` | Camera pose requested during exploration (frame `head_tracking_world_frame`). |
| in | camera info of `camera_name_prefix` | `sensor_msgs/CameraInfo` | Intrinsics for the field-of-view constraint. |
| out | `/arm_{left,right,head}_joint_space_controller_vel/joint_velocity_cmd` | `std_msgs/Float64MultiArray` | Joint velocity command of each arm. |
| out | `/triago/qp/selected_joint_velocity` | `sensor_msgs/JointState` | The joint velocity the QP used as the current state; the CBF constructor reads it. |
| out | `/qp_debug/ee_real` | `triago_qp_msgs/QpState` | Measured pose and twist of both hands and the camera, at a steady 100 Hz wall-clock rate. |
| out | `/qp/head_tracking_hand/target` | `geometry_msgs/PoseStamped` | The camera pose computed while following the hand. |
| out | `/qp/cbf_vision_constraint` | `std_msgs/Float64MultiArray` | Field-of-view barrier values (only with `use_vision`). |
| out | `/qp_debug/*` | `std_msgs/Float64MultiArray`, `Float64` | Solver internals: CLF slacks (`slack_scalar`), CLF gains (`clf_lambdas`, `clf_gamma`), Lagrange multipliers (`lagrange_cbf_multipliers`, `lagrange_joints_multipliers`, `lagrange_vision_multipliers`), `slack_vision`, `manip_info`, `head_tracking`, `freq_qp`. |

### Helper nodes (Python, in `scripts/`)

| Executable | Started by | What it does |
| --- | --- | --- |
| `robot_model_filter.py` | both launches | Republishes the URDF without the head and camera visuals (and without the torso in a second instance) on `/robot_description_no_head*`, so the RViz arm views are not blocked. |
| `visualizer_node.py` | both launches | Draws the projected hand positions on the camera image, `/triago/vision_debug_image`. |
| `base_stabilizer_node.py` | simulation | Holds the Gazebo mobile base at a world pose with a proportional controller on `/cmd_vel`. The pose per world is in `BASE_TARGET_POSE_BY_WORLD` in `simulation.launch.py`; gains are in `config/base_sim.yaml`. |
| `randomize_handover_objects.py` | simulation, optional | Places the graspable objects at random, non-overlapping poses on the table through Gazebo's entity-state services. |
| `base_drift_evaluator.py` | by hand | Live plot of how far the simulated base drifts from its target pose. |
| `qp_cost_share_plotter.py` | `qp_cost_share_plotter.launch.py` | Live plot of each cost term's share of the QP objective, estimated from the debug topics. |

## Configuration

| File | Content |
| --- | --- |
| `config/qp_controller_sim.yaml`, `config/qp_controller_real.yaml` | Parameters of `qp_controller_node` for each setup: robot frames (gripper links, grasp-point offset, camera mount and optical frame), the joint names of each arm, the CLF shape (`clf_gamma_type`, `clf_k_gamma_*`, `eps_err`), head tracking (`head_tracking_*`, `hand_tracking_distance_m`, `hand_tracking_world_up`), the field-of-view constraint (`use_vision`, `vision_alpha`, `vision_max_rate`) and the safety gate (`cbf_safety_gate`, `cbf_violation_tol`). The simulation file also holds the default `world_name`. |
| `config/base_sim.yaml` | Gains and speed limits of the base stabilizer. |
| `config/send_target.yaml` | Default `send_target` targets and the topics recorded with `record_bag:=true`. |
| `worlds/`, `models/` | Gazebo worlds (`tutorial`, `shield_world`, `rack_world`) and the extra models they use. |
| `rviz/` | The four RViz layouts; window positions are saved inside each file. |

The cost weights and the joint-limit barrier gain are constants in
`QPControllerNode::initCasadiSolver()` and `controlLoop()`
(`src/qp_controller.cpp`), not parameters.

## How it works

**Unknowns.** The joint velocities `u` of the head, left and right arm, plus
one non-negative slack per soft constraint.

**Cost.** A weighted sum of: joint velocity, distance from a posture
reference, change from the previous command (damping), and a quadratic price
on every slack. The posture reference is the null-space gradient of each
arm's manipulability, scaled by a gain that is currently zero.

**Hand tracking (soft).** Four control Lyapunov function (CLF) rows: position
and orientation of each hand. With `e` the pose error (each component
saturated by `tanh` at `eps_err`) and `V = ½‖e‖²`, each row asks
`V̇ + γ(V) ≤ δ`, where `V̇` uses the hand Jacobian and the target's
feed-forward twist. `γ(V)` is linear (`clf_gamma_type: constant`) or
saturating, `k1·atan(k2·V)` (`atan`).

**Safety (hard).** The collision rows `H u ≤ d` from `triago_cbf_constructor`
(up to 80 rows); a joint-limit barrier on every joint; and
joint velocity bounds from the URDF.

**Camera (soft).** Two mutually exclusive behaviours steer the head arm:

- When `triago_perception` is exploring and its target is fresh (within
  `head_tracking_lease_seconds`), two CLF rows move the camera to the
  requested pose.
- Otherwise the camera follows the operated hand: it is placed on the line
  to that hand at `hand_tracking_distance_m`, image upright along
  `hand_tracking_world_up`. With `use_vision`, a field-of-view barrier
  (bearing angles inside a superellipse) also keeps that hand in the image.

**Solver and safety stop.** The QP is built once with CasADi on top of the
Pinocchio model and solved with OSQP, warm-started from the previous
solution. If the solver fails, returns NaN, or (with `cbf_safety_gate`)
returns a command that violates a collision row by more than
`cbf_violation_tol`, the node publishes zero velocity instead.

**Timing.** The loop runs at `control_rate_hz` on the node's clock (Gazebo
time in simulation). A tick that has no new `/joint_states` sample since the
last solve is skipped, so a slow simulation does not re-solve the same
problem. The end-effector state is cached by the loop and published by its
own wall-clock timer.

**Frames.** The node adds two frames to the Pinocchio model: the grasping
point of each gripper (`grasp_translation`, `grasp_rpy` on the gripper base
link) and the camera optical frame (`optical_translation`, `optical_rpy`).
`robot.launch.py` publishes the same frames as static TFs;
`simulation.launch.py` publishes the optical frame when `use_vision` is true.

## Dependencies outside rosdep

- **Pinocchio built with CasADi support** (`pinocchio/autodiff/casadi.hpp`)
  and **CasADi with the OSQP plugin**.
- **`tsid_ros2`** (in this repository): the joint-velocity controllers that
  execute the command.
- **`pal-packages`** (submodule, INRIA GitLab): `triago_gazebo`,
  `triago_controller_configuration` (TSID controller configuration and
  `tsid_default_controllers.launch.py`) and `realsense_camera_cfg`.

`test/diagnostic/` holds an opt-in diagnostic build of the controller,
compiled only with `-DBUILD_QP_DIAGNOSTIC_TOOLS=ON`; see its own README.
