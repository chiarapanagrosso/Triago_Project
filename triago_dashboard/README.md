# triago_dashboard

Matplotlib plotters for the QP controller: a live monitor, and recorders that
collect one run (live, or replayed from a rosbag) and save the figures as
PDF files. They only subscribe; nothing they do reaches the robot.

| Executable | What it plots | When |
| --- | --- | --- |
| `live_plotter` | Arm joints, QP slack, CBF value and multipliers, Cartesian errors, 3D hand paths | Live, last 10 s |
| `static_plotter` | The same quantities in more detail, plus CLF rates, manipulability and loop frequencies (9 figures + an interactive 3D page) | One run, started by the first target |
| `static_plotter_no_target` | As `static_plotter` | One run of fixed length, started at once |
| `vision_static_plotter` | Head joints, vision CBF and head-tracking error (3 figures) | 15 s, started by the first target |

## Run it

**Replay a bag** (for example one recorded by `triago_qp_controller`'s
`send_target.launch.py record_bag:=true`):

```bash
ros2 launch triago_dashboard replay_bag_static_plotter.launch.py bag_path:=~/exchange/triago_bags/<bag> is_simulation:=true
```

| Argument | Default | Purpose |
| --- | --- | --- |
| `bag_path` | `~/exchange/triago_bags/triago_qp_data` | Bag folder to play. |
| `settling_time` | `auto` | Seconds recorded after the target's duration. `auto` uses the bag's duration from `metadata.yaml`. |
| `play_delay` | `2.0` | Seconds before `ros2 bag play --clock` starts, so the plotter is subscribed. |
| `is_simulation` | `false` | Whether the bag comes from Gazebo (see below). |

The launch starts `static_plotter` with `use_sim_time:=true`, so the bag's
clock drives the recording.

**Live, next to the controller:**

```bash
ros2 run triago_dashboard live_plotter --ros-args -p use_sim_time:=true
ros2 run triago_dashboard static_plotter --ros-args -p use_sim_time:=true -p settling_time:=5.0
ros2 run triago_dashboard static_plotter_no_target --ros-args -p recording_duration:=20.0
ros2 run triago_dashboard vision_static_plotter --ros-args -p use_sim_time:=true
```

`use_sim_time` is an ordinary ROS parameter in every plotter, `false` by
default: pass `use_sim_time:=true` in Gazebo or with a bag played with
`--clock`, and leave it out on the real robot, which publishes no `/clock`.
It sets the clock that times the live window and the recordings.

**Output.** At the end of a run the recorders write their PDFs to
`~/exchange/plot_results/<prefix>_exp_<YYYYmmdd_HHMMSS>/` and show the
figures. The prefix is `Gazebo_Results` or `Triago_Results`
(`is_simulation`) for `static_plotter`, `Vision_Head` for
`vision_static_plotter`. After the figures are closed the process does not
exit by itself; stop it with Ctrl-C.

## Nodes and interfaces

All subscriptions; none of the nodes publishes.

| Topic | Type | `live` | `static` | `vision` |
| --- | --- | :-: | :-: | :-: |
| `/qp/target_state/{left,right}` | `triago_qp_msgs/QpTarget` | ✓ | ✓ (trigger) | trigger |
| `/qp_debug/ee_real` | `triago_qp_msgs/QpState` | ✓ | ✓ | ✓ (head) |
| `/joint_states` | `sensor_msgs/JointState` | ✓ | ✓ | ✓ |
| `/arm_{left,right}_joint_space_controller_vel/joint_velocity_cmd` | `std_msgs/Float64MultiArray` | ✓ | ✓ | |
| `/arm_head_joint_space_controller_vel/joint_velocity_cmd` | `std_msgs/Float64MultiArray` | | | ✓ |
| `/qp_debug/slack_scalar` | `std_msgs/Float64MultiArray` | ✓ | ✓ | |
| `/qp_debug/lagrange_cbf_multipliers`, `/qp_debug/lagrange_joints_multipliers` | `std_msgs/Float64MultiArray` | ✓ | ✓ | joints |
| `/triago/cbf_val` | `std_msgs/Float64` | ✓ | ✓ | |
| `/qp_debug/freq_qp`, `/triago/freq_cbf` | `std_msgs/Float64` | | ✓ | |
| `/qp_debug/clf_lambdas`, `/qp_debug/clf_gamma`, `/qp_debug/manip_info` | `std_msgs/Float64MultiArray` | | ✓ | |
| `/qp/cbf_vision_constraint`, `/qp_debug/slack_vision`, `/qp_debug/lagrange_vision_multipliers`, `/qp_debug/head_tracking` | `std_msgs/Float64MultiArray` | | | ✓ |
| `/qp/head_tracking_hand/target` | `geometry_msgs/PoseStamped` | | | ✓ |

`static` covers `static_plotter` and `static_plotter_no_target`. The publishers
are `qp_controller_node` (`/qp*`), the CBF node (`/triago/*`), the joint
controllers and the joint state broadcaster.

**Parameters**

| Node | Parameter | Default | Meaning |
| --- | --- | --- | --- |
| `static_plotter` | `settling_time` | `30.0` | Seconds recorded after the target's `duration`. |
| `static_plotter` | `recording_inactivity_timeout` | `5.0` | Stop early after this many wall-clock seconds without data (a bag that ended). |
| `static_plotter_no_target` | `recording_duration` | `30.0` | Length of the recording. |
| both static, `vision_static_plotter` | `is_simulation` | `true` | Joint velocity read from `/joint_states` (`false`), or differentiated from the positions and low-pass filtered (`true`). |

## How it works

**Recording window** (`static_plotter`). The first `QpTarget` starts the
recording; it lasts the target's `duration` plus `settling_time`. A later
target with a longer `duration` extends it. The recording also stops after
`recording_inactivity_timeout` without any data, so a replay ends with the
bag. Times are relative to the first target. Until a target arrives on an
arm, its reference is taken equal to the measured pose and its errors are
zero.

`static_plotter_no_target` is the same node with the target trigger turned
off: it starts at once and records `recording_duration` seconds; targets
still update the reference.

**Orientation error** is the quaternion product `q_ref ⊗ q_real*`.

**Figures** of `static_plotter` (file names in the output folder):
`fig1_joints`, `fig2_safety_lagrange`, `fig3_task_error`,
`fig4_computation_freq`, `fig5_trajectory_3d` (+
`fig5_trajectory_3d_interactive.html`), `fig6_manip_clf`,
`fig7_tracking_errors`, `fig8_task_velocities`, `fig9_clf_gamma`. Those of
`vision_static_plotter`: `fig1_head_kinematics`, `fig2_head_optimization`,
`fig3_head_tracking_performance`.

## Dependencies outside rosdep

- The interactive 3D page uses `python3-plotly`. Without it, the page loads
  Plotly from its CDN when opened, so it needs internet access.
