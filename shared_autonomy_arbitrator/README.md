# shared_autonomy_arbitrator

Confidence-based shared autonomy for the TRIAGo arms. The node sits between
teleoperation and the QP controller. It blends the operator's twist with an
assistive twist that follows a trajectory learned with ProDMP. The blend
weight `alpha` grows when the learned motion is tight at the current point
of the path (robot confidence) and when the operator moves away from it
(human confidence).

```
target_manager (triago_teleop_arms, shared mode)
        |  /teleop/target_state/<arm>        operator's pose + twist
        v
shared_autonomy_arbitrator  <-- /prodmp/generalization/<arm>   (prodmp_processing)
        |                   <-- /handover/assistance_arm, /teleop/active_arm
        |  /qp/target_state/<arm>            blended or passed-through reference
        v
triago_qp_controller
```

One process serves both arms. It is the only publisher on
`/qp/target_state/right` and `/qp/target_state/left` while teleoperation runs
in shared mode. The learned models and the trajectory maths come from
`prodmp_processing`; this package imports them and does not reimplement them.

## Run it

It is normally started by `triago_teleop_arms` together with
`target_manager` in shared mode and the ProDMP reference generators: in
simulation with `blending:=true` or a `condition:=`, on the robot with
`mode:=shared` or a `condition:=`. See that package's README.

Standalone, against a teleoperation and a reference generator that are
already running:

```bash
ros2 launch shared_autonomy_arbitrator arbitrator.launch.py \
    model_dir:=$(ros2 pkg prefix prodmp_processing)/share/prodmp_processing/data/shield_world
```

| Argument | Default | Purpose |
| --- | --- | --- |
| `params_file` | `config/arbitrator_params.yaml` | Parameter file. |
| `model_dir` | `prodmp_processing/data/tutorial` | Folder holding `<arm>/prodmp_model_<arm>.npz`. Must be the folder the reference generators load. |
| `initial_assistance_arm` | `right` | Arm that may be assisted before the task coordinator publishes on `assistance_arm_topic`: `right`, `left` or `none`. |
| `assistance_arm_topic` | `/handover/assistance_arm` | Where the task coordinator says which arm may be assisted. |
| `guidance_mode` | `blending_only` | `blending_only`, `haptic_only` or `haptic_and_blending` (see "Guidance mode"). |
| `guidance_renderer` | `impedance` | `impedance` or `vector_field`: which path sample is published for the haptic guidance. |
| `left_trajectory_frame`, `right_trajectory_frame` | `object`, `base` | Frame each arm's generalization must declare. `rack_world` swaps them. |
| `rviz_guidance_arrow` | `true` | Draw the look-ahead arrow in RViz. |
| `use_sim_time` | `true` | Must match the QP controller, `target_manager` and the reference generators. |

The arms the node serves are set by the `arms` parameter in the YAML file
(default `["right", "left"]`), not by a launch argument.

## Nodes and interfaces

### `arbitrator_node` (node name `shared_autonomy_arbitrator`)

The executable runs `visible_policy_field_arbitrator.py`, a thin subclass of
`arbitrator_node.py` that also publishes the learned terminal orientation
and clears the RViz markers of an arm that is not being assisted.

| | Topic | Type | Notes |
| --- | --- | --- | --- |
| in | `/teleop/target_state/<arm>` | `triago_qp_msgs/QpTarget` | Operator's reference from `target_manager`. |
| in | `/qp_debug/ee_real` (`ee_state_topic`) | `triago_qp_msgs/QpState` | Measured end-effector poses of both arms. |
| in | `/prodmp/generalization/<arm>` | `triago_shared_autonomy_msgs/ProDMPGeneralization` | Start, goal, duration and trajectory frame from the reference generator (transient local). |
| in | `/handover/assistance_arm` | `std_msgs/String` | Which arm the task phase allows to assist (`handover_task_coordinator`). |
| in | `/teleop/active_arm` | `std_msgs/String` | Which arm the operator is controlling. |
| in | `/grasp_module/grasp_state` | `triago_cbf_msgs/GraspStateUpdate` | Pauses blending for an arm during an autonomous grasp. |
| in | `/handover/held_object_{pose,twist,valid,id,owner}` | `PoseStamped`, `TwistStamped`, `Bool`, `String`, `String` | Held object, for the object-frame arm. |
| out | `/qp/target_state/<arm>` | `triago_qp_msgs/QpTarget` | Reference sent to the QP. |
| out | `/arbitrator/guidance_geometry/<arm>` | `triago_qp_msgs/GuidanceGeometry` | Path sample, tangents and covariances for `haption_force_manager`. |
| out | `/handover/left_skill_ready` | `triago_cbf_msgs/HandoverSkillReady` | Object-frame path is installed (transient local). |
| out | `/prodmp/reanchor/<arm>` | `geometry_msgs/PoseStamped` | Pose the path was re-anchored on; the reference generator redraws its plan from it. |
| out | `/prodmp/learned_terminal_orientation/<arm>` | `geometry_msgs/QuaternionStamped` | Final hand orientation of the learned model; the handover coordinator uses it to choose the grasp candidate. |
| out | `/arbitrator/<arm>/{alpha_lin,alpha_ang,j_star}` | `std_msgs/Float64` | Blend weights and path index per arm. |
| out | `/arbitrator/<arm>/reference_debug` | `std_msgs/Float64MultiArray` | Blended reference, operator-only reference and velocities; layout in `reference_debug_layout.py`. |
| out | `/arbitrator/{alpha,C_R,C_H,C_Rs,C_Hs}_{lin,ang}`, `/arbitrator/j_star`, `/arbitrator/confidence_debug_{lin,ang}` | `Float64`, `Float64MultiArray` | The same values for whichever arm is blending this tick. Recorded in the experiment bags and read by the plotter. |
| out | `/rviz/arbitrator_<arm>` | `visualization_msgs/MarkerArray` | Gripper at the reference, coloured by `alpha` (green = operator, red = robot), and a cyan arrow to the look-ahead target. |

`q_lin` and `q_ang` can be changed while the node runs
(`ros2 param set /shared_autonomy_arbitrator q_lin <value>`, must be > 0).

### `live_plotter_arbitration`

```bash
ros2 run shared_autonomy_arbitrator live_plotter_arbitration --ros-args \
    -p arm:=left -p channel:=ang -p window_s:=60.0
```

Shows one arm and one channel live: `alpha`, its robot and human terms,
`C_R`, `C_H` with the Mahalanobis distance, and the reference against the
learned mean (±2σ) and against the operator's command integrated alone.
Parameters: `arm` (`auto` follows the blending arm), `channel` (`lin` or
`ang`), `window_s`, `alpha_max`.

## Configuration

Everything is in `config/arbitrator_params.yaml`, shared by both arms:

- **Topics and frames:** the input topics above, `arms`, and the expected
  trajectory frame of each arm.
- **Model:** `model_dir`, `model_filename`, and `dt`, the sampling period of
  the trajectory tables built from the model.
- **Operator input:** `human_velocity_deadband` and `human_input_timeout_s`
  decide when the operator counts as idle.
- **Confidence law:** `q_lin`/`q_ang` (scale of the human confidence),
  `T_f` (averaging window of the Mahalanobis distance, in ticks),
  `c_r_sigmoid_gain_*`, `auto_calibrate_cr_bounds` with the manual
  `C_R_*_min/max`, `cr_calibration_percentile`, `sigma_floor_m`/`_rad` and
  `alpha_max`.
- **Assistance:** `path_following.*` (linear path follower),
  `spring_gain_ang` (angular spring), `lookahead_steps`/`lookahead_distance_m`,
  `nearest_search_window`, `settle_motion_tol_m`, `orientation_weight`,
  `phase_forward_only` and the `terminal_target_*` latch.
- **Haptic geometry:** `guidance_renderer`, `guidance_point_max_speed_*`
  and `policy_field.*`.
- **Held object:** timeouts, jump limits, speed limits and the feedforward
  bounds (`object_*`, `max_object_*`, `max_trackable_object_*`).

`lookahead_steps`, `nearest_search_window`, both `tangent_half_window`s and
`settle_motion_tol_m` are counted in trajectory samples, so they must be
scaled inversely if `dt` changes. The node logs their values in seconds at
startup and warns when one looks wrong.

## How it works

**Which arm is blended.** Every tick (`rate_hz`) the node publishes a
reference for every arm. It blends arm X only when the task coordinator
(`assistance_arm`) and the operator (`active_arm`) both select X, a grasp
is not running on X, and X has a path. In every other case it republishes
the operator's target unchanged (pass-through). When blending starts again
after a pass-through, the reference restarts from the measured hand. The
first time, the path itself is rebuilt to start at the hand (same goal) and
the new start is sent on `/prodmp/reanchor/<arm>`.

**The blend.** For the blended arm, with `x_ref` the reference sent to the
QP:

1. Find the nearest point `j*` of the learned mean path to `x_ref`, in a
   window around the previous index, position only by default.
2. Assistive twist. Linear: a path follower paced by the operator's own
   speed (`path_following_assist.py`), so it never moves faster than the
   operator and stops when the operator stops. Angular: a spring toward the
   orientation of a look-ahead point. Near the goal the target latches on
   the last sample of the path.
3. Blend weight, separately for the linear and angular channel:
   ```
   C_R   = -log(trace Σ[j*])          robot confidence: narrow tube -> high
   C_H   = exp(-M_Da / q)             human confidence: on the path -> high
   alpha = min(0.5 * sigmoid(C_Rs) + 0.5 * (1 - C_H), alpha_max)
   ```
   `C_Rs` is `C_R` scaled around its median along the path, and `M_Da` is
   the Mahalanobis distance of `x_ref` from the path, averaged over `T_f`
   ticks. Both terms use the covariance with its eigenvalues floored at
   `sigma_floor_*`.
4. `v_blend = (1 - alpha) * v_operator + alpha * v_assist` and
   `x_ref += v_blend * dt`. The QP receives `x_ref` and `v_blend`.

**Two trajectory frames.** The picking arm uses a path in `base_footprint`,
rebuilt on every new generalization. The receiving arm in a handover uses a
path in the frame of the held object: it is generalized once per handover,
stored relative to the object, and evaluated against the live object pose
every tick, so a moving object never triggers a new generalization. The
object's velocity is added to the assistance as a bounded feedforward. When
this path is installed the node publishes `HandoverSkillReady`, and the
coordinator only then hands assistance to that arm. A stale or invalid
object pose stops the blending, a fast-moving object scales `alpha` down,
and a jump or a change of object discards the path until the next handover.

**Guidance mode.** `blending_only` and `haptic_and_blending` send the
blended reference to the QP. `haptic_only` sends the operator's own
reference, while the path geometry is still published for the haptic
feedback.

**Haptic geometry.** For the blended arm, every tick, the node publishes the
local path geometry in `base_footprint` (`path_geometry.py`). With the
`impedance` renderer the sample is the look-ahead point. With
`vector_field` it is the point at `j*`, with the tangent. The force laws
themselves are in `haption_force_manager`. The published sample is
speed-limited, so a jump of `j*` where the path folds back becomes a short
ramp.

## Dependencies outside rosdep

- `python3-scipy` (the node) and `python3-matplotlib` (the plotter) are
  imported but not declared in `package.xml`.
- A trained model for every served arm in
  `prodmp_processing/data/<world>/<arm>/`.
