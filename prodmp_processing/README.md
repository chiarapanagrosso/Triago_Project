# prodmp_processing

Probabilistic Dynamic Movement Primitives (ProDMP) for the shared-autonomy
stack. Offline, it learns a mean motion and its covariance from recorded
end-effector demonstrations. Online, a reference generator adapts that
learned motion to the robot's current hand pose and a perceived goal, and
tells `shared_autonomy_arbitrator` which trajectory to assist toward.

> **Requirement for learning a model: `dtaidistance`**
>
> The time alignment (DTW Barycenter Averaging) uses `dtaidistance`. It is
> not a rosdep/apt package, so it is not declared in `package.xml` and
> `rosdep install` does not install it. Only the offline tools need it
> (`extract_model` and `validation_plotter`, which cannot even start without
> it); running the simulation or the robot with the installed models does not.
> Install it once in the Python that ROS uses (inside the Docker container if
> you build there), and check that its fast C version is available, which the
> alignment calls:
>
> ```bash
> python3 -m pip install dtaidistance
> python3 -c "from dtaidistance import dtw; print(dtw.try_import_c())"   # must print True
> ```

## Run it

### Learning a new model

The installed models are `data/<world>/<arm>/prodmp_model_<arm>.npz` for
`shield_world`, `rack_world` and `tutorial`; the real robot uses the
`tutorial` ones. To replace one, or to add a world, record demonstrations and
extract a model for **each arm** of that world: the simulation launch refuses
to start the assistance when a model it needs is missing (in `rack_world`,
without the receiver's model it assists the pick alone).

**1. Record demonstrations**, one arm at a time. Start the stack in **pure
teleoperation** (no `blending`, guidance or `condition:=`), so the recording is
the operator's own motion and not the assisted one, then the recorder:

```bash
ros2 launch triago_qp_controller simulation.launch.py world_name:=<world>
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py \
    teleop_device:=joypad feedback_mode:=none world_name:=<world>
ros2 run prodmp_processing data_recorder_node --ros-args -p arm:=right -p output_dir:=/path/to/<world>/right_demos
```

Each run records one take (`demo_<arm>_<timestamp>.csv`): it starts on the
first `QpTarget` for that arm and stops when the grasp module accepts the
grasp (the operator triggers it at GRASP READY), so the autonomous grasp is
not recorded. Restart only the recorder for the next take; the rest of the
stack can keep running. `~/start_recording` and `~/stop_recording`
(`std_srvs/Trigger`) start and stop a take by hand. `data_recorder.launch.py`
starts the same node with the arguments `arm` (`left`), `output_dir`
(`/tmp/prodmp_demos`), `state_topic` and `auto_stop_duration` (`0.0` = off).

- Use one folder per world and arm: `extract_model` loads **every** `.csv` in
  the folder. Delete failed or accidental takes before extracting.
- Start every take from the same home pose and perform the task the way it
  should be assisted. For the receiving arm of a handover, record the approach
  to the object while the other arm holds it.
- The installed models were learned from 7 to 10 takes per arm. The spread
  between takes becomes the learned band, so a handful of consistent takes is
  better than many different ones.

**2. Extract the model** straight into the package's data folder, with exactly
this file name (the launches look for `<arm>/prodmp_model_<arm>.npz`):

```bash
ros2 run prodmp_processing extract_model --demos /path/to/<world>/right_demos \
    --out src/prodmp_processing/data/<world>/right/prodmp_model_right.npz
```

`--ridge` and `--shrinkage` change the regularization of the fit and of the
covariance; the defaults are the values the installed models use. Then
rebuild the package (`colcon build --packages-select prodmp_processing`):
only `data/<world>/<arm>/prodmp_model_<arm>.npz` files are installed, and only
those are tracked by git: the recordings and the validation figures stay on
disk (`data/.gitignore`). A new world also needs
its object and arm roles in `triago_teleop_arms`' simulation launch
(`HANDOVER_OBJECT_ID_BY_WORLD`, `HANDOVER_ROLES_BY_WORLD`).

**3. Check it** (figures into `--out`):

```bash
ros2 run prodmp_processing validation_plotter --stage 5 --demos /path/to/<world>/right_demos --out /tmp/prodmp_checks
```

| Stage | Checks |
| --- | --- |
| 1, 2 | The maths on synthetic weights (no demonstrations needed). |
| 3 | The cleaning of the recordings. |
| 4 | The DBA time alignment. |
| 5 | The fit, the learned band and its leave-one-out coverage. |
| 6 | The model file round trip and the generalization of the mean. |
| 8 | The generalization of the whole band. |

### The online generator

The generator is normally started by `triago_teleop_arms`
(`teleop_arms_sim.launch.py` whenever assistance is on: `blending:=true`,
guidance or any `condition:=`, with the world's model folder;
`teleop_arms_robot.launch.py` with `mode:=shared`, with `tutorial`). Standalone:

```bash
ros2 launch prodmp_processing prodmp_reference.launch.py arm:=right model_dir:=<share>/data/shield_world
```

| Argument | Default | Purpose |
| --- | --- | --- |
| `arm` | `right` | Arm of the pick (giver) generator. |
| `model_dir` | `<share>/data/tutorial` | Folder with `<arm>/prodmp_model_<arm>.npz` for both generators. The arbitrator must load the same folder. |
| `both_arms` | `false` | Also start the handover-receiver generator. |
| `receiver_arm` | `left` | Arm of the receiver (`rack_world` passes `right`). Must differ from `arm`. |
| `left_grasp_goal_source` | `held_object` | Goal source of the receiver (see "How it works"). |
| `pick_goal_enabled` | `true` | Take the pick goal from the perceived object; `false` keeps the model's demonstrated goal. |
| `pick_selection_mode`, `pick_object_id` | `object_id`, `black_box` | Which perceived object to pick: by ID, or `single_box` (the only box; used on the real robot, where track IDs change). |
| `cylinder_grasp` | `top_down` | `top_down` or `lateral` pre-grasp for a cylinder. |
| `pregrasp_distance_m`, `top_down_pregrasp_distance_m`, `pregrasp_height_offset_m` | `0.10`, `0.07`, `0.0` | Pre-grasp standoffs; must equal the grasp module's (see "Configuration"). |
| `publish_rviz` | `true` | Draw the learned trajectory in RViz. |
| `use_sim_time` | `true` | Must match the QP controller, `target_manager` and the arbitrator. |

To see the plan in an RViz that is already running, add a MarkerArray
display on `/rviz/prodmp_reference_<arm>`; `triago_qp_controller`'s RViz
config already has it.

## Nodes and interfaces

**`prodmp_reference_generator`** (one per arm)

| | Topic | Type | Notes |
| --- | --- | --- | --- |
| in | `/qp_debug/ee_real` | `triago_qp_msgs/QpState` | Live hand pose: the start of the motion. |
| in | `/prodmp/reanchor/<arm>` | `geometry_msgs/PoseStamped` | From the arbitrator: re-base the path on the hand when assistance starts. |
| in | `/perception/world_snapshot` | `triago_perception_msgs/PerceivedScene` | Pick goal (`scene_box` source). |
| in | `handover/left_skill_command` | `triago_cbf_msgs/HandoverSkillActivation` | Receiver only: arms or resets the handover skill. |
| in | `/handover/held_object_pose`, `/handover/held_object_valid` | `PoseStamped`, `std_msgs/Bool` | Receiver only: the object held by the giver. |
| in | `/teleop/active_arm` | `std_msgs/String` | Markers are shown only for the active arm. |
| out | `/prodmp/generalization/<arm>` | `triago_shared_autonomy_msgs/ProDMPGeneralization` | Transient-local; read by the arbitrator. |
| out | `/rviz/prodmp_reference_<arm>` | `visualization_msgs/MarkerArray` | Planned path, uncertainty tube, start and goal. |

**`data_recorder`**: reads `/qp_debug/ee_real`, `/qp/target_state/<arm>`
(start) and `/grasp_module/grasp_state` (stop); with
`stop_on_gripper_button_fallback:=true` it stops on the Haption gripper button
(`virtuose/buttons`) instead.

## Configuration

- **`config/prodmp_params.yaml`**: the defaults of every generator instance.
  The node reads the file itself (it is not passed as a `--params-file`), and
  the launch file overrides the per-instance values: arm, model folder, goal
  source, pre-grasp distances and pick selection. It holds the model file
  name, the plan's sampling period, the generalization metadata and the
  `grasp_goal.*` settings.
- **Pre-grasp distances** are owned by `triago_teleop_arms`'s teleop config
  (`grasp_module.pregrasp_distance_m`, `top_down_pregrasp_distance_m`,
  `pregrasp_height_offset_m`), because the grasp module executes the grasp
  from that pose. The teleop launches pass them to this package's launch
  file; change them there, not in `prodmp_params.yaml`.
- **The model file** is self-describing: besides the mean and covariance it
  stores every setting needed to rebuild the same basis
  (`learning/model_io.py`), so changing a default in the code never changes
  what a saved model means.

## How it works

**Sources.** The maths follows three papers; anything they do not specify
is marked `[Addition]` in the docstrings.

| Part | Source |
| --- | --- |
| DMP transformation and phase systems | Ijspeert et al., *Neural Computation* 25(2), 2013 |
| Closed-form solution, boundary conditions, trajectory distribution | Li et al., "ProDMPs", *IEEE RA-L* 2023, Eqs. 1–17 |
| Rotation-based global spatial scaling | Cai and Liu, *IFAC-PapersOnLine* 56(2), 2023, §2.2, Eqs. 4–7 |

**Offline pipeline** (`extract_model`, modules in `learning/`):
1. load the takes, resample them uniformly, smooth the positions and trim
   the still start and end;
2. express orientation as rotation vectors from the mean mid-path
   orientation, as three more degrees of freedom of the same model
   (position and orientation share one clock and one joint covariance);
3. align the takes in time with DTW Barycenter Averaging, so the learned
   spread describes differences in shape, not in pace; the barycenter is
   smoothed once, after the loop has converged;
4. fit the ProDMP closed form to each take's positions by ridge least
   squares, with no differentiation of the recording;
5. the mean weights are those of the DBA mean path; the covariance is the
   spread of each take's weights around them.

**Online.** The generator waits for the hand pose, resolves the goal,
rotates and scales the learned shape onto the new start-to-goal direction
(Cai and Liu, Eqs. 5–6) and publishes only that specification (start, goal,
goal orientation, duration, frame, anchor). The arbitrator loads the same
model file and rebuilds the mean path and covariance itself
(`online/tables.py`), so both follow the same trajectory.

**Goal sources** (`grasp_goal.source`):
- `scene_box` (pick): waits for a converged `/perception/world_snapshot`,
  selects the object and computes a pre-grasp from its pose and dimensions
  with the grasp module's solvers. Only the goal *position* is taken; the
  model keeps its demonstrated goal orientation.
- `held_object` (handover receiver): waits for a `HandoverSkillActivation`,
  then generalizes once against the held object's pose at that moment, with
  the goal orientation of the handover candidate. The arbitrator keeps that
  trajectory in the object frame, so the object moving does not trigger a
  new generalization.

**Code layout.**

| Path | Content |
| --- | --- |
| `core/` | ProDMP maths: phase and basis, closed form, boundary conditions, trajectory distribution, spatial scaling, generalization. |
| `learning/` | The offline pipeline and the model file. |
| `online/` | Shared with the arbitrator: reference tables, demonstrated start and goal, quaternion helpers. |
| `tools/` | `extract_model`, `validation_plotter`. |
| `prodmp_reference_generator*.py` | The generator, as a chain of subclasses: `prodmp_reference_generator` (model, anchoring, generalization, plan markers) → `_with_arbitrator_phase` (the two goal sources) → `_runtime_visualization` (object-relative markers follow the live object) → `_active_visibility` (markers only for the active arm; the executable runs this one). |
| `data_recorder_node.py` | The demonstration recorder. |
| `data/<world>/<arm>/` | The installed models: `shield_world`, `rack_world`, `tutorial` (also used on the real robot). |

All ProDMP maths lives in `core/`, `learning/` and `online/`; the generator
and the arbitrator import it rather than reimplementing it.

## Dependencies outside rosdep

- **`dtaidistance`** (`python3 -m pip install dtaidistance`), needed only to
  learn a model; see the box at the top.
- **`triago_teleop_arms`** must be built in the same workspace: the generator
  imports its grasp solvers (`grasp_module_manager`, `handover_grasp_band`).
  It is not declared in `package.xml`, because `triago_teleop_arms` already
  depends on this package and colcon rejects a dependency cycle.
