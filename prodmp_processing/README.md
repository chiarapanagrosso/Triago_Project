# prodmp_processing

Probabilistic Dynamic Movement Primitives (ProDMP) for the TRIAGo
shared-autonomy stack. Offline, the package learns a mean motion and a joint
covariance from recorded end-effector demonstrations. Online, it generalizes
that distribution to the robot's current pose and a perceived goal, which
`shared_autonomy_arbitrator` uses to assist the operator.

> **Requirement: `pip install dtaidistance`**
>
> The time alignment (DTW Barycenter Averaging) uses `dtaidistance`. It is
> not a rosdep/apt package, so it is not declared in `package.xml`. Without
> it, `extract_model`, `validation_plotter` and the tests of this package
> cannot even import.

## Pipeline

```
1. RECORD     data_recorder_node   -> demo_<arm>_<timestamp>.csv (one take per file)
2. EXTRACT    extract_model        -> data/<world>/<arm>/prodmp_model_<arm>.npz
3. GENERALIZE prodmp_reference_generator
                 -> /prodmp/generalization/<arm>  (latched; read by shared_autonomy_arbitrator)
                 -> /rviz/prodmp_reference_<arm>  (MarkerArray: planned path, tube, arrows)
```

Steps 1 and 2 run once per demonstrated skill, offline. Step 3 runs every
time the shared-autonomy pipeline is launched. The generator publishes only
the generalization *specification* (start, goal, orientation goal, duration,
trajectory frame, anchor); the arbitrator loads the same model file and
rebuilds the mean path and per-sample covariance itself
(`online/tables.py`), so both always follow the same trajectory.

## Sources and design decisions

The mathematics follows three sources:

| Part of the model | Source |
|---|---|
| DMP transformation and phase systems | Ijspeert et al., *Neural Computation* 25(2), 2013 |
| Closed-form solution, boundary conditions, trajectory distribution | Li et al., "ProDMPs", *IEEE RA-L* 2023 (arXiv:2210.01531), Eqs. 1–17 |
| Rotation-based global spatial scaling | Cai and Liu, *IFAC-PapersOnLine* 56(2), 2023, §2.2, Eqs. 4–7 |

Anything the implementation needs that these sources do not specify is
marked as an **addition** in the docstrings.

- Orientation is represented as rotation vectors relative to a reference
  orientation, as three more degrees of freedom of the same model, clock and
  covariance. The covariance is joint across all six degrees of freedom.
- Cai and Liu Eq. (7) is implemented exactly as written, including `R = -I`
  at θ = π.
- **Time alignment: DTW Barycenter Averaging** (`learning/alignment.py`).
  Every demonstration is warped onto an averaged shape, so the learned spread
  describes differences in shape, not in pace. One Savitzky–Golay pass smooths
  the barycenter once, after convergence (never inside the loop).
- **Weight fitting on position** (`learning/fit_position.py`): the ProDMP
  closed form is fitted directly to the recorded positions by ridge least
  squares, with no differentiation of the recording.
- **The mean is the fit of the mean path** [addition]: the mean weight
  vector is the weights of the DBA mean path itself, and the covariance is the
  spread of each demonstration's own weights around it, divided by N
  (`learning/distribution.py`).
- Both choices were compared against plain duration normalisation and a
  classical forcing-term fit before being kept.

## Layout

| Path | Content |
|---|---|
| `prodmp_processing/core/` | ProDMP maths: phase and basis, closed-form position, trajectory distribution, spatial scaling, generalization of the full distribution. |
| `prodmp_processing/learning/` | Offline pipeline: loading, cleaning, orientation, DBA alignment, mean path, position fit, distribution, model file. |
| `prodmp_processing/online/` | Runtime helpers shared with the arbitrator: reference tables, demonstrated start/goal, quaternion helpers. |
| `prodmp_processing/tools/` | `extract_model` and `validation_plotter`. |
| `prodmp_processing/data_recorder_node.py` | The demonstration recorder. |
| `prodmp_processing/prodmp_reference_generator*.py` | The online generator (see below). |
| `data/<world>/<arm>/prodmp_model_<arm>.npz` | The installed models: `shield_world`, `rack_world` and `tutorial` (also used by the real robot). |

The model file is self-describing: besides the mean and covariance it
stores every setting needed to rebuild the same basis (`learning/model_io.py`),
so a later change to a default elsewhere never changes what a saved model
means.

## Running it

### 1. Record demonstrations (one arm at a time)

```bash
ros2 run prodmp_processing data_recorder_node --ros-args \
    -p arm:=right -p output_dir:=/path/to/right_demos
```

Recording starts on the first `QpTarget` published for the selected arm
(typically while teleoperating) and stops automatically when the grasp
module accepts a GRASP READY action, or manually via the
`~/start_recording` / `~/stop_recording` services. Restart the node for the
next take. Recordings stay local; only the extracted models are committed.

### 2. Extract the model

```bash
ros2 run prodmp_processing extract_model --demos /path/to/right_demos \
    --out <this package>/data/<world>/right/prodmp_model_right.npz
```

Defaults: 25 basis functions, `alpha = 25`, `alpha_x = 3`, ridge `1e-8`,
covariance shrinkage `1e-6`, mean path on 400 points.

### 3. Check it

```bash
ros2 run prodmp_processing validation_plotter --stage 5 \
    --demos /path/to/right_demos --out /tmp/prodmp_checks
```

Stages 1–2 check the maths on synthetic weights; 3 the cleaning; 4 the DBA
alignment; 5 the fit, the learned band and its leave-one-out coverage; 6 the
model file round trip and the generalization of the mean; 8 the
generalization of the whole band. Stages 5–8 build their mean path on 200
points, where the barycenter smoothing can distort the first few percent of
the path; the extracted models use 400.

### 4. Launch the online generator

Normally started for you by `triago_teleop_arms`'s
`teleop_arms_sim.launch.py` (with `model_dir` set to the world's folder) or
`teleop_arms_robot.launch.py` (the `tutorial` folder), with `mode:=shared`,
alongside `target_manager` and `shared_autonomy_arbitrator`. Standalone:

```bash
ros2 launch prodmp_processing prodmp_reference.launch.py arm:=right \
    model_dir:=<this package's share>/data/shield_world
```

| Argument | Default | Purpose |
| --- | --- | --- |
| `arm` | `right` | Arm of the primary (pick) generator. |
| `model_dir` | `data/tutorial` | Folder holding `<arm>/prodmp_model_<arm>.npz` for both generators. The arbitrator must load the same folder. |
| `both_arms` | `false` | Also start the handover-receiver generator. |
| `receiver_arm` | `left` | Arm of that receiver (rack_world passes `right`). |
| `left_grasp_goal_source` | `held_object` | Goal source of the receiver. |
| `pick_goal_enabled` | `true` | Resolve the pick goal from the perceived object. |
| `cylinder_grasp` | `top_down` | `top_down` or `lateral` pre-grasp for a cylinder. |
| `pick_selection_mode`, `pick_object_id` | `object_id`, `black_box` | Which perceived object to pick. |
| `pregrasp_distance_m`, `top_down_pregrasp_distance_m`, `pregrasp_height_offset_m` | `0.10`, `0.07`, `0.0` | Pre-grasp standoffs; see "One source of truth" below. |
| `publish_rviz` | `true` | Draw the learned trajectory in RViz. |
| `use_sim_time` | `true` | Must match the QP controller, `target_manager` and the arbitrator. |

## The online generator

The `prodmp_reference_generator` executable runs
`prodmp_reference_generator_active_visibility.py`, which builds on a chain of
subclasses:

- `prodmp_reference_generator.py` (`ProDMPReferenceGenerator`): loads the
  model, anchors to the live end-effector pose, applies Cai and Liu's spatial
  generalization (Eqs. 5–6), publishes the generalization and draws the plan.
- `prodmp_reference_generator_with_arbitrator_phase.py`: the two goal
  sources. `scene_box` resolves a pick pre-grasp from the canonical perceived
  scene; `held_object` (the handover receiver) waits for an explicit
  `HandoverSkillActivation` and generalizes once, in the held object's frame.
- `prodmp_reference_generator_runtime_visualization.py` and
  `..._active_visibility.py`: RViz additions. The markers follow the active
  arm, and the object-relative ones are re-projected onto the live object.

A pick goal takes only its **position** from the grasp solver; the model
keeps its own demonstrated goal orientation (the top-down solver copies the
current wrist yaw, which is not the one the demonstrations ended with). The
receiver's goal orientation comes from the handover candidate when
`grasp_goal.use_orientation` is true.

### Perception-derived goal

With `grasp_goal.enabled: true`, the generator waits for a converged
canonical `PerceivedScene` on `/perception/world_snapshot`, selects the
target object and computes a pre-grasp from its detected pose and full
dimensions. The real launch uses `pick_selection_mode:=single_box`, because
RGB-D `object_<id>` track IDs can change between trials; the simulation
launch selects the world's handover object by ID (`black_box` in tutorial,
`blue_cylinder` in shield_world, `red_cylinder` in rack_world). Neither
mode depends on SDF geometry or `/model_states`.

`DiscreteBoxGraspSolver.solve()` returns 8 lateral candidates (4 faces × 2
Z-signs) followed by 4 top-down candidates; `grasp_goal.top_down_candidate_index`
selects among the top-down ones only.

### One source of truth for the pre-grasp distances

They are configured in `triago_teleop_arms`'s teleop config
(`grasp_module.pregrasp_distance_m`, `grasp_module.top_down_pregrasp_distance_m`),
because the grasp module uses them to execute the grasp. The teleop launches
forward them to this package's launch file, which overrides the
`grasp_goal.*` parameters: edit them at the teleop config level, not in
`prodmp_params.yaml`.

## Configuration (`config/prodmp_params.yaml`)

The `prodmp_reference_generator` section is the baseline of every generator
instance; the node reads it itself, and the launch file overrides per
instance. It holds the model file name, the plan's sampling period `dt`, the
generalization metadata and the `grasp_goal.*` defaults.

## Tests

```bash
python3 -m pytest -q src/prodmp_processing/test
```

The maths tests compare the closed form against numerical integration of
the DMP, the fit against known weights, and the trajectory distribution
against Monte Carlo sampling.

## Design boundary

- All ProDMP maths lives in `core/`, `learning/` and `online/`; the
  generator and `shared_autonomy_arbitrator` import it rather than
  reimplementing any part of it.
- Grasp-*execution* parameters (pre-grasp distances, approach/lift durations,
  timeouts) belong to `triago_teleop_arms`'s grasp module; this package only
  reads the pre-grasp distance it needs for goal selection.
- Models are only ever extracted from recorded demonstrations.
