# Aligned QP/CBF diagnostic toolchain

> **Archived, pre-consolidation.** `simulation_diagnostic.launch.py` and the
> other `../launch/simulation_qp_cbf_*.launch.py` wrappers referenced below
> call `simulation.launch.py`'s `generate_launch_description()` with
> executable-selection keyword arguments that no longer exist now that
> production has a single velocity source (see `test/diagnostic/README.md`).
> The `ros2 launch` invocations below are not runnable as-is; kept for
> historical reference on how the multi-source alignment was validated.

See `QP_CBF_MATHEMATICAL_FORMULATION.md` for the source-audited equations of
the diagnostic QP and the active collision-CBF constructor.

The standard build excludes diagnostic controllers, and the standard
simulation/robot launches always start the production executables. Diagnostic
targets exist only behind CMake options and are selected only by the separate
`simulation_diagnostic.launch.py` harness. Standard launches expose neither a
controller-start gate nor an executable selector.

Build the opt-in targets from the workspace root:

```bash
colcon build \
  --packages-select triago_cbf_constructor triago_qp_controller \
  --cmake-args \
    -DBUILD_QP_DIAGNOSTIC_TOOLS=ON \
    -DBUILD_CBF_DIAGNOSTIC_TOOLS=ON
source install/setup.bash
```

The diagnostic launch has one experimental velocity-source setting. The QP
selects that source and publishes the exact resulting 21-joint vector before
each solve. `solveHyperplane()` consumes that shared vector through its
diagnostic-only `qp_selected` provider; it does not independently select or
reconstruct velocity. The reports plot the numerical CBF-minus-QP difference,
source sequence and age so this alignment is verified in every run.

Run one source per freshly restarted simulation:

```bash
ros2 launch triago_qp_controller simulation_diagnostic.launch.py \
  diagnostic_velocity_source:=joint_state \
  diagnostic_run_label:=aligned_joint_state
```

Repeat from the same initial condition with `position_derivative` and then
`qp_command`:

```bash
ros2 launch triago_qp_controller simulation_diagnostic.launch.py \
  diagnostic_velocity_source:=position_derivative \
  diagnostic_run_label:=aligned_position_derivative

ros2 launch triago_qp_controller simulation_diagnostic.launch.py \
  diagnostic_velocity_source:=qp_command \
  diagnostic_run_label:=aligned_qp_command
```

The diagnostic process does not open or update any live window. During the run
it only records and flushes raw data. Stop with Ctrl-C to generate the static
reports. Files `01`-`05` are global triage summaries. Arm-specific diagnosis
must use the separated reports:

- `06_head_state_and_commands.png`;
- `07_left_state_and_commands.png`;
- `08_right_state_and_commands.png`;
- `09_left_constraints.png`;
- `10_right_constraints.png`;
- `11_left_cbf_geometry.png`;
- `12_right_cbf_geometry.png`;
- `13_cross_arm_cbf_geometry.png`;
- `14_head_cbf_geometry.png`;
- `15_left_task_space.png`;
- `16_right_task_space.png`;
- `17_cost_by_head_left_right.png`;
- `18_qp_cbf_pipeline_alignment.png`;
- `19_zero_command_causal_test.png`.

Report `18` separates two requirements that should not be conflated:

1. **Value equality:** the CBF-consumed velocity minus the QP-selected velocity
   must be numerically zero for every joint.
2. **Causal alignment:** the sequence and age curves show which earlier shared
   sample constructed the collision rows consumed by a QP solve. The CBF is a
   separate node, so a nonzero constraint age is expected; it is measured
   explicitly rather than mistaken for a velocity-value mismatch.

Runs are stored under
`~/qp_cbf_diagnostics/<timestamp>_<label>_<source>/`; use
`diagnostic_output_root:=/absolute/path` to override this.
For very long runs, `max_plot_samples_per_topic` limits only the uniformly
sampled points used to draw the static figures (default 20,000 per topic); it
does not reduce or alter the lossless JSONL recording.
Pair-specific figures display at most eight pairs: the closest pairs in the CBF
geometry reports and the largest-multiplier pairs in the QP constraint reports.
This prevents unreadable legends; every pair remains in the raw JSONL files.

Every message is saved losslessly to a topic-named `.jsonl` file.
`manifest.json` records counts, topic/schema metadata, collision-pair identity
changes, plotter settings, and the complete effective ROS parameter sets read
back from both nodes. Raw files retain
every joint, constraint value, slack, signed multiplier, collision-pair
gradient component, normal, and nearest point.

## CLF-versus-sampled-CBF causal isolation

Two non-cumulative modes are restricted to `qp_controller_diagnostic_node`:

- `collision_no_clf` is the primary controlled ablation. It preserves the
  stage-5 velocity, damping and posture costs, velocity bounds, joint-limit
  constraints and collision CBF rows, but makes only the four arm CLFs
  vacuous. This keeps the non-CLF QP objective unchanged.
- `collision_only` is the stricter minimal confirmation. It additionally
  removes the posture term, leaving velocity minimization, previous-command
  damping, velocity bounds, joint limits and collision CBFs.

Use the static-margin hyperplane method and alpha `0.25`, which reproduced the
limit cycle quickly without the velocity-dependent braking margin. Build once:

```bash
cd /home/user/exchange/ros2_ws_sim
colcon build \
  --packages-select triago_cbf_constructor triago_qp_controller \
  --cmake-args \
    -DBUILD_QP_DIAGNOSTIC_TOOLS=ON \
    -DBUILD_CBF_DIAGNOSTIC_TOOLS=ON
source install/setup.bash

export TRIAGO_CBF_DIAGNOSTIC_METHOD=hyperplane_static
```

First record the CLF-enabled control run from a fresh simulation:

```bash
export TRIAGO_QP_DIAGNOSTIC_STAGE=collision_cbf
ros2 launch triago_qp_controller simulation_diagnostic.launch.py \
  diagnostic_velocity_source:=joint_state \
  diagnostic_cbf_alpha:=0.25 \
  diagnostic_run_label:=causal_clf_enabled_alpha_025 \
  diagnostic_output_root:=/home/user/exchange/qp_cbf_diagnostics
```

Let it run for 45 seconds after QP startup, stop with Ctrl-C, and wait for the
static reports. Restart the complete simulation, then run the single-variable
CLF ablation for the same duration:

```bash
export TRIAGO_QP_DIAGNOSTIC_STAGE=collision_no_clf
ros2 launch triago_qp_controller simulation_diagnostic.launch.py \
  diagnostic_velocity_source:=joint_state \
  diagnostic_cbf_alpha:=0.25 \
  diagnostic_run_label:=causal_clf_disabled_alpha_025 \
  diagnostic_output_root:=/home/user/exchange/qp_cbf_diagnostics
```

The startup motion from approximately 15 mm to the 30 mm margin is expected;
the test concerns whether the cycle-to-cycle amplitudes in `q`, `h`, `d` and
`u` grow or decay after that recovery.

- CLF-enabled oscillates and CLF-disabled settles: the arm CLF/CBF conflict is
  necessary for the unstable loop.
- Both oscillate: the sampled collision-CBF/QP/TSID loop is sufficient; CLFs
  may change its amplitude but are not its cause.
- Neither oscillates: the control run failed to reproduce the condition, so no
  causal conclusion is valid.

In `manifest.json`, verify `diagnostic_qp_stage=8:collision_no_clf` and
`active_parts={velocity:true,damping:true,posture:true,arm_clf:false,`
`joint_limits:true,collision_cbf:true,vision_and_head:false}`. The four plotted
arm CLF errors, rates, slacks and multipliers supplied to the QP must be zero.

If `collision_no_clf` still oscillates, run the stricter minimal confirmation
after another full restart:

```bash
export TRIAGO_QP_DIAGNOSTIC_STAGE=collision_only
ros2 launch triago_qp_controller simulation_diagnostic.launch.py \
  diagnostic_velocity_source:=joint_state \
  diagnostic_cbf_alpha:=0.25 \
  diagnostic_run_label:=causal_collision_only_alpha_025 \
  diagnostic_output_root:=/home/user/exchange/qp_cbf_diagnostics
```

## Zero-command downstream-persistence test

This is the decisive follow-up after `collision_only` has reproduced the
oscillation. The diagnostic QP has two phases:

1. for 25 seconds after its first successful solve, it computes and applies the
   normal minimal collision-CBF command;
2. afterward, it keeps solving but applies exact zero vectors to all three TSID
   command topics until shutdown.

The computed solution and actually applied command are recorded separately.
The solver's damping reference is the previously applied command, so the
counterfactual QP calculation remains consistent with the input received by
TSID. This override is permitted only with `collision_only`; any other stage
fails at startup.

Build the updated diagnostics and run from a freshly restarted, static
simulation:

```bash
cd /home/user/exchange/ros2_ws_sim
colcon build \
  --packages-select triago_cbf_constructor triago_qp_controller \
  --cmake-args \
    -DBUILD_QP_DIAGNOSTIC_TOOLS=ON \
    -DBUILD_CBF_DIAGNOSTIC_TOOLS=ON
source install/setup.bash

export TRIAGO_CBF_DIAGNOSTIC_METHOD=hyperplane_static
export TRIAGO_QP_DIAGNOSTIC_STAGE=collision_only

ros2 launch triago_qp_controller simulation_diagnostic.launch.py \
  diagnostic_velocity_source:=joint_state \
  diagnostic_cbf_alpha:=0.25 \
  diagnostic_zero_command_after_seconds:=25.0 \
  diagnostic_run_label:=causal_zero_after_25s_alpha_025 \
  diagnostic_output_root:=/home/user/exchange/qp_cbf_diagnostics
```

Do not send targets or move obstacles. Let the run continue for at least 30
seconds after the terminal prints `ZERO-COMMAND CAUSAL GATE ENGAGED` (at least
55 seconds after QP startup in total), then stop with Ctrl-C and wait for static
rendering.

Use `19_zero_command_causal_test.png`; its red vertical line marks the first
cycle on which TSID received exact zeros.

- Position alternation persists well to the right of the red line while the
  applied-command norm is exactly zero: the downstream TSID/simulation loop is
  self-sustaining after excitation.
- Position alternation decays after the red line: the small residual alternating
  collision-QP command is required to sustain it.

The computed CBF residual should remain non-positive. The applied residual can
become positive after the override because the test intentionally suspends the
CBF correction; this is why the test is restricted to the static diagnostic
scene near the 30 mm margin.

## Controlled CBF-alpha sweep

The diagnostic launch alone exposes `diagnostic_cbf_alpha`; the standard
simulation keeps the production value `0.5`. To isolate the effect of the
class-K gain, use the static-margin hyperplane CBF, the collision QP stage, and
the same velocity source for every run:

```bash
export TRIAGO_QP_DIAGNOSTIC_STAGE=collision_cbf
export TRIAGO_CBF_DIAGNOSTIC_METHOD=hyperplane_static
```

Restart the simulation from the same initial condition for each value and stop
it with Ctrl-C so the plotter renders the figures. Because the recovery time is
approximately proportional to $1/\alpha$, use at least 45 seconds after QP
startup for `0.5` and `0.25`, 70 seconds for `0.1`, and 140 seconds for `0.05`.

```bash
ros2 launch triago_qp_controller simulation_diagnostic.launch.py \
  diagnostic_velocity_source:=joint_state \
  diagnostic_cbf_alpha:=0.5 \
  diagnostic_run_label:=alpha_050_hyperplane_static

ros2 launch triago_qp_controller simulation_diagnostic.launch.py \
  diagnostic_velocity_source:=joint_state \
  diagnostic_cbf_alpha:=0.25 \
  diagnostic_run_label:=alpha_025_hyperplane_static

ros2 launch triago_qp_controller simulation_diagnostic.launch.py \
  diagnostic_velocity_source:=joint_state \
  diagnostic_cbf_alpha:=0.1 \
  diagnostic_run_label:=alpha_010_hyperplane_static

ros2 launch triago_qp_controller simulation_diagnostic.launch.py \
  diagnostic_velocity_source:=joint_state \
  diagnostic_cbf_alpha:=0.05 \
  diagnostic_run_label:=alpha_005_hyperplane_static
```

Do not compare runs made consecutively in one unrestarted simulation: the
second run would start from the displaced state left by the first. The plotter
reads back `cbf_alpha` from `cbf_constructor_node`, so each `manifest.json`
contains the effective value rather than only the requested launch value.

For each run compare the steady-state 50 Hz amplitude of the same collision
pair in `h`, `d`, QP command `u`, and joint position `q`, together with minimum
distance and recovery time. Since

$$
d=\alpha(h-m),
$$

the diagnosis predicts that reducing $\alpha$ scales down the alternating
bound and command. If the 50 Hz command shrinks approximately with $\alpha$
while the minimum distance remains acceptable, $\alpha$ is an amplification
tuning knob. If the oscillation frequency and joint-position amplitude remain
nearly unchanged, the dominant cause lies in the sampled QP/TSID loop rather
than the scalar class-K gain. A smaller $\alpha$ also requests slower recovery
when the state is inside the safety margin, so minimum distance and recovery
time must be evaluated alongside smoothness.

## How to interpret a collision constraint

For collision pair (i), `solveHyperplane()` computes signed distance (h_i),
distance gradient (\nabla h_i), and the shared QP-selected state velocity
(v_s):

$$
\dot h_i = \nabla h_i^T v_s,
\qquad
v_{\mathrm{approach},i}=\max(0,-\dot h_i).
$$

It then constructs

$$
m_{\mathrm{dyn},i}=m_{\mathrm{safety}}+k_{\mathrm{brake}}
v_{\mathrm{approach},i},
\qquad
d_i=\alpha(h_i-m_{\mathrm{dyn},i}),
$$

and sends the hard QP inequality

$$
H_i u \le d_i,
\qquad H_i=-\nabla h_i^T.
$$

The plotted collision residual is

$$
r_i=H_i u^\star-d_i.
$$

- (r_i<0): the optimized command is feasible with spare room.
- (r_i\approx0) and (|\lambda_i|>0): the row is binding and is changing the
  QP optimum.
- (r_i\approx0) but (|\lambda_i|\approx0): the row is geometrically close
  but is not materially determining the solution.
- (r_i>0): numerical constraint violation; this should never persist for a
  hard safety row.

For oscillation diagnosis, inspect the same pair ID across reports `09`/`10`
and `11`/`12`. A repeating sequence

$$
\dot h_i \rightarrow v_{\mathrm{approach},i}
\rightarrow m_{\mathrm{dyn},i}\rightarrow d_i
\rightarrow (r_i,\lambda_i)\rightarrow u^\star
$$

shows whether the reversal begins in geometry/velocity (`h`, `h_dot`, dynamic
margin), in active-set switching (`r` and multiplier), or in another objective
term. If `CBF consumed velocity - QP selected velocity` is zero while `h_dot`
still alternates, velocity-provider mismatch has been excluded.

### Left/right constraint reports (`09` and `10`)

Each report has nine panels and contains only that arm:

1. Position CLF terms (V,\dot V,\gamma(V)).
2. Position CLF slack, residual and multiplier.
3. Rotation CLF terms (V,\dot V,\gamma(V)).
4. Rotation CLF slack, residual and multiplier.
5. Per-joint distance to the nearest position limit.
6. Per-joint joint-limit residual; feasibility is `<= 0`.
7. Per-joint joint-limit multiplier.
8. Per-pair collision sides (H_i u^\star) and (d_i); the solid line must
   remain below the corresponding dashed line.
9. Per-pair collision residual and multiplier.

For each arm CLF, the exact soft inequality is

$$
r_{\mathrm{CLF}}=\dot V+\gamma(V)-\delta\le0.
$$

The slack (\delta\) is the amount by which target convergence is sacrificed.
A growing CLF slack with collision (r_i\approx0) and nonzero collision
multiplier is the expected signature that safety is correctly overriding target
tracking. Alternation of the collision pair's residual/multiplier followed by
alternation of (u^\star) is the active-set switching signature being tested.

### Pair-specific CBF geometry reports (`11`-`14`)

These reports show the construction before it reaches the QP:

1. actual distance (h_i) and dynamic margin (m_{\mathrm{dyn},i});
2. signed distance rate (\dot h_i=\nabla h_i^Tv_s);
3. rectified approach speed (\max(0,-\dot h_i));
4. resulting QP bound (d_i=\alpha(h_i-m_{\mathrm{dyn},i}));
5. full gradient norm, which exposes degenerate or abrupt geometry changes;
6. arm-specific gradient norm and the row-inclusion flag.

The likely mechanisms can therefore be separated:

- `h` or gradient jumps while velocity is smooth: nearest-feature/geometric
  switching;
- smooth `h` but sign-alternating `h_dot`: velocity or Jacobian projection;
- alternating approach speed at the zero rectifier: predictive-margin branch
  switching;
- stable CBF terms but alternating residual/multiplier: QP active-set or
  competing-objective switching;
- stable QP solution but alternating measured motion: downstream plant/TSID
  response.

The production-relevant behavior established during the investigation was
ported to `qp_controller.cpp`: one QP attempt per complete `/joint_states`
sample, explicit joint-velocity provider selection with the causal filtered
position derivative, and the robust vision-CBF velocity-uncertainty margin.

Every numeric message starts with `cycle` and controller ROS `time`, allowing
all topics to be joined exactly without relying on bag receipt timestamps.
Constraint residuals use the QP convention `residual <= 0` for feasibility.
The position-derived velocity is causal and uses two cascaded, timestamp-aware
low-pass poles; its cutoff is configured by `joint_velocity_filter_cutoff_hz`.

## Topic layouts

- `/qp_diagnostic/state`:
  `[cycle,time,n,q[n],qdot[n],computed_u[n],previous_applied_u[n],`
  `computed_minus_previous_applied[n]]`
- `/qp_diagnostic/velocity_sources`:
  `[cycle,time,n,source_code,message_valid,estimate_valid,dt,mismatch_rms,`
  `qdot_message[n],qdot_estimate[n],qdot_selected[n]]`. Source codes are 0
  (uninitialized), 1 (`JointState.velocity`), 2 (stamped-position derivative),
  3 (position-derivative fallback after an invalid message velocity), and 4
  (previous QP command).
- `/qp_diagnostic/ee_twist`:
  `[cycle,time,measured_left[6],measured_right[6],qp_predicted_left[6],`
  `qp_predicted_right[6]]`, with each twist ordered linear then angular.
- `/qp_diagnostic/vision_velocity`:
  `[cycle,time,source_code,selected_uncertainty,disturbance_left,`
  `disturbance_right,robust_margin_left,robust_margin_right,b_left,b_right]`.
- `/qp_diagnostic/joint_limits`:
  `[cycle,time,n,(lower_margin,upper_margin,h,h_dot,residual,signed_lambda)[n]]`
- `/qp_diagnostic/clf`:
  `[cycle,time,4,(V,V_dot,gamma,slack,residual,signed_lambda)[4]]`, ordered as
  left position, left rotation, right position, right rotation.
- `/qp_diagnostic/collision_cbf`:
  `[cycle,time,m,(H[n],H_u,d,residual,signed_lambda)[m]]`; only active incoming rows
  are included, not padded rows.
- `/qp_diagnostic/solver`:
  `[cycle,time,dt,solve_ms,iterations,status_code,joint_source_age,
  joint_receipt_age,left_target_source_age,left_target_receipt_age,
  right_target_source_age,right_target_receipt_age,cbf_source_age,
  cbf_receipt_age,joint_message_sequence,joint_source_time]`.
- `/qp_diagnostic/solver_status`: textual OSQP/CasADi status tagged with `cycle`.
- `/qp_diagnostic/metadata`: transient-local joint ordering and schemas.
- `/qp_diagnostic/decision`:
  `[cycle,time,nx,x[n+8]]`, where `x` contains the commanded velocities and all
  four arm, two vision, and two head slacks.
- `/qp_diagnostic/cost`:
  `[cycle,time,solver_objective,reconstructed_total,velocity,posture,
  arm_pos_slack,arm_rot_slack,vision_slack,damping,head_pos_slack,
  head_rot_slack]`. Terms use the exact optimum, references, and weights from
  the corresponding QP cycle.
- `/qp_diagnostic/command_gate`:
  `[cycle,time,enabled,active,elapsed,zero_after,n,computed_u[n],applied_u[n],`
  `computed_minus_applied[n],computed_max_cbf_residual,`
  `applied_max_cbf_residual]`. This is the authoritative record of what the QP
  computed versus what TSID actually received during the causal gate test.
- `/qp_diagnostic/aux_constraints`: both vision-CBF and head-CLF values,
  slacks, residuals, activations, and signed multipliers.
- `/qp_diagnostic/references`: the null/posture velocity reference, saturated
  arm errors, desired arm twists, head error, and head-tracking activation.
- `/qp_diagnostic/selected_velocity_for_cbf`: joint-state sequence, source
  timestamp, underlying source code, joint count, and the exact selected vector
  published before the corresponding QP solve.
- `/qp_diagnostic/cost_by_group`: velocity, posture, and damping costs split
  into head/left/right contributions plus every individual task-slack cost.

The diagnostic CBF executable runs the active `solveHyperplane()` method only:

- `/cbf_diagnostic/summary`:
  `[cycle,time,dt,n,candidates,valid,min_distance,min_db,source_code,
  source_valid]`.
- `/cbf_diagnostic/velocity`:
  `[cycle,time,n,estimator_dt,joint_state_valid,position_derivative_valid,
  qp_command_fresh,qp_selected_fresh,qp_selected_source_code,qp_selected_age,
  qp_selected_sequence,qp_selected_source_time,q_local[n],selected[n],
  joint_state[n],position_derivative[n],qp_command[n],qp_selected[n]]`.
- `/cbf_diagnostic/pairs`: one block per candidate pair with stable ID,
  inclusion flag, distance, source-dependent `h_dot`, approach speed, dynamic
  margin, gradient norm, right-hand side, complete published constraint row,
  normal, and both nearest points.
- `/cbf_diagnostic/pair_identities`: pair IDs mapped to geometry names,
  republished whenever row identities or ordering change.
- `/cbf_diagnostic/constraint_ids`: stable pair IDs in exactly the same order
  as the published `Hb/db` rows, allowing QP residuals and multipliers to be
  assigned unambiguously to left, right, head, or cross-arm geometry.
- `/cbf_diagnostic/metadata`: schemas, controlled-joint ordering, active method,
  timing, and safety/velocity parameters.

`status_code` is `1` for solved, `2` for solved-inaccurate, and `-1` for
failure. A message age of `-1` means that source has not yet supplied a stamped
message. CasADi's OSQP plugin may report `iterations=-1` when its version does
not expose the native OSQP iteration counter; the field is still recorded so a
plugin version that provides it is handled without a schema change.

## Direct QP-to-velocity sanity test (no TSID)

`simulation_qp_cbf_direct_velocity.launch.py` removes the complete TSID path
from the experiment. After `tuck_arm` finishes, it activates one standard
`forward_command_controller` on each arm's ros2_control velocity interfaces.
The diagnostic QP command topics are remapped directly to those controllers.

The test also starts `qp_direct_joint_state_broadcaster` at 100 Hz with local
topics enabled. Only the diagnostic QP and CBF subscribe to its
`/qp_direct_joint_state_broadcaster/joint_states` output, so the normal 50 Hz
`/joint_states` contract remains unchanged. The shared diagnostic velocity
source defaults to `qp_command`: both nodes therefore use the previous QP
solution, which is the command held by the direct velocity controllers during
the current sample interval.

Build the opt-in diagnostic executable and install the new launch/config files:

```bash
colcon build --packages-select triago_qp_controller \
  --cmake-args -DBUILD_QP_DIAGNOSTIC_TOOLS=ON
source install/setup.bash
```

Launch the isolated experiment:

```bash
ros2 launch triago_qp_controller \
  simulation_qp_cbf_direct_velocity.launch.py \
  multi_view_rviz:=false \
  diagnostic_run_label:=qp_cbf_direct_velocity_100hz
```

While it is running, verify the intended controller and sample-rate contract:

```bash
ros2 control list_controllers
ros2 topic hz /qp_direct_joint_state_broadcaster/joint_states
```

The three `arm_*_qp_direct_velocity_controller` controllers and the dedicated
broadcaster must be `active`; TSID controller names must be absent. The measured
state rate should be approximately 100 Hz.

Record all topics in another terminal:

```bash
ros2 bag record -a -o case_qp_cbf_direct_velocity_100hz
```

Stop the bag first, then stop the launch. On launch shutdown the diagnostic
plotter renders the static figures into the timestamped
`direct_velocity_no_tsid`/requested-label results directory.

## Open-loop QP-command replay

This simulation-only test separates the QP feedback from the TSID/actuator
response. The replay defaults are the mean collision-binding and collision-free
commands from the final 500 cycles of `case6_qp_command_velocity`. Constant mode
publishes their midpoint. Alternating mode switches between them on every 100 Hz
publication, reproducing the measured 50 Hz command component.

The standard simulation launch cannot be used for this replay because it now
always starts the production QP controller. Running the replay requires a
purpose-built, QP-free isolated launch harness so there is exactly one publisher
on each TSID command topic.

In another terminal, record the plant and replay signals:

```bash
ros2 bag record \
  /joint_states \
  /tsid_cmd_pos \
  /arm_head_joint_space_controller_vel/joint_velocity_cmd \
  /arm_left_joint_space_controller_vel/joint_velocity_cmd \
  /arm_right_joint_space_controller_vel/joint_velocity_cmd \
  /arm_head_joint_space_controller_vel/joint_velocity_cmd_curr \
  /arm_left_joint_space_controller_vel/joint_velocity_cmd_curr \
  /arm_right_joint_space_controller_vel/joint_velocity_cmd_curr \
  /qp_replay/sample
```

With that isolated harness, run the constant baseline:

```bash
ros2 launch triago_qp_controller qp_command_replay.launch.py mode:=constant
```

Restart the isolated harness from the same initial state, start a new bag, and
run the alternating input:

```bash
ros2 launch triago_qp_controller qp_command_replay.launch.py mode:=alternating
```

The runner arms its elapsed-time clock on the first simulation-clock callback,
waits two seconds without publishing, verifies all three TSID command subscribers,
and refuses to run if another node publishes on any command topic. It publishes
zero commands after the ten-second test. `/qp_replay/sample` contains
`[sequence,elapsed,branch,head[7],left[7],right[7]]`, where branch is `0` for
constant, `1` for binding, `2` for free, and `-1` for zero hold.
