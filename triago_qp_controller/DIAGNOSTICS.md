# Full-rate QP diagnostics

The `qp_controller_diagnostic_node` executable uses the same QP formulation,
parameters, subscriptions, and command publishers as `qp_controller_node`. It
adds cycle-aligned diagnostic topics. For the state-triggered experiment, it
runs exactly one QP attempt per received `/joint_states` message after controller
initialization; there is no independent QP timer. Do not run
both controller executables simultaneously because they publish to the same
joint command topics.

Launch the diagnostic variant in simulation with:

```bash
ros2 launch triago_qp_controller simulation.launch.py \
  qp_controller_executable:=qp_controller_diagnostic_node
```

Record the complete diagnostic set with:

```bash
ros2 bag record \
  /qp_diagnostic/metadata \
  /qp_diagnostic/state \
  /qp_diagnostic/velocity_sources \
  /qp_diagnostic/ee_twist \
  /qp_diagnostic/vision_velocity \
  /qp_diagnostic/joint_limits \
  /qp_diagnostic/clf \
  /qp_diagnostic/collision_cbf \
  /qp_diagnostic/solver \
  /qp_diagnostic/solver_status
```

Every numeric message starts with `cycle` and controller ROS `time`, allowing
all topics to be joined exactly without relying on bag receipt timestamps.
Constraint residuals use the QP convention `residual <= 0` for feasibility.
The position-derived velocity is causal and uses two cascaded, timestamp-aware
low-pass poles; its cutoff is configured by `joint_velocity_filter_cutoff_hz`.

## Topic layouts

- `/qp_diagnostic/state`:
  `[cycle,time,n,q[n],qdot[n],u[n],u_prev[n],delta_u[n]]`
- `/qp_diagnostic/velocity_sources`:
  `[cycle,time,n,source_code,message_valid,estimate_valid,dt,mismatch_rms,`
  `qdot_message[n],qdot_estimate[n],qdot_selected[n]]`. Source codes are 0
  (uninitialized), 1 (`JointState.velocity`), 2 (stamped-position derivative),
  and 3 (position-derivative fallback after an invalid message velocity).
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
  `[cycle,time,m,(H_u,d,residual,signed_lambda)[m]]`; only active incoming rows
  are included, not padded rows.
- `/qp_diagnostic/solver`:
  `[cycle,time,dt,solve_ms,iterations,status_code,joint_source_age,
  joint_receipt_age,left_target_source_age,left_target_receipt_age,
  right_target_source_age,right_target_receipt_age,cbf_source_age,
  cbf_receipt_age,joint_message_sequence,joint_source_time]`.
- `/qp_diagnostic/solver_status`: textual OSQP/CasADi status tagged with `cycle`.
- `/qp_diagnostic/metadata`: transient-local joint ordering and schemas.

`status_code` is `1` for solved, `2` for solved-inaccurate, and `-1` for
failure. A message age of `-1` means that source has not yet supplied a stamped
message. CasADi's OSQP plugin may report `iterations=-1` when its version does
not expose the native OSQP iteration counter; the field is still recorded so a
plugin version that provides it is handled without a schema change.
