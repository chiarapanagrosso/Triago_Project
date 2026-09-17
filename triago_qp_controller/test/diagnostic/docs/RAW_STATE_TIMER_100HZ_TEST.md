# Raw Actual-State, Timer-Driven QP Test

> **DIAGNOSTIC RAW-STATE TIMER TEST ONLY — REMOVE FOR FINAL ARCHITECTURE.**

This test changes only the diagnostic QP trigger. `/joint_states` callbacks
cache the latest unmodified physical position and velocity. A ROS-time timer
runs the QP at 100 Hz from that cached sample.

There is no synthetic state, command integration, prediction, measurement
correction, interpolation, or blending. If no new state arrives between two
timer ticks, both solves intentionally consume the same physical sample.

TSID remains loaded and tracks the three QP velocity-reference topics.

```bash
ros2 launch triago_qp_controller \
  simulation_qp_cbf_raw_state_timer_100hz.launch.py \
  diagnostic_run_label:=case_qp_cbf_raw_state_timer_100hz_tsid \
  diagnostic_output_root:=/home/user/exchange/ros2_ws_sim/qp_diagnostic_result \
  multi_view_rviz:=false
```

The wrapper selects `diagnostic_velocity_source:=joint_state`. The QP and the
diagnostic CBF therefore receive the same selected raw velocity vector. You can
override the timer frequency with `diagnostic_control_rate_hz:=100.0`.

For interpretation, compare `qp_solver` cycle count against
`joint_message_sequence`: repeated sequence numbers prove that timer ticks are
independent of message arrivals. Inspect `joint_source_age` and CBF ages to
identify stale-snapshot effects.

Remove this wrapper/document and every block marked `DIAGNOSTIC RAW-STATE TIMER
TEST ONLY -- REMOVE FOR FINAL ARCHITECTURE` after the experiment.
