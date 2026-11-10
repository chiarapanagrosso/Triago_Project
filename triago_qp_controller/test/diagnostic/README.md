# test/diagnostic/

Opt-in diagnostic tools for `triago_qp_controller`. The default build never
compiles or installs anything from this folder; build it with
`colcon build --packages-select triago_qp_controller --cmake-args -DBUILD_QP_DIAGNOSTIC_TOOLS=ON`.

- `src/qp_controller_diagnostic.cpp`: a copy of the QP controller that also
  publishes its internal quantities on `/qp_diagnostic/*` and can choose
  where it takes the joint velocity from (`joint_velocity_source`). Installed
  as `qp_controller_diagnostic_node`.
- `scripts/qp_cbf_diagnostic_plotter.py`: records the `/qp_diagnostic/*`
  topics to JSONL and draws static figures on shutdown.
- `scripts/qp_command_replay.py` and `launch/qp_command_replay.launch.py`:
  simulation only. With the QP controller stopped, they replay a fixed arm
  velocity command into the TSID controllers, either `constant` or
  `alternating`.
- `test/`: pytest checks for these files, registered only when the option is on.
