# test/diagnostic/

Diagnostic-only source, launch wrappers, scripts, tests, and legacy backup
implementations for `triago_qp_controller`. None of this is a production
target: the production build (`qp_controller` library, `qp_controller_node`,
`send_target`) never compiles or installs anything from this directory.

- `src/qp_controller_diagnostic.cpp` -- full-rate diagnostic build of the QP
  controller (extra topics, configurable control trigger, causal test hooks).
  Built only with `-DBUILD_QP_DIAGNOSTIC_TOOLS=ON`.
- `scripts/`, `launch/` -- diagnostic plotter, command-replay tool, and the
  launch wrappers used to exercise `qp_controller_diagnostic_node` against
  alternate velocity-source configurations while the single-source
  architecture was being validated. `simulation_diagnostic.launch.py`,
  `simulation_qp_cbf_direct_velocity.launch.py`, and
  `simulation_qp_cbf_raw_state_timer_100hz.launch.py` call
  `../../../launch/simulation.launch.py`'s `generate_launch_description()`
  with executable-selection keyword arguments that no longer exist now that
  production has one velocity source -- they are historical records, not
  runnable. `qp_command_replay.launch.py` has no such dependency and still
  works.
- `docs/RAW_STATE_TIMER_100HZ_TEST.md` -- write-up of the winning experiment.
  Production's `qp_controller.cpp` now always runs this way (a
  `control_timer_`-driven loop reading raw `/joint_states` straight into
  `v_current_`), so reproducing it needs no diagnostic executable or launch
  arguments -- `ros2 launch triago_qp_controller simulation.launch.py` alone
  matches it, since `control_rate_hz` defaults to 100.0
  (`qp_controller_node`'s `declare_parameter<double>("control_rate_hz", 100.0)`
  in `src/qp_controller.cpp`).
- `docs/TSID_OSCILLATION_DIAGNOSIS_REPORT.md` -- diagnosis notes from the
  same investigation.
- `docs/QP_CBF_MATHEMATICAL_FORMULATION.md` -- math reference written
  against the pre-consolidation dual-velocity-source diagnostic
  architecture; see its own archived-content note for what still applies
  to production.
- `docs/DIAGNOSTICS.md` -- usage guide for the opt-in diagnostic toolchain
  (`-DBUILD_QP_DIAGNOSTIC_TOOLS=ON -DBUILD_CBF_DIAGNOSTIC_TOOLS=ON`); its
  `simulation_diagnostic.launch.py` invocations are likewise archived, not
  runnable.
- `legacy/` -- superseded implementations kept for reference
  (`qp_controller_vec.cpp`, `qp_controller_beforehyperlplanes.hpp`,
  `qp_controller_before_vision.hpp`). Not referenced by any build target and
  not guaranteed to compile against the current header.
- `test/` -- pytest characterization tests for the files above, registered
  with `ament_add_pytest_test` only under `-DBUILD_QP_DIAGNOSTIC_TOOLS=ON`.
  Some assertions describe the pre-consolidation multi-velocity-source
  architecture and are expected to fail until updated; they are not part of
  the default test suite.

The open-loop internal-state diagnostic (state-authority node, its launch
wrapper, and its CBF handshake fields `diagnostic_open_loop_state_handshake_`
/ `diagnostic_controlled_state_valid_`) was removed outright rather than
archived here, along with the `test1_cbf_open_loop_diagnostic` executable in
`triago_cbf_constructor` -- it was explicitly marked
"REMOVE FOR FINAL ARCHITECTURE" throughout and never was the winning
approach.
