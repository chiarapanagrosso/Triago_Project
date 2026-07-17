"""Source-level regression checks for the ROS-dependent explorer state machine."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPLORER = (ROOT / "scripts" / "world_explorer.py").read_text(encoding="utf-8")
HEAD_MOTION = (ROOT / "triago_perception" / "head_motion_manager.py").read_text(
    encoding="utf-8"
)
EXPLORATION_PLOTTER = (
    ROOT / "scripts" / "world_exploration_debug_plotter.py"
).read_text(encoding="utf-8")
LAUNCH = (ROOT / "launch" / "world_exploration.launch.py").read_text(
    encoding="utf-8"
)


def _method_source(name: str, next_name: str) -> str:
    start = EXPLORER.index(f"    def {name}(")
    end = EXPLORER.index(f"    def {next_name}(", start)
    return EXPLORER[start:end]


def test_close_inspect_is_default_and_lateral_arc_is_removed():
    assert 'self.declare_parameter("viewpoint_strategy", "close_inspect")' in EXPLORER
    assert 'default_value="close_inspect"' in LAUNCH
    assert '"close_inspect"' in LAUNCH
    assert "lateral_arc" not in EXPLORER
    assert "lateral_arc" not in LAUNCH
    assert "self._planner.fixed_current_view(initial_pose)" in EXPLORER


def test_motion_and_invalid_scenes_reset_the_consecutive_run():
    start_motion = _method_source("_start_motion", "_motion_timed_out")
    reject_scene = _method_source(
        "_reject_latest_scene_for_stability", "_reset_stable_run"
    )
    assert "self._reset_stable_run()" in start_motion
    assert "self._reset_stable_run()" in reject_scene


def test_close_inspect_uses_cli_object_count_and_camera_intrinsics():
    wait = _method_source("_wait_for_table_belief_and_tf", "_close_inspect_objects")
    select = _method_source("_close_inspect_objects", "_switch_to_cartesian")
    assert "self._planner.close_inspect_view" in wait
    assert "self._camera_intrinsics" in wait
    assert "STATE_CONFIRMED" in select
    assert "ROLE_GRASPABLE" in select
    assert 'LaunchConfiguration("expected_objects")' in LAUNCH
    assert '"expected_objects": ParameterValue' in LAUNCH


def test_error_recovery_requires_pose_and_stationary_head():
    recovery = _method_source("_return_home_after_error", "_finish_failed_recovery")
    assert recovery.index("self._head_motion.target_reached()") < recovery.index(
        "self._head_is_stationary()"
    )
    assert recovery.index("self._head_is_stationary()") < recovery.index(
        "self._head_motion.request_joint_control()"
    )


def test_real_velocity_gate_is_reconstructed_from_positions_with_ema():
    callback = _method_source("_joint_state_callback", "_control_tick")
    assert "message.velocity" not in callback
    assert "position_by_name" in callback
    assert "self._head_velocity_ema_alpha" in callback
    assert "np.linalg.norm(self._filtered_head_velocity)" in callback


def test_frozen_state_keeps_live_integration_closed():
    gate = _method_source("_integration_should_be_enabled", "_publish_debug")
    assert 'if self._state == "WAITING_FOR_TABLE_BELIEF":' in gate
    assert "return self._head_is_stationary()" in gate
    assert 'if self._state == "FROZEN":' in gate
    assert "return not self._enabled" in gate
    assert "except (RuntimeError, ValueError)" in EXPLORER


def test_shape_and_table_orientation_changes_cannot_complete_stability():
    update = _method_source("_update_fused_stability", "_table_signature")
    signature = _method_source("_table_signature", "_axis_distance")
    assert "obj.shape_type != old.shape_type" in update
    assert "table_normal_drift" in update
    assert "table_axis_drift" in update
    assert "long_axis" in signature


def test_reference_accuracy_defaults_are_exposed_by_launch():
    assert 'default_value="15"' in LAUNCH
    assert 'default_value="0.005"' in LAUNCH
    assert 'default_value="0.003"' in LAUNCH
    assert 'default_value="0.30"' in LAUNCH


def test_viewpoint_reached_thresholds_are_exposed_by_launch():
    assert '"cartesian_position_tolerance_m": ParameterValue' in LAUNCH
    assert 'LaunchConfiguration("viewpoint_position_tolerance_m")' in LAUNCH
    assert 'default_value="0.03"' in LAUNCH
    assert '"cartesian_orientation_tolerance_rad": ParameterValue' in LAUNCH
    assert 'LaunchConfiguration("viewpoint_orientation_tolerance_rad")' in LAUNCH
    assert 'default_value="0.10"' in LAUNCH


def test_debugger_separates_qp_model_tf_and_executed_motion():
    assert '"qp_head_command_topic"' in HEAD_MOTION
    assert '"head_command_norm"' in HEAD_MOTION
    assert '"qp_position_error"' in EXPLORATION_PLOTTER
    assert '"tf_position_error"' in EXPLORATION_PLOTTER
    assert "QP-model position [cm]" in EXPLORATION_PLOTTER
    assert "TF position [cm]" in EXPLORATION_PLOTTER
