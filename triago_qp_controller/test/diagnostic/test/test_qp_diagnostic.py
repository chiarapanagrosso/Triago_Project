from pathlib import Path


DIAG_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[2]
SOURCE = (DIAG_ROOT / "src" / "qp_controller_diagnostic.cpp").read_text(encoding="utf-8")
PRODUCTION_SOURCE = (ROOT / "src" / "qp_controller.cpp").read_text(encoding="utf-8")
CMAKE = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
SIM_LAUNCH = (ROOT / "launch" / "simulation.launch.py").read_text(encoding="utf-8")
DIAGNOSTIC_LAUNCH = (
    DIAG_ROOT / "launch" / "simulation_diagnostic.launch.py"
).read_text(encoding="utf-8")
DIRECT_VELOCITY_LAUNCH = (
    DIAG_ROOT / "launch" / "simulation_qp_cbf_direct_velocity.launch.py"
).read_text(encoding="utf-8")
DIRECT_VELOCITY_CONFIG = (
    DIAG_ROOT / "config" / "qp_direct_velocity_controllers.yaml"
).read_text(encoding="utf-8")
ROBOT_LAUNCH = (ROOT / "launch" / "robot.launch.py").read_text(encoding="utf-8")


def test_diagnostic_controller_is_opt_in_and_not_built_by_default():
    assert "QPControllerNode::jointStateCallback" in SOURCE
    assert "option(\n  BUILD_QP_DIAGNOSTIC_TOOLS" in CMAKE
    assert '"Build the opt-in full-rate QP diagnostic executable"\n  OFF' in CMAKE
    assert "if(BUILD_QP_DIAGNOSTIC_TOOLS)" in CMAKE
    assert "qp_controller_diagnostic_node" in CMAKE
    assert "add_executable(qp_controller_node" in CMAKE


def test_all_full_rate_diagnostic_topics_are_present():
    for topic in (
        "/qp_diagnostic/metadata",
        "/qp_diagnostic/state",
        "/qp_diagnostic/joint_limits",
        "/qp_diagnostic/clf",
        "/qp_diagnostic/collision_cbf",
        "/qp_diagnostic/solver",
        "/qp_diagnostic/solver_status",
        "/qp_diagnostic/velocity_sources",
        "/qp_diagnostic/ee_twist",
        "/qp_diagnostic/vision_velocity",
        "/qp_diagnostic/decision",
        "/qp_diagnostic/cost",
        "/qp_diagnostic/aux_constraints",
        "/qp_diagnostic/references",
        "/qp_diagnostic/command_gate",
    ):
        assert topic in SOURCE


def test_diagnostics_preserve_signed_multipliers_and_publish_residuals():
    assert 'signed_lam_g = std::vector<double>(res_["lam_g"])' in SOURCE
    assert "const double residual = -h_dot - joint_limit_alpha * h;" in SOURCE
    assert "const double residual = V_dot - slack + gamma;" in SOURCE
    assert "const double residual = H_u - d;" in SOURCE


def test_diagnostic_qp_supports_explicit_joint_state_or_timer_trigger():
    callback_start = SOURCE.index("void QPControllerNode::jointStateCallback")
    callback_end = SOURCE.index("Eigen::Vector3d QPControllerNode::vee", callback_start)
    callback = SOURCE[callback_start:callback_end]

    assert "g_joint_message_sequence.fetch_add(1);" in callback
    assert "controlLoop();" in callback
    assert 'g_diagnostic_control_trigger == "joint_state"' in callback
    assert "rclcpp::create_timer(" in SOURCE
    assert 'g_diagnostic_control_trigger == "timer"' in SOURCE
    assert '"diagnostic_control_trigger", "joint_state"' in SOURCE
    assert "joint_message_sequence,joint_source_time" in SOURCE
    assert "diagnostic_control_trigger" not in PRODUCTION_SOURCE


def test_launches_always_start_the_production_qp_controller():
    for launch_source in (SIM_LAUNCH, ROBOT_LAUNCH):
        assert "'start_qp_controller'" not in launch_source
        assert "'qp_controller_executable'" not in launch_source

    assert "qp_executable='qp_controller_node'" in SIM_LAUNCH
    assert "executable=qp_executable" in SIM_LAUNCH
    assert "executable='qp_controller_node'" in ROBOT_LAUNCH
    assert "qp_controller_diagnostic_node" in DIAGNOSTIC_LAUNCH
    assert "diagnostic_mode=True" in DIAGNOSTIC_LAUNCH

    assert "start_qp_action" in SIM_LAUNCH
    assert "'qp_joint_velocity_source'" in SIM_LAUNCH
    assert "'cbf_velocity_source'" in SIM_LAUNCH
    assert "'diagnostic_velocity_source'" in SIM_LAUNCH


def test_direct_velocity_diagnostic_bypasses_tsid_and_uses_100_hz_state():
    assert "direct_velocity_test=True" in DIRECT_VELOCITY_LAUNCH
    assert "qp_controller_diagnostic_node" in DIRECT_VELOCITY_LAUNCH
    assert "test1_cbf_diagnostic" in DIRECT_VELOCITY_LAUNCH
    assert "direct_velocity_test=False" in SIM_LAUNCH
    assert "*([] if direct_velocity_test else [load_tsid_controllers])" in SIM_LAUNCH
    assert "'qp_command' if direct_velocity_test else 'position_derivative'" in SIM_LAUNCH
    assert "('/joint_states', direct_joint_state_topic)" in SIM_LAUNCH
    assert "qp_direct_joint_state_broadcaster/joint_states" in SIM_LAUNCH
    assert "arm_left_qp_direct_velocity_controller/commands" in SIM_LAUNCH
    assert "arm_right_qp_direct_velocity_controller/commands" in SIM_LAUNCH
    assert "arm_head_qp_direct_velocity_controller/commands" in SIM_LAUNCH
    assert "update_rate: 100" in DIRECT_VELOCITY_CONFIG
    assert "use_local_topics: true" in DIRECT_VELOCITY_CONFIG
    assert DIRECT_VELOCITY_CONFIG.count(
        "forward_command_controller/ForwardCommandController") == 3
    assert DIRECT_VELOCITY_CONFIG.count("interface_name: velocity") == 3


def test_diagnostic_controller_selects_and_records_velocity_providers():
    assert 'declare_parameter<std::string>("joint_velocity_source"' in SOURCE
    assert 'joint_velocity_source_ == "position_derivative"' in SOURCE
    assert 'joint_velocity_source_ == "qp_command"' in SOURCE
    assert "v_current_[controlled_velocity_indices[i]] = u_prev_cmd_[i]" in SOURCE
    assert "velocity_source_code_ = 4" in SOURCE
    assert "v_from_message_" in SOURCE
    assert "v_from_position_" in SOURCE
    assert "v_position_filter_stage_one_" in SOURCE
    assert "raw_velocity - v_position_filter_stage_one_[v_idx]" in SOURCE
    assert "v_position_filter_stage_one_[v_idx] - v_from_position_[v_idx]" in SOURCE
    assert "g_diag_velocity_sources_publisher->publish" in SOURCE
    assert "velocity_sources=[cycle,time,n,source_code" in SOURCE
    assert "g_diag_ee_twist_publisher->publish" in SOURCE
    assert "qp_predicted_left[6]" in SOURCE
    assert "g_diag_vision_velocity_publisher->publish" in SOURCE


def test_collision_clf_ablation_modes_are_diagnostic_only_and_explicit():
    assert 'value == "7" || value == "collision_only"' in SOURCE
    assert 'value == "8" || value == "collision_no_clf"' in SOURCE
    assert "bool diagnosticCollisionIsolationMode()" in SOURCE
    assert "diagnosticCollisionOnly() || diagnosticCollisionNoClf()" in SOURCE
    assert (
        "return diagnosticStageIncludes(2) || diagnosticCollisionNoClf();"
        in SOURCE
    )
    assert "return diagnosticStageIncludes(3);" in SOURCE
    assert (
        "return diagnosticStageIncludes(5) || diagnosticCollisionIsolationMode();"
        in SOURCE
    )
    assert "collision_only" not in PRODUCTION_SOURCE
    assert "collision_no_clf" not in PRODUCTION_SOURCE


def test_zero_command_gate_records_computed_and_actually_applied_commands():
    assert '"diagnostic_zero_command_after_seconds", -1.0' in SOURCE
    assert "!diagnosticCollisionOnly()" in SOURCE
    assert "Eigen::VectorXd applied_u_cmd = u_cmd;" in SOURCE
    assert "applied_u_cmd.setZero();" in SOURCE
    assert "cmd_msg_left.data.push_back(applied_u_cmd" in SOURCE
    assert "u_prev_cmd_ = applied_u_cmd;" in SOURCE
    assert "computed_max_cbf_residual" in SOURCE
    assert "applied_max_cbf_residual" in SOURCE
    assert "g_diag_command_gate_publisher->publish" in SOURCE
    assert "diagnostic_zero_command_after_seconds" not in PRODUCTION_SOURCE


def test_vision_cbf_accounts_for_selected_velocity_uncertainty():
    assert "disturbance_gradient.cwiseAbs().sum()" in SOURCE
    assert "rate_saturated - disturbance + velocity_margin" in SOURCE


def test_relevant_diagnostic_behavior_is_in_the_production_controller():
    assert 'declare_parameter<std::string>("joint_velocity_source"' in PRODUCTION_SOURCE
    assert 'joint_velocity_source_ == "position_derivative"' in PRODUCTION_SOURCE
    assert 'joint_velocity_source_ == "qp_command"' in PRODUCTION_SOURCE
    assert "v_position_filter_stage_one_" in PRODUCTION_SOURCE
    assert "disturbance_gradient.cwiseAbs().sum()" in PRODUCTION_SOURCE
    assert "rate_saturated - disturbance + velocity_margin" in PRODUCTION_SOURCE

    callback_start = PRODUCTION_SOURCE.index("void QPControllerNode::jointStateCallback")
    callback_end = PRODUCTION_SOURCE.index(
        "Eigen::Vector3d QPControllerNode::vee", callback_start)
    callback = PRODUCTION_SOURCE[callback_start:callback_end]
    assert "controlLoop();" in callback
