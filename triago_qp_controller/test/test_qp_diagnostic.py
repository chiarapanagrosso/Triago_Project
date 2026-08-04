from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "src" / "qp_controller_diagnostic.cpp").read_text(encoding="utf-8")
CMAKE = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
SIM_LAUNCH = (ROOT / "launch" / "simulation.launch.py").read_text(encoding="utf-8")


def test_diagnostic_controller_is_a_separate_build_target():
    assert "add_library(qp_controller_diagnostic src/qp_controller_diagnostic.cpp)" in CMAKE
    assert "add_executable(qp_controller_diagnostic_node" in CMAKE
    assert "target_link_libraries(qp_controller_diagnostic_node qp_controller_diagnostic)" in CMAKE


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
    ):
        assert topic in SOURCE


def test_diagnostics_preserve_signed_multipliers_and_publish_residuals():
    assert 'signed_lam_g = std::vector<double>(res_["lam_g"])' in SOURCE
    assert "const double residual = -h_dot - joint_limit_alpha * h;" in SOURCE
    assert "const double residual = V_dot - slack + gamma;" in SOURCE
    assert "const double residual = H_u - d;" in SOURCE


def test_diagnostic_qp_is_triggered_once_per_joint_state_message():
    callback_start = SOURCE.index("void QPControllerNode::jointStateCallback")
    callback_end = SOURCE.index("Eigen::Vector3d QPControllerNode::vee", callback_start)
    callback = SOURCE[callback_start:callback_end]

    assert "g_joint_message_sequence.fetch_add(1);" in callback
    assert "controlLoop();" in callback
    assert "rclcpp::create_timer(" not in SOURCE
    assert "joint_message_sequence,joint_source_time" in SOURCE


def test_simulation_launch_can_select_the_diagnostic_executable():
    assert "'qp_controller_executable'" in SIM_LAUNCH
    assert "executable=LaunchConfiguration('qp_controller_executable')" in SIM_LAUNCH
    assert "default_value='qp_controller_diagnostic_node'" in SIM_LAUNCH


def test_diagnostic_controller_selects_and_records_velocity_providers():
    assert 'declare_parameter<std::string>("joint_velocity_source"' in SOURCE
    assert 'joint_velocity_source_ == "position_derivative"' in SOURCE
    assert "v_from_message_" in SOURCE
    assert "v_from_position_" in SOURCE
    assert "g_diag_velocity_sources_publisher->publish" in SOURCE
    assert "velocity_sources=[cycle,time,n,source_code" in SOURCE
    assert "g_diag_ee_twist_publisher->publish" in SOURCE
    assert "qp_predicted_left[6]" in SOURCE
    assert "g_diag_vision_velocity_publisher->publish" in SOURCE


def test_vision_cbf_accounts_for_selected_velocity_uncertainty():
    assert "disturbance_gradient.cwiseAbs().sum()" in SOURCE
    assert "rate_saturated - disturbance + velocity_margin" in SOURCE
