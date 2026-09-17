from pathlib import Path


DIAG_ROOT = Path(__file__).resolve().parents[1]
QP_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_SRC = QP_ROOT.parent
CBF_ROOT = WORKSPACE_SRC / "triago_cbf_constructor"

PLOTTER = (DIAG_ROOT / "scripts" / "qp_cbf_diagnostic_plotter.py").read_text(
    encoding="utf-8"
)
SIM = (QP_ROOT / "launch" / "simulation.launch.py").read_text(encoding="utf-8")
CBF = (CBF_ROOT / "src" / "cbf_optimizer.cpp").read_text(encoding="utf-8")
CBF_CMAKE = (CBF_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")


def test_cbf_diagnostic_target_is_opt_in():
    assert "BUILD_CBF_DIAGNOSTIC_TOOLS" in CBF_CMAKE
    assert '"Build the opt-in solveHyperplane CBF diagnostic executable"\n  OFF' in CBF_CMAKE
    assert "if(BUILD_CBF_DIAGNOSTIC_TOOLS)" in CBF_CMAKE
    assert "test1_cbf_diagnostic" in CBF_CMAKE


def test_active_hyperplane_path_selects_all_aligned_velocity_sources():
    start = CBF.index("CBFConstructor::CBFResult CBFConstructor::solveHyperplane()")
    end = CBF.index("CBFConstructor::CBFResult CBFConstructor::solve()", start)
    active = CBF[start:end]
    assert 'velocity_source_ == "qp_command"' in active
    assert 'velocity_source_ == "position_derivative"' in active
    assert 'velocity_source_ == "qp_selected"' in active
    assert "v_local = qp_selected_is_fresh" in active
    assert "v_qp_selected_local" in active
    assert "joint_state_velocity_valid_local" in active
    assert "head_qp_command_received_" in active
    assert "dynamic_margin_i = safety_margin_ + (k_brake * approach_velocity)" in active


def test_plotter_records_every_diagnostic_stream_and_parameters():
    for topic in (
        "/qp_diagnostic/state",
        "/qp_diagnostic/decision",
        "/qp_diagnostic/cost",
        "/qp_diagnostic/joint_limits",
        "/qp_diagnostic/clf",
        "/qp_diagnostic/collision_cbf",
        "/qp_diagnostic/aux_constraints",
        "/qp_diagnostic/references",
        "/qp_diagnostic/selected_velocity_for_cbf",
        "/qp_diagnostic/cost_by_group",
        "/qp_diagnostic/command_gate",
        "/qp_diagnostic/solver",
        "/qp_diagnostic/velocity_sources",
        "/qp_diagnostic/ee_twist",
        "/qp_diagnostic/vision_velocity",
        "/cbf_diagnostic/summary",
        "/cbf_diagnostic/velocity",
        "/cbf_diagnostic/pairs",
        "/cbf_diagnostic/constraint_ids",
    ):
        assert topic in PLOTTER
    assert "ListParameters" in PLOTTER
    assert "GetParameters" in PLOTTER
    assert "remote_node_parameters" in PLOTTER
    assert 'f"{name}.jsonl"' in PLOTTER
    assert "01_global_state_summary.png" in PLOTTER
    assert "02_qp_optimization.png" in PLOTTER
    assert "03_global_constraint_summary.png" in PLOTTER
    assert "04_global_cbf_summary.png" in PLOTTER
    assert "05_global_task_summary.png" in PLOTTER
    assert "07_left_state_and_commands.png" in PLOTTER
    assert "08_right_state_and_commands.png" in PLOTTER
    assert "09_left_constraints.png" in PLOTTER
    assert "10_right_constraints.png" in PLOTTER
    assert "11_left_cbf_geometry.png" in PLOTTER
    assert "12_right_cbf_geometry.png" in PLOTTER
    assert "15_left_task_space.png" in PLOTTER
    assert "16_right_task_space.png" in PLOTTER
    assert "19_zero_command_causal_test.png" in PLOTTER
    assert 'matplotlib.use("Agg")' in PLOTTER
    assert "plt.ion" not in PLOTTER
    assert "show_gui" not in PLOTTER


def test_diagnostic_launch_uses_one_shared_source_for_qp_and_cbf():
    assert "qp_velocity_source = LaunchConfiguration('diagnostic_velocity_source')" in SIM
    assert "cbf_velocity_source = 'qp_selected'" in SIM
    assert "'joint_velocity_source': qp_velocity_source" in SIM
    assert "'cbf_velocity_source': cbf_velocity_source" in SIM


def test_diagnostic_launch_exposes_alpha_without_changing_production_default():
    assert "'diagnostic_cbf_alpha'" in SIM
    assert "LaunchConfiguration('diagnostic_cbf_alpha'), value_type=float" in SIM
    assert "'cbf_alpha': cbf_alpha" in SIM
    assert "cbf_alpha = 0.5" in SIM


def test_diagnostic_launch_exposes_zero_command_gate_only_to_diagnostic_qp():
    assert "'diagnostic_zero_command_after_seconds'" in SIM
    assert "diagnostic_qp_parameters = {}" in SIM
    assert "**diagnostic_qp_parameters" in SIM
