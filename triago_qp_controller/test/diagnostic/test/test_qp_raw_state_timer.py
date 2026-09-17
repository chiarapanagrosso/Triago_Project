"""Contracts for the removable raw-JointState timer-trigger experiment."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "src" / "qp_controller_diagnostic.cpp").read_text()
PRODUCTION = (ROOT / "src" / "qp_controller.cpp").read_text()
SIM = (ROOT / "launch" / "simulation.launch.py").read_text()
WRAPPER = (
    ROOT / "launch" / "simulation_qp_cbf_raw_state_timer_100hz.launch.py"
).read_text()
DOC = (ROOT / "RAW_STATE_TIMER_100HZ_TEST.md").read_text()


def test_timer_mode_is_diagnostic_only_and_marked_for_removal():
    marker = "DIAGNOSTIC RAW-STATE TIMER TEST ONLY"
    for text in (SOURCE, SIM, WRAPPER, DOC):
        assert marker in text
    assert "diagnostic_control_trigger" not in PRODUCTION


def test_timer_mode_uses_latest_raw_state_without_state_model():
    assert '"diagnostic_control_trigger", "joint_state"' in SOURCE
    assert 'g_diagnostic_control_trigger == "timer"' in SOURCE
    assert "this->controlLoop();" in SOURCE
    assert "latest unmodified /joint_states sample" in SOURCE
    assert "No state predictor" in SOURCE
    assert "prediction=false; blending=false; correction=false" in SOURCE


def test_wrapper_keeps_tsid_and_actual_joint_states():
    assert "timer_driven_qp_test=True" in WRAPPER
    assert "direct_velocity_test=False" in WRAPPER
    assert "open_loop_internal_state_test=False" in WRAPPER
    assert "qp_controller_diagnostic_node" in WRAPPER
    assert "test1_cbf_diagnostic" in WRAPPER
    assert "*([] if direct_velocity_test else [load_tsid_controllers])" in SIM
    assert "'timer' if timer_driven_qp_test else 'joint_state'" in SIM
    assert "open_loop_internal_state_test or timer_driven_qp_test" in SIM


def test_open_loop_and_raw_timer_tests_cannot_be_combined():
    assert "open_loop_internal_state_test" in SIM
    assert "incompatible with direct/open-loop state tests" in SIM
    assert "mutually exclusive diagnostic tests" in SOURCE
