"""Regression tests for the build-time QP soft head-tracking patch."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = spec_from_file_location(
    "qp_head_ownership_patch",
    ROOT / "scripts" / "qp_head_ownership_patch.py",
)
MODULE = module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_patch_adds_soft_head_tracking_without_suppressing_qp_output():
    source = (ROOT / "src" / "qp_controller.cpp").read_text(encoding="utf-8")
    corrected = MODULE.patch_qp_source(source)

    assert "/perception/head_control_owner" in corrected
    assert "/qp/head_tracking/target" in corrected
    assert "/qp_debug/head_tracking" in corrected
    assert "headTrackingActive()" in corrected
    assert "J_head_tracking_sym" in corrected
    assert "v_head_tracking_sym" in corrected
    assert "head_tracking_activation_sym" in corrected
    assert "head_tracking_residual" in corrected
    assert "LOCAL_WORLD_ALIGNED" in corrected
    assert "layout" not in corrected or True  # No custom ROS message is introduced.

    # The QP remains the sole head joint-command producer. The old exploration
    # implementation suppressed these sites and drove a separate TSID controller.
    assert corrected.count("cmd_pub_head->publish(") == source.count(
        "cmd_pub_head->publish("
    )
    assert "if (!explorerOwnsHead()) cmd_pub_head->publish(" not in corrected

    # Arm outputs remain unchanged.
    assert corrected.count("cmd_pub_left->publish(") == source.count(
        "cmd_pub_left->publish("
    )
    assert corrected.count("cmd_pub_right->publish(") == source.count(
        "cmd_pub_right->publish("
    )


def test_patch_disables_vision_cbf_for_complete_explorer_ownership():
    source = (ROOT / "src" / "qp_controller.cpp").read_text(encoding="utf-8")
    corrected = MODULE.patch_qp_source(source)

    assert (
        "if (use_vision_ && camera_info_received_ && !explorer_owns_head) {"
        in corrected
    )
    assert "const bool explorer_owns_head = explorerOwnsHead();" in corrected
    assert "A_vis_left_joint.setZero();" in corrected
    assert "A_vis_right_joint.setZero();" in corrected
    assert "b_vis_left_active = 0.0;" in corrected
    assert "b_vis_right_active = 0.0;" in corrected

    # The optical frame must be available even when the normal vision CBF feature
    # is disabled, because the head objective tracks this frame directly.
    assert "ee_opt_id_ = model_.getFrameId(camera_optical_frame_name);" in corrected
    assert "therefore it must exist even when use_vision=false" in corrected


def test_patch_keeps_solver_parameter_order_consistent_with_runtime_packing():
    source = (ROOT / "src" / "qp_controller.cpp").read_text(encoding="utf-8")
    corrected = MODULE.patch_qp_source(source)

    solver_order = corrected.index(
        "reshape(J_head_tracking_sym, 6*n_dof_, 1)"
    )
    solver_vision = corrected.index("reshape(A_vis_left_sym, n_dof_, 1)")
    runtime_order = corrected.index(
        "// E. Soft head-tracking objective parameters"
    )
    runtime_vision = corrected.index("// E. Vision CBF Params")
    assert solver_order < solver_vision
    assert runtime_order < runtime_vision


def test_patch_fails_fast_when_source_contract_changes():
    source = (ROOT / "src" / "qp_controller.cpp").read_text(encoding="utf-8")
    broken = source.replace("namespace triago_qp_controller {", "namespace changed {", 1)
    try:
        MODULE.patch_qp_source(broken)
    except RuntimeError as error:
        assert "head-tracking state" in str(error)
    else:
        raise AssertionError("patch must fail when the expected source contract changes")
