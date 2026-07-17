"""Regression tests for the build-time QP head-CLF patch."""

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


def test_patch_adds_head_clfs_without_suppressing_qp_output():
    source = (ROOT / "src" / "qp_controller.cpp").read_text(encoding="utf-8")
    corrected = MODULE.patch_qp_source(source)

    assert "/perception/head_control_owner" in corrected
    assert "/qp/head_tracking/target" in corrected
    assert "/qp_debug/head_tracking" in corrected
    assert "headTrackingActive()" in corrected
    assert "J_head_clf_sym" in corrected
    assert "e_head_clf_sym" in corrected
    assert "delta_head_pos" in corrected
    assert "delta_head_rot" in corrected
    assert "V_dot_head_pos" in corrected
    assert "V_dot_head_rot" in corrected
    assert "gamma_clf(lambda_head_pos_sym" in corrected
    assert "gamma_clf(lambda_head_rot_sym" in corrected
    assert "head_tracking_activation_sym" in corrected
    assert "current_head_slack_pos = sol[n_dof_ + 6]" in corrected
    assert "current_head_slack_rot = sol[n_dof_ + 7]" in corrected
    assert "pinocchio::LOCAL_WORLD_ALIGNED" in corrected
    assert "geometry_msgs::msg::PoseStamped" in corrected

    # This is a CLF formulation, not the previous least-squares twist residual.
    assert "head_tracking_residual" not in corrected
    assert "v_head_tracking_sym" not in corrected

    # The QP remains the sole head joint-command producer.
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


def test_patch_disables_vision_cbf_only_while_head_clf_is_active():
    source = (ROOT / "src" / "qp_controller.cpp").read_text(encoding="utf-8")
    corrected = MODULE.patch_qp_source(source)

    assert (
        "if (use_vision_ && camera_info_received_ && !head_tracking_active) {"
        in corrected
    )
    assert "const bool head_tracking_active = headTrackingActive();" in corrected
    assert "A_vis_left_joint.setZero();" in corrected
    assert "A_vis_right_joint.setZero();" in corrected
    assert "b_vis_left_active = 0.0;" in corrected
    assert "b_vis_right_active = 0.0;" in corrected
    assert "whenever the head CLF activation is one" in corrected

    # The optical frame must exist even when the normal vision-CBF feature is off.
    assert "ee_opt_id_ = model_.getFrameId(camera_optical_frame_name);" in corrected
    assert "therefore it must exist even when use_vision=false" in corrected


def test_patch_preserves_legacy_slack_and_constraint_indices():
    source = (ROOT / "src" / "qp_controller.cpp").read_text(encoding="utf-8")
    corrected = MODULE.patch_qp_source(source)

    # Head slacks are appended after the existing four arm and two vision slacks.
    assert "delta_vis,\n        delta_head_pos, delta_head_rot" in corrected
    assert "current_delta_vis(0) = sol[n_dof_ + 4]" in corrected
    assert "current_delta_vis(1) = sol[n_dof_ + 5]" in corrected
    assert "current_head_slack_pos = sol[n_dof_ + 6]" in corrected
    assert "current_head_slack_rot = sol[n_dof_ + 7]" in corrected

    # The head constraints are appended after the existing joint-limit rows, so
    # existing multiplier offsets remain valid.
    assert corrected.index("// D. Joint Limits constraints") < corrected.index(
        "// E. Camera optical-frame CLFs"
    )


def test_patch_keeps_solver_parameter_order_consistent_with_runtime_packing():
    source = (ROOT / "src" / "qp_controller.cpp").read_text(encoding="utf-8")
    corrected = MODULE.patch_qp_source(source)

    solver_head = corrected.index("reshape(J_head_clf_sym, 6*n_dof_, 1)")
    solver_vision = corrected.index("reshape(A_vis_left_sym, n_dof_, 1)")
    runtime_head = corrected.index("// E. Head CLF parameters")
    runtime_vision = corrected.index("// E. Vision CBF Params")
    assert solver_head < solver_vision
    assert runtime_head < runtime_vision


def test_patch_fails_fast_when_source_contract_changes():
    source = (ROOT / "src" / "qp_controller.cpp").read_text(encoding="utf-8")
    broken = source.replace("namespace triago_qp_controller {", "namespace changed {", 1)
    try:
        MODULE.patch_qp_source(broken)
    except RuntimeError as error:
        assert "head-tracking state" in str(error)
    else:
        raise AssertionError("patch must fail when the expected source contract changes")
