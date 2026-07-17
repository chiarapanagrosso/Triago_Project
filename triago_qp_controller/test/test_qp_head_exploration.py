"""Regression tests for the directly compiled QP head-exploration CLFs."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "src" / "qp_controller.cpp").read_text(encoding="utf-8")
CMAKE = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")


def test_head_clfs_are_part_of_the_compiled_controller_source():
    assert "add_library(qp_controller src/qp_controller.cpp)" in CMAKE
    assert "QP_GENERATED_SOURCE" not in CMAKE
    assert "qp_head_ownership_patch.py" not in CMAKE
    assert "qp_casadi_compat_patch.py" not in CMAKE

    assert "/perception/head_control_owner" in SOURCE
    assert "/qp/head_tracking/target" in SOURCE
    assert "/qp_debug/head_tracking" in SOURCE
    assert "headTrackingActive()" in SOURCE
    assert "J_head_clf_sym" in SOURCE
    assert "e_head_clf_sym" in SOURCE
    assert "delta_head_pos" in SOURCE
    assert "delta_head_rot" in SOURCE
    assert "V_dot_head_pos" in SOURCE
    assert "V_dot_head_rot" in SOURCE
    assert "gamma_clf(lambda_head_pos_sym" in SOURCE
    assert "gamma_clf(lambda_head_rot_sym" in SOURCE
    assert "head_tracking_activation_sym" in SOURCE
    assert "pinocchio::LOCAL_WORLD_ALIGNED" in SOURCE
    assert "geometry_msgs::msg::PoseStamped" in SOURCE


def test_single_qp_remains_the_only_head_command_producer():
    assert "cmd_pub_head->publish(" in SOURCE
    assert "if (!explorerOwnsHead()) cmd_pub_head->publish(" not in SOURCE
    assert "head_tracking_residual" not in SOURCE
    assert "v_head_tracking_sym" not in SOURCE


def test_vision_cbf_is_disabled_only_during_fresh_head_tracking():
    assert (
        "if (use_vision_ && camera_info_received_ && !head_tracking_active) {"
        in SOURCE
    )
    assert "const bool head_tracking_active = headTrackingActive();" in SOURCE
    assert "A_vis_left_joint.setZero();" in SOURCE
    assert "A_vis_right_joint.setZero();" in SOURCE
    assert "b_vis_left_active = 0.0;" in SOURCE
    assert "b_vis_right_active = 0.0;" in SOURCE
    assert "whenever the head CLF activation is one" in SOURCE

    # The optical frame is needed even if the normal vision feature is disabled.
    assert "ee_opt_id_ = model_.getFrameId(camera_optical_frame_name);" in SOURCE
    assert "therefore it must exist even when use_vision=false" in SOURCE


def test_head_slacks_preserve_legacy_decision_indices():
    assert "delta_vis,\n        delta_head_pos, delta_head_rot" in SOURCE
    assert "current_delta_vis(0) = sol[n_dof_ + 4]" in SOURCE
    assert "current_delta_vis(1) = sol[n_dof_ + 5]" in SOURCE
    assert "current_head_slack_pos = sol[n_dof_ + 6]" in SOURCE
    assert "current_head_slack_rot = sol[n_dof_ + 7]" in SOURCE
    assert SOURCE.index("// D. Joint Limits constraints") < SOURCE.index(
        "// E. Camera optical-frame CLFs"
    )


def test_solver_parameter_order_matches_runtime_packing():
    solver_head = SOURCE.index("reshape(J_head_clf_sym, 6*n_dof_, 1)")
    solver_vision = SOURCE.index("reshape(A_vis_left_sym, n_dof_, 1)")
    runtime_head = SOURCE.index("// E. Head CLF parameters")
    runtime_vision = SOURCE.index("// E. Vision CBF Params")
    assert solver_head < solver_vision
    assert runtime_head < runtime_vision


def test_owner_and_target_leases_restore_normal_qp_behaviour():
    assert "g_explorer_requests_head.load() && leaseFresh" in SOURCE
    assert "explorerOwnsHead() && leaseFresh(g_head_target_heartbeat_ns)" in SOURCE
    assert 'const bool exploring = msg->data == "EXPLORING"' in SOURCE
    assert "if (!exploring)" in SOURCE
    assert "g_head_target_heartbeat_ns.store(0)" in SOURCE
    assert "g_head_target_heartbeat_ns.store(steadyNowNs())" in SOURCE
