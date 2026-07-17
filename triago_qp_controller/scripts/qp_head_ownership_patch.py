#!/usr/bin/env python3
'''Generate qp_controller.cpp with a soft camera-viewpoint CLF task.

The generated controller keeps the head joint-velocity controller active and adds
position and orientation Control Lyapunov Function constraints for the camera
optical frame. The CLFs are activated by two fresh explorer heartbeats:

* ``/perception/head_control_owner`` must report ``EXPLORING``;
* ``/qp/head_tracking/target`` must provide a recent world-frame optical pose.

The head CLFs use non-negative slacks, matching the left/right hand CLF design.
Whenever the head CLF activation is one, the two vision-CBF rows are forced
inactive. Collision CBFs, joint limits, arm CLFs, velocity bounds and the hard
CBF safety gate remain unchanged. If either heartbeat expires, the head CLFs
become vacuous and normal QP behaviour is restored.
'''

from __future__ import annotations

import argparse
import re
from pathlib import Path


def _replace_once(text: str, pattern: str, replacement: str, label: str) -> str:
    updated, count = re.subn(pattern, replacement, text, count=1, flags=re.DOTALL)
    if count != 1:
        raise RuntimeError(f"Could not apply {label}: expected one match, found {count}")
    return updated


def patch_qp_source(source: str) -> str:
    source = _replace_once(
        source,
        r'#include <stdexcept>\n',
        '''#include <stdexcept>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <geometry_msgs/msg/pose_stamped.hpp>
''',
        'head-tracking includes',
    )

    source = _replace_once(
        source,
        r'namespace triago_qp_controller \{\n',
        '''namespace triago_qp_controller {

namespace {
// Explorer/QP hand-off uses steady-clock leases. A crashed explorer therefore
// cannot leave the head CLFs or the vision-CBF suppression latched forever.
std::atomic<bool> g_explorer_requests_head{false};
std::atomic<int64_t> g_explorer_heartbeat_ns{0};
std::atomic<int64_t> g_head_target_heartbeat_ns{0};
std::mutex g_head_target_mutex;
Eigen::Vector3d g_head_target_position = Eigen::Vector3d::Zero();
Eigen::Matrix3d g_head_target_rotation = Eigen::Matrix3d::Identity();
std::string g_head_tracking_world_frame = "base_footprint";

double g_head_clf_gamma_pos = 2.0;
double g_head_clf_gamma_rot = 2.0;
double g_head_position_error_saturation = 0.20;
double g_head_orientation_error_saturation = 0.35;
double g_head_slack_weight_pos = 10000.0;
double g_head_slack_weight_rot = 5000.0;
double g_head_lease_seconds = 1.0;

rclcpp::Subscription<std_msgs::msg::String>::SharedPtr g_head_owner_subscription;
rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr g_head_target_subscription;
rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr g_head_tracking_debug_publisher;

int64_t steadyNowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool leaseFresh(const std::atomic<int64_t>& heartbeat) {
    const int64_t lease_ns = static_cast<int64_t>(g_head_lease_seconds * 1.0e9);
    const int64_t age = steadyNowNs() - heartbeat.load();
    return age >= 0 && age < lease_ns;
}

bool explorerOwnsHead() {
    return g_explorer_requests_head.load() && leaseFresh(g_explorer_heartbeat_ns);
}

bool headTrackingActive() {
    return explorerOwnsHead() && leaseFresh(g_head_target_heartbeat_ns);
}

Eigen::Vector3d saturateError(
    const Eigen::Vector3d& error,
    double saturation)
{
    Eigen::Vector3d result;
    for (int i = 0; i < 3; ++i) {
        result(i) = std::tanh(error(i) / saturation) * saturation;
    }
    return result;
}
}  // namespace
''',
        'head-tracking state',
    )

    source = _replace_once(
        source,
        r'(    this->declare_parameter<double>\("vision_max_rate", 0\.3\);\n)',
        r'''\1
    // Temporary camera-viewpoint CLFs used by world_explorer.
    this->declare_parameter<std::string>("head_tracking_world_frame", "base_footprint");
    this->declare_parameter<double>("head_tracking_clf_gamma_pos", 2.0);
    this->declare_parameter<double>("head_tracking_clf_gamma_rot", 2.0);
    this->declare_parameter<double>("head_tracking_position_error_saturation", 0.20);
    this->declare_parameter<double>("head_tracking_orientation_error_saturation", 0.35);
    this->declare_parameter<double>("head_tracking_slack_weight_pos", 10000.0);
    this->declare_parameter<double>("head_tracking_slack_weight_rot", 5000.0);
    this->declare_parameter<double>("head_tracking_lease_seconds", 1.0);
''',
        'head-tracking parameter declarations',
    )

    source = _replace_once(
        source,
        r'(    vision_max_rate_ = this->get_parameter\("vision_max_rate"\)\.as_double\(\);\n)',
        r'''\1
    g_head_tracking_world_frame = this->get_parameter("head_tracking_world_frame").as_string();
    g_head_clf_gamma_pos = this->get_parameter("head_tracking_clf_gamma_pos").as_double();
    g_head_clf_gamma_rot = this->get_parameter("head_tracking_clf_gamma_rot").as_double();
    g_head_position_error_saturation =
        this->get_parameter("head_tracking_position_error_saturation").as_double();
    g_head_orientation_error_saturation =
        this->get_parameter("head_tracking_orientation_error_saturation").as_double();
    g_head_slack_weight_pos =
        this->get_parameter("head_tracking_slack_weight_pos").as_double();
    g_head_slack_weight_rot =
        this->get_parameter("head_tracking_slack_weight_rot").as_double();
    g_head_lease_seconds = this->get_parameter("head_tracking_lease_seconds").as_double();
    if (g_head_tracking_world_frame.empty() || g_head_clf_gamma_pos <= 0.0 ||
        g_head_clf_gamma_rot <= 0.0 || g_head_position_error_saturation <= 0.0 ||
        g_head_orientation_error_saturation <= 0.0 ||
        g_head_slack_weight_pos <= 0.0 || g_head_slack_weight_rot <= 0.0 ||
        g_head_lease_seconds <= 0.0) {
        throw std::runtime_error(
            "Head-CLF frame must be non-empty and all gains, saturation values, "
            "slack weights and lease values must be positive.");
    }
    RCLCPP_INFO(this->get_logger(),
        "QP head CLFs: target=/qp/head_tracking/target frame=%s, "
        "gamma=[%.2f, %.2f], saturation=[%.3f m, %.3f rad], "
        "slack_weights=[%.1f, %.1f]",
        g_head_tracking_world_frame.c_str(), g_head_clf_gamma_pos,
        g_head_clf_gamma_rot, g_head_position_error_saturation,
        g_head_orientation_error_saturation, g_head_slack_weight_pos,
        g_head_slack_weight_rot);
''',
        'head-tracking parameter reads',
    )

    source = _replace_once(
        source,
        r'''    // --- INJECT CUSTOM OPTICAL FRAME ---
    if \(use_vision_\) \{
        if \(!model_\.existFrame\(camera_link_name\)\) \{
            injectFrameWithRotation\(
                camera_mount_parent_frame,
                camera_link_name,
                camera_mount_translation,
                camera_mount_quaternion\.toRotationMatrix\(\)
            \);
        \}
        if \(!model_\.existFrame\(camera_optical_frame_name\)\) \{
            injectFrame\(camera_link_name, camera_optical_frame_name, optical_translation, optical_rpy\);
        \}
    \}
''',
        '''    // The optical frame is required by both vision CBFs and head CLFs,
    // therefore it must exist even when use_vision=false.
    if (!model_.existFrame(camera_link_name)) {
        injectFrameWithRotation(
            camera_mount_parent_frame,
            camera_link_name,
            camera_mount_translation,
            camera_mount_quaternion.toRotationMatrix()
        );
    }
    if (!model_.existFrame(camera_optical_frame_name)) {
        injectFrame(camera_link_name, camera_optical_frame_name, optical_translation, optical_rpy);
    }
''',
        'unconditional optical-frame injection',
    )

    source = _replace_once(
        source,
        r'''    if \(use_vision_\) \{
        ee_opt_id_ = model_\.getFrameId\(camera_optical_frame_name\);
    \}
''',
        '''    ee_opt_id_ = model_.getFrameId(camera_optical_frame_name);
''',
        'optical-frame id initialization',
    )

    source = _replace_once(
        source,
        r'(    joint_sub_ = this->create_subscription<sensor_msgs::msg::JointState>\(\n        "/joint_states", 10, std::bind\(&QPControllerNode::jointStateCallback, this, std::placeholders::_1\)\);\n)',
        r'''\1
    g_head_owner_subscription = this->create_subscription<std_msgs::msg::String>(
        "/perception/head_control_owner", 10,
        [this](const std_msgs::msg::String::SharedPtr msg) {
            g_explorer_requests_head.store(msg->data == "EXPLORING");
            g_explorer_heartbeat_ns.store(steadyNowNs());
        });

    g_head_target_subscription = this->create_subscription<geometry_msgs::msg::PoseStamped>(
        "/qp/head_tracking/target", 10,
        [this](const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
            if (!msg->header.frame_id.empty() &&
                msg->header.frame_id != g_head_tracking_world_frame) {
                RCLCPP_ERROR(this->get_logger(),
                    "Rejected head target in frame '%s'; expected '%s'.",
                    msg->header.frame_id.c_str(), g_head_tracking_world_frame.c_str());
                return;
            }
            const auto& p = msg->pose.position;
            const auto& o = msg->pose.orientation;
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
                !std::isfinite(o.x) || !std::isfinite(o.y) ||
                !std::isfinite(o.z) || !std::isfinite(o.w)) {
                RCLCPP_ERROR(this->get_logger(), "Rejected non-finite head target.");
                return;
            }
            Eigen::Quaterniond quaternion(o.w, o.x, o.y, o.z);
            if (quaternion.norm() <= 1.0e-9) {
                RCLCPP_ERROR(this->get_logger(), "Rejected zero-norm head target quaternion.");
                return;
            }
            quaternion.normalize();
            {
                std::lock_guard<std::mutex> lock(g_head_target_mutex);
                g_head_target_position = Eigen::Vector3d(p.x, p.y, p.z);
                g_head_target_rotation = quaternion.toRotationMatrix();
            }
            g_head_target_heartbeat_ns.store(steadyNowNs());
        });
''',
        'head owner and target subscriptions',
    )

    source = _replace_once(
        source,
        r'(    freq_qp_pub_ = this->create_publisher<std_msgs::msg::Float64>\("/qp_debug/freq_qp", 10\);\n)',
        r'''\1    g_head_tracking_debug_publisher = this->create_publisher<std_msgs::msg::Float64MultiArray>(
        "/qp_debug/head_tracking", 10);
''',
        'head-tracking debug publisher',
    )

    source = _replace_once(
        source,
        r'''    MX delta_vis = MX::sym\("delta_vis", 2\); 
    MX x_opt = vertcat\(u, delta_pos_left, delta_rot_left, delta_pos_right, delta_rot_right, delta_vis\); 
''',
        '''    MX delta_vis = MX::sym("delta_vis", 2);
    MX delta_head_pos = MX::sym("delta_head_pos", 1);
    MX delta_head_rot = MX::sym("delta_head_rot", 1);
    MX x_opt = vertcat(
        u,
        delta_pos_left, delta_rot_left, delta_pos_right, delta_rot_right,
        delta_vis,
        delta_head_pos, delta_head_rot);
''',
        'head CLF slack decision variables',
    )

    source = _replace_once(
        source,
        r'(    MX alpha_joints = MX::sym\("alpha_joints", 1\); \n)',
        r'''\1    MX J_head_clf_sym = MX::sym("J_head_clf", 6, n_dof_);
    MX e_head_clf_sym = MX::sym("e_head_clf", 6);
    MX lambda_head_pos_sym = MX::sym("lambda_head_pos", 1);
    MX lambda_head_rot_sym = MX::sym("lambda_head_rot", 1);
    MX head_tracking_activation_sym = MX::sym("head_tracking_activation", 1);
''',
        'head CLF solver symbols',
    )

    source = _replace_once(
        source,
        r'''(    MX obj = 0\.5 \* weight_vel \* mtimes\(u\.T\(\), mtimes\(W_vel, u\)\)  
           \+ 0\.5 \* weight_posture \* mtimes\(\(u - u_posture_ref\)\.T\(\), \(u - u_posture_ref\)\) 
           \+ 0\.5 \* weight_slack_pos \* \(pow\(delta_pos_left, 2\) \+ pow\(delta_pos_right, 2\)\)
           \+ 0\.5 \* weight_slack_rot \* \(pow\(delta_rot_left, 2\) \+ pow\(delta_rot_right, 2\)\)
           \+ 0\.5 \* weight_vis_slack \* mtimes\(delta_vis\.T\(\), delta_vis\)
           \+ 0\.5 \* weight_damping \* mtimes\(\(u - u_previous_cmd\)\.T\(\), \(u - u_previous_cmd\)\);)
''',
        r'''\1
    obj += 0.5 * g_head_slack_weight_pos * pow(delta_head_pos, 2)
         + 0.5 * g_head_slack_weight_rot * pow(delta_head_rot, 2);
''',
        'head CLF slack cost',
    )

    source = _replace_once(
        source,
        r'(    // Bounds for 4 CLF slacks \(delta >= 0\)\n)',
        r'''    // E. Camera optical-frame CLFs. Error convention matches the hand
    // CLFs: current minus desired, so V_dot = e^T J u for a static target.
    MX e_head_pos = e_head_clf_sym(casadi::Slice(0, 3));
    MX e_head_rot = e_head_clf_sym(casadi::Slice(3, 6));
    MX J_head_pos = J_head_clf_sym(
        casadi::Slice(0, 3), casadi::Slice(0, n_dof_));
    MX J_head_rot = J_head_clf_sym(
        casadi::Slice(3, 6), casadi::Slice(0, n_dof_));

    MX V_head_pos = 0.5 * mtimes(e_head_pos.T(), e_head_pos);
    MX V_dot_head_pos = mtimes(e_head_pos.T(), mtimes(J_head_pos, u));
    g.push_back(
        head_tracking_activation_sym *
            (V_dot_head_pos +
             gamma_clf(lambda_head_pos_sym, V_head_pos, clf_k_gamma2_pos_))
        - delta_head_pos);
    lbg_values.push_back(-inf);
    ubg_values.push_back(0.0);

    MX V_head_rot = 0.5 * mtimes(e_head_rot.T(), e_head_rot);
    MX V_dot_head_rot = mtimes(e_head_rot.T(), mtimes(J_head_rot, u));
    g.push_back(
        head_tracking_activation_sym *
            (V_dot_head_rot +
             gamma_clf(lambda_head_rot_sym, V_head_rot, clf_k_gamma2_rot_))
        - delta_head_rot);
    lbg_values.push_back(-inf);
    ubg_values.push_back(0.0);

\1''',
        'head CLF constraints',
    )

    source = _replace_once(
        source,
        r'''(    // Bounds for 2 vision CBF slacks \(delta_vis >= 0\)
    for \(int i = 0; i < delta_vis\.numel\(\); \+\+i\) \{
        lbx_values\.push_back\(0\.0\); 
        ubx_values\.push_back\(inf\);
    \}
)''',
        r'''\1
    // Bounds for the two head CLF slacks.
    lbx_values.push_back(0.0);
    ubx_values.push_back(inf);
    lbx_values.push_back(0.0);
    ubx_values.push_back(inf);
''',
        'head CLF slack bounds',
    )

    source = _replace_once(
        source,
        r'(                       u_previous_cmd,\n)(                       reshape\(A_vis_left_sym, n_dof_, 1\),)',
        r'''\1                       reshape(J_head_clf_sym, 6*n_dof_, 1),
                       e_head_clf_sym,
                       lambda_head_pos_sym,
                       lambda_head_rot_sym,
                       head_tracking_activation_sym,
\2''',
        'head CLF solver parameter vector',
    )

    source = _replace_once(
        source,
        r'(    // ==============================================================================\n    // VISION CONSTRAINT COMPUTATION\n    // ==============================================================================\n)',
        r'''    // ======================================================================
    // CAMERA OPTICAL-FRAME CLF TRACKING
    // ======================================================================
    const bool explorer_owns_head = explorerOwnsHead();
    const bool head_tracking_active = headTrackingActive();
    Eigen::MatrixXd J_head_clf = Eigen::MatrixXd::Zero(6, n_dof_);
    Eigen::VectorXd e_head_clf = Eigen::VectorXd::Zero(6);
    double head_tracking_activation = 0.0;
    double head_position_error_norm = 0.0;
    double head_orientation_error_norm = 0.0;

    if (head_tracking_active) {
        Eigen::Vector3d target_position;
        Eigen::Matrix3d target_rotation;
        {
            std::lock_guard<std::mutex> lock(g_head_target_mutex);
            target_position = g_head_target_position;
            target_rotation = g_head_target_rotation;
        }

        Eigen::MatrixXd J_head_full = Eigen::MatrixXd::Zero(6, model_.nv);
        pinocchio::getFrameJacobian(
            model_, data_, ee_opt_id_, pinocchio::LOCAL_WORLD_ALIGNED, J_head_full);
        for (size_t i = 0; i < head_arm_indices_v_.size(); ++i) {
            J_head_clf.col(i) = J_head_full.col(head_arm_indices_v_[i]);
        }

        const Eigen::Vector3d current_position = data_.oMf[ee_opt_id_].translation();
        const Eigen::Matrix3d current_rotation = data_.oMf[ee_opt_id_].rotation();
        const Eigen::Vector3d raw_position_error =
            current_position - target_position;
        const Eigen::Vector3d raw_orientation_error =
            pinocchio::log3(current_rotation * target_rotation.transpose());

        head_position_error_norm = raw_position_error.norm();
        head_orientation_error_norm = raw_orientation_error.norm();
        e_head_clf.head<3>() = saturateError(
            raw_position_error, g_head_position_error_saturation);
        e_head_clf.tail<3>() = saturateError(
            raw_orientation_error, g_head_orientation_error_saturation);
        head_tracking_activation = 1.0;
    }

\1''',
        'head CLF runtime computation',
    )

    source = _replace_once(
        source,
        r'    if \(use_vision_ && camera_info_received_\) \{',
        '    if (use_vision_ && camera_info_received_ && !head_tracking_active) {',
        'vision-CBF suppression condition',
    )

    source = _replace_once(
        source,
        r'''    \} else \{
        RCLCPP_WARN_THROTTLE\(this->get_logger\(\), \*this->get_clock\(\), 2000, 
            "\[VISION DEBUG\] Camera info NOT received\. Vision constraints inactive!"\);
        A_vis_left_joint\.setZero\(\);
        A_vis_right_joint\.setZero\(\);
        b_vis_left_active = 0\.0;
        b_vis_right_active = 0\.0;
    \}
''',
        '''    } else {
        if (use_vision_ && !head_tracking_active && !camera_info_received_) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                "[VISION DEBUG] Camera info NOT received. Vision constraints inactive!");
        }
        // Zero A and b make both soft vision-CBF rows vacuous. This is mandatory
        // whenever the head CLF activation is one, including viewpoint settling.
        A_vis_left_joint.setZero();
        A_vis_right_joint.setZero();
        b_vis_left_active = 0.0;
        b_vis_right_active = 0.0;
    }
''',
        'vision-CBF inactive branch',
    )

    source = _replace_once(
        source,
        r'(    // E\. Vision CBF Params\n)',
        r'''    // E. Head CLF parameters (column-major Jacobian).
    for (int c = 0; c < n_dof_; ++c) {
        for (int r = 0; r < 6; ++r) {
            p_values.push_back(J_head_clf(r, c));
        }
    }
    for (int i = 0; i < 6; ++i) p_values.push_back(e_head_clf(i));
    p_values.push_back(g_head_clf_gamma_pos);
    p_values.push_back(g_head_clf_gamma_rot);
    p_values.push_back(head_tracking_activation);

    RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
        "Head CLF: active=%.0f pos_err=%.4f m rot_err=%.4f rad; vision CBF=%s",
        head_tracking_activation, head_position_error_norm,
        head_orientation_error_norm,
        (use_vision_ && camera_info_received_ && !head_tracking_active)
            ? "ACTIVE" : "INACTIVE");

\1''',
        'head CLF runtime parameter packing',
    )

    source = _replace_once(
        source,
        r'''(        // Extract 2 Vision slacks
        Eigen::VectorXd current_delta_vis\(2\);
        current_delta_vis\(0\) = sol\[n_dof_ \+ 4\]; // Vis Left
        current_delta_vis\(1\) = sol\[n_dof_ \+ 5\]; // Vis Right
)''',
        r'''\1
        // Head CLF slacks are appended after the existing arm and vision slacks,
        // preserving all legacy indices.
        const double current_head_slack_pos = sol[n_dof_ + 6];
        const double current_head_slack_rot = sol[n_dof_ + 7];

        if (g_head_tracking_debug_publisher) {
            std_msgs::msg::Float64MultiArray head_debug;
            head_debug.data = {
                head_tracking_activation,
                head_position_error_norm,
                head_orientation_error_norm,
                current_head_slack_pos,
                current_head_slack_rot,
                explorer_owns_head ? 1.0 : 0.0,
                (use_vision_ && camera_info_received_ && !head_tracking_active)
                    ? 1.0 : 0.0};
            g_head_tracking_debug_publisher->publish(head_debug);
        }
''',
        'head CLF slack extraction and diagnostics',
    )

    # The QP remains the sole head joint-command producer. Every original head
    # publish site must therefore remain untouched.
    if 'if (!explorerOwnsHead()) cmd_pub_head->publish(' in source:
        raise RuntimeError('Legacy head-publisher suppression is still present')
    return source


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    corrected = patch_qp_source(args.input.read_text(encoding='utf-8'))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(corrected, encoding='utf-8')


if __name__ == '__main__':
    main()
