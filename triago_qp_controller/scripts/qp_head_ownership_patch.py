#!/usr/bin/env python3
"""Generate qp_controller.cpp with soft camera-viewpoint tracking.

The generated controller keeps the head joint-velocity controller active and adds
an optional Cartesian soft objective for the camera optical frame. The objective
is activated by two fresh explorer heartbeats:

* ``/perception/head_control_owner`` must report ``EXPLORING``;
* ``/qp/head_tracking/target`` must provide a recent world-frame optical pose.

While the explorer owns the head, the two vision-CBF rows are forced inactive.
Collision CBFs, joint limits, arm CLFs, velocity bounds and the hard CBF safety
gate remain unchanged. If either heartbeat expires, the head objective is
removed automatically and normal QP behaviour is restored.
"""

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
#include <algorithm>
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
// cannot leave the head objective or the vision-CBF suppression latched forever.
std::atomic<bool> g_explorer_requests_head{false};
std::atomic<int64_t> g_explorer_heartbeat_ns{0};
std::atomic<int64_t> g_head_target_heartbeat_ns{0};
std::mutex g_head_target_mutex;
Eigen::Vector3d g_head_target_position = Eigen::Vector3d::Zero();
Eigen::Matrix3d g_head_target_rotation = Eigen::Matrix3d::Identity();
std::string g_head_tracking_world_frame = "base_footprint";

double g_head_position_gain = 1.2;
double g_head_orientation_gain = 1.5;
double g_head_max_linear_velocity = 0.04;
double g_head_max_angular_velocity = 0.15;
double g_head_position_weight = 100.0;
double g_head_orientation_weight = 30.0;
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

Eigen::Vector3d clampVectorNorm(const Eigen::Vector3d& value, double maximum) {
    const double norm = value.norm();
    if (norm <= maximum || norm <= 1.0e-12) return value;
    return value * (maximum / norm);
}
}  // namespace
''',
        'head-tracking state',
    )

    source = _replace_once(
        source,
        r'(    this->declare_parameter<double>\("vision_max_rate", 0\.3\);\n)',
        r'''\1
    // Temporary soft camera-viewpoint objective used by world_explorer.
    this->declare_parameter<std::string>("head_tracking_world_frame", "base_footprint");
    this->declare_parameter<double>("head_tracking_position_gain", 1.2);
    this->declare_parameter<double>("head_tracking_orientation_gain", 1.5);
    this->declare_parameter<double>("head_tracking_max_linear_velocity", 0.04);
    this->declare_parameter<double>("head_tracking_max_angular_velocity", 0.15);
    this->declare_parameter<double>("head_tracking_position_weight", 100.0);
    this->declare_parameter<double>("head_tracking_orientation_weight", 30.0);
    this->declare_parameter<double>("head_tracking_lease_seconds", 1.0);
''',
        'head-tracking parameter declarations',
    )

    source = _replace_once(
        source,
        r'(    vision_max_rate_ = this->get_parameter\("vision_max_rate"\)\.as_double\(\);\n)',
        r'''\1
    g_head_tracking_world_frame = this->get_parameter("head_tracking_world_frame").as_string();
    g_head_position_gain = this->get_parameter("head_tracking_position_gain").as_double();
    g_head_orientation_gain = this->get_parameter("head_tracking_orientation_gain").as_double();
    g_head_max_linear_velocity = this->get_parameter("head_tracking_max_linear_velocity").as_double();
    g_head_max_angular_velocity = this->get_parameter("head_tracking_max_angular_velocity").as_double();
    g_head_position_weight = this->get_parameter("head_tracking_position_weight").as_double();
    g_head_orientation_weight = this->get_parameter("head_tracking_orientation_weight").as_double();
    g_head_lease_seconds = this->get_parameter("head_tracking_lease_seconds").as_double();
    if (g_head_tracking_world_frame.empty() || g_head_position_gain <= 0.0 ||
        g_head_orientation_gain <= 0.0 || g_head_max_linear_velocity <= 0.0 ||
        g_head_max_angular_velocity <= 0.0 || g_head_position_weight <= 0.0 ||
        g_head_orientation_weight <= 0.0 || g_head_lease_seconds <= 0.0) {
        throw std::runtime_error("Head-tracking frame must be non-empty and all gains, limits, weights and lease values must be positive.");
    }
    RCLCPP_INFO(this->get_logger(),
        "QP head tracking: target=/qp/head_tracking/target frame=%s, weights=[%.1f, %.1f], limits=[%.3f m/s, %.3f rad/s]",
        g_head_tracking_world_frame.c_str(), g_head_position_weight,
        g_head_orientation_weight, g_head_max_linear_velocity,
        g_head_max_angular_velocity);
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
        '''    // The optical frame is required by both vision CBFs and head tracking,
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
        r'(    MX alpha_joints = MX::sym\("alpha_joints", 1\); \n)',
        r'''\1    MX J_head_tracking_sym = MX::sym("J_head_tracking", 6, n_dof_);
    MX v_head_tracking_sym = MX::sym("v_head_tracking", 6);
    MX head_tracking_activation_sym = MX::sym("head_tracking_activation", 1);
''',
        'head-tracking solver symbols',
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

    // Soft optical-frame tracking. The scalar activation is a runtime parameter,
    // so enabling/disabling the task does not rebuild or structurally change the QP.
    std::vector<double> head_tracking_weight_values = {
        g_head_position_weight, g_head_position_weight, g_head_position_weight,
        g_head_orientation_weight, g_head_orientation_weight, g_head_orientation_weight};
    MX W_head_tracking = MX::diag(head_tracking_weight_values);
    MX head_tracking_residual = mtimes(J_head_tracking_sym, u) - v_head_tracking_sym;
    obj += 0.5 * head_tracking_activation_sym *
        mtimes(head_tracking_residual.T(), mtimes(W_head_tracking, head_tracking_residual));
''',
        'head-tracking soft objective',
    )

    source = _replace_once(
        source,
        r'(                       u_previous_cmd,\n)(                       reshape\(A_vis_left_sym, n_dof_, 1\),)',
        r'''\1                       reshape(J_head_tracking_sym, 6*n_dof_, 1),
                       v_head_tracking_sym,
                       head_tracking_activation_sym,
\2''',
        'head-tracking solver parameter vector',
    )

    source = _replace_once(
        source,
        r'(    // ==============================================================================\n    // VISION CONSTRAINT COMPUTATION\n    // ==============================================================================\n)',
        r'''    // ======================================================================
    // SOFT CAMERA-VIEWPOINT TRACKING
    // ======================================================================
    const bool explorer_owns_head = explorerOwnsHead();
    const bool head_tracking_active = headTrackingActive();
    Eigen::MatrixXd J_head_tracking = Eigen::MatrixXd::Zero(6, n_dof_);
    Eigen::VectorXd v_head_tracking = Eigen::VectorXd::Zero(6);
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
            J_head_tracking.col(i) = J_head_full.col(head_arm_indices_v_[i]);
        }

        const Eigen::Vector3d current_position = data_.oMf[ee_opt_id_].translation();
        const Eigen::Matrix3d current_rotation = data_.oMf[ee_opt_id_].rotation();
        const Eigen::Vector3d position_error = target_position - current_position;
        const Eigen::Vector3d orientation_error =
            pinocchio::log3(target_rotation * current_rotation.transpose());
        head_position_error_norm = position_error.norm();
        head_orientation_error_norm = orientation_error.norm();

        v_head_tracking.head<3>() = clampVectorNorm(
            g_head_position_gain * position_error, g_head_max_linear_velocity);
        v_head_tracking.tail<3>() = clampVectorNorm(
            g_head_orientation_gain * orientation_error, g_head_max_angular_velocity);
        head_tracking_activation = 1.0;
    }

\1''',
        'head-tracking runtime computation',
    )

    source = _replace_once(
        source,
        r'    if \(use_vision_ && camera_info_received_\) \{',
        '    if (use_vision_ && camera_info_received_ && !explorer_owns_head) {',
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
        if (use_vision_ && !explorer_owns_head && !camera_info_received_) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                "[VISION DEBUG] Camera info NOT received. Vision constraints inactive!");
        }
        // Zero A and b make both soft vision-CBF rows vacuous. This is mandatory
        // for the complete duration of explorer head ownership, including settling.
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
        r'''    // E. Soft head-tracking objective parameters (column-major Jacobian).
    for (int c = 0; c < n_dof_; ++c) {
        for (int r = 0; r < 6; ++r) {
            p_values.push_back(J_head_tracking(r, c));
        }
    }
    for (int i = 0; i < 6; ++i) p_values.push_back(v_head_tracking(i));
    p_values.push_back(head_tracking_activation);

    if (g_head_tracking_debug_publisher) {
        std_msgs::msg::Float64MultiArray head_debug;
        head_debug.data = {
            head_tracking_activation,
            head_position_error_norm,
            head_orientation_error_norm,
            explorer_owns_head ? 1.0 : 0.0,
            (use_vision_ && camera_info_received_ && !explorer_owns_head) ? 1.0 : 0.0};
        g_head_tracking_debug_publisher->publish(head_debug);
    }
    RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
        "Head tracking: active=%.0f pos_err=%.4f m rot_err=%.4f rad; vision CBF=%s",
        head_tracking_activation, head_position_error_norm,
        head_orientation_error_norm,
        (use_vision_ && camera_info_received_ && !explorer_owns_head) ? "ACTIVE" : "INACTIVE");

\1''',
        'head-tracking runtime parameter packing',
    )

    # Unlike the old ownership patch, QP remains the sole head joint-command
    # producer. Every original head publish site must therefore remain untouched.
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
