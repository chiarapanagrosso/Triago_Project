#ifndef HAPTION_FORCE_MANAGER_CLUTCH_SHARED_AUTONOMY_STRATEGY_HPP_
#define HAPTION_FORCE_MANAGER_CLUTCH_SHARED_AUTONOMY_STRATEGY_HPP_

// clutch_shared_autonomy_strategy.hpp
//
// ClutchSharedAutonomyStrategy is the NEW canonical composite strategy for
// all four clutch shared-autonomy experimental conditions (C, CF, CB, CFB).
// See CONTEXT.md for the full architecture rationale; this header is the
// direct implementation of handoff Sections 4, 6 (Points 9-19), and the
// reference pseudocode in Section 13.
//
// W_external = W_sync + (guidance_enabled && guidance fresh ? W_guide : 0)
//
// There is exactly ONE modality branch in compute_feedback_force(): whether
// explicit guidance is enabled AND fresh. There is NO blending_enabled
// branch anywhere in this file -- B is reflected automatically because
// W_sync's executed-reference input (/qp/target_state/<arm>) is whatever the
// arbitrator currently publishes there (human-only or blended); this
// strategy never reads the arbitrator's blend decision directly.
//
//   W_sync reference input  : /qp/target_state/<arm>   (executed QP reference)
//   W_sync actual input     : /qp_debug/ee_real         (actual robot EE)
//   W_guide operator anchor : /teleop/target_state/<arm> (RAW operator target,
//                              NEVER the executed/blended reference -- see
//                              CONTEXT.md invariant 4)
//   W_guide target input    : /arbitrator/guidance_target/<arm>
//   W_guide covariance scale: /arbitrator/guidance_stiffness_scale_lin, _ang
//   W_guide authority scale : /arbitrator/alpha_lin, _ang (optional, off by
//                              default -- see feedback.clutch_shared_autonomy
//                              .guidance.use_authority_scaling)
//
// Fail-safe behavior (handoff Point 15):
//   * stale/missing actual state OR executed reference -> zero external
//     wrench (matches every other strategy's "invalid state -> zero"
//     convention).
//   * stale/missing guidance input (operator anchor or guidance target) ->
//     degrade to sync-only (W_guide is simply not added); NEVER zero all
//     feedback just because guidance is unavailable.
//
// This strategy publishes to virtuose/external_force_cmd (via
// HapticStrategyBase) ONLY. It never publishes directly to
// virtuose/force_cmd -- that remains the sole responsibility of
// force_router_node.cpp.

#include "haption_force_manager/components/guidance_feedback_component.hpp"
#include "haption_force_manager/components/sync_feedback_component.hpp"
#include "haption_force_manager/haption_strategy_base.hpp"
#include "haption_force_manager/ros_conversions.hpp"
#include "triago_qp_msgs/msg/qp_state.hpp"
#include "triago_qp_msgs/msg/qp_target.hpp"
#include <algorithm>
#include <geometry_msgs/msg/vector3.hpp>
#include <geometry_msgs/msg/wrench_stamped.hpp>
#include <std_msgs/msg/float64.hpp>

namespace haption_force_manager {

class ClutchSharedAutonomyStrategy final : public HapticStrategyBase {
public:
    explicit ClutchSharedAutonomyStrategy(const rclcpp::NodeOptions & options)
    : HapticStrategyBase(options) {
        // --- W_sync configuration (handoff Point 20 defaults) ---
        SyncFeedbackConfig sync_config;
        sync_config.linear_stiffness = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.sync.linear_stiffness_n_per_m", 30.0);
        sync_config.linear_damping = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.sync.linear_damping_ns_per_m", 0.0);
        sync_config.angular_stiffness = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.sync.angular_stiffness_nm_per_rad", 1.0);
        sync_config.angular_damping = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.sync.angular_damping_nms_per_rad", 0.0);
        sync_config.enable_torque = declare_parameter<bool>(
            "feedback.clutch_shared_autonomy.sync.enable_torque", false);
        sync_component_ = SyncFeedbackComponent(sync_config);

        // --- W_guide configuration (handoff Point 20 defaults) ---
        GuidanceFeedbackConfig guidance_config;
        guidance_config.linear_stiffness = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.linear_stiffness_n_per_m", 30.0);
        guidance_config.linear_damping = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.linear_damping_ns_per_m", 3.0);
        guidance_config.angular_stiffness = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.angular_stiffness_nm_per_rad", 0.3);
        guidance_config.angular_damping = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.angular_damping_nms_per_rad", 0.1);
        guidance_config.max_position_error = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.max_position_error_m", 0.05);
        guidance_config.max_orientation_error = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.max_orientation_error_rad", 0.20);
        guidance_config.max_force = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.max_force_n", 4.0);
        guidance_config.max_torque = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.max_torque_nm", 0.15);
        guidance_config.lpf_alpha = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.lpf_alpha", 0.15);
        guidance_config.enable_torque = declare_parameter<bool>(
            "feedback.clutch_shared_autonomy.guidance.enable_torque", false);
        guidance_config.use_covariance_scaling = declare_parameter<bool>(
            "feedback.clutch_shared_autonomy.guidance.use_covariance_scaling", true);
        guidance_config.use_authority_scaling = declare_parameter<bool>(
            "feedback.clutch_shared_autonomy.guidance.use_authority_scaling", false);
        guidance_component_ = GuidanceFeedbackComponent(guidance_config);

        guidance_enabled_ = declare_parameter<bool>(
            "feedback.clutch_shared_autonomy.guidance_enabled", false);
        input_timeout_s_ = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.input_timeout_s", 0.25);
        guidance_timeout_s_ = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance_timeout_s", 0.25);

        // --- W_sync subscriptions: executed QP reference + actual robot EE ---
        left_executed_ref_sub_ = create_subscription<triago_qp_msgs::msg::QpTarget>(
            declare_parameter<std::string>("feedback.topics.target_left", "qp/target_state/left"),
            10, [this](const triago_qp_msgs::msg::QpTarget::SharedPtr m) {
                std::lock_guard<std::mutex> lock(data_mutex_);
                left_.executed_reference = from_qp_target(*m);
                left_.executed_reference_stamp = now();
            });
        right_executed_ref_sub_ = create_subscription<triago_qp_msgs::msg::QpTarget>(
            declare_parameter<std::string>("feedback.topics.target_right", "qp/target_state/right"),
            10, [this](const triago_qp_msgs::msg::QpTarget::SharedPtr m) {
                std::lock_guard<std::mutex> lock(data_mutex_);
                right_.executed_reference = from_qp_target(*m);
                right_.executed_reference_stamp = now();
            });
        state_sub_ = create_subscription<triago_qp_msgs::msg::QpState>(
            declare_parameter<std::string>("feedback.topics.qp_state", "qp_debug/ee_real"),
            10, [this](const triago_qp_msgs::msg::QpState::SharedPtr m) {
                std::lock_guard<std::mutex> lock(data_mutex_);
                left_.actual = from_qp_pose_twist(m->ee_pose_left, m->ee_twist_left);
                right_.actual = from_qp_pose_twist(m->ee_pose_right, m->ee_twist_right);
                const auto stamp = now();
                left_.actual_stamp = stamp;
                right_.actual_stamp = stamp;
            });

        // --- W_guide subscriptions: RAW operator target (NEVER the executed
        // reference -- see the header comment / CONTEXT.md invariant 4) ---
        left_operator_sub_ = create_subscription<triago_qp_msgs::msg::QpTarget>(
            declare_parameter<std::string>(
                "feedback.topics.teleop_target_left", "/teleop/target_state/left"),
            10, [this](const triago_qp_msgs::msg::QpTarget::SharedPtr m) {
                std::lock_guard<std::mutex> lock(data_mutex_);
                left_.operator_state = from_qp_target(*m);
                left_.operator_stamp = now();
            });
        right_operator_sub_ = create_subscription<triago_qp_msgs::msg::QpTarget>(
            declare_parameter<std::string>(
                "feedback.topics.teleop_target_right", "/teleop/target_state/right"),
            10, [this](const triago_qp_msgs::msg::QpTarget::SharedPtr m) {
                std::lock_guard<std::mutex> lock(data_mutex_);
                right_.operator_state = from_qp_target(*m);
                right_.operator_stamp = now();
            });
        left_guidance_target_sub_ = create_subscription<triago_qp_msgs::msg::QpTarget>(
            declare_parameter<std::string>(
                "feedback.topics.guidance_target_left", "/arbitrator/guidance_target/left"),
            10, [this](const triago_qp_msgs::msg::QpTarget::SharedPtr m) {
                std::lock_guard<std::mutex> lock(data_mutex_);
                left_.guidance_target = from_qp_target(*m);
                left_.guidance_target_stamp = now();
            });
        right_guidance_target_sub_ = create_subscription<triago_qp_msgs::msg::QpTarget>(
            declare_parameter<std::string>(
                "feedback.topics.guidance_target_right", "/arbitrator/guidance_target/right"),
            10, [this](const triago_qp_msgs::msg::QpTarget::SharedPtr m) {
                std::lock_guard<std::mutex> lock(data_mutex_);
                right_.guidance_target = from_qp_target(*m);
                right_.guidance_target_stamp = now();
            });

        // --- Per-axis covariance stiffness scale (shared across both arms,
        // matching TrajectoryGuidanceStrategy's existing convention) ---
        stiffness_scale_lin_sub_ = create_subscription<geometry_msgs::msg::Vector3>(
            declare_parameter<std::string>(
                "feedback.topics.guidance_stiffness_scale_lin",
                "/arbitrator/guidance_stiffness_scale_lin"),
            10, [this](const geometry_msgs::msg::Vector3::SharedPtr m) {
                stiffness_scale_linear_ = {clamp01(m->x), clamp01(m->y), clamp01(m->z)};
            });
        stiffness_scale_ang_sub_ = create_subscription<geometry_msgs::msg::Vector3>(
            declare_parameter<std::string>(
                "feedback.topics.guidance_stiffness_scale_ang",
                "/arbitrator/guidance_stiffness_scale_ang"),
            10, [this](const geometry_msgs::msg::Vector3::SharedPtr m) {
                stiffness_scale_angular_ = {clamp01(m->x), clamp01(m->y), clamp01(m->z)};
            });

        // --- Optional authority scaling (off by default -- handoff Point 14) ---
        alpha_lin_sub_ = create_subscription<std_msgs::msg::Float64>(
            "/arbitrator/alpha_lin", 10,
            [this](const std_msgs::msg::Float64::SharedPtr m) {
                authority_linear_.store(clamp01(m->data));
            });
        alpha_ang_sub_ = create_subscription<std_msgs::msg::Float64>(
            "/arbitrator/alpha_ang", 10,
            [this](const std_msgs::msg::Float64::SharedPtr m) {
                authority_angular_.store(clamp01(m->data));
            });

        // --- Debug publishers (handoff Point 23): robot-frame,
        // pre-Haption-transform wrenches, published with frame_id =
        // base_footprint, matching the rest of the Cartesian reference
        // architecture. ---
        debug_sync_pub_ = create_publisher<geometry_msgs::msg::WrenchStamped>(
            "/haption_force_manager/debug/sync_wrench", 10);
        debug_guidance_pub_ = create_publisher<geometry_msgs::msg::WrenchStamped>(
            "/haption_force_manager/debug/guidance_wrench", 10);
        debug_composed_pub_ = create_publisher<geometry_msgs::msg::WrenchStamped>(
            "/haption_force_manager/debug/composed_wrench", 10);
    }

protected:
    // Reference pseudocode: handoff Section 13. Exactly ONE modality branch
    // (guidance_ready): NO blending_enabled branch anywhere here.
    geometry_msgs::msg::Wrench compute_feedback_force() override {
        std::lock_guard<std::mutex> lock(data_mutex_);
        if (current_active_arm_ == ActiveArm::NONE) {
            guidance_component_.reset();
            return geometry_msgs::msg::Wrench{};
        }
        ArmData & arm = current_active_arm_ == ActiveArm::LEFT ? left_ : right_;

        if (!fresh(arm.actual_stamp, input_timeout_s_) ||
            !fresh(arm.executed_reference_stamp, input_timeout_s_)) {
            guidance_component_.reset();
            return geometry_msgs::msg::Wrench{};
        }

        const Wrench6d sync = sync_component_.compute(arm.executed_reference, arm.actual);

        Wrench6d guidance;
        const bool guidance_ready = guidance_enabled_
            && fresh(arm.operator_stamp, guidance_timeout_s_)
            && fresh(arm.guidance_target_stamp, guidance_timeout_s_);
        if (guidance_ready) {
            GuidanceInput input;
            input.target = arm.guidance_target;
            input.operator_state = arm.operator_state;
            input.stiffness_scale_linear = stiffness_scale_linear_;
            input.stiffness_scale_angular = stiffness_scale_angular_;
            input.authority_linear = authority_linear_.load();
            input.authority_angular = authority_angular_.load();
            guidance = guidance_component_.compute(input);
        } else {
            guidance_component_.reset();
        }

        Wrench6d total = sync;
        total += guidance;

        publish_debug(sync, guidance, total);

        return to_ros_wrench(total);
    }

private:
    struct ArmData {
        CartesianState executed_reference;
        rclcpp::Time executed_reference_stamp;
        CartesianState actual;
        rclcpp::Time actual_stamp;
        CartesianState operator_state;
        rclcpp::Time operator_stamp;
        CartesianState guidance_target;
        rclcpp::Time guidance_target_stamp;
    };

    static double clamp01(double v) { return std::max(0.0, std::min(1.0, v)); }

    // fresh(): true iff `stamp` was ever set AND the elapsed time since is
    // within `timeout_s`. Uses node-local receipt time (set via now() in the
    // subscription callbacks above), NOT the message's own header stamp, to
    // avoid incompatible remote clock assumptions across nodes/machines (see
    // handoff Point 15: "Use node-local receipt time as the primary
    // watchdog").
    bool fresh(const rclcpp::Time & stamp, double timeout_s) const {
        if (stamp.nanoseconds() == 0) return false;  // never received
        return (now() - stamp).seconds() <= timeout_s;
    }

    void publish_debug(const Wrench6d & sync, const Wrench6d & guidance, const Wrench6d & total) {
        const auto stamp = now();
        auto make_msg = [&stamp](const Wrench6d & w) {
            geometry_msgs::msg::WrenchStamped msg;
            msg.header.stamp = stamp;
            msg.header.frame_id = "base_footprint";
            msg.wrench = to_ros_wrench(w);
            return msg;
        };
        debug_sync_pub_->publish(make_msg(sync));
        debug_guidance_pub_->publish(make_msg(guidance));
        debug_composed_pub_->publish(make_msg(total));
    }

    SyncFeedbackComponent sync_component_;
    GuidanceFeedbackComponent guidance_component_;
    bool guidance_enabled_{false};
    double input_timeout_s_{0.25};
    double guidance_timeout_s_{0.25};

    Eigen::Vector3d stiffness_scale_linear_{Eigen::Vector3d::Ones()};
    Eigen::Vector3d stiffness_scale_angular_{Eigen::Vector3d::Ones()};
    std::atomic<double> authority_linear_{1.0};
    std::atomic<double> authority_angular_{1.0};

    ArmData left_, right_;

    rclcpp::Subscription<triago_qp_msgs::msg::QpTarget>::SharedPtr
        left_executed_ref_sub_, right_executed_ref_sub_;
    rclcpp::Subscription<triago_qp_msgs::msg::QpState>::SharedPtr state_sub_;
    rclcpp::Subscription<triago_qp_msgs::msg::QpTarget>::SharedPtr
        left_operator_sub_, right_operator_sub_;
    rclcpp::Subscription<triago_qp_msgs::msg::QpTarget>::SharedPtr
        left_guidance_target_sub_, right_guidance_target_sub_;
    rclcpp::Subscription<geometry_msgs::msg::Vector3>::SharedPtr
        stiffness_scale_lin_sub_, stiffness_scale_ang_sub_;
    rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr alpha_lin_sub_, alpha_ang_sub_;

    rclcpp::Publisher<geometry_msgs::msg::WrenchStamped>::SharedPtr
        debug_sync_pub_, debug_guidance_pub_, debug_composed_pub_;
};

}  // namespace haption_force_manager

#endif  // HAPTION_FORCE_MANAGER_CLUTCH_SHARED_AUTONOMY_STRATEGY_HPP_
