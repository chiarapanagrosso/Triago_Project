#ifndef HAPTION_FORCE_MANAGER_POSE_ERROR_STRATEGY_HPP_
#define HAPTION_FORCE_MANAGER_POSE_ERROR_STRATEGY_HPP_

// PoseErrorStrategy: virtual-spring feedback from the difference between the
// real and target end-effector pose.
//
// REFACTOR NOTE (see CONTEXT.md): this strategy is now a THIN WRAPPER around
// SyncFeedbackComponent -- the canonical W_sync implementation shared with
// the new ClutchSharedAutonomyStrategy. All subscriptions, topic names,
// parameter names, and public behavior are UNCHANGED from before the
// refactor. With SyncFeedbackConfig's default damping terms at zero (the
// component's own default), this produces numerically identical output to
// the pre-refactor implementation for the same gains -- this class is the
// designated regression anchor for W_sync (handoff Section 6, Point 6).
#include "haption_force_manager/components/sync_feedback_component.hpp"
#include "haption_force_manager/haption_strategy_base.hpp"
#include "haption_force_manager/ros_conversions.hpp"
#include "triago_qp_msgs/msg/qp_state.hpp"
#include "triago_qp_msgs/msg/qp_target.hpp"

namespace haption_force_manager {

class PoseErrorStrategy final : public HapticStrategyBase {
public:
    explicit PoseErrorStrategy(const rclcpp::NodeOptions & options)
    : HapticStrategyBase(options) {
        SyncFeedbackConfig config;
        config.linear_stiffness = declare_parameter<double>(
            "feedback.pose_error.linear_stiffness_n_per_m", 20.0);
        config.angular_stiffness = declare_parameter<double>(
            "feedback.pose_error.angular_stiffness_nm_per_rad", 1.0);
        // Damping stays at the component's zero default: pose_error never
        // exposed damping parameters pre-refactor, and introducing them here
        // would change legacy behavior. enable_torque also stays at the
        // component's default (true), matching pose_error's original
        // always-computed torque.
        sync_component_ = SyncFeedbackComponent(config);

        left_target_sub_ = create_subscription<triago_qp_msgs::msg::QpTarget>(
            declare_parameter<std::string>("feedback.topics.target_left", "qp/target_state/left"), 10,
            std::bind(&PoseErrorStrategy::left_target_callback, this, std::placeholders::_1));
        right_target_sub_ = create_subscription<triago_qp_msgs::msg::QpTarget>(
            declare_parameter<std::string>("feedback.topics.target_right", "qp/target_state/right"), 10,
            std::bind(&PoseErrorStrategy::right_target_callback, this, std::placeholders::_1));
        state_sub_ = create_subscription<triago_qp_msgs::msg::QpState>(
            declare_parameter<std::string>("feedback.topics.qp_state", "qp_debug/ee_real"), 10,
            std::bind(&PoseErrorStrategy::state_callback, this, std::placeholders::_1));
    }

protected:
    geometry_msgs::msg::Wrench compute_feedback_force() override {
        std::lock_guard<std::mutex> lock(data_mutex_);
        if (!state_received_ || current_active_arm_ == ActiveArm::NONE) {
            return geometry_msgs::msg::Wrench{};
        }
        const bool is_left = current_active_arm_ == ActiveArm::LEFT;
        if (!(is_left ? left_target_received_ : right_target_received_)) {
            return geometry_msgs::msg::Wrench{};
        }
        const auto & target = is_left ? left_target_ : right_target_;
        const auto & actual = is_left ? left_actual_ : right_actual_;
        return to_ros_wrench(sync_component_.compute(target, actual));
    }

private:
    void left_target_callback(const triago_qp_msgs::msg::QpTarget::SharedPtr message) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        left_target_ = from_qp_target(*message);
        left_target_received_ = true;
    }
    void right_target_callback(const triago_qp_msgs::msg::QpTarget::SharedPtr message) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        right_target_ = from_qp_target(*message);
        right_target_received_ = true;
    }
    void state_callback(const triago_qp_msgs::msg::QpState::SharedPtr message) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        left_actual_ = from_qp_pose(message->ee_pose_left);
        right_actual_ = from_qp_pose(message->ee_pose_right);
        state_received_ = true;
    }

    SyncFeedbackComponent sync_component_;
    CartesianState left_target_, right_target_, left_actual_, right_actual_;
    bool left_target_received_{false};
    bool right_target_received_{false};
    bool state_received_{false};
    rclcpp::Subscription<triago_qp_msgs::msg::QpTarget>::SharedPtr left_target_sub_, right_target_sub_;
    rclcpp::Subscription<triago_qp_msgs::msg::QpState>::SharedPtr state_sub_;
};

}  // namespace haption_force_manager

#endif  // HAPTION_FORCE_MANAGER_POSE_ERROR_STRATEGY_HPP_
