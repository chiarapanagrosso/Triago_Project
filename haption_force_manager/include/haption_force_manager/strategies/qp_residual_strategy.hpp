#ifndef HAPTION_FORCE_MANAGER_QP_RESIDUAL_STRATEGY_HPP_
#define HAPTION_FORCE_MANAGER_QP_RESIDUAL_STRATEGY_HPP_

#include "haption_force_manager/haption_strategy_base.hpp"
#include "triago_qp_msgs/msg/qp_state.hpp"
#include "triago_qp_msgs/msg/qp_target.hpp"

namespace haption_force_manager {

class QpResidualStrategy final : public HapticStrategyBase {
public:
    explicit QpResidualStrategy(const rclcpp::NodeOptions & options)
    : HapticStrategyBase(options) {
        linear_gain_ = declare_parameter<double>("feedback.qp_residual.linear_damping_gain", 20.0);
        angular_gain_ = declare_parameter<double>("feedback.qp_residual.angular_damping_gain", 0.2);
        lpf_alpha_ = declare_parameter<double>("feedback.qp_residual.lpf_alpha", 0.4);
        left_target_sub_ = create_subscription<triago_qp_msgs::msg::QpTarget>(
            declare_parameter<std::string>("feedback.topics.target_left", "qp/target_state/left"), 10,
            std::bind(&QpResidualStrategy::left_target_callback, this, std::placeholders::_1));
        right_target_sub_ = create_subscription<triago_qp_msgs::msg::QpTarget>(
            declare_parameter<std::string>("feedback.topics.target_right", "qp/target_state/right"), 10,
            std::bind(&QpResidualStrategy::right_target_callback, this, std::placeholders::_1));
        state_sub_ = create_subscription<triago_qp_msgs::msg::QpState>(
            declare_parameter<std::string>("feedback.topics.qp_state", "qp_debug/ee_real"), 10,
            std::bind(&QpResidualStrategy::state_callback, this, std::placeholders::_1));
    }

protected:
    geometry_msgs::msg::Wrench compute_feedback_force() override {
        std::lock_guard<std::mutex> lock(data_mutex_);
        if (!state_received_ || current_active_arm_ == ActiveArm::NONE) {
            return geometry_msgs::msg::Wrench{};
        }
        const bool left = current_active_arm_ == ActiveArm::LEFT;
        if (!(left ? left_target_received_ : right_target_received_)) {
            return geometry_msgs::msg::Wrench{};
        }
        const auto & target = left ? left_target_ : right_target_;
        const auto & actual = left ? left_actual_ : right_actual_;
        const Eigen::Vector3d raw_force = linear_gain_ * Eigen::Vector3d(
            actual.linear.x - target.linear.x, actual.linear.y - target.linear.y, actual.linear.z - target.linear.z);
        const Eigen::Vector3d raw_torque = angular_gain_ * Eigen::Vector3d(
            actual.angular.x - target.angular.x, actual.angular.y - target.angular.y, actual.angular.z - target.angular.z);
        filtered_force_ = lpf_alpha_ * raw_force + (1.0 - lpf_alpha_) * filtered_force_;
        filtered_torque_ = lpf_alpha_ * raw_torque + (1.0 - lpf_alpha_) * filtered_torque_;
        geometry_msgs::msg::Wrench result;
        result.force.x = filtered_force_.x(); result.force.y = filtered_force_.y(); result.force.z = filtered_force_.z();
        result.torque.x = filtered_torque_.x(); result.torque.y = filtered_torque_.y(); result.torque.z = filtered_torque_.z();
        return result;
    }

private:
    void left_target_callback(const triago_qp_msgs::msg::QpTarget::SharedPtr message) {
        std::lock_guard<std::mutex> lock(data_mutex_); left_target_ = message->twist; left_target_received_ = true;
    }
    void right_target_callback(const triago_qp_msgs::msg::QpTarget::SharedPtr message) {
        std::lock_guard<std::mutex> lock(data_mutex_); right_target_ = message->twist; right_target_received_ = true;
    }
    void state_callback(const triago_qp_msgs::msg::QpState::SharedPtr message) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        left_actual_ = message->ee_twist_left; right_actual_ = message->ee_twist_right; state_received_ = true;
    }
    double linear_gain_{20.0}, angular_gain_{0.2}, lpf_alpha_{0.4};
    geometry_msgs::msg::Twist left_target_, right_target_, left_actual_, right_actual_;
    Eigen::Vector3d filtered_force_{Eigen::Vector3d::Zero()}, filtered_torque_{Eigen::Vector3d::Zero()};
    bool left_target_received_{false}, right_target_received_{false}, state_received_{false};
    rclcpp::Subscription<triago_qp_msgs::msg::QpTarget>::SharedPtr left_target_sub_, right_target_sub_;
    rclcpp::Subscription<triago_qp_msgs::msg::QpState>::SharedPtr state_sub_;
};

}  // namespace haption_force_manager

#endif  // HAPTION_FORCE_MANAGER_QP_RESIDUAL_STRATEGY_HPP_
