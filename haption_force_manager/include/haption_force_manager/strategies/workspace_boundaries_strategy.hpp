#ifndef HAPTION_FORCE_MANAGER_WORKSPACE_BOUNDARIES_STRATEGY_HPP_
#define HAPTION_FORCE_MANAGER_WORKSPACE_BOUNDARIES_STRATEGY_HPP_

#include "haption_force_manager/haption_strategy_base.hpp"

namespace haption_force_manager {

class WorkspaceBoundariesStrategy final : public HapticStrategyBase {
public:
    explicit WorkspaceBoundariesStrategy(const rclcpp::NodeOptions & options)
    : HapticStrategyBase(options) {
        force_gain_ = declare_parameter<double>("feedback.workspace_boundaries.force_gain", 5.0);
        torque_gain_ = declare_parameter<double>("feedback.workspace_boundaries.torque_gain", 1.0);
        lpf_alpha_ = declare_parameter<double>("feedback.workspace_boundaries.lpf_alpha", 0.4);
        left_wrench_sub_ = create_subscription<geometry_msgs::msg::Wrench>(
            declare_parameter<std::string>("feedback.topics.workspace_wrench_left", "qp/cbf_haptic_wrench/left"), 10,
            std::bind(&WorkspaceBoundariesStrategy::left_wrench_callback, this, std::placeholders::_1));
        right_wrench_sub_ = create_subscription<geometry_msgs::msg::Wrench>(
            declare_parameter<std::string>("feedback.topics.workspace_wrench_right", "qp/cbf_haptic_wrench/right"), 10,
            std::bind(&WorkspaceBoundariesStrategy::right_wrench_callback, this, std::placeholders::_1));
    }

protected:
    geometry_msgs::msg::Wrench compute_feedback_force() override {
        std::lock_guard<std::mutex> lock(data_mutex_);
        if (current_active_arm_ == ActiveArm::NONE ||
            !(current_active_arm_ == ActiveArm::LEFT ? left_received_ : right_received_)) {
            return geometry_msgs::msg::Wrench{};
        }
        const auto & input = current_active_arm_ == ActiveArm::LEFT ? left_wrench_ : right_wrench_;
        const Eigen::Vector3d raw_force = force_gain_ * Eigen::Vector3d(input.force.x, input.force.y, input.force.z);
        const Eigen::Vector3d raw_torque = torque_gain_ * Eigen::Vector3d(input.torque.x, input.torque.y, input.torque.z);
        filtered_force_ = lpf_alpha_ * raw_force + (1.0 - lpf_alpha_) * filtered_force_;
        filtered_torque_ = lpf_alpha_ * raw_torque + (1.0 - lpf_alpha_) * filtered_torque_;
        geometry_msgs::msg::Wrench result;
        result.force.x = filtered_force_.x(); result.force.y = filtered_force_.y(); result.force.z = filtered_force_.z();
        result.torque.x = filtered_torque_.x(); result.torque.y = filtered_torque_.y(); result.torque.z = filtered_torque_.z();
        return result;
    }

private:
    void left_wrench_callback(const geometry_msgs::msg::Wrench::SharedPtr message) {
        std::lock_guard<std::mutex> lock(data_mutex_); left_wrench_ = *message; left_received_ = true;
    }
    void right_wrench_callback(const geometry_msgs::msg::Wrench::SharedPtr message) {
        std::lock_guard<std::mutex> lock(data_mutex_); right_wrench_ = *message; right_received_ = true;
    }
    double force_gain_{5.0}, torque_gain_{1.0}, lpf_alpha_{0.4};
    geometry_msgs::msg::Wrench left_wrench_, right_wrench_;
    Eigen::Vector3d filtered_force_{Eigen::Vector3d::Zero()}, filtered_torque_{Eigen::Vector3d::Zero()};
    bool left_received_{false}, right_received_{false};
    rclcpp::Subscription<geometry_msgs::msg::Wrench>::SharedPtr left_wrench_sub_, right_wrench_sub_;
};

}  // namespace haption_force_manager

#endif  // HAPTION_FORCE_MANAGER_WORKSPACE_BOUNDARIES_STRATEGY_HPP_
