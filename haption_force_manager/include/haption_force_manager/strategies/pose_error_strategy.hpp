#ifndef HAPTION_FORCE_MANAGER_POSE_ERROR_STRATEGY_HPP_
#define HAPTION_FORCE_MANAGER_POSE_ERROR_STRATEGY_HPP_

#include "haption_force_manager/haption_strategy_base.hpp"
#include "triago_qp_msgs/msg/qp_state.hpp"
#include "triago_qp_msgs/msg/qp_target.hpp"
#include <Eigen/Geometry>
#include <geometry_msgs/msg/pose.hpp>

namespace haption_force_manager {

class PoseErrorStrategy final : public HapticStrategyBase {
public:
    explicit PoseErrorStrategy(const rclcpp::NodeOptions & options)
    : HapticStrategyBase(options) {
        linear_stiffness_ = declare_parameter<double>("feedback.pose_error.linear_stiffness_n_per_m", 20.0);
        angular_stiffness_ = declare_parameter<double>("feedback.pose_error.angular_stiffness_nm_per_rad", 1.0);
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
        const auto & target = current_active_arm_ == ActiveArm::LEFT ? left_target_ : right_target_;
        if (!(current_active_arm_ == ActiveArm::LEFT ? left_target_received_ : right_target_received_)) {
            return geometry_msgs::msg::Wrench{};
        }
        const auto & actual = current_active_arm_ == ActiveArm::LEFT ? left_actual_ : right_actual_;
        const Eigen::Vector3d force = linear_stiffness_ * (actual.position - target.position);
        Eigen::Quaterniond target_quaternion = target.orientation;
        Eigen::Quaterniond actual_quaternion = actual.orientation;
        if (target_quaternion.dot(actual_quaternion) < 0.0) actual_quaternion.coeffs() *= -1.0;
        const Eigen::AngleAxisd rotation_error(actual_quaternion * target_quaternion.conjugate());
        const Eigen::Vector3d torque = angular_stiffness_ * rotation_error.axis() * rotation_error.angle();
        return wrench(force, torque);
    }

private:
    struct Pose { Eigen::Vector3d position{Eigen::Vector3d::Zero()}; Eigen::Quaterniond orientation{Eigen::Quaterniond::Identity()}; };
    static geometry_msgs::msg::Wrench wrench(const Eigen::Vector3d & force, const Eigen::Vector3d & torque) {
        geometry_msgs::msg::Wrench result;
        result.force.x = force.x(); result.force.y = force.y(); result.force.z = force.z();
        result.torque.x = torque.x(); result.torque.y = torque.y(); result.torque.z = torque.z();
        return result;
    }
    static Pose pose_from_target(const triago_qp_msgs::msg::QpTarget & message) {
        Pose result;
        result.position = {message.pose.position.x, message.pose.position.y, message.pose.position.z};
        result.orientation = {message.pose.orientation.w, message.pose.orientation.x,
            message.pose.orientation.y, message.pose.orientation.z};
        return result;
    }
    static Pose pose_from_message(const geometry_msgs::msg::Pose & pose) {
        Pose result;
        result.position = {pose.position.x, pose.position.y, pose.position.z};
        result.orientation = {pose.orientation.w, pose.orientation.x,
            pose.orientation.y, pose.orientation.z};
        return result;
    }
    void left_target_callback(const triago_qp_msgs::msg::QpTarget::SharedPtr message) {
        std::lock_guard<std::mutex> lock(data_mutex_); left_target_ = pose_from_target(*message); left_target_received_ = true;
    }
    void right_target_callback(const triago_qp_msgs::msg::QpTarget::SharedPtr message) {
        std::lock_guard<std::mutex> lock(data_mutex_); right_target_ = pose_from_target(*message); right_target_received_ = true;
    }
    void state_callback(const triago_qp_msgs::msg::QpState::SharedPtr message) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        left_actual_ = pose_from_message(message->ee_pose_left);
        right_actual_ = pose_from_message(message->ee_pose_right);
        state_received_ = true;
    }
    double linear_stiffness_{20.0};
    double angular_stiffness_{1.0};
    Pose left_target_, right_target_, left_actual_, right_actual_;
    bool left_target_received_{false};
    bool right_target_received_{false};
    bool state_received_{false};
    rclcpp::Subscription<triago_qp_msgs::msg::QpTarget>::SharedPtr left_target_sub_, right_target_sub_;
    rclcpp::Subscription<triago_qp_msgs::msg::QpState>::SharedPtr state_sub_;
};

}  // namespace haption_force_manager

#endif  // HAPTION_FORCE_MANAGER_POSE_ERROR_STRATEGY_HPP_
