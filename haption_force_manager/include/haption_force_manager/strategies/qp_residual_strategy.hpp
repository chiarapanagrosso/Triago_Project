#ifndef HAPTION_FORCE_MANAGER_QP_RESIDUAL_STRATEGY_HPP_
#define HAPTION_FORCE_MANAGER_QP_RESIDUAL_STRATEGY_HPP_

#include "haption_force_manager/haption_strategy_base.hpp"
#include "triago_qp_msgs/msg/qp_target.hpp" 
#include <triago_qp_msgs/msg/qp_state.hpp>
#include <Eigen/Dense>
#include <mutex>
#include <string>

namespace haption_force_manager {

class QpResidualStrategy : public HapticStrategyBase {
public:
    QpResidualStrategy() : HapticStrategyBase("qp_residual_strategy_node") {
        
        // Declare strategy-specific parameters
        this->declare_parameter<double>("virtual_linear_damping_gain", 20.0);
        this->declare_parameter<double>("virtual_angular_damping_gain", 0.2);
        //Safety saturation for the haptic device (e.g., max force in Newtons)
        this->declare_parameter<double>("max_haptic_force", 10.0);
        this->declare_parameter<double>("max_haptic_torque", 1.0); // Could be a separate parameter
        this->declare_parameter<double>("lpf_alpha", 0.4); // Low-pass filter smoothing factor

        // Subscriptions specific to this strategy
        human_left_target_sub_ = this->create_subscription<triago_qp_msgs::msg::QpTarget>(
            "/qp/target_state/left", 10,
            std::bind(&QpResidualStrategy::humanLeftTwistCb, this, std::placeholders::_1));

        human_right_target_sub_ = this->create_subscription<triago_qp_msgs::msg::QpTarget>(
            "/qp/target_state/right", 10,
            std::bind(&QpResidualStrategy::humanRightTwistCb, this, std::placeholders::_1));

        qp_real_twist_sub_ = this->create_subscription<triago_qp_msgs::msg::QpState>(
            "/qp_debug/ee_real", 10,
            std::bind(&QpResidualStrategy::qpTwistCb, this, std::placeholders::_1));

        active_arm_sub_ = this->create_subscription<std_msgs::msg::String>(
            "/virtuose/active_arm", 10,
            std::bind(&QpResidualStrategy::activeArmCb, this, std::placeholders::_1));
    }

protected:
    /**
     * @brief Overridden method computing the force based on the QP velocity residual.
     */
    geometry_msgs::msg::Wrench computeFeedbackForce() override {
        std::lock_guard<std::mutex> lock(data_mutex_);
        
        geometry_msgs::msg::Wrench force_cmd;
        
        // Safety check: if no data has been received yet, return zero force
        if (current_active_arm_ == ActiveArm::NONE) {
            return force_cmd; 
        }

        double k_v_linear = this->get_parameter("virtual_linear_damping_gain").as_double();
        double k_v_angular = this->get_parameter("virtual_angular_damping_gain").as_double();
        double max_force = this->get_parameter("max_haptic_force").as_double();
        double max_torque = this->get_parameter("max_haptic_torque").as_double(); // Could be a separate parameter
        double alpha = this->get_parameter("lpf_alpha").as_double();

        // Calculate discrepancy between optimal QP output and raw human input
        if (current_active_arm_ == ActiveArm::LEFT) {
            if (!left_data_ready_) return force_cmd;

            raw_force_.x() = k_v_linear * (current_qp_twist_left_.linear.x - current_human_left_twist_.linear.x);
            raw_force_.y() = k_v_linear * (current_qp_twist_left_.linear.y - current_human_left_twist_.linear.y);
            raw_force_.z() = k_v_linear * (current_qp_twist_left_.linear.z - current_human_left_twist_.linear.z);
            raw_torque_.x() = k_v_angular * (current_qp_twist_left_.angular.x - current_human_left_twist_.angular.x);
            raw_torque_.y() = k_v_angular * (current_qp_twist_left_.angular.y - current_human_left_twist_.angular.y);
            raw_torque_.z() = k_v_angular * (current_qp_twist_left_.angular.z - current_human_left_twist_.angular.z);

        } else if (current_active_arm_ == ActiveArm::RIGHT) {
            if (!right_data_ready_) return force_cmd;

            raw_force_.x() = k_v_linear * (current_qp_twist_right_.linear.x - current_human_right_twist_.linear.x);
            raw_force_.y() = k_v_linear * (current_qp_twist_right_.linear.y - current_human_right_twist_.linear.y);
            raw_force_.z() = k_v_linear * (current_qp_twist_right_.linear.z - current_human_right_twist_.linear.z);
            raw_torque_.x() = k_v_angular * (current_qp_twist_right_.angular.x - current_human_right_twist_.angular.x);
            raw_torque_.y() = k_v_angular * (current_qp_twist_right_.angular.y - current_human_right_twist_.angular.y);
            raw_torque_.z() = k_v_angular * (current_qp_twist_right_.angular.z - current_human_right_twist_.angular.z);
        }

        // filtered_force_ = alpha * raw_force_ + (1.0 - alpha) * filtered_force_;
        // filtered_torque_ = alpha * raw_torque_ + (1.0 - alpha) * filtered_torque_;
        filtered_force_ = raw_force_; // For simplicity, we can start without filtering
        filtered_torque_ = raw_torque_;

        double force_magnitude = filtered_force_.norm();
        double torque_magnitude = filtered_torque_.norm();
        if (force_magnitude > max_force) {
            // Scale down the vector maintaining its direction
            saturated_force_ = (filtered_force_ / force_magnitude) * max_force;
        } else {
            saturated_force_ = filtered_force_;
        }

        if (torque_magnitude > max_torque) {
            // Scale down the vector maintaining its direction
            saturated_torque_ = (filtered_torque_ / torque_magnitude) * max_torque;
        } else {
            saturated_torque_ = filtered_torque_;
        }

        force_cmd.force.x = saturated_force_.x();
        force_cmd.force.y = saturated_force_.y();
        force_cmd.force.z = saturated_force_.z();
        force_cmd.torque.x = saturated_torque_.x();
        force_cmd.torque.y = saturated_torque_.y();
        force_cmd.torque.z = saturated_torque_.z();

        return force_cmd;
    }

private:
    
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr active_arm_sub_;
    rclcpp::Subscription<triago_qp_msgs::msg::QpTarget>::SharedPtr human_left_target_sub_;
    rclcpp::Subscription<triago_qp_msgs::msg::QpTarget>::SharedPtr human_right_target_sub_;
    rclcpp::Subscription<triago_qp_msgs::msg::QpState>::SharedPtr qp_real_twist_sub_;

    geometry_msgs::msg::Twist current_human_left_twist_;
    geometry_msgs::msg::Twist current_human_right_twist_;
    geometry_msgs::msg::Twist current_qp_twist_left_;
    geometry_msgs::msg::Twist current_qp_twist_right_;

    Eigen::Vector3d raw_force_{0.0, 0.0, 0.0};
    Eigen::Vector3d raw_torque_{0.0, 0.0, 0.0};
    Eigen::Vector3d filtered_force_{0.0, 0.0, 0.0};
    Eigen::Vector3d filtered_torque_{0.0, 0.0, 0.0};
    Eigen::Vector3d saturated_force_{0.0, 0.0, 0.0};
    Eigen::Vector3d saturated_torque_{0.0, 0.0, 0.0};

    bool left_data_ready_ = false;
    bool right_data_ready_ = false; 
    bool qp_data_received_ = false;
    std::mutex data_mutex_;

    void humanLeftTwistCb(const triago_qp_msgs::msg::QpTarget::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        if (current_active_arm_ == ActiveArm::LEFT) {
            current_human_left_twist_ = msg->twist;
        } 
            left_data_ready_ = true;
    }

    void humanRightTwistCb(const triago_qp_msgs::msg::QpTarget::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        if (current_active_arm_ == ActiveArm::RIGHT) {
            current_human_right_twist_ = msg->twist;
        }
        right_data_ready_ = true;
    }

    void qpTwistCb(const triago_qp_msgs::msg::QpState::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        if(current_active_arm_ == ActiveArm::LEFT) {
            current_qp_twist_left_ = msg->ee_twist_left;
        } else if (current_active_arm_ == ActiveArm::RIGHT) {
            current_qp_twist_right_ = msg->ee_twist_right;
        }
        qp_data_received_ = true;
    }
};

} // namespace haption_force_manager

#endif // HAPTION_FORCE_MANAGER_QP_RESIDUAL_STRATEGY_HPP_