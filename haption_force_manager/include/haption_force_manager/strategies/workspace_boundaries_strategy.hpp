#ifndef HAPTION_FORCE_MANAGER_CBF_LIMIT_STRATEGY_HPP_
#define HAPTION_FORCE_MANAGER_CBF_LIMIT_STRATEGY_HPP_

#include "haption_force_manager/haption_strategy_base.hpp"
#include <geometry_msgs/msg/wrench.hpp> // Assumiamo che il QP pubblichi questo
#include <mutex>

namespace haption_force_manager {

class WorkspaceBoundariesStrategy : public HapticStrategyBase {
public:
    WorkspaceBoundariesStrategy() : HapticStrategyBase("workspace_boundaries_strategy_node") {
        
        this->declare_parameter<double>("cbf_force_gain", 5.0);
        this->declare_parameter<double>("cbf_torque_gain", 1.0);

        this->declare_parameter<double>("max_haptic_force", 10.0);
        this->declare_parameter<double>("max_haptic_torque", 1.0);
        this->declare_parameter<double>("lpf_alpha", 0.4);


        cbf_left_wrench_sub_ = this->create_subscription<geometry_msgs::msg::Wrench>(
            "/qp/cbf_haptic_wrench/left", 10,
            std::bind(&WorkspaceBoundariesStrategy::cbfWrenchLeftCb, this, std::placeholders::_1));
        
        cbf_right_wrench_sub_ = this->create_subscription<geometry_msgs::msg::Wrench>(
            "/qp/cbf_haptic_wrench/right", 10,
            std::bind(&WorkspaceBoundariesStrategy::cbfWrenchRightCb, this, std::placeholders::_1));
        
        active_arm_sub_ = this->create_subscription<std_msgs::msg::String>(
            "/virtuose/active_arm", 10,
            std::bind(&WorkspaceBoundariesStrategy::activeArmCb, this, std::placeholders::_1));
    }

protected:
    geometry_msgs::msg::Wrench computeFeedbackForce() override {
        std::lock_guard<std::mutex> lock(data_mutex_);
        geometry_msgs::msg::Wrench force_cmd;
        
        if (current_active_arm_ == ActiveArm::NONE) {
            return force_cmd; 
        }

        double k_f = this->get_parameter("cbf_force_gain").as_double();
        double k_t = this->get_parameter("cbf_torque_gain").as_double();
        double max_force = this->get_parameter("max_haptic_force").as_double();
        double max_torque = this->get_parameter("max_haptic_torque").as_double();
        double alpha = this->get_parameter("lpf_alpha").as_double();

        // 1. Estrazione del Wrench pre-calcolato dal QP
        Eigen::Vector3d raw_force(
            k_f * cbf_wrench_msg_.force.x,
            k_f * cbf_wrench_msg_.force.y,
            k_f * cbf_wrench_msg_.force.z
        );

        Eigen::Vector3d raw_torque(
            k_t * cbf_wrench_msg_.torque.x,
            k_t * cbf_wrench_msg_.torque.y,
            k_t * cbf_wrench_msg_.torque.z
        );

        // 2. Filtro Passa-Basso (Cruciale per il chattering dei moltiplicatori di Lagrange)
        filtered_force_ = alpha * raw_force + (1.0 - alpha) * filtered_force_;
        filtered_torque_ = alpha * raw_torque + (1.0 - alpha) * filtered_torque_;

        // 4. Saturazione Indipendente (Sicurezza Master)
        if (filtered_force_.norm() > max_force) {
            saturated_force_ = (filtered_force_ / filtered_force_.norm()) * max_force;
        } else {
            saturated_force_ = filtered_force_;
        }

        if (filtered_torque_.norm() > max_torque) {
            saturated_torque_ = (filtered_torque_ / filtered_torque_.norm()) * max_torque;
        } else {
            saturated_torque_ = filtered_torque_;
        }

        // 5. Assegnazione al comando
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
    rclcpp::Subscription<geometry_msgs::msg::Wrench>::SharedPtr cbf_left_wrench_sub_;
    rclcpp::Subscription<geometry_msgs::msg::Wrench>::SharedPtr cbf_right_wrench_sub_;
    geometry_msgs::msg::Wrench cbf_wrench_msg_;
    bool right_data_ready_ = false;
    bool left_data_ready_ = false; 
    std::mutex data_mutex_;

    Eigen::Vector3d filtered_force_{0.0, 0.0, 0.0};
    Eigen::Vector3d filtered_torque_{0.0, 0.0, 0.0};
    Eigen::Vector3d saturated_force_{0.0, 0.0, 0.0};
    Eigen::Vector3d saturated_torque_{0.0, 0.0, 0.0};

    void activeArmCb(const std_msgs::msg::String::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        if (msg->data == "left") current_active_arm_ = ActiveArm::LEFT;
        else if (msg->data == "right") current_active_arm_ = ActiveArm::RIGHT;
        else current_active_arm_ = ActiveArm::NONE;
    }

    void cbfWrenchLeftCb(const geometry_msgs::msg::Wrench::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        if (current_active_arm_ == ActiveArm::LEFT) {
           cbf_wrench_msg_ = *msg;
        }
        
        left_data_ready_ = true;
    }

    void cbfWrenchRightCb(const geometry_msgs::msg::Wrench::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        if (current_active_arm_ == ActiveArm::RIGHT) {
            cbf_wrench_msg_ = *msg;
        }
        right_data_ready_ = true;
    }
};

} // namespace haption_force_manager

#endif // HAPTION_FORCE_MANAGER_CBF_LIMIT_STRATEGY_HPP_