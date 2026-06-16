#ifndef HAPTION_FORCE_MANAGER_POSE_ERROR_STRATEGY_HPP_
#define HAPTION_FORCE_MANAGER_POSE_ERROR_STRATEGY_HPP_

#include "haption_force_manager/haption_strategy_base.hpp"
#include "triago_qp_msgs/msg/qp_target.hpp" 
#include "triago_qp_msgs/msg/qp_state.hpp"
#include <std_msgs/msg/string.hpp>
#include <Eigen/Dense>
#include <Eigen/Geometry> // Required for Quaternion math
#include <mutex>
#include <string>

namespace haption_force_manager {

class PoseErrorStrategy : public HapticStrategyBase {
public:
    PoseErrorStrategy() : HapticStrategyBase("pose_error_strategy_node") {
        
        // Declare strategy-specific parameters
        // Stiffness K_p (Translational): Force applied per meter of discrepancy [N/m]
        this->declare_parameter<double>("virtual_stiffness_linear", 20.0);
        // Stiffness K_o (Rotational): Torque applied per radian of discrepancy [Nm/rad]
        this->declare_parameter<double>("virtual_stiffness_angular", 1.0);
        
        // Safety saturations
        this->declare_parameter<double>("max_haptic_force", 10.0);
        this->declare_parameter<double>("max_haptic_torque", 1.0); 
        this->declare_parameter<double>("lpf_alpha", 0.3);

        // Subscriptions
        active_arm_sub_ = this->create_subscription<std_msgs::msg::String>(
            "/virtuose/active_arm", 10,
            std::bind(&PoseErrorStrategy::activeArmCb, this, std::placeholders::_1));

        human_left_target_sub_ = this->create_subscription<triago_qp_msgs::msg::QpTarget>(
            "/qp/target_state/left", 10,
            std::bind(&PoseErrorStrategy::humanLeftTargetCb, this, std::placeholders::_1));

        human_right_target_sub_ = this->create_subscription<triago_qp_msgs::msg::QpTarget>(
            "/qp/target_state/right", 10,
            std::bind(&PoseErrorStrategy::humanRightTargetCb, this, std::placeholders::_1));

        qp_real_state_sub_ = this->create_subscription<triago_qp_msgs::msg::QpState>(
            "/qp_debug/ee_real", 10,
            std::bind(&PoseErrorStrategy::qpStateCb, this, std::placeholders::_1));

        RCLCPP_INFO(this->get_logger(), "PoseErrorStrategy initialized. Spring-coupling active.");
    }

protected:
    geometry_msgs::msg::Wrench computeFeedbackForce() override {
        std::lock_guard<std::mutex> lock(data_mutex_);
        geometry_msgs::msg::Wrench force_cmd;
        
        if (current_active_arm_ == ActiveArm::NONE) {
            return force_cmd; 
        }

        double k_p = this->get_parameter("virtual_stiffness_linear").as_double();
        double k_o = this->get_parameter("virtual_stiffness_angular").as_double();
        double max_force = this->get_parameter("max_haptic_force").as_double();
        double max_torque = this->get_parameter("max_haptic_torque").as_double();
        double alpha = this->get_parameter("lpf_alpha").as_double();

      

        if (current_active_arm_ == ActiveArm::LEFT && left_data_ready_) {
            
            // --- TRANSLATIONAL ERROR (Linear) ---
            // F = K_p * (Pos_Real - Pos_Target)
            raw_force_.x() = k_p * (current_qp_pos_left_.x() - current_human_pos_left_.x());
            raw_force_.y() = k_p * (current_qp_pos_left_.y() - current_human_pos_left_.y());
            raw_force_.z() = k_p * (current_qp_pos_left_.z() - current_human_pos_left_.z());

            // --- ROTATIONAL ERROR (Quaternions) ---
            // Ensure shortest path for quaternions interpolation/difference
            if (current_human_quat_left_.dot(current_qp_quat_left_) < 0.0) {
                current_qp_quat_left_.coeffs() << -current_qp_quat_left_.coeffs();
            }

            // Calculate error quaternion: q_err = q_real * q_target^-1
            Eigen::Quaterniond q_err = current_qp_quat_left_ * current_human_quat_left_.conjugate();
            
            // Extract Angle-Axis representation for spatial torque
            Eigen::AngleAxisd aa_err(q_err);
            Eigen::Vector3d angular_error_vec = aa_err.axis() * aa_err.angle();

            // Tau = K_o * Error_Angle_Vector
            raw_torque_.x() = k_o * angular_error_vec.x();
            raw_torque_.y() = k_o * angular_error_vec.y();
            raw_torque_.z() = k_o * angular_error_vec.z();

        } else if (current_active_arm_ == ActiveArm::RIGHT && right_data_ready_) {
            
            // --- TRANSLATIONAL ERROR (Linear) ---
            raw_force_.x() = k_p * (current_qp_pos_right_.x() - current_human_pos_right_.x());
            raw_force_.y() = k_p * (current_qp_pos_right_.y() - current_human_pos_right_.y());
            raw_force_.z() = k_p * (current_qp_pos_right_.z() - current_human_pos_right_.z());

            // --- ROTATIONAL ERROR (Quaternions) ---
            if (current_human_quat_right_.dot(current_qp_quat_right_) < 0.0) {
                current_qp_quat_right_.coeffs() << -current_qp_quat_right_.coeffs();
            }

            Eigen::Quaterniond q_err = current_qp_quat_right_ * current_human_quat_right_.conjugate();
            Eigen::AngleAxisd aa_err(q_err);
            Eigen::Vector3d angular_error_vec = aa_err.axis() * aa_err.angle();

            raw_torque_.x() = k_o * angular_error_vec.x();
            raw_torque_.y() = k_o * angular_error_vec.y();
            raw_torque_.z() = k_o * angular_error_vec.z();
        }

        // 2. Low-Pass Filter (EMA) to smooth the spring reaction
        // filtered_force_ = alpha * raw_force + (1.0 - alpha) * filtered_force_;
        // filtered_torque_ = alpha * raw_torque + (1.0 - alpha) * filtered_torque_;

        filtered_force_ = raw_force_; // For simplicity, we can start without filtering
        filtered_torque_ = raw_torque_;

        // 3. Spherical Saturation (Safety Clipping)
        if (filtered_force_.norm() > max_force) {
            filtered_force_ = (filtered_force_ / filtered_force_.norm()) * max_force;
        }
        if (filtered_torque_.norm() > max_torque) {
            filtered_torque_ = (filtered_torque_ / filtered_torque_.norm()) * max_torque;
        }

        // 4. Populate Wrench
        // NOTE: Map-back (180 deg Z rotation) must be handled by the base class.
        // This strategy strictly returns forces in the TIAGo frame.
        force_cmd.force.x = filtered_force_.x();
        force_cmd.force.y = filtered_force_.y();
        force_cmd.force.z = filtered_force_.z();
        
        force_cmd.torque.x = filtered_torque_.x();
        force_cmd.torque.y = filtered_torque_.y();
        force_cmd.torque.z = filtered_torque_.z();

        return force_cmd;
    }

private:

    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr active_arm_sub_;
    rclcpp::Subscription<triago_qp_msgs::msg::QpTarget>::SharedPtr human_left_target_sub_;
    rclcpp::Subscription<triago_qp_msgs::msg::QpTarget>::SharedPtr human_right_target_sub_;
    rclcpp::Subscription<triago_qp_msgs::msg::QpState>::SharedPtr qp_real_state_sub_;

    // Data Containers
    Eigen::Vector3d current_human_pos_left_{0,0,0};
    Eigen::Quaterniond current_human_quat_left_{1,0,0,0};
    
    Eigen::Vector3d current_human_pos_right_{0,0,0};
    Eigen::Quaterniond current_human_quat_right_{1,0,0,0};

    Eigen::Vector3d current_qp_pos_left_{0,0,0};
    Eigen::Quaterniond current_qp_quat_left_{1,0,0,0};

    Eigen::Vector3d current_qp_pos_right_{0,0,0};
    Eigen::Quaterniond current_qp_quat_right_{1,0,0,0};
    
    // Safety & Filtering
    bool left_data_ready_ = false;
    bool right_data_ready_ = false;
    std::mutex data_mutex_;

    Eigen::Vector3d raw_force_{0.0, 0.0, 0.0};
    Eigen::Vector3d raw_torque_{0.0, 0.0, 0.0};
    Eigen::Vector3d filtered_force_{0.0, 0.0, 0.0};
    Eigen::Vector3d filtered_torque_{0.0, 0.0, 0.0};

    void activeArmCb(const std_msgs::msg::String::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        if (msg->data == "left") current_active_arm_ = ActiveArm::LEFT;
        else if (msg->data == "right") current_active_arm_ = ActiveArm::RIGHT;
        else current_active_arm_ = ActiveArm::NONE;
    }

    void humanLeftTargetCb(const triago_qp_msgs::msg::QpTarget::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        current_human_pos_left_ << msg->pose.position.x, msg->pose.position.y, msg->pose.position.z;
        current_human_quat_left_ = Eigen::Quaterniond(
            msg->pose.orientation.w, msg->pose.orientation.x, 
            msg->pose.orientation.y, msg->pose.orientation.z
        );
    }

    void humanRightTargetCb(const triago_qp_msgs::msg::QpTarget::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        current_human_pos_right_ << msg->pose.position.x, msg->pose.position.y, msg->pose.position.z;
        current_human_quat_right_ = Eigen::Quaterniond(
            msg->pose.orientation.w, msg->pose.orientation.x, 
            msg->pose.orientation.y, msg->pose.orientation.z
        );
    }

    void qpStateCb(const triago_qp_msgs::msg::QpState::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        
        // Update Left Real State
        current_qp_pos_left_ << msg->ee_pose_left.position.x, msg->ee_pose_left.position.y, msg->ee_pose_left.position.z;
        current_qp_quat_left_ = Eigen::Quaterniond(
            msg->ee_pose_left.orientation.w, msg->ee_pose_left.orientation.x,
            msg->ee_pose_left.orientation.y, msg->ee_pose_left.orientation.z
        );
        left_data_ready_ = true;

        // Update Right Real State
        current_qp_pos_right_ << msg->ee_pose_right.position.x, msg->ee_pose_right.position.y, msg->ee_pose_right.position.z;
        current_qp_quat_right_ = Eigen::Quaterniond(
            msg->ee_pose_right.orientation.w, msg->ee_pose_right.orientation.x,
            msg->ee_pose_right.orientation.y, msg->ee_pose_right.orientation.z
        );
        right_data_ready_ = true;
    }
};

} // namespace haption_force_manager

#endif // HAPTION_FORCE_MANAGER_POSE_ERROR_STRATEGY_HPP_