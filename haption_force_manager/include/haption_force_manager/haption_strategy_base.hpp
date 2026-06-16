#ifndef HAPTION_FORCE_MANAGER_HAPTIC_STRATEGY_BASE_HPP_
#define HAPTION_FORCE_MANAGER_HAPTIC_STRATEGY_BASE_HPP_

#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/wrench.hpp>
#include <std_msgs/msg/string.hpp>
#include <string>
#include <chrono>
#include <mutex>

namespace haption_force_manager {

class HapticStrategyBase : public rclcpp::Node {
public:
    /**
     * @brief Constructor for the base haptic strategy.
     * @param node_name The specific name of the ROS 2 node.
     * @param loop_rate_ms The control loop rate in milliseconds.
     */
    explicit HapticStrategyBase(const std::string& node_name, int loop_rate_ms = 2)
        : Node(node_name) {
        
        // Initialize the publisher to the Virtuose 6D hardware interface
        force_command_pub_ = this->create_publisher<geometry_msgs::msg::Wrench>(
            "/virtuose/force_cmd", 10);

        timer_cb_group_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);

        // High-frequency timer calling the pure virtual compute loop
        control_timer_ = this->create_wall_timer(
            std::chrono::milliseconds(loop_rate_ms),
            std::bind(&HapticStrategyBase::timerCallback, this),
            timer_cb_group_);
            
        RCLCPP_INFO(this->get_logger(), "Initialized HapticStrategyBase: %s", node_name.c_str());
    }

    void activeArmCb(const std_msgs::msg::String::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        if (msg->data == "left") {
            current_active_arm_ = ActiveArm::LEFT;
        } else if (msg->data == "right") {
            current_active_arm_ = ActiveArm::RIGHT;
        } else {
            current_active_arm_ = ActiveArm::NONE;
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000, 
                "Received unknown active arm state: %s. Haptic feedback disabled.", msg->data.c_str());
        }
    }

    virtual ~HapticStrategyBase() = default;

protected:
    /**
     * @brief Pure virtual method. Every specific strategy must implement this 
     * to compute the desired Wrench to be sent to the device.
     * @return geometry_msgs::msg::Wrench The computed force/torque command.
     */
    virtual geometry_msgs::msg::Wrench computeFeedbackForce() = 0;

    /**
     * @brief Helper method to safely publish zero forces (e.g., in case of errors).
     */
    void publishZeroForce() {
        geometry_msgs::msg::Wrench zero_wrench;
        zero_wrench.force.x = 0.0; zero_wrench.force.y = 0.0; zero_wrench.force.z = 0.0;
        zero_wrench.torque.x = 0.0; zero_wrench.torque.y = 0.0; zero_wrench.torque.z = 0.0;
        force_command_pub_->publish(zero_wrench);
    }
    
    enum class ActiveArm { NONE, LEFT, RIGHT };
    ActiveArm current_active_arm_ = ActiveArm::NONE;

private:
  
    rclcpp::Publisher<geometry_msgs::msg::Wrench>::SharedPtr force_command_pub_;
    rclcpp::TimerBase::SharedPtr control_timer_;
    rclcpp::CallbackGroup::SharedPtr timer_cb_group_;
    std::mutex data_mutex_;
    /**
     * @brief Internal timer callback that retrieves the force from the subclass
     * and pushes it to the haptic device.
     */
    void timerCallback() {
        try {
            // Polymorphic call to the derived class specific implementation
            geometry_msgs::msg::Wrench force_cmd_triago_frame = this->computeFeedbackForce();
            // TRIAGo Base (X: forward, Y: left) -> Haption Base (X: back, Y: right)  
            // We invert X and Y to mathematically achieve the 180-deg Z-axis flip.

            geometry_msgs::msg::Wrench force_cmd;
            force_cmd.force.x = -force_cmd_triago_frame.force.x;
            force_cmd.force.y = -force_cmd_triago_frame.force.y;
            force_cmd.force.z = force_cmd_triago_frame.force.z; 
            force_cmd.torque.x = -force_cmd_triago_frame.torque.x;
            force_cmd.torque.y = -force_cmd_triago_frame.torque.y;
            force_cmd.torque.z = force_cmd_triago_frame.torque.z;


            RCLCPP_INFO(this->get_logger(), "Publishing computed force: [%.3f, %.3f, %.3f] \n Torque: [%.3f, %.3f, %.3f]",
                         force_cmd.force.x, force_cmd.force.y, force_cmd.force.z,
                         force_cmd.torque.x, force_cmd.torque.y, force_cmd.torque.z);
            force_command_pub_->publish(force_cmd);
        } catch (const std::exception& e) {
            RCLCPP_ERROR(this->get_logger(), "Exception in computeFeedbackForce: %s. Sending zero force.", e.what());
            this->publishZeroForce();
        }
    }
};

} // namespace haption_force_manager

#endif // HAPTION_FORCE_MANAGER_HAPTIC_STRATEGY_BASE_HPP_