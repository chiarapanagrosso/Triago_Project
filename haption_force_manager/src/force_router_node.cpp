#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <geometry_msgs/msg/wrench.hpp>
#include <mutex>
#include <rclcpp/rclcpp.hpp>
#include <stdexcept>
#include <std_msgs/msg/bool.hpp>

class HaptionForceRouter final : public rclcpp::Node {
public:
    HaptionForceRouter() : Node("haption_force_router") {
        const auto external_topic = declare_parameter<std::string>(
            "router.external_force_topic", "virtuose/external_force_cmd");
        const auto joystick_topic = declare_parameter<std::string>(
            "router.joystick_force_topic", "virtuose/joystick_force_cmd");
        const auto final_topic = declare_parameter<std::string>(
            "router.final_force_topic", "virtuose/force_cmd");
        const auto deadman_topic = declare_parameter<std::string>(
            "router.deadman_topic", "virtuose/deadman");
        const auto joystick_mode_topic = declare_parameter<std::string>(
            "router.joystick_mode_topic", "virtuose/joystick_mode_active");
        const auto pose_topic = declare_parameter<std::string>("router.pose_topic", "virtuose/pose");
        const auto velocity_topic = declare_parameter<std::string>("router.velocity_topic", "virtuose/velocity");
        rate_hz_ = declare_parameter<double>("router.rate_hz", 250.0);
        max_force_ = declare_parameter<double>("router.max_force_n", 20.0);
        max_torque_ = declare_parameter<double>("router.max_torque_nm", 2.0);
        hold_enabled_ = declare_parameter<bool>("router.deadman_hold.enabled", true);
        hold_stiffness_ = declare_parameter<double>("router.deadman_hold.linear_stiffness_n_per_m", 35.0);
        hold_damping_ = declare_parameter<double>("router.deadman_hold.linear_damping_ns_per_m", 4.0);
        hold_max_force_ = declare_parameter<double>("router.deadman_hold.max_force_n", 12.0);
        if (rate_hz_ <= 0.0) throw std::invalid_argument("router.rate_hz must be positive.");

        final_pub_ = create_publisher<geometry_msgs::msg::Wrench>(final_topic, 10);
        external_sub_ = create_subscription<geometry_msgs::msg::Wrench>(external_topic, 10,
            [this](const geometry_msgs::msg::Wrench::SharedPtr message) { update_wrench(external_, *message); });
        joystick_sub_ = create_subscription<geometry_msgs::msg::Wrench>(joystick_topic, 10,
            [this](const geometry_msgs::msg::Wrench::SharedPtr message) { update_wrench(joystick_, *message); });
        deadman_sub_ = create_subscription<std_msgs::msg::Bool>(deadman_topic, 10,
            [this](const std_msgs::msg::Bool::SharedPtr message) { std::lock_guard<std::mutex> lock(mutex_); deadman_pressed_ = message->data; });
        joystick_mode_sub_ = create_subscription<std_msgs::msg::Bool>(joystick_mode_topic, 10,
            [this](const std_msgs::msg::Bool::SharedPtr message) { std::lock_guard<std::mutex> lock(mutex_); joystick_mode_ = message->data; });
        pose_sub_ = create_subscription<geometry_msgs::msg::Pose>(pose_topic, 10,
            [this](const geometry_msgs::msg::Pose::SharedPtr message) {
                std::lock_guard<std::mutex> lock(mutex_);
                position_ = {message->position.x, message->position.y, message->position.z};
                pose_received_ = true;
            });
        velocity_sub_ = create_subscription<geometry_msgs::msg::Twist>(velocity_topic, 10,
            [this](const geometry_msgs::msg::Twist::SharedPtr message) {
                std::lock_guard<std::mutex> lock(mutex_);
                velocity_ = {message->linear.x, message->linear.y, message->linear.z};
            });
        const auto period = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::duration<double>(1.0 / rate_hz_));
        timer_ = create_wall_timer(period, std::bind(&HaptionForceRouter::publish_command, this));
    }

private:
    void update_wrench(std::array<double, 6> & destination, const geometry_msgs::msg::Wrench & message) {
        std::lock_guard<std::mutex> lock(mutex_);
        destination = {message.force.x, message.force.y, message.force.z,
                       message.torque.x, message.torque.y, message.torque.z};
    }

    static void limit(std::array<double, 6> & wrench, std::size_t offset, double maximum) {
        const auto magnitude = std::sqrt(wrench[offset] * wrench[offset] +
            wrench[offset + 1] * wrench[offset + 1] + wrench[offset + 2] * wrench[offset + 2]);
        if (maximum > 0.0 && magnitude > maximum) {
            const auto scale = maximum / magnitude;
            for (std::size_t index = offset; index < offset + 3; ++index) wrench[index] *= scale;
        }
    }

    void publish_command() {
        std::array<double, 6> command;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (std::size_t index = 0; index < command.size(); ++index) command[index] = external_[index] + joystick_[index];
            // Direct and clutch modes park the unheld device. In joystick mode,
            // its own centering spring owns the released-handle behaviour.
            if (hold_enabled_ && !deadman_pressed_ && !joystick_mode_ && pose_received_) {
                if (!hold_active_) { hold_position_ = position_; hold_active_ = true; }
                for (std::size_t axis = 0; axis < 3; ++axis) {
                    command[axis] += -hold_stiffness_ * (position_[axis] - hold_position_[axis]) - hold_damping_ * velocity_[axis];
                }
                limit(command, 0, hold_max_force_);
            } else {
                hold_active_ = false;
            }
        }
        limit(command, 0, max_force_);
        limit(command, 3, max_torque_);
        geometry_msgs::msg::Wrench output;
        output.force.x = command[0]; output.force.y = command[1]; output.force.z = command[2];
        output.torque.x = command[3]; output.torque.y = command[4]; output.torque.z = command[5];
        final_pub_->publish(output);
    }

    std::mutex mutex_;
    std::array<double, 6> external_{}, joystick_{};
    std::array<double, 3> position_{}, velocity_{}, hold_position_{};
    bool deadman_pressed_{false}, joystick_mode_{false}, pose_received_{false}, hold_active_{false};
    double rate_hz_{250.0}, max_force_{20.0}, max_torque_{2.0};
    bool hold_enabled_{true};
    double hold_stiffness_{35.0}, hold_damping_{4.0}, hold_max_force_{12.0};
    rclcpp::Publisher<geometry_msgs::msg::Wrench>::SharedPtr final_pub_;
    rclcpp::Subscription<geometry_msgs::msg::Wrench>::SharedPtr external_sub_, joystick_sub_;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr deadman_sub_, joystick_mode_sub_;
    rclcpp::Subscription<geometry_msgs::msg::Pose>::SharedPtr pose_sub_;
    rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr velocity_sub_;
    rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char ** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<HaptionForceRouter>());
    rclcpp::shutdown();
    return 0;
}
