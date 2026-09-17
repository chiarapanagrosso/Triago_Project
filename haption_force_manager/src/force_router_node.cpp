#include <array>
#include <algorithm>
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
        const auto pulse_topic = declare_parameter<std::string>(
            "router.pulse_force_topic", "virtuose/pulse_force_cmd");
        const auto final_topic = declare_parameter<std::string>(
            "router.final_force_topic", "virtuose/force_cmd");
        const auto deadman_topic = declare_parameter<std::string>(
            "router.deadman_topic", "virtuose/deadman");
        const auto joystick_mode_topic = declare_parameter<std::string>(
            "router.joystick_mode_topic", "virtuose/joystick_mode_active");
        const auto pose_topic = declare_parameter<std::string>("router.pose_topic", "virtuose/pose");
        const auto velocity_topic = declare_parameter<std::string>("router.velocity_topic", "virtuose/velocity");
        rate_hz_ = declare_parameter<double>("router.rate_hz", 250.0);
        // max_force_n is the absolute hardware backstop. Steady sources are
        // independently capped by continuous_max_force_n before the transient
        // pulse is overlaid and capped by peak_max_force_n.
        max_force_ = declare_parameter<double>("router.max_force_n", 20.0);
        continuous_max_force_ = declare_parameter<double>(
            "router.continuous_max_force_n", max_force_);
        peak_max_force_ = declare_parameter<double>(
            "router.peak_max_force_n", max_force_);
        max_torque_ = declare_parameter<double>("router.max_torque_nm", 2.0);
        enable_torque_ = declare_parameter<bool>("router.enable_torque", true);
        external_timeout_s_ = declare_parameter<double>(
            "router.inputs.external_timeout_s", 0.0);
        joystick_timeout_s_ = declare_parameter<double>(
            "router.inputs.joystick_timeout_s", 0.0);
        pose_timeout_s_ = declare_parameter<double>(
            "router.inputs.pose_timeout_s", 0.0);
        velocity_timeout_s_ = declare_parameter<double>(
            "router.inputs.velocity_timeout_s", 0.0);
        pulse_timeout_s_ = declare_parameter<double>(
            "router.pulse.input_timeout_s", 0.10);
        pulse_max_force_ = declare_parameter<double>(
            "router.pulse.max_force_n", 6.0);
        pulse_max_duration_s_ = declare_parameter<double>(
            "router.pulse.max_duration_s", 0.15);
        pulse_min_retrigger_interval_s_ = declare_parameter<double>(
            "router.pulse.min_retrigger_interval_s", 0.20);
        hold_enabled_ = declare_parameter<bool>("router.deadman_hold.enabled", true);
        hold_stiffness_ = declare_parameter<double>("router.deadman_hold.linear_stiffness_n_per_m", 35.0);
        hold_damping_ = declare_parameter<double>("router.deadman_hold.linear_damping_ns_per_m", 4.0);
        hold_max_force_ = declare_parameter<double>("router.deadman_hold.max_force_n", 12.0);
        const std::array<double, 16> finite_parameters{
            rate_hz_, max_force_, continuous_max_force_, peak_max_force_, max_torque_,
            external_timeout_s_, joystick_timeout_s_, pose_timeout_s_, velocity_timeout_s_,
            pulse_timeout_s_, pulse_max_force_, pulse_max_duration_s_,
            pulse_min_retrigger_interval_s_, hold_stiffness_, hold_damping_,
            hold_max_force_};
        if (!std::all_of(finite_parameters.begin(), finite_parameters.end(),
                [](double value) { return std::isfinite(value); })) {
            throw std::invalid_argument("Router numeric parameters must be finite.");
        }
        if (rate_hz_ <= 0.0 || max_force_ <= 0.0 || max_torque_ <= 0.0 ||
            continuous_max_force_ <= 0.0 || peak_max_force_ <= 0.0 ||
            continuous_max_force_ > peak_max_force_ || peak_max_force_ > max_force_ ||
            pulse_max_force_ > max_force_) {
            throw std::invalid_argument(
                "Require 0 < router.continuous_max_force_n <= "
                "router.peak_max_force_n <= router.max_force_n and a positive rate.");
        }
        if (external_timeout_s_ < 0.0 || joystick_timeout_s_ < 0.0 ||
            pose_timeout_s_ < 0.0 || velocity_timeout_s_ < 0.0 ||
            pulse_timeout_s_ <= 0.0 || pulse_max_force_ <= 0.0 ||
            pulse_max_duration_s_ <= 0.0 || pulse_min_retrigger_interval_s_ < 0.0 ||
            pulse_max_duration_s_ > pulse_min_retrigger_interval_s_ ||
            hold_stiffness_ < 0.0 || hold_damping_ < 0.0 || hold_max_force_ <= 0.0) {
            throw std::invalid_argument(
                "Router timeouts/caps must be non-negative and pulse max_duration_s "
                "must not exceed min_retrigger_interval_s.");
        }

        final_pub_ = create_publisher<geometry_msgs::msg::Wrench>(final_topic, 10);
        external_sub_ = create_subscription<geometry_msgs::msg::Wrench>(external_topic, 10,
            [this](const geometry_msgs::msg::Wrench::SharedPtr message) { update_wrench(external_, *message); });
        joystick_sub_ = create_subscription<geometry_msgs::msg::Wrench>(joystick_topic, 10,
            [this](const geometry_msgs::msg::Wrench::SharedPtr message) { update_wrench(joystick_, *message); });
        pulse_sub_ = create_subscription<geometry_msgs::msg::Wrench>(pulse_topic, 10,
            [this](const geometry_msgs::msg::Wrench::SharedPtr message) {
                update_wrench(pulse_, *message);
            });
        deadman_sub_ = create_subscription<std_msgs::msg::Bool>(deadman_topic, 10,
            [this](const std_msgs::msg::Bool::SharedPtr message) { std::lock_guard<std::mutex> lock(mutex_); deadman_pressed_ = message->data; });
        joystick_mode_sub_ = create_subscription<std_msgs::msg::Bool>(joystick_mode_topic, 10,
            [this](const std_msgs::msg::Bool::SharedPtr message) { std::lock_guard<std::mutex> lock(mutex_); joystick_mode_ = message->data; });
        pose_sub_ = create_subscription<geometry_msgs::msg::Pose>(pose_topic, 10,
            [this](const geometry_msgs::msg::Pose::SharedPtr message) {
                std::lock_guard<std::mutex> lock(mutex_);
                position_ = {message->position.x, message->position.y, message->position.z};
                pose_received_ = true;
                pose_stamp_ = std::chrono::steady_clock::now();
            });
        velocity_sub_ = create_subscription<geometry_msgs::msg::Twist>(velocity_topic, 10,
            [this](const geometry_msgs::msg::Twist::SharedPtr message) {
                std::lock_guard<std::mutex> lock(mutex_);
                velocity_ = {message->linear.x, message->linear.y, message->linear.z};
                velocity_received_ = true;
                velocity_stamp_ = std::chrono::steady_clock::now();
            });
        const auto period = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::duration<double>(1.0 / rate_hz_));
        timer_ = create_wall_timer(period, std::bind(&HaptionForceRouter::publish_command, this));
        RCLCPP_INFO(get_logger(),
            "Force budgets: continuous %.2f N, admitted pulse %.2f N, "
            "operating peak %.2f N, hardware backstop %.2f N.",
            continuous_max_force_, pulse_max_force_, peak_max_force_, max_force_);
    }

private:
    using SteadyTime = std::chrono::steady_clock::time_point;

    struct TimedWrench {
        std::array<double, 6> value{};
        SteadyTime stamp{};
        bool received{false};
    };

    void update_wrench(TimedWrench & destination, const geometry_msgs::msg::Wrench & message) {
        std::lock_guard<std::mutex> lock(mutex_);
        destination.value = {message.force.x, message.force.y, message.force.z,
                             message.torque.x, message.torque.y, message.torque.z};
        if (!std::all_of(destination.value.begin(), destination.value.end(),
                [](double value) { return std::isfinite(value); })) {
            destination.value = {};
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                "Rejected non-finite force-router input.");
        }
        destination.stamp = std::chrono::steady_clock::now();
        destination.received = true;
    }

    static bool is_fresh(
        bool received, const SteadyTime & stamp, const SteadyTime & now, double timeout_s) {
        return received && (timeout_s <= 0.0 ||
            std::chrono::duration<double>(now - stamp).count() <= timeout_s);
    }

    static std::array<double, 6> fresh_wrench(
        const TimedWrench & input, const SteadyTime & now, double timeout_s) {
        return is_fresh(input.received, input.stamp, now, timeout_s) ?
            input.value : std::array<double, 6>{};
    }

    static double magnitude(const std::array<double, 6> & wrench, std::size_t offset) {
        return std::sqrt(wrench[offset] * wrench[offset] +
            wrench[offset + 1] * wrench[offset + 1] +
            wrench[offset + 2] * wrench[offset + 2]);
    }

    static void limit(std::array<double, 6> & wrench, std::size_t offset, double maximum) {
        const auto norm = magnitude(wrench, offset);
        if (maximum > 0.0 && norm > maximum) {
            const auto scale = maximum / norm;
            for (std::size_t index = offset; index < offset + 3; ++index) wrench[index] *= scale;
        }
    }

    void publish_command() {
        std::array<double, 6> command{};
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const auto steady_now = std::chrono::steady_clock::now();
            const auto external = fresh_wrench(
                external_, steady_now, external_timeout_s_);
            const auto joystick = fresh_wrench(
                joystick_, steady_now, joystick_timeout_s_);

            std::array<double, 6> hold{};
            // Direct and clutch modes park the unheld device. In joystick mode,
            // its own centering spring owns the released-handle behaviour.
            const bool pose_fresh = is_fresh(
                pose_received_, pose_stamp_, steady_now, pose_timeout_s_);
            const bool velocity_fresh = is_fresh(
                velocity_received_, velocity_stamp_, steady_now, velocity_timeout_s_);
            if (hold_enabled_ && !deadman_pressed_ && !joystick_mode_ && pose_fresh) {
                if (!hold_active_) { hold_position_ = position_; hold_active_ = true; }
                for (std::size_t axis = 0; axis < 3; ++axis) {
                    const double velocity = velocity_fresh ? velocity_[axis] : 0.0;
                    hold[axis] = -hold_stiffness_ * (position_[axis] - hold_position_[axis])
                        - hold_damping_ * velocity;
                }
                // Limit F_hold itself, not the already-composed command.
                limit(hold, 0, hold_max_force_);
            } else {
                hold_active_ = false;
            }

            // Every source capable of persisting is inside the continuous
            // budget before any transient force is considered.
            for (std::size_t index = 0; index < command.size(); ++index) {
                command[index] = external[index] + joystick[index] + hold[index];
            }
            limit(command, 0, continuous_max_force_);

            auto pulse = fresh_wrench(pulse_, steady_now, pulse_timeout_s_);
            pulse[3] = 0.0;
            pulse[4] = 0.0;
            pulse[5] = 0.0;
            limit(pulse, 0, pulse_max_force_);
            const bool pulse_requested = magnitude(pulse, 0) > 1e-9;

            if (pulse_requested && !pulse_request_nonzero_) {
                pulse_request_nonzero_ = true;
                const bool retrigger_ok = !pulse_ever_admitted_ ||
                    std::chrono::duration<double>(steady_now - last_pulse_start_).count() >=
                    pulse_min_retrigger_interval_s_;
                pulse_admitted_ = retrigger_ok;
                if (pulse_admitted_) {
                    pulse_start_ = steady_now;
                    last_pulse_start_ = steady_now;
                    pulse_ever_admitted_ = true;
                }
            } else if (!pulse_requested) {
                pulse_request_nonzero_ = false;
                pulse_admitted_ = false;
            }

            if (pulse_admitted_) {
                const double pulse_age_s =
                    std::chrono::duration<double>(steady_now - pulse_start_).count();
                if (pulse_age_s <= pulse_max_duration_s_) {
                    for (std::size_t axis = 0; axis < 3; ++axis) {
                        command[axis] += pulse[axis];
                    }
                    // This operating cap can be commissioned below the
                    // hardware maximum while still exceeding the continuous
                    // budget for a strictly guarded transient.
                    limit(command, 0, peak_max_force_);
                } else {
                    pulse_admitted_ = false;
                }
            }
        }
        // Independent last-line hardware backstop. Configuration validation
        // guarantees peak_max_force_ <= max_force_, but keep both boundaries
        // explicit so future changes cannot bypass the device limit.
        limit(command, 0, max_force_);
        if (enable_torque_) {
            limit(command, 3, max_torque_);
        } else {
            command[3] = 0.0;
            command[4] = 0.0;
            command[5] = 0.0;
        }
        geometry_msgs::msg::Wrench output;
        output.force.x = command[0]; output.force.y = command[1]; output.force.z = command[2];
        output.torque.x = command[3]; output.torque.y = command[4]; output.torque.z = command[5];
        final_pub_->publish(output);
    }

    std::mutex mutex_;
    TimedWrench external_{}, joystick_{}, pulse_{};
    std::array<double, 3> position_{}, velocity_{}, hold_position_{};
    SteadyTime pose_stamp_{}, velocity_stamp_{};
    bool deadman_pressed_{false}, joystick_mode_{false};
    bool pose_received_{false}, velocity_received_{false}, hold_active_{false};
    bool pulse_request_nonzero_{false}, pulse_admitted_{false}, pulse_ever_admitted_{false};
    SteadyTime pulse_start_{}, last_pulse_start_{};
    double rate_hz_{250.0}, max_force_{20.0}, continuous_max_force_{20.0};
    double peak_max_force_{20.0}, max_torque_{2.0};
    double external_timeout_s_{0.0}, joystick_timeout_s_{0.0};
    double pose_timeout_s_{0.0}, velocity_timeout_s_{0.0};
    double pulse_timeout_s_{0.10}, pulse_max_force_{6.0};
    double pulse_max_duration_s_{0.15}, pulse_min_retrigger_interval_s_{0.20};
    bool enable_torque_{true};
    bool hold_enabled_{true};
    double hold_stiffness_{35.0}, hold_damping_{4.0}, hold_max_force_{12.0};
    rclcpp::Publisher<geometry_msgs::msg::Wrench>::SharedPtr final_pub_;
    rclcpp::Subscription<geometry_msgs::msg::Wrench>::SharedPtr external_sub_, joystick_sub_, pulse_sub_;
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
