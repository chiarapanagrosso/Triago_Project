#ifndef HAPTION_FORCE_MANAGER_HAPTIC_STRATEGY_BASE_HPP_
#define HAPTION_FORCE_MANAGER_HAPTIC_STRATEGY_BASE_HPP_

#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <atomic>
#include <functional>
#include <geometry_msgs/msg/wrench.hpp>
#include <mutex>
#include <rclcpp/rclcpp.hpp>
#include <stdexcept>
#include <std_msgs/msg/string.hpp>
#include <std_msgs/msg/bool.hpp>
#include <string>
#include <triago_qp_msgs/msg/workspace_boundary_event.hpp>
#include <vector>

namespace haption_force_manager {

class HapticStrategyBase : public rclcpp::Node {
public:
    enum class ActiveArm { NONE, LEFT, RIGHT };

    explicit HapticStrategyBase(
        const rclcpp::NodeOptions & options,
        const std::string & node_name = "haption_force_manager")
    : Node(node_name, options) {
        const auto force_topic = declare_parameter<std::string>(
            "feedback.force_topic", "virtuose/external_force_cmd");
        const auto active_arm_topic = declare_parameter<std::string>(
            "feedback.active_arm_topic", "virtuose/active_arm");
        const auto enabled_topic = declare_parameter<std::string>(
            "feedback.enabled_topic", "virtuose/feedback_enabled");
        require_enable_signal_ = declare_parameter<bool>("feedback.require_enable_signal", true);
        const auto rate_hz = declare_parameter<double>("feedback.publish_rate_hz", 250.0);
        max_force_ = declare_parameter<double>("feedback.max_force_n", 10.0);
        max_torque_ = declare_parameter<double>("feedback.max_torque_nm", 1.0);
        log_wrench_ = declare_parameter<bool>("feedback.log_wrench", false);
        const auto rotation_values = declare_parameter<std::vector<double>>(
            "feedback.robot_to_haption_rotation",
            {-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0});
        if (rate_hz <= 0.0 || rotation_values.size() != 9U) {
            throw std::invalid_argument(
                "feedback.publish_rate_hz must be positive and the frame rotation must have 9 values.");
        }
        robot_to_haption_rotation_ = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(
            rotation_values.data());

        force_command_pub_ = create_publisher<geometry_msgs::msg::Wrench>(force_topic, 10);
        active_arm_sub_ = create_subscription<std_msgs::msg::String>(
            active_arm_topic, 10,
            std::bind(&HapticStrategyBase::active_arm_callback, this, std::placeholders::_1));
        feedback_enabled_sub_ = create_subscription<std_msgs::msg::Bool>(
            enabled_topic, 10,
            [this](const std_msgs::msg::Bool::SharedPtr message) {
                feedback_enabled_.store(message->data);
            });
        const auto period = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::duration<double>(1.0 / rate_hz));
        control_timer_ = create_wall_timer(period, std::bind(&HapticStrategyBase::timer_callback, this));

        // --- Pulse overlay parameters (feedback.pulse.*) ---
        pulse_enabled_ = declare_parameter<bool>("feedback.pulse.enabled", false);
        const auto pulse_event_topic = declare_parameter<std::string>(
            "feedback.pulse.event_topic", "teleop/workspace_boundary_event");
        base_amplitude_ = declare_parameter<double>("feedback.pulse.amplitude_n", 3.0);
        intensity_gain_ = declare_parameter<double>(
            "feedback.pulse.intensity_gain_ns_per_m", 8.0);
        pulse_frequency_hz_ = declare_parameter<double>("feedback.pulse.frequency_hz", 60.0);
        pulse_duration_s_ = declare_parameter<double>("feedback.pulse.duration_s", 0.15);
        pulse_decay_tau_s_ = declare_parameter<double>("feedback.pulse.decay_tau_s", 0.05);
        const auto pulse_direction = declare_parameter<std::vector<double>>(
            "feedback.pulse.direction_haption", {1.0, 0.0, 0.0});
        min_retrigger_interval_s_ = declare_parameter<double>(
            "feedback.pulse.min_retrigger_interval_s", 0.20);
        pulse_max_force_n_ = declare_parameter<double>("feedback.pulse.max_force_n", 6.0);
        require_active_arm_match_ = declare_parameter<bool>(
            "feedback.pulse.require_active_arm_match", true);

        if (pulse_direction.size() != 3U) {
            throw std::invalid_argument(
                "feedback.pulse.direction_haption must have exactly 3 elements.");
        }
        pulse_dir_haption_ = Eigen::Vector3d(
            pulse_direction[0], pulse_direction[1], pulse_direction[2]);
        const double direction_norm = pulse_dir_haption_.norm();
        if (direction_norm < 1e-9) {
            throw std::invalid_argument(
                "feedback.pulse.direction_haption must be a non-zero vector.");
        }
        pulse_dir_haption_ /= direction_norm;

        if (pulse_max_force_n_ > max_force_) {
            RCLCPP_WARN(get_logger(),
                "feedback.pulse.max_force_n (%.2f) exceeds feedback.max_force_n (%.2f); "
                "clamping the pulse cap to the latter.",
                pulse_max_force_n_, max_force_);
            pulse_max_force_n_ = max_force_;
        }

        // Subscribe to boundary events ONLY when the pulse overlay is enabled, so that
        // behaviour is byte-for-byte identical to the legacy node when disabled.
        if (pulse_enabled_) {
            trigger_time_ = now();
            last_trigger_ = now() - rclcpp::Duration::from_seconds(
                min_retrigger_interval_s_ + 1.0);
            pulse_event_sub_ = create_subscription<triago_qp_msgs::msg::WorkspaceBoundaryEvent>(
                pulse_event_topic, 10,
                [this](const triago_qp_msgs::msg::WorkspaceBoundaryEvent::SharedPtr message) {
                    on_boundary_event(*message);
                });
            RCLCPP_INFO(get_logger(),
                "Boundary pulse overlay enabled on '%s' (amplitude %.2f N, cap %.2f N).",
                pulse_event_topic.c_str(), base_amplitude_, pulse_max_force_n_);
        }

        RCLCPP_INFO(get_logger(), "Haptic feedback ready: %s at %.1f Hz.",
            force_topic.c_str(), rate_hz);
    }

    ~HapticStrategyBase() override { publish_zero_force(); }

protected:
    virtual geometry_msgs::msg::Wrench compute_feedback_force() = 0;

    void publish_zero_force() {
        force_command_pub_->publish(geometry_msgs::msg::Wrench{});
    }

    static Eigen::Vector3d limit_vector(const Eigen::Vector3d & vector, double limit) {
        const auto magnitude = vector.norm();
        return limit > 0.0 && magnitude > limit ? vector * (limit / magnitude) : vector;
    }

    ActiveArm current_active_arm_{ActiveArm::NONE};
    std::mutex data_mutex_;

private:
    void active_arm_callback(const std_msgs::msg::String::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        if (msg->data == "left") {
            current_active_arm_ = ActiveArm::LEFT;
        } else if (msg->data == "right") {
            current_active_arm_ = ActiveArm::RIGHT;
        } else {
            current_active_arm_ = ActiveArm::NONE;
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
                "Unknown active arm '%s'; feedback disabled.", msg->data.c_str());
        }
    }

    // on_boundary_event: gate an incoming WorkspaceBoundaryEvent and (re)start a pulse.
    // Task 8.2 will consume trigger_time_/pulse_amplitude_/pulse_active_ inside the
    // timer_callback to sum the damped-sinusoid pulse with the continuous feedback.
    void on_boundary_event(const triago_qp_msgs::msg::WorkspaceBoundaryEvent & e) {
        ActiveArm active_arm;
        {
            std::lock_guard<std::mutex> lock(data_mutex_);
            active_arm = current_active_arm_;
        }
        const bool arm_ok = !require_active_arm_match_ ||
            (e.arm == "left" && active_arm == ActiveArm::LEFT) ||
            (e.arm == "right" && active_arm == ActiveArm::RIGHT);
        const bool rate_ok = (now() - last_trigger_).seconds() >= min_retrigger_interval_s_;
        if (pulse_enabled_ && arm_ok && feedback_enabled_.load() && rate_ok) {
            pulse_amplitude_ = std::min(
                base_amplitude_ + intensity_gain_ * e.outward_speed, pulse_max_force_n_);
            trigger_time_ = now();
            last_trigger_ = trigger_time_;
            pulse_active_ = true;
        }
    }

    // compute_pulse_force_haption: damped-sinusoid pulse expressed directly in the
    // Haption frame. Returns zero outside the active window [0, duration] and is
    // self-clamped so ||f|| <= pulse_max_force_n_ (Requirements 5.1, 5.2, 6.3).
    // The pulse contributes zero torque by design (Requirement 5.4).
    Eigen::Vector3d compute_pulse_force_haption(double t) const {
        if (!pulse_active_ || t < 0.0 || t > pulse_duration_s_) {
            return Eigen::Vector3d::Zero();
        }
        const double env = std::exp(-t / pulse_decay_tau_s_);
        const double osc = std::sin(2.0 * M_PI * pulse_frequency_hz_ * t);
        Eigen::Vector3d f = pulse_amplitude_ * env * osc * pulse_dir_haption_;
        const double magnitude = f.norm();
        if (magnitude > pulse_max_force_n_) {
            f *= (pulse_max_force_n_ / magnitude);
        }
        return f;
    }

    void timer_callback() {
        try {
            if (require_enable_signal_ && !feedback_enabled_.load()) {
                publish_zero_force();
                return;
            }
            const auto robot_wrench = compute_feedback_force();
            const Eigen::Vector3d f_fb = robot_to_haption_rotation_ * limit_vector(
                {robot_wrench.force.x, robot_wrench.force.y, robot_wrench.force.z}, max_force_);
            // Damped-sinusoid pulse overlay (already in the Haption frame). Summed with
            // the continuous feedback and re-clamped to feedback.max_force_n so the
            // combined command respects the primary haptic invariant (Requirements 6.1,
            // 6.2). When the pulse is disabled/inactive this stays zero, leaving the
            // published force byte-for-byte identical to the legacy path. The time
            // subtraction is guarded so it never runs (and never risks a clock mismatch)
            // unless a pulse is actually active.
            Eigen::Vector3d f_pulse = Eigen::Vector3d::Zero();
            if (pulse_active_) {
                const double pulse_t = (now() - trigger_time_).seconds();
                f_pulse = compute_pulse_force_haption(pulse_t);
                if (pulse_t > pulse_duration_s_) {
                    // Stop recomputing once the transient has elapsed (Req. 5.2 / 8).
                    pulse_active_ = false;
                }
            }
            const Eigen::Vector3d force = limit_vector(f_fb + f_pulse, max_force_);
            // Torque path unchanged: the pulse is a pure force and adds zero torque
            // (Requirement 5.4).
            const Eigen::Vector3d torque = robot_to_haption_rotation_ * limit_vector(
                {robot_wrench.torque.x, robot_wrench.torque.y, robot_wrench.torque.z}, max_torque_);
            geometry_msgs::msg::Wrench command;
            command.force.x = force.x(); command.force.y = force.y(); command.force.z = force.z();
            command.torque.x = torque.x(); command.torque.y = torque.y(); command.torque.z = torque.z();
            force_command_pub_->publish(command);
            if (log_wrench_) {
                RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
                    "Haptic wrench [%.2f %.2f %.2f] [%.2f %.2f %.2f]",
                    force.x(), force.y(), force.z(), torque.x(), torque.y(), torque.z());
            }
        } catch (const std::exception & error) {
            RCLCPP_ERROR(get_logger(), "Feedback computation failed: %s", error.what());
            publish_zero_force();
        }
    }

    double max_force_{10.0};
    double max_torque_{1.0};
    bool log_wrench_{false};
    bool require_enable_signal_{true};
    std::atomic_bool feedback_enabled_{false};
    Eigen::Matrix3d robot_to_haption_rotation_{Eigen::Matrix3d::Identity()};
    rclcpp::Publisher<geometry_msgs::msg::Wrench>::SharedPtr force_command_pub_;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr active_arm_sub_;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr feedback_enabled_sub_;
    rclcpp::TimerBase::SharedPtr control_timer_;

    // --- Pulse overlay state and parsed parameters (feedback.pulse.*) ---
    bool pulse_enabled_{false};
    bool require_active_arm_match_{true};
    double base_amplitude_{3.0};
    double intensity_gain_{8.0};
    double pulse_frequency_hz_{60.0};
    double pulse_duration_s_{0.15};
    double pulse_decay_tau_s_{0.05};
    double min_retrigger_interval_s_{0.20};
    double pulse_max_force_n_{6.0};
    double pulse_amplitude_{0.0};
    bool pulse_active_{false};
    Eigen::Vector3d pulse_dir_haption_{1.0, 0.0, 0.0};
    rclcpp::Time trigger_time_;
    rclcpp::Time last_trigger_;
    rclcpp::Subscription<triago_qp_msgs::msg::WorkspaceBoundaryEvent>::SharedPtr pulse_event_sub_;
};

}  // namespace haption_force_manager

#endif  // HAPTION_FORCE_MANAGER_HAPTIC_STRATEGY_BASE_HPP_
