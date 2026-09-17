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
        const auto pulse_force_topic = declare_parameter<std::string>(
            "feedback.pulse.force_topic", "virtuose/pulse_force_cmd");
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
        if (!robot_to_haption_rotation_.allFinite() ||
            !((robot_to_haption_rotation_ * robot_to_haption_rotation_.transpose())
                .isApprox(Eigen::Matrix3d::Identity(), 1e-6)) ||
            std::abs(robot_to_haption_rotation_.determinant() - 1.0) > 1e-6) {
            throw std::invalid_argument(
                "feedback.robot_to_haption_rotation must be a finite proper rotation.");
        }

        force_command_pub_ = create_publisher<geometry_msgs::msg::Wrench>(force_topic, 10);
        pulse_command_pub_ = create_publisher<geometry_msgs::msg::Wrench>(
            pulse_force_topic, 10);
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

        // --- Separate transient-pulse parameters (feedback.pulse.*) ---
        // The pulse is published on its own topic. The force router first caps
        // all steady sources to the continuous device rating, then overlays
        // this channel under separate transient/peak guards.
        pulse_enabled_ = declare_parameter<bool>("feedback.pulse.enabled", false);
        const auto pulse_event_topic = declare_parameter<std::string>(
            "feedback.pulse.event_topic", "teleop/workspace_boundary_event");
        base_amplitude_ = declare_parameter<double>("feedback.pulse.amplitude_n", 3.0);
        intensity_gain_ = declare_parameter<double>(
            "feedback.pulse.intensity_gain_ns_per_m", 8.0);
        pulse_frequency_hz_ = declare_parameter<double>("feedback.pulse.frequency_hz", 60.0);
        pulse_duration_s_ = declare_parameter<double>("feedback.pulse.duration_s", 0.15);
        pulse_decay_tau_s_ = declare_parameter<double>("feedback.pulse.decay_tau_s", 0.05);
        pulse_waveform_ = declare_parameter<std::string>(
            "feedback.pulse.waveform", "damped_sine");
        pulse_direction_mode_ = declare_parameter<std::string>(
            "feedback.pulse.direction_mode", "fixed_haption");
        pulse_boundary_frame_ = declare_parameter<std::string>(
            "feedback.pulse.boundary_frame", "base_footprint");
        const auto pulse_direction = declare_parameter<std::vector<double>>(
            "feedback.pulse.direction_haption", {1.0, 0.0, 0.0});
        min_retrigger_interval_s_ = declare_parameter<double>(
            "feedback.pulse.min_retrigger_interval_s", 0.20);
        pulse_max_force_n_ = declare_parameter<double>("feedback.pulse.max_force_n", 6.0);
        require_active_arm_match_ = declare_parameter<bool>(
            "feedback.pulse.require_active_arm_match", true);

        if (pulse_waveform_ != "damped_sine" && pulse_waveform_ != "half_sine") {
            throw std::invalid_argument(
                "feedback.pulse.waveform must be 'damped_sine' or 'half_sine'.");
        }
        if (pulse_direction_mode_ != "fixed_haption" &&
            pulse_direction_mode_ != "boundary_normal_inward") {
            throw std::invalid_argument(
                "feedback.pulse.direction_mode must be 'fixed_haption' or "
                "'boundary_normal_inward'.");
        }
        if (pulse_duration_s_ <= 0.0 || pulse_max_force_n_ <= 0.0 ||
            base_amplitude_ < 0.0 || intensity_gain_ < 0.0 ||
            min_retrigger_interval_s_ < 0.0 ||
            (pulse_waveform_ == "damped_sine" &&
             (pulse_frequency_hz_ <= 0.0 || pulse_decay_tau_s_ <= 0.0))) {
            throw std::invalid_argument(
                "feedback.pulse timing, cap, amplitude, and gain parameters are invalid.");
        }

        if (pulse_direction.size() != 3U) {
            throw std::invalid_argument(
                "feedback.pulse.direction_haption must have exactly 3 elements.");
        }
        pulse_dir_haption_ = Eigen::Vector3d(
            pulse_direction[0], pulse_direction[1], pulse_direction[2]);
        const double direction_norm = pulse_dir_haption_.norm();
        if (direction_norm < 1e-9 || !std::isfinite(direction_norm)) {
            throw std::invalid_argument(
                "feedback.pulse.direction_haption must be a non-zero vector.");
        }
        pulse_dir_haption_ /= direction_norm;

        // Subscribe only when enabled. The router still receives an explicit
        // zero pulse every control tick when no transient is active.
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
                "Boundary pulse enabled on '%s' -> '%s' (%s, direction=%s, cap %.2f N).",
                pulse_event_topic.c_str(), pulse_force_topic.c_str(), pulse_waveform_.c_str(),
                pulse_direction_mode_.c_str(), pulse_max_force_n_);
        }

        RCLCPP_INFO(get_logger(), "Haptic feedback ready: %s at %.1f Hz.",
            force_topic.c_str(), rate_hz);
    }

    ~HapticStrategyBase() override { publish_zero_force(); }

protected:
    virtual geometry_msgs::msg::Wrench compute_feedback_force() = 0;

    void publish_zero_force() {
        force_command_pub_->publish(geometry_msgs::msg::Wrench{});
        pulse_command_pub_->publish(geometry_msgs::msg::Wrench{});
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

    // Gate an incoming WorkspaceBoundaryEvent and start a pulse. In the
    // Desktop mode, event.normal is the OUTWARD workspace normal in the robot
    // frame. Its negative is rotated once into the Haption frame so the pulse
    // pushes the operator back toward the valid workspace. Invalid/misframed
    // normals suppress the pulse rather than producing a misleading cue.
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
            if (pulse_direction_mode_ == "boundary_normal_inward") {
                if (!pulse_boundary_frame_.empty() &&
                    e.header.frame_id != pulse_boundary_frame_) {
                    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                        "Ignoring boundary pulse in frame '%s'; expected '%s'.",
                        e.header.frame_id.c_str(), pulse_boundary_frame_.c_str());
                    return;
                }
                const Eigen::Vector3d outward_robot{
                    e.normal.x, e.normal.y, e.normal.z};
                const double normal_norm = outward_robot.norm();
                if (normal_norm < 1e-9 || !std::isfinite(normal_norm)) {
                    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                        "Ignoring boundary pulse with an invalid outward normal.");
                    return;
                }
                pulse_dir_haption_ = robot_to_haption_rotation_ *
                    (-outward_robot / normal_norm);
                pulse_dir_haption_.normalize();
            }
            pulse_amplitude_ = std::min(
                base_amplitude_ + intensity_gain_ * std::max(0.0, e.outward_speed),
                pulse_max_force_n_);
            trigger_time_ = now();
            last_trigger_ = trigger_time_;
            pulse_active_ = true;
        }
    }

    // Compute a pulse already expressed in the Haption frame. half_sine is a
    // single non-negative lobe: smooth at both endpoints and never reverses
    // the informative inward direction. damped_sine preserves the legacy
    // vibration option for non-Desktop profiles.
    Eigen::Vector3d compute_pulse_force_haption(double t) const {
        if (!pulse_active_ || t < 0.0 || t > pulse_duration_s_) {
            return Eigen::Vector3d::Zero();
        }
        double waveform = 0.0;
        if (pulse_waveform_ == "half_sine") {
            waveform = std::sin(M_PI * t / pulse_duration_s_);
        } else {
            waveform = std::exp(-t / pulse_decay_tau_s_) *
                std::sin(2.0 * M_PI * pulse_frequency_hz_ * t);
        }
        Eigen::Vector3d f = pulse_amplitude_ * waveform * pulse_dir_haption_;
        const double magnitude = f.norm();
        if (magnitude > pulse_max_force_n_) {
            f *= (pulse_max_force_n_ / magnitude);
        }
        return f;
    }

    void timer_callback() {
        try {
            if (require_enable_signal_ && !feedback_enabled_.load()) {
                pulse_active_ = false;
                publish_zero_force();
                return;
            }
            const auto robot_wrench = compute_feedback_force();
            const Eigen::Vector3d f_fb = robot_to_haption_rotation_ * limit_vector(
                {robot_wrench.force.x, robot_wrench.force.y, robot_wrench.force.z}, max_force_);
            // Compute the transient independently. It is deliberately NOT
            // summed here: the router owns continuous-vs-peak budgeting.
            Eigen::Vector3d f_pulse = Eigen::Vector3d::Zero();
            if (pulse_active_) {
                const double pulse_t = (now() - trigger_time_).seconds();
                f_pulse = compute_pulse_force_haption(pulse_t);
                if (pulse_t > pulse_duration_s_) {
                    // Stop recomputing once the transient has elapsed (Req. 5.2 / 8).
                    pulse_active_ = false;
                }
            }
            const Eigen::Vector3d torque = robot_to_haption_rotation_ * limit_vector(
                {robot_wrench.torque.x, robot_wrench.torque.y, robot_wrench.torque.z}, max_torque_);
            geometry_msgs::msg::Wrench command;
            command.force.x = f_fb.x(); command.force.y = f_fb.y(); command.force.z = f_fb.z();
            command.torque.x = torque.x(); command.torque.y = torque.y(); command.torque.z = torque.z();
            force_command_pub_->publish(command);
            geometry_msgs::msg::Wrench pulse_command;
            pulse_command.force.x = f_pulse.x();
            pulse_command.force.y = f_pulse.y();
            pulse_command.force.z = f_pulse.z();
            pulse_command_pub_->publish(pulse_command);
            if (log_wrench_) {
                RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
                    "Haptic continuous [%.2f %.2f %.2f], pulse [%.2f %.2f %.2f]",
                    f_fb.x(), f_fb.y(), f_fb.z(),
                    f_pulse.x(), f_pulse.y(), f_pulse.z());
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
    rclcpp::Publisher<geometry_msgs::msg::Wrench>::SharedPtr pulse_command_pub_;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr active_arm_sub_;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr feedback_enabled_sub_;
    rclcpp::TimerBase::SharedPtr control_timer_;

    // --- Separate pulse-channel state and parsed parameters (feedback.pulse.*) ---
    bool pulse_enabled_{false};
    bool require_active_arm_match_{true};
    double base_amplitude_{3.0};
    double intensity_gain_{8.0};
    double pulse_frequency_hz_{60.0};
    double pulse_duration_s_{0.15};
    double pulse_decay_tau_s_{0.05};
    std::string pulse_waveform_{"damped_sine"};
    std::string pulse_direction_mode_{"fixed_haption"};
    std::string pulse_boundary_frame_{"base_footprint"};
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
