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
#include <vector>

#include "haption_force_manager/model/haptic_types.hpp"
#include "haption_force_manager/utils/vector_limit.hpp"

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
        // While the clutch is held (feedback disabled) the sync force stays
        // constant and the guidance force fades out over this time (and back
        // in on release); 0 = instant.
        const auto clutch_guidance_fade_s = declare_parameter<double>(
            "feedback.clutch_guidance_fade_s", 0.25);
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
        active_arm_sub_ = create_subscription<std_msgs::msg::String>(
            active_arm_topic, 10,
            std::bind(&HapticStrategyBase::active_arm_callback, this, std::placeholders::_1));
        feedback_enabled_sub_ = create_subscription<std_msgs::msg::Bool>(
            enabled_topic, 10,
            [this](const std_msgs::msg::Bool::SharedPtr message) {
                feedback_enabled_.store(message->data);
            });
        if (!std::isfinite(clutch_guidance_fade_s) || clutch_guidance_fade_s < 0.0) {
            throw std::invalid_argument("feedback.clutch_guidance_fade_s must be finite and >= 0.");
        }
        // Per-tick change of guidance_gain_ (>= 1 means instant).
        guidance_gain_step_ = clutch_guidance_fade_s > 0.0
            ? 1.0 / (clutch_guidance_fade_s * rate_hz) : 1.0;
        const auto period = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::duration<double>(1.0 / rate_hz));
        control_timer_ = create_wall_timer(period, std::bind(&HapticStrategyBase::timer_callback, this));

        RCLCPP_INFO(get_logger(), "Haptic feedback ready: %s at %.1f Hz.",
            force_topic.c_str(), rate_hz);
    }

    ~HapticStrategyBase() override { publish_zero_force(); }

protected:
    // The two force sources, in the ROBOT frame and before any limiting.
    // They are kept apart so the clutch hold can freeze one and fade the
    // other during a clutch hold (see timer_callback()).
    struct FeedbackParts {
        Wrench6d sync;
        Wrench6d guidance;
    };
    virtual FeedbackParts compute_feedback_parts() = 0;

    void publish_zero_force() {
        force_command_pub_->publish(geometry_msgs::msg::Wrench{});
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

    void timer_callback() {
        try {
            // Clutch held (feedback disabled): the sync force stays at its
            // last value and the guidance force fades out (guidance would be
            // a stale bias while the operator only repositions the handle).
            // On release guidance fades back in AND the sync force is blended
            // from the held value to the live one over the same fade: the live
            // sync spring relaxes while the clutch is held, so jumping to it
            // in one tick is a step of up to ~1 N (measured on hardware).
            const bool clutch_held = require_enable_signal_ && !feedback_enabled_.load();
            guidance_gain_ = clutch_held
                ? std::max(0.0, guidance_gain_ - guidance_gain_step_)
                : std::min(1.0, guidance_gain_ + guidance_gain_step_);
            if (clutch_held) {
                sync_blend_ = 0.0;
                sync_blend_from_ = sync_output_;
            } else {
                last_parts_ = compute_feedback_parts();
                sync_blend_ = std::min(1.0, sync_blend_ + guidance_gain_step_);
                sync_output_ = last_parts_.sync;
                if (sync_blend_ < 1.0) {
                    sync_output_.force = (1.0 - sync_blend_) * sync_blend_from_.force
                        + sync_blend_ * last_parts_.sync.force;
                    sync_output_.torque = (1.0 - sync_blend_) * sync_blend_from_.torque
                        + sync_blend_ * last_parts_.sync.torque;
                }
            }
            Wrench6d robot_wrench = sync_output_;
            robot_wrench.force += guidance_gain_ * last_parts_.guidance.force;
            robot_wrench.torque += guidance_gain_ * last_parts_.guidance.torque;
            const Eigen::Vector3d f_fb = robot_to_haption_rotation_ * limit_vector(
                robot_wrench.force, max_force_);
            const Eigen::Vector3d torque = robot_to_haption_rotation_ * limit_vector(
                robot_wrench.torque, max_torque_);
            geometry_msgs::msg::Wrench command;
            command.force.x = f_fb.x(); command.force.y = f_fb.y(); command.force.z = f_fb.z();
            command.torque.x = torque.x(); command.torque.y = torque.y(); command.torque.z = torque.z();
            force_command_pub_->publish(command);
            if (log_wrench_) {
                RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
                    "Haptic command [%.2f %.2f %.2f]", f_fb.x(), f_fb.y(), f_fb.z());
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
    // Last sources computed while feedback was enabled, and the ramping
    // gain applied to the guidance part (1 = full, 0 = faded out).
    FeedbackParts last_parts_;
    // Sync wrench actually applied (held during the clutch, blended back to the
    // live one after release) and the blend state: 1 = live, 0 = still the
    // value held at the release.
    Wrench6d sync_output_;
    Wrench6d sync_blend_from_;
    double sync_blend_{1.0};
    double guidance_gain_{1.0};
    double guidance_gain_step_{1.0};
    Eigen::Matrix3d robot_to_haption_rotation_{Eigen::Matrix3d::Identity()};
    rclcpp::Publisher<geometry_msgs::msg::Wrench>::SharedPtr force_command_pub_;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr active_arm_sub_;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr feedback_enabled_sub_;
    rclcpp::TimerBase::SharedPtr control_timer_;
};

}  // namespace haption_force_manager

#endif  // HAPTION_FORCE_MANAGER_HAPTIC_STRATEGY_BASE_HPP_
