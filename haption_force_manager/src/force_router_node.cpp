#include <array>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <functional>
#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <geometry_msgs/msg/wrench.hpp>
#include <mutex>
#include <rclcpp/rclcpp.hpp>
#include <stdexcept>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/string.hpp>

#include "haption_force_manager/components/haptic_cue_component.hpp"
#include "haption_force_manager/utils/vector_limit.hpp"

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
        // max_force_ is the absolute hardware backstop. Steady sources
        // (external + joystick + deadman-hold) are independently capped at
        // continuous_max_force_ first, then the backstop applies again as a
        // last-line guard.
        max_force_ = declare_parameter<double>("router.max_force_n", 20.0);
        continuous_max_force_ = declare_parameter<double>(
            "router.continuous_max_force_n", max_force_);
        max_torque_ = declare_parameter<double>("router.max_torque_nm", 2.0);
        external_timeout_s_ = declare_parameter<double>(
            "router.inputs.external_timeout_s", 0.0);
        joystick_timeout_s_ = declare_parameter<double>(
            "router.inputs.joystick_timeout_s", 0.0);
        pose_timeout_s_ = declare_parameter<double>(
            "router.inputs.pose_timeout_s", 0.0);
        velocity_timeout_s_ = declare_parameter<double>(
            "router.inputs.velocity_timeout_s", 0.0);
        // router.hold_max_force_n bounds BOTH parking springs below (deadman
        // hold and ownership hold): they never run concurrently -- ownership
        // hold overrides deadman hold whenever the grasp module owns the arm
        // -- and have always been configured to the same cap, since both
        // exist for the same purpose (hold the released handle stationary),
        // differing only in stiffness/damping.
        hold_max_force_ = declare_parameter<double>("router.hold_max_force_n", 12.0);
        hold_enabled_ = declare_parameter<bool>("router.deadman_hold.enabled", true);
        hold_stiffness_ = declare_parameter<double>("router.deadman_hold.linear_stiffness_n_per_m", 35.0);
        hold_damping_ = declare_parameter<double>("router.deadman_hold.linear_damping_ns_per_m", 4.0);
        // --- Ownership: while an autonomous component (the grasp module) owns
        // the operator's arm the device is parked with a stiffer hold, all
        // feedback forces are suppressed and a light constant vibration tells
        // the operator that the device is not in control. ---
        ownership_enabled_ = declare_parameter<bool>("router.ownership.enabled", true);
        const auto ownership_topic = declare_parameter<std::string>(
            "router.ownership.topic", "virtuose/autonomous_motion");
        // If the ownership flag stops arriving it is treated as "not owned"
        // (device released) rather than holding the operator's hand forever.
        ownership_timeout_s_ = declare_parameter<double>("router.ownership.timeout_s", 0.5);
        own_hold_stiffness_ = declare_parameter<double>(
            "router.ownership_hold.linear_stiffness_n_per_m", 60.0);
        own_hold_damping_ = declare_parameter<double>(
            "router.ownership_hold.linear_damping_ns_per_m", 5.0);
        own_hold_release_ramp_s_ = declare_parameter<double>(
            "router.ownership_hold.release_ramp_s", 0.3);
        const auto cue_topic = declare_parameter<std::string>(
            "router.cue.topic", "virtuose/haptic_cue");
        // Cues go on their own topic so the bridge can add them after its slew
        // limit (10 N/s would flatten a buzz or a 50 ms tap). false = fold them
        // into the final wrench instead (only useful without the bridge).
        cue_separate_channel_ = declare_parameter<bool>("router.cue.separate_channel", true);
        const auto cue_force_topic = declare_parameter<std::string>(
            "router.cue.force_topic", "virtuose/cue_force_cmd");
        // The cues' own force budget: they are bounded by it independently of
        // the sustained forces, which keep what is left of router.max_force_n
        // (haption_interface applies the same split with virtuose.cue_budget_n,
        // which must be at least this large so it never clips a cue).
        cue_max_force_ = declare_parameter<double>("router.cue.max_force_n", 4.0);
        if (!std::isfinite(cue_max_force_) || cue_max_force_ <= 0.0 || cue_max_force_ >= max_force_) {
            throw std::invalid_argument(
                "router.cue.max_force_n must be positive, finite and below router.max_force_n.");
        }
        const auto cue_axis = declare_parameter<std::vector<double>>(
            "router.cue.axis", {0.0, 0.0, 1.0});
        haption_force_manager::HapticCueConfig cue_config;
        if (cue_axis.size() != 3U) {
            throw std::invalid_argument("router.cue.axis must have 3 values.");
        }
        cue_config.axis = Eigen::Vector3d(cue_axis[0], cue_axis[1], cue_axis[2]);
        cue_config.ownership_amplitude_n = declare_parameter<double>(
            "router.cue.ownership.amplitude_n", 0.5);
        cue_config.ownership_frequency_hz = declare_parameter<double>(
            "router.cue.ownership.frequency_hz", 40.0);
        cue_config.ownership_ramp_s = declare_parameter<double>(
            "router.cue.ownership.ramp_s", 0.15);
        cue_config.pulse_frequency_hz = declare_parameter<double>(
            "router.cue.pulse_frequency_hz", 50.0);
        cue_config.ready_peak_n = declare_parameter<double>("router.cue.ready.peak_n", 2.0);
        cue_config.ready_duration_s = declare_parameter<double>(
            "router.cue.ready.duration_s", 0.24);
        cue_config.lost_peak_n = declare_parameter<double>("router.cue.lost.peak_n", 2.0);
        cue_config.lost_duration_s = declare_parameter<double>(
            "router.cue.lost.duration_s", 0.16);
        cue_config.lost_gap_s = declare_parameter<double>("router.cue.lost.gap_s", 0.08);
        cue_config.lost_count = static_cast<int>(declare_parameter<int>("router.cue.lost.count", 2));
        cue_config.retrigger_s = declare_parameter<double>("router.cue.retrigger_s", 0.4);
        cue_ = haption_force_manager::HapticCueComponent(cue_config);
        if (!std::isfinite(ownership_timeout_s_) || ownership_timeout_s_ < 0.0 ||
            !std::isfinite(own_hold_stiffness_) || own_hold_stiffness_ < 0.0 ||
            !std::isfinite(own_hold_damping_) || own_hold_damping_ < 0.0 ||
            !std::isfinite(own_hold_release_ramp_s_) || own_hold_release_ramp_s_ <= 0.0) {
            throw std::invalid_argument("router.ownership* parameters must be finite and non-negative "
                                        "(max_force_n and release_ramp_s positive).");
        }

        const std::array<double, 9> finite_parameters{
            rate_hz_, max_force_, continuous_max_force_, max_torque_,
            external_timeout_s_, joystick_timeout_s_, pose_timeout_s_, velocity_timeout_s_,
            hold_stiffness_};
        if (!std::all_of(finite_parameters.begin(), finite_parameters.end(),
                [](double value) { return std::isfinite(value); }) ||
            !std::isfinite(hold_damping_) || !std::isfinite(hold_max_force_)) {
            throw std::invalid_argument("Router numeric parameters must be finite.");
        }
        if (rate_hz_ <= 0.0 || max_force_ <= 0.0 || max_torque_ <= 0.0 ||
            continuous_max_force_ <= 0.0 || continuous_max_force_ > max_force_) {
            throw std::invalid_argument(
                "Require 0 < router.continuous_max_force_n <= router.max_force_n "
                "and a positive rate.");
        }
        if (external_timeout_s_ < 0.0 || joystick_timeout_s_ < 0.0 ||
            pose_timeout_s_ < 0.0 || velocity_timeout_s_ < 0.0 ||
            hold_stiffness_ < 0.0 || hold_damping_ < 0.0 || hold_max_force_ <= 0.0) {
            throw std::invalid_argument(
                "Router timeouts/caps must be non-negative.");
        }

        final_pub_ = create_publisher<geometry_msgs::msg::Wrench>(final_topic, 10);
        cue_pub_ = create_publisher<geometry_msgs::msg::Wrench>(cue_force_topic, 10);
        external_sub_ = create_subscription<geometry_msgs::msg::Wrench>(external_topic, 10,
            [this](const geometry_msgs::msg::Wrench::SharedPtr message) { update_wrench(external_, *message); });
        joystick_sub_ = create_subscription<geometry_msgs::msg::Wrench>(joystick_topic, 10,
            [this](const geometry_msgs::msg::Wrench::SharedPtr message) { update_wrench(joystick_, *message); });
        deadman_sub_ = create_subscription<std_msgs::msg::Bool>(deadman_topic, 10,
            [this](const std_msgs::msg::Bool::SharedPtr message) { std::lock_guard<std::mutex> lock(mutex_); deadman_pressed_ = message->data; });
        joystick_mode_sub_ = create_subscription<std_msgs::msg::Bool>(joystick_mode_topic, 10,
            [this](const std_msgs::msg::Bool::SharedPtr message) { std::lock_guard<std::mutex> lock(mutex_); joystick_mode_ = message->data; });
        ownership_sub_ = create_subscription<std_msgs::msg::Bool>(ownership_topic, 10,
            [this](const std_msgs::msg::Bool::SharedPtr message) {
                std::lock_guard<std::mutex> lock(mutex_);
                owned_flag_ = message->data;
                owned_received_ = true;
                owned_stamp_ = std::chrono::steady_clock::now();
            });
        cue_sub_ = create_subscription<std_msgs::msg::String>(cue_topic, 10,
            [this](const std_msgs::msg::String::SharedPtr message) {
                std::lock_guard<std::mutex> lock(mutex_);
                if (message->data == "ready") {
                    pending_cues_.push_back(haption_force_manager::HapticCue::Ready);
                } else if (message->data == "lost") {
                    pending_cues_.push_back(haption_force_manager::HapticCue::Lost);
                } else {
                    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                        "Ignoring unknown haptic cue '%s'.", message->data.c_str());
                }
                // Never let a stalled timer accumulate a backlog of stale cues.
                while (pending_cues_.size() > 4U) pending_cues_.pop_front();
            });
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
            "Force budgets: continuous %.2f N, hardware backstop %.2f N.",
            continuous_max_force_, max_force_);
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

    // Thin adapter over the package's single shared norm-cap
    // (haption_force_manager::limit_vector) for this class's std::array<double, 6>
    // wrench representation: every force/torque clamp in this router -- hold
    // terms, the continuous budget, the cue, and the final hardware backstop
    // -- goes through this one function.
    static void limit(std::array<double, 6> & wrench, std::size_t offset, double maximum) {
        const Eigen::Vector3d limited = haption_force_manager::limit_vector(
            Eigen::Vector3d(wrench[offset], wrench[offset + 1], wrench[offset + 2]), maximum);
        wrench[offset] = limited.x();
        wrench[offset + 1] = limited.y();
        wrench[offset + 2] = limited.z();
    }

    void publish_command() {
        std::array<double, 6> command{};
        Eigen::Vector3d cue_force = Eigen::Vector3d::Zero();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const auto steady_now = std::chrono::steady_clock::now();
            const double nominal_dt = 1.0 / rate_hz_;
            double dt = nominal_dt;
            if (last_tick_valid_) {
                dt = std::clamp(std::chrono::duration<double>(steady_now - last_tick_).count(),
                                0.5 * nominal_dt, 4.0 * nominal_dt);
            }
            last_tick_ = steady_now;
            last_tick_valid_ = true;

            const bool owned = ownership_enabled_ && owned_flag_ &&
                is_fresh(owned_received_, owned_stamp_, steady_now, ownership_timeout_s_);
            const bool owned_rising = owned && !was_owned_;
            was_owned_ = owned;
            cue_.set_owned(owned);
            while (!pending_cues_.empty()) {
                cue_.trigger(pending_cues_.front());
                pending_cues_.pop_front();
            }

            // While owned the operator has no control: feedback forces are
            // suppressed (they would drag the handle against the gripper).
            const auto external = owned ? std::array<double, 6>{} :
                fresh_wrench(external_, steady_now, external_timeout_s_);
            const auto joystick = owned ? std::array<double, 6>{} :
                fresh_wrench(joystick_, steady_now, joystick_timeout_s_);

            const bool pose_fresh = is_fresh(
                pose_received_, pose_stamp_, steady_now, pose_timeout_s_);
            const bool velocity_fresh = is_fresh(
                velocity_received_, velocity_stamp_, steady_now, velocity_timeout_s_);

            // Ownership hold: full strength while owned, faded out afterwards
            // so the handle is not released with a kick.
            if (owned) {
                own_hold_gain_ = 1.0;
            } else {
                own_hold_gain_ = std::max(0.0, own_hold_gain_ - dt / own_hold_release_ramp_s_);
            }
            std::array<double, 6> hold{};
            if (own_hold_gain_ > 0.0 && pose_fresh) {
                if (owned_rising || !own_hold_active_) {
                    own_hold_position_ = position_;
                    own_hold_active_ = true;
                }
                for (std::size_t axis = 0; axis < 3; ++axis) {
                    const double velocity = velocity_fresh ? velocity_[axis] : 0.0;
                    hold[axis] = -own_hold_stiffness_ * (position_[axis] - own_hold_position_[axis])
                        - own_hold_damping_ * velocity;
                }
                limit(hold, 0, hold_max_force_);
                for (std::size_t axis = 0; axis < 3; ++axis) hold[axis] *= own_hold_gain_;
                hold_active_ = false;
            } else if (own_hold_gain_ > 0.0) {
                hold_active_ = false;  // no fresh pose: cannot hold, stay passive
            } else {
                own_hold_active_ = false;
                // Direct and clutch modes park the unheld device. In joystick
                // mode, its own centering spring owns the released-handle
                // behaviour.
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
            }

            // Every persistent source is inside the continuous budget.
            for (std::size_t index = 0; index < command.size(); ++index) {
                command[index] = external[index] + joystick[index] + hold[index];
            }
            limit(command, 0, continuous_max_force_);
            cue_force = cue_.compute(dt);
        }
        // Cues (ownership buzz, ready/lost taps) are transient, outside the
        // continuous budget, bounded by cue_max_force_ and the hardware
        // backstop. Normally on their own topic (see cue_separate_channel_).
        cue_force = haption_force_manager::limit_vector(cue_force, cue_max_force_);
        if (cue_separate_channel_) {
            geometry_msgs::msg::Wrench cue_output;
            cue_output.force.x = cue_force.x(); cue_output.force.y = cue_force.y();
            cue_output.force.z = cue_force.z();
            cue_pub_->publish(cue_output);
        } else {
            // Folded in: the sustained force keeps what the cue budget leaves
            // free, so the cue is not clipped by the backstop below.
            limit(command, 0, max_force_ - cue_max_force_);
            for (std::size_t axis = 0; axis < 3; ++axis) command[axis] += cue_force[axis];
        }
        // Independent last-line hardware backstop. Configuration validation
        // guarantees continuous_max_force_ <= max_force_, but keep both
        // boundaries explicit so future changes cannot bypass the device limit.
        limit(command, 0, max_force_);
        limit(command, 3, max_torque_);
        geometry_msgs::msg::Wrench output;
        output.force.x = command[0]; output.force.y = command[1]; output.force.z = command[2];
        output.torque.x = command[3]; output.torque.y = command[4]; output.torque.z = command[5];
        final_pub_->publish(output);
    }

    std::mutex mutex_;
    TimedWrench external_{}, joystick_{};
    std::array<double, 3> position_{}, velocity_{}, hold_position_{};
    SteadyTime pose_stamp_{}, velocity_stamp_{};
    bool deadman_pressed_{false}, joystick_mode_{false};
    bool pose_received_{false}, velocity_received_{false}, hold_active_{false};
    double rate_hz_{250.0}, max_force_{20.0}, continuous_max_force_{20.0};
    double max_torque_{2.0};
    double external_timeout_s_{0.0}, joystick_timeout_s_{0.0};
    double pose_timeout_s_{0.0}, velocity_timeout_s_{0.0};
    bool hold_enabled_{true};
    double hold_stiffness_{35.0}, hold_damping_{4.0}, hold_max_force_{12.0};
    // Ownership (grasp module drives the arm): hold, suppression, cues.
    bool cue_separate_channel_{true};
    double cue_max_force_{4.0};
    rclcpp::Publisher<geometry_msgs::msg::Wrench>::SharedPtr cue_pub_;
    bool ownership_enabled_{true};
    double ownership_timeout_s_{0.5};
    double own_hold_stiffness_{60.0}, own_hold_damping_{5.0};
    double own_hold_release_ramp_s_{0.3};
    double own_hold_gain_{0.0};
    std::array<double, 3> own_hold_position_{};
    bool own_hold_active_{false};
    bool owned_flag_{false}, owned_received_{false}, was_owned_{false};
    SteadyTime owned_stamp_{};
    SteadyTime last_tick_{};
    bool last_tick_valid_{false};
    haption_force_manager::HapticCueComponent cue_;
    std::deque<haption_force_manager::HapticCue> pending_cues_;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr ownership_sub_;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr cue_sub_;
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
