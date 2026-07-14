#ifndef HAPTION_FORCE_MANAGER_TRAJECTORY_GUIDANCE_STRATEGY_HPP_
#define HAPTION_FORCE_MANAGER_TRAJECTORY_GUIDANCE_STRATEGY_HPP_

#include "haption_force_manager/components/guidance_feedback_component.hpp"
#include "haption_force_manager/haption_strategy_base.hpp"
#include "haption_force_manager/ros_conversions.hpp"
#include "triago_qp_msgs/msg/qp_state.hpp"
#include "triago_qp_msgs/msg/qp_target.hpp"
#include <Eigen/Geometry>
#include <atomic>
#include <algorithm>
#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/vector3.hpp>
#include <limits>
#include <std_msgs/msg/float64.hpp>

namespace haption_force_manager {

// TrajectoryGuidanceStrategy renders a COVARIANCE-SCALED IMPEDANCE that carries
// the Haption handle along the learned ProDMP trajectory. The arbitrator
// publishes, at the current progress phase s:
//   * the guidance target mu(s) (pose) and mu_dot(s) (twist) on
//     /arbitrator/guidance_target/<arm>, and
//   * a PER-AXIS stiffness scale in [0,1] on
//     /arbitrator/guidance_stiffness_scale_lin, derived from the trajectory
//     covariance (k_axis = sigma_ref^2 / (sigma_ref^2 + Var_axis)): ~1 where
//     the demonstrations agreed (stiff, guide firmly), ~0 where they varied
//     (compliant, let the operator roam).
//
// The commanded force is an ATTRACTIVE spring-damper (pulls TOWARD mu(s)):
//   F = Ks .* sat(mu(s) - x)  +  Ks .* D * (mu_dot(s) - x_dot)
// where Ks = k_axis * linear_stiffness (per axis), x/x_dot are the operator's
// commanded handle pose/velocity (teleop target), sat() saturates the position
// error norm so a large offset cannot produce a violent yank, and the velocity
// term makes the device MIMIC the trajectory's motion rather than snap to a
// static point.
//
// REFACTOR NOTE (see CONTEXT.md): this strategy is now a THIN WRAPPER around
// GuidanceFeedbackComponent -- the canonical W_guide implementation shared
// with ClutchSharedAutonomyStrategy (used identically for both CF and CFB).
// All subscriptions, topic names, parameter names, and public behavior are
// UNCHANGED from before the refactor, INCLUDING the pre-existing dead
// gain_lin_/gain_ang_ subscriptions below: reading the pre-refactor
// compute_feedback_force(), `gain_lin_` was subscribed but never read, and
// `gain_ang_` was read into a local (`g_ang`) that was itself never used in
// the force/torque expressions. That is preserved byte-for-byte here (the
// subscriptions still exist for topic/wire compatibility) rather than wired
// into the new component, since silently starting to apply a previously
// dead gain would be a behavioral change out of scope for a structural
// refactor.
class TrajectoryGuidanceStrategy final : public HapticStrategyBase {
public:
    explicit TrajectoryGuidanceStrategy(const rclcpp::NodeOptions & options)
    : HapticStrategyBase(options) {
        GuidanceFeedbackConfig config;
        config.linear_stiffness = declare_parameter<double>(
            "feedback.trajectory_guidance.linear_stiffness_n_per_m", 30.0);
        // Lower default than pose_error: the orientation spring oscillated at
        // 1.0 Nm/rad when confidence pinned it stiff. Per-axis covariance
        // scaling + damping keep it stable.
        config.angular_stiffness = declare_parameter<double>(
            "feedback.trajectory_guidance.angular_stiffness_nm_per_rad", 0.3);
        // Damping toward mu_dot(s) — the "mimic" term that carries the handle
        // along the trajectory. Enabled by default (small value) for a smooth,
        // non-jerky feel.
        config.linear_damping = declare_parameter<double>(
            "feedback.trajectory_guidance.linear_damping_ns_per_m", 3.0);
        // Angular damping is REQUIRED for a stable orientation spring: without
        // it a stiff orientation spring driven by a small twist overshoots and
        // oscillates. Default > 0.
        config.angular_damping = declare_parameter<double>(
            "feedback.trajectory_guidance.angular_damping_nms_per_rad", 0.1);
        // Saturate the position-error NORM [m] before applying stiffness, so a
        // large handle-to-path offset (e.g. frame mismatch) cannot produce a
        // violent yank. Force magnitude is bounded by K * max_position_error.
        config.max_position_error = declare_parameter<double>(
            "feedback.trajectory_guidance.max_position_error_m", 0.05);
        // Saturate the orientation-error angle [rad] before applying angular
        // stiffness, so a small twist near a high-confidence pose cannot
        // command a huge restoring torque (a cause of the oscillation).
        config.max_orientation_error = declare_parameter<double>(
            "feedback.trajectory_guidance.max_orientation_error_rad", 0.2);
        // Force direction sign. +1 => attractive (pull TOWARD mu(s)); set -1
        // only if the hardware/frame convention inverts it (device pushes away).
        // NOT part of GuidanceFeedbackConfig -- see the REFACTOR NOTE above.
        force_sign_ = declare_parameter<double>(
            "feedback.trajectory_guidance.force_sign", 1.0);
        config.enable_torque = declare_parameter<bool>(
            "feedback.trajectory_guidance.enable_torque", true);
        // Legacy trajectory_guidance never exposed a force/torque cap or an
        // LPF alpha parameter -- both were effectively "no cap" / "no filter"
        // (the raw per-axis assembly in the pre-refactor code had neither).
        // Preserve that: a very large cap is a no-op given the parameters
        // above, and lpf_alpha=1.0 makes the filter an identity pass-through.
        config.max_force = std::numeric_limits<double>::max();
        config.max_torque = std::numeric_limits<double>::max();
        config.lpf_alpha = 1.0;
        // Legacy trajectory_guidance always multiplied by the per-axis
        // covariance scale and never had an authority-scaling concept.
        config.use_covariance_scaling = true;
        config.use_authority_scaling = false;
        guidance_component_ = GuidanceFeedbackComponent(config);

        // Which pose to spring FROM (the "actual" side of the spring):
        //   'teleop_target' (default): the operator's commanded pose from
        //       target_manager (/teleop/target_state/<arm>). This reflects
        //       where the OPERATOR is driving the handle, so the pull resists
        //       the operator's deviation from the path and is felt even when
        //       the robot tracks the path well (recommended for guidance).
        //   'robot_ee': the robot's ACHIEVED pose (/qp_debug/ee_real). In
        //       haptic_only the robot follows the operator, so its error from
        //       mu(s) is small -> weak/no guidance force.
        error_source_ = declare_parameter<std::string>(
            "feedback.trajectory_guidance.error_source", "teleop_target");
        use_teleop_source_ = (error_source_ != "robot_ee");


        left_target_sub_ = create_subscription<triago_qp_msgs::msg::QpTarget>(
            declare_parameter<std::string>(
                "feedback.topics.guidance_target_left", "/arbitrator/guidance_target/left"),
            10, std::bind(&TrajectoryGuidanceStrategy::left_target_callback, this, std::placeholders::_1));
        right_target_sub_ = create_subscription<triago_qp_msgs::msg::QpTarget>(
            declare_parameter<std::string>(
                "feedback.topics.guidance_target_right", "/arbitrator/guidance_target/right"),
            10, std::bind(&TrajectoryGuidanceStrategy::right_target_callback, this, std::placeholders::_1));
        state_sub_ = create_subscription<triago_qp_msgs::msg::QpState>(
            declare_parameter<std::string>("feedback.topics.qp_state", "qp_debug/ee_real"), 10,
            std::bind(&TrajectoryGuidanceStrategy::state_callback, this, std::placeholders::_1));
        // Operator's commanded pose (handle), used as the spring anchor when
        // error_source == 'teleop_target'.
        left_teleop_sub_ = create_subscription<triago_qp_msgs::msg::QpTarget>(
            declare_parameter<std::string>(
                "feedback.topics.teleop_target_left", "/teleop/target_state/left"),
            10, std::bind(&TrajectoryGuidanceStrategy::left_teleop_callback, this, std::placeholders::_1));
        right_teleop_sub_ = create_subscription<triago_qp_msgs::msg::QpTarget>(
            declare_parameter<std::string>(
                "feedback.topics.teleop_target_right", "/teleop/target_state/right"),
            10, std::bind(&TrajectoryGuidanceStrategy::right_teleop_callback, this, std::placeholders::_1));
        gain_lin_sub_ = create_subscription<std_msgs::msg::Float64>(
            declare_parameter<std::string>(
                "feedback.topics.guidance_gain_lin", "/arbitrator/guidance_gain_lin"),
            10, [this](const std_msgs::msg::Float64::SharedPtr m) { gain_lin_.store(clamp01(m->data)); });
        gain_ang_sub_ = create_subscription<std_msgs::msg::Float64>(
            declare_parameter<std::string>(
                "feedback.topics.guidance_gain_ang", "/arbitrator/guidance_gain_ang"),
            10, [this](const std_msgs::msg::Float64::SharedPtr m) { gain_ang_.store(clamp01(m->data)); });
        // Per-axis position stiffness scale in [0,1] from the trajectory
        // covariance at the current phase (this is the covariance-dependent
        // stiffness). Defaults to 1 on each axis until the first message.
        stiffness_scale_sub_ = create_subscription<geometry_msgs::msg::Vector3>(
            declare_parameter<std::string>(
                "feedback.topics.guidance_stiffness_scale_lin",
                "/arbitrator/guidance_stiffness_scale_lin"),
            10, [this](const geometry_msgs::msg::Vector3::SharedPtr m) {
                kscale_x_.store(clamp01(m->x));
                kscale_y_.store(clamp01(m->y));
                kscale_z_.store(clamp01(m->z));
            });
        stiffness_scale_ang_sub_ = create_subscription<geometry_msgs::msg::Vector3>(
            declare_parameter<std::string>(
                "feedback.topics.guidance_stiffness_scale_ang",
                "/arbitrator/guidance_stiffness_scale_ang"),
            10, [this](const geometry_msgs::msg::Vector3::SharedPtr m) {
                kscale_ang_x_.store(clamp01(m->x));
                kscale_ang_y_.store(clamp01(m->y));
                kscale_ang_z_.store(clamp01(m->z));
            });
    }

protected:
    geometry_msgs::msg::Wrench compute_feedback_force() override {
        std::lock_guard<std::mutex> lock(data_mutex_);
        if (current_active_arm_ == ActiveArm::NONE) {
            return geometry_msgs::msg::Wrench{};
        }
        // The robot-EE state is only required when springing from robot_ee.
        if (!use_teleop_source_ && !state_received_) {
            return geometry_msgs::msg::Wrench{};
        }
        const bool is_left = current_active_arm_ == ActiveArm::LEFT;
        const bool target_ok = is_left ? left_target_received_ : right_target_received_;
        if (!target_ok) {
            return geometry_msgs::msg::Wrench{};
        }
        const auto & target = is_left ? left_target_ : right_target_;

        // Select the spring anchor ("actual"/operator side): the operator's
        // commanded handle pose (teleop target) or the robot's achieved EE.
        CartesianState actual;
        if (use_teleop_source_) {
            const bool teleop_ok = is_left ? left_teleop_received_ : right_teleop_received_;
            if (!teleop_ok) {
                return geometry_msgs::msg::Wrench{};
            }
            actual = is_left ? left_teleop_ : right_teleop_;
        } else {
            actual = is_left ? left_actual_ : right_actual_;
        }

        // NOTE: gain_lin_/gain_ang_ are intentionally NOT read here -- see the
        // REFACTOR NOTE above the class declaration. This preserves the
        // pre-refactor behavior exactly (those subscriptions were already
        // dead code before this refactor).
        GuidanceInput input;
        input.target = target;
        input.operator_state = actual;
        input.stiffness_scale_linear = {kscale_x_.load(), kscale_y_.load(), kscale_z_.load()};
        input.stiffness_scale_angular = {
            kscale_ang_x_.load(), kscale_ang_y_.load(), kscale_ang_z_.load()};

        Wrench6d result = guidance_component_.compute(input);
        // force_sign_ is a legacy hardware/frame-inversion escape hatch, not
        // part of the canonical W_guide law, so it is applied here rather
        // than added to GuidanceFeedbackComponent. Defaults to 1.0 (no-op).
        result.force *= force_sign_;
        result.torque *= force_sign_;
        return to_ros_wrench(result);
    }

private:
    void left_target_callback(const triago_qp_msgs::msg::QpTarget::SharedPtr message) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        left_target_ = from_qp_target(*message);
        left_target_received_ = true;
    }
    void right_target_callback(const triago_qp_msgs::msg::QpTarget::SharedPtr message) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        right_target_ = from_qp_target(*message);
        right_target_received_ = true;
    }
    void state_callback(const triago_qp_msgs::msg::QpState::SharedPtr message) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        left_actual_ = from_qp_pose_twist(message->ee_pose_left, message->ee_twist_left);
        right_actual_ = from_qp_pose_twist(message->ee_pose_right, message->ee_twist_right);
        state_received_ = true;
    }
    void left_teleop_callback(const triago_qp_msgs::msg::QpTarget::SharedPtr message) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        left_teleop_ = from_qp_target(*message);
        left_teleop_received_ = true;
    }
    void right_teleop_callback(const triago_qp_msgs::msg::QpTarget::SharedPtr message) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        right_teleop_ = from_qp_target(*message);
        right_teleop_received_ = true;
    }

    static double clamp01(double v) { return std::max(0.0, std::min(1.0, v)); }

    GuidanceFeedbackComponent guidance_component_;
    double force_sign_{1.0};
    std::string error_source_{"teleop_target"};
    bool use_teleop_source_{true};
    // Pre-existing dead subscriptions (see REFACTOR NOTE above): kept for
    // topic/wire compatibility only, never read.
    std::atomic<double> gain_lin_{0.0};
    std::atomic<double> gain_ang_{0.0};
    // Per-axis covariance stiffness scale state. Linear defaults to 1 on each
    // axis (full stiffness until the first arbitrator message); angular
    // defaults to 0 (no angular guidance stiffness until the first message)
    // -- this asymmetry is a pre-existing behavior preserved unchanged.
    std::atomic<double> kscale_x_{1.0};
    std::atomic<double> kscale_y_{1.0};
    std::atomic<double> kscale_z_{1.0};
    std::atomic<double> kscale_ang_x_{0.0};
    std::atomic<double> kscale_ang_y_{0.0};
    std::atomic<double> kscale_ang_z_{0.0};
    CartesianState left_target_, right_target_, left_actual_, right_actual_;
    CartesianState left_teleop_, right_teleop_;
    bool left_target_received_{false};
    bool right_target_received_{false};
    bool left_teleop_received_{false};
    bool right_teleop_received_{false};
    bool state_received_{false};
    rclcpp::Subscription<triago_qp_msgs::msg::QpTarget>::SharedPtr left_target_sub_, right_target_sub_;
    rclcpp::Subscription<triago_qp_msgs::msg::QpTarget>::SharedPtr left_teleop_sub_, right_teleop_sub_;
    rclcpp::Subscription<triago_qp_msgs::msg::QpState>::SharedPtr state_sub_;
    rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr gain_lin_sub_, gain_ang_sub_;
    rclcpp::Subscription<geometry_msgs::msg::Vector3>::SharedPtr stiffness_scale_sub_;
    rclcpp::Subscription<geometry_msgs::msg::Vector3>::SharedPtr stiffness_scale_ang_sub_;
};

}  // namespace haption_force_manager

#endif  // HAPTION_FORCE_MANAGER_TRAJECTORY_GUIDANCE_STRATEGY_HPP_
