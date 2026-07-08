#ifndef HAPTION_FORCE_MANAGER_TRAJECTORY_GUIDANCE_STRATEGY_HPP_
#define HAPTION_FORCE_MANAGER_TRAJECTORY_GUIDANCE_STRATEGY_HPP_

#include "haption_force_manager/haption_strategy_base.hpp"
#include "triago_qp_msgs/msg/qp_state.hpp"
#include "triago_qp_msgs/msg/qp_target.hpp"
#include <Eigen/Geometry>
#include <atomic>
#include <algorithm>
#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/vector3.hpp>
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
class TrajectoryGuidanceStrategy final : public HapticStrategyBase {
public:
    explicit TrajectoryGuidanceStrategy(const rclcpp::NodeOptions & options)
    : HapticStrategyBase(options) {
        linear_stiffness_ = declare_parameter<double>(
            "feedback.trajectory_guidance.linear_stiffness_n_per_m", 30.0);
        // Lower default than pose_error: the orientation spring oscillated at
        // 1.0 Nm/rad when confidence pinned it stiff. Per-axis covariance
        // scaling + damping keep it stable.
        angular_stiffness_ = declare_parameter<double>(
            "feedback.trajectory_guidance.angular_stiffness_nm_per_rad", 0.3);
        // Damping toward mu_dot(s) — the "mimic" term that carries the handle
        // along the trajectory. Enabled by default (small value) for a smooth,
        // non-jerky feel.
        linear_damping_ = declare_parameter<double>(
            "feedback.trajectory_guidance.linear_damping_ns_per_m", 3.0);
        // Angular damping is REQUIRED for a stable orientation spring: without
        // it a stiff orientation spring driven by a small twist overshoots and
        // oscillates. Default > 0.
        angular_damping_ = declare_parameter<double>(
            "feedback.trajectory_guidance.angular_damping_nms_per_rad", 0.1);
        // Saturate the position-error NORM [m] before applying stiffness, so a
        // large handle-to-path offset (e.g. frame mismatch) cannot produce a
        // violent yank. Force magnitude is bounded by K * max_position_error.
        max_position_error_ = declare_parameter<double>(
            "feedback.trajectory_guidance.max_position_error_m", 0.05);
        // Saturate the orientation-error angle [rad] before applying angular
        // stiffness, so a small twist near a high-confidence pose cannot
        // command a huge restoring torque (a cause of the oscillation).
        max_orientation_error_ = declare_parameter<double>(
            "feedback.trajectory_guidance.max_orientation_error_rad", 0.2);
        // Saturate the angular VELOCITY error norm [rad/s] before applying
        // angular damping. The angle term above bounds the STIFFNESS
        // contribution, but a fast twist of the handle near the trajectory
        // goal — where the arbitrator's per-axis angular stiffness scale
        // saturates near its ceiling because the ProDMP covariance pinches
        // to ~0 there (see shared_autonomy_arbitrator's
        // stiffness_scale_max_ang) — could still drive an unbounded DAMPING
        // torque proportional to the raw twist rate. This was the actual
        // failure mode reported: torque feedback oscillating unpredictably
        // when the canonical phase is near the end of the trajectory (low
        // variance) and the operator twists the handle. Bounding the
        // velocity-error norm here closes that gap.
        max_angular_velocity_error_ = declare_parameter<double>(
            "feedback.trajectory_guidance.max_angular_velocity_error_rad_s", 1.0);
        // Low-pass filter coefficient for the OUTPUT torque, matching the
        // lpf_alpha pattern already used by qp_residual_strategy and
        // workspace_boundaries_strategy. The orientation spring/damper here
        // is a feedback loop closed through the arbitrator's mid-frequency
        // (200 Hz) phase/covariance updates and the haptic layer's own
        // publish rate; without any filtering a stiff, low-damping-margin
        // corner of that loop (near-zero covariance, i.e. near the end of
        // the trajectory) can ring. Filtering the commanded torque removes
        // the high-frequency content driving that ring without materially
        // affecting the perceived (low-frequency) guidance pull. 1.0 = no
        // filtering (previous behaviour).
        angular_lpf_alpha_ = declare_parameter<double>(
            "feedback.trajectory_guidance.angular_lpf_alpha", 0.3);
        // Force direction sign. +1 => attractive (pull TOWARD mu(s)); set -1
        // only if the hardware/frame convention inverts it (device pushes away).
        force_sign_ = declare_parameter<double>(
            "feedback.trajectory_guidance.force_sign", 1.0);
        enable_torque_ = declare_parameter<bool>(
            "feedback.trajectory_guidance.enable_torque", false);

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

        // Select the spring anchor ("actual" side): the operator's commanded
        // handle pose (teleop target) or the robot's achieved EE.
        Pose actual;
        if (use_teleop_source_) {
            const bool teleop_ok = is_left ? left_teleop_received_ : right_teleop_received_;
            if (!teleop_ok) {
                return geometry_msgs::msg::Wrench{};
            }
            actual = is_left ? left_teleop_ : right_teleop_;
        } else {
            actual = is_left ? left_actual_ : right_actual_;
        }

        const double g_ang = gain_ang_.load();

        // Per-axis covariance stiffness scale (the covariance-dependent
        // stiffness the operator asked for): ~1 where demos agreed, ~0 where
        // they varied.
        const Eigen::Vector3d k_scale(kscale_x_.load(), kscale_y_.load(), kscale_z_.load());

        // ATTRACTIVE spring toward mu(s): (target - actual). The position error
        // norm is SATURATED so a large handle-to-path offset can't yank hard.
        Eigen::Vector3d pos_error = target.position - actual.position;
        const double err_norm = pos_error.norm();
        if (max_position_error_ > 0.0 && err_norm > max_position_error_) {
            pos_error *= (max_position_error_ / err_norm);
        }
        // Velocity "mimic" term: damp the handle toward the trajectory velocity
        // mu_dot(s), so the device carries the handle ALONG the path.
        const Eigen::Vector3d vel_error = target.linear_velocity - actual.linear_velocity;

        // Assemble per-axis: F_axis = force_sign * k_scale_axis *
        //   (linear_stiffness * pos_error_axis + linear_damping * vel_error_axis)
        Eigen::Vector3d force;
        for (int axis = 0; axis < 3; ++axis) {
            force[axis] = force_sign_ * k_scale[axis] *
                (linear_stiffness_ * pos_error[axis] + linear_damping_ * vel_error[axis]);
        }

        // Orientation spring (+ optional damping), scaled by the angular gain.
        // TEMPORARILY DISABLED: the torque feedback caused instability, so the
        // whole angular path is skipped and zero torque is commanded while
        Eigen::Vector3d torque = Eigen::Vector3d::Zero();
        if(enable_torque_) {            
            const Eigen::Vector3d k_scale_ang(
                kscale_ang_x_.load(), kscale_ang_y_.load(), kscale_ang_z_.load());
            Eigen::Quaterniond target_quaternion = target.orientation;
            Eigen::Quaterniond actual_quaternion = actual.orientation;
            if (target_quaternion.dot(actual_quaternion) < 0.0) {
                actual_quaternion.coeffs() *= -1.0;
            }
            // Attractive orientation error (toward the target orientation),
            // with the angle SATURATED so a small twist can't command a huge
            // torque, and per-axis covariance scaling + damping for stability.
            Eigen::AngleAxisd rotation_error(target_quaternion * actual_quaternion.conjugate());
            double angle = rotation_error.angle();
            if (angle > M_PI) angle -= 2.0 * M_PI;  // shortest rotation
            if (max_orientation_error_ > 0.0) {
                angle = std::max(-max_orientation_error_, std::min(max_orientation_error_, angle));
            }
            const Eigen::Vector3d err_vec = rotation_error.axis() * angle;
            Eigen::Vector3d vel_err_ang = target.angular_velocity - actual.angular_velocity;
            // Saturate the angular-velocity-error NORM [rad/s], mirroring the
            // position/orientation error saturations above. Without this, a
            // fast twist of the handle can command an unbounded damping
            // torque — the failure mode observed when the canonical phase
            // is near the end of the trajectory (k_scale_ang near its
            // ceiling because the ProDMP covariance has pinched to ~0),
            // since that is exactly where the damping gain is highest.
            const double vel_err_ang_norm = vel_err_ang.norm();
            if (max_angular_velocity_error_ > 0.0 && vel_err_ang_norm > max_angular_velocity_error_) {
                vel_err_ang *= (max_angular_velocity_error_ / vel_err_ang_norm);
            }
            Eigen::Vector3d raw_torque;
            for (int axis = 0; axis < 3; ++axis) {
                raw_torque[axis] = force_sign_ * k_scale_ang[axis] *
                    (angular_stiffness_ * err_vec[axis] + angular_damping_ * vel_err_ang[axis]);
            }
            // Low-pass filter the commanded torque to remove the
            // high-frequency content that rings when the loop's phase
            // margin is thin (near-zero covariance / near-ceiling stiffness
            // scale, i.e. near the trajectory goal). angular_lpf_alpha_=1.0
            // reduces to the previous unfiltered behaviour.
            filtered_torque_ = angular_lpf_alpha_ * raw_torque
                + (1.0 - angular_lpf_alpha_) * filtered_torque_;
            torque = filtered_torque_;
        }
        return wrench(force, torque);
    }

private:
    struct Pose {
        Eigen::Vector3d position{Eigen::Vector3d::Zero()};
        Eigen::Quaterniond orientation{Eigen::Quaterniond::Identity()};
        Eigen::Vector3d linear_velocity{Eigen::Vector3d::Zero()};
        Eigen::Vector3d angular_velocity{Eigen::Vector3d::Zero()};
    };

    static double clamp01(double v) { return std::max(0.0, std::min(1.0, v)); }

    static geometry_msgs::msg::Wrench wrench(const Eigen::Vector3d & force, const Eigen::Vector3d & torque) {
        geometry_msgs::msg::Wrench result;
        result.force.x = force.x(); result.force.y = force.y(); result.force.z = force.z();
        result.torque.x = torque.x(); result.torque.y = torque.y(); result.torque.z = torque.z();
        return result;
    }

    static Pose pose_from_target(const triago_qp_msgs::msg::QpTarget & message) {
        Pose result;
        result.position = {message.pose.position.x, message.pose.position.y, message.pose.position.z};
        result.orientation = {message.pose.orientation.w, message.pose.orientation.x,
            message.pose.orientation.y, message.pose.orientation.z};
        result.linear_velocity = {message.twist.linear.x, message.twist.linear.y, message.twist.linear.z};
        result.angular_velocity = {message.twist.angular.x, message.twist.angular.y, message.twist.angular.z};
        return result;
    }

    static Pose pose_from_state(const geometry_msgs::msg::Pose & pose,
                                const geometry_msgs::msg::Twist & twist) {
        Pose result;
        result.position = {pose.position.x, pose.position.y, pose.position.z};
        result.orientation = {pose.orientation.w, pose.orientation.x,
            pose.orientation.y, pose.orientation.z};
        result.linear_velocity = {twist.linear.x, twist.linear.y, twist.linear.z};
        result.angular_velocity = {twist.angular.x, twist.angular.y, twist.angular.z};
        return result;
    }

    void left_target_callback(const triago_qp_msgs::msg::QpTarget::SharedPtr message) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        left_target_ = pose_from_target(*message);
        left_target_received_ = true;
    }
    void right_target_callback(const triago_qp_msgs::msg::QpTarget::SharedPtr message) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        right_target_ = pose_from_target(*message);
        right_target_received_ = true;
    }
    void state_callback(const triago_qp_msgs::msg::QpState::SharedPtr message) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        left_actual_ = pose_from_state(message->ee_pose_left, message->ee_twist_left);
        right_actual_ = pose_from_state(message->ee_pose_right, message->ee_twist_right);
        state_received_ = true;
    }
    void left_teleop_callback(const triago_qp_msgs::msg::QpTarget::SharedPtr message) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        left_teleop_ = pose_from_target(*message);
        left_teleop_received_ = true;
    }
    void right_teleop_callback(const triago_qp_msgs::msg::QpTarget::SharedPtr message) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        right_teleop_ = pose_from_target(*message);
        right_teleop_received_ = true;
    }

    double linear_stiffness_{30.0};
    double angular_stiffness_{1.0};
    double linear_damping_{3.0};
    double angular_damping_{0.0};
    double max_position_error_{0.05};
    double max_orientation_error_{0.2};
    double max_angular_velocity_error_{1.0};
    double angular_lpf_alpha_{0.3};
    double force_sign_{1.0};
    std::string error_source_{"teleop_target"};
    bool use_teleop_source_{true};
    bool enable_torque_{false};
    Eigen::Vector3d filtered_torque_{Eigen::Vector3d::Zero()};
    std::atomic<double> gain_lin_{0.0};
    std::atomic<double> gain_ang_{0.0};
    std::atomic<double> kscale_x_{1.0};
    std::atomic<double> kscale_y_{1.0};
    std::atomic<double> kscale_z_{1.0};
    std::atomic<double> kscale_ang_x_{0.0};
    std::atomic<double> kscale_ang_y_{0.0};
    std::atomic<double> kscale_ang_z_{0.0};
    Pose left_target_, right_target_, left_actual_, right_actual_;
    Pose left_teleop_, right_teleop_;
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
