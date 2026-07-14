#ifndef HAPTION_FORCE_MANAGER_BLENDED_GUIDANCE_STRATEGY_HPP_
#define HAPTION_FORCE_MANAGER_BLENDED_GUIDANCE_STRATEGY_HPP_

#include "haption_force_manager/haption_strategy_base.hpp"
#include "triago_qp_msgs/msg/qp_state.hpp"
#include "triago_qp_msgs/msg/qp_target.hpp"
#include <Eigen/Geometry>
#include <algorithm>
#include <string>

namespace haption_force_manager {

// BlendedGuidanceStrategy renders a SIMPLE PROPORTIONAL SPRING-DAMPER that
// pulls the Haption handle toward the shared-autonomy BLENDED reference the
// arbitrator publishes on /arbitrator/blended_reference/<arm>.
//
// This is the counterpart of TrajectoryGuidanceStrategy, but with a different
// purpose:
//   * TrajectoryGuidanceStrategy springs the handle toward the raw ProDMP mean
//     mu(s) with per-axis COVARIANCE-SCALED stiffness (assist where the model
//     is confident about the task). It does NOT know about the blend.
//   * BlendedGuidanceStrategy springs the handle toward the arbitrator's
//     BLENDED command v_cmd = alpha*v_prodmp + (1-alpha)*v_human (integrated to
//     a pose). This is the SAME command the arbitrator forwards to the QP in
//     guidance_mode == 'haptic_and_blending', so the operator FEELS their hand
//     being carried toward the input the robot is actually executing -- i.e.
//     the haptic "support" for the input blending.
//
// The commanded force is an ATTRACTIVE spring-damper (pulls TOWARD the blend):
//   F = force_sign * ( K_lin * sat(p_blend - p_hand) + D_lin * (v_blend - v_hand) )
// where p_hand/v_hand is the operator's commanded handle pose/velocity (the
// teleop target) and p_blend/v_blend is the blended reference, and sat()
// saturates the position-error norm so a large offset cannot produce a violent
// yank.
//
// The stiffness is CONSTANT (a plain proportional spring, as requested): no
// per-axis covariance scaling and no confidence gain are applied. The
// authority-driven divergence between the blend and the handle already grows
// the position error (and hence the force) naturally as the robot takes more
// authority (alpha -> 1), so a constant stiffness already produces "more
// support when the robot is more sure", without an explicit gain.
//
// LEGACY EXPERIMENTAL STRATEGY (see CONTEXT.md).
// Springs the handle directly toward the arbitrator's BLENDED reference.
// This is NOT part of the canonical C/CF/CB/CFB factorial shared-autonomy
// design introduced alongside ClutchSharedAutonomyStrategy, where:
//   * B (blending) changes the EXECUTED QP reference
//     (/qp/target_state/<arm>), which is what W_sync (SyncFeedbackComponent)
//     reads -- B never gets its own separate haptic force equation.
//   * F (explicit guidance) always uses the SAME canonical W_guide
//     (GuidanceFeedbackComponent), springing from the RAW operator target
//     toward the ProDMP guidance target -- never toward the blended
//     reference.
// Using BlendedGuidanceStrategy for CFB (instead of the canonical
// clutch_shared_autonomy strategy) would silently change BOTH the B and F
// force laws relative to CF/CB/C in the same comparison, confounding the
// experiment (this is exactly the anti-pattern the refactor exists to
// remove -- see CONTEXT.md, "Anti-patterns... Using TrajectoryGuidanceStrategy
// for CF and BlendedGuidanceStrategy for CFB"). It is kept available,
// unmodified, as a legacy/alternative experiment outside that factorial
// design -- do not select it for CFB in the canonical comparison.
class BlendedGuidanceStrategy final : public HapticStrategyBase {
public:
    explicit BlendedGuidanceStrategy(const rclcpp::NodeOptions & options)
    : HapticStrategyBase(options) {
        linear_stiffness_ = declare_parameter<double>(
            "feedback.blended_guidance.linear_stiffness_n_per_m", 40.0);
        // Kept low by default, mirroring trajectory_guidance: a stiff
        // orientation spring oscillated when driven by small twists. Torque is
        // disabled by default anyway (enable_torque below).
        angular_stiffness_ = declare_parameter<double>(
            "feedback.blended_guidance.angular_stiffness_nm_per_rad", 0.3);
        // Damping toward the blended velocity mu_dot-equivalent (v_blend): the
        // "mimic" term that carries the handle ALONG the blended motion rather
        // than just snapping toward a static point.
        linear_damping_ = declare_parameter<double>(
            "feedback.blended_guidance.linear_damping_ns_per_m", 3.0);
        // Angular damping is REQUIRED for a stable orientation spring.
        angular_damping_ = declare_parameter<double>(
            "feedback.blended_guidance.angular_damping_nms_per_rad", 0.1);
        // Saturate the position-error NORM [m] before applying stiffness, so a
        // large handle-to-blend offset cannot produce a violent yank. The force
        // magnitude is bounded by K_lin * max_position_error.
        max_position_error_ = declare_parameter<double>(
            "feedback.blended_guidance.max_position_error_m", 0.05);
        // Saturate the orientation-error angle [rad] before applying angular
        // stiffness (only relevant when enable_torque is true).
        max_orientation_error_ = declare_parameter<double>(
            "feedback.blended_guidance.max_orientation_error_rad", 0.2);
        // Force direction sign. +1 => attractive (pull TOWARD the blend); set
        // -1 only if the hardware/frame convention inverts it.
        force_sign_ = declare_parameter<double>(
            "feedback.blended_guidance.force_sign", 1.0);
        // Orientation (torque) feedback is DISABLED by default, consistent with
        // trajectory_guidance (the orientation spring oscillated). Re-enable
        // once orientation guidance is validated on hardware.
        enable_torque_ = declare_parameter<bool>(
            "feedback.blended_guidance.enable_torque", false);

        // Which pose to spring FROM (the "actual" side of the spring):
        //   'teleop_target' (default): the operator's commanded handle pose
        //       (/teleop/target_state/<arm>). The pull then resists the
        //       operator's deviation from the blended command and is felt even
        //       when the robot tracks the blend well (recommended).
        //   'robot_ee': the robot's ACHIEVED pose (/qp_debug/ee_real). In
        //       haptic_and_blending the robot follows the blend, so its error
        //       from the blend is small -> weak/no guidance force.
        error_source_ = declare_parameter<std::string>(
            "feedback.blended_guidance.error_source", "teleop_target");
        use_teleop_source_ = (error_source_ != "robot_ee");

        left_blended_sub_ = create_subscription<triago_qp_msgs::msg::QpTarget>(
            declare_parameter<std::string>(
                "feedback.topics.blended_reference_left", "/arbitrator/blended_reference/left"),
            10, std::bind(&BlendedGuidanceStrategy::left_blended_callback, this, std::placeholders::_1));
        right_blended_sub_ = create_subscription<triago_qp_msgs::msg::QpTarget>(
            declare_parameter<std::string>(
                "feedback.topics.blended_reference_right", "/arbitrator/blended_reference/right"),
            10, std::bind(&BlendedGuidanceStrategy::right_blended_callback, this, std::placeholders::_1));
        state_sub_ = create_subscription<triago_qp_msgs::msg::QpState>(
            declare_parameter<std::string>("feedback.topics.qp_state", "qp_debug/ee_real"), 10,
            std::bind(&BlendedGuidanceStrategy::state_callback, this, std::placeholders::_1));
        // Operator's commanded pose (handle), used as the spring anchor when
        // error_source == 'teleop_target'.
        left_teleop_sub_ = create_subscription<triago_qp_msgs::msg::QpTarget>(
            declare_parameter<std::string>(
                "feedback.topics.teleop_target_left", "/teleop/target_state/left"),
            10, std::bind(&BlendedGuidanceStrategy::left_teleop_callback, this, std::placeholders::_1));
        right_teleop_sub_ = create_subscription<triago_qp_msgs::msg::QpTarget>(
            declare_parameter<std::string>(
                "feedback.topics.teleop_target_right", "/teleop/target_state/right"),
            10, std::bind(&BlendedGuidanceStrategy::right_teleop_callback, this, std::placeholders::_1));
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
        const bool target_ok = is_left ? left_blended_received_ : right_blended_received_;
        if (!target_ok) {
            return geometry_msgs::msg::Wrench{};
        }
        const auto & target = is_left ? left_blended_ : right_blended_;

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

        // ATTRACTIVE spring toward the blended reference: (target - actual).
        // The position error norm is SATURATED so a large handle-to-blend
        // offset can't yank hard.
        Eigen::Vector3d pos_error = target.position - actual.position;
        const double err_norm = pos_error.norm();
        if (max_position_error_ > 0.0 && err_norm > max_position_error_) {
            pos_error *= (max_position_error_ / err_norm);
        }
        // Velocity "mimic" term: damp the handle toward the blended velocity,
        // so the device carries the handle ALONG the blended motion.
        const Eigen::Vector3d vel_error = target.linear_velocity - actual.linear_velocity;

        // Constant-stiffness proportional spring-damper (no covariance scaling).
        const Eigen::Vector3d force = force_sign_ *
            (linear_stiffness_ * pos_error + linear_damping_ * vel_error);

        // Orientation spring (+ damping), only when explicitly enabled.
        Eigen::Vector3d torque = Eigen::Vector3d::Zero();
        if (enable_torque_) {
            Eigen::Quaterniond target_quaternion = target.orientation;
            Eigen::Quaterniond actual_quaternion = actual.orientation;
            if (target_quaternion.dot(actual_quaternion) < 0.0) {
                actual_quaternion.coeffs() *= -1.0;
            }
            Eigen::AngleAxisd rotation_error(target_quaternion * actual_quaternion.conjugate());
            double angle = rotation_error.angle();
            if (angle > M_PI) angle -= 2.0 * M_PI;  // shortest rotation
            if (max_orientation_error_ > 0.0) {
                angle = std::max(-max_orientation_error_, std::min(max_orientation_error_, angle));
            }
            const Eigen::Vector3d err_vec = rotation_error.axis() * angle;
            const Eigen::Vector3d vel_err_ang = target.angular_velocity - actual.angular_velocity;
            torque = force_sign_ *
                (angular_stiffness_ * err_vec + angular_damping_ * vel_err_ang);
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

    void left_blended_callback(const triago_qp_msgs::msg::QpTarget::SharedPtr message) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        left_blended_ = pose_from_target(*message);
        left_blended_received_ = true;
    }
    void right_blended_callback(const triago_qp_msgs::msg::QpTarget::SharedPtr message) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        right_blended_ = pose_from_target(*message);
        right_blended_received_ = true;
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

    double linear_stiffness_{40.0};
    double angular_stiffness_{0.3};
    double linear_damping_{3.0};
    double angular_damping_{0.1};
    double max_position_error_{0.05};
    double max_orientation_error_{0.2};
    double force_sign_{1.0};
    std::string error_source_{"teleop_target"};
    bool use_teleop_source_{true};
    bool enable_torque_{false};
    Pose left_blended_, right_blended_, left_actual_, right_actual_;
    Pose left_teleop_, right_teleop_;
    bool left_blended_received_{false};
    bool right_blended_received_{false};
    bool left_teleop_received_{false};
    bool right_teleop_received_{false};
    bool state_received_{false};
    rclcpp::Subscription<triago_qp_msgs::msg::QpTarget>::SharedPtr left_blended_sub_, right_blended_sub_;
    rclcpp::Subscription<triago_qp_msgs::msg::QpTarget>::SharedPtr left_teleop_sub_, right_teleop_sub_;
    rclcpp::Subscription<triago_qp_msgs::msg::QpState>::SharedPtr state_sub_;
};

}  // namespace haption_force_manager

#endif  // HAPTION_FORCE_MANAGER_BLENDED_GUIDANCE_STRATEGY_HPP_
