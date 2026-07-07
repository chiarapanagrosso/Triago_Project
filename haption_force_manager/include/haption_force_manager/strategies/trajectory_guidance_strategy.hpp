#ifndef HAPTION_FORCE_MANAGER_TRAJECTORY_GUIDANCE_STRATEGY_HPP_
#define HAPTION_FORCE_MANAGER_TRAJECTORY_GUIDANCE_STRATEGY_HPP_

#include "haption_force_manager/haption_strategy_base.hpp"
#include "triago_qp_msgs/msg/qp_state.hpp"
#include "triago_qp_msgs/msg/qp_target.hpp"
#include <Eigen/Geometry>
#include <atomic>
#include <geometry_msgs/msg/pose.hpp>
#include <std_msgs/msg/float64.hpp>

namespace haption_force_manager {

// TrajectoryGuidanceStrategy renders a virtual spring-damper that pulls the
// Haption handle toward the phase-locked point mu(s) on the learned ProDMP
// trajectory, published by the shared_autonomy_arbitrator as a QpTarget on
// /arbitrator/guidance_target/<arm> (pose = mu(s), twist = mu_dot(s)).
//
// The stiffness is MODULATED by the arbitrator's robot-confidence gain
// (LINEAR map of C_R to [0, 1], published on /arbitrator/guidance_gain_lin
// and /arbitrator/guidance_gain_ang): firm pull in low-variance (confident)
// regions, soft/free where the demonstrations disagreed.
//
// The spring/damper sign convention mirrors PoseErrorStrategy exactly
// (force ~ actual - target), so guidance feels consistent with the existing,
// tested pose-error spring; only the magnitude is scaled by the gain and the
// optional damping toward mu_dot(s) is added.
class TrajectoryGuidanceStrategy final : public HapticStrategyBase {
public:
    explicit TrajectoryGuidanceStrategy(const rclcpp::NodeOptions & options)
    : HapticStrategyBase(options) {
        linear_stiffness_ = declare_parameter<double>(
            "feedback.trajectory_guidance.linear_stiffness_n_per_m", 30.0);
        angular_stiffness_ = declare_parameter<double>(
            "feedback.trajectory_guidance.angular_stiffness_nm_per_rad", 1.0);
        linear_damping_ = declare_parameter<double>(
            "feedback.trajectory_guidance.linear_damping_ns_per_m", 0.0);
        angular_damping_ = declare_parameter<double>(
            "feedback.trajectory_guidance.angular_damping_nms_per_rad", 0.0);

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

        // Torque (orientation) feedback is DISABLED by default: it currently
        // introduces instability. When false, zero torque is commanded
        // regardless of the angular stiffness/gain. Re-enable once the
        // orientation guidance is stabilised.
        enable_torque_ = declare_parameter<bool>(
            "feedback.trajectory_guidance.enable_torque", false);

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

        const double g_lin = gain_lin_.load();
        const double g_ang = gain_ang_.load();

        // Position spring (+ optional damping toward mu_dot(s)), scaled by the
        // linear confidence gain. Sign convention mirrors PoseErrorStrategy.
        Eigen::Vector3d force = g_lin * linear_stiffness_ * (actual.position - target.position);
        if (linear_damping_ > 0.0) {
            force += g_lin * linear_damping_ * (actual.linear_velocity - target.linear_velocity);
        }

        // Orientation spring (+ optional damping), scaled by the angular gain.
        // TEMPORARILY DISABLED: the torque feedback caused instability, so the
        // whole angular path is skipped and zero torque is commanded while
        // enable_torque_ is false (feedback.trajectory_guidance.enable_torque).
        Eigen::Vector3d torque = Eigen::Vector3d::Zero();
        if (enable_torque_) {
            Eigen::Quaterniond target_quaternion = target.orientation;
            Eigen::Quaterniond actual_quaternion = actual.orientation;
            if (target_quaternion.dot(actual_quaternion) < 0.0) {
                actual_quaternion.coeffs() *= -1.0;
            }
            const Eigen::AngleAxisd rotation_error(actual_quaternion * target_quaternion.conjugate());
            torque = g_ang * angular_stiffness_ * rotation_error.axis() * rotation_error.angle();
            if (angular_damping_ > 0.0) {
                torque += g_ang * angular_damping_ * (actual.angular_velocity - target.angular_velocity);
            }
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
    double linear_damping_{0.0};
    double angular_damping_{0.0};
    std::string error_source_{"teleop_target"};
    bool use_teleop_source_{true};
    bool enable_torque_{false};
    std::atomic<double> gain_lin_{0.0};
    std::atomic<double> gain_ang_{0.0};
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
};

}  // namespace haption_force_manager

#endif  // HAPTION_FORCE_MANAGER_TRAJECTORY_GUIDANCE_STRATEGY_HPP_
