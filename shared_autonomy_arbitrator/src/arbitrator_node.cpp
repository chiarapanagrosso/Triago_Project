/**
 * @file arbitrator_node.cpp
 * @brief ROS 2 node that runs the confidence-based shared-control arbitration loop.
 *
 * The node blends the human teleoperation twist (from the Haption Virtuose 6D)
 * with the ProDMP mean velocity prediction and publishes the resulting command to
 * the real-time QP controller as a QpTarget.
 *
 * Architecture / threading model
 * ------------------------------
 * Inputs arrive asynchronously on subscription callbacks (executor threads) and
 * are cached in member fields guarded by ``data_mutex_``. A mid-frequency wall
 * timer (default 200 Hz) performs the arbitration: it takes a consistent snapshot
 * of the cached inputs under the lock, releases the lock, runs the (lock-free)
 * SharedAutonomyArbitrator computation, and publishes. This decouples the
 * high-frequency QP controller loop from the mid-frequency blending evaluation
 * while keeping all shared state access mutually exclusive.
 *
 * Bimanual handling
 * -----------------
 * The Virtuose is a single device that controls one arm at a time via an active-arm
 * switch. This node arbitrates the velocity of a single configurable arm
 * (``arbitrator.arm``). When the human is NOT controlling this arm (active-arm
 * mismatch) or the human input is stale (timeout), the node falls back to pure
 * ProDMP autonomy (alpha = 1), which is exactly the desired behaviour for the
 * autonomous arm (e.g. the left arm stabilising the receptacle).
 */

#include <algorithm>
#include <array>
#include <chrono>
#include <memory>
#include <mutex>
#include <string>

#include <Eigen/Dense>
#include <rclcpp/rclcpp.hpp>

#include <geometry_msgs/msg/twist_stamped.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <std_msgs/msg/string.hpp>

#include "triago_qp_msgs/msg/qp_target.hpp"

#include "shared_autonomy_arbitrator/shared_autonomy_arbitrator.hpp"

namespace shared_autonomy {

namespace {
constexpr int kTwistDim = 6;

/// Converts a geometry_msgs Twist into a 6D Eigen vector [vx vy vz wx wy wz].
Eigen::VectorXd twist_to_vector(const geometry_msgs::msg::Twist & twist) {
    Eigen::VectorXd v(kTwistDim);
    v << twist.linear.x, twist.linear.y, twist.linear.z,
         twist.angular.x, twist.angular.y, twist.angular.z;
    return v;
}

/// Converts a 6D Eigen vector into a geometry_msgs Twist.
geometry_msgs::msg::Twist vector_to_twist(const Eigen::VectorXd & v) {
    geometry_msgs::msg::Twist twist;
    twist.linear.x = v(0); twist.linear.y = v(1); twist.linear.z = v(2);
    twist.angular.x = v(3); twist.angular.y = v(4); twist.angular.z = v(5);
    return twist;
}
}  // namespace

class ArbitratorNode final : public rclcpp::Node {
public:
    ArbitratorNode()
    : rclcpp::Node("shared_autonomy_arbitrator") {
        // --- Topic configuration -------------------------------------------------
        const auto human_topic = declare_parameter<std::string>(
            "arbitrator.human_twist_topic", "haption/twist_cmd");
        const auto prodmp_target_topic = declare_parameter<std::string>(
            "arbitrator.prodmp_target_topic", "prodmp/target_state");
        const auto prodmp_cov_topic = declare_parameter<std::string>(
            "arbitrator.prodmp_velocity_covariance_topic", "prodmp/velocity_covariance");
        const auto active_arm_topic = declare_parameter<std::string>(
            "arbitrator.active_arm_topic", "virtuose/active_arm");
        const auto command_topic = declare_parameter<std::string>(
            "arbitrator.command_topic", "qp/target_state/right");
        const auto alpha_topic = declare_parameter<std::string>(
            "arbitrator.alpha_topic", "arbitrator/alpha");

        // --- Behavioural configuration -------------------------------------------
        arm_ = declare_parameter<std::string>("arbitrator.arm", "right");
        rate_hz_ = declare_parameter<double>("arbitrator.rate_hz", 200.0);
        human_input_timeout_ = declare_parameter<double>("arbitrator.human_input_timeout_s", 0.2);
        blend_angular_ = declare_parameter<bool>("arbitrator.blend_angular", false);
        angular_covariance_ = declare_parameter<double>("arbitrator.default_angular_covariance", 1.0);
        default_linear_covariance_ = declare_parameter<double>("arbitrator.default_linear_covariance", 0.05);

        // --- Arbitrator tuning ---------------------------------------------------
        ArbitratorParams params;
        params.scaling_factor = declare_parameter<double>("arbitrator.scaling_factor", 1.0);
        params.covariance_regularization =
            declare_parameter<double>("arbitrator.covariance_regularization", 1.0e-6);
        params.alpha_min = declare_parameter<double>("arbitrator.alpha_min", 0.0);
        params.alpha_max = declare_parameter<double>("arbitrator.alpha_max", 1.0);
        params.kalman_process_variance =
            declare_parameter<double>("arbitrator.kalman_process_variance", 0.05);
        params.kalman_measurement_variance =
            declare_parameter<double>("arbitrator.kalman_measurement_variance", 0.25);
        params.enable_smoothing = declare_parameter<bool>("arbitrator.enable_smoothing", true);

        if (rate_hz_ <= 0.0) {
            throw std::invalid_argument("arbitrator.rate_hz must be positive.");
        }
        arbitrator_.setParams(params);

        // --- Publishers / subscribers --------------------------------------------
        command_pub_ = create_publisher<triago_qp_msgs::msg::QpTarget>(command_topic, 10);
        alpha_pub_ = create_publisher<std_msgs::msg::Float64>(alpha_topic, 10);

        human_sub_ = create_subscription<geometry_msgs::msg::TwistStamped>(
            human_topic, 10,
            std::bind(&ArbitratorNode::human_callback, this, std::placeholders::_1));
        prodmp_target_sub_ = create_subscription<triago_qp_msgs::msg::QpTarget>(
            prodmp_target_topic, 10,
            std::bind(&ArbitratorNode::prodmp_target_callback, this, std::placeholders::_1));
        prodmp_cov_sub_ = create_subscription<std_msgs::msg::Float64MultiArray>(
            prodmp_cov_topic, 10,
            std::bind(&ArbitratorNode::prodmp_covariance_callback, this, std::placeholders::_1));
        active_arm_sub_ = create_subscription<std_msgs::msg::String>(
            active_arm_topic, 10,
            std::bind(&ArbitratorNode::active_arm_callback, this, std::placeholders::_1));

        const auto period = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::duration<double>(1.0 / rate_hz_));
        timer_ = create_wall_timer(period, std::bind(&ArbitratorNode::control_loop, this));

        // The covariance starts as an isotropic default until a message arrives.
        prodmp_covariance_ = Eigen::MatrixXd::Identity(kTwistDim, kTwistDim) * default_linear_covariance_;
        for (int i = 3; i < kTwistDim; ++i) prodmp_covariance_(i, i) = angular_covariance_;

        RCLCPP_INFO(get_logger(),
            "Shared-autonomy arbitrator ready for arm '%s' at %.1f Hz. "
            "Blending '%s' (+cov '%s') with human '%s' -> '%s'.",
            arm_.c_str(), rate_hz_, prodmp_target_topic.c_str(), prodmp_cov_topic.c_str(),
            human_topic.c_str(), command_topic.c_str());
    }

private:
    // --- Subscription callbacks (executor threads) -------------------------------
    void human_callback(const geometry_msgs::msg::TwistStamped::SharedPtr message) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        human_twist_ = twist_to_vector(message->twist);
        last_human_stamp_ = now();
        human_received_ = true;
    }

    void prodmp_target_callback(const triago_qp_msgs::msg::QpTarget::SharedPtr message) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        prodmp_target_ = *message;
        prodmp_received_ = true;
    }

    void prodmp_covariance_callback(const std_msgs::msg::Float64MultiArray::SharedPtr message) {
        const auto & data = message->data;
        Eigen::MatrixXd cov = Eigen::MatrixXd::Identity(kTwistDim, kTwistDim) * default_linear_covariance_;
        for (int i = 3; i < kTwistDim; ++i) cov(i, i) = angular_covariance_;

        if (data.size() == 9U) {
            // 3x3 linear covariance (the ProDMP models linear velocity only).
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    cov(r, c) = data[static_cast<std::size_t>(r * 3 + c)];
        } else if (data.size() == 36U) {
            // Full 6x6 covariance.
            for (int r = 0; r < kTwistDim; ++r)
                for (int c = 0; c < kTwistDim; ++c)
                    cov(r, c) = data[static_cast<std::size_t>(r * kTwistDim + c)];
        } else {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                "Ignoring ProDMP covariance with %zu elements (expected 9 or 36).", data.size());
            return;
        }

        std::lock_guard<std::mutex> lock(data_mutex_);
        prodmp_covariance_ = cov;
    }

    void active_arm_callback(const std_msgs::msg::String::SharedPtr message) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        active_arm_ = message->data;
    }

    // --- Mid-frequency arbitration loop ------------------------------------------
    void control_loop() {
        // Take a consistent snapshot of all shared inputs under the lock.
        triago_qp_msgs::msg::QpTarget target;
        Eigen::VectorXd human_twist;
        Eigen::MatrixXd covariance;
        bool human_active = false;
        bool prodmp_ready = false;
        {
            std::lock_guard<std::mutex> lock(data_mutex_);
            prodmp_ready = prodmp_received_;
            target = prodmp_target_;
            covariance = prodmp_covariance_;
            human_twist = human_twist_;

            const bool fresh = human_received_ &&
                (now() - last_human_stamp_).seconds() <= human_input_timeout_;
            const bool arm_matches = active_arm_.empty() || active_arm_ == arm_;
            human_active = fresh && arm_matches;
        }

        if (!prodmp_ready) {
            // No autonomous reference yet: nothing safe to command.
            return;
        }

        const Eigen::VectorXd v_prodmp = twist_to_vector(target.twist);

        Eigen::VectorXd v_cmd;
        double alpha = 1.0;
        if (human_active) {
            v_cmd = arbitrator_.computeBlendedCommand(human_twist, v_prodmp, covariance);
            alpha = arbitrator_.getLastAlpha();
            if (!blend_angular_) {
                // ProDMP keeps orientation constant; let the human own the angular DOF.
                v_cmd.tail<3>() = human_twist.tail<3>();
            }
        } else {
            // Pure autonomy: track the ProDMP reference and reset the agreement filter
            // so the next hand-over starts from a clean confidence estimate.
            v_cmd = v_prodmp;
            arbitrator_.reset();
        }

        // Publish the blended command as a QpTarget: keep the ProDMP feedforward pose
        // and duration, override the twist with the arbitrated velocity.
        triago_qp_msgs::msg::QpTarget command = target;
        command.header.stamp = now();
        command.twist = vector_to_twist(v_cmd);
        command_pub_->publish(command);

        std_msgs::msg::Float64 alpha_msg;
        alpha_msg.data = alpha;
        alpha_pub_->publish(alpha_msg);
    }

    // --- Members -----------------------------------------------------------------
    SharedAutonomyArbitrator arbitrator_;

    std::mutex data_mutex_;
    Eigen::VectorXd human_twist_{Eigen::VectorXd::Zero(kTwistDim)};
    Eigen::MatrixXd prodmp_covariance_{Eigen::MatrixXd::Identity(kTwistDim, kTwistDim)};
    triago_qp_msgs::msg::QpTarget prodmp_target_;
    std::string active_arm_;
    rclcpp::Time last_human_stamp_;
    bool human_received_{false};
    bool prodmp_received_{false};

    std::string arm_;
    double rate_hz_{200.0};
    double human_input_timeout_{0.2};
    bool blend_angular_{false};
    double angular_covariance_{1.0};
    double default_linear_covariance_{0.05};

    rclcpp::Publisher<triago_qp_msgs::msg::QpTarget>::SharedPtr command_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr alpha_pub_;
    rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr human_sub_;
    rclcpp::Subscription<triago_qp_msgs::msg::QpTarget>::SharedPtr prodmp_target_sub_;
    rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr prodmp_cov_sub_;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr active_arm_sub_;
    rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace shared_autonomy

int main(int argc, char ** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<shared_autonomy::ArbitratorNode>());
    rclcpp::shutdown();
    return 0;
}
