// USAGE: ros2 run triago_qp_controller send_target --ros-args -p right_pos:=[0.5,-0.5,1.0] -p right_rpy:=[0.0,1.57,0.0] -p left_pos:=[0.5,0.5,1.0] -p left_rpy:=[0.0,1.57,0.0] -p duration:=5.0 -p v_max:=0.15 -p w_max:=0.3

#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <vector>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <visualization_msgs/msg/marker.hpp>
#include <Eigen/Geometry>

// Custom Messages
#include "triago_qp_msgs/msg/qp_target.hpp" 
#include "triago_qp_msgs/msg/qp_state.hpp" 

using namespace std::chrono_literals;

class TargetShooter : public rclcpp::Node {
public:
    TargetShooter() : Node("target_shooter_node") {
        // 1. Declare command-line parameters
        this->declare_parameter("right_pos", std::vector<double>({}));
        this->declare_parameter("left_pos", std::vector<double>({}));
        this->declare_parameter("right_rpy", std::vector<double>({}));  
        this->declare_parameter("left_rpy", std::vector<double>({}));
        this->declare_parameter("duration", 5.0); // Base duration (can be extended by speed limits)
        
        // Safety velocity limits (m/s and rad/s)
        this->declare_parameter("v_max", 0.2); 
        this->declare_parameter("w_max", 0.30); 

        // 2. Setup Publishers (Sending targets to QP Controller)
        pub_right_ = this->create_publisher<triago_qp_msgs::msg::QpTarget>("/qp/target_state/right", 10);
        pub_left_ = this->create_publisher<triago_qp_msgs::msg::QpTarget>("/qp/target_state/left", 10);
        
        // 3. Setup Subscriber (Read current state before generating trajectory)
        sub_ee_ = this->create_subscription<triago_qp_msgs::msg::QpState>(
            "/qp_debug/ee_real", 10, 
            std::bind(&TargetShooter::stateCallback, this, std::placeholders::_1));

        state_received_ = false;

        // Run the trajectory loop at 100 Hz on the ROS clock (NOT the wall clock).
        // With use_sim_time=true this fires on /clock, and -- crucially -- the whole
        // trajectory is driven by this->now(), so 'elapsed' is measured in SIMULATION
        // time. On a wall clock at RTF != 1 (e.g. 0.5) the reference would sweep in
        // wall seconds -> ~2x too fast for the sim-time QP -> lag and premature stop.
        // On real hardware (use_sim_time=false) the ROS clock == wall clock, so
        // behaviour is unchanged.
        timer_ = rclcpp::create_timer(
            this, this->get_clock(),
            rclcpp::Duration::from_seconds(0.01),
            std::bind(&TargetShooter::timer_callback, this));

        RCLCPP_INFO(this->get_logger(), "Target Shooter initialized. Waiting for current state from QP Controller...");
    }

private:
    void stateCallback(const triago_qp_msgs::msg::QpState::SharedPtr msg) {
        if (state_received_) return;

        RCLCPP_INFO(this->get_logger(), "Initial state acquired. Computing safe trajectory...");

        // Acquire starting positions and orientations
        p_curr_r_ << msg->ee_pose_right.position.x, msg->ee_pose_right.position.y, msg->ee_pose_right.position.z;
        p_curr_l_ << msg->ee_pose_left.position.x, msg->ee_pose_left.position.y, msg->ee_pose_left.position.z;
        
        q_curr_r_ = Eigen::Quaterniond(msg->ee_pose_right.orientation.w, msg->ee_pose_right.orientation.x, 
                                       msg->ee_pose_right.orientation.y, msg->ee_pose_right.orientation.z);
        q_curr_l_ = Eigen::Quaterniond(msg->ee_pose_left.orientation.w, msg->ee_pose_left.orientation.x, 
                                       msg->ee_pose_left.orientation.y, msg->ee_pose_left.orientation.z);

        R_start_right_ = q_curr_r_.toRotationMatrix();
        R_start_left_ = q_curr_l_.toRotationMatrix();

        // Fetch target parameters
        std::vector<double> r_pos_param = this->get_parameter("right_pos").as_double_array();
        std::vector<double> l_pos_param = this->get_parameter("left_pos").as_double_array();
        std::vector<double> r_rpy_param = this->get_parameter("right_rpy").as_double_array();
        std::vector<double> l_rpy_param = this->get_parameter("left_rpy").as_double_array();
        
        double min_duration = this->get_parameter("duration").as_double();
        double v_max = this->get_parameter("v_max").as_double();
        double w_max = this->get_parameter("w_max").as_double();

        // Assign goals (fallback to current position if parameter is empty)
        if (r_pos_param.size() == 3) {
            p_goal_right_ << r_pos_param[0], r_pos_param[1], r_pos_param[2];
        } else {
            p_goal_right_ = p_curr_r_;
        }

        if (l_pos_param.size() == 3) {
            p_goal_left_ << l_pos_param[0], l_pos_param[1], l_pos_param[2];
        } else {
            p_goal_left_ = p_curr_l_;
        }

        // Calculate rotation goals
        if (r_rpy_param.size() == 3) {
            Eigen::AngleAxisd roll(r_rpy_param[0], Eigen::Vector3d::UnitX());
            Eigen::AngleAxisd pitch(r_rpy_param[1], Eigen::Vector3d::UnitY());
            Eigen::AngleAxisd yaw(r_rpy_param[2], Eigen::Vector3d::UnitZ());
            R_goal_right_ = (yaw * pitch * roll).toRotationMatrix();
        } else {
            R_goal_right_ = R_start_right_;
        }

        if (l_rpy_param.size() == 3) {
            Eigen::AngleAxisd roll(l_rpy_param[0], Eigen::Vector3d::UnitX());
            Eigen::AngleAxisd pitch(l_rpy_param[1], Eigen::Vector3d::UnitY());
            Eigen::AngleAxisd yaw(l_rpy_param[2], Eigen::Vector3d::UnitZ());
            R_goal_left_ = (yaw * pitch * roll).toRotationMatrix();
        } else {
            R_goal_left_ = R_start_left_;
        }

        // Calculate total rotational displacement in the base frame
        Eigen::AngleAxisd angle_axis_base_r(R_goal_right_ * R_start_right_.transpose());
        theta_base_r_ = angle_axis_base_r.axis() * angle_axis_base_r.angle();

        Eigen::AngleAxisd angle_axis_base_l(R_goal_left_ * R_start_left_.transpose());
        theta_base_l_ = angle_axis_base_l.axis() * angle_axis_base_l.angle();

        // Pre-compute quaternions for SLERP (done once, not every tick).
        // Enforce same-hemisphere so slerp always takes the short path.
        q_start_r_ = Eigen::Quaterniond(R_start_right_);
        q_goal_r_ = Eigen::Quaterniond(R_goal_right_);
        if (q_goal_r_.dot(q_start_r_) < 0.0) q_goal_r_.coeffs() *= -1.0;

        q_start_l_ = Eigen::Quaterniond(R_start_left_);
        q_goal_l_ = Eigen::Quaterniond(R_goal_left_);
        if (q_goal_l_.dot(q_start_l_) < 0.0) q_goal_l_.coeffs() *= -1.0;

        // =====================================================================
        // KINEMATIC TIME-SCALING LOGIC
        // =====================================================================
        
        // 1. Calculate Cartesian and Angular Distances
        double dist_lin_r = (p_goal_right_ - p_curr_r_).norm();
        double dist_lin_l = (p_goal_left_ - p_curr_l_).norm();

        Eigen::AngleAxisd aa_r(R_start_right_.transpose() * R_goal_right_);
        double dist_ang_r = std::abs(aa_r.angle());

        Eigen::AngleAxisd aa_l(R_start_left_.transpose() * R_goal_left_);
        double dist_ang_l = std::abs(aa_l.angle());

        // 2. Compute the minimum time required to respect v_max and w_max
        // Factor 1.875 represents the peak velocity multiplier for a 5th order polynomial
        double t_req_lin_r = (v_max > 0.0) ? (1.875 * dist_lin_r / v_max) : 0.0;
        double t_req_ang_r = (w_max > 0.0) ? (1.875 * dist_ang_r / w_max) : 0.0;
        double t_req_lin_l = (v_max > 0.0) ? (1.875 * dist_lin_l / v_max) : 0.0;
        double t_req_ang_l = (w_max > 0.0) ? (1.875 * dist_ang_l / w_max) : 0.0;

        double final_duration_r = std::max({min_duration, t_req_lin_r, t_req_ang_r});
        double final_duration_l = std::max({min_duration, t_req_lin_l, t_req_ang_l});
        traj_duration_r_ = final_duration_r;
        traj_duration_l_ = final_duration_l;

        RCLCPP_INFO(this->get_logger(), "Trajectory scaled safely. Synchronized Duration: %.2f seconds", std::max(final_duration_r, final_duration_l));

        // Lock starting state and begin execution
        state_received_ = true;
        start_time_ = this->now();
        sub_ee_.reset(); 
    }

    void timer_callback() {
        if (!state_received_) return;

        double elapsed = (this->now() - start_time_).seconds();

        // Both arms start together but may have different durations (their
        // distances differ). The maneuver is only complete once the LONGER of
        // the two has finished. Shutting down on the right arm's duration alone
        // freezes a still-moving left arm at an intermediate pose (and, because
        // the QP never expires targets, it holds that stale pose + non-zero
        // feedforward twist) -> "one hand reaches the target, the other stops
        // mid-trajectory".
        const double traj_duration_max = std::max(traj_duration_r_, traj_duration_l_);

        // Nothing to do if neither arm has to move (avoids divide-by-zero below).
        if (traj_duration_max <= 1e-4) {
            rclcpp::shutdown();
            return;
        }

        // AUTO-SHUTDOWN LOGIC (0.5s buffer) -- gated on the LONGER trajectory so
        // both arms are guaranteed to have reached s=1 (goal, zero feedforward)
        // in their final published message before we stop publishing.
        if (elapsed > (traj_duration_max + 0.5)) {
            RCLCPP_INFO(this->get_logger(), "Trajectory completed successfully. Shutting down Target Shooter.");
            rclcpp::shutdown();
            return;
        }

        // Trajectory Interpolation (Normalized Time t in [0, 1]). Each per-arm
        // duration is floored to avoid divide-by-zero when one arm has zero
        // displacement (it then stays pinned at s=1 = its start = its goal).
        double t_r = std::min(elapsed / std::max(traj_duration_r_, 1e-6), 1.0);
        double t_l = std::min(elapsed / std::max(traj_duration_l_, 1e-6), 1.0);

        // Compute 5th order polynomial scaling factor
        double s_r = 10 * std::pow(t_r, 3) - 15 * std::pow(t_r, 4) + 6 * std::pow(t_r, 5);
        double s_l = 10 * std::pow(t_l, 3) - 15 * std::pow(t_l, 4) + 6 * std::pow(t_l, 5);
        
        // Derivative for velocity mapping
        double ds_r = (30 * std::pow(t_r, 2) - 60 * std::pow(t_r, 3) + 30 * std::pow(t_r, 4)) / traj_duration_r_;
        double ds_l = (30 * std::pow(t_l, 2) - 60 * std::pow(t_l, 3) + 30 * std::pow(t_l, 4)) / traj_duration_l_;

        Eigen::Vector3d p_des_r = p_curr_r_ + s_r * (p_goal_right_ - p_curr_r_);
        Eigen::Vector3d p_des_l = p_curr_l_ + s_l * (p_goal_left_ - p_curr_l_);

        Eigen::Vector3d v_des_r = ds_r * (p_goal_right_ - p_curr_r_);
        Eigen::Vector3d v_des_l = ds_l * (p_goal_left_ - p_curr_l_);

        // Orientation interpolation using SLERP (pre-computed, hemisphere-safe)
        Eigen::Quaterniond q_des_r = q_start_r_.slerp(s_r, q_goal_r_);
        Eigen::Quaterniond q_des_l = q_start_l_.slerp(s_l, q_goal_l_);

        Eigen::Vector3d w_des_r = ds_r * theta_base_r_;
        Eigen::Vector3d w_des_l = ds_l * theta_base_l_;

        // Publish Targets
        triago_qp_msgs::msg::QpTarget msg_right;
        msg_right.pose.position.x = p_des_r.x();
        msg_right.pose.position.y = p_des_r.y();
        msg_right.pose.position.z = p_des_r.z();
        msg_right.pose.orientation.x = q_des_r.x();
        msg_right.pose.orientation.y = q_des_r.y();
        msg_right.pose.orientation.z = q_des_r.z();
        msg_right.pose.orientation.w = q_des_r.w();
        msg_right.twist.linear.x = v_des_r.x();
        msg_right.twist.linear.y = v_des_r.y();
        msg_right.twist.linear.z = v_des_r.z();
        msg_right.twist.angular.x = w_des_r.x();
        msg_right.twist.angular.y = w_des_r.y();
        msg_right.twist.angular.z = w_des_r.z();
        msg_right.duration = traj_duration_r_;
        pub_right_->publish(msg_right);

        triago_qp_msgs::msg::QpTarget msg_left;
        msg_left.pose.position.x = p_des_l.x();
        msg_left.pose.position.y = p_des_l.y();
        msg_left.pose.position.z = p_des_l.z();
        msg_left.pose.orientation.x = q_des_l.x();
        msg_left.pose.orientation.y = q_des_l.y();
        msg_left.pose.orientation.z = q_des_l.z();
        msg_left.pose.orientation.w = q_des_l.w();
        msg_left.twist.linear.x = v_des_l.x();
        msg_left.twist.linear.y = v_des_l.y();
        msg_left.twist.linear.z = v_des_l.z();
        msg_left.twist.angular.x = w_des_l.x();
        msg_left.twist.angular.y = w_des_l.y();
        msg_left.twist.angular.z = w_des_l.z();
        msg_left.duration = traj_duration_l_;
        pub_left_->publish(msg_left);
    }

    bool state_received_;
    Eigen::Vector3d p_goal_right_, p_goal_left_;
    Eigen::Matrix3d R_start_right_, R_start_left_; 
    Eigen::Matrix3d R_goal_right_, R_goal_left_;
    Eigen::Vector3d theta_base_r_, theta_base_l_;
    Eigen::Quaterniond q_start_r_, q_goal_r_, q_start_l_, q_goal_l_;
    Eigen::Vector3d p_curr_r_, v_curr_r_, p_curr_l_, v_curr_l_;
    Eigen::Vector3d w_curr_r_, w_curr_l_;
    Eigen::Quaterniond q_curr_r_, q_curr_l_;
    rclcpp::Time start_time_;
    double traj_duration_r_ = 0.0;
    double traj_duration_l_ = 0.0;

    rclcpp::Publisher<triago_qp_msgs::msg::QpTarget>::SharedPtr pub_right_;
    rclcpp::Publisher<triago_qp_msgs::msg::QpTarget>::SharedPtr pub_left_;
    rclcpp::Subscription<triago_qp_msgs::msg::QpState>::SharedPtr sub_ee_;
    rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char ** argv) {
    rclcpp::init(argc, argv);
    auto shooter_node = std::make_shared<TargetShooter>();
    rclcpp::spin(shooter_node);
    rclcpp::shutdown();
    return 0;
}