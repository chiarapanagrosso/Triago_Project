// USAGE: ros2 run triago_qp_controller test_interactive --ros-args -p right_pos:=[0.5,-0.5,1.0] -p right_rpy:=[0.0,1.57,0.0] -p left_pos:=[0.5,0.5,1.0] -p left_rpy:=[0.0,1.57,0.0]


// #include <rclcpp/rclcpp.hpp>
// #include <std_msgs/msg/float64_multi_array.hpp>
// #include <std_msgs/msg/float64_multi_array.hpp>

// #include <vector>
// #include <chrono>
// #include <visualization_msgs/msg/marker.hpp>
// #include <Eigen/Geometry>

// // Include the actual controller
// #include "triago_qp_msgs/msg/qp_target.hpp" 
// #include "triago_qp_msgs/msg/qp_state.hpp" 
#include "triago_qp_controller/qp_controller.hpp"

// using namespace std::chrono_literals;

// class TargetShooter : public rclcpp::Node {
// public:
//     TargetShooter() : Node("target_shooter_node") {
//         // Declare command-line parameters for position and orientation targets
//         this->declare_parameter("right_pos", std::vector<double>({}));
//         this->declare_parameter("left_pos", std::vector<double>({}));
//         this->declare_parameter("right_rpy", std::vector<double>({}));  
//         this->declare_parameter("left_rpy", std::vector<double>({}));   

//         this->declare_parameter("v_max_lin", 0.2); // max linear velocity in m/s (e.g., (0.05) 5 cm/s)
//         this->declare_parameter("w_max_ang", 0.2);  // max angular velocity in rad/s
//         this->declare_parameter("t_min", 1.0);      // minimum trajectory time in seconds


//         // Create publishers for the target topic
//         pub_right_ = this->create_publisher<triago_qp_msgs::msg::QpTarget>("/qp/target_state/right", 10);
//         pub_left_  = this->create_publisher<triago_qp_msgs::msg::QpTarget>("/qp/target_state/left", 10);

//         // Subscribe to the real feedback to know the robot's initial position
//         sub_ee_ = this->create_subscription<triago_qp_msgs::msg::QpState>(
//             "/qp_debug/ee_real", 10, std::bind(&TargetShooter::eeCallback, this, std::placeholders::_1));

//         // Marker publishers for RViz
//         marker_pub_target_ = this->create_publisher<visualization_msgs::msg::Marker>("/rviz/target_marker", 1);
//         marker_pub_tracked_ = this->create_publisher<visualization_msgs::msg::Marker>("/rviz/tracked_marker", 1);

//         // 100Hz Timer to continuously publish the interpolated trajectory
//         timer_ = this->create_wall_timer(5ms, std::bind(&TargetShooter::timerCallback, this));
//     }

// private:
//     // Helper to publish a marker
//     void publishMarker(rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr pub, const Eigen::Vector3d& pos, int id, float r, float g, float b, const std::string& ns) {
//         visualization_msgs::msg::Marker marker;
//         marker.header.frame_id = "base_link";
//         marker.header.stamp = this->now();
//         marker.ns = ns;
//         marker.id = id;
//         marker.type = visualization_msgs::msg::Marker::SPHERE;
//         marker.action = visualization_msgs::msg::Marker::ADD;
//         marker.pose.position.x = pos.x();
//         marker.pose.position.y = pos.y();
//         marker.pose.position.z = pos.z();
//         marker.pose.orientation.x = 0.0;
//         marker.pose.orientation.y = 0.0;
//         marker.pose.orientation.z = 0.0;
//         marker.pose.orientation.w = 1.0;
//         marker.scale.x = 0.05;
//         marker.scale.y = 0.05;
//         marker.scale.z = 0.05;
//         marker.color.a = 1.0;
//         marker.color.r = r;
//         marker.color.g = g;
//         marker.color.b = b;
//         pub->publish(marker);
//     }

//     void eeCallback(const triago_qp_msgs::msg::QpState::SharedPtr msg) {         
//         if (!initialized_) {
//             // Right EE
//             p_start_right_= Eigen::Vector3d(
//                                     msg->ee_pose_right.position.x, 
//                                     msg->ee_pose_right.position.y, 
//                                     msg->ee_pose_right.position.z
//                                 );
//             Eigen::Quaterniond q_r(
//                                     msg->ee_pose_right.orientation.w, 
//                                     msg->ee_pose_right.orientation.x, 
//                                     msg->ee_pose_right.orientation.y, 
//                                     msg->ee_pose_right.orientation.z
//                                 );
//             R_start_right_ = q_r.toRotationMatrix();
            
//             // Left EE
//             p_start_left_ = Eigen::Vector3d(
//                                     msg->ee_pose_left.position.x, 
//                                     msg->ee_pose_left.position.y, 
//                                     msg->ee_pose_left.position.z
//                                 );
//             Eigen::Quaterniond q_l(
//                                     msg->ee_pose_left.orientation.w, 
//                                     msg->ee_pose_left.orientation.x, 
//                                     msg->ee_pose_left.orientation.y, 
//                                     msg->ee_pose_left.orientation.z
//                                 );
//             R_start_left_ = q_l.toRotationMatrix();

//             auto p_goal_r = this->get_parameter("right_pos").as_double_array();
//             auto p_goal_l = this->get_parameter("left_pos").as_double_array();
//             auto rpy_goal_r = this->get_parameter("right_rpy").as_double_array();
//             auto rpy_goal_l = this->get_parameter("left_rpy").as_double_array();
//             double v_max_lin = this->get_parameter("v_max_lin").as_double();
//             double w_max_ang = this->get_parameter("w_max_ang").as_double();
//             double t_min = this->get_parameter("t_min").as_double();


//             double required_time_r = t_min;
//             double required_time_l = t_min;

//             if (p_goal_r.size() == 3 && rpy_goal_r.size() == 3) {
//                 p_goal_right_ = Eigen::Map<Eigen::Vector3d>(p_goal_r.data());
//                 R_goal_right_ = rpyToMat(rpy_goal_r);
//                 active_right_ = true;
//                 RCLCPP_INFO(this->get_logger(), "Right Arm Target Registered.");

//                 // Linear distance
//                 double dist_lin_r = (p_goal_right_ - p_start_right_).norm();
                    
//                 // Angular distance
//                 Eigen::AngleAxisd aa_err_r(R_start_right_.transpose() * R_goal_right_);
//                 double dist_ang_r = std::abs(aa_err_r.angle());

//                 // Update required time if this arm needs more time
//                 required_time_r = std::max(required_time_r, dist_lin_r / v_max_lin);
//                 required_time_r = std::max(required_time_r, dist_ang_r / w_max_ang);
//                 traj_duration_r_ = required_time_r;
//             } else {
//                 p_goal_right_ = p_start_right_;
//                 R_goal_right_ = R_start_right_;
//             }


//             if (p_goal_l.size() == 3 && rpy_goal_l.size() == 3) {
//                 p_goal_left_ = Eigen::Map<Eigen::Vector3d>(p_goal_l.data());
//                 R_goal_left_ = rpyToMat(rpy_goal_l);
//                 active_left_ = true;
//                 // Linear distance
//                 double dist_lin_l = (p_goal_left_ - p_start_left_).norm();
                    
//                 // Angular distance
//                 Eigen::AngleAxisd aa_err_l(R_start_left_.transpose() * R_goal_left_);
//                 double dist_ang_l = std::abs(aa_err_l.angle());

//                 // Update required time if this arm needs more time
//                 required_time_l = std::max(required_time_l, dist_lin_l / v_max_lin);
//                 required_time_l = std::max(required_time_l, dist_ang_l / w_max_ang);
//                 traj_duration_l_ = required_time_l;
//             } else {                    
//                 p_goal_left_ = p_start_left_;
//                 R_goal_left_ = R_start_left_;
//             }
            
//             if (!active_right_ && !active_left_) {
//                 RCLCPP_INFO(this->get_logger(), "No targets provided. TargetShooter is IDLE.");
//             } else {
//                 RCLCPP_INFO(this->get_logger(), "Calculated Trajectory Durations - Right: %.2f s, Left: %.2f s", traj_duration_r_, traj_duration_l_);
//             }
//             start_time_ = this->now();
//             initialized_ = true;
//         }
//     }

//     void computeMinimumJerk(const Eigen::Vector3d&start, const Eigen::Vector3d& goal, 
//                             double t, double T,
//                             Eigen::Vector3d& p_out, Eigen::Vector3d& v_out) {

//         if (t <= 0.0) {
//             p_out = start;
//             v_out = Eigen::Vector3d::Zero();
//         } else if (t >= T) {
//             p_out = goal;
//             v_out = Eigen::Vector3d::Zero();
//         } else {
//             double tau = t / T;
//             double tau2 = tau * tau;
//             double tau3 = tau2 * tau;
//             double tau4 = tau3 * tau;
//             double tau5 = tau4 * tau;

//             double s = 10.0 * tau3 - 15.0 * tau4 + 6.0 * tau5;
//             double s_dot = (30.0 * tau2 - 60.0 * tau3 + 30.0 * tau4) / T;

//             p_out = start + s * (goal - start);
//             v_out = s_dot * (goal - start);
//         }
//     }


//     void computeOrientationTrajectory(const Eigen::Matrix3d& R_start, const Eigen::Matrix3d& R_goal, 
//                                         double t, double T, Eigen::Quaterniond&quat_out, Eigen::Vector3d& w_out) {

//         if (t <= 0.0) {
//             quat_out= Eigen::Quaterniond(R_start);
//             w_out = Eigen::Vector3d::Zero();
//             return;
//         }
//         if (t >= T) {
//             quat_out = Eigen::Quaterniond(R_goal);
//             w_out = Eigen::Vector3d::Zero();
//             return;
//         }

//         double tau = t / T;
//         double tau2 = tau * tau;
//         double tau3 = tau2 * tau;
//         double tau4 = tau3 * tau;
//         double tau5 = tau4 * tau;

//         double s = 10 * tau3 - 15 * tau4 + 6 * tau5;
//         double s_dot = (30 * tau2 - 60 * tau3 + 30 * tau4) / T;

//         Eigen::Matrix3d R_err = R_start.transpose() * R_goal;
//         Eigen::AngleAxisd aa_err(R_err);
//         double theta = aa_err.angle();
//         Eigen::Vector3d axis = aa_err.axis();

//         Eigen::AngleAxisd aa_interp(s * theta, axis);
//         Eigen::Matrix3d R_d = R_start * aa_interp.toRotationMatrix();
//         quat_out = Eigen::Quaterniond(R_d);

//         w_out = R_start * axis * (s_dot * theta);
//     }

//     void timerCallback() {
//         if (!initialized_) return;

//         double t = (this->now() - start_time_).seconds();

//         if (active_right_) {
//             computeMinimumJerk(p_start_right_, p_goal_right_, t, traj_duration_r_, p_curr_r_, v_curr_r_);
//             computeOrientationTrajectory(R_start_right_, R_goal_right_, t, traj_duration_r_, q_curr_r_, w_curr_r_);
//             publishState(pub_right_, p_curr_r_, q_curr_r_, v_curr_r_, w_curr_r_, traj_duration_r_);
//             publishMarker(marker_pub_target_, p_goal_right_, 0, 0.0f, 1.0f, 0.0f, "target");
//             publishMarker(marker_pub_tracked_, p_curr_r_, 1, 1.0f, 0.0f, 0.0f, "tracked");
//         }

//         if (active_left_) {
//             computeMinimumJerk(p_start_left_, p_goal_left_, t, traj_duration_l_, p_curr_l_, v_curr_l_);
//             computeOrientationTrajectory(R_start_left_, R_goal_left_, t, traj_duration_l_, q_curr_l_, w_curr_l_);
//             publishState(pub_left_, p_curr_l_, q_curr_l_, v_curr_l_, w_curr_l_, traj_duration_l_);
//             publishMarker(marker_pub_target_, p_goal_left_, 2, 0.0f, 1.0f, 0.0f, "target");
//             publishMarker(marker_pub_tracked_, p_curr_l_, 3, 1.0f, 0.0f, 0.0f, "tracked");
//         }
//     }

//     Eigen::Matrix3d rpyToMat(std::vector<double> rpy) 
//     {
//         Eigen::AngleAxisd rollAngle(rpy[0], Eigen::Vector3d::UnitX());
//         Eigen::AngleAxisd pitchAngle(rpy[1], Eigen::Vector3d::UnitY());
//         Eigen::AngleAxisd yawAngle(rpy[2], Eigen::Vector3d::UnitZ());
//         // Standard ROS convention (Yaw * Pitch * Roll)
//         Eigen::Quaterniond q = yawAngle * pitchAngle * rollAngle;
        
//         return q.matrix();
//     }

//     void publishState(rclcpp::Publisher<triago_qp_msgs::msg::QpTarget>::SharedPtr pub, 
//                       const Eigen::Vector3d& pos, const Eigen::Quaterniond& quat,
//                       const Eigen::Vector3d& vel, const Eigen::Vector3d& omega, double duration) {
//         triago_qp_msgs::msg::QpTarget msg;
//         msg.header.stamp = this->get_clock()->now();
//         msg.header.frame_id = "base_footprint";
//        // [px, py, pz, qx, qy, qz, qw, vx, vy, vz, wx, wy, wz]
//         msg.pose.position.x = pos[0];  
//         msg.pose.position.y = pos[1];
//         msg.pose.position.z = pos[2];

//         msg.pose.orientation.x = quat.x();
//         msg.pose.orientation.y = quat.y();
//         msg.pose.orientation.z = quat.z();
//         msg.pose.orientation.w = quat.w();
        
//         msg.twist.linear.x = vel[0];
//         msg.twist.linear.y = vel[1];
//         msg.twist.linear.z = vel[2];

//         msg.twist.angular.x = omega[0];
//         msg.twist.angular.y = omega[1];
//         msg.twist.angular.z = omega[2];

//         msg.duration = duration;
//         pub->publish(msg);
//     }

//     bool initialized_ = false;
//     bool active_right_ = false; 
//     bool active_left_ = false;
//     Eigen::Vector3d p_start_right_, p_start_left_;
//     Eigen::Vector3d p_goal_right_, p_goal_left_;
//     Eigen::Matrix3d R_start_right_, R_start_left_; 
//     Eigen::Matrix3d R_goal_right_, R_goal_left_;
//     Eigen::Vector3d p_curr_r_, v_curr_r_, p_curr_l_, v_curr_l_;
//     Eigen::Vector3d w_curr_r_, w_curr_l_;
//     Eigen::Quaterniond q_curr_r_,  q_curr_l_;
//     rclcpp::Time start_time_;
//     double traj_duration_r_ = 0.0; // Trajectory duration (in seconds)
//     double traj_duration_l_ = 0.0; // Trajectory duration (in seconds)

//     rclcpp::Publisher<triago_qp_msgs::msg::QpTarget>::SharedPtr pub_right_;
//     rclcpp::Publisher<triago_qp_msgs::msg::QpTarget>::SharedPtr pub_left_;
//     rclcpp::Subscription<triago_qp_msgs::msg::QpState>::SharedPtr sub_ee_;
//     rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr marker_pub_target_;
//     rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr marker_pub_tracked_;
//     rclcpp::TimerBase::SharedPtr timer_;
// };

// int main(int argc, char ** argv) {
//     rclcpp::init(argc, argv);

//     // Instantiate both the QPController and our new integrated Shooter
//     auto controller_node = std::make_shared<triago_qp_controller::QPControllerNode>();
//     auto shooter_node = std::make_shared<TargetShooter>();

//     // The MultiThreadedExecutor allows running both nodes concurrently in the same terminal
//     rclcpp::executors::MultiThreadedExecutor executor;
//     executor.add_node(controller_node);
//     executor.add_node(shooter_node);

//     // Spin indefinitely until CTRL+C is pressed
//     executor.spin();

//     rclcpp::shutdown();
//     return 0;
// }

int main(int argc, char ** argv) {
    rclcpp::init(argc, argv);

    auto node = std::make_shared<triago_qp_controller::QPControllerNode>();

    RCLCPP_INFO(node->get_logger(), "QP Controller started");

    rclcpp::spin(node);

    rclcpp::shutdown();
    return 0;
}