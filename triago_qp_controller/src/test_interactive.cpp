// USAGE: ros2 run triago_qp_controller test_interactive --ros-args -p right_pos:=[0.5,-0.5,1.0] -p right_rpy:=[0.0,1.57,0.0] -p left_pos:=[0.5,0.5,1.0] -p left_rpy:=[0.0,1.57,0.0]


#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>

#include <vector>
#include <chrono>
#include <visualization_msgs/msg/marker.hpp>
#include <Eigen/Geometry>

// Include the actual controller
#include "triago_qp_controller/qp_controller.hpp"

using namespace std::chrono_literals;

class TargetShooter : public rclcpp::Node {
public:
    TargetShooter() : Node("target_shooter_node") {
        // Declare command-line parameters for position and orientation targets
        this->declare_parameter("right_pos", std::vector<double>({}));
        this->declare_parameter("left_pos", std::vector<double>({}));
        this->declare_parameter("right_rpy", std::vector<double>({}));  
        this->declare_parameter("left_rpy", std::vector<double>({}));   

        // Create publishers for the Float64MultiArray topic
        pub_right_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("/qp/target_state/right", 10);
        pub_left_  = this->create_publisher<std_msgs::msg::Float64MultiArray>("/qp/target_state/left", 10);

        // Subscribe to the real feedback to know the robot's initial position
        sub_ee_ = this->create_subscription<std_msgs::msg::Float64MultiArray>(
            "/qp_debug/ee_real", 10, std::bind(&TargetShooter::eeCallback, this, std::placeholders::_1));

        // Marker publishers for RViz
        marker_pub_target_ = this->create_publisher<visualization_msgs::msg::Marker>("/rviz/target_marker", 1);
        marker_pub_tracked_ = this->create_publisher<visualization_msgs::msg::Marker>("/rviz/tracked_marker", 1);

        // 100Hz Timer to continuously publish the interpolated trajectory
        timer_ = this->create_wall_timer(5ms, std::bind(&TargetShooter::timerCallback, this));
    }

private:
    // Helper to publish a marker
    void publishMarker(rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr pub, const std::vector<double>& pos, int id, float r, float g, float b, const std::string& ns) {
        visualization_msgs::msg::Marker marker;
        marker.header.frame_id = "base_link";
        marker.header.stamp = this->now();
        marker.ns = ns;
        marker.id = id;
        marker.type = visualization_msgs::msg::Marker::SPHERE;
        marker.action = visualization_msgs::msg::Marker::ADD;
        marker.pose.position.x = pos[0];
        marker.pose.position.y = pos[1];
        marker.pose.position.z = pos[2];
        marker.pose.orientation.x = 0.0;
        marker.pose.orientation.y = 0.0;
        marker.pose.orientation.z = 0.0;
        marker.pose.orientation.w = 1.0;
        marker.scale.x = 0.05;
        marker.scale.y = 0.05;
        marker.scale.z = 0.05;
        marker.color.a = 1.0;
        marker.color.r = r;
        marker.color.g = g;
        marker.color.b = b;
        pub->publish(marker);
    }

    void eeCallback(const std_msgs::msg::Float64MultiArray::SharedPtr msg) {
        // Message format: [right_pos(3), right_rpy(3), right_vel(3), left_pos(3), left_rpy(3), left_vel(3)] = 18 elements
        if (msg->data.size() >= 18) {            
            if (!initialized_) {
            // if (!initialized_ && msg->data.size() >= 18) {
                // Right EE: position at [0-2], RPY at [3-5]
                p_start_right_ = {msg->data[0], msg->data[1], msg->data[2]};
                rpy_start_right_ = {msg->data[3], msg->data[4], msg->data[5]};
                
                // Left EE: position at [12-14], RPY at [15-17]
                p_start_left_ = {msg->data[12], msg->data[13], msg->data[14]};
                rpy_start_left_ = {msg->data[15], msg->data[16], msg->data[17]};

                std::vector<double> param_right_pos, param_left_pos;
                std::vector<double> param_right_rpy, param_left_rpy;
                this->get_parameter("right_pos", param_right_pos);
                this->get_parameter("left_pos", param_left_pos);
                this->get_parameter("right_rpy", param_right_rpy);
                this->get_parameter("left_rpy", param_left_rpy);

                // If the user passed a target position, use it. Otherwise, stay still
                if (param_right_pos.size() == 3) { 
                    p_goal_right_ = param_right_pos;
                    active_right_ = true;
                }
                else 
                    p_goal_right_ = p_start_right_;

                if (param_left_pos.size() == 3) { 
                    p_goal_left_ = param_left_pos; 
                    active_left_ = true;
                }
                else  
                    p_goal_left_ = p_start_left_;
                
                // Store preferred orientations (RPY) - use defaults if not provided
                if (param_right_rpy.size() == 3) {
                    rpy_right_ = param_right_rpy;
                } else {
                    rpy_right_ = rpy_start_right_;  // Default: zero RPY
                }

                if (param_left_rpy.size() == 3) {
                    rpy_left_ = param_left_rpy;
                } else {
                    rpy_left_ = rpy_start_left_;  // Default: zero RPY
                }
                
                if (!active_right_ && !active_left_) {
                    RCLCPP_INFO(this->get_logger(), "No targets provided. TargetShooter is IDLE. You can use teleop safely.");
                }

                start_time_ = this->now();
                initialized_ = true;
            }
        }
    }

    void computeMinimumJerk(const std::vector<double>& start, const std::vector<double>& goal, 
                            double t, double T,
                            std::vector<double>& p_out, std::vector<double>& v_out) {
        p_out.resize(3); 
        v_out.assign(3, 0.0); // Default velocity set to 0

        if (t <= 0.0) {
            p_out = start;
        } else if (t >= T) {
            p_out = goal;
            
        } else {
            double tau = t / T;
            double tau2 = tau * tau;
            double tau3 = tau2 * tau;
            double tau4 = tau3 * tau;
            double tau5 = tau4 * tau;

            for (int i = 0; i < 3; ++i) {
                // p(t) = p0 + (pf - p0) * (10*t^3 - 15*t^4 + 6*t^5)
                p_out[i] = start[i] + (goal[i] - start[i]) * (10 * tau3 - 15 * tau4 + 6 * tau5);
                // v(t) = (pf - p0)/T * (30*t^2 - 60*t^3 + 30*t^4)
                v_out[i] = (goal[i] - start[i]) / T * (30 * tau2 - 60 * tau3 + 30 * tau4);
            }
        }
    }

// Algoritmo di Siciliano (Equivalent Angle-Axis) per traiettorie di orientamento
    void computeOrientationTrajectory(const std::vector<double>& start_rpy, const std::vector<double>& goal_rpy, 
                                      double t, double T, std::vector<double>& quat_out, std::vector<double>& w_out) {
        quat_out.resize(4);
        w_out.assign(3, 0.0);

        // Helper: Convertiamo gli RPY iniziali/finali in Matrici di Rotazione
        auto rpyToMat = [](const std::vector<double>& rpy) {
            Eigen::AngleAxisd roll(rpy[0], Eigen::Vector3d::UnitX());
            Eigen::AngleAxisd pitch(rpy[1], Eigen::Vector3d::UnitY());
            Eigen::AngleAxisd yaw(rpy[2], Eigen::Vector3d::UnitZ());
            return (yaw * pitch * roll).toRotationMatrix();
        };

        Eigen::Matrix3d R_start = rpyToMat(start_rpy);
        Eigen::Matrix3d R_goal = rpyToMat(goal_rpy);

        if (t <= 0.0) {
            Eigen::Quaterniond q(R_start);
            quat_out = {q.x(), q.y(), q.z(), q.w()};
            return;
        }
        if (t >= T) {
            Eigen::Quaterniond q(R_goal);
            quat_out = {q.x(), q.y(), q.z(), q.w()};
            return;
        }

        // Legge Oraria (Minimum Jerk Polynomial)
        double tau = t / T;
        double tau2 = tau * tau;
        double tau3 = tau2 * tau;
        double tau4 = tau3 * tau;
        double tau5 = tau4 * tau;

        double s = 10 * tau3 - 15 * tau4 + 6 * tau5;
        double s_dot = (30 * tau2 - 60 * tau3 + 30 * tau4) / T;

        // Siciliano Eq. 3.46: Errore asse-angolo
        Eigen::Matrix3d R_err = R_start.transpose() * R_goal;
        Eigen::AngleAxisd aa_err(R_err);
        double theta = aa_err.angle();
        Eigen::Vector3d axis = aa_err.axis();

        // Rotazione interpolata
        Eigen::AngleAxisd aa_interp(s * theta, axis);
        Eigen::Matrix3d R_d = R_start * aa_interp.toRotationMatrix();
        Eigen::Quaterniond q_d(R_d);
        quat_out = {q_d.x(), q_d.y(), q_d.z(), q_d.w()};

        // Siciliano Eq. 3.48: Feedforward Velocità Angolare (ω_d = R_start * axis * s_dot * theta)
        Eigen::Vector3d w_d = R_start * axis * (s_dot * theta);
        w_out = {w_d.x(), w_d.y(), w_d.z()};
    }

    void timerCallback() {
        if (!initialized_) return;

        double t = (this->now() - start_time_).seconds();

        std::vector<double> p_curr_r, v_curr_r, p_curr_l, v_curr_l;
        std::vector<double> q_curr_r, w_curr_r, q_curr_l, w_curr_l;

        if (active_right_) {
            computeMinimumJerk(p_start_right_, p_goal_right_, t, traj_duration_, p_curr_r, v_curr_r);
            computeOrientationTrajectory(rpy_start_right_, rpy_right_, t, traj_duration_, q_curr_r, w_curr_r);
            publishState(pub_right_, p_curr_r, q_curr_r, v_curr_r, w_curr_r);
            publishMarker(marker_pub_target_, p_goal_right_, 0, 0.0f, 1.0f, 0.0f, "target");
            publishMarker(marker_pub_tracked_, p_curr_r, 1, 1.0f, 0.0f, 0.0f, "tracked");
        }

        if (active_left_) {
            computeMinimumJerk(p_start_left_, p_goal_left_, t, traj_duration_, p_curr_l, v_curr_l);
            computeOrientationTrajectory(rpy_start_left_, rpy_left_, t, traj_duration_, q_curr_l, w_curr_l);
            publishState(pub_left_, p_curr_l, q_curr_l, v_curr_l, w_curr_l);
            publishMarker(marker_pub_target_, p_goal_left_, 2, 0.0f, 1.0f, 0.0f, "target");
            publishMarker(marker_pub_tracked_, p_curr_l, 3, 1.0f, 0.0f, 0.0f, "tracked");
        }
    }

    void publishState(rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr pub, 
                      const std::vector<double>& pos, const std::vector<double>& quat,
                      const std::vector<double>& vel, const std::vector<double>& omega) {
        std_msgs::msg::Float64MultiArray msg;
       // [px, py, pz, qx, qy, qz, qw, vx, vy, vz, wx, wy, wz]
        msg.data.insert(msg.data.end(), pos.begin(), pos.end());
        msg.data.insert(msg.data.end(), quat.begin(), quat.end());
        msg.data.insert(msg.data.end(), vel.begin(), vel.end());
        msg.data.insert(msg.data.end(), omega.begin(), omega.end());
        pub->publish(msg);
    }

    bool initialized_ = false;
    bool active_right_ = false; 
    bool active_left_ = false;
    std::vector<double> p_start_right_, p_start_left_;
    std::vector<double> p_goal_right_, p_goal_left_;
    std::vector<double> rpy_start_right_, rpy_start_left_;  // Current RPY (for interpolation start)
    std::vector<double> rpy_right_, rpy_left_;              // Target RPY
    rclcpp::Time start_time_;
    double traj_duration_ = 10.0; // Trajectory duration (in seconds)

    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr pub_right_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr pub_left_;
    rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr sub_ee_;
    rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr marker_pub_target_;
    rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr marker_pub_tracked_;
    rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char ** argv) {
    rclcpp::init(argc, argv);

    // Instantiate both the QPController and our new integrated Shooter
    auto controller_node = std::make_shared<triago_qp_controller::QPControllerNode>();
    auto shooter_node = std::make_shared<TargetShooter>();

    // The MultiThreadedExecutor allows running both nodes concurrently in the same terminal
    rclcpp::executors::MultiThreadedExecutor executor;
    executor.add_node(controller_node);
    executor.add_node(shooter_node);

    // Spin indefinitely until CTRL+C is pressed
    executor.spin();

    rclcpp::shutdown();
    return 0;
}