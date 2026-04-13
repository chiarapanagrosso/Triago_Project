// USAGE: ros2 run triago_qp_controller test_interactive --ros-args -p right:=[0.5,0.2,0.8] -p left:=[0.5,-0.2,0.8]

#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <vector>
#include <chrono>

// Include the actual controller
#include "triago_qp_controller/qp_controller.hpp"

using namespace std::chrono_literals;

class TargetShooter : public rclcpp::Node {
public:
    TargetShooter() : Node("target_shooter_node") {
        // 1. Declare command-line parameters (default: empty vector)
        this->declare_parameter("right", std::vector<double>({}));
        this->declare_parameter("left", std::vector<double>({}));

        // 2. Create publishers for the new Float64MultiArray topic
        pub_right_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("/qp/target_state/right", 10);
        pub_left_  = this->create_publisher<std_msgs::msg::Float64MultiArray>("/qp/target_state/left", 10);

        // 3. Subscribe to the real feedback to know the robot's initial position
        sub_ee_ = this->create_subscription<std_msgs::msg::Float64MultiArray>(
            "/qp_debug/ee_real", 10, std::bind(&TargetShooter::eeCallback, this, std::placeholders::_1));

        // 4. 100Hz Timer to continuously publish the interpolated trajectory
        timer_ = this->create_wall_timer(5ms, std::bind(&TargetShooter::timerCallback, this));
    }

private:
    void eeCallback(const std_msgs::msg::Float64MultiArray::SharedPtr msg) {
        // Wait to receive the current pose to set the starting point
        if (!initialized_ && msg->data.size() >= 9) {
            // Indices based on the qp_controller (Right 0..2, Left 6..8)
            p_start_right_ = {msg->data[0], msg->data[1], msg->data[2]};
            p_start_left_  = {msg->data[6], msg->data[7], msg->data[8]};
            
            std::vector<double> param_right, param_left;
            this->get_parameter("right", param_right);
            this->get_parameter("left", param_left);

            // If the user passed a target, use it. Otherwise, stay still
            if (param_right.size() == 3) { 
                p_goal_right_ = param_right;
                active_right_ = true;
            }
            else 
                p_goal_right_ = p_start_right_;

            if (param_left.size() == 3) { 
                p_goal_left_ = param_left; 
                active_left_ = true;
            }
            else  
                p_goal_left_ = p_start_left_;
            
            if (!active_right_ && !active_left_) {
                RCLCPP_INFO(this->get_logger(), "No targets provided. TargetShooter is IDLE. You can use teleop safely.");
            }

            start_time_ = this->now();
            initialized_ = true;
            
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

    void timerCallback() {
        if (!initialized_) return; // Wait for the first callback from /qp_debug/ee_real

        double t = (this->now() - start_time_).seconds();
        
        std::vector<double> p_curr_r, v_curr_r, p_curr_l, v_curr_l;
        
        // Calculate the planned kinematics for time t
        if (active_right_) {
            computeMinimumJerk(p_start_right_, p_goal_right_, t, traj_duration_, p_curr_r, v_curr_r);
            publishState(pub_right_, p_curr_r, v_curr_r);
        }

        if (active_left_) {
            computeMinimumJerk(p_start_left_, p_goal_left_, t, traj_duration_, p_curr_l, v_curr_l);
            publishState(pub_left_, p_curr_l, v_curr_l);
        }
    }

    void publishState(rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr pub, 
                      const std::vector<double>& pos, const std::vector<double>& vel) {
        std_msgs::msg::Float64MultiArray msg;
        // Insert x,y,z first, then vx,vy,vz
        msg.data.insert(msg.data.end(), pos.begin(), pos.end());
        msg.data.insert(msg.data.end(), vel.begin(), vel.end());
        pub->publish(msg);
    }

    bool initialized_ = false;
    bool active_right_ = false; 
    bool active_left_ = false;
    std::vector<double> p_start_right_, p_start_left_;
    std::vector<double> p_goal_right_, p_goal_left_;
    rclcpp::Time start_time_;
    double traj_duration_ = 10.0; // Trajectory duration (in seconds)

    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr pub_right_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr pub_left_;
    rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr sub_ee_;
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