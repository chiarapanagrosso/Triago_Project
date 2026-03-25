// USAGE: ros2 run triago_qp_controller test_interactive --ros-args -p right:=[0.5,0.2,0.8] -p left:=[0.5,-0.2,0.8]

#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <vector>
#include <chrono>
#include <thread>

// Includiamo il controller vero
#include "triago_qp_controller/qp_controller.hpp"

using namespace std::chrono_literals;

class TargetShooter : public rclcpp::Node {
public:
    TargetShooter() : Node("target_shooter_node") {
        // 1. Dichiariamo i parametri (default: vettore vuoto)
        this->declare_parameter("right", std::vector<double>({}));
        this->declare_parameter("left", std::vector<double>({}));

        // 2. Creiamo i publisher
        pub_right_ = this->create_publisher<geometry_msgs::msg::PoseStamped>("/target_pose/right", 10);
        pub_left_  = this->create_publisher<geometry_msgs::msg::PoseStamped>("/target_pose/left", 10);

        // 3. Timer one-shot: aspetta 2 secondi (per far avviare il controller) e poi spara i comandi
        timer_ = this->create_wall_timer(2s, std::bind(&TargetShooter::shoot, this));
    }

private:
    void shoot() {
        // Fermiamo il timer, deve scattare una volta sola
        timer_->cancel();

        // Leggiamo i parametri passati da riga di comando
        std::vector<double> right_target;
        std::vector<double> left_target;
        
        this->get_parameter("right", right_target);
        this->get_parameter("left", left_target);

        
        // --- Logica Braccio Sinistro ---
        if (left_target.size() == 3) {
            publishTarget(pub_left_, left_target, "LEFT");
        } else {
            RCLCPP_INFO(this->get_logger(), "No Target set for Left Arm (maintains current position).");
        }

        // --- Logica Braccio Destro ---
        if (right_target.size() == 3) {
            publishTarget(pub_right_, right_target, "RIGHT");
        } else {
            RCLCPP_INFO(this->get_logger(), "No Target set for Right Arm (maintains current position).");
        }


    }

    void publishTarget(rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pub, 
                       const std::vector<double>& coords, const std::string& label) {
        
        geometry_msgs::msg::PoseStamped msg;
        msg.header.stamp = this->now();
        msg.header.frame_id = "base_footprint"; 
        
        msg.pose.position.x = coords[0];
        msg.pose.position.y = coords[1];
        msg.pose.position.z = coords[2];
        msg.pose.orientation.w = 1.0; // Identità

        pub->publish(msg);
        RCLCPP_INFO(this->get_logger(), ">>> %s TARGET INVIATO: [%.2f, %.2f, %.2f]", label.c_str(), coords[0], coords[1], coords[2]);
    }

    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pub_right_;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pub_left_;
    rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char ** argv) {
    rclcpp::init(argc, argv);

    auto controller_node = std::make_shared<triago_qp_controller::QPControllerNode>();
    auto shooter_node = std::make_shared<TargetShooter>();

    rclcpp::executors::MultiThreadedExecutor executor;
    executor.add_node(controller_node);
    executor.add_node(shooter_node);

    // Gira all'infinito finché non premi CTRL+C
    executor.spin();

    rclcpp::shutdown();
    return 0;
}