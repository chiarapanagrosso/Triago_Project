// Libraries
#include <iostream>
#include <chrono>
#include <array>
#include <cmath>
#include "VirtuoseAPI.h"

// ROS 2 Libraries
#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <geometry_msgs/msg/wrench.hpp>

using namespace std;
using namespace std::chrono_literals;

#define VIRTUOSE_IPADDRESS         ("127.0.0.1#53210")
#define VIRTUOSE_FREQUENCY         (150) // Hz

class VirtuoseServerNode : public rclcpp::Node {
public:
    VirtuoseServerNode() : Node("virtuose_server_node") {
        RCLCPP_INFO(this->get_logger(), "Initializing Proper VIRTMECH Server with Diagnostics...");

        int setup_result = SetupVirtuose();
        if (setup_result == -1){ 
            RCLCPP_FATAL(this->get_logger(), "Virtuose setup failed.");
            rclcpp::shutdown();
            return;
        }

        // ROS 2 Publishers (Plotting Properties)
        pose_pub_ = this->create_publisher<geometry_msgs::msg::Pose>("virtuose/pose", 10);
        velocity_pub_ = this->create_publisher<geometry_msgs::msg::Twist>("virtuose/velocity", 10);
        
        // ROS 2 Subscriber
        pose_sub_ = this->create_subscription<geometry_msgs::msg::Pose>(
            "virtuose/pose_cmd", 10, std::bind(&VirtuoseServerNode::TargetPoseCallback, this, std::placeholders::_1)
        );

        auto timer_period = std::chrono::microseconds(1000000 / VIRTUOSE_FREQUENCY);
        timer_ = this->create_wall_timer(
            timer_period, std::bind(&VirtuoseServerNode::TimerCallback, this)
        );
    }

    ~VirtuoseServerNode() {
        if (VC != NULL) {
            virtSetPowerOn(VC, 0); 
            virtClose(VC); 
        }
    }

private:
    VirtContext VC = NULL;
    bool debug_mode_ = true; 
    bool movement_suspended_ = false;

    // Safety and State Variables
    float target_pose[7] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    float current_pose[7] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    float current_cmd_pose[7] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    float current_cmd_speed[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    
    float max_speed_mps = 0.05f; 
    float force_cutoff_limit = 20.0f; 
    float torque_cutoff_limit = 1.5f; // Set your maximum allowed N.m before emergency stop
    float torque_limit = 1.0f; // Typical safe value for desktop devices; adjust for your model
    float force_limit = 15.0f; // Typical safe value for desktop devices; adjust for your model
    
    // try to use virtSaturateTorque(VC, torque_limit) if you want to apply a soft limit instead of an emergency stop

    rclcpp::Publisher<geometry_msgs::msg::Pose>::SharedPtr pose_pub_;
    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr velocity_pub_;
    rclcpp::Subscription<geometry_msgs::msg::Pose>::SharedPtr pose_sub_;
    rclcpp::TimerBase::SharedPtr timer_;

    // Configures the Virtuose hardware connection, sets the native unrotated reference frames, and initializes the VIRTMECH control mode.
    int SetupVirtuose(){
        VC = virtOpen(VIRTUOSE_IPADDRESS);
        if (VC == NULL) return -1;
        
        // RESTORING NATIVE HAPTION FRAME
        // Both Base and Observation frames are set to Identity.
        // Format: {X, Y, Z, qX, qY, qZ, qW}
        float identity[7] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f};

        virtSetIndexingMode(VC, INDEXING_NONE); 
        virtSetForceFactor(VC, 1.0f);
        virtSetSpeedFactor(VC, 1.0f);
        virtSetTimeStep(VC, 1.0f / VIRTUOSE_FREQUENCY);
        
        // Apply the unrotated frames
        virtSetBaseFrame(VC, identity); 
        virtSetObservationFrame(VC, identity); 

        virtSaturateTorque(VC, force_limit, torque_limit);
        virtSetCommandType(VC, COMMAND_TYPE_VIRTMECH); 
        virtSetPowerOn(VC, 1);

        cout << "Waiting 3 seconds for physical motor relays to engage..." << "\n";
        std::this_thread::sleep_for(std::chrono::seconds(3));
        
        // Attach the Virtual Object (Required for VIRTMECH)
        float mass = 0.015f;
        float inertia[9] = {0.0003f, 0.0f, 0.0f, 
                            0.0f, 0.0003f, 0.0f, 
                            0.0f, 0.0f, 0.0003f}; 

        virtGetPosition(VC, current_pose);
        virtAttachVO(VC, mass, inertia);
                             
        for(int i=0; i<7; i++){
            target_pose[i] = current_pose[i];
            current_cmd_pose[i] = current_pose[i]; 
        } 

        return 0;
    }

    void TargetPoseCallback(const geometry_msgs::msg::Pose::SharedPtr msg) {
        if (movement_suspended_) return; 
        target_pose[0] = msg->position.x;
        target_pose[1] = msg->position.y;
        target_pose[2] = msg->position.z;
        target_pose[3] = msg->orientation.x;
        target_pose[4] = msg->orientation.y;
        target_pose[5] = msg->orientation.z;
        target_pose[6] = msg->orientation.w;
    }

    void TimerCallback() {
        // 1. HARDWARE READ
        virtGetPosition(VC, current_pose);
        float velocity[6]; virtGetPhysicalSpeed(VC, velocity);
        float measured_force[6]; virtGetForce(VC, measured_force);

        int deadman_state = 0; virtGetDeadMan(VC, &deadman_state);
        int power_state = 0;   virtGetPowerOn(VC, &power_state);
        unsigned int failure_state = 0; virtGetFailure(VC, &failure_state);

        // Power drop hardware fix
        if (deadman_state == 1 && power_state == 0) {
            virtSetPowerOn(VC, 1);
        }

        // 2. SAFETY CHECK
        float torque_mag = sqrt(pow(measured_force[3], 2) + pow(measured_force[4], 2) + pow(measured_force[5], 2));    
        float force_mag = sqrt(pow(measured_force[0], 2) + pow(measured_force[1], 2) + pow(measured_force[2], 2));
        if ((force_mag > force_cutoff_limit || torque_mag > torque_cutoff_limit) && !movement_suspended_) {
            movement_suspended_ = true;
            RCLCPP_ERROR(this->get_logger(), "SAFETY FAULT: Limit exceeded. Force: %.2f N, Torque: %.2f N.m", force_mag, torque_mag);
            for(int i=0; i<7; i++) {
                target_pose[i] = current_pose[i]; 
                current_cmd_pose[i] = current_pose[i];
            }
        }

        // 3. INTERPOLATION (Trajectory Generation)
        float step_limit = max_speed_mps * (1.0f / VIRTUOSE_FREQUENCY);
        
        // Reset speed to zero for holding static poses
        for (int i=0; i<6; i++) current_cmd_speed[i] = 0.0f;

        for (int i = 0; i < 3; i++) { 
            float diff = target_pose[i] - current_cmd_pose[i];
            if (abs(diff) > step_limit) {
                current_cmd_pose[i] += std::copysign(1.0f, diff) * step_limit;
                current_cmd_speed[i] = std::copysign(1.0f, diff) * max_speed_mps;
            } else {
                current_cmd_pose[i] = target_pose[i];
            }
        }
        for (int i = 3; i < 7; i++) current_cmd_pose[i] = target_pose[i]; 

        // 4. VIRTMECH COMMAND EXECUTION
        int cmd_pos_result = 0;
        int cmd_spd_result = 0;
        if (!movement_suspended_) {
            cmd_pos_result = virtSetPosition(VC, current_cmd_pose);
            cmd_spd_result = virtSetSpeed(VC, current_cmd_speed); 
        }

        // 5. DETAILED DIAGNOSTICS (1 Hz)
        if (debug_mode_) {
            RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000, 
                "\n--- VIRTMECH DIAGNOSTICS ---\n"
                "Hardware: Power=%d | DeadMan=%d | Error=%u\n"
                "Safety:   Suspended=%s | Force=%.2f N | Torque=%.2f N.m\n"
                "Command:  Pos_Ret=%d | Spd_Ret=%d\n"
                "Tracking: Actual X=%.3f | Target X=%.3f | Cmd X=%.3f | Cmd Vx=%.3f",
                power_state, deadman_state, failure_state,
                movement_suspended_ ? "TRUE" : "FALSE", 
                force_mag, torque_mag, // Added torque_mag here
                cmd_pos_result, cmd_spd_result,
                current_pose[0], target_pose[0], current_cmd_pose[0], current_cmd_speed[0]);
        }

        // 6. ROS PUBLISHING (Plotting Properties)
        geometry_msgs::msg::Pose pose_msg;
        pose_msg.position.x = current_pose[0];
        pose_msg.position.y = current_pose[1];
        pose_msg.position.z = current_pose[2];
        pose_msg.orientation.x = current_pose[3];
        pose_msg.orientation.y = current_pose[4];
        pose_msg.orientation.z = current_pose[5];
        pose_msg.orientation.w = current_pose[6];
        pose_pub_->publish(pose_msg);

        geometry_msgs::msg::Twist vel_msg;
        vel_msg.linear.x = velocity[0];
        vel_msg.linear.y = velocity[1];
        vel_msg.linear.z = velocity[2];
        vel_msg.angular.x = velocity[3];
        vel_msg.angular.y = velocity[4];
        vel_msg.angular.z = velocity[5];
        velocity_pub_->publish(vel_msg);
    }
};

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<VirtuoseServerNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}