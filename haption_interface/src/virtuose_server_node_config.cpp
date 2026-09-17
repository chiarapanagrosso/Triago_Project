//////////////////////////////////////////////////////////////////////////////////
////////////////////////////// VIRTUOSE SERVER (CONFIG-BASED) ///////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////
// Enhanced version with configuration file support and Triago base frame alignment

// Libraries
#include <iostream>
#include <chrono>
#include <array>
#include <algorithm>
#include <cmath>
#include <mutex>
#include <vector>
#include <unordered_map>
#include <string>
#include <stdexcept>
#include <utility>
#include "VirtuoseAPI.h"

// ROS 2 Libraries
#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <geometry_msgs/msg/wrench.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/int8_multi_array.hpp>

using namespace std;
using namespace std::chrono_literals;


class VirtuoseServerNodeConfig : public rclcpp::Node {
public:
    VirtuoseServerNodeConfig() : Node("virtuose_server_node_config") {
        
        RCLCPP_INFO(this->get_logger(), "Initializing Virtuose Server Node (Config-Based)...");

        // ====================================> Load Configuration
        LoadConfiguration();

        // ====================================> Setup Virtuose
        int setup_result = SetupVirtuose();
        if (setup_result == -1){ // Break the code if setup failed
            RCLCPP_FATAL(this->get_logger(), "Virtuose setup failed. Shutting down node.");
            rclcpp::shutdown();
            return;
        }

        // ===============================> ROS 2 Publishers & Subscribers
        if (debug_mode_) RCLCPP_INFO(this->get_logger(), "Setting up ROS 2 topics...");
        
        pose_pub_ = this->create_publisher<geometry_msgs::msg::Pose>(
            "/virtuose/pose", sub_queue_depth_
        );

        velocity_pub_ = this->create_publisher<geometry_msgs::msg::Twist>(
            "/virtuose/velocity", sub_queue_depth_
        );

        // Publish an array of integers representing button states
        button_pub_ = this->create_publisher<std_msgs::msg::Int8MultiArray>("virtuose/buttons", 10);
        deadman_pub_ = this->create_publisher<std_msgs::msg::Bool>("virtuose/deadman", 10);
        // button_pub_ = this->create_publisher<std_msgs::msg::Bool>(
        //     "virtuose/button", sub_queue_depth_
        // );


        
        // The bridge accepts one final wrench and forwards it to the hardware.
        force_sub_ = this->create_subscription<geometry_msgs::msg::Wrench>(
            "virtuose/force_cmd", sub_queue_depth_,
            std::bind(&VirtuoseServerNodeConfig::ForceCallback, this, std::placeholders::_1)
        );

        // ====================================> Main Loop Timer
        auto timer_period = std::chrono::microseconds(1000000 / frequency_hz_);
        timer_ = this->create_wall_timer(
            timer_period, std::bind(&VirtuoseServerNodeConfig::TimerCallback, this)
        );

        if (debug_mode_) RCLCPP_INFO(this->get_logger(), 
            "Initialization complete. Entering %dHz control loop.", frequency_hz_);
    }

    ~VirtuoseServerNodeConfig() {
        // Terminate the communication with Virtuose
        if (debug_mode_) RCLCPP_INFO(this->get_logger(), "Shutting down, closing device connection...");
        if (VC != NULL) {
            virtSetPowerOn(VC, 0); // Disable force-feedback
            virtClose(VC); // Close connection
            cout << "Virtuose connection closed cleanly." << "\n";
        }
    }

private:
    // ===============================> CONFIGURATION PARAMETERS
    string ip_address_;
    int frequency_hz_;
    string command_str_;
    int command_type_;
    int indexing_mode_;
    float force_factor_;
    float speed_factor_;
    float max_force_n_;
    float max_torque_nm_;
    double force_command_timeout_s_;
    bool enable_torque_;
    
    // Frame parameters (7D: [x, y, z, qx, qy, qz, qw])
    std::vector<float> base_frame_;
    std::vector<float> observation_frame_;
    std::vector<float> observation_frame_speed_;
    
    bool motors_enabled_;
    int startup_delay_seconds_;
    bool debug_mode_;
    bool publish_diagnostics_;
    bool publish_hardware_status_;
    int sub_queue_depth_;
    int pub_queue_depth_;

    // ===============================> DEBUG FLAG
    VirtContext VC = NULL;
    
    // ===============================> Command Interface Variables
    std::array<float, 6> current_force_{};
    std::chrono::steady_clock::time_point force_command_stamp_{};
    bool force_command_received_{false};
    std::mutex force_mutex_;

    // ROS 2 Objects
    rclcpp::Publisher<geometry_msgs::msg::Pose>::SharedPtr pose_pub_;
    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr velocity_pub_;
    rclcpp::Subscription<geometry_msgs::msg::Wrench>::SharedPtr force_sub_;
    rclcpp::Publisher<std_msgs::msg::Int8MultiArray>::SharedPtr button_pub_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr deadman_pub_;
    rclcpp::TimerBase::SharedPtr timer_;

    // ===============================> Load Configuration from YAML (CURRNTLY THEY ARE JUST DECLARED AND USED AS DEFAULT)
    void LoadConfiguration() {
        RCLCPP_INFO(this->get_logger(), "Loading Virtuose configuration...");

        // Connection Parameters
        ip_address_ = this->declare_parameter<string>(
            "virtuose.ip_address", "127.0.0.1#53211"
        );
        frequency_hz_ = this->declare_parameter<int>(
            "virtuose.frequency_hz", 150
        );
        if (frequency_hz_ <= 0 || frequency_hz_ > 1000) {
            throw std::invalid_argument(
                "virtuose.frequency_hz must be in the Desktop-supported range [1, 1000].");
        }
        
        // Control Mode
        // command_type_ = this->declare_parameter<int>(
        //     "virtuose.command_type", 3  // COMMAND_TYPE_IMPEDANCE
        // );

        command_str_ = this->declare_parameter<std::string>("virtuose.command_type", "COMMAND_TYPE_IMPEDANCE");
 
        const std::unordered_map<std::string, int> command_type_map = {
        {"COMMAND_TYPE_IMPEDANCE", COMMAND_TYPE_IMPEDANCE},
        {"COMMAND_TYPE_VIRTMECH", COMMAND_TYPE_VIRTMECH},
        {"COMMAND_TYPE_ARTICULAR", COMMAND_TYPE_ARTICULAR},
        {"COMMAND_TYPE_ARTICULAR_IMPEDANCE", COMMAND_TYPE_ARTICULAR_IMPEDANCE}
        };

        
        auto it = command_type_map.find(command_str_);
        
        if (it != command_type_map.end()) {
            command_type_ = it->second;
            RCLCPP_INFO(this->get_logger(), "Successfully mapped command type: %s", command_str_.c_str());
        } else {
            // Fallback safety mechanism if an invalid string is passed in the YAML
            RCLCPP_ERROR(this->get_logger(), 
                        "Invalid command type '%s' in config. Falling back to COMMAND_TYPE_IMPEDANCE.", 
                        command_str_.c_str());
            command_type_ = COMMAND_TYPE_IMPEDANCE;
        }

        // Indexing Mode
        indexing_mode_ = this->declare_parameter<int>(
            "virtuose.indexing_mode", 2  // INDEXING_NONE
        );
        
        // Scaling Factors
        force_factor_ = this->declare_parameter<float>(
            "virtuose.force_factor", 1.0
        );
        speed_factor_ = this->declare_parameter<float>(
            "virtuose.speed_factor", 1.0
        );
        max_force_n_ = this->declare_parameter<float>(
            "virtuose.max_force_n", 10.0
        );
        max_torque_nm_ = this->declare_parameter<float>(
            "virtuose.max_torque_nm", 0.8
        );
        force_command_timeout_s_ = this->declare_parameter<double>(
            "virtuose.force_command_timeout_s", 0.025
        );
        enable_torque_ = this->declare_parameter<bool>(
            "virtuose.enable_torque", true
        );
        if (!std::isfinite(force_factor_) || force_factor_ <= 0.0f ||
            force_factor_ > 1.0f || !std::isfinite(speed_factor_) ||
            speed_factor_ <= 0.0f || !std::isfinite(max_force_n_) ||
            !std::isfinite(max_torque_nm_) ||
            !std::isfinite(force_command_timeout_s_) ||
            max_force_n_ <= 0.0f || max_torque_nm_ <= 0.0f ||
            force_command_timeout_s_ <= 0.0) {
            throw std::invalid_argument(
                "Virtuose scales/limits/timeout must be finite and positive; "
                "force_factor must not exceed 1.0 so it cannot amplify a "
                "command after the hardware-limit clamp.");
        }
        
        // Frame Configuration - Base Frame
        auto base_pos = this->declare_parameter<std::vector<double>>(
            "virtuose.base_frame.position", {0.0, 0.0, 0.0}
        );
        auto base_quat = this->declare_parameter<std::vector<double>>(
            "virtuose.base_frame.quaternion", {0.0, 0.0, 0.0, 1.0}
        );
        base_frame_.resize(7);
        for (int i = 0; i < 3; ++i) base_frame_[i] = base_pos[i];
        for (int i = 0; i < 4; ++i) base_frame_[i+3] = base_quat[i];
        
        // Frame Configuration - Observation Frame 
        auto obs_pos = this->declare_parameter<std::vector<double>>(
            "virtuose.observation_frame.position", {0.0, 0.0, 0.0}
        );
        auto obs_quat = this->declare_parameter<std::vector<double>>(
            "virtuose.observation_frame.quaternion", {0.0, 0.0, 0.0, 1.0} 
        );
        observation_frame_.resize(7);
        for (int i = 0; i < 3; ++i) observation_frame_[i] = obs_pos[i];
        for (int i = 0; i < 4; ++i) observation_frame_[i+3] = obs_quat[i];
        
        // Frame Configuration - Observation Frame Speed
        auto obs_speed_pos = this->declare_parameter<std::vector<double>>(
            "virtuose.observation_frame_speed.position", {0.0, 0.0, 0.0}
        );
        auto obs_speed_quat = this->declare_parameter<std::vector<double>>(
            "virtuose.observation_frame_speed.quaternion", {0.0, 0.0, 0.0, 1.0}
        );
        observation_frame_speed_.resize(7);
        for (int i = 0; i < 3; ++i) observation_frame_speed_[i] = obs_speed_pos[i];
        for (int i = 0; i < 4; ++i) observation_frame_speed_[i+3] = obs_speed_quat[i];
        
        // Startup Configuration
        motors_enabled_ = this->declare_parameter<bool>(
            "virtuose.motors_enabled", true
        );
        startup_delay_seconds_ = this->declare_parameter<int>(
            "virtuose.startup_delay_seconds", 3
        );
        
        // Debug Configuration
        debug_mode_ = this->declare_parameter<bool>(
            "virtuose.debug_mode", false
        );
        publish_diagnostics_ = this->declare_parameter<bool>(
            "virtuose.publish_diagnostics", false
        );
        publish_hardware_status_ = this->declare_parameter<bool>(
            "virtuose.publish_hardware_status", false
        );
        
        // ROS 2 QoS
        sub_queue_depth_ = this->declare_parameter<int>(
            "virtuose.subscription_queue_depth", 10
        );
        pub_queue_depth_ = this->declare_parameter<int>(
            "virtuose.publisher_queue_depth", 10
        );
        
        // Log loaded configuration
        if (debug_mode_) {
            RCLCPP_INFO(this->get_logger(), "\n[CONFIGURATION LOADED]");
            RCLCPP_INFO(this->get_logger(), "  IP Address: %s", ip_address_.c_str());
            RCLCPP_INFO(this->get_logger(), "  Frequency: %d Hz", frequency_hz_);
            RCLCPP_INFO(this->get_logger(), "  Command Type: %s", command_str_.c_str());
            RCLCPP_INFO(this->get_logger(), "  Indexing Mode: %d", indexing_mode_);
            RCLCPP_INFO(this->get_logger(), "  Force Factor: %.2f", force_factor_);
            RCLCPP_INFO(this->get_logger(), "  Speed Factor: %.2f", speed_factor_);
            
            RCLCPP_INFO(this->get_logger(), 
                "  Base Frame: [%.2f, %.2f, %.2f, %.2f, %.2f, %.2f, %.2f]",
                base_frame_[0], base_frame_[1], base_frame_[2],
                base_frame_[3], base_frame_[4], base_frame_[5], base_frame_[6]
            );
            
            RCLCPP_INFO(this->get_logger(), 
                "  Observation Frame (Triago base): [%.2f, %.2f, %.2f, %.2f, %.2f, %.2f, %.2f]",
                observation_frame_[0], observation_frame_[1], observation_frame_[2],
                observation_frame_[3], observation_frame_[4], observation_frame_[5], observation_frame_[6]
            );
            
            RCLCPP_INFO(this->get_logger(), 
                "  Motors Enabled: %s", motors_enabled_ ? "true" : "false"
            );
        }
    }

    // ===============================> Setup Device
    int SetupVirtuose(){
        // Open Connection    
        VC = virtOpen(ip_address_.c_str());

        // Check if connection was successful
        cout << "Connecting to Virtuose at " << ip_address_ << "..." << "\n";
        if (VC == NULL){
            fprintf(stderr, "Error in virtOpen: %s\n", virtGetErrorMessage(virtGetErrorCode(NULL)));
            return -1;
        }
        cout << "Connection to Virtuose established successfully!" << "\n";
        cout << "Time step: " << 1.0f / frequency_hz_ << "s" << "\n";

        // Configure Device from loaded parameters
        virtSetIndexingMode(VC, (VirtIndexingType)indexing_mode_);
        virtSetForceFactor(VC, force_factor_);
        virtSetSpeedFactor(VC, speed_factor_);
        virtSetTimeStep(VC, 1.0f / frequency_hz_);
        
        // Set frames
        float base_frame_arr[7];
        float obs_frame_arr[7];
        float obs_speed_arr[7];
        
        std::copy(base_frame_.begin(), base_frame_.end(), base_frame_arr);
        std::copy(observation_frame_.begin(), observation_frame_.end(), obs_frame_arr);
        std::copy(observation_frame_speed_.begin(), observation_frame_speed_.end(), obs_speed_arr);
        
        virtSetBaseFrame(VC, base_frame_arr);
        virtSetObservationFrame(VC, obs_frame_arr);
        virtSetObservationFrameSpeed(VC, obs_speed_arr);
        
        // Set command type
        //virtSetCommandType(VC, (VirtCommandType)command_type_);
        if (virtSetCommandType(VC, (VirtCommandType)command_type_) != 0) {
        RCLCPP_ERROR(this->get_logger(), "Failed to set command type on the Virtuose device.");
        // Handle initialization failure (e.g., shutdown node)
        }

        
        // Set power state
        if (motors_enabled_) {
            virtSetPowerOn(VC, 1);
        }

        // Set initial force as zero  
        float null_6[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};  
        virtSetForce(VC, null_6);

        cout << "Waiting " << startup_delay_seconds_ << " seconds for physical motor relays to engage..." << "\n";
        std::this_thread::sleep_for(std::chrono::seconds(startup_delay_seconds_));
        cout << "Motors engaged. Ready!" << "\n";

        if (debug_mode_) {
            RCLCPP_INFO(this->get_logger(), 
                "[DEVICE SETUP COMPLETE] Observation frame set to Triago base_footprint (180° Z rotation)");
        }

        return 0;
    }

    // ===============================> State Interface
    int VirtuoseStateInterface(
        float *pose, float *velocity, int *btn1, int *btn2, int *deadman_state){
        // Get Virtuose Pose (in observation frame - already rotated to Triago base)
        virtGetPosition(VC, pose);
        // Get Virtuose Velocity (in observation frame speed)
        // virtGetPhysicalSpeed(VC, velocity);
        virtGetSpeed(VC, velocity);
        // Get Button State: 1 is right button, 2 is left button
        virtGetButton(VC, 1, btn1);
        virtGetButton(VC, 2, btn2);
        virtGetDeadMan(VC, deadman_state);
        
        return 0;
    }

    // ===============================> Command Interface
    int VirtuoseCommandInterface(float *force){
        // Send Force Command to Virtuose
        int result = virtSetForce(VC, force);
        
        if (debug_mode_) {
            // If there's an error, print the exact Haption error message
            if (result == -1) {
                int err_code = virtGetErrorCode(VC);
                RCLCPP_ERROR_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                    "Virtuose API Error: %s", virtGetErrorMessage(err_code));
            }
        }
        return result;
    }

    static void LimitCommand(
        std::array<float, 6> & command, std::size_t offset, float maximum) {
        const float magnitude = std::sqrt(
            command[offset] * command[offset] +
            command[offset + 1] * command[offset + 1] +
            command[offset + 2] * command[offset + 2]);
        if (std::isfinite(magnitude) && magnitude > maximum) {
            const float scale = maximum / magnitude;
            for (std::size_t axis = offset; axis < offset + 3; ++axis) {
                command[axis] *= scale;
            }
        }
    }

    void ForceCallback(const geometry_msgs::msg::Wrench::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(force_mutex_);
        current_force_[0] = msg->force.x;
        current_force_[1] = msg->force.y;
        current_force_[2] = msg->force.z;
        current_force_[3] = msg->torque.x;
        current_force_[4] = msg->torque.y;
        current_force_[5] = msg->torque.z;
        const bool finite = std::all_of(
            current_force_.begin(), current_force_.end(),
            [](float value) { return std::isfinite(value); });
        if (!finite) {
            current_force_ = {};
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                "Rejected non-finite Virtuose force command.");
        }
        force_command_stamp_ = std::chrono::steady_clock::now();
        force_command_received_ = true;

        if (debug_mode_) {
            // Throttled to prevent flooding the terminal if GUI sends at high frequency
            RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                "[DEBUG FORCE IN] x:%.2f y:%.2f z:%.2f", current_force_[0], current_force_[1], current_force_[2]);
        }
    }

    // Main Control Loop Executed at VIRTUOSE_FREQUENCY
    void TimerCallback() {
        // ===============> State Interface Variables
        float pose[7];
        float velocity[6];
        // int button_state = 0;
        int btn1 = 0, btn2 = 0, deadman_state = 0;
        
        // State Interface (pose/velocity already in Triago frame from observation_frame setting)
        // VirtuoseStateInterface(pose, velocity, &button_state);
        VirtuoseStateInterface(pose, velocity, &btn1, &btn2, &deadman_state);
        std::array<float, 6> command_force;
        {
            std::lock_guard<std::mutex> lock(force_mutex_);
            const auto steady_now = std::chrono::steady_clock::now();
            const bool command_fresh = force_command_received_ &&
                std::chrono::duration<double>(
                    steady_now - force_command_stamp_).count() <=
                    force_command_timeout_s_;
            command_force = command_fresh ? current_force_ : std::array<float, 6>{};
        }
        LimitCommand(command_force, 0, max_force_n_);
        if (enable_torque_) {
            LimitCommand(command_force, 3, max_torque_nm_);
        } else {
            command_force[3] = 0.0f;
            command_force[4] = 0.0f;
            command_force[5] = 0.0f;
        }
        // Hardware diagnostics
        if (debug_mode_) {
            int power_state = 0;
            virtGetPowerOn(VC, &power_state);
            
            unsigned int failure_state = 0;
            virtGetFailure(VC, &failure_state);

            RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 2000, 
                "[DEBUG HARDWARE] Motor Power: %d | Failure: %d",
                power_state, failure_state);
        }

        // =================> Publish Virtuose State Interface
        geometry_msgs::msg::Pose pose_msg;
        pose_msg.position.x = pose[0];
        pose_msg.position.y = pose[1];
        pose_msg.position.z = pose[2];
        pose_msg.orientation.x = pose[3];
        pose_msg.orientation.y = pose[4];
        pose_msg.orientation.z = pose[5];
        pose_msg.orientation.w = pose[6];
        pose_pub_->publish(pose_msg);

        geometry_msgs::msg::Twist vel_msg;
        vel_msg.linear.x = velocity[0];
        vel_msg.linear.y = velocity[1];
        vel_msg.linear.z = velocity[2];
        vel_msg.angular.x = velocity[3];
        vel_msg.angular.y = velocity[4];
        vel_msg.angular.z = velocity[5];
        velocity_pub_->publish(vel_msg);

        // =================> Publish Button State
        // std_msgs::msg::Bool btn_msg;
        // btn_msg.data = (button_state != 0);
        // button_pub_->publish(btn_msg);

        std_msgs::msg::Int8MultiArray btn_array_msg;
        btn_array_msg.data.push_back(btn1);
        btn_array_msg.data.push_back(btn2);
        button_pub_->publish(btn_array_msg);

        std_msgs::msg::Bool deadman_msg;
        deadman_msg.data = deadman_state != 0;
        deadman_pub_->publish(deadman_msg);

        // =================> Command Interface
        VirtuoseCommandInterface(command_force.data());
    }
};

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<VirtuoseServerNodeConfig>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
