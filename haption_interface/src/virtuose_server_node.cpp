//////////////////////////////////////////////////////////////////////////////////
////////////////////////////// VIRTUOSE SERVER ///////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////
// Configuration-file-driven Virtuose server: Triago base frame alignment, a
// watchdog on the incoming force command, command slew-limiting, and
// same-tick device damping applied before the hardware force clamp. This is
// the only virtuose_server_node -- the older bare/no-safety variant (no
// watchdog, no slew limit, no damping) has been removed.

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


class VirtuoseServerNode : public rclcpp::Node {
public:
    VirtuoseServerNode() : Node("virtuose_server_node") {
        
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
            std::bind(&VirtuoseServerNode::ForceCallback, this, std::placeholders::_1)
        );

        // Transient haptic cues (ownership vibration, ready/lost taps) come on
        // their own channel and are added AFTER the slew limit below: the slew
        // limit exists to stop steps in the sustained force, but it would
        // flatten a 30 Hz buzz or a 50 ms tap to a few hundredths of a newton.
        cue_sub_ = this->create_subscription<geometry_msgs::msg::Wrench>(
            "virtuose/cue_force_cmd", sub_queue_depth_,
            std::bind(&VirtuoseServerNode::CueCallback, this, std::placeholders::_1)
        );

        // ====================================> Main Loop Timer
        auto timer_period = std::chrono::microseconds(1000000 / frequency_hz_);
        timer_ = this->create_wall_timer(
            timer_period, std::bind(&VirtuoseServerNode::TimerCallback, this)
        );

        if (debug_mode_) RCLCPP_INFO(this->get_logger(), 
            "Initialization complete. Entering %dHz control loop.", frequency_hz_);
    }

    ~VirtuoseServerNode() {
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
    // Share of max_force_n_ reserved for the vibration cues (ownership buzz,
    // ready/lost taps). The sustained force (guidance, holds, damping) gets
    // max_force_n_ - cue_budget_n_ and the cues get cue_budget_n_, so neither
    // clips the other and their sum never exceeds the hardware limit.
    float cue_budget_n_{1.0f};
    double force_command_timeout_s_;

    // Damping and command slew-limiting live HERE, not in a separate
    // force-manager process: a damper is only passive if applied in the
    // same tick its velocity was measured, and a command slew limit is only
    // meaningful applied at the actual last-hop write, both of which this
    // node is (see the reference haption_teleoperation/virtuose_server_node
    // for the identical pattern). Re-read every tick via get_parameter so
    // both stay live-tunable with `ros2 param set`, exactly like there.
    double damping_lin_ns_per_m_{0.35};
    double damping_ang_nms_per_rad_{0.025};
    double slew_lin_n_per_s_{10.0};
    double slew_ang_nm_per_s_{6.0};
    // Wrench actually rendered, ramping toward command_force at the slew
    // limit above; starts at zero so the very first command fades in
    // instead of stepping.
    std::array<float, 6> applied_force_{};

    // Same-tick damping is passive with respect to CROSS-PROCESS latency
    // (see the comment above), but virtGetPhysicalSpeed is still a raw,
    // unfiltered sensor reading -- and this codebase already documents the
    // consequence elsewhere (haption_force_manager's SyncFeedbackComponent):
    // "unfiltered sensor noise multiplied by damping shows up directly as
    // high-frequency force on the handle". Reported symptom: continuous
    // small-amplitude buzz on virtuose/velocity with no grasp/teleop action
    // and a smooth (non-oscillating) commanded force -- i.e. the noise is
    // injected HERE, by feeding raw velocity noise through damping into a
    // real motor torque, not upstream. y[k] = alpha*x[k] + (1-alpha)*y[k-1];
    // alpha=1.0 (default) is a no-op -- filtering must be enabled/tuned on
    // the device to confirm before changing the default.
    double damping_velocity_lpf_alpha_{1.0};
    std::array<float, 6> filtered_velocity_{};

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
    // Cue channel (translation only), bypasses the slew limit; see cue_sub_.
    std::array<float, 3> current_cue_{};
    std::chrono::steady_clock::time_point cue_stamp_{};
    bool cue_received_{false};

    // ===============================> Control Loop Timing Diagnostics
    // The device's internal servo loop assumes the fixed dt given to
    // virtSetTimeStep(). If this ROS timer actually fires late (executor
    // contention, extra blocking SDK calls, OS scheduling), the real
    // elapsed time no longer matches what the device assumes, which is a
    // known source of transient force/velocity bursts independent of any
    // button/clutch state. Track it so bursts can be correlated against
    // timing overruns directly instead of guessed at.
    std::chrono::steady_clock::time_point last_tick_stamp_{};
    bool have_last_tick_{false};
    std::chrono::steady_clock::time_point last_hw_poll_stamp_{};
    bool have_last_hw_poll_{false};

    // ROS 2 Objects
    rclcpp::Publisher<geometry_msgs::msg::Pose>::SharedPtr pose_pub_;
    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr velocity_pub_;
    rclcpp::Subscription<geometry_msgs::msg::Wrench>::SharedPtr force_sub_;
    rclcpp::Subscription<geometry_msgs::msg::Wrench>::SharedPtr cue_sub_;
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
        cue_budget_n_ = this->declare_parameter<float>(
            "virtuose.cue_budget_n", 1.0
        );
        force_command_timeout_s_ = this->declare_parameter<double>(
            "virtuose.force_command_timeout_s", 0.025
        );
        // Same-tick damping (see the member comment above for why this must
        // live here, not in a separate force-manager process).
        damping_lin_ns_per_m_ = this->declare_parameter<double>(
            "virtuose.damping_lin_ns_per_m", 0.35
        );
        damping_ang_nms_per_rad_ = this->declare_parameter<double>(
            "virtuose.damping_ang_nms_per_rad", 0.025
        );
        // Command slew limit: bounds how fast the commanded wrench (however
        // discontinuous upstream -- a mode switch, an arm switch, a spring
        // discharging -- may have arrived) is allowed to change, so the
        // actuator never sees a step. 0 disables that axis's limit.
        slew_lin_n_per_s_ = this->declare_parameter<double>(
            "virtuose.slew_lin_n_per_s", 10.0
        );
        slew_ang_nm_per_s_ = this->declare_parameter<double>(
            "virtuose.slew_ang_nm_per_s", 6.0
        );
        // See the member comment above (damping_velocity_lpf_alpha_):
        // low-pass filters the velocity fed into the same-tick damping
        // above ONLY, not the published virtuose/velocity topic. 1.0 = no
        // filtering (default, unchanged behavior).
        damping_velocity_lpf_alpha_ = this->declare_parameter<double>(
            "virtuose.damping_velocity_lpf_alpha", 1.0
        );
        if (!std::isfinite(force_factor_) || force_factor_ <= 0.0f ||
            force_factor_ > 1.0f || !std::isfinite(speed_factor_) ||
            speed_factor_ <= 0.0f || !std::isfinite(max_force_n_) ||
            !std::isfinite(max_torque_nm_) ||
            !std::isfinite(force_command_timeout_s_) ||
            max_force_n_ <= 0.0f || max_torque_nm_ <= 0.0f ||
            !std::isfinite(cue_budget_n_) || cue_budget_n_ < 0.0f ||
            cue_budget_n_ >= max_force_n_ ||
            force_command_timeout_s_ <= 0.0 ||
            !std::isfinite(damping_lin_ns_per_m_) ||
            !std::isfinite(damping_ang_nms_per_rad_) ||
            !std::isfinite(slew_lin_n_per_s_) ||
            !std::isfinite(slew_ang_nm_per_s_) ||
            !std::isfinite(damping_velocity_lpf_alpha_) ||
            damping_lin_ns_per_m_ < 0.0 || damping_ang_nms_per_rad_ < 0.0 ||
            slew_lin_n_per_s_ < 0.0 || slew_ang_nm_per_s_ < 0.0 ||
            damping_velocity_lpf_alpha_ < 0.0 || damping_velocity_lpf_alpha_ > 1.0) {
            throw std::invalid_argument(
                "Virtuose scales/limits/timeout must be finite and positive; "
                "force_factor must not exceed 1.0 so it cannot amplify a "
                "command after the hardware-limit clamp; cue_budget_n must "
                "be in [0, max_force_n); damping/slew must "
                "be finite and non-negative; damping_velocity_lpf_alpha must "
                "be in [0, 1].");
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
                "  Same-tick damping: lin=%.4f Ns/m, ang=%.4f Nms/rad",
                damping_lin_ns_per_m_, damping_ang_nms_per_rad_);
            RCLCPP_INFO(this->get_logger(),
                "  Command slew limit: lin=%.2f N/s, ang=%.2f Nm/s (0 disables)",
                slew_lin_n_per_s_, slew_ang_nm_per_s_);
            RCLCPP_INFO(this->get_logger(),
                "  Force budgets: sustained %.2f N, cues %.2f N (max %.2f N)",
                max_force_n_ - cue_budget_n_, cue_budget_n_, max_force_n_);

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
        // Get Virtuose Velocity (in observation frame speed). Physical speed,
        // not virtGetSpeed(): matches every reference implementation
        // (haption_interface AND haption_teleoperation, VIRTMECH variant
        // included) -- this is the raw device measurement the same-tick
        // damping below assumes.
        virtGetPhysicalSpeed(VC, velocity);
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

    // Moves a 3-vector (applied[offset..offset+3)) toward its target by at
    // most max_step, limiting the CHANGE vector's magnitude so a transition
    // keeps its direction instead of skewing axis by axis. max_step <= 0
    // disables the limit (moves directly to target), matching LimitCommand's
    // "non-positive disables" convention.
    static void SlewLimit(
        std::array<float, 6> & applied, const std::array<float, 6> & target,
        std::size_t offset, float max_step) {
        if (!(max_step > 0.0f)) {
            for (std::size_t axis = offset; axis < offset + 3; ++axis) {
                applied[axis] = target[axis];
            }
            return;
        }
        float delta[3] = {
            target[offset] - applied[offset],
            target[offset + 1] - applied[offset + 1],
            target[offset + 2] - applied[offset + 2]};
        const float norm = std::sqrt(
            delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]);
        if (std::isfinite(norm) && norm > max_step) {
            const float scale = max_step / norm;
            delta[0] *= scale; delta[1] *= scale; delta[2] *= scale;
        }
        applied[offset] += delta[0];
        applied[offset + 1] += delta[1];
        applied[offset + 2] += delta[2];
    }

    void CueCallback(const geometry_msgs::msg::Wrench::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(force_mutex_);
        current_cue_ = {static_cast<float>(msg->force.x), static_cast<float>(msg->force.y),
                        static_cast<float>(msg->force.z)};
        if (!std::all_of(current_cue_.begin(), current_cue_.end(),
                [](float value) { return std::isfinite(value); })) {
            current_cue_ = {};
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                "Rejected non-finite Virtuose cue command.");
        }
        cue_stamp_ = std::chrono::steady_clock::now();
        cue_received_ = true;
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
        // ===============> Loop Timing Jitter Check
        // Nominal period this timer was armed with (see timer_period in the
        // constructor). A tick that lands well past this means the device's
        // fixed-timestep assumption (virtSetTimeStep) was violated this cycle.
        const auto steady_tick_now = std::chrono::steady_clock::now();
        const double nominal_period_s = 1.0 / static_cast<double>(frequency_hz_);
        if (have_last_tick_) {
            const double actual_period_s = std::chrono::duration<double>(
                steady_tick_now - last_tick_stamp_).count();
            if (actual_period_s > 2.0 * nominal_period_s) {
                RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 200,
                    "[TIMING] Control loop tick overran: expected %.1f ms, got %.1f ms "
                    "(device servo loop assumed the nominal dt for this cycle).",
                    nominal_period_s * 1000.0, actual_period_s * 1000.0);
            }
        }
        last_tick_stamp_ = steady_tick_now;
        have_last_tick_ = true;

        // ===============> State Interface Variables
        float pose[7];
        float velocity[6];
        // int button_state = 0;
        int btn1 = 0, btn2 = 0, deadman_state = 0;
        
        // State Interface (pose/velocity already in Triago frame from observation_frame setting)
        // VirtuoseStateInterface(pose, velocity, &button_state);
        VirtuoseStateInterface(pose, velocity, &btn1, &btn2, &deadman_state);
        std::array<float, 6> command_force;
        std::array<float, 3> cue_force{};
        {
            std::lock_guard<std::mutex> lock(force_mutex_);
            const auto steady_now = std::chrono::steady_clock::now();
            const bool command_fresh = force_command_received_ &&
                std::chrono::duration<double>(
                    steady_now - force_command_stamp_).count() <=
                    force_command_timeout_s_;
            command_force = command_fresh ? current_force_ : std::array<float, 6>{};
            const bool cue_fresh = cue_received_ &&
                std::chrono::duration<double>(steady_now - cue_stamp_).count() <=
                    force_command_timeout_s_;
            cue_force = cue_fresh ? current_cue_ : std::array<float, 3>{};
        }
        // Live-tunable via `ros2 param set`, matching the reference pattern
        // (re-read every tick rather than only at startup).
        this->get_parameter("virtuose.damping_lin_ns_per_m", damping_lin_ns_per_m_);
        this->get_parameter("virtuose.damping_ang_nms_per_rad", damping_ang_nms_per_rad_);
        this->get_parameter("virtuose.slew_lin_n_per_s", slew_lin_n_per_s_);
        this->get_parameter("virtuose.slew_ang_nm_per_s", slew_ang_nm_per_s_);
        this->get_parameter("virtuose.damping_velocity_lpf_alpha", damping_velocity_lpf_alpha_);
        {
            const float alpha = std::clamp(
                static_cast<float>(damping_velocity_lpf_alpha_), 0.0f, 1.0f);
            for (std::size_t axis = 0; axis < 6; ++axis) {
                filtered_velocity_[axis] =
                    alpha * velocity[axis] + (1.0f - alpha) * filtered_velocity_[axis];
            }
        }

        // Slew-limit the incoming (possibly discontinuous -- a mode switch,
        // an arm switch, a spring discharging upstream) command toward
        // applied_force_ BEFORE damping/clipping, so the actuator never sees
        // a step no matter what produced the jump.
        const float dt = 1.0f / static_cast<float>(frequency_hz_);
        SlewLimit(applied_force_, command_force, 0, static_cast<float>(slew_lin_n_per_s_) * dt);
        SlewLimit(applied_force_, command_force, 3, static_cast<float>(slew_ang_nm_per_s_) * dt);

        // Same-tick damping: velocity was just read this tick (above, via
        // virtGetPhysicalSpeed) and is applied before the tick ends, so no
        // transport delay sits between measurement and reaction -- this is
        // what makes it a physically passive damper (see the member comment
        // on damping_lin_ns_per_m_ for why this cannot live in a separate
        // process). Uses filtered_velocity_, not the raw `velocity` array
        // (see damping_velocity_lpf_alpha_'s comment) -- with the default
        // alpha=1.0 the two are numerically identical, so this is a no-op
        // until that parameter is tuned down.
        std::array<float, 6> total_force = applied_force_;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            total_force[axis] -=
                static_cast<float>(damping_lin_ns_per_m_) * filtered_velocity_[axis];
            total_force[axis + 3] -=
                static_cast<float>(damping_ang_nms_per_rad_) * filtered_velocity_[axis + 3];
        }
        // The vibration cues have their own budget. The sustained force is
        // clamped to what is left of the hardware limit and the cues to
        // cue_budget_n_, so a strong guidance force can no longer clip a
        // buzz or tap (and a cue cannot push the sustained force past its
        // cap); the sum is below max_force_n_ by construction. The cues are
        // added after the slew limit (they are smooth by construction).
        LimitCommand(total_force, 0, max_force_n_ - cue_budget_n_);
        LimitCommand(total_force, 3, max_torque_nm_);
        std::array<float, 6> cue_wrench{cue_force[0], cue_force[1], cue_force[2], 0.0f, 0.0f, 0.0f};
        LimitCommand(cue_wrench, 0, cue_budget_n_);
        for (std::size_t axis = 0; axis < 3; ++axis) {
            total_force[axis] += cue_wrench[axis];
        }
        // Last-line guard; a no-op while the budgets above hold.
        LimitCommand(total_force, 0, max_force_n_);
        // Hardware diagnostics -- polled at ~2Hz, NOT every control tick.
        // virtGetPowerOn/virtGetFailure are synchronous round-trips to the
        // device; calling them unconditionally at 250Hz just because
        // debug_mode is on silently eats into the same tick budget the
        // servo loop's fixed timestep depends on (see the jitter check
        // above), and can itself be the thing causing the jitter that
        // trips it. Only the log line used to be throttled -- now the
        // actual SDK calls are too.
        if (debug_mode_) {
            const bool due_for_hw_poll = !have_last_hw_poll_ ||
                std::chrono::duration<double>(
                    steady_tick_now - last_hw_poll_stamp_).count() >= 0.5;
            if (due_for_hw_poll) {
                last_hw_poll_stamp_ = steady_tick_now;
                have_last_hw_poll_ = true;

                int power_state = 0;
                virtGetPowerOn(VC, &power_state);

                unsigned int failure_state = 0;
                virtGetFailure(VC, &failure_state);

                RCLCPP_INFO(this->get_logger(),
                    "[DEBUG HARDWARE] Motor Power: %d | Failure: %d",
                    power_state, failure_state);
            }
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
        VirtuoseCommandInterface(total_force.data());
    }
};

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<VirtuoseServerNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
