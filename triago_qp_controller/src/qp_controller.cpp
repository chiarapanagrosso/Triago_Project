#include "triago_qp_controller/qp_controller.hpp"
#include <pinocchio/parsers/urdf.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/spatial/explog.hpp>
#include <algorithm>
#include <stdexcept>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <geometry_msgs/msg/pose_stamped.hpp>

using namespace casadi;

namespace triago_qp_controller {

namespace {
// Explorer/QP hand-off uses steady-clock leases. A crashed explorer therefore
// cannot leave the head CLFs or the vision-CBF suppression latched forever.
std::atomic<bool> g_explorer_requests_head{false};
std::atomic<int64_t> g_explorer_heartbeat_ns{0};
std::atomic<int64_t> g_head_target_heartbeat_ns{0};
std::mutex g_head_target_mutex;
Eigen::Vector3d g_head_target_position = Eigen::Vector3d::Zero();
Eigen::Matrix3d g_head_target_rotation = Eigen::Matrix3d::Identity();
std::string g_head_tracking_world_frame = "base_footprint";

double g_head_clf_gamma_pos = 1.0;
double g_head_clf_gamma_rot = 1.0;
double g_head_position_error_saturation = 0.20;
double g_head_orientation_error_saturation = 0.35;
double g_head_slack_weight_pos = 10000.0;
double g_head_slack_weight_rot = 5000.0;
double g_head_lease_seconds = 1.0;

rclcpp::Subscription<std_msgs::msg::String>::SharedPtr g_head_owner_subscription;
rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr g_head_target_subscription;
rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr g_head_tracking_debug_publisher;

int64_t steadyNowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool leaseFresh(const std::atomic<int64_t>& heartbeat) {
    const int64_t lease_ns = static_cast<int64_t>(g_head_lease_seconds * 1.0e9);
    const int64_t age = steadyNowNs() - heartbeat.load();
    return age >= 0 && age < lease_ns;
}

bool explorerOwnsHead() {
    return g_explorer_requests_head.load() && leaseFresh(g_explorer_heartbeat_ns);
}

bool headTrackingActive() {
    return explorerOwnsHead() && leaseFresh(g_head_target_heartbeat_ns);
}

Eigen::Vector3d saturateError(
    const Eigen::Vector3d& error,
    double saturation)
{
    Eigen::Vector3d result;
    for (int i = 0; i < 3; ++i) {
        result(i) = std::tanh(error(i) / saturation) * saturation;
    }
    return result;
}

// Builds a camera-optical pose whose +Z axis observes target_position from
// camera_position, matching triago_perception's
// head_motion_geometry.look_at_optical_pose() convention
// (+Z = gaze direction, +X = Z x up, +Y = Z x X).
//
// `up` is passed in/out and persists across calls (the caller owns the
// storage). Rather than re-deciding the closest world axis from scratch every
// cycle -- which flips discontinuously (by ~90 deg) whenever the gaze
// direction hovers near the switch threshold -- this only replaces `up` when
// the CURRENT choice becomes genuinely degenerate (nearly parallel to the new
// gaze). Because switching away from a vector and switching back to it are
// then governed by different geometric conditions, a small wobble around one
// threshold can no longer make it flip back and forth every cycle.
Eigen::Matrix3d lookAtOpticalRotation(
    const Eigen::Vector3d& camera_position,
    const Eigen::Vector3d& target_position,
    Eigen::Vector3d& up)
{
    Eigen::Vector3d optical_z = target_position - camera_position;
    const double distance = optical_z.norm();
    if (distance < 1.0e-9) {
        return Eigen::Matrix3d::Identity();
    }
    optical_z /= distance;
    if (std::abs(optical_z.dot(up)) > 0.98) {
        up = (std::abs(up.dot(Eigen::Vector3d(0.0, 0.0, 1.0))) > 0.9)
            ? Eigen::Vector3d(0.0, 1.0, 0.0)
            : Eigen::Vector3d(0.0, 0.0, 1.0);
    }
    const Eigen::Vector3d optical_x = optical_z.cross(up).normalized();
    const Eigen::Vector3d optical_y = optical_z.cross(optical_x).normalized();
    Eigen::Matrix3d rotation;
    rotation.col(0) = optical_x;
    rotation.col(1) = optical_y;
    rotation.col(2) = optical_z;
    return rotation;
}
}  // namespace

QPControllerNode::QPControllerNode() : Node("qp_controller_node") {

    const std::vector<std::string> default_head_names = {
        "arm_head_1_joint", "arm_head_2_joint", "arm_head_3_joint", "arm_head_4_joint",
        "arm_head_5_joint", "arm_head_6_joint", "arm_head_7_joint"
    };
    const std::vector<std::string> default_left_names = {
        "arm_left_1_joint", "arm_left_2_joint", "arm_left_3_joint", "arm_left_4_joint",
        "arm_left_5_joint", "arm_left_6_joint", "arm_left_7_joint"
    };
    const std::vector<std::string> default_right_names = {
        "arm_right_1_joint", "arm_right_2_joint", "arm_right_3_joint", "arm_right_4_joint",
        "arm_right_5_joint", "arm_right_6_joint", "arm_right_7_joint"
    };

    this->declare_parameter<std::string>("left_gripper_base_link_name", "gripper_left_base_link");
    this->declare_parameter<std::string>("left_ee_frame_name", "gripper_left_grasping_link");
    this->declare_parameter<std::string>("right_gripper_base_link_name", "gripper_right_base_link");
    this->declare_parameter<std::string>("right_ee_frame_name", "gripper_right_grasping_link");
    this->declare_parameter<std::string>("camera_mount_parent_frame", "arm_head_tool_link");
    this->declare_parameter<std::vector<double>>("camera_mount_translation", {0.0, 0.0, 0.0});
    this->declare_parameter<std::vector<double>>("camera_mount_quaternion_xyzw", {0.0, 0.0, 0.0, 1.0});
    this->declare_parameter<std::string>("camera_link_name", "camera_head_camera_rgbd_link");
    this->declare_parameter<std::string>("camera_name_prefix", "camera_head_camera_rgbd");
    this->declare_parameter<std::string>("camera_optical_frame_name", "camera_optical_frame");
    this->declare_parameter<std::vector<double>>("optical_translation", {0.0, 0.0, 0.0});
    this->declare_parameter<std::vector<double>>("optical_rpy", {-1.570, 0.0, -1.570});
    this->declare_parameter<std::vector<double>>("grasp_translation", {0.0, 0.0, 0.157});
    this->declare_parameter<std::vector<double>>("grasp_rpy", {0.0, -1.570, 0.0});
    this->declare_parameter<std::vector<std::string>>("head_names", default_head_names);
    this->declare_parameter<std::vector<std::string>>("left_names", default_left_names);
    this->declare_parameter<std::vector<std::string>>("right_names", default_right_names);
    this->declare_parameter<bool>("use_vision", false);
    this->declare_parameter<double>("vision_alpha", 0.5);
    this->declare_parameter<double>("vision_max_rate", 0.3);

    // Active hand-tracking: while teleoperating, the head keeps the active
    // arm's end-effector centered in the image at this standoff distance.
    // Matches the explorer's own close_inspect_min/max_standoff_m range
    // (0.45-0.60 m) in triago_perception/config/tabletop_perception.yaml.
    this->declare_parameter<double>("hand_tracking_distance_m", 0.5);

    // World-vertical reference (expressed in the Pinocchio root/URDF frame)
    // used to keep the self-tracking camera image level with the
    // environment instead of rolling with the gripper's approach axis. The
    // "obvious" (0,0,1) guess is not always right -- it depends on how this
    // robot's root link is oriented relative to true gravity-vertical in
    // this sim -- so this is exposed as a parameter to calibrate without a
    // rebuild: if the image is rolled by a fixed amount for every gaze
    // direction, try swapping the axis (e.g. [0,1,0] or [0,-1,0]) or its
    // sign until the horizon reads level.
    this->declare_parameter<std::vector<double>>("hand_tracking_world_up", {0.0, 0.0, 1.0});

    // Production state contract: raw measured joint velocity only.
    this->declare_parameter<double>("control_rate_hz", 100.0);
    this->declare_parameter<double>("joint_velocity_uncertainty", 0.03);
    this->declare_parameter<bool>("vision_velocity_robust_margin", true);

    // Camera-viewpoint CLFs used by world_explorer while it owns the head task.
    this->declare_parameter<std::string>("head_tracking_world_frame", "base_footprint");
    this->declare_parameter<double>("head_tracking_clf_gamma_pos", 1.0);
    this->declare_parameter<double>("head_tracking_clf_gamma_rot", 1.0);
    this->declare_parameter<double>("head_tracking_position_error_saturation", 0.20);
    this->declare_parameter<double>("head_tracking_orientation_error_saturation", 0.35);
    this->declare_parameter<double>("head_tracking_slack_weight_pos", 10000.0);
    this->declare_parameter<double>("head_tracking_slack_weight_rot", 5000.0);
    this->declare_parameter<double>("head_tracking_lease_seconds", 1.0);

    // --- CLF gamma function configuration ---
    // type: "constant" -> gamma(V) = k_gamma * V  (original behaviour)
    //       "atan"     -> gamma(V) = k_gamma1 * atan(k_gamma2 * V)  (saturating rate)
    this->declare_parameter<std::string>("clf_gamma_type", "constant");
    this->declare_parameter<double>("clf_k_gamma_pos", 10.0);
    this->declare_parameter<double>("clf_k_gamma_rot", 8.0);
    this->declare_parameter<double>("clf_k_gamma1_pos", 10.0);
    this->declare_parameter<double>("clf_k_gamma2_pos", 1.0);
    this->declare_parameter<double>("clf_k_gamma1_rot", 8.0);
    this->declare_parameter<double>("clf_k_gamma2_rot", 1.0);
    this->declare_parameter<double>("eps_err", 0.05);

    // --- Hard CBF safety gate ---
    this->declare_parameter<bool>("cbf_safety_gate", true);
    this->declare_parameter<double>("cbf_violation_tol", 1e-3);

    std::string left_gripper_base_link_name = this->get_parameter("left_gripper_base_link_name").as_string();
    std::string left_ee_frame_name = this->get_parameter("left_ee_frame_name").as_string();
    std::string right_gripper_base_link_name = this->get_parameter("right_gripper_base_link_name").as_string();
    std::string right_ee_frame_name = this->get_parameter("right_ee_frame_name").as_string();

    const std::string camera_mount_parent_frame = this->get_parameter("camera_mount_parent_frame").as_string();
    const std::string camera_link_name = this->get_parameter("camera_link_name").as_string();
    std::string camera_name_prefix = this->get_parameter("camera_name_prefix").as_string();
    while (!camera_name_prefix.empty() && camera_name_prefix.front() == '/') {
        camera_name_prefix.erase(0, 1);
    }
    while (!camera_name_prefix.empty() && camera_name_prefix.back() == '/') {
        camera_name_prefix.pop_back();
    }
    const std::string camera_info_topic = "/" + camera_name_prefix + "/color/camera_info";
    const std::string camera_optical_frame_name = this->get_parameter("camera_optical_frame_name").as_string();
    auto toVector3d = [this](const std::string& parameter_name) {
        const auto values = this->get_parameter(parameter_name).as_double_array();
        if (values.size() != 3) {
            throw std::runtime_error(parameter_name + " must contain exactly 3 values.");
        }
        return Eigen::Vector3d(values[0], values[1], values[2]);
    };
    auto toQuaternion = [this](const std::string& parameter_name) {
        const auto values = this->get_parameter(parameter_name).as_double_array();
        if (values.size() != 4) {
            throw std::runtime_error(parameter_name + " must contain exactly 4 values.");
        }
        Eigen::Quaterniond q(values[3], values[0], values[1], values[2]);
        if (q.norm() < 1e-9) {
            throw std::runtime_error(parameter_name + " must not be a zero quaternion.");
        }
        q.normalize();
        return q;
    };
    const Eigen::Vector3d camera_mount_translation = toVector3d("camera_mount_translation");
    const Eigen::Quaterniond camera_mount_quaternion = toQuaternion("camera_mount_quaternion_xyzw");
    const Eigen::Vector3d optical_translation = toVector3d("optical_translation");
    const Eigen::Vector3d optical_rpy = toVector3d("optical_rpy");
    const Eigen::Vector3d grasp_translation = toVector3d("grasp_translation");
    const Eigen::Vector3d grasp_rpy = toVector3d("grasp_rpy");
    const std::vector<std::string> head_names = this->get_parameter("head_names").as_string_array();
    const std::vector<std::string> left_names = this->get_parameter("left_names").as_string_array();
    const std::vector<std::string> right_names = this->get_parameter("right_names").as_string_array();
    use_vision_ = this->get_parameter("use_vision").as_bool();
    hand_tracking_distance_m_ = this->get_parameter("hand_tracking_distance_m").as_double();
    head_gaze_up_ = hand_tracking_world_up_;  // hand_tracking_world_up_ is read live -- see controlLoop().
    alpha_vis_ = this->get_parameter("vision_alpha").as_double();
    vision_max_rate_ = this->get_parameter("vision_max_rate").as_double();
    control_rate_hz_ = this->get_parameter("control_rate_hz").as_double();
    joint_velocity_uncertainty_ =
        this->get_parameter("joint_velocity_uncertainty").as_double();
    vision_velocity_robust_margin_ =
        this->get_parameter("vision_velocity_robust_margin").as_bool();

    if (control_rate_hz_ <= 0.0 || joint_velocity_uncertainty_ < 0.0) {
        throw std::runtime_error(
            "control_rate_hz must be positive and joint_velocity_uncertainty must be non-negative.");
    }
    RCLCPP_INFO(this->get_logger(),
        "Raw-state QP control: %.2f Hz timer, raw /joint_states.velocity "
        "(uncertainty=%.3f rad/s, robust_vision_margin=%s)",
        control_rate_hz_, joint_velocity_uncertainty_,
        vision_velocity_robust_margin_ ? "enabled" : "disabled");

    g_head_tracking_world_frame = this->get_parameter("head_tracking_world_frame").as_string();
    g_head_clf_gamma_pos = this->get_parameter("head_tracking_clf_gamma_pos").as_double();
    g_head_clf_gamma_rot = this->get_parameter("head_tracking_clf_gamma_rot").as_double();
    g_head_position_error_saturation =
        this->get_parameter("head_tracking_position_error_saturation").as_double();
    g_head_orientation_error_saturation =
        this->get_parameter("head_tracking_orientation_error_saturation").as_double();
    g_head_slack_weight_pos =
        this->get_parameter("head_tracking_slack_weight_pos").as_double();
    g_head_slack_weight_rot =
        this->get_parameter("head_tracking_slack_weight_rot").as_double();
    g_head_lease_seconds = this->get_parameter("head_tracking_lease_seconds").as_double();
    if (g_head_tracking_world_frame.empty() || g_head_clf_gamma_pos <= 0.0 ||
        g_head_clf_gamma_rot <= 0.0 || g_head_position_error_saturation <= 0.0 ||
        g_head_orientation_error_saturation <= 0.0 ||
        g_head_slack_weight_pos <= 0.0 || g_head_slack_weight_rot <= 0.0 ||
        g_head_lease_seconds <= 0.0) {
        throw std::runtime_error(
            "Head-CLF frame must be non-empty and all gains, saturation values, "
            "slack weights and lease values must be positive.");
    }
    RCLCPP_INFO(this->get_logger(),
        "QP head CLFs: target=/qp/head_tracking/target frame=%s, "
        "gamma=[%.2f, %.2f], saturation=[%.3f m, %.3f rad], "
        "slack_weights=[%.1f, %.1f]",
        g_head_tracking_world_frame.c_str(), g_head_clf_gamma_pos,
        g_head_clf_gamma_rot, g_head_position_error_saturation,
        g_head_orientation_error_saturation, g_head_slack_weight_pos,
        g_head_slack_weight_rot);
    if (vision_max_rate_ <= 0.0) {
        RCLCPP_WARN(this->get_logger(), "vision_max_rate must be > 0; got %.4f. Using 0.3.", vision_max_rate_);
        vision_max_rate_ = 0.3;
    }
    RCLCPP_INFO(this->get_logger(), "Vision CBF: alpha=%.3f, max_rate=%.3f rad/s", alpha_vis_, vision_max_rate_);

    // --- Read CLF gamma function configuration ---
    clf_gamma_type_  = this->get_parameter("clf_gamma_type").as_string();
    clf_k_gamma_pos_  = this->get_parameter("clf_k_gamma_pos").as_double();
    clf_k_gamma_rot_  = this->get_parameter("clf_k_gamma_rot").as_double();
    clf_k_gamma1_pos_ = this->get_parameter("clf_k_gamma1_pos").as_double();
    clf_k_gamma2_pos_ = this->get_parameter("clf_k_gamma2_pos").as_double();
    clf_k_gamma1_rot_ = this->get_parameter("clf_k_gamma1_rot").as_double();
    clf_k_gamma2_rot_ = this->get_parameter("clf_k_gamma2_rot").as_double();
    eps_err_          = this->get_parameter("eps_err").as_double();
    if (eps_err_ <= 0.0) {
        RCLCPP_WARN(this->get_logger(), "eps_err must be > 0; got %.4f. Falling back to 0.05.", eps_err_);
        eps_err_ = 0.05;
    }

    cbf_safety_gate_   = this->get_parameter("cbf_safety_gate").as_bool();
    cbf_violation_tol_ = this->get_parameter("cbf_violation_tol").as_double();
    RCLCPP_INFO(this->get_logger(), "CBF safety gate: %s (tol = %.4f)",
                cbf_safety_gate_ ? "ENABLED" : "DISABLED", cbf_violation_tol_);

    if (clf_gamma_type_ != "constant" && clf_gamma_type_ != "atan") {
        RCLCPP_WARN(this->get_logger(),
            "Unknown clf_gamma_type '%s'. Falling back to 'constant'.", clf_gamma_type_.c_str());
        clf_gamma_type_ = "constant";
    }
    RCLCPP_INFO(this->get_logger(), "CLF gamma function type: '%s'", clf_gamma_type_.c_str());

    // 1. Builds Pinocchio Model
    robot_description_sub_ = this->create_subscription<std_msgs::msg::String>(
        "/robot_description",
        rclcpp::QoS(rclcpp::KeepLast(1)).transient_local(),
        std::bind(&QPControllerNode::robotDescriptionCallback, this, std::placeholders::_1));

    // Device-independent operator arm selection (always "left" or "right").
    // Same topic and QoS as target_manager.py's pub_active_arm, so the QP
    // picks up the last-known selection even if it starts after teleop.
    active_arm_sub_ = this->create_subscription<std_msgs::msg::String>(
        "/teleop/active_arm",
        rclcpp::QoS(rclcpp::KeepLast(1)).reliable().transient_local(),
        std::bind(&QPControllerNode::activeArmCallback, this, std::placeholders::_1));
   
    auto start_time = std::chrono::steady_clock::now();
    rclcpp::Rate rate(10); // Check 100Hz
    
    while (!urdf_received_ && rclcpp::ok()) {
        rclcpp::spin_some(this->get_node_base_interface());
        
        // Timeout check
        auto elapsed = std::chrono::steady_clock::now() - start_time;
        if (elapsed > std::chrono::seconds(10)) {
            RCLCPP_ERROR(this->get_logger(), "TIMEOUT: /robot_description not received within 10 seconds.");
            break; 
        }
        
        rate.sleep();
    }

    pinocchio::urdf::buildModelFromXML(urdf_string_, model_);

    // The optical frame is required by both vision CBFs and head CLFs,
    // therefore it must exist even when use_vision=false.
    if (!model_.existFrame(camera_link_name)) {
        injectFrameWithRotation(
            camera_mount_parent_frame,
            camera_link_name,
            camera_mount_translation,
            camera_mount_quaternion.toRotationMatrix()
        );
    }
    if (!model_.existFrame(camera_optical_frame_name)) {
        injectFrame(camera_link_name, camera_optical_frame_name, optical_translation, optical_rpy);
    }

    if (!model_.existFrame(left_ee_frame_name)) {
        injectFrame(left_gripper_base_link_name, left_ee_frame_name, grasp_translation, grasp_rpy);
    }

    if (!model_.existFrame(right_ee_frame_name)) {
        injectFrame(right_gripper_base_link_name, right_ee_frame_name, grasp_translation, grasp_rpy);
    }

    ee_opt_id_ = model_.getFrameId(camera_optical_frame_name);


    ee_left_id_ = model_.getFrameId(left_ee_frame_name);
    ee_right_id_ = model_.getFrameId(right_ee_frame_name);

    data_ = pinocchio::Data(model_);
    q_current_ = pinocchio::neutral(model_);
    v_current_ = Eigen::VectorXd::Zero(model_.nv);

    urdf::Model urdf_model;
    urdf_model.initString(urdf_string_);
    auto getSafeLimits = [&](const std::string& joint_name, double hard_min, double hard_max) -> std::pair<double, double> {
        double safe_min = hard_min;
        double safe_max = hard_max;

        auto joint = urdf_model.getJoint(joint_name);
        if (joint && joint->safety) {
            double soft_min = joint->safety->soft_lower_limit;
            double soft_max = joint->safety->soft_upper_limit;
            
            if (soft_min > hard_min && soft_min < hard_max) {
                safe_min = soft_min;
                RCLCPP_INFO(this->get_logger(), "  -> %s: Override Min Limit %.3f (Soft) vs %.3f (Hard)", joint_name.c_str(), safe_min, hard_min);
            } 
            if (soft_max < hard_max && soft_max > hard_min) {
                safe_max = soft_max;
                RCLCPP_INFO(this->get_logger(), "  -> %s: Override Max Limit %.3f (Soft) vs %.3f (Hard)", joint_name.c_str(), safe_max, hard_max);
            } 
        }
        double safety_margin = 0.01;
        safe_min += safety_margin;
        safe_max -= safety_margin;
        return {safe_min, safe_max};
    };
    
    // Parse Head Joints
    for(const auto& name : head_names) {
        if(model_.existJointName(name)) {
            int idx_v = model_.joints[model_.getJointId(name)].idx_v();
            int idx_q = model_.joints[model_.getJointId(name)].idx_q();
            head_arm_indices_v_.push_back(idx_v);
            joint_q_indices_.push_back(idx_q);
            v_max_lims_.push_back(model_.velocityLimit[idx_v]);
            auto limits = getSafeLimits(name, model_.lowerPositionLimit[idx_q], model_.upperPositionLimit[idx_q]);
            q_min_lims_.push_back(limits.first);
            q_max_lims_.push_back(limits.second);
            joint_names_.push_back(name);
        }
    }

    // Parse Left Arm Joints
    for(const auto& name : left_names) {
        if(model_.existJointName(name)) {
            int idx_v = model_.joints[model_.getJointId(name)].idx_v();
            int idx_q = model_.joints[model_.getJointId(name)].idx_q();
            left_arm_indices_v_.push_back(idx_v);
            joint_q_indices_.push_back(idx_q);
            v_max_lims_.push_back(model_.velocityLimit[idx_v]);
            auto limits = getSafeLimits(name, model_.lowerPositionLimit[idx_q], model_.upperPositionLimit[idx_q]); 
            q_min_lims_.push_back(limits.first);
            q_max_lims_.push_back(limits.second); 
            joint_names_.push_back(name);
        }
    }

    // Parse Right Arm Joints
    for(const auto& name : right_names) {
        if(model_.existJointName(name)) {
            int idx_v = model_.joints[model_.getJointId(name)].idx_v();
            int idx_q = model_.joints[model_.getJointId(name)].idx_q();
            right_arm_indices_v_.push_back(idx_v);
            joint_q_indices_.push_back(idx_q);
            v_max_lims_.push_back(model_.velocityLimit[idx_v]);      
            auto limits = getSafeLimits(name, model_.lowerPositionLimit[idx_q], model_.upperPositionLimit[idx_q]); 
            q_min_lims_.push_back(limits.first);
            q_max_lims_.push_back(limits.second); 
            joint_names_.push_back(name);
        }
    }

    n_dof_ = static_cast<int>(head_arm_indices_v_.size() + left_arm_indices_v_.size() + right_arm_indices_v_.size());
    


    left_col_offset_ = head_arm_indices_v_.size();
    right_col_offset_ = head_arm_indices_v_.size() + left_arm_indices_v_.size();
    
    // 2. Init ROS Communication
    joint_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
        "/joint_states", 10, std::bind(&QPControllerNode::jointStateCallback, this, std::placeholders::_1));

    g_head_owner_subscription = this->create_subscription<std_msgs::msg::String>(
        "/perception/head_control_owner", 10,
        [this](const std_msgs::msg::String::SharedPtr msg) {
            const bool exploring = msg->data == "EXPLORING";
            g_explorer_requests_head.store(exploring);
            g_explorer_heartbeat_ns.store(steadyNowNs());
            if (!exploring) {
                // Do not let a target from the completed exploration reactivate
                // during a later ownership transition before a new target arrives.
                g_head_target_heartbeat_ns.store(0);
            }
        });

    g_head_target_subscription = this->create_subscription<geometry_msgs::msg::PoseStamped>(
        "/qp/head_tracking/target", 10,
        [this](const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
            if (!msg->header.frame_id.empty() &&
                msg->header.frame_id != g_head_tracking_world_frame) {
                RCLCPP_ERROR(this->get_logger(),
                    "Rejected head target in frame '%s'; expected '%s'.",
                    msg->header.frame_id.c_str(), g_head_tracking_world_frame.c_str());
                return;
            }
            const auto& p = msg->pose.position;
            const auto& o = msg->pose.orientation;
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
                !std::isfinite(o.x) || !std::isfinite(o.y) ||
                !std::isfinite(o.z) || !std::isfinite(o.w)) {
                RCLCPP_ERROR(this->get_logger(), "Rejected non-finite head target.");
                return;
            }
            Eigen::Quaterniond quaternion(o.w, o.x, o.y, o.z);
            if (quaternion.norm() <= 1.0e-9) {
                RCLCPP_ERROR(this->get_logger(), "Rejected zero-norm head target quaternion.");
                return;
            }
            quaternion.normalize();
            {
                std::lock_guard<std::mutex> lock(g_head_target_mutex);
                g_head_target_position = Eigen::Vector3d(p.x, p.y, p.z);
                g_head_target_rotation = quaternion.toRotationMatrix();
            }
            g_head_target_heartbeat_ns.store(steadyNowNs());
        });
    
    cbf_sub_ = this->create_subscription<triago_cbf_msgs::msg::CBFParams>(
        "/triago/cbf_results", 10, std::bind(&QPControllerNode::cbfCallback, this, std::placeholders::_1));

    camera_info_sub_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
        camera_info_topic, rclcpp::SensorDataQoS(), std::bind(&QPControllerNode::cameraInfoCallback, this, std::placeholders::_1));

    target_sub_right_ = this->create_subscription<triago_qp_msgs::msg::QpTarget>(
        "/qp/target_state/right", 10, std::bind(&QPControllerNode::targetRightCallback, this, std::placeholders::_1));

    target_sub_left_ = this->create_subscription<triago_qp_msgs::msg::QpTarget>(
        "/qp/target_state/left", 10, std::bind(&QPControllerNode::targetLeftCallback, this, std::placeholders::_1));

    cmd_pub_left = this->create_publisher<std_msgs::msg::Float64MultiArray>("/arm_left_joint_space_controller_vel/joint_velocity_cmd", 10);
    cmd_pub_right = this->create_publisher<std_msgs::msg::Float64MultiArray>("/arm_right_joint_space_controller_vel/joint_velocity_cmd", 10);
    cmd_pub_head = this->create_publisher<std_msgs::msg::Float64MultiArray>("/arm_head_joint_space_controller_vel/joint_velocity_cmd", 10); 
    selected_velocity_pub_ = this->create_publisher<sensor_msgs::msg::JointState>(
        "/triago/qp/selected_joint_velocity", 10);
    haptic_wrench_left_pub_ = this->create_publisher<geometry_msgs::msg::Wrench>("/qp/cbf_haptic_wrench/left", 10);
    haptic_wrench_right_pub_ = this->create_publisher<geometry_msgs::msg::Wrench>("/qp/cbf_haptic_wrench/right", 10);

    slack_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("/qp_debug/slack_scalar", 10);
    lambda_clf_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("/qp_debug/clf_lambdas", 10);
    clf_gamma_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("/qp_debug/clf_gamma", 10);
    manip_info_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("/qp_debug/manip_info", 10);
    real_state_pub_ = this->create_publisher<triago_qp_msgs::msg::QpState>("/qp_debug/ee_real", 10);
    lagrange_cbf_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("/qp_debug/lagrange_cbf_multipliers", 10);
    lagrange_joints_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("/qp_debug/lagrange_joints_multipliers", 10);
    freq_qp_pub_ = this->create_publisher<std_msgs::msg::Float64>("/qp_debug/freq_qp", 10);
    g_head_tracking_debug_publisher = this->create_publisher<std_msgs::msg::Float64MultiArray>(
        "/qp_debug/head_tracking", 10);
    hand_gaze_target_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>(
        "/qp/head_tracking_hand/target", 10);

    if (use_vision_) {
        camera_info_sub_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
            camera_info_topic, rclcpp::SensorDataQoS(), std::bind(&QPControllerNode::cameraInfoCallback, this, std::placeholders::_1));
        
        slack_vis_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("/qp_debug/slack_vision", 10);
        lagrange_vision_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("/qp_debug/lagrange_vision_multipliers", 10);
        vision_cbf_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("/qp/cbf_vision_constraint", 10);
    }

    // Run the same raw-state timer formulation validated by the diagnostic test.
    // JointState callbacks only refresh the measured cache.  The timer may solve
    // twice from one 50 Hz measurement; no prediction or state integration occurs.
    control_timer_ = rclcpp::create_timer(
        this->get_node_base_interface(), this->get_node_timers_interface(),
        this->get_clock(), rclcpp::Duration::from_seconds(1.0 / control_rate_hz_),
        [this]() { this->controlLoop(); });

    // Steady-rate ee_real publisher. The control loop CACHES the latest EE
    // state; this timer delivers it to consumers (especially the real-time Haption
    // feedback loop) at a fixed 100 Hz. It uses a WALL timer -> 100 Hz in BOTH
    // simulation and on real hardware, and lives in its own callback group so a
    // MultiThreadedExecutor can fire it even while a QP solve is in progress.
    ee_pub_cbg_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    ee_pub_timer_ = this->create_wall_timer(
        std::chrono::milliseconds(10),
        std::bind(&QPControllerNode::publishEeState, this),
        ee_pub_cbg_);
}

void QPControllerNode::initCasadiSolver() {
    // --- SYMBOLIC PROBLEM DEFINITION ---
    MX u = MX::sym("u", n_dof_);
    
    // Split into 4 Scalar Slacks (Pos/Rot for Left/Right)
    MX delta_pos_left = MX::sym("delta_pos_left", 1);
    MX delta_rot_left = MX::sym("delta_rot_left", 1);
    MX delta_pos_right = MX::sym("delta_pos_right", 1);
    MX delta_rot_right = MX::sym("delta_rot_right", 1);
    
    MX delta_vis = MX::sym("delta_vis", 2);
    MX delta_head_pos = MX::sym("delta_head_pos", 1);
    MX delta_head_rot = MX::sym("delta_head_rot", 1);
    MX x_opt = vertcat(std::vector<MX>{
        u,
        delta_pos_left, delta_rot_left, delta_pos_right, delta_rot_right,
        delta_vis,
        delta_head_pos, delta_head_rot});

    MX H_cbf_sym = MX::sym("H_cbf", MAX_CBF_CONSTRAINTS, n_dof_); 
    MX d_cbf_sym = MX::sym("d_cbf", MAX_CBF_CONSTRAINTS);
    MX J_clf_sym = MX::sym("J_clf", 12, n_dof_); 
    MX e_clf_sym = MX::sym("e_clf", 12);         
    MX v_des_sym = MX::sym("v_des", 12);

    // Split Lambdas
    MX lambda_pos_left = MX::sym("lambda_pos_left", 1);
    MX lambda_rot_left = MX::sym("lambda_rot_left", 1);
    MX lambda_pos_right = MX::sym("lambda_pos_right", 1);
    MX lambda_rot_right = MX::sym("lambda_rot_right", 1);
    
    MX u_posture_ref = MX::sym("u_posture", n_dof_); 
    MX u_previous_cmd = MX::sym("u_previous", n_dof_); 
    MX A_vis_left_sym = MX::sym("A_vis_left", 1, n_dof_);
    MX b_vis_left_sym = MX::sym("b_vis_left", 1);
    MX A_vis_right_sym = MX::sym("A_vis_right", 1, n_dof_);
    MX b_vis_right_sym = MX::sym("b_vis_right", 1);
    MX q_local_sym = MX::sym("q_local", n_dof_);      
    MX alpha_joints = MX::sym("alpha_joints", 1); 
    MX J_head_clf_sym = MX::sym("J_head_clf", 6, n_dof_);
    MX e_head_clf_sym = MX::sym("e_head_clf", 6);
    MX lambda_head_pos_sym = MX::sym("lambda_head_pos", 1);
    MX lambda_head_rot_sym = MX::sym("lambda_head_rot", 1);
    MX head_tracking_activation_sym = MX::sym("head_tracking_activation", 1);

    // --- 1. Cost Function ---
    std::vector<double> weight_vel_vec(n_dof_, 1.0); 
    for(size_t i = 0; i < head_arm_indices_v_.size(); ++i) {
        weight_vel_vec[i] = 1.0; 
    }
    casadi::MX W_vel = casadi::MX::diag(weight_vel_vec);

    double weight_vel = 5.0;     //5.0
    double weight_posture = 1.0; //1.0
    double weight_damping = 20.0;
    
    // Decoupled Slack Penalties - Lower weight for rotation allows the solver to 
    // sacrifice orientation near singularities to maintain position tracking.
    // Production values validated by the 100 Hz raw-state timer experiment.
    double weight_slack_pos = 10000.0;
    double weight_slack_rot = 5000.0;
    double weight_vis_slack = 100.0;

    MX obj = 0.5 * weight_vel * mtimes(u.T(), mtimes(W_vel, u))  
           + 0.5 * weight_posture * mtimes((u - u_posture_ref).T(), (u - u_posture_ref)) 
           + 0.5 * weight_slack_pos * (pow(delta_pos_left, 2) + pow(delta_pos_right, 2))
           + 0.5 * weight_slack_rot * (pow(delta_rot_left, 2) + pow(delta_rot_right, 2))
           + 0.5 * weight_vis_slack * mtimes(delta_vis.T(), delta_vis)
           + 0.5 * weight_damping * mtimes((u - u_previous_cmd).T(), (u - u_previous_cmd));
    // Large weights keep the optimized slack values small. Motion gentleness is
    // controlled by the head CLF gamma values, not by weakening these penalties.
    obj += 0.5 * g_head_slack_weight_pos * pow(delta_head_pos, 2)
         + 0.5 * g_head_slack_weight_rot * pow(delta_head_rot, 2);
           
    // --- 2. Constraints ---
    std::vector<MX> g; 
    std::vector<double> lbg_values, ubg_values; 
    std::vector<double> lbx_values, ubx_values;
     
    // A. CBF Constraint: H * u <= d  =>  -inf <= H*u <= d
    g.push_back(mtimes(H_cbf_sym, u) - d_cbf_sym); 
    for(int i = 0; i < MAX_CBF_CONSTRAINTS; ++i) {
        lbg_values.push_back(-inf); 
        ubg_values.push_back(0.0); 
    } 

    // B. Split CLF Constraints (4 Independent Scalars)
    
    // Left Arm Slices
    MX e_pos_left = e_clf_sym(casadi::Slice(0, 3));
    MX e_rot_left = e_clf_sym(casadi::Slice(3, 6));
    MX v_des_pos_left = v_des_sym(casadi::Slice(0, 3));
    MX v_des_rot_left = v_des_sym(casadi::Slice(3, 6));
    MX J_pos_left = J_clf_sym(casadi::Slice(0, 3), casadi::Slice(0, n_dof_));
    MX J_rot_left = J_clf_sym(casadi::Slice(3, 6), casadi::Slice(0, n_dof_));

    // Right Arm Slices
    MX e_pos_right = e_clf_sym(casadi::Slice(6, 9));
    MX e_rot_right = e_clf_sym(casadi::Slice(9, 12));
    MX v_des_pos_right = v_des_sym(casadi::Slice(6, 9));
    MX v_des_rot_right = v_des_sym(casadi::Slice(9, 12));
    MX J_pos_right = J_clf_sym(casadi::Slice(6, 9), casadi::Slice(0, n_dof_));
    MX J_rot_right = J_clf_sym(casadi::Slice(9, 12), casadi::Slice(0, n_dof_));

    // ------------------------------------------------------------------
    // CLF rate term: gamma(V)
    //   "constant" : gamma(V) = k1 * V                       (linear rate)
    //   "atan"     : gamma(V) = k1 * atan(k2 * V)            (saturating rate)
    //
    // V depends only on the (parametric) current error e, NOT on the decision
    // variables, so gamma(V) is a constant offset within each constraint and the
    // problem remains a proper QP (affine constraints in u and delta).
    //
    // The outer gain k1 is supplied at runtime through the existing lambda_* symbols
    // (so the parameter vector layout is unchanged); the function type and the inner
    // gain k2 are fixed here at solver-build time from ROS parameters.
    // ------------------------------------------------------------------
    const bool use_atan_gamma = (clf_gamma_type_ == "atan");
    const double k2_pos = clf_k_gamma2_pos_;
    const double k2_rot = clf_k_gamma2_rot_;

    auto gamma_clf = [&](const MX& k1, const MX& V, double k2) -> MX {
        if (use_atan_gamma) {
            return k1 * atan(k2 * V);
        }
        return k1 * V; // constant (linear) rate
    };

    // CLF 1: Left Position
    MX V_pos_left = 0.5 * mtimes(e_pos_left.T(), e_pos_left);
    MX V_dot_pos_left = mtimes(e_pos_left.T(), mtimes(J_pos_left, u) - v_des_pos_left);
    g.push_back(V_dot_pos_left - delta_pos_left + gamma_clf(lambda_pos_left, V_pos_left, k2_pos));
    lbg_values.push_back(-inf); ubg_values.push_back(0.0);

    // CLF 2: Left Rotation
    MX V_rot_left = 0.5 * mtimes(e_rot_left.T(), e_rot_left);
    MX V_dot_rot_left = mtimes(e_rot_left.T(), mtimes(J_rot_left, u) - v_des_rot_left);
    g.push_back(V_dot_rot_left - delta_rot_left + gamma_clf(lambda_rot_left, V_rot_left, k2_rot));
    lbg_values.push_back(-inf); ubg_values.push_back(0.0);

    // CLF 3: Right Position
    MX V_pos_right = 0.5 * mtimes(e_pos_right.T(), e_pos_right);
    MX V_dot_pos_right = mtimes(e_pos_right.T(), mtimes(J_pos_right, u) - v_des_pos_right);
    g.push_back(V_dot_pos_right - delta_pos_right + gamma_clf(lambda_pos_right, V_pos_right, k2_pos));
    lbg_values.push_back(-inf); ubg_values.push_back(0.0);

    // CLF 4: Right Rotation
    MX V_rot_right = 0.5 * mtimes(e_rot_right.T(), e_rot_right);
    MX V_dot_rot_right = mtimes(e_rot_right.T(), mtimes(J_rot_right, u) - v_des_rot_right);
    g.push_back(V_dot_rot_right - delta_rot_right + gamma_clf(lambda_rot_right, V_rot_right, k2_rot));
    lbg_values.push_back(-inf); ubg_values.push_back(0.0);

    // C. Vision CBF Constraints
    g.push_back(-mtimes(A_vis_left_sym, u) + b_vis_left_sym - delta_vis(0));
    lbg_values.push_back(-inf);
    ubg_values.push_back(0.0);

    g.push_back(-mtimes(A_vis_right_sym, u) + b_vis_right_sym - delta_vis(1));
    lbg_values.push_back(-inf);
    ubg_values.push_back(0.0);

    // D. Joint Limits constraints (CBF Style: h_dot > -alpha*h)
    for (int i = 0; i < n_dof_; ++i) {
        MX h_val = (q_max_lims_[i] - q_local_sym(i)) * (q_local_sym(i) - q_min_lims_[i]);
        MX h_dot = (q_max_lims_[i] - 2*q_local_sym(i) + q_min_lims_[i]) * u(i);
        MX joint_limit_constraint = -h_dot - alpha_joints * h_val;
        g.push_back(joint_limit_constraint);
        lbg_values.push_back(-inf);
        ubg_values.push_back(0.0);
        
        lbx_values.push_back(-v_max_lims_[i]); 
        ubx_values.push_back(v_max_lims_[i]);  
    }

    // E. Camera optical-frame CLFs. Error convention matches the hand
    // CLFs: current minus desired, so V_dot = e^T J u for a static target.
    MX e_head_pos = e_head_clf_sym(casadi::Slice(0, 3));
    MX e_head_rot = e_head_clf_sym(casadi::Slice(3, 6));
    MX J_head_pos = J_head_clf_sym(
        casadi::Slice(0, 3), casadi::Slice(0, n_dof_));
    MX J_head_rot = J_head_clf_sym(
        casadi::Slice(3, 6), casadi::Slice(0, n_dof_));

    MX V_head_pos = 0.5 * mtimes(e_head_pos.T(), e_head_pos);
    MX V_dot_head_pos = mtimes(e_head_pos.T(), mtimes(J_head_pos, u));
    g.push_back(
        head_tracking_activation_sym *
            (V_dot_head_pos +
             gamma_clf(lambda_head_pos_sym, V_head_pos, clf_k_gamma2_pos_))
        - delta_head_pos);
    lbg_values.push_back(-inf);
    ubg_values.push_back(0.0);

    MX V_head_rot = 0.5 * mtimes(e_head_rot.T(), e_head_rot);
    MX V_dot_head_rot = mtimes(e_head_rot.T(), mtimes(J_head_rot, u));
    g.push_back(
        head_tracking_activation_sym *
            (V_dot_head_rot +
             gamma_clf(lambda_head_rot_sym, V_head_rot, clf_k_gamma2_rot_))
        - delta_head_rot);
    lbg_values.push_back(-inf);
    ubg_values.push_back(0.0);

    // Bounds for 4 CLF slacks (delta >= 0)
    for(int i = 0; i < 4; ++i) {
        lbx_values.push_back(0.0); 
        ubx_values.push_back(inf); 
    }

    // Bounds for 2 vision CBF slacks (delta_vis >= 0)
    for (int i = 0; i < delta_vis.numel(); ++i) {
        lbx_values.push_back(0.0); 
        ubx_values.push_back(inf);
    }

    // Bounds for the two head CLF slacks.
    lbx_values.push_back(0.0);
    ubx_values.push_back(inf);
    lbx_values.push_back(0.0);
    ubx_values.push_back(inf);

    // --- 3. QP Solver ---
    MXDict qp = {{"x", x_opt}, {"f", obj}, {"g", vertcat(g)}, 
                 {"p", vertcat(std::vector<MX>{
                       reshape(H_cbf_sym, MAX_CBF_CONSTRAINTS*n_dof_, 1), 
                       d_cbf_sym, 
                       reshape(J_clf_sym, 12*n_dof_, 1),  
                       e_clf_sym, 
                       v_des_sym, 
                       lambda_pos_left,
                       lambda_rot_left,
                       lambda_pos_right,
                       lambda_rot_right,
                       u_posture_ref,   
                       u_previous_cmd,
                       reshape(J_head_clf_sym, 6*n_dof_, 1),
                       e_head_clf_sym,
                       lambda_head_pos_sym,
                       lambda_head_rot_sym,
                       head_tracking_activation_sym,
                       reshape(A_vis_left_sym, n_dof_, 1),
                       b_vis_left_sym,
                       reshape(A_vis_right_sym, n_dof_, 1),
                       b_vis_right_sym,
                       q_local_sym,
                       alpha_joints
                     })}
                };
       
    Dict opts;
    opts["print_time"] = false;
    opts["error_on_fail"] = false;
    opts["osqp"] = Dict{
        {"verbose", false},
        {"eps_abs", 1e-5},
        {"eps_rel", 1e-5},
        {"max_iter", 4000},
        {"polish", true},
        {"adaptive_rho", true}
    };

    solver_ = qpsol("solver", "osqp", qp, opts);


    args_["lbg"] = lbg_values;
    args_["ubg"] = ubg_values;
    args_["lbx"] = lbx_values;
    args_["ubx"] = ubx_values;    
    
    J_left_full_.resize(6, model_.nv);
    J_right_full_.resize(6, model_.nv);
    J_head_full_.resize(6, model_.nv);
    J_tot_.resize(12, n_dof_);
    
    J_head_optical_local_ = Eigen::MatrixXd::Zero(6, model_.nv);
    J_head_optical_local_red_ = Eigen::MatrixXd::Zero(6, n_dof_);
    J_left_red_ = Eigen::MatrixXd::Zero(6, n_dof_);
    J_right_red_ = Eigen::MatrixXd::Zero(6, n_dof_);
    
    R_block_base_to_opt_ = Eigen::MatrixXd::Zero(6, 6);
    A_vis_left_joint = Eigen::MatrixXd::Zero(1, n_dof_);
    A_vis_right_joint = Eigen::MatrixXd::Zero(1, n_dof_);


    // ==============================================================================
    // SYMBOLIC MANIPULABILITY GRADIENT (Pinocchio-CasADi Bridge)
    // ==============================================================================
    
    // 1. Cast the Pinocchio model to CasADi Symbolic (SX)
    typedef casadi::SX ADS;
    typedef pinocchio::ModelTpl<ADS> ADModel;
    typedef pinocchio::DataTpl<ADS> ADData;
    typedef ADModel::ConfigVectorType ConfigVectorAD;

    ADModel ad_model = model_.cast<ADS>();
    ADData ad_data(ad_model);

    casadi::SX q_sx = casadi::SX::sym("q_sym", ad_model.nq);
    
    // Map the raw casadi::SX expression vector into Pinocchio's expected Eigen container
    ConfigVectorAD q_ad(ad_model.nq);
    for (Eigen::DenseIndex k = 0; k < ad_model.nq; ++k) {
        q_ad[k] = q_sx(k);
    }

    // Correctly call the pass using the Eigen container
    pinocchio::computeJointJacobians(ad_model, ad_data, q_ad);
    pinocchio::updateFramePlacements(ad_model, ad_data);

    // 2. Build Symbolic Manipulability for LEFT Arm (7-DOF)
    Eigen::Matrix<casadi::SX, 6, Eigen::Dynamic> J_left_full_ad(6, ad_model.nv);
    J_left_full_ad.setZero();
    pinocchio::getFrameJacobian(ad_model, ad_data, ee_left_id_, pinocchio::LOCAL_WORLD_ALIGNED, J_left_full_ad);
    
    casadi::SX J_left_red = casadi::SX::zeros(6, left_arm_indices_v_.size());
    for (size_t i = 0; i < 6; ++i) {
        for (size_t j = 0; j < left_arm_indices_v_.size(); ++j) {
            J_left_red(i, j) = J_left_full_ad(i, left_arm_indices_v_[j]);
        }
    }
    
    // Add 1e-9 inside the determinant to prevent infinite gradients at exact singularities
    casadi::SX det_left_sx = det(mtimes(J_left_red, J_left_red.T())) + 1e-9;
    casadi::SX w_left_sx = sqrt(det_left_sx);
    casadi::SX grad_w_left_sx = jacobian(w_left_sx, q_sx); // Analytical Gradient!

    // 3. Build Symbolic Manipulability for RIGHT Arm (7-DOF)
    Eigen::Matrix<casadi::SX, 6, Eigen::Dynamic> J_right_full_ad(6, ad_model.nv);
    J_right_full_ad.setZero();
    pinocchio::getFrameJacobian(ad_model, ad_data, ee_right_id_, pinocchio::LOCAL_WORLD_ALIGNED, J_right_full_ad);
    
    casadi::SX J_right_red = casadi::SX::zeros(6, right_arm_indices_v_.size());
    for (size_t i = 0; i < 6; ++i) {
        for (size_t j = 0; j < right_arm_indices_v_.size(); ++j) {
            J_right_red(i, j) = J_right_full_ad(i, right_arm_indices_v_[j]);
        }
    }
    
    casadi::SX det_right_sx = det(mtimes(J_right_red, J_right_red.T())) + 1e-9;
    casadi::SX w_right_sx = sqrt(det_right_sx);
    casadi::SX grad_w_right_sx = jacobian(w_right_sx, q_sx); // Analytical Gradient!

    // 4. Compile into a single callable function
    manip_grad_func_ = casadi::Function("manip_grad", {q_sx}, {grad_w_left_sx, grad_w_right_sx});
    
    RCLCPP_INFO(this->get_logger(), "Analytical Manipulability Functions built successfully.");

}

void QPControllerNode::controlLoop() {
    // Measure loop timing on the ROS clock so dt_loop and the reported frequency
    // reflect SIMULATION time (locked to /clock) rather than wall time. With
    // use_sim_time=true, a wall-clock dt would report ~100 Hz even when the sim
    // is only advancing at RTF (e.g. 0.5) -> masking the real command cadence.
    static rclcpp::Time last_loop_time = this->now();
    rclcpp::Time current_loop_time = this->now();
    double dt_loop = (current_loop_time - last_loop_time).seconds();
    last_loop_time = current_loop_time;

    if (dt_loop > 0.0) {
        std_msgs::msg::Float64 freq_msg;
        freq_msg.data = 1.0 / dt_loop;
        freq_qp_pub_->publish(freq_msg);
    }

    if (!solver_initialized_ ||!state_received_ || !cbf_received_  || !urdf_received_ ) return;

    // If no new /joint_states sample has arrived since the last solve, this
    // timer tick fired again before Gazebo's clock actually advanced (normal
    // whenever the simulation's real-time factor drops below 1). Re-solving
    // now would hand the QP an identical problem but warm-start it from its
    // own previous output, which is what produces the alternating head/arm
    // command tick despite nothing about the robot having changed. Skip and
    // let the last published command stand.
    const uint64_t seq_now = joint_state_seq_.load(std::memory_order_relaxed);
    if (seq_now == last_solved_joint_state_seq_) return;
    last_solved_joint_state_seq_ = seq_now;

    Eigen::VectorXd q_local;
    Eigen::VectorXd v_local;

    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        q_local = q_current_; 
        v_local = v_current_;
    }

    if (u_prev_cmd_.size()!=n_dof_) {
        u_prev_cmd_ = Eigen::VectorXd::Zero(n_dof_);
    }
    
    auto start_time = std::chrono::steady_clock::now();

    // 1. Update Kinematics (Pinocchio)
    pinocchio::forwardKinematics(model_, data_, q_local, v_local);
    pinocchio::updateFramePlacements(model_, data_);
    pinocchio::computeJointJacobians(model_, data_, q_local);

    // 2. Calculate Error and Jacobian for CLF 
    Eigen::VectorXd pose_curr(12);      
    Eigen::VectorXd target_pose(12);    
    Eigen::VectorXd error_vec(12);      
    Eigen::VectorXd twist_des(12);      
    
    {
        std::lock_guard<std::mutex> lock(state_mutex_); 
        pos_left_curr_ = data_.oMf[ee_left_id_].translation();
        pos_right_curr_ = data_.oMf[ee_right_id_].translation();
        R_left_curr_ = data_.oMf[ee_left_id_].rotation();
        R_right_curr_ = data_.oMf[ee_right_id_].rotation();

        Eigen::Vector3d ypr_left = R_left_curr_.eulerAngles(2, 1, 0);
        Eigen::Vector3d rpy_left_curr(ypr_left(2), ypr_left(1), ypr_left(0));
        Eigen::Vector3d ypr_right = R_right_curr_.eulerAngles(2, 1, 0);
        Eigen::Vector3d rpy_right_curr(ypr_right(2), ypr_right(1), ypr_right(0));
        
        pose_curr << pos_left_curr_, rpy_left_curr, pos_right_curr_, rpy_right_curr;
        
        if (!target_left_received_) {
            target_pos_left_ = pos_left_curr_;
            target_rot_left_ = rpy_left_curr;
            R_des_left_ = R_left_curr_;
            v_des_left_.setZero();
            w_des_left_.setZero();
            target_left_received_ = true;
        } 
        
        if (!target_right_received_) {
            target_pos_right_ = pos_right_curr_;
            target_rot_right_ = rpy_right_curr;
            R_des_right_ = R_right_curr_;
            v_des_right_.setZero();
            w_des_right_.setZero();
            target_right_received_= true;
        }
        
        pos_err_left_ = pos_left_curr_ - target_pos_left_;
        pos_err_right_ = pos_right_curr_ - target_pos_right_;
        rot_err_left_ = pinocchio::log3(R_left_curr_ * R_des_left_.transpose());
        rot_err_right_ = pinocchio::log3(R_right_curr_ * R_des_right_.transpose());
        
        target_pose << target_pos_left_, target_rot_left_, target_pos_right_, target_rot_right_;
        error_vec << pos_err_left_, rot_err_left_, pos_err_right_, rot_err_right_;
        twist_des << v_des_left_, w_des_left_, v_des_right_, w_des_right_;
    } 
    
    Eigen::VectorXd current_error;
    current_error= Eigen::VectorXd::Zero(error_vec.size());

    // ==============================================================================
    // ERROR SATURATION (Hyperbolic Tangent)
    // Smoothly caps the error to prevent the CLF from demanding unachievable speeds
    // ==============================================================================
    double eps_err = eps_err_; // Saturation threshold (ROS param 'eps_err')

    for (int i = 0; i < current_error.size(); ++i) {
            current_error(i) = std::tanh(error_vec(i) / eps_err) * eps_err;        
    }


    J_left_full_.setZero();
    pinocchio::getFrameJacobian(model_, data_, ee_left_id_, pinocchio::LOCAL_WORLD_ALIGNED, J_left_full_);
    J_right_full_.setZero();
    pinocchio::getFrameJacobian(model_, data_, ee_right_id_, pinocchio::LOCAL_WORLD_ALIGNED, J_right_full_);
    J_head_full_.setZero();
    pinocchio::getFrameJacobian(model_, data_, ee_opt_id_, pinocchio::LOCAL_WORLD_ALIGNED, J_head_full_);
    J_tot_.setZero();

    for (size_t i = 0; i < left_arm_indices_v_.size(); ++i) {
        int idx_v = left_arm_indices_v_[i];
            J_tot_.block(0, i + left_col_offset_, 6, 1) = J_left_full_.col(idx_v);
    }
    for (size_t i = 0; i < right_arm_indices_v_.size(); ++i) {
        int idx_v = right_arm_indices_v_[i];
           J_tot_.block(6, i + right_col_offset_, 6, 1) = J_right_full_.col(idx_v);
    }

    int num_left_joints = left_arm_indices_v_.size();
    int num_right_joints = right_arm_indices_v_.size();
    
    Eigen::MatrixXd J_left_active = J_tot_.block(0, left_col_offset_, 6, num_left_joints);
    Eigen::MatrixXd J_right_active = J_tot_.block(6, right_col_offset_, 6, num_right_joints);

    // ==============================================================================
    // [NULL-SPACE MANIPULABILITY GRADIENT]
    // ==============================================================================
    double damping_factor = 0.01;
    Eigen::MatrixXd J_J_T = J_tot_ * J_tot_.transpose();
    Eigen::MatrixXd identity = Eigen::MatrixXd::Identity(J_tot_.rows(), J_tot_.rows());
    
    Eigen::MatrixXd J_pinv_damped = J_tot_.transpose() * (J_J_T + (damping_factor * damping_factor) * identity).inverse();
    Eigen::MatrixXd NullSpaceProjector = Eigen::MatrixXd::Identity(n_dof_, n_dof_) - J_pinv_damped * J_tot_;

    Eigen::VectorXd u_ref_null = Eigen::VectorXd::Zero(n_dof_);
    Eigen::VectorXd q_manip_ref = Eigen::VectorXd::Zero(n_dof_);

    const double k_manip = 0.0;
    
    double w_left = std::sqrt(std::max(0.0, (J_left_active * J_left_active.transpose()).determinant()));
    double w_right = std::sqrt(std::max(0.0, (J_right_active * J_right_active.transpose()).determinant()));

    Eigen::VectorXd grad_w_left = Eigen::VectorXd::Zero(left_arm_indices_v_.size());
    Eigen::VectorXd grad_w_right = Eigen::VectorXd::Zero(right_arm_indices_v_.size());

    // Provide current configuration to the symbolic function
    std::vector<double> q_vec(q_local.data(), q_local.data() + q_local.size());
    std::vector<casadi::DM> arg = {casadi::DM(q_vec)};
    std::vector<casadi::DM> res = manip_grad_func_(arg); // Evaluates both gradients instantly

    std::vector<double> grad_left_res = std::vector<double>(res[0]);
    std::vector<double> grad_right_res = std::vector<double>(res[1]);

    // Extract only the relevant joint indices for each arm
    for (size_t i = 0; i < left_arm_indices_v_.size(); ++i) {
        grad_w_left(i) = grad_left_res[joint_q_indices_[left_col_offset_ + i]];
    }
    for (size_t i = 0; i < right_arm_indices_v_.size(); ++i) {
        grad_w_right(i) = grad_right_res[joint_q_indices_[right_col_offset_ + i]];
    }


    q_manip_ref.segment(left_col_offset_, left_arm_indices_v_.size()) = grad_w_left;
    q_manip_ref.segment(right_col_offset_, right_arm_indices_v_.size()) = grad_w_right;

    u_ref_null = NullSpaceProjector * k_manip * q_manip_ref; 
   
    // Restore Original State
    pinocchio::computeJointJacobians(model_, data_, q_local);
    pinocchio::updateFramePlacements(model_, data_);

    // ======================================================================
    // CAMERA OPTICAL-FRAME CLF TRACKING
    // ======================================================================
    const bool explorer_owns_head = explorerOwnsHead();
    const bool head_tracking_active = headTrackingActive();
    Eigen::MatrixXd J_head_clf = Eigen::MatrixXd::Zero(6, n_dof_);
    Eigen::VectorXd e_head_clf = Eigen::VectorXd::Zero(6);
    double head_tracking_activation = 0.0;
    double head_position_error_norm = 0.0;
    double head_orientation_error_norm = 0.0;
    // Only true on ticks where the autonomous hand-gaze branch below actually
    // computes a target; gates the /qp/head_tracking_hand/target publish so the
    // topic doesn't emit a stale target while explorer-driven tracking is active.
    hand_gaze_target_valid_ = false;

    if (head_tracking_active) {
        Eigen::Vector3d target_position;
        Eigen::Matrix3d target_rotation;
        {
            std::lock_guard<std::mutex> lock(g_head_target_mutex);
            target_position = g_head_target_position;
            target_rotation = g_head_target_rotation;
        }

        Eigen::MatrixXd J_head_full = Eigen::MatrixXd::Zero(6, model_.nv);
        pinocchio::getFrameJacobian(
            model_, data_, ee_opt_id_, pinocchio::LOCAL_WORLD_ALIGNED, J_head_full);
        for (size_t i = 0; i < head_arm_indices_v_.size(); ++i) {
            J_head_clf.col(i) = J_head_full.col(head_arm_indices_v_[i]);
        }

        const Eigen::Vector3d current_position = data_.oMf[ee_opt_id_].translation();
        const Eigen::Matrix3d current_rotation = data_.oMf[ee_opt_id_].rotation();
        const Eigen::Vector3d raw_position_error =
            current_position - target_position;
        const Eigen::Vector3d raw_orientation_error =
            pinocchio::log3(current_rotation * target_rotation.transpose());

        head_position_error_norm = raw_position_error.norm();
        head_orientation_error_norm = raw_orientation_error.norm();
        e_head_clf.head<3>() = saturateError(
            raw_position_error, g_head_position_error_saturation);
        e_head_clf.tail<3>() = saturateError(
            raw_orientation_error, g_head_orientation_error_saturation);
        head_tracking_activation = 1.0;
    } else if (!explorer_owns_head) {
        // No one else owns the head: actively track the currently
        // teleoperated hand, keeping it centered in the image at a fixed
        // standoff distance. Soft (CLF) objective - the FOV vision-CBF
        // below still runs concurrently as the hard safety backstop.
        const pinocchio::FrameIndex active_ee_id =
            (active_arm_ == "Left") ? ee_left_id_ : ee_right_id_;

        Eigen::MatrixXd J_head_full = Eigen::MatrixXd::Zero(6, model_.nv);
        pinocchio::getFrameJacobian(
            model_, data_, ee_opt_id_, pinocchio::LOCAL_WORLD_ALIGNED, J_head_full);
        for (size_t i = 0; i < head_arm_indices_v_.size(); ++i) {
            J_head_clf.col(i) = J_head_full.col(head_arm_indices_v_[i]);
        }

        const Eigen::Vector3d current_position = data_.oMf[ee_opt_id_].translation();
        const Eigen::Matrix3d current_rotation = data_.oMf[ee_opt_id_].rotation();
        const Eigen::Vector3d hand_position = data_.oMf[active_ee_id].translation();

        Eigen::Vector3d gaze_direction = hand_position - current_position;
        const double gaze_distance = gaze_direction.norm();
        Eigen::Vector3d target_position = hand_position;
        if (gaze_distance > 1.0e-9) {
            gaze_direction /= gaze_distance;
            target_position = hand_position - hand_tracking_distance_m_ * gaze_direction;
        }
        // Read live (not cached at configure time) so hand_tracking_world_up
        // can be recalibrated with `ros2 param set /qp_controller_node
        // hand_tracking_world_up "[x,y,z]"` while watching the RViz camera
        // feed -- the recovery check just below adopts a changed value as
        // soon as it's safe to, without needing a relaunch.
        {
            const auto raw = this->get_parameter("hand_tracking_world_up").as_double_array();
            if (raw.size() == 3) {
                const Eigen::Vector3d candidate(raw[0], raw[1], raw[2]);
                const double candidate_norm = candidate.norm();
                if (candidate_norm > 1.0e-6) {
                    hand_tracking_world_up_ = candidate / candidate_norm;
                }
            }
        }
        // Keep the image aligned with the environment rather than the
        // gripper: the "up" vector fed to the look-at rotation is, by
        // construction, exactly the vector whose in-image projection becomes
        // the vertical (optical Y) axis. head_gaze_up_ persists across
        // cycles on purpose -- lookAtOpticalRotation()'s own hysteresis
        // (only swapping to a fallback axis once gaze gets within ~11 deg of
        // the CURRENT up, at |dot|>0.98) is what prevents a ~90 deg
        // discontinuous image jump (jiggle) every tick the gaze hovers near
        // that threshold; unconditionally reseeding every cycle defeats it.
        //
        // The one thing plain persistence gets wrong is recovery: after a
        // single near-vertical gaze tick (e.g. looking straight down during
        // tuck at startup) swaps head_gaze_up_ to the fallback axis, nothing
        // ever moved it back, stranding every later frame on that fallback
        // even once gaze was nowhere near vertical. Fix that with a second,
        // looser threshold (0.9 vs lookAtOpticalRotation's 0.98) purely for
        // recovering to the canonical axis -- a Schmitt trigger, so the two
        // thresholds never fight and can't flip-flop tick to tick.
        if (gaze_distance > 1.0e-9 &&
            !head_gaze_up_.isApprox(hand_tracking_world_up_, 1e-9) &&
            std::abs(gaze_direction.dot(hand_tracking_world_up_)) < 0.9) {
            head_gaze_up_ = hand_tracking_world_up_;
        }
        const Eigen::Matrix3d target_rotation =
            lookAtOpticalRotation(current_position, hand_position, head_gaze_up_);

        hand_gaze_target_position_ = target_position;
        hand_gaze_target_rotation_ = target_rotation;
        hand_gaze_target_valid_ = true;

        const Eigen::Vector3d raw_position_error = current_position - target_position;
        const Eigen::Vector3d raw_orientation_error =
            pinocchio::log3(current_rotation * target_rotation.transpose());

        head_position_error_norm = raw_position_error.norm();
        head_orientation_error_norm = raw_orientation_error.norm();
        e_head_clf.head<3>() = saturateError(
            raw_position_error, g_head_position_error_saturation);
        e_head_clf.tail<3>() = saturateError(
            raw_orientation_error, g_head_orientation_error_saturation);
        head_tracking_activation = 1.0;
    }

    // ==============================================================================
    // VISION CONSTRAINT COMPUTATION
    // ==============================================================================
    if (use_vision_ && camera_info_received_ && !head_tracking_active) {
        J_head_optical_local_.setZero();
        J_head_optical_local_red_.setZero();
        J_left_red_.setZero();
        J_right_red_.setZero();
        A_vis_left_joint.setZero();
        A_vis_right_joint.setZero();
        b_vis_left_active = 0.0;
        b_vis_right_active = 0.0;

        pinocchio::getFrameJacobian(model_, data_, ee_opt_id_, pinocchio::LOCAL, J_head_optical_local_);

        for (size_t i = 0; i < head_arm_indices_v_.size(); ++i) J_head_optical_local_red_.col(i) = J_head_optical_local_.col(head_arm_indices_v_[i]);
        for (size_t i = 0; i < left_arm_indices_v_.size(); ++i)  J_left_red_.col(left_col_offset_ + i) = J_left_full_.col(left_arm_indices_v_[i]);
        for (size_t i = 0; i < right_arm_indices_v_.size(); ++i) J_right_red_.col(right_col_offset_ + i) = J_right_full_.col(right_arm_indices_v_[i]);

        Eigen::Matrix3d R_base_to_opt = data_.oMf[ee_opt_id_].rotation().transpose();
        R_block_base_to_opt_.block<3,3>(0,0) = R_base_to_opt;
        R_block_base_to_opt_.block<3,3>(3,3) = R_base_to_opt;

        Eigen::VectorXd v_left_red = Eigen::VectorXd::Zero(n_dof_);
        Eigen::VectorXd v_right_red = Eigen::VectorXd::Zero(n_dof_);
        for(size_t i = 0; i < left_arm_indices_v_.size(); ++i) v_left_red(left_col_offset_ + i) = v_local(left_arm_indices_v_[i]);
        for(size_t i = 0; i < right_arm_indices_v_.size(); ++i) v_right_red(right_col_offset_ + i) = v_local(right_arm_indices_v_[i]);

        // The Haption desktop device teleoperates one arm at a time, so only the
        // currently active arm needs to stay in the camera's field of view; the
        // idle arm's vision-CBF row is left vacuous (zero A and b), same as the
        // "vision fully inactive" branch below.
        if (active_arm_ == "Left") {
            computeVisionConstraint("Left", ee_left_id_, J_left_red_, v_left_red, A_vis_left_joint, b_vis_left_active);
            A_vis_right_joint.setZero();
            b_vis_right_active = 0.0;
            h_val_right_ = 0.0;
        } else {
            computeVisionConstraint("Right", ee_right_id_, J_right_red_, v_right_red, A_vis_right_joint, b_vis_right_active);
            A_vis_left_joint.setZero();
            b_vis_left_active = 0.0;
            h_val_left_ = 0.0;
        }
    } else {
        if (use_vision_ && !head_tracking_active && !camera_info_received_) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                "[VISION DEBUG] Camera info NOT received. Vision constraints inactive!");
        }
        // Zero A and b make both soft vision-CBF rows vacuous. This is mandatory
        // whenever the head CLF activation is one, including viewpoint settling.
        A_vis_left_joint.setZero();
        A_vis_right_joint.setZero();
        b_vis_left_active = 0.0;
        b_vis_right_active = 0.0;
    }

    // Split Lambdas (outer gain k1 of the CLF gamma function).
    // For "constant" mode this is the linear rate k_gamma; for "atan" mode it is
    // the outer gain k_gamma1 (rate ceiling = k1 * pi/2). Left/Right share the same
    // gains by type (position vs rotation), matching the symmetric tuning.
    const bool atan_mode = (clf_gamma_type_ == "atan");
    double k1_pos = atan_mode ? clf_k_gamma1_pos_ : clf_k_gamma_pos_;
    double k1_rot = atan_mode ? clf_k_gamma1_rot_ : clf_k_gamma_rot_;

    double lambda_pos_left  = k1_pos;
    double lambda_rot_left  = k1_rot;
    double lambda_pos_right = k1_pos;
    double lambda_rot_right = k1_rot;

    // ==============================================================================
    // PREPARE INPUT FOR CASADI
    // ==============================================================================
    std::vector<double> p_values;
    
    // A. CBF Params
    Eigen::MatrixXd H_padded = Eigen::MatrixXd::Zero(MAX_CBF_CONSTRAINTS, n_dof_);
    Eigen::VectorXd d_padded = Eigen::VectorXd::Constant(MAX_CBF_CONSTRAINTS, 10); 

    int current_cbf_rows = std::min((int)Hb_cbf_.rows(), MAX_CBF_CONSTRAINTS);
    if (current_cbf_rows > 0) {
        H_padded.topRows(current_cbf_rows) = Hb_cbf_.topRows(current_cbf_rows);
        d_padded.head(current_cbf_rows) = db_cbf_.head(current_cbf_rows);
    }

    for (int c = 0; c < n_dof_; ++c) {
        for (int r = 0; r < MAX_CBF_CONSTRAINTS; ++r) {
            p_values.push_back(H_padded(r, c));
        }
    }
    for (int r = 0; r < MAX_CBF_CONSTRAINTS; ++r) {
        p_values.push_back(d_padded(r));
    }

    // B. CLF Params
    for(int c=0; c<n_dof_; ++c) 
        for(int r=0; r<12; ++r) 
             p_values.push_back(J_tot_(r, c));
    
    for(int i=0; i<current_error.size(); ++i) 
        p_values.push_back(current_error(i));

    for (int i=0; i<twist_des.size(); ++i)
        p_values.push_back(twist_des(i));   

    p_values.push_back(lambda_pos_left);  
    p_values.push_back(lambda_rot_left); 
    p_values.push_back(lambda_pos_right);  
    p_values.push_back(lambda_rot_right); 

    // C. Null-Space Posture Reference
    for (int i=0; i<n_dof_; ++i) { 
        p_values.push_back(u_ref_null(i)); 
    }

    // D. Previous Command
    for (int i=0; i<n_dof_; ++i) { 
        p_values.push_back(u_prev_cmd_(i)); 
    }

    // E. Head CLF parameters (column-major Jacobian).
    for (int c = 0; c < n_dof_; ++c) {
        for (int r = 0; r < 6; ++r) {
            p_values.push_back(J_head_clf(r, c));
        }
    }
    for (int i = 0; i < 6; ++i) p_values.push_back(e_head_clf(i));
    p_values.push_back(g_head_clf_gamma_pos);
    p_values.push_back(g_head_clf_gamma_rot);
    p_values.push_back(head_tracking_activation);

    RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
        "Head CLF: active=%.0f pos_err=%.4f m rot_err=%.4f rad; vision CBF=%s",
        head_tracking_activation, head_position_error_norm,
        head_orientation_error_norm,
        (use_vision_ && camera_info_received_ && !head_tracking_active)
            ? "ACTIVE" : "INACTIVE");

    // E. Vision CBF Params
    for(int i=0; i<n_dof_; ++i) p_values.push_back(A_vis_left_joint(0, i));
    p_values.push_back(b_vis_left_active);

    for(int i=0; i<n_dof_; ++i) p_values.push_back(A_vis_right_joint(0, i));
    p_values.push_back(b_vis_right_active);

    // F. Joint Limit Constraint Params
    for(int i=0; i<n_dof_; ++i) p_values.push_back(q_local[joint_q_indices_[i]]);
    p_values.push_back(0.5);

    // 4. Solve
    try {
        args_["p"] = p_values;
        if (!prev_x_opt_.empty()) {
            args_["x0"] = prev_x_opt_;       
            args_["lam_g0"] = prev_lam_g_;   
            args_["lam_x0"] = prev_lam_x_;  
        }
        
        res_ = solver_(args_);
        prev_x_opt_ = std::vector<double>(res_["x"]);
        prev_lam_g_ = std::vector<double>(res_["lam_g"]);
        prev_lam_x_ = std::vector<double>(res_["lam_x"]);
        casadi::Dict stats = solver_.stats();
        std::string return_status = stats["return_status"];

        if (return_status != "solved" && return_status != "solver inaccurate") { 
            RCLCPP_ERROR_THROTTLE(this->get_logger(), *this->get_clock(), 1000, 
                "QP Solver failed! Status: %s. EMERGENCY STOP!", return_status.c_str());
            
            std_msgs::msg::Float64MultiArray stop_msg_head, stop_msg_left, stop_msg_right;
            stop_msg_head.data.assign(head_arm_indices_v_.size(), 0.0);
            stop_msg_left.data.assign(left_arm_indices_v_.size(), 0.0);
            stop_msg_right.data.assign(right_arm_indices_v_.size(), 0.0);
            cmd_pub_head->publish(stop_msg_head);
            cmd_pub_left->publish(stop_msg_left);
            cmd_pub_right->publish(stop_msg_right);
            return;
        }

        RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000, 
        "QP Solver solved successfully! Status: %s", return_status.c_str());
        
        // 5. Extract Results
        std::vector<double> sol = std::vector<double>(res_["x"]);
        Eigen::VectorXd u_cmd(n_dof_);
        for(int i=0; i<n_dof_; ++i) u_cmd(i) = sol[i];
        
        // 6. Publish Command        
        std_msgs::msg::Float64MultiArray cmd_msg_left, cmd_msg_right, cmd_msg_head;
        
        if (!u_cmd.allFinite()) {
            RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 500,
                "NaN/Inf in u_cmd — emergency stop, resetting warm start.");

            cmd_msg_head.data.assign(head_arm_indices_v_.size(), 0.0);
            cmd_msg_left.data.assign(left_arm_indices_v_.size(), 0.0);
            cmd_msg_right.data.assign(right_arm_indices_v_.size(), 0.0);

            cmd_pub_head->publish(cmd_msg_head);
            cmd_pub_left->publish(cmd_msg_left);
            cmd_pub_right->publish(cmd_msg_right);

            // Reset warm start — without this, the cascade continues
            prev_x_opt_.clear();
            prev_lam_g_.clear();
            prev_lam_x_.clear();
            // Do NOT update u_prev_cmd_
            return;
        }

        // ==============================================================================
        // HARD SAFETY GATE: never publish a command that violates the CBF constraints.
        // Even though the QP encodes H*u <= d as a hard constraint, a "solver inaccurate"
        // return or a numerical issue can yield a command that breaches the barrier.
        // In that case we brake (zero velocity) rather than execute an unsafe command.
        // Uses the SAME H_padded/d_padded snapshot that was sent to the solver this tick.
        // ==============================================================================
        if (cbf_safety_gate_ && current_cbf_rows > 0) {
            Eigen::VectorXd cbf_eval = H_padded.topRows(current_cbf_rows) * u_cmd;
            double max_violation = (cbf_eval - d_padded.head(current_cbf_rows)).maxCoeff();
            if (max_violation > cbf_violation_tol_) {
                RCLCPP_ERROR_THROTTLE(this->get_logger(), *this->get_clock(), 500,
                    "SAFETY GATE: QP solution violates CBF by %.4f (tol %.4f). Emergency brake.",
                    max_violation, cbf_violation_tol_);
                std_msgs::msg::Float64MultiArray stop_head, stop_left, stop_right;
                stop_head.data.assign(head_arm_indices_v_.size(), 0.0);
                stop_left.data.assign(left_arm_indices_v_.size(), 0.0);
                stop_right.data.assign(right_arm_indices_v_.size(), 0.0);
                cmd_pub_head->publish(stop_head);
                cmd_pub_left->publish(stop_left);
                cmd_pub_right->publish(stop_right);
                u_prev_cmd_.setZero();
                prev_x_opt_.clear();
                prev_lam_g_.clear();
                prev_lam_x_.clear();
                return;
            }
        }

        for(int i=0; i < (int)head_arm_indices_v_.size(); ++i) cmd_msg_head.data.push_back(u_cmd(i));
        for(int i=0; i < (int)left_arm_indices_v_.size(); ++i) cmd_msg_left.data.push_back(u_cmd(i + left_col_offset_));
        for(int i=0; i < (int)right_arm_indices_v_.size(); ++i) cmd_msg_right.data.push_back(u_cmd(i + right_col_offset_));

        cmd_pub_head->publish(cmd_msg_head);
        cmd_pub_left->publish(cmd_msg_left);
        cmd_pub_right->publish(cmd_msg_right);

        u_prev_cmd_ = u_cmd;  

        auto end_time = std::chrono::steady_clock::now();   
        std::chrono::duration<double> elapsed_compute = end_time - start_time;
        
        const double VEL_TOLERANCE = 0.08;  
        const double ERROR_TOLERANCE = 1e-3; 
        const int STABLE_TICKS_REQUIRED = 40; 
        
        static int stable_ticks = 0;
        
        double u_norm = u_cmd.norm();
        double current_error_norm = current_error.norm();
        double v_current_norm = v_local.norm();
        
        // Extract 4 CLF slacks
        Eigen::VectorXd current_slack(4);
        current_slack(0) = sol[n_dof_];     // Pos Left
        current_slack(1) = sol[n_dof_ + 1]; // Rot Left
        current_slack(2) = sol[n_dof_ + 2]; // Pos Right
        current_slack(3) = sol[n_dof_ + 3]; // Rot Right
        
        // Extract 2 Vision slacks
        Eigen::VectorXd current_delta_vis(2);
        current_delta_vis(0) = sol[n_dof_ + 4]; // Vis Left
        current_delta_vis(1) = sol[n_dof_ + 5]; // Vis Right

        // Head CLF slacks are appended after the existing arm and vision slacks,
        // preserving all legacy indices.
        const double current_head_slack_pos = sol[n_dof_ + 6];
        const double current_head_slack_rot = sol[n_dof_ + 7];

        if (g_head_tracking_debug_publisher) {
            std_msgs::msg::Float64MultiArray head_debug;
            head_debug.data = {
                head_tracking_activation,
                head_position_error_norm,
                head_orientation_error_norm,
                current_head_slack_pos,
                current_head_slack_rot,
                explorer_owns_head ? 1.0 : 0.0,
                (use_vision_ && camera_info_received_ && !head_tracking_active)
                    ? 1.0 : 0.0};
            g_head_tracking_debug_publisher->publish(head_debug);
        }

        double current_slack_norm = current_slack.norm(); 
        
        bool is_at_target = (current_error_norm < ERROR_TOLERANCE);
        bool is_stuck_or_done = (v_current_norm < VEL_TOLERANCE);
        bool is_blocked_by_obstacle = (is_stuck_or_done && !is_at_target && current_slack_norm > 1e-4);
        bool is_blocked_by_physics = (is_stuck_or_done && !is_at_target && u_norm > 0.1 && !is_blocked_by_obstacle);

        if (is_at_target || is_stuck_or_done) {
            stable_ticks++;
        } else {
            stable_ticks = 0;
        }

        std::string current_status = "🔵 [MOVING] Adjusting to target...";
        if (stable_ticks >= STABLE_TICKS_REQUIRED) {
            if (is_at_target) {
                current_status = "[SUCCESS] Target reached and stabilized!";
            } else if (is_blocked_by_obstacle) {
                current_status = "[BLOCKED] Stuck in local minimum.";
            } else if (is_blocked_by_physics) {
                current_status = "[BLOCKED] QP is pushing, but low-level physics is stuck!";
            } else {
                current_status = "🛑 [STOPPED] Stopped before target for unknown reasons.";
            }
        }

             // --- Debug Log Start ---
        RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000, 
            "\n               QP CONTROLLER DASHBOARD                  \n"
            "  Current Status:      %s\n"
            "  Target Left:         [%.3f, %.3f, %.3f]\n"
            "  Pos Left:            [%.3f, %.3f, %.3f]\n"
            "  Target RPY Left:     [%.3f, %.3f, %.3f]\n"
            "  RPY Left:            [%.3f, %.3f, %.3f]\n"
            "  Target Right:        [%.3f, %.3f, %.3f]\n"
            "  Pos Right:           [%.3f, %.3f, %.3f]\n"
            "  Target RPY Right:    [%.3f, %.3f, %.3f]\n"
            "  RPY Right:           [%.3f, %.3f, %.3f]\n"
            "  Error Norm:          %.4f\n"
            "  Slack Total Norm:    %.4f\n"
            "  Command Norm:        %.4f rad/s\n"
            "  Real Joint Vel Norm: %.4f rad/s\n"  
            "  Solve Time:          %.4f ms\n",
            current_status.c_str(),
            target_pose(0), target_pose(1), target_pose(2),
            pose_curr(0), pose_curr(1), pose_curr(2),
            target_pose(3), target_pose(4), target_pose(5),
            pose_curr(3), pose_curr(4), pose_curr(5),
            target_pose(6), target_pose(7), target_pose(8),
            pose_curr(6), pose_curr(7), pose_curr(8),
            target_pose(9), target_pose(10), target_pose(11),
            pose_curr(9), pose_curr(10), pose_curr(11),
            current_error_norm, current_slack_norm, u_norm, v_current_norm, std::chrono::duration<double, std::milli>(elapsed_compute).count() );


        // Downsample ONLY the heavy plot/debug topics (slack, multipliers, gamma,
        // manipulability, haptic wrench). ee_real is published every tick below.
        static int loop_count = 0;
        const bool publish_debug = (loop_count++ % 10 == 0);
        if (publish_debug) {

            std_msgs::msg::Float64MultiArray slack_msg;
            // Publish the 4 slacks
            for(int i=0; i<current_slack.size(); ++i) slack_msg.data.push_back(current_slack(i));
            slack_pub_->publish(slack_msg);

            if (hand_gaze_target_valid_) {
                Eigen::Quaterniond q_hand_gaze_target(hand_gaze_target_rotation_);
                if (q_hand_gaze_target_prev_initialized_) {
                    if (q_hand_gaze_target.dot(q_hand_gaze_target_prev_) < 0.0) {
                        q_hand_gaze_target.coeffs() *= -1.0;
                    }
                }
                q_hand_gaze_target_prev_ = q_hand_gaze_target;
                q_hand_gaze_target_prev_initialized_ = true;

                geometry_msgs::msg::PoseStamped hand_gaze_target_msg;
                hand_gaze_target_msg.header.stamp = this->now();
                hand_gaze_target_msg.header.frame_id = "base_footprint";
                hand_gaze_target_msg.pose.position.x = hand_gaze_target_position_(0);
                hand_gaze_target_msg.pose.position.y = hand_gaze_target_position_(1);
                hand_gaze_target_msg.pose.position.z = hand_gaze_target_position_(2);
                hand_gaze_target_msg.pose.orientation.x = q_hand_gaze_target.x();
                hand_gaze_target_msg.pose.orientation.y = q_hand_gaze_target.y();
                hand_gaze_target_msg.pose.orientation.z = q_hand_gaze_target.z();
                hand_gaze_target_msg.pose.orientation.w = q_hand_gaze_target.w();
                hand_gaze_target_pub_->publish(hand_gaze_target_msg);
            }

            if (use_vision_) {
                std_msgs::msg::Float64MultiArray slack_vis_msg;
                for(int i=0; i<current_delta_vis.size(); ++i) slack_vis_msg.data.push_back(current_delta_vis(i));
                slack_vis_pub_->publish(slack_vis_msg);
            }
        }  // end downsampled plot block (part 1)

        // Build the latest EE state EVERY control tick and CACHE it (do not publish
        // here). It is a FUNCTIONAL signal (the Haption pose_error strategy uses it
        // as the measured EE pose "actual", and target_manager uses it for init/
        // windup), NOT plot data. A dedicated 100 Hz publisher (publishEeState, own
        // thread/callback group) delivers the cached value at a steady wall-clock
        // rate, so the 250 Hz real-time haptic loop gets a smooth, predictable
        // stream regardless of this loop's (joint_states-driven, variable) rate.
        {
            Eigen::VectorXd twist_left_cart = J_left_full_ * v_local;
            Eigen::VectorXd twist_right_cart = J_right_full_ * v_local;
            Eigen::VectorXd twist_head_cart = J_head_full_ * v_local;
            Eigen::Quaterniond q_right_curr(R_right_curr_);
            Eigen::Quaterniond q_left_curr(R_left_curr_);
            Eigen::Quaterniond q_head_curr(data_.oMf[ee_opt_id_].rotation());
            const Eigen::Vector3d head_pos_curr = data_.oMf[ee_opt_id_].translation();

            // Enforce quaternion hemisphere consistency: Eigen::Quaterniond(R) can
            // return either q or -q (both represent the same rotation). Without this
            // fix, the published quaternion flips sign whenever w crosses 0 — a visual
            // discontinuity that also causes a torque spike in the haptic pose_error
            // strategy. Flip to stay in the same hemisphere as the previous tick.
            if (q_prev_initialized_) {
                if (q_left_curr.dot(q_left_prev_) < 0.0) q_left_curr.coeffs() *= -1.0;
                if (q_right_curr.dot(q_right_prev_) < 0.0) q_right_curr.coeffs() *= -1.0;
                if (q_head_curr.dot(q_head_prev_) < 0.0) q_head_curr.coeffs() *= -1.0;
            }
            q_left_prev_ = q_left_curr;
            q_right_prev_ = q_right_curr;
            q_head_prev_ = q_head_curr;
            q_prev_initialized_ = true;

            triago_qp_msgs::msg::QpState real_msg;
            real_msg.header.stamp = this->now();
            real_msg.header.frame_id = "base_footprint";

            real_msg.ee_pose_right.position.x = pose_curr(6);      
            real_msg.ee_pose_right.position.y = pose_curr(7);      
            real_msg.ee_pose_right.position.z = pose_curr(8);      
            real_msg.ee_pose_right.orientation.x = q_right_curr.x();
            real_msg.ee_pose_right.orientation.y = q_right_curr.y();
            real_msg.ee_pose_right.orientation.z = q_right_curr.z();
            real_msg.ee_pose_right.orientation.w = q_right_curr.w();
            real_msg.ee_twist_right.linear.x = twist_right_cart(0); 
            real_msg.ee_twist_right.linear.y = twist_right_cart(1); 
            real_msg.ee_twist_right.linear.z = twist_right_cart(2); 
            real_msg.ee_twist_right.angular.x = twist_right_cart(3);  
            real_msg.ee_twist_right.angular.y = twist_right_cart(4); 
            real_msg.ee_twist_right.angular.z = twist_right_cart(5); 

            real_msg.ee_pose_left.position.x = pose_curr(0);      
            real_msg.ee_pose_left.position.y = pose_curr(1);     
            real_msg.ee_pose_left.position.z = pose_curr(2);     
            real_msg.ee_pose_left.orientation.x = q_left_curr.x();
            real_msg.ee_pose_left.orientation.y = q_left_curr.y();
            real_msg.ee_pose_left.orientation.z = q_left_curr.z();
            real_msg.ee_pose_left.orientation.w = q_left_curr.w();
            real_msg.ee_twist_left.linear.x = twist_left_cart(0);  
            real_msg.ee_twist_left.linear.y = twist_left_cart(1);  
            real_msg.ee_twist_left.linear.z = twist_left_cart(2);  
            real_msg.ee_twist_left.angular.x = twist_left_cart(3);
            real_msg.ee_twist_left.angular.y = twist_left_cart(4);
            real_msg.ee_twist_left.angular.z = twist_left_cart(5);

            real_msg.ee_pose_head.position.x = head_pos_curr(0);
            real_msg.ee_pose_head.position.y = head_pos_curr(1);
            real_msg.ee_pose_head.position.z = head_pos_curr(2);
            real_msg.ee_pose_head.orientation.x = q_head_curr.x();
            real_msg.ee_pose_head.orientation.y = q_head_curr.y();
            real_msg.ee_pose_head.orientation.z = q_head_curr.z();
            real_msg.ee_pose_head.orientation.w = q_head_curr.w();
            real_msg.ee_twist_head.linear.x = twist_head_cart(0);
            real_msg.ee_twist_head.linear.y = twist_head_cart(1);
            real_msg.ee_twist_head.linear.z = twist_head_cart(2);
            real_msg.ee_twist_head.angular.x = twist_head_cart(3);
            real_msg.ee_twist_head.angular.y = twist_head_cart(4);
            real_msg.ee_twist_head.angular.z = twist_head_cart(5);

            {
                std::lock_guard<std::mutex> lock(ee_state_mutex_);
                latest_ee_state_ = real_msg;
                ee_state_valid_ = true;
            }

        }  // end every-tick ee_real caching block

        if (publish_debug) {
            std::vector<double> lam_g = std::vector<double>(res_["lam_g"]);
            std::vector<double> lam_x = std::vector<double>(res_["lam_x"]);
            std_msgs::msg::Float64MultiArray lagrange_cbf_msg, lagrange_joints_msg, lagrange_clf_msg;

            if (lam_g.size()>1) {
                // 1. CBF Multipliers (Indices: 0 to MAX_CBF_CONSTRAINTS - 1)
                for(int i = 0; i < MAX_CBF_CONSTRAINTS; ++i) {
                    lagrange_cbf_msg.data.push_back(std::abs(lam_g[i])); 
                }
                
                // 2. CLF Multipliers (Indices: MAX_CBF_CONSTRAINTS to + 3)
                lagrange_clf_msg.data.push_back(std::abs(lam_g[MAX_CBF_CONSTRAINTS]));     // Pos Left
                lagrange_clf_msg.data.push_back(std::abs(lam_g[MAX_CBF_CONSTRAINTS + 1])); // Rot Left
                lagrange_clf_msg.data.push_back(std::abs(lam_g[MAX_CBF_CONSTRAINTS + 2])); // Pos Right
                lagrange_clf_msg.data.push_back(std::abs(lam_g[MAX_CBF_CONSTRAINTS + 3])); // Rot Right
                
                // 3. Vision CBF Multipliers (Indices: + 4 and + 5)
                if (use_vision_) {
                    std_msgs::msg::Float64MultiArray lagrange_vision_msg;
                    lagrange_vision_msg.data.push_back(std::abs(lam_g[MAX_CBF_CONSTRAINTS + 4])); // Vis Left
                    lagrange_vision_msg.data.push_back(std::abs(lam_g[MAX_CBF_CONSTRAINTS + 5])); // Vis Right
                    lagrange_vision_pub_->publish(lagrange_vision_msg);
                }

                // 4. Joint Limits CBF Multipliers (Indices: + 6 onward)
                for(int i = 0; i < n_dof_; ++i) {
                    lagrange_joints_msg.data.push_back(std::abs(lam_g[MAX_CBF_CONSTRAINTS + 6 + i]));
                }
            }

            lagrange_cbf_pub_->publish(lagrange_cbf_msg);
            lagrange_joints_pub_->publish(lagrange_joints_msg);



            if (use_vision_) {
                std_msgs::msg::Float64MultiArray vision_cbf_msg;
                vision_cbf_msg.data.push_back(h_val_left_);
                vision_cbf_msg.data.push_back(h_val_right_);
                vision_cbf_pub_->publish(vision_cbf_msg);
            }


            std_msgs::msg::Float64MultiArray lambda_msg;
            lambda_msg.data.push_back(lambda_pos_left);
            lambda_msg.data.push_back(lambda_rot_left);
            lambda_msg.data.push_back(lambda_pos_right);
            lambda_msg.data.push_back(lambda_rot_right);
            lambda_clf_pub_->publish(lambda_msg);

            // --- CLF gamma(V) live monitor ---
            // Layout: [gamma_pos_l, gamma_rot_l, gamma_pos_r, gamma_rot_r,
            //          rate_pos_l,  rate_rot_l,  rate_pos_r,  rate_rot_r]
            // gamma_* = value the CLF rate term currently uses; rate_* = gamma/V, the
            // effective exponential decay rate ("lambda-equivalent"). V uses the same
            // (saturated) error the solver sees, so this mirrors the active constraint.
            double V_pl = 0.5 * current_error.segment(0, 3).squaredNorm();
            double V_rl = 0.5 * current_error.segment(3, 3).squaredNorm();
            double V_pr = 0.5 * current_error.segment(6, 3).squaredNorm();
            double V_rr = 0.5 * current_error.segment(9, 3).squaredNorm();

            double g_pl = computeGammaValue(V_pl, lambda_pos_left,  clf_k_gamma2_pos_);
            double g_rl = computeGammaValue(V_rl, lambda_rot_left,  clf_k_gamma2_rot_);
            double g_pr = computeGammaValue(V_pr, lambda_pos_right, clf_k_gamma2_pos_);
            double g_rr = computeGammaValue(V_rr, lambda_rot_right, clf_k_gamma2_rot_);

            auto eff_rate = [&](double g, double V, double k1, double k2) {
                if (V > 1e-9) return g / V;                          // gamma/V
                return (clf_gamma_type_ == "atan") ? k1 * k2 : k1;   // near-origin limit
            };

            std_msgs::msg::Float64MultiArray gamma_msg;
            gamma_msg.data = {
                g_pl, g_rl, g_pr, g_rr,
                eff_rate(g_pl, V_pl, lambda_pos_left,  clf_k_gamma2_pos_),
                eff_rate(g_rl, V_rl, lambda_rot_left,  clf_k_gamma2_rot_),
                eff_rate(g_pr, V_pr, lambda_pos_right, clf_k_gamma2_pos_),
                eff_rate(g_rr, V_rr, lambda_rot_right, clf_k_gamma2_rot_)
            };
            clf_gamma_pub_->publish(gamma_msg);
            
            std_msgs::msg::Float64MultiArray manipulability_msg;
            manipulability_msg.data.push_back(w_left);
            manipulability_msg.data.push_back(w_right);
            manip_info_pub_->publish(manipulability_msg);

        // ==============================================================================
        // HAPTIC CBF WRENCH COMPUTATION (HIGHLY OPTIMIZED DUAL-SPACE PROJECTION)
        // Disabled 2026-09-22: nothing on the device actually renders this wrench
        // (only live_plotter_QP_wrench.py and the experiment rosbag recorder ever
        // subscribed to /qp/cbf_haptic_wrench/<arm>); kept as reference while we
        // investigate a continuous sim-only device vibration unrelated to this path.
        // ==============================================================================
        /*
        int joint_cbf_base_idx = MAX_CBF_CONSTRAINTS + 6;

        // 1. Allocate Joint Torque Arrays for Left and Right Arms
        Eigen::VectorXd tau_left = Eigen::VectorXd::Zero(num_left_joints);
        Eigen::VectorXd tau_right = Eigen::VectorXd::Zero(num_right_joints);

        // 2. Compute Joint-Space Torques for Left Arm Barrier Limits
        for (int i = 0; i < num_left_joints; ++i) {
            int global_dof_idx = left_col_offset_ + i;
            int lam_idx = joint_cbf_base_idx + global_dof_idx;
            double lam_val = std::abs(lam_g[lam_idx]);

            double q_curr = q_local[joint_q_indices_[global_dof_idx]];
            double q_min = q_min_lims_[global_dof_idx];
            double q_max = q_max_lims_[global_dof_idx];
            double q_mid = 0.5 * (q_max + q_min);

            // Parabolic derivative sign assignment (Self-Flipping logic)
            // Near upper limit: opposes positive velocity -> negative torque
            // Near lower limit: opposes negative velocity -> positive torque
            tau_left(i) = (q_curr > q_mid) ? -lam_val : lam_val;
        }

        // 3. Compute Joint-Space Torques for Right Arm Barrier Limits
        for (int i = 0; i < num_right_joints; ++i) {
            int global_dof_idx = right_col_offset_ + i;
            int lam_idx = joint_cbf_base_idx + global_dof_idx;
            double lam_val = std::abs(lam_g[lam_idx]);

            double q_curr = q_local[joint_q_indices_[global_dof_idx]];
            double q_min = q_min_lims_[global_dof_idx];
            double q_max = q_max_lims_[global_dof_idx];
            double q_mid = 0.5 * (q_max + q_min);

            tau_right(i) = (q_curr > q_mid) ? -lam_val : lam_val;
        }

        // 4. Operational Space Projection via Damped Pseudo-Inverse: F = (J*J^T)^-1 * J * tau
        // We use a small damping factor (regularizer) to guarantee numerical stability near singularities.
        double regularizer = 1e-4;

        // Left Arm Wrench Projection
        Eigen::MatrixXd JJT_left = J_left_active * J_left_active.transpose();
        JJT_left.diagonal().array() += regularizer;
        // ldlt().solve() is O(m^3) with m=6, executing in negligible stack-time
        Eigen::VectorXd F_left = JJT_left.ldlt().solve(J_left_active * tau_left);

        // Right Arm Wrench Projection
        Eigen::MatrixXd JJT_right = J_right_active * J_right_active.transpose();
        JJT_right.diagonal().array() += regularizer;
        Eigen::VectorXd F_right = JJT_right.ldlt().solve(J_right_active * tau_right);

        // 5. Pack and Publish Left Arm Haptic Wrench
        geometry_msgs::msg::Wrench wrench_left_msg;
        wrench_left_msg.force.x = F_left(0);
        wrench_left_msg.force.y = F_left(1);
        wrench_left_msg.force.z = F_left(2);
        wrench_left_msg.torque.x = F_left(3);
        wrench_left_msg.torque.y = F_left(4);
        wrench_left_msg.torque.z = F_left(5);
        haptic_wrench_left_pub_->publish(wrench_left_msg);

        // 6. Pack and Publish Right Arm Haptic Wrench
        geometry_msgs::msg::Wrench wrench_right_msg;
        wrench_right_msg.force.x = F_right(0);
        wrench_right_msg.force.y = F_right(1);
        wrench_right_msg.force.z = F_right(2);
        wrench_right_msg.torque.x = F_right(3);
        wrench_right_msg.torque.y = F_right(4);
        wrench_right_msg.torque.z = F_right(5);
        haptic_wrench_right_pub_->publish(wrench_right_msg);
        */
        // ==============================================================================

        }

        
    } catch (std::exception& e) {
        RCLCPP_ERROR(this->get_logger(), "CasADi Error: %s", e.what());
    }
} 

// Steady 100 Hz publisher for /qp_debug/ee_real. Runs in its own callback group on
// a MultiThreadedExecutor, so it delivers the latest cached EE state at a fixed
// wall-clock rate even while the control loop is mid-solve. This gives the
// real-time Haption feedback loop a smooth, predictable "actual" stream, decoupled
// from the (joint_states-driven, variable-rate) control loop. Only the cache is
// shared with the control loop, guarded by ee_state_mutex_.
void QPControllerNode::publishEeState() {
    triago_qp_msgs::msg::QpState msg;
    {
        std::lock_guard<std::mutex> lock(ee_state_mutex_);
        if (!ee_state_valid_) return;   // nothing computed yet
        msg = latest_ee_state_;
    }
    real_state_pub_->publish(msg);
}

void QPControllerNode::jointStateCallback(const sensor_msgs::msg::JointState::SharedPtr msg) {
    Eigen::VectorXd q_next;
    Eigen::VectorXd v_next = Eigen::VectorXd::Zero(model_.nv);
    std::vector<bool> position_seen(model_.nv, false);
    std::vector<bool> velocity_seen(model_.nv, false);
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        q_next = q_current_;
    }

    for (size_t i = 0; i < msg->name.size(); ++i) {
        const std::string& name = msg->name[i];
        if (!model_.existJointName(name)) continue;

        const pinocchio::JointIndex joint_id = model_.getJointId(name);
        const int q_idx = model_.joints[joint_id].idx_q();
        const int v_idx = model_.joints[joint_id].idx_v();
        const int nq = model_.joints[joint_id].nq();
        if (i < msg->position.size() && std::isfinite(msg->position[i])) {
            if (nq == 1) {
                q_next[q_idx] = msg->position[i];
                position_seen[v_idx] = true;
            } else if (nq == 2) {
                q_next[q_idx] = std::cos(msg->position[i]);
                q_next[q_idx + 1] = std::sin(msg->position[i]);
                position_seen[v_idx] = true;
            }
        }
        if (i < msg->velocity.size() && std::isfinite(msg->velocity[i])) {
            v_next[v_idx] = msg->velocity[i];
            velocity_seen[v_idx] = true;
        }
    }

    std::vector<int> controlled_velocity_indices;
    controlled_velocity_indices.reserve(n_dof_);
    controlled_velocity_indices.insert(controlled_velocity_indices.end(),
        head_arm_indices_v_.begin(), head_arm_indices_v_.end());
    controlled_velocity_indices.insert(controlled_velocity_indices.end(),
        left_arm_indices_v_.begin(), left_arm_indices_v_.end());
    controlled_velocity_indices.insert(controlled_velocity_indices.end(),
        right_arm_indices_v_.begin(), right_arm_indices_v_.end());

    const bool positions_valid = std::all_of(
        controlled_velocity_indices.begin(), controlled_velocity_indices.end(),
        [&](int index) { return position_seen[index]; });
    const bool velocities_valid = std::all_of(
        controlled_velocity_indices.begin(), controlled_velocity_indices.end(),
        [&](int index) { return velocity_seen[index]; });
    if (!positions_valid || !velocities_valid) {
        RCLCPP_ERROR_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Rejected incomplete/non-finite raw /joint_states sample; QP state cache unchanged.");
        return;
    }

    sensor_msgs::msg::JointState selected_velocity;
    selected_velocity.header = msg->header;
    if (selected_velocity.header.stamp.sec == 0 &&
        selected_velocity.header.stamp.nanosec == 0) {
        selected_velocity.header.stamp = this->now();
    }
    selected_velocity.name = joint_names_;
    selected_velocity.velocity.reserve(controlled_velocity_indices.size());
    for (const int index : controlled_velocity_indices) {
        selected_velocity.velocity.push_back(v_next[index]);
    }

    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        q_current_ = q_next;
        v_current_ = v_next;
        if (!state_received_) {
            RCLCPP_INFO(this->get_logger(), "First complete raw /joint_states sample received.");
            state_received_ = true;
        }
    }
    joint_state_seq_.fetch_add(1, std::memory_order_relaxed);
    selected_velocity_pub_->publish(selected_velocity);
}

Eigen::Vector3d QPControllerNode::vee(const Eigen::Matrix3d& S) {
    Eigen::Vector3d v;
    v(0) = S(2, 1);
    v(1) = S(0, 2);
    v(2) = S(1, 0);
    return v;
}

Eigen::Matrix3d QPControllerNode::skew(const Eigen::Vector3d& v) {
    Eigen::Matrix3d S;
    S << 0, -v(2), v(1),
         v(2), 0, -v(0),
         -v(1), v(0), 0;
    return S;
}

Eigen::Vector3d QPControllerNode::computeOrientationError(const Eigen::Matrix3d& R_des, const Eigen::Matrix3d& R_curr) {
    Eigen::Matrix3d R_err = R_des * R_curr.transpose();
    Eigen::Matrix3d skew_err = R_err - R_err.transpose();
    return 0.5 * vee(skew_err);
}

double QPControllerNode::computeGammaValue(double V, double k1, double k2) const {
    if (clf_gamma_type_ == "atan") {
        return k1 * std::atan(k2 * V);
    }
    return k1 * V; // constant (linear) rate
}

void QPControllerNode::computeVisionConstraint(const std::string& arm_name, pinocchio::FrameIndex arm_ee_id, const Eigen::MatrixXd& J_arm_red, const Eigen::VectorXd& v_arm_red, Eigen::MatrixXd& A_vis_out, double& b_vis_out) 
{
    pinocchio::SE3 T_opt_to_hand = data_.oMf[ee_opt_id_].actInv(data_.oMf[arm_ee_id]);
    Eigen::Vector3d P_cam = T_opt_to_hand.translation();
    double x = P_cam.x();
    double y = P_cam.y();
    double z = P_cam.z();

    // =========================================================================
    // BEARING-ANGLE FORMULATION
    // theta_x = atan2(x, z),  theta_y = atan2(y, z)
    // Always finite (no division by Z), continuous through the image boundary,
    // and meaningful even when the hand is "behind" the camera (|theta| > pi/2).
    // This eliminates the discontinuity that caused the IN/OUT oscillation.
    // =========================================================================
    double rho_xz = x*x + z*z;   // squared distance in xz-plane (>= 0)
    double rho_yz = y*y + z*z;   // squared distance in yz-plane (>= 0)

    // Degenerate case: hand is essentially ON the camera (distance ~0).
    // Physically impossible in normal operation; just make the constraint dormant.
    if (rho_xz < 1e-10 && rho_yz < 1e-10) {
        A_vis_out.setZero();
        b_vis_out = 0.0;
        return;
    }

    double theta_x = std::atan2(x, z);
    double theta_y = std::atan2(y, z);

    // Barrier function on bearing angles (superellipse in angle space)
    double h_val = 1.0 - std::pow(std::abs(theta_x - X_c_)/a_semiax_, p_)
                       - std::pow(std::abs(theta_y - Y_c_)/b_semiax_, p_);

    // Gradient of h w.r.t. [theta_x, theta_y] (1x2)
    Eigen::Matrix<double, 1, 2> dh_dtheta;
    dh_dtheta(0, 0) = -(p_ / a_semiax_) * std::pow(std::abs(theta_x - X_c_), p_ - 1)
                       * ((theta_x - X_c_) > 0.0 ? 1.0 : -1.0);
    dh_dtheta(0, 1) = -(p_ / b_semiax_) * std::pow(std::abs(theta_y - Y_c_), p_ - 1)
                       * ((theta_y - Y_c_) > 0.0 ? 1.0 : -1.0);

    // -------------------------------------------------------------------------
    // Bearing interaction matrix: relates the time-derivative of [theta_x, theta_y]
    // to the spatial velocity of the point P_cam expressed in the optical frame.
    //
    //   d(theta_x)/dt = d/dt atan2(x, z) = (z*vx - x*vz) / (x^2 + z^2)
    //   d(theta_y)/dt = d/dt atan2(y, z) = (z*vy - y*vz) / (y^2 + z^2)
    //
    // The point velocity in optical frame due to camera twist V_cam = [v; omega]:
    //   P_dot = -v - omega x P = -v + P x omega
    //         = [-vx + y*wz - z*wy,
    //            -vy + z*wx - x*wz,
    //            -vz + x*wy - y*wx]
    //
    // So the bearing interaction matrix L_theta (2x6) maps V_cam -> theta_dot:
    //   row 0: d(theta_x)/dt = (z*Pdot_x - x*Pdot_z) / rho_xz
    //   row 1: d(theta_y)/dt = (z*Pdot_y - y*Pdot_z) / rho_yz
    // -------------------------------------------------------------------------
    Eigen::Matrix<double, 2, 6> L_theta;
    L_theta.setZero();

    // Row 0: d(theta_x)/dt as function of optical-frame camera twist [vx vy vz wx wy wz]
    //   Pdot_x = -vx + y*wz - z*wy
    //   Pdot_z = -vz + x*wy - y*wx
    //   d(theta_x)/dt = (z*Pdot_x - x*Pdot_z) / rho_xz
    double inv_rho_xz = (rho_xz > 1e-10) ? 1.0 / rho_xz : 0.0;
    // vx coefficient:  z*(-1) / rho_xz
    L_theta(0, 0) = -z * inv_rho_xz;
    // vy coefficient:  0
    L_theta(0, 1) = 0.0;
    // vz coefficient:  -x*(-1) / rho_xz = x / rho_xz
    L_theta(0, 2) = x * inv_rho_xz;
    // wx coefficient:  (z*(0) - x*(-y)) / rho_xz = x*y / rho_xz
    L_theta(0, 3) = x * y * inv_rho_xz;
    // wy coefficient:  (z*(-z) - x*(x)) / rho_xz = -(x^2+z^2) / rho_xz = -1
    L_theta(0, 4) = -1.0;
    // wz coefficient:  (z*(y) - x*(0)) / rho_xz = y*z / rho_xz
    L_theta(0, 5) = y * z * inv_rho_xz;

    // Row 1: d(theta_y)/dt as function of optical-frame camera twist [vx vy vz wx wy wz]
    //   Pdot_y = -vy + z*wx - x*wz
    //   Pdot_z = -vz + x*wy - y*wx
    //   d(theta_y)/dt = (z*Pdot_y - y*Pdot_z) / rho_yz
    double inv_rho_yz = (rho_yz > 1e-10) ? 1.0 / rho_yz : 0.0;
    // vx coefficient:  0
    L_theta(1, 0) = 0.0;
    // vy coefficient:  z*(-1) / rho_yz
    L_theta(1, 1) = -z * inv_rho_yz;
    // vz coefficient:  -y*(-1) / rho_yz = y / rho_yz
    L_theta(1, 2) = y * inv_rho_yz;
    // wx coefficient:  (z*(z) - y*(-y)) / rho_yz = (z^2+y^2) / rho_yz = 1
    L_theta(1, 3) = 1.0;
    // wy coefficient:  (z*(0) - y*(x)) / rho_yz = -x*y / rho_yz
    L_theta(1, 4) = -x * y * inv_rho_yz;
    // wz coefficient:  (z*(-x) - y*(0)) / rho_yz = -x*z / rho_yz
    L_theta(1, 5) = -x * z * inv_rho_yz;

    // -------------------------------------------------------------------------
    // Disturbance from the arm moving the hand (seen as a change in P_cam from
    // the hand's own body-frame velocity). Gamma maps hand-twist in base frame
    // to point-velocity in the optical frame (same structure as before).
    // -------------------------------------------------------------------------
    Eigen::MatrixXd Gamma = Eigen::MatrixXd::Zero(6, 6);
    Gamma.block<3,3>(0,0) = -Eigen::Matrix3d::Identity();
    Gamma.block<3,3>(3,3) = -Eigen::Matrix3d::Identity();
    Gamma.block<3,3>(0,3) = -skew(P_cam);

    // Head contribution: A_vis_out (1 x n_dof), only head columns nonzero.
    // h_dot_head = dh_dtheta * L_theta * J_head_optical_local_red_ (col i)
    for (size_t i = 0; i < head_arm_indices_v_.size(); ++i) {
        A_vis_out(0, i) = (dh_dtheta * L_theta * J_head_optical_local_red_.col(i))(0,0);
    }

    // Arm disturbance: dh/dt from the arm motion (feed-forward compensation).
    // Bound adverse velocity-source error by sum_i |c_i|*epsilon.
    const Eigen::RowVectorXd disturbance_gradient =
        dh_dtheta * L_theta * Gamma * R_block_base_to_opt_ * J_arm_red;
    const double disturbance = (disturbance_gradient * v_arm_red)(0, 0);
    const double velocity_margin = vision_velocity_robust_margin_
        ? joint_velocity_uncertainty_ * disturbance_gradient.cwiseAbs().sum()
        : 0.0;
    
    const double safety_margin_vision = 0.2;
    // -------------------------------------------------------------------------
    // CBF rate saturation: hard cap on the demanded convergence rate.
    // When h is deeply negative (hand far outside), the raw demand grows
    // unboundedly. Cap at vision_max_rate_ so the head never demands more
    // than it can physically deliver → settles instead of oscillating.
    // -------------------------------------------------------------------------
    double rate_raw = -alpha_vis_ * (h_val - safety_margin_vision);  // positive when h < margin
    double rate_saturated = std::min(rate_raw, vision_max_rate_);     // hard cap
    // Since d_true >= d_est - margin, this right-hand side guarantees
    // A_head*u + d_true >= rate for every bounded velocity error.
    b_vis_out = rate_saturated - disturbance + velocity_margin;
    
    if (arm_name == "Left") {
        h_val_left_ = h_val;
        vision_arm_disturbance_left_ = disturbance;
        vision_velocity_margin_left_ = velocity_margin;
    } else if (arm_name == "Right") {
        h_val_right_ = h_val;
        vision_arm_disturbance_right_ = disturbance;
        vision_velocity_margin_right_ = velocity_margin;
    }
}

void QPControllerNode::cbfCallback(const triago_cbf_msgs::msg::CBFParams::SharedPtr msg) {
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (!cbf_received_) {
            alpha_cbf_ = msg->alpha;
        }

        num_constraints_cbf_ = msg->num_constraints;

        if (num_constraints_cbf_ == 0) {
            Hb_cbf_ = Eigen::MatrixXd::Zero(1, n_dof_);
            db_cbf_ = Eigen::VectorXd::Constant(1, 10.0);
            return;
        } 
        
        Eigen::MatrixXd Hb_incoming = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
                msg->hb_msg.data(), num_constraints_cbf_, msg->n_dof);
        
        if(msg->n_dof == n_dof_){
            Hb_cbf_ =  Hb_incoming;
            db_cbf_ = Eigen::Map<const Eigen::VectorXd>(msg->db_msg.data(), num_constraints_cbf_);
        } else if (msg->n_dof != n_dof_) {  
            Hb_cbf_.resize(num_constraints_cbf_, n_dof_);
            Hb_cbf_.block(0, 0, num_constraints_cbf_, head_arm_indices_v_.size()).setZero();
            Hb_cbf_.block(0, head_arm_indices_v_.size(), num_constraints_cbf_, msg->n_dof) = Hb_incoming;
            db_cbf_ = Eigen::Map<const Eigen::VectorXd>(msg->db_msg.data(), num_constraints_cbf_);
        }

        cbf_received_ = true;
    }

    if (!solver_initialized_) {
        RCLCPP_INFO(this->get_logger(), "First CBF msg received. Initializing CasADi Solver...");
        try {
            initCasadiSolver();
            solver_initialized_ = true;
            RCLCPP_INFO(this->get_logger(), "CasADi Solver Initialized Successfully!");
        } catch (const std::exception &e) {
            RCLCPP_ERROR(this->get_logger(), "Failed to init solver: %s", e.what());
            return;
        }
    }
}

void QPControllerNode::cameraInfoCallback(const sensor_msgs::msg::CameraInfo::SharedPtr msg) {
    std::lock_guard<std::mutex> lock(state_mutex_);
    double camera_width, camera_height, camera_fx, camera_fy, camera_cx, camera_cy;
    if (msg->k[0] == 0.0 || msg->k[4] == 0.0) {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000, 
            "Received invalid CameraInfo (fx or fy is 0.0). Waiting for valid calibration...");
        return;
    }

    if (!camera_info_received_) {
        camera_width = msg->width;
        camera_height = msg->height;
        camera_fx = msg->k[0];
        camera_cx = msg->k[2];
        camera_fy = msg->k[4];
        camera_cy = msg->k[5];

        // Cache intrinsics for debug/publisher use
        cam_fx_ = camera_fx;
        cam_fy_ = camera_fy;
        cam_cx_ = camera_cx;
        cam_cy_ = camera_cy;
       
        // Compute the FOV boundary in BEARING ANGLE space.
        // For a pixel u, the normalized pinhole coord is nx = (u - cx)/fx.
        // The bearing angle is theta_x = atan(nx) = atan((u - cx)/fx).
        // This is finite even at extreme pixels and monotonic.
        int marginal = 30;
        double theta_x_min = std::atan2(static_cast<double>(marginal) - camera_cx, camera_fx);
        double theta_x_max = std::atan2(camera_width - static_cast<double>(marginal) - camera_cx, camera_fx);
        double theta_y_min = std::atan2(static_cast<double>(marginal) - camera_cy, camera_fy);
        double theta_y_max = std::atan2(camera_height - static_cast<double>(marginal) - camera_cy, camera_fy);

        X_c_ = (theta_x_min + theta_x_max) / 2.0;
        Y_c_ = (theta_y_min + theta_y_max) / 2.0;
        a_semiax_ = (theta_x_max - theta_x_min) / 2.0;
        b_semiax_ = (theta_y_max - theta_y_min) / 2.0;
        
        camera_info_received_ = true;
        RCLCPP_INFO(this->get_logger(),
            "Camera Info received (bearing-angle CBF). fx=%.2f, fy=%.2f, cx=%.2f, cy=%.2f | "
            "FOV angles: X=[%.3f, %.3f] rad, Y=[%.3f, %.3f] rad | "
            "Superellipse center=(%.3f, %.3f), semi-axes=(%.3f, %.3f)",
            camera_fx, camera_fy, camera_cx, camera_cy,
            theta_x_min, theta_x_max, theta_y_min, theta_y_max,
            X_c_, Y_c_, a_semiax_, b_semiax_);
    }
    return;
}

void QPControllerNode::activeArmCallback(const std_msgs::msg::String::SharedPtr msg) {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (msg->data == "left") {
        active_arm_ = "Left";
    } else if (msg->data == "right") {
        active_arm_ = "Right";
    } else {
        RCLCPP_WARN(this->get_logger(),
            "Ignoring invalid /teleop/active_arm value '%s'; expected 'left' or 'right'.",
            msg->data.c_str());
    }
}

void QPControllerNode::targetRightCallback(const triago_qp_msgs::msg::QpTarget::SharedPtr msg) {
    std::lock_guard<std::mutex> lock(state_mutex_);
        target_pos_right_ << msg->pose.position.x, msg->pose.position.y, msg->pose.position.z;
        Eigen::Quaterniond q(msg->pose.orientation.w, msg->pose.orientation.x, 
                             msg->pose.orientation.y, msg->pose.orientation.z);

        R_des_right_ = q.toRotationMatrix();
        Eigen::Vector3d ypr = R_des_right_.eulerAngles(2, 1, 0);
        target_rot_right_ << ypr(2), ypr(1), ypr(0);
        v_des_right_ << msg->twist.linear.x, msg->twist.linear.y, msg->twist.linear.z;
        w_des_right_ << msg->twist.angular.x, msg->twist.angular.y, msg->twist.angular.z;
        target_right_received_ = true;
}

void QPControllerNode::targetLeftCallback(const triago_qp_msgs::msg::QpTarget::SharedPtr msg) {
    std::lock_guard<std::mutex> lock(state_mutex_);
        target_pos_left_ << msg->pose.position.x, msg->pose.position.y, msg->pose.position.z;
        Eigen::Quaterniond q(msg->pose.orientation.w, msg->pose.orientation.x, 
                             msg->pose.orientation.y, msg->pose.orientation.z);
        R_des_left_ = q.toRotationMatrix();
        Eigen::Vector3d ypr = R_des_left_.eulerAngles(2, 1, 0);
        target_rot_left_ << ypr(2), ypr(1), ypr(0);
        v_des_left_ << msg->twist.linear.x, msg->twist.linear.y, msg->twist.linear.z;
        w_des_left_ << msg->twist.angular.x, msg->twist.angular.y, msg->twist.angular.z;
        target_left_received_ = true;
}

void QPControllerNode::robotDescriptionCallback(std::shared_ptr<std_msgs::msg::String> msg) {
    if (msg->data.empty()) {
        RCLCPP_WARN(this->get_logger(), "Received empty URDF on /robot_description");
        return;
    }

    urdf_string_ = msg->data;
    urdf_received_ = true;
    RCLCPP_INFO(this->get_logger(), "URDF successfully received.");
} 

void QPControllerNode::injectFrame(const std::string &parent_link_name, const std::string &new_frame_name, const Eigen::Vector3d& translation, const Eigen::Vector3d& rpy) {
    Eigen::Matrix3d rotation = (Eigen::AngleAxisd(rpy.z(), Eigen::Vector3d::UnitZ()) *
                                    Eigen::AngleAxisd(rpy.y(), Eigen::Vector3d::UnitY()) *
                                    Eigen::AngleAxisd(rpy.x(), Eigen::Vector3d::UnitX())).toRotationMatrix();

    injectFrameWithRotation(parent_link_name, new_frame_name, translation, rotation);
}

void QPControllerNode::injectFrameWithRotation(const std::string &parent_link_name, const std::string &new_frame_name, const Eigen::Vector3d& translation, const Eigen::Matrix3d& rotation) {
    if (model_.existFrame(parent_link_name)) {
        pinocchio::FrameIndex parent_frame_id = model_.getFrameId(parent_link_name);
        const pinocchio::Frame& parent_frame = model_.frames[parent_frame_id];

        pinocchio::SE3 placement_grasp_wrt_parent(rotation, translation);
        pinocchio::SE3 placement_grasp_wrt_joint = parent_frame.placement * placement_grasp_wrt_parent;

        model_.addFrame(pinocchio::Frame(
            new_frame_name,
            parent_frame.parentJoint,
            parent_frame_id,
            placement_grasp_wrt_joint,
            pinocchio::OP_FRAME
        ));
        RCLCPP_INFO(this->get_logger(), "Successfully injected '%s' into Pinocchio model.", new_frame_name.c_str());
    } else {
        RCLCPP_FATAL(this->get_logger(), "CRITICAL: Parent frame '%s' not found! Cannot inject '%s'.", parent_link_name.c_str(), new_frame_name.c_str());
        throw std::runtime_error("Missing parent frame for frame injection.");
    }

}

};


// int main(int argc, char ** argv) {
//     rclcpp::init(argc, argv);

//     auto node = std::make_shared<triago_qp_controller::QPControllerNode>();

//     RCLCPP_INFO(node->get_logger(), "QP Controller started");

//     rclcpp::spin(node);

//     rclcpp::shutdown();
//     return 0;
// }
