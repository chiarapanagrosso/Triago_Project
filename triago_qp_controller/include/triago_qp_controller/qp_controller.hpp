#ifndef TRIAGO_QP_CONTROLLER_
#define TRIAGO_QP_CONTROLLER_

#include <rclcpp/rclcpp.hpp>

#include <sensor_msgs/msg/joint_state.hpp>
#include <sensor_msgs/msg/camera_info.hpp>

#include <std_msgs/msg/string.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>

#include <geometry_msgs/msg/wrench.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>

#include <triago_cbf_msgs/msg/cbf_params.hpp>
#include <triago_qp_msgs/msg/qp_target.hpp> 
#include <triago_qp_msgs/msg/qp_state.hpp> 

#include <casadi/casadi.hpp>
#include <pinocchio/multibody/model.hpp>
#include <pinocchio/multibody/data.hpp>
#include <pinocchio/autodiff/casadi.hpp>
#include <urdf/model.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <Eigen/SVD>

namespace triago_qp_controller {

class QPControllerNode : public rclcpp::Node {
public:
    QPControllerNode();

private:

    // ============================================================================
    // CALLBACKS
    // ============================================================================
    void jointStateCallback(const sensor_msgs::msg::JointState::SharedPtr msg);
    void cbfCallback(const triago_cbf_msgs::msg::CBFParams::SharedPtr msg);
    void targetRightCallback(const triago_qp_msgs::msg::QpTarget::SharedPtr msg);
    void targetLeftCallback(const triago_qp_msgs::msg::QpTarget::SharedPtr msg);
    void robotDescriptionCallback(std::shared_ptr<std_msgs::msg::String> msg);
    void cameraInfoCallback(const sensor_msgs::msg::CameraInfo::SharedPtr msg);
    void activeArmCallback(const std_msgs::msg::String::SharedPtr msg);


    // ============================================================================
    // CONTROL LOOP & SOLVER
    // ============================================================================
    void controlLoop();
    void initCasadiSolver();

    // Publishes the latest end-effector state for optional haptic/visual feedback.
    void publishEeState();

    // ============================================================================
    // HELPER FUNCTIONS (Math utilities)
    // ============================================================================
    Eigen::Vector3d vee(const Eigen::Matrix3d& S);
    Eigen::Matrix3d skew(const Eigen::Vector3d& v);
    Eigen::Vector3d computeOrientationError(const Eigen::Matrix3d& R_des, const Eigen::Matrix3d& R_curr);

    // Evaluates the CLF rate term gamma(V) exactly as the solver does (constant vs atan),
    // so it can be published for live monitoring. k1 = outer gain, k2 = inner (atan) gain.
    double computeGammaValue(double V, double k1, double k2) const;
    void computeVisionConstraint(const std::string& arm_name, pinocchio::FrameIndex arm_ee_id, 
                                 const Eigen::MatrixXd& J_arm_red, const Eigen::VectorXd& v_arm_red, 
                                 Eigen::MatrixXd& A_vis_out, double& b_vis_out);

    void injectFrame(const std::string &parent_link_name, const std::string &new_frame_name, const Eigen::Vector3d& translation, const Eigen::Vector3d& rpy);
    void injectFrameWithRotation(const std::string &parent_link_name, const std::string &new_frame_name, const Eigen::Vector3d& translation, const Eigen::Matrix3d& rotation);
                                 
    // ============================================================================
    // ROS SUBSCRIPTIONS & PUBLISHERS
    // ============================================================================
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr robot_description_sub_;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_sub_;
    rclcpp::Subscription<triago_cbf_msgs::msg::CBFParams>::SharedPtr cbf_sub_;
    rclcpp::Subscription<triago_qp_msgs::msg::QpTarget>::SharedPtr target_sub_right_;
    rclcpp::Subscription<triago_qp_msgs::msg::QpTarget>::SharedPtr target_sub_left_;

    rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr camera_info_sub_;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr active_arm_sub_;
    
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr cmd_pub_left;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr cmd_pub_right;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr cmd_pub_head;
    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr selected_velocity_pub_;
    // All'interno della classe QPControllerNode sotto i membri privati (private:)
    rclcpp::Publisher<geometry_msgs::msg::Wrench>::SharedPtr haptic_wrench_left_pub_;
    rclcpp::Publisher<geometry_msgs::msg::Wrench>::SharedPtr haptic_wrench_right_pub_;
    
    // Debug/Visualization Publishers
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr slack_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr slack_vis_pub_;  
    rclcpp::Publisher<triago_qp_msgs::msg::QpState>::SharedPtr real_state_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr lambda_clf_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr clf_gamma_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr manip_info_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr lagrange_cbf_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr lagrange_joints_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr lagrange_vision_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr freq_qp_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr vision_cbf_pub_;


    std::mutex state_mutex_;

    // --- Steady-rate ee_real publisher (haptic-friendly, decoupled from control rate) ---
    rclcpp::TimerBase::SharedPtr ee_pub_timer_;
    rclcpp::CallbackGroup::SharedPtr ee_pub_cbg_;
    rclcpp::TimerBase::SharedPtr control_timer_;
    std::mutex ee_state_mutex_;
    triago_qp_msgs::msg::QpState latest_ee_state_;
    bool ee_state_valid_{false};

    // ============================================================================
    // ROBOT STATE & KINEMATICS (Pinocchio)
    // ============================================================================
    std::string urdf_string_;
    pinocchio::Model model_;
    pinocchio::Data data_;
    Eigen::VectorXd q_current_, v_current_;
    bool urdf_received_ = false;
    bool state_received_ = false;

    // Incremented once per genuinely new /joint_states sample cached into
    // q_current_/v_current_. controlLoop() compares this against the value it
    // saw last time it solved: if unchanged, the control timer has fired again
    // before a fresh measurement arrived (expected whenever Gazebo's real-time
    // factor drops below 1), and re-solving would feed the QP an identical
    // problem but a warm-start seeded from its own prior output -- exactly the
    // mechanism that produces the alternating head/arm command observed live.
    std::atomic<uint64_t> joint_state_seq_{0};
    uint64_t last_solved_joint_state_seq_ = 0;

    // The final controller uses only raw /joint_states.velocity. It is published
    // unchanged to the CBF constructor as the shared velocity state.
    double control_rate_hz_ = 100.0;
    double joint_velocity_uncertainty_ = 0.03;
    bool vision_velocity_robust_margin_ = true;

    // ============================================================================
    // CONTROL BARRIER FUNCTION (CBF) DATA
    // ============================================================================
    Eigen::MatrixXd Hb_cbf_;
    Eigen::VectorXd db_cbf_;
    double alpha_cbf_ = 0.0;
    bool cbf_received_ = false;
    int num_constraints_cbf_ = 0;
    static constexpr int MAX_CBF_CONSTRAINTS = 80;

    // ============================================================================
    // VISION-BASED CBF CONSTRAINTS (bearing-angle formulation)
    // ============================================================================
    bool use_vision_;
    bool camera_info_received_ = false;
    double a_semiax_ = 0.0, b_semiax_ = 0.0;  // Semi-axes of FOV superellipse (radians)
    double X_c_ = 0.0, Y_c_ = 0.0;              // Center of FOV superellipse (radians)
    int p_ = 4;                                  // Superellipse power
    double alpha_vis_ = 0.5;                    // Vision constraint gain
    double vision_max_rate_ = 0.3;              // Hard cap on demanded barrier rate (rad/s)
    
    // Camera intrinsics (cached for bearing→pixel conversion in debug topics)
    double cam_fx_ = 0.0, cam_fy_ = 0.0, cam_cx_ = 0.0, cam_cy_ = 0.0;

    // Canonical world-vertical reference for the active hand-tracking gaze
    // computation. Seeded from the 'hand_tracking_world_up' parameter
    // (default [0,0,1]) at construction, then re-read live every control
    // cycle in the self-tracking branch so it can be recalibrated with
    // `ros2 param set` against the running sim -- no relaunch needed if the
    // URDF root frame's vertical axis differs from the naive Z guess.
    // head_gaze_up_ recovers back to whatever this currently holds
    // opportunistically -- see the comment there.
    Eigen::Vector3d hand_tracking_world_up_ = Eigen::Vector3d(0.0, 0.0, 1.0);

    // "up" reference actually passed to lookAtOpticalRotation() in
    // qp_controller.cpp. This PERSISTS across control cycles on purpose:
    // lookAtOpticalRotation()'s hysteresis (only swapping to a fallback axis
    // once gaze gets within ~11 deg of the CURRENT up) is what prevents a
    // ~90 deg discontinuous image jump every tick the gaze direction hovers
    // near that threshold. Reseeding it from hand_tracking_world_up_ every
    // cycle was tried and reintroduced exactly that jiggle.
    //
    // The self-tracking branch instead recovers this back to
    // hand_tracking_world_up_ with a second, looser threshold, purely to
    // undo a stale fallback (e.g. from looking straight down during tuck at
    // startup) once gaze is comfortably away from vertical again, without
    // fighting lookAtOpticalRotation's own switch-away threshold.
    Eigen::Vector3d head_gaze_up_ = Eigen::Vector3d(0.0, 0.0, 1.0);

    // The Haption desktop device teleoperates one arm at a time, so the vision
    // CBF only needs to keep the currently teleoperated hand in the camera's
    // field of view. Stored capitalized ("Left"/"Right") to match the
    // arm_name convention used by computeVisionConstraint(). Defaults to
    // "Right", mirroring the teleop stack's own default
    // (haption_strategy_base.py / target_manager.py), until the first
    // /teleop/active_arm message arrives.
    std::string active_arm_ = "Right";

    // Standoff distance (m) the head CLF holds between the camera and the
    // active hand while actively tracking it (see hand_tracking_distance_m
    // parameter).
    double hand_tracking_distance_m_ = 0.5;

    Eigen::MatrixXd A_vis_left_joint, A_vis_right_joint;
    double b_vis_left_active = 0.0, b_vis_right_active = 0.0;
    double h_val_left_ = 0.0, h_val_right_ = 0.0;  // CBF values for debugging
    double vision_velocity_margin_left_ = 0.0, vision_velocity_margin_right_ = 0.0;
    double vision_arm_disturbance_left_ = 0.0, vision_arm_disturbance_right_ = 0.0;

    // ============================================================================
    // TARGET POSES & VELOCITIES (from ROS messages)
    // ============================================================================
    Eigen::Vector3d target_pos_left_, target_pos_right_;
    Eigen::Vector3d target_rot_left_, target_rot_right_;  // Desired RPY angles
    Eigen::Matrix3d R_des_left_ = Eigen::Matrix3d::Identity();
    Eigen::Matrix3d R_des_right_ = Eigen::Matrix3d::Identity();
    Eigen::Vector3d v_des_left_, v_des_right_;            // Linear velocities
    Eigen::Vector3d w_des_left_, w_des_right_;            // Angular velocities
    bool target_left_received_ = false, target_right_received_ = false;

    // ============================================================================
    // CURRENT END-EFFECTOR STATE
    // ============================================================================
    Eigen::Vector3d pos_left_curr_, pos_right_curr_;
    Eigen::Matrix3d R_left_curr_, R_right_curr_;

    // Previous-tick quaternions for hemisphere-consistency enforcement on ee_real.
    // Eigen::Quaterniond(R) does not guarantee a consistent sign; without this,
    // the published quaternion can flip sign (q -> -q) when w crosses 0, causing
    // a visual discontinuity and a haptic force spike in pose_error feedback.
    Eigen::Quaterniond q_left_prev_{Eigen::Quaterniond::Identity()};
    Eigen::Quaterniond q_right_prev_{Eigen::Quaterniond::Identity()};
    Eigen::Quaterniond q_head_prev_{Eigen::Quaterniond::Identity()};
    bool q_prev_initialized_{false};

    // Autonomous hand-gaze target (head looking at the actively teleoperated
    // hand), cached from the CLF-tracking block and republished for
    // visualization on /qp/head_tracking_hand/target. Only meaningful when
    // hand_gaze_target_valid_ is true (i.e. no explorer-driven target is active).
    Eigen::Vector3d hand_gaze_target_position_ = Eigen::Vector3d::Zero();
    Eigen::Matrix3d hand_gaze_target_rotation_ = Eigen::Matrix3d::Identity();
    bool hand_gaze_target_valid_ = false;
    Eigen::Quaterniond q_hand_gaze_target_prev_{Eigen::Quaterniond::Identity()};
    bool q_hand_gaze_target_prev_initialized_{false};
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr hand_gaze_target_pub_;

    // ============================================================================
    // CACHED CONTROL ERRORS (computed once per control loop)
    // ============================================================================
    Eigen::Vector3d pos_err_left_, pos_err_right_;  // Position errors
    Eigen::Vector3d rot_err_left_, rot_err_right_;  // Orientation errors (SO(3) tangent space)

    // ============================================================================
    // CASADI QP SOLVER
    // ============================================================================
    casadi::Function solver_;
    std::map<std::string, casadi::DM> args_, res_;
    bool solver_initialized_ = false;
    std::vector<double> prev_x_opt_;
    std::vector<double> prev_lam_g_;
    std::vector<double> prev_lam_x_;
    
    // ============================================================================
    // CLF GAMMA FUNCTION CONFIGURATION
    // ----------------------------------------------------------------------------
    // The CLF constraint enforces  V_dot - delta + gamma(V) <= 0  (i.e. V_dot <= delta - gamma(V)).
    // Instead of a plain constant rate (gamma(V) = k * V), an atan-based class-K
    // function can be used:  gamma(V) = k_gamma1 * atan(k_gamma2 * V).
    // This bounds the demanded convergence rate (gamma -> k_gamma1 * pi/2 as V grows),
    // avoiding the "explosion" of the requested decrease far from the target while
    // still keeping a tunable slope k_gamma1*k_gamma2 near the origin.
    // The function type is fixed at solver-build time; gains are tunable via params.
    // ============================================================================
    std::string clf_gamma_type_ = "constant"; // "constant" or "atan"
    double clf_k_gamma_pos_  = 10.0; // constant mode: linear rate for position CLF
    double clf_k_gamma_rot_  = 8.0;  // constant mode: linear rate for rotation CLF
    double clf_k_gamma1_pos_ = 10.0; // atan mode: outer gain (rate ceiling = k1*pi/2) - position
    double clf_k_gamma2_pos_ = 1.0;  // atan mode: inner gain (controls near-origin slope) - position
    double clf_k_gamma1_rot_ = 8.0;  // atan mode: outer gain (rate ceiling = k1*pi/2) - rotation
    double clf_k_gamma2_rot_ = 1.0;  // atan mode: inner gain (controls near-origin slope) - rotation

    // Per-component error saturation threshold (tanh). Bounds the error fed to the
    // CLF (and hence V = 0.5*||e||^2). Smaller -> stronger clamp on V. Exposed so the
    // tanh saturation and the atan gamma can be balanced without recompiling.
    double eps_err_ = 0.05;

    // --- Hard CBF safety gate ---
    // The QP should satisfy the (hard) CBF constraints H*u <= d, but a "solver
    // inaccurate" status or numerical issue can produce an unsafe command. When the
    // gate is enabled, any solution that violates the CBF by more than cbf_violation_tol_
    // triggers an emergency brake (zero velocity) instead of being published.
    bool cbf_safety_gate_ = true;
    double cbf_violation_tol_ = 1e-3;

    casadi::Function manip_grad_func_;

    // ============================================================================
    // PINOCCHIO FRAME INDICES & JACOBIAN CACHING
    // ============================================================================
    pinocchio::FrameIndex ee_opt_id_, ee_left_id_, ee_right_id_;
    int left_col_offset_ = 0, right_col_offset_ = 0;
    
    Eigen::MatrixXd J_left_full_, J_right_full_, J_head_full_, J_tot_;
    Eigen::MatrixXd J_head_optical_local_, J_head_optical_local_red_;
    Eigen::MatrixXd J_left_red_, J_right_red_;
    Eigen::MatrixXd R_block_base_to_opt_;

    // ============================================================================
    // DOF STRUCTURE & JOINT LIMITS
    // ============================================================================
    int n_dof_ = 0;
    std::vector<int> head_arm_indices_v_;
    std::vector<int> left_arm_indices_v_;
    std::vector<int> right_arm_indices_v_;
    std::vector<int> joint_q_indices_;
    std::vector<std::string> joint_names_;
    std::vector<double> q_min_lims_, q_max_lims_, v_max_lims_;
    Eigen::VectorXd u_prev_cmd_;

};  // end class QPControllerNode

}  // end namespace triago_qp_controller

#endif
