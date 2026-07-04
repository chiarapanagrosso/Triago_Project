#ifndef TRIAGO_QP_CONTROLLER_
#define TRIAGO_QP_CONTROLLER_

#include <rclcpp/rclcpp.hpp>

#include <sensor_msgs/msg/joint_state.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/joint_state.hpp>

#include <std_msgs/msg/string.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>

#include <geometry_msgs/msg/wrench.hpp>

#include <triago_cbf_msgs/msg/cbf_params.hpp>
#include <triago_qp_msgs/msg/qp_target.hpp> 
#include <triago_qp_msgs/msg/qp_state.hpp> 

#include <casadi/casadi.hpp>
#include <pinocchio/multibody/model.hpp>
#include <pinocchio/multibody/data.hpp>
#include <pinocchio/autodiff/casadi.hpp>
#include <urdf/model.h>
#include <chrono>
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


    // ============================================================================
    // CONTROL LOOP & SOLVER
    // ============================================================================
    void controlLoop();
    void initCasadiSolver();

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
    
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr cmd_pub_left;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr cmd_pub_right;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr cmd_pub_head;
    // All'interno della classe QPControllerNode sotto i membri privati (private:)
    rclcpp::Publisher<geometry_msgs::msg::Wrench>::SharedPtr haptic_wrench_left_pub_;
    rclcpp::Publisher<geometry_msgs::msg::Wrench>::SharedPtr haptic_wrench_right_pub_;
    
    // Debug/Visualization Publishers
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr slack_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr slack_vis_pub_;  
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr slack_sing_pub_;
    rclcpp::Publisher<triago_qp_msgs::msg::QpState>::SharedPtr ref_state_pub_;
    rclcpp::Publisher<triago_qp_msgs::msg::QpState>::SharedPtr real_state_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr lambda_clf_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr clf_gamma_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr manip_info_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr lagrange_cbf_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr lagrange_joints_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr lagrange_vision_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr freq_qp_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr vision_cbf_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr svd_debug_pub_;


    rclcpp::TimerBase::SharedPtr timer_;
    std::mutex state_mutex_;

    // ============================================================================
    // ROBOT STATE & KINEMATICS (Pinocchio)
    // ============================================================================
    std::string urdf_string_;
    pinocchio::Model model_;
    pinocchio::Data data_;
    Eigen::VectorXd q_current_, v_current_;
    bool urdf_received_ = false;
    bool state_received_ = false;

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
    // VISION-BASED CBF CONSTRAINTS
    // ============================================================================
    bool use_vision_;
    bool camera_info_received_ = false;
    double a_semiax_ = 0.0, b_semiax_ = 0.0;  // Semi-axes of FOV ellipse
    double X_c_ = 0.0, Y_c_ = 0.0;              // Center of FOV ellipse
    int p_ = 4;                                  // Superellipse power
    double alpha_vis_ = 0.5;                    // Vision constraint gain
    
    Eigen::MatrixXd A_vis_left_joint, A_vis_right_joint;
    double b_vis_left_active = 0.0, b_vis_right_active = 0.0;
    double h_val_left_ = 0.0, h_val_right_ = 0.0;  // CBF values for debugging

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
    
    double gamma_param_ = 0.0; // Jankovic gamma function parameter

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

    // ============================================================================
    // QP COST-FUNCTION WEIGHTS (exposed as ROS params; see declareTunableParameters).
    // ----------------------------------------------------------------------------
    // These were previously hardcoded C++ locals inside initCasadiSolver(), so any
    // attempt to tune them from a YAML/param file was silently ignored. They are now
    // real parameters, read once in the constructor and baked into the CasADi cost
    // when the solver is (lazily) built on the first CBF message. Defaults reproduce
    // the historical hardcoded values exactly.
    //   obj = 0.5*w_vel*u'Wu + 0.5*w_posture*||u-u_null||^2
    //       + 0.5*w_slack_pos*(dpl^2+dpr^2) + 0.5*w_slack_rot*(drl^2+drr^2)
    //       + 0.5*w_vis_slack*||dvis||^2 + 0.5*w_damping*||u-u_prev||^2
    // ----------------------------------------------------------------------------
    double weight_vel_       = 5.0;      // penalty on joint velocity magnitude (u'Wu)
    double weight_posture_   = 1.0;      // pull of u towards the null-space posture ref
    double weight_damping_   = 1.0;      // penalty on command change u-u_prev (smoothness)
    double weight_slack_pos_ = 10000.0;  // penalty on position CLF relaxation (tracking stiffness)
    double weight_slack_rot_ = 5000.0;   // penalty on orientation CLF relaxation
    double weight_vis_slack_ = 100.0;    // penalty on vision-CBF relaxation (only if use_vision)

    // --- Null-space / secondary-task knobs (were hardcoded in controlLoop) ---
    double nullspace_damping_ = 0.01; // damped-pinv factor for the null-space projector
    double k_manip_           = 10.0; // gain on the manipulability-gradient posture task
    double alpha_joints_      = 0.5;  // class-K gain of the joint-limit CBF (h_dot >= -alpha*h)

    // --- OSQP backend settings (were hardcoded in initCasadiSolver) ---
    double osqp_eps_abs_      = 1e-5;
    double osqp_eps_rel_      = 1e-5;
    int    osqp_max_iter_     = 4000;
    bool   osqp_polish_       = true;
    bool   osqp_adaptive_rho_ = true;

    // Declares + reads every tunable knob above (kept out of the constructor body).
    void declareTunableParameters();

    casadi::Function manip_grad_func_;

    // Integral Error States (12 DoF total: Pos/Rot for Left/Right)
    Eigen::VectorXd e_int_ = Eigen::VectorXd::Zero(12);

    // Anti-Windup Thresholds
    const double MAX_E_INT_POS = 0.5; // Max positional integral windup (meters)
    const double MAX_E_INT_ROT = 1.0; // Max rotational integral windup (radians)

    // Integral Gains
    double k_i_pos_ = 5.0; //5.0  
    double k_i_rot_ = 2.0; //2.0


    // ============================================================================
    // PINOCCHIO FRAME INDICES & JACOBIAN CACHING
    // ============================================================================
    pinocchio::FrameIndex ee_opt_id_, ee_left_id_, ee_right_id_;
    int left_col_offset_ = 0, right_col_offset_ = 0;
    
    Eigen::MatrixXd J_left_full_, J_right_full_, J_tot_;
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
