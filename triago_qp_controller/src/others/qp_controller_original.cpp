#include "triago_qp_controller/qp_controller.hpp"
#include <pinocchio/parsers/urdf.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/spatial/explog.hpp>

using namespace casadi;


namespace triago_qp_controller {

QPControllerNode::QPControllerNode() : Node("qp_controller_node", rclcpp::NodeOptions().append_parameter_override("use_sim_time", true)) { //

    // 1. Builds Pinocchio Model (URDF path hardcoded for example, use parameter server in production)
    robot_description_sub_ = this->create_subscription<std_msgs::msg::String>(
        "/robot_description",
        rclcpp::QoS(rclcpp::KeepLast(1)).transient_local(),
        std::bind(&QPControllerNode::robotDescriptionCallback, this, std::placeholders::_1));
   
    auto start_time = std::chrono::steady_clock::now();
    rclcpp::Rate rate(10); // Check 100Hz
    
    while (!urdf_received_ && rclcpp::ok()) {
        rclcpp::spin_some(this->get_node_base_interface());
        
        // Timeout check
        auto elapsed = std::chrono::steady_clock::now() - start_time;
        if (elapsed > std::chrono::seconds(10)) {
            RCLCPP_ERROR(this->get_logger(), "TIMEOUT: /robot_description not received within 5 seconds.");
            break; 
        }
        
        rate.sleep();
    }

    pinocchio::urdf::buildModelFromXML(urdf_string_, model_);


    // --- INJECT CUSTOM OPTICAL FRAME ---
    std::string camera_link_name = "camera_head_camera_rgbd_link"; 
    
    if (model_.existFrame(camera_link_name)) {
        pinocchio::FrameIndex cam_frame_id = model_.getFrameId(camera_link_name);
        const pinocchio::Frame& cam_frame = model_.frames[cam_frame_id];

        // 1. Define the rotation from ROS frame to Optical frame
        Eigen::Matrix3d R_opt;
        R_opt <<  0,  0,  1,  // Optical X is -Y_ros, Optical Y is -Z_ros, Optical Z is X_ros
                 -1,  0,  0,
                  0, -1,  0;
        
        // Zero translation, just the rotation
        pinocchio::SE3 placement_opt_wrt_cam(R_opt, Eigen::Vector3d::Zero());

        // 2. Calculate placement relative to the parent joint
        pinocchio::SE3 placement_opt_wrt_joint = cam_frame.placement * placement_opt_wrt_cam;

        // 3. Add the frame to the Pinocchio model
        model_.addFrame(pinocchio::Frame(
            "camera_optical_frame",     // The new custom name
            cam_frame.parentJoint,      // Attached to the same joint as the physical camera
            cam_frame_id,               // The parent frame
            placement_opt_wrt_joint,    // The calculated SE3 placement
            pinocchio::OP_FRAME         // It is an Operational Frame
        ));
        
        RCLCPP_INFO(this->get_logger(), "Successfully injected 'camera_optical_frame' into Pinocchio model.");
    } else {
        RCLCPP_ERROR(this->get_logger(), "Could not find %s to attach optical frame!", camera_link_name.c_str());
    }

    // -----------------------------------
    
    data_ = pinocchio::Data(model_);
    q_current_ = pinocchio::neutral(model_); // Init to neutral configuration
    v_current_ = Eigen::VectorXd::Zero(model_.nv);

    urdf::Model urdf_model;
    urdf_model.initString(urdf_string_);
    auto getSafeLimits = [&](const std::string& joint_name, double hard_min, double hard_max) -> std::pair<double, double> {
        // Default: we use hard limits
        double safe_min = hard_min;
        double safe_max = hard_max;

        // Ask URDF if there is a safety controller
        auto joint = urdf_model.getJoint(joint_name);
        if (joint && joint->safety) {
            double soft_min = joint->safety->soft_lower_limit;
            double soft_max = joint->safety->soft_upper_limit;

            // Validation logic: the soft limit must be "within" hard limits
            // Sometimes the parser returns 0 if not set, so we check if it's a reasonable value
            // (We assume that a valid limit is different from 0 or is explicitly more restrictive)
            
            // If soft_lower is more restrictive (greater) than hard_min, use it
            if (soft_min > hard_min && soft_min < hard_max) {
                safe_min = soft_min;
                RCLCPP_INFO(this->get_logger(), "  -> %s: Override Min Limit %.3f (Soft) vs %.3f (Hard)", 
                    joint_name.c_str(), safe_min, hard_min);
            } else { RCLCPP_INFO(this->get_logger(), " -> %s: Soft Lower Limit %.3f IGNORED (Hard Limit %.3f is more restrictive)", joint_name.c_str(), soft_min, hard_min); }

            // If soft_upper is more restrictive (less) than hard_max, use it
            if (soft_max < hard_max && soft_max > hard_min) {
                safe_max = soft_max;
                RCLCPP_INFO(this->get_logger(), "  -> %s: Override Max Limit %.3f (Soft) vs %.3f (Hard)", 
                    joint_name.c_str(), safe_max, hard_max);
            } else { RCLCPP_INFO(this->get_logger(), " -> %s: Soft Upper Limit %.3f IGNORED (Hard Limit %.3f is more restrictive)", joint_name.c_str(), soft_max, hard_max); }
        }
        double safety_margin = 0.05; 
        safe_min += safety_margin;
        safe_max -= safety_margin;
        return {safe_min, safe_max};
    };
    
    std::vector<std::string> head_names = {"arm_head_1_joint", "arm_head_2_joint", "arm_head_3_joint", "arm_head_4_joint", "arm_head_5_joint", "arm_head_6_joint", "arm_head_7_joint"};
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


    std::vector<std::string> left_names = {"arm_left_1_joint", "arm_left_2_joint", "arm_left_3_joint", "arm_left_4_joint", "arm_left_5_joint", "arm_left_6_joint", "arm_left_7_joint"}; 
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

    std::vector<std::string> right_names = {"arm_right_1_joint", "arm_right_2_joint", "arm_right_3_joint", "arm_right_4_joint", "arm_right_5_joint", "arm_right_6_joint", "arm_right_7_joint"}; 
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

    // Central Configuration for Posture Reference (can be tuned or made a parameter)
    q_neutral_.resize(n_dof_);
    for(int i=0; i<q_neutral_.size(); ++i) {
             q_neutral_(i) = (q_min_lims_[i] + q_max_lims_[i]) / 2.0;
         }
    
    // Cache Frame IDs
    ee_opt_id_ = model_.getFrameId("camera_optical_frame");
    ee_left_id_ = model_.getFrameId("gripper_left_grasping_link");
    ee_right_id_ = model_.getFrameId("gripper_right_grasping_link");

    // Cache Offsets
    left_col_offset_ = head_arm_indices_v_.size();
    right_col_offset_ = head_arm_indices_v_.size() + left_arm_indices_v_.size();
    
    // 2. Init ROS Communication
    joint_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
        "/joint_states", 10, std::bind(&QPControllerNode::jointStateCallback, this, std::placeholders::_1));
    
    cbf_sub_ = this->create_subscription<triago_cbf_msgs::msg::CBFParams>(
        "/triago/cbf_results", 10, std::bind(&QPControllerNode::cbfCallback, this, std::placeholders::_1));

    camera_info_sub_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
        "/camera_head_camera_rgbd/color/camera_info", rclcpp::SensorDataQoS(), std::bind(&QPControllerNode::cameraInfoCallback, this, std::placeholders::_1));

    target_sub_right_ = this->create_subscription<triago_qp_msgs::msg::QpTarget>(
        "/qp/target_state/right", 10, std::bind(&QPControllerNode::targetRightCallback, this, std::placeholders::_1));

    target_sub_left_ = this->create_subscription<triago_qp_msgs::msg::QpTarget>(
        "/qp/target_state/left", 10, std::bind(&QPControllerNode::targetLeftCallback, this, std::placeholders::_1));

    cmd_pub_left = this->create_publisher<std_msgs::msg::Float64MultiArray>("/arm_left_joint_space_controller_vel/joint_velocity_cmd", 10);
    cmd_pub_right = this->create_publisher<std_msgs::msg::Float64MultiArray>("/arm_right_joint_space_controller_vel/joint_velocity_cmd", 10);
    cmd_pub_head = this->create_publisher<std_msgs::msg::Float64MultiArray>("/arm_head_joint_space_controller_vel/joint_velocity_cmd", 10); 


    slack_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("/qp_debug/slack", 10);
    slack_vis_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("/qp_debug/slack_vision", 10);
    lambda_clf_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("/qp_debug/clf_lambdas", 10);
    manip_info_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("/qp_debug/manip_info", 10);
    real_state_pub_ = this->create_publisher<triago_qp_msgs::msg::QpState>("/qp_debug/ee_real", 10);
    lagrange_cbf_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("/qp_debug/lagrange_cbf_multipliers", 10);
    lagrange_joints_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("/qp_debug/lagrange_joints_multipliers", 10);
    lagrange_vision_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("/qp_debug/lagrange_vision_multipliers", 10);
    freq_qp_pub_ = this->create_publisher<std_msgs::msg::Float64>("/qp_debug/freq_qp", 10);
    vision_cbf_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("/qp/cbf_vision_constraint", 10);
    // Loop at 100Hz
    timer_ = this->create_wall_timer(std::chrono::milliseconds(10), std::bind(&QPControllerNode::controlLoop, this));
}

void QPControllerNode::initCasadiSolver() {
    // --- SYMBOLIC PROBLEM DEFINITION ---
    
    // Optimization variables: [u (velocity), delta (slack)]
    MX u = MX::sym("u", n_dof_);
    MX delta = MX::sym("delta", n_dof_);
    MX delta_vis = MX::sym("delta_vis", 2); 
    MX x_opt = vertcat(u, delta, delta_vis); // Full optimization variable vector (for CasADi)

    // Parameters (Values that change at each iteration)
    MX H_cbf_sym = MX::sym("H_cbf", MAX_CBF_CONSTRAINTS, n_dof_); // CBF constraint matrix
    MX d_cbf_sym = MX::sym("d_cbf", MAX_CBF_CONSTRAINTS);
    MX J_clf_sym = MX::sym("J_clf", 12, n_dof_); // Full Jacobian: 12 rows (pos_left, rot_left, pos_right, rot_right) x n_dof columns
    MX e_clf_sym = MX::sym("e_clf", 12);         // Pose error (12D: 3 pos_left, 3 rot_left, 3 pos_right, 3 rot_right) 
    MX v_des_sym = MX::sym("v_des", 12);       // Desired end-effector velocity (from CLF formulation)
    // MX lambda_clf = MX::sym("lambda", 1);       // CLF gain
    MX lambda_left = MX::sym("lambda_left", 1);
    MX lambda_right = MX::sym("lambda_right", 1);
    MX u_posture_ref = MX::sym("u_posture", n_dof_); // Preferred posture velocity (e.g. towards central configuration)
    MX u_previous_cmd = MX::sym("u_previous", n_dof_); // Previous velocity command
    MX A_vis_left_sym = MX::sym("A_vis_left", 1, n_dof_);
    MX b_vis_left_sym = MX::sym("b_vis_left", 1);
    MX A_vis_right_sym = MX::sym("A_vis_right", 1, n_dof_);
    MX b_vis_right_sym = MX::sym("b_vis_right", 1);
    MX q_local_sym = MX::sym("q_local", n_dof_);      // Value of joint positions for joint limit constraints
    MX alpha_joints = MX::sym("alpha_joints", 1); // Tuning gain for joint limits


    // --- 1. Cost Function ---
    // 1. Create a targeted weighting vector for velocities
    std::vector<double> weight_vel_vec(n_dof_, 1.0); // Default all joints (Arms) to 1.0
    for(size_t i = 0; i < head_arm_indices_v_.size(); ++i) {
        weight_vel_vec[i] = 0.1; // Make the Head joints "cheap" and agile (0.1)
    }
    
    // Convert to a CasADi Dense Matrix (DM)
    casadi::DM W_vel = casadi::DM(weight_vel_vec);

    double weight_posture = 5.0; // 5.0 Weight for posture regularization 
    double weight_vel = 10.0;     // 20.0 changing from scalar to matrix changes the cbf vs clf geometric interpretation, so we need to retune this (tuning parameter) old 1.0
    // Base slack penalty derived from CBF tuning, can be further scaled if needed (NOT WORKING, CAUSES CHATTERING) 
    double weight_smooth = 0.0; // (100 smoothed but tracking was much worse) old 0.1 
    double weight_vis_slack = 100.0;

    // 1. Define the maximum conflict angle we want to tolerate before yielding to CBF
    // 90 degrees (M_PI/2) is the least aggressive, closer to 180 is more aggressive
    double theta_max_rad = 110 * (M_PI / 180.0); //or 120

    // 2. Calculate rho based on the amplification factor [cite: 315]
    double sin_theta = std::sin(theta_max_rad);
    double rho = 1.0 / (sin_theta * sin_theta);

    // 3. Select a gain margin kappa such that 1 < kappa < rho [cite: 316-317]
    double desired_kappa = 4.0; 
        
    // Guarantee that 1 < kappa < rho
    double kappa = (desired_kappa < rho) ? desired_kappa : (1.0 + (rho - 1.0) * 0.5);

    // 4. Solve for m and gamma [
    double weight_slack_base = (rho - kappa) / (kappa - 1.0);
    double weight_slack = weight_vel * weight_slack_base; // Scale the slack penalty based on the velocity weight
    //double gamma_param = (rho / weight_slack) + 1.0; 
     // Store for later use in the control loop
    double gamma_param = (rho / weight_slack_base) + 1.0; //to test
    gamma_param_ = gamma_param;

    std::cout << "QP Tuning Parameters: " << std::endl;
    std::cout << "  - theta_max_rad: " << theta_max_rad << " rad" << std::endl;
    std::cout << "  - rho: " << rho << std::endl;
    std::cout << "  - kappa: " << kappa << std::endl;
    std::cout << "  - weight_slack_base: " << weight_slack_base << std::endl;

    MX obj = 0.5 * weight_vel * mtimes(u.T(), u)  
           + 0.5 * weight_smooth * mtimes((u - u_previous_cmd).T(), (u - u_previous_cmd)) // Smoothness term 
           + 0.5 * weight_posture * mtimes((u - u_posture_ref).T(), (u - u_posture_ref)) 
           + 0.5 * weight_slack * mtimes(delta.T(), delta)
           + 0.5 * weight_vis_slack * mtimes(delta_vis.T(), delta_vis); // Slack penalty for vision constraints
           

    // --- 2. Constraints ---
    std::vector<MX> g; // Constraint vector
    std::vector<double> lbg_values, ubg_values; // Lower and Upper bounds numeric
    std::vector<double> lbx_values, ubx_values;
     
    // A. CBF Constraint: H * u <= d  =>  -inf <= H*u <= d
    g.push_back(mtimes(H_cbf_sym, u) - d_cbf_sym); 
    for(int i = 0; i < MAX_CBF_CONSTRAINTS; ++i) {
        lbg_values.push_back(-inf); 
        ubg_values.push_back(0.0); 
    } 

    // ==============================================================================
    // B. CLF Constraints (Decoupled Formulation for Left and Right Arms)
    // ==============================================================================
    
    // 1. Split the 12D error vector into two 6D vectors    
    MX e_clf_left = e_clf_sym(casadi::Slice(0, 6));
    MX e_clf_right = e_clf_sym(casadi::Slice(6, 12));
    
    // 2. Split the Desired Twists
    MX v_des_left = v_des_sym(casadi::Slice(0, 6));
    MX v_des_right = v_des_sym(casadi::Slice(6, 12));

    // 3. Split the Jacobians (taking all 21 columns to preserve full n_dof mapping)    
    MX J_clf_left = J_clf_sym(casadi::Slice(0, 6), casadi::Slice(0, n_dof_));
    MX J_clf_right = J_clf_sym(casadi::Slice(6, 12), casadi::Slice(0, n_dof_));

    // 4. Define Weights per arm (Pos: 1.0, Rot: 0.1)
    std::vector<double> w_diag_arm = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0}; 
    // std::vector<double> w_diag_arm = {1.0, 1.0, 1.0, 0.1, 0.1, 0.1}; 
    MX W_clf_arm = casadi::MX::diag(w_diag_arm);

    // // --- LEFT ARM CLF ---
    MX V_left = 0.5 * mtimes(e_clf_left.T(), mtimes(W_clf_arm, e_clf_left));
    MX LgV_left = mtimes(e_clf_left.T(), mtimes(W_clf_arm, J_clf_left));
    MX LfV_left = mtimes(e_clf_left.T(), mtimes(W_clf_arm, -v_des_left));
    MX a1_left = LfV_left + lambda_left * V_left;
    MX gamma_f_a1_left = if_else(a1_left >= 0.0, gamma_param * a1_left, a1_left);
    MX delta_left = delta(0); // Slack variable for left arm CLF constraint

    // Constraint formulation preserving your vectorial slack
    MX clf_constraint_left = gamma_f_a1_left + mtimes(LgV_left, u) + mtimes(LgV_left, delta);

    
    g.push_back(clf_constraint_left);
    lbg_values.push_back(-inf);
    ubg_values.push_back(0.0);
    

    // --- RIGHT ARM CLF ---
    MX V_right = 0.5 * mtimes(e_clf_right.T(), mtimes(W_clf_arm, e_clf_right));
    MX LgV_right = mtimes(e_clf_right.T(), mtimes(W_clf_arm, J_clf_right));
    MX LfV_right = mtimes(e_clf_right.T(), mtimes(W_clf_arm, -v_des_right));
    MX a1_right = LfV_right + lambda_right * V_right;
    MX gamma_f_a1_right = if_else(a1_right >= 0.0, gamma_param * a1_right, a1_right);


    
    // Constraint formulation preserving your vectorial slack
    MX clf_constraint_right = gamma_f_a1_right + mtimes(LgV_right, u) + mtimes(LgV_right, delta);


    g.push_back(clf_constraint_right);
    lbg_values.push_back(-inf);
    ubg_values.push_back(0.0);
    // ==============================================================================


    //C. Vision CBF Constraints: A_vis * u >= b_vis - slack  =>  -A_vis * u + slack >= -b_vis  =>  -inf <= -A_vis * u + slack + b_vis <= 0
    g.push_back(-mtimes(A_vis_left_sym, u) + b_vis_left_sym - delta_vis(0));
    lbg_values.push_back(-inf);
    ubg_values.push_back(0.0);

    g.push_back(-mtimes(A_vis_right_sym, u) + b_vis_right_sym - delta_vis(1));
    lbg_values.push_back(-inf);
    ubg_values.push_back(0.0);

    // D. Joint Limits constraints, h = (q_max-q)^T*(q-q_min) and then h_dot > -alpha*h
    // Constraint: -(dh_dq * u) - gamma * h <= 0
    // Note: In CasADi, multiplying two MX vectors with '*' does element-wise multiplication
    for (int i = 0; i < n_dof_; ++i) {
        MX h_val = (q_max_lims_[i] - q_local_sym(i)) * (q_local_sym(i) - q_min_lims_[i]);
        MX h_dot = (q_max_lims_[i] - 2*q_local_sym(i) + q_min_lims_[i])*u(i);
        MX joint_limit_constraint = -h_dot - alpha_joints * h_val;
        g.push_back(joint_limit_constraint);
        lbg_values.push_back(-inf);
        ubg_values.push_back(0.0);
        lbx_values.push_back(-v_max_lims_[i]); // Lower velocity limit
        ubx_values.push_back(v_max_lims_[i]);  // Upper velocity limit
    }

    for (int i = 0; i < delta.numel(); ++i) {
        lbx_values.push_back(-inf); 
        ubx_values.push_back(inf); 
    }

    for (int i = 0; i <delta_vis.numel(); ++i) {
        lbx_values.push_back(0.0); // Slack variables should be non-negative
        ubx_values.push_back(inf);
    }

    // --- 3. QP Solver ---
    MXDict qp = {{"x", x_opt}, {"f", obj}, {"g", vertcat(g)}, 
                 {"p", vertcat(std::vector<MX>{
                       reshape(H_cbf_sym, MAX_CBF_CONSTRAINTS*n_dof_, 1), 
                       d_cbf_sym, 
                       reshape(J_clf_sym, 12*n_dof_, 1),  // 12 error dimensions x n_dof columns = 12*n_dof elements
                       e_clf_sym, 
                       v_des_sym, 
                       lambda_left,
                       lambda_right,
                       u_posture_ref,
                       u_previous_cmd,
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
        {"polish", false}, 
        {"adaptive_rho", false}       
    };

    solver_ = qpsol("solver", "osqp", qp, opts);

    args_["lbg"] = lbg_values;
    args_["ubg"] = ubg_values;

    args_["lbx"] = lbx_values;
    args_["ubx"] = ubx_values;    
    J_left_full_.resize(6, model_.nv);
    J_right_full_.resize(6, model_.nv);
    J_tot_.resize(12, n_dof_);
    
    J_head_optical_local_.resize(6, model_.nv);
    J_head_optical_local_red_.resize(6, n_dof_);
    J_left_red_.resize(6, n_dof_);
    J_right_red_.resize(6, n_dof_);
    
    R_block_base_to_opt_ = Eigen::MatrixXd::Zero(6, 6);
    A_vis_left_joint.resize(1, n_dof_);
    A_vis_right_joint.resize(1, n_dof_);

}


void QPControllerNode::controlLoop() {


    static auto last_loop_time = std::chrono::steady_clock::now();
    auto current_loop_time = std::chrono::steady_clock::now();
    double dt_loop = std::chrono::duration<double>(current_loop_time - last_loop_time).count();
    // static rclcpp::Time last_loop_time = this->now();
    // rclcpp::Time current_loop_time = this->now();
    // auto dt_loop = (current_loop_time - last_loop_time).seconds();
    last_loop_time = current_loop_time;

    if (dt_loop > 0.0) {
        std_msgs::msg::Float64 freq_msg;
        freq_msg.data = 1.0 / dt_loop;
        freq_qp_pub_->publish(freq_msg);
    }

    if (!solver_initialized_ ||!state_received_ || !cbf_received_  || !urdf_received_ ) return;
    Eigen::VectorXd q_local;
    Eigen::VectorXd v_local;

    {
        // Lock mutex only for the time of copying (a few microseconds)
        std::lock_guard<std::mutex> lock(state_mutex_);
        q_local = q_current_; 
        v_local = v_current_;
    }

    if (u_prev_cmd_.size()!=n_dof_) {
        u_prev_cmd_ = Eigen::VectorXd::Zero(n_dof_);
    }
    
    auto start_time = std::chrono::steady_clock::now();
    //rclcpp::Time start_time = this->now();

    // 1. Update Kinematics (Pinocchio)
    pinocchio::forwardKinematics(model_, data_, q_local,v_local);
    pinocchio::updateFramePlacements(model_, data_);
    pinocchio::computeJointJacobians(model_, data_, q_local);

    // 2. Calculate Error and Jacobian for CLF 
    Eigen::VectorXd pose_curr(12);      // Current pose: [p_left, rpy_left, p_right, rpy_right]
    Eigen::VectorXd target_pose(12);    // Desired pose: [p_left, rpy_left, p_right, rpy_right]
    Eigen::VectorXd error_vec(12);      // Error vector: [pos_err_left, rot_err_left, pos_err_right, rot_err_right]
    Eigen::VectorXd twist_des(12);      // Desired twist: [v_left, w_left, v_right, w_right] (but we use only linear for CLF)
    {
        std::lock_guard<std::mutex> lock(state_mutex_); 
        pos_left_curr_ = data_.oMf[ee_left_id_].translation();
        pos_right_curr_ = data_.oMf[ee_right_id_].translation();
        R_left_curr_ = data_.oMf[ee_left_id_].rotation();
        R_right_curr_ = data_.oMf[ee_right_id_].rotation();

        // Extract RPY from current rotation matrices
        Eigen::Vector3d ypr_left = R_left_curr_.eulerAngles(2, 1, 0);
        Eigen::Vector3d rpy_left_curr(ypr_left(2), ypr_left(1), ypr_left(0));
        Eigen::Vector3d ypr_right = R_right_curr_.eulerAngles(2, 1, 0);
        Eigen::Vector3d rpy_right_curr(ypr_right(2), ypr_right(1), ypr_right(0));
        
        // Current pose: [p_left, rpy_left, p_right, rpy_right]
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
        
        
        // Compute and cache errors (used both for CLF and tolerance checks)
        pos_err_left_ = pos_left_curr_ - target_pos_left_;
        pos_err_right_ = pos_right_curr_ - target_pos_right_;
        rot_err_left_ = pinocchio::log3(R_left_curr_ * R_des_left_.transpose());
        rot_err_right_ = pinocchio::log3(R_right_curr_ * R_des_right_.transpose());
        
        // Full 12D error: [pos_err_left, rot_err_left, pos_err_right, rot_err_right]
        target_pose << target_pos_left_, target_rot_left_, target_pos_right_, target_rot_right_;
        error_vec << pos_err_left_, rot_err_left_, pos_err_right_, rot_err_right_;
        twist_des << v_des_left_, w_des_left_, v_des_right_, w_des_right_;

    } 
    
    Eigen::VectorXd current_error = error_vec;

    J_left_full_.setZero();
    pinocchio::getFrameJacobian(model_, data_, ee_left_id_, pinocchio::LOCAL_WORLD_ALIGNED, J_left_full_); // TODO: pinocchio expects a J that is 6xallDOF not only n_dof that is only arms
    J_right_full_.setZero(); 
    pinocchio::getFrameJacobian(model_, data_, ee_right_id_, pinocchio::LOCAL_WORLD_ALIGNED, J_right_full_); // TODO: pinocchio expects a J that is 6xallDOF not only n_dof that is only arms
    J_tot_.setZero();

    for (size_t i = 0; i < left_arm_indices_v_.size(); ++i) {
        int idx_v = left_arm_indices_v_[i];
            J_tot_.block(0, i + left_col_offset_, 6, 1) = J_left_full_.col(idx_v);
    }
    
    for (size_t i = 0; i < right_arm_indices_v_.size(); ++i) {
        int idx_v = right_arm_indices_v_[i];
           J_tot_.block(6, i + right_col_offset_, 6, 1) = J_right_full_.col(idx_v);
    }

    double damping_factor = 0.01;
    Eigen::MatrixXd J_J_T = J_tot_ * J_tot_.transpose();
    Eigen::MatrixXd identity = Eigen::MatrixXd::Identity(J_tot_.rows(), J_tot_.rows());
    
    Eigen::MatrixXd J_pinv_damped = J_tot_.transpose() * (J_J_T + (damping_factor * damping_factor) * identity).inverse();
    Eigen::MatrixXd NullSpaceProjector = Eigen::MatrixXd::Identity(n_dof_, n_dof_) - J_pinv_damped * J_tot_;

    //if(camera_info_received_) {
     if(0){    // DISABLE VISION CONSTRAINTS TEMPORARILY
        pinocchio::FrameIndex gripper_left_id = model_.getFrameId("gripper_left_grasping_link");
        pinocchio::FrameIndex gripper_right_id = model_.getFrameId("gripper_right_grasping_link");
        // 1. Get Head Jacobian
        J_head_optical_local_.setZero();
        pinocchio::getFrameJacobian(model_, data_, ee_opt_id_, pinocchio::LOCAL, J_head_optical_local_);

        // 2. Reduce to controlled DoFs (using pre-allocated matrices)
        for (size_t i = 0; i < head_arm_indices_v_.size(); ++i) J_head_optical_local_red_.col(i) = J_head_optical_local_.col(head_arm_indices_v_[i]);
        for (size_t i = 0; i < left_arm_indices_v_.size(); ++i)  J_left_red_.col(left_col_offset_ + i) = J_left_full_.col(left_arm_indices_v_[i]);
        for (size_t i = 0; i < right_arm_indices_v_.size(); ++i) J_right_red_.col(right_col_offset_ + i) = J_right_full_.col(right_arm_indices_v_[i]);

        // 3. Update Rotation Matrix
        Eigen::Matrix3d R_base_to_opt = data_.oMf[ee_opt_id_].rotation().transpose();
        R_block_base_to_opt_.block<3,3>(0,0) = R_base_to_opt;
        R_block_base_to_opt_.block<3,3>(3,3) = R_base_to_opt;

        // 4. Extract arm velocities
        Eigen::VectorXd v_left_red = Eigen::VectorXd::Zero(n_dof_);
        Eigen::VectorXd v_right_red = Eigen::VectorXd::Zero(n_dof_);
        for(size_t i = 0; i < left_arm_indices_v_.size(); ++i) v_left_red(left_col_offset_ + i) = v_local(left_arm_indices_v_[i]);
        for(size_t i = 0; i < right_arm_indices_v_.size(); ++i) v_right_red(right_col_offset_ + i) = v_local(right_arm_indices_v_[i]);

        // 5. Call the DRY method
        computeVisionConstraint("Left", gripper_left_id, J_left_red_, v_left_red, A_vis_left_joint, b_vis_left_active);
        computeVisionConstraint("Right", gripper_right_id, J_right_red_, v_right_red, A_vis_right_joint, b_vis_right_active);

    } else {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000, 
            "[VISION DEBUG] Camera info NOT received. Vision constraints inactive!");
        A_vis_left_joint.setZero();
        A_vis_right_joint.setZero();
    }

    // // --- Manipulability Reference Computation ---

    // const double w_thresh = 0.03;     // Soglia di singolarità definita in precedenza
    const double lambda_base = 3.0; //Rate di decadimento esponenziale nominale
    
    // 1. Estrazione degli Jacobiani attivi (Gradi di libertà effettivi per braccio)
    int num_left_joints = left_arm_indices_v_.size();
    int num_right_joints = right_arm_indices_v_.size();
    
    Eigen::MatrixXd J_left_active = J_tot_.block(0, left_col_offset_, 6, num_left_joints);
    Eigen::MatrixXd J_right_active = J_tot_.block(6, right_col_offset_, 6, num_right_joints);
    
    // 2. Calcolo dell'Indice di Manipolabilità di Yoshikawa (w)
    double det_left = std::max(0.0, (J_left_active * J_left_active.transpose()).determinant());
    double det_right = std::max(0.0, (J_right_active * J_right_active.transpose()).determinant());
    
    double w_left = std::sqrt(det_left);
    double w_right = std::sqrt(det_right);

    double lambda_left = lambda_base; 
    double lambda_right = lambda_base;
    
    // // 3. Funzione Lambda per l'interpolazione fluida C1 (Hermite Smooth-Step)
    // // [Deduzione Logica] Usiamo un polinomio cubico per evitare salti nel gradiente
    // auto compute_rho = [](double w, double thresh) -> double {
    //     // if (w >= thresh) return 1.0;
    //     // if (w <= thresh) return 0.0;
    //     //double x = w / thresh;
    //     return 1 / (1.0 + std::exp(-100.0 * (w - thresh))); // Sigmoide con transizione centrata sulla soglia
    // };
    
    // // 4. Calcolo dei fattori di scala indipendenti
    // double rho_left = compute_rho(w_left, w_thresh);
    // double rho_right = compute_rho(w_right, w_thresh);
    
    // // 5. Calcolo del guadagno di Lyapunov adattivo
    // double lambda_left = lambda_base * rho_left;
    // double lambda_right = lambda_base * rho_right;

    
    // // ==============================================================================
    // // [DIAGNOSTIC TEST] LgV Vanishing Gradient Detection (Jankovic CLF Conflict)
    // // ==============================================================================
    
    // // 1. Reconstruct numerical weights (Matches your CasADi W_clf_arm)
    // Eigen::VectorXd w_diag_arm_num(6);
    // w_diag_arm_num << 1.0, 1.0, 1.0, 0.1, 0.1, 0.1; 
    // Eigen::MatrixXd W_clf_arm_num = w_diag_arm_num.asDiagonal();

    // // 2. Compute LgV numerically for both arms: LgV = e^T * W * J
    // Eigen::VectorXd e_left_num = current_error.segment(0, 6);
    // Eigen::VectorXd e_right_num = current_error.segment(6, 6);
    
    // Eigen::RowVectorXd LgV_left_num = e_left_num.transpose() * W_clf_arm_num * J_left_active;
    // Eigen::RowVectorXd LgV_right_num = e_right_num.transpose() * W_clf_arm_num * J_right_active;

    // double LgV_left_norm = LgV_left_num.norm();
    // double LgV_right_norm = LgV_right_num.norm();

    // // 3. Compute the expected scalar demand a1
    // Eigen::VectorXd v_des_left_num = twist_des.segment(0, 6);
    // Eigen::VectorXd v_des_right_num = twist_des.segment(6, 6);

    // double V_left_num = 0.5 * e_left_num.transpose() * W_clf_arm_num * e_left_num;
    // double V_right_num = 0.5 * e_right_num.transpose() * W_clf_arm_num * e_right_num;

    // double LfV_left_num = -e_left_num.transpose() * W_clf_arm_num * v_des_left_num;
    // double LfV_right_num = -e_right_num.transpose() * W_clf_arm_num * v_des_right_num;

    // double a1_left_num = LfV_left_num + (lambda_left * V_left_num);
    // double a1_right_num = LfV_right_num + (lambda_right * V_right_num);

    // // Apply the Jankovic gamma function logic
    // // Uses gamma_param_ stored during initCasadiSolver
    // double gamma_a1_left_num = (a1_left_num >= 0.0) ? (gamma_param_ * a1_left_num) : a1_left_num;
    // double gamma_a1_right_num = (a1_right_num >= 0.0) ? (gamma_param_ * a1_right_num) : a1_right_num;

    // // 4. Calculate the "Required Effort Ratio"
    // // If LgV is tiny but gamma_a1 is positive, this ratio explodes to infinity.
    // double eps_safe = 1e-6;
    // double effort_ratio_left = std::abs(gamma_a1_left_num) / (LgV_left_norm + eps_safe);
    // double effort_ratio_right = std::abs(gamma_a1_right_num) / (LgV_right_norm + eps_safe);

    // // ==============================================================================
    // // [DIAGNOSTIC TEST 2] Directional Volatility Proof (Cosine Similarity)
    // // ==============================================================================
    
    // // Static variables to remember the state from the previous 5ms loop
    // static Eigen::RowVectorXd prev_LgV_left;
    // static Eigen::RowVectorXd prev_LgV_right;
    // static Eigen::VectorXd prev_q_local;
    // static bool is_first_volatility_run = true;
    // double delta_q_norm = 0.0;
    // double angle_left_deg = 0.0;
    // double angle_right_deg = 0.0;

    // if (is_first_volatility_run) {
    //     prev_LgV_left = LgV_left_num;
    //     prev_LgV_right = LgV_right_num;
    //     prev_q_local = q_local;
    //     is_first_volatility_run = false;
    // } else {
    //     // 1. Measure the actual physical movement of the robot in the last 5ms
    //     delta_q_norm = (q_local - prev_q_local).norm();

    //     // 2. Calculate the Cosine Similarity (Dot Product / Product of Norms)
    //     double cos_sim_left = 1.0;
    //     if (LgV_left_norm > 1e-6 && prev_LgV_left.norm() > 1e-6) {
    //         cos_sim_left = LgV_left_num.dot(prev_LgV_left) / (LgV_left_norm * prev_LgV_left.norm());
    //     }

    //     double cos_sim_right = 1.0;
    //     if (LgV_right_norm > 1e-6 && prev_LgV_right.norm() > 1e-6) {
    //         cos_sim_right = LgV_right_num.dot(prev_LgV_right) / (LgV_right_norm * prev_LgV_right.norm());
    //     }

    //     // 3. Convert Cosine Similarity to an Angle in Degrees for readability
    //     // std::clamp prevents NaN errors if floating point precision causes cos_sim to be 1.0000001
    //     angle_left_deg = std::acos(std::clamp(cos_sim_left, -1.0, 1.0)) * (180.0 / M_PI);
    //     angle_right_deg = std::acos(std::clamp(cos_sim_right, -1.0, 1.0)) * (180.0 / M_PI);

    //     // 5. Save current state for the next iteration
    //     prev_LgV_left = LgV_left_num;
    //     prev_LgV_right = LgV_right_num;
    //     prev_q_local = q_local;
    // }
    //     RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
    //         "\n=== [MATHEMATICAL CONFLICT DETECTED] ===\n"
    //         " LgV term is vanishing while CLF demand is active!\n"
    //         " [LEFT]  Demand (gamma*a1): %8.5f | LgV Norm: %8.5f | Required Effort Ratio: %8.2f\n"
    //         " [RIGHT] Demand (gamma*a1): %8.5f | LgV Norm: %8.5f | Required Effort Ratio: %8.2f\n"
    //         "\n=== [DIRECTIONAL VOLATILITY PROVED] ===\n"
    //             " The CLF constraint plane is violently rotating while the robot barely moves!\n"
    //             " Physical Joint Movement (Delta q): %.6f rad\n"
    //             " [LEFT]  LgV Rotation Angle: %6.2f degrees\n"
    //             " [RIGHT] LgV Rotation Angle: %6.2f degrees\n"
    //             "=======================================",
    //         gamma_a1_left_num, LgV_left_norm, effort_ratio_left,
    //         gamma_a1_right_num, LgV_right_norm, effort_ratio_right, 
    //         delta_q_norm, angle_left_deg, angle_right_deg);


    Eigen::VectorXd q_arms_curr(n_dof_);
    for(int i=0; i<n_dof_; ++i) {
        q_arms_curr(i) = q_local[joint_q_indices_[i]];
    }

    Eigen::VectorXd u_ref_null = Eigen::VectorXd::Zero(n_dof_);
    Eigen::VectorXd q_manip_ref = Eigen::VectorXd::Zero(n_dof_);

    const double k_manip = 10.0; // Tuning parameter: how aggressively to escape singularity
    const double eps = 1e-4;     // Perturbation step for numerical gradient

    u_ref_null.head(head_arm_indices_v_.size()).setZero(); // Preferred posture velocity towards central configuration, scaled by gain
    Eigen::VectorXd grad_w_left = Eigen::VectorXd::Zero(left_arm_indices_v_.size());
    Eigen::VectorXd grad_w_right = Eigen::VectorXd::Zero(right_arm_indices_v_.size());

    for (int i = 0; i < left_arm_indices_v_.size(); ++i) {
            Eigen::VectorXd q_plus = q_local;
            // Perturb the specific joint
            q_plus(joint_q_indices_[left_col_offset_ + i]) += eps;
            
            // Forward kinematics for perturbed state
            pinocchio::computeJointJacobians(model_, data_, q_plus);
            pinocchio::updateFramePlacements(model_, data_);
            
            Eigen::MatrixXd J_plus_full(6, model_.nv);
            J_plus_full.setZero();
            pinocchio::getFrameJacobian(model_, data_, ee_left_id_, pinocchio::LOCAL_WORLD_ALIGNED, J_plus_full);
            
            Eigen::MatrixXd J_plus_active(6, left_arm_indices_v_.size());
            for (int j = 0; j < left_arm_indices_v_.size(); ++j) {
                J_plus_active.col(j) = J_plus_full.col(left_arm_indices_v_[j]);
            }
            
            double w_plus = std::sqrt(std::max(0.0, (J_plus_active * J_plus_active.transpose()).determinant()));
            grad_w_left(i) = (w_plus - w_left) / eps;
    }
    q_manip_ref.segment(left_col_offset_, left_arm_indices_v_.size()) = grad_w_left;
    

    for (int i = 0; i < right_arm_indices_v_.size(); ++i) {
            Eigen::VectorXd q_plus = q_local;
            q_plus(joint_q_indices_[right_col_offset_ + i]) += eps;
            
            pinocchio::computeJointJacobians(model_, data_, q_plus);
            pinocchio::updateFramePlacements(model_, data_);
            
            Eigen::MatrixXd J_plus_full(6, model_.nv);
            J_plus_full.setZero();
            pinocchio::getFrameJacobian(model_, data_, ee_right_id_, pinocchio::LOCAL_WORLD_ALIGNED, J_plus_full);
            
            Eigen::MatrixXd J_plus_active(6, right_arm_indices_v_.size());
            for (int j = 0; j < right_arm_indices_v_.size(); ++j) {
                J_plus_active.col(j) = J_plus_full.col(right_arm_indices_v_[j]);
            }
            
            double w_plus = std::sqrt(std::max(0.0, (J_plus_active * J_plus_active.transpose()).determinant()));
            grad_w_right(i) = (w_plus - w_right) / eps;
    }
    q_manip_ref.segment(right_col_offset_, right_arm_indices_v_.size()) = grad_w_right;

    u_ref_null = NullSpaceProjector * k_manip * q_manip_ref; // Project the manipulability gradient into the null space and scale by gain
   
    // Restore Pinocchio Data
    pinocchio::computeJointJacobians(model_, data_, q_local);
    pinocchio::updateFramePlacements(model_, data_);

    // ==============================================================================
    // [SR-CLF] Directional Error Relaxation via SVD (Task-Space Anisotropy)
    // ==============================================================================
    
    // const double sigma_thresh = 0.05; // Soglia sotto la quale inizia il rilassamento del task
    
    // Eigen::MatrixXd P_safe_left = Eigen::MatrixXd::Identity(6, 6);
    // Eigen::MatrixXd P_safe_right = Eigen::MatrixXd::Identity(6, 6);

    // Eigen::JacobiSVD<Eigen::MatrixXd> svd_left(J_left_active, Eigen::ComputeThinU | Eigen::ComputeThinV);
    // auto singular_values_left = svd_left.singularValues();
    // double min_sigma_left = singular_values_left(singular_values_left.size() - 1); // Estrai sigma minimo

    // if (min_sigma_left < sigma_thresh) {
    //     Eigen::VectorXd u_min_left = svd_left.matrixU().rightCols(1); // Estrai asse di singolarità
    //     double normalized_sigma = min_sigma_left / sigma_thresh;
    //     // Interpolazione C1 (Hermite)
    //     double alpha_filter_left = 1.0 - (normalized_sigma * normalized_sigma * (3.0 - 2.0 * normalized_sigma));
    //     // Costruzione proiettore
    //     P_safe_left = Eigen::MatrixXd::Identity(6, 6) - (alpha_filter_left * (u_min_left * u_min_left.transpose()));
    //     RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 100,
    //     "\n[SVD DEBUG LEFT ARM] Entering Singularity Zone!\n"
    //     " -> Sigma Min: %.5f (Thresh: %.3f)\n"
    //     " -> Alpha (Filter Intensity): %.4f\n"
    //     " -> Singular Direction (u_min):\n"
    //     "      [X: %5.2f, Y: %5.2f, Z: %5.2f]\n"
    //     "      [R: %5.2f, P: %5.2f, Y: %5.2f]",
    //     min_sigma_left, sigma_thresh, alpha_filter_left,
    //     u_min_left(0), u_min_left(1), u_min_left(2),
    //     u_min_left(3), u_min_left(4), u_min_left(5));
    // }

    // // --- RIGHT ARM DIRECTIONAL FILTER ---
    // Eigen::JacobiSVD<Eigen::MatrixXd> svd_right(J_right_active, Eigen::ComputeThinU | Eigen::ComputeThinV);
    // auto singular_values_right = svd_right.singularValues();
    // double min_sigma_right = singular_values_right(singular_values_right.size() - 1);

    // if (min_sigma_right < sigma_thresh) {
    //     Eigen::VectorXd u_min_right = svd_right.matrixU().rightCols(1);
    //     double normalized_sigma = min_sigma_right / sigma_thresh;
    //     double alpha_filter_right = 1.0 - (normalized_sigma * normalized_sigma * (3.0 - 2.0 * normalized_sigma));
    //     P_safe_right = Eigen::MatrixXd::Identity(6, 6) - (alpha_filter_right * (u_min_right * u_min_right.transpose()));
    //     RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 100,
    //     "\n[SVD DEBUG RIGHT ARM] Entering Singularity Zone!\n"
    //     " -> Sigma Min: %.5f (Thresh: %.3f)\n"
    //     " -> Alpha (Filter Intensity): %.4f\n"
    //     " -> Singular Direction (u_min):\n"
    //     "      [X: %5.2f, Y: %5.2f, Z: %5.2f]\n"
    //     "      [R: %5.2f, P: %5.2f, Y: %5.2f]",
    //     min_sigma_right, sigma_thresh, alpha_filter_right,
    //     u_min_right(0), u_min_right(1), u_min_right(2),
    //     u_min_right(3), u_min_right(4), u_min_right(5));
    // }

    // ==============================================================================
    // [SR-CLF] RIGOROUS DIRECTIONAL FILTER (Task-Space Anisotropy) & DIAGNOSTICS
    // ==============================================================================
    
    // TUNING PARAMETERS:
    const double sigma_thresh = 0.1; // 1. Start fading out the demand here
    const double sigma_limit = 0.06;  // 2. Demand is 100% killed here (QP shielded)
    
    Eigen::MatrixXd P_safe_left = Eigen::MatrixXd::Identity(6, 6);
    Eigen::MatrixXd P_safe_right = Eigen::MatrixXd::Identity(6, 6);

    // --- LEFT ARM DIRECTIONAL FILTER ---
    Eigen::JacobiSVD<Eigen::MatrixXd> svd_left(J_left_active, Eigen::ComputeThinU | Eigen::ComputeThinV);
    double min_sigma_left = svd_left.singularValues()(svd_left.singularValues().size() - 1);
    double alpha_filter_left = 0.0;
    Eigen::VectorXd u_min_left = Eigen::VectorXd::Zero(6);

    if (min_sigma_left < sigma_thresh) {
        u_min_left = svd_left.matrixU().rightCols(1); // Singular direction
        
        // Normalize sigma between limit (0.0) and thresh (1.0)
        double x = (min_sigma_left - sigma_limit) / (sigma_thresh - sigma_limit);
        x = std::clamp(x, 0.0, 1.0); // Protect against going outside bounds
        
        // C1 Smooth interpolation: if x=1 (at thresh), alpha=0. If x=0 (at limit), alpha=1.
        alpha_filter_left = 1.0 - (x * x * (3.0 - 2.0 * x)); 
        
        P_safe_left = Eigen::MatrixXd::Identity(6, 6) - (alpha_filter_left * (u_min_left * u_min_left.transpose()));
        
        // LOG DIAGNOSTICO SINISTRO
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 250,
            "\n[SVD DEBUG LEFT ARM] Entering Singularity Zone!\n"
            " -> Sigma Min: %.5f (Limit: %.3f | Thresh: %.3f)\n"
            " -> Alpha (Filter Intensity): %.4f\n"
            " -> Singular Direction (u_min):\n"
            "      [X: %5.2f, Y: %5.2f, Z: %5.2f]",
            min_sigma_left, sigma_limit, sigma_thresh, alpha_filter_left,
            u_min_left(0), u_min_left(1), u_min_left(2));
    }

    // --- RIGHT ARM DIRECTIONAL FILTER ---
    Eigen::JacobiSVD<Eigen::MatrixXd> svd_right(J_right_active, Eigen::ComputeThinU | Eigen::ComputeThinV);
    double min_sigma_right = svd_right.singularValues()(svd_right.singularValues().size() - 1);
    double alpha_filter_right = 0.0;
    Eigen::VectorXd u_min_right = Eigen::VectorXd::Zero(6);

    if (min_sigma_right < sigma_thresh) {
        u_min_right = svd_right.matrixU().rightCols(1);
        
        double x = (min_sigma_right - sigma_limit) / (sigma_thresh - sigma_limit);
        x = std::clamp(x, 0.0, 1.0);
        
        alpha_filter_right = 1.0 - (x * x * (3.0 - 2.0 * x));
        
        P_safe_right = Eigen::MatrixXd::Identity(6, 6) - (alpha_filter_right * (u_min_right * u_min_right.transpose()));
        
        // LOG DIAGNOSTICO DESTRO
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 250,
            "\n[SVD DEBUG RIGHT ARM] Entering Singularity Zone!\n"
            " -> Sigma Min: %.5f (Limit: %.3f | Thresh: %.3f)\n"
            " -> Alpha (Filter Intensity): %.4f\n"
            " -> Singular Direction (u_min):\n"
            "      [X: %5.2f, Y: %5.2f, Z: %5.2f]",
            min_sigma_right, sigma_limit, sigma_thresh, alpha_filter_right,
            u_min_right(0), u_min_right(1), u_min_right(2));
    }




    // Isola e proietta gli errori cartesiani fuori dal kernel della Jacobiana
    Eigen::VectorXd e_left_raw = current_error.segment(0, 6);
    Eigen::VectorXd e_right_raw = current_error.segment(6, 6);
    Eigen::VectorXd v_des_left_raw = twist_des.segment(0, 6);
    Eigen::VectorXd v_des_right_raw = twist_des.segment(6, 6);

    // Applica il filtro spaziale
    Eigen::VectorXd e_left_filtered = P_safe_left * e_left_raw;
    Eigen::VectorXd e_right_filtered = P_safe_right * e_right_raw;
    Eigen::VectorXd v_des_left_filtered = P_safe_left * v_des_left_raw;
    Eigen::VectorXd v_des_right_filtered = P_safe_right * v_des_right_raw;

    // Ricostruisci i vettori 12D filtrati per CasADi
    Eigen::VectorXd current_error_filtered(12);
    current_error_filtered << e_left_filtered, e_right_filtered;
    Eigen::VectorXd twist_des_filtered(12);
    twist_des_filtered << v_des_left_filtered, v_des_right_filtered;

    // Prepare Input for CasADi (Parameter Vector 'p')
    std::vector<double> p_values;
    
    // A. CBF Params (Flattened)
    Eigen::MatrixXd H_padded = Eigen::MatrixXd::Zero(MAX_CBF_CONSTRAINTS, n_dof_);
    Eigen::VectorXd d_padded = Eigen::VectorXd::Constant(MAX_CBF_CONSTRAINTS, 10); // 1e6 = Vincolo ignorato

    int current_cbf_rows = std::min((int)Hb_cbf_.rows(), MAX_CBF_CONSTRAINTS);
    if (current_cbf_rows > 0) {
        H_padded.topRows(current_cbf_rows) = Hb_cbf_.topRows(current_cbf_rows);
        d_padded.head(current_cbf_rows) = db_cbf_.head(current_cbf_rows);
    }

    // CasADi si aspetta le matrici appiattite in COLUMN-MAJOR
    // Quindi iteriamo prima per colonna e poi per riga
    for (int c = 0; c < n_dof_; ++c) {
        for (int r = 0; r < MAX_CBF_CONSTRAINTS; ++r) {
            p_values.push_back(H_padded(r, c));
        }
    }

    // Poi il vettore dei termini noti
    for (int r = 0; r < MAX_CBF_CONSTRAINTS; ++r) {
        p_values.push_back(d_padded(r));
    }


    // B. CLF Params (Flattened Jacobian + Error + Lambda)
    for(int c=0; c<n_dof_; ++c) 
        for(int r=0; r<12; ++r) 
             p_values.push_back(J_tot_(r, c));
    
    for(int i=0; i<current_error.size(); ++i) 
        p_values.push_back(current_error_filtered(i));
         //p_values.push_back(current_error(i));

    for (int i=0; i<twist_des.size(); ++i)
        p_values.push_back(twist_des_filtered(i));    
    // p_values.push_back(twist_des(i)); 


    p_values.push_back(lambda_left);  // Lambda adattivo per il braccio sinistro
    p_values.push_back(lambda_right); // Lambda adattivo per il braccio destro

    // C. Posture Reference

    for (int i=0; i<n_dof_; ++i) { 
        p_values.push_back(u_ref_null(i)); 
    }

    // D. Previous Command for Smoothness

    for (int i=0; i<n_dof_; ++i) { 
        p_values.push_back(u_prev_cmd_(i)); 
    }

    // E. Vision CBF Params

    for(int i=0; i<n_dof_; ++i) 
        p_values.push_back(A_vis_left_joint(0, i));

    p_values.push_back(b_vis_left_active);

    for(int i=0; i<n_dof_; ++i) 
        p_values.push_back(A_vis_right_joint(0, i));

    p_values.push_back(b_vis_right_active);

    // F. Joint Limit Constraint Params (current q for each joint)

    for(int i=0; i<n_dof_; ++i) 
        p_values.push_back(q_local[joint_q_indices_[i]]);

    p_values.push_back(0.5); // alpha_joints for joint limit constraints
 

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

        if (return_status != "solved" ) { //&& return_status != "solved inaccurate"
            RCLCPP_ERROR_THROTTLE(this->get_logger(), *this->get_clock(), 1000, 
                "QP Solver failed! Status: %s. EMERGENCY STOP!", return_status.c_str());
            
            // FRENATA DI EMERGENZA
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

        // // ==========================================
        // // TEST MATEMATICO DI SICUREZZA (QP vs TSID)
        // // ==========================================
        if (num_constraints_cbf_ > 0) {
            // Estraiamo la parte utile delle matrici CBF correnti
            int cbf_rows = std::min((int)Hb_cbf_.rows(), MAX_CBF_CONSTRAINTS);
            Eigen::MatrixXd H_check = Hb_cbf_.topRows(cbf_rows);
            Eigen::VectorXd d_check = db_cbf_.head(cbf_rows);
            
            // Calcoliamo H * u
            Eigen::VectorXd cbf_evaluation = H_check * u_cmd;
            
            bool qp_is_safe = true;
            for (int i = 0; i < cbf_rows; ++i) {
                // Se H*u è maggiore di d (con una piccolissima tolleranza numerica)
                if (cbf_evaluation(i) > d_check(i) + 1e-4) {
                    qp_is_safe = false;
                    RCLCPP_ERROR_THROTTLE(this->get_logger(), *this->get_clock(), 1000, 
                        "🚨 QP MATH FAILURE! Constraint %d violated by QP. H*u = %.4f, allowed d = %.4f", 
                        i, cbf_evaluation(i), d_check(i));
                }
            }
        
            if (qp_is_safe) {
                 // Se non vedi errori o warning, e il robot sbatte comunque:
                RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000, "✅ QP Math is strictly safe. If collision happens, TSID is the culprit.");
            }
        }
        // // ==========================================
        
        // 6. Publish Command        
        std_msgs::msg::Float64MultiArray cmd_msg_left;
        std_msgs::msg::Float64MultiArray cmd_msg_right;
        std_msgs::msg::Float64MultiArray cmd_msg_head;
        
        for(int i=0; i < (int)head_arm_indices_v_.size(); ++i) {
            cmd_msg_head.data.push_back(u_cmd(i));
        }
        
        for(int i=0; i < (int)left_arm_indices_v_.size(); ++i) {
            cmd_msg_left.data.push_back(u_cmd(i + left_col_offset_));
        }

        for(int i=0; i < (int)right_arm_indices_v_.size(); ++i) {
            cmd_msg_right.data.push_back(u_cmd(i + right_col_offset_));
        }       

        // =========================================================
        // Convergence / Stabilization Logic & Dashboard
        // =========================================================
        
        // 1. Define tolerances 
        const double VEL_TOLERANCE = 0.08;  //0.08  // Joint velocity near zero (rad/s)
        const double ERROR_TOLERANCE = 1e-3;  // Position error near zero (m)
        const int STABLE_TICKS_REQUIRED = 40; // Number of loops (e.g., 200ms) to confirm stability
        
        static int stable_ticks = 0;
        
        double u_norm = u_cmd.norm();
        double current_error_norm = current_error.norm();
        double v_current_norm = v_local.norm();
        Eigen::VectorXd current_slack(n_dof_);
        Eigen::VectorXd current_delta_vis(2);
        for (int i=0; i<n_dof_; ++i) {
            current_slack(i) = sol[n_dof_+ i];
        }
        current_delta_vis(0) = sol[2*n_dof_];
        current_delta_vis(1) = sol[2*n_dof_ + 1]; 

        double current_slack_norm = current_slack.norm(); // Extract slack variables norm
        double current_slack_left_norm = current_slack.segment(left_col_offset_, left_arm_indices_v_.size()).norm();
        double current_slack_right_norm = current_slack.segment(right_col_offset_, right_arm_indices_v_.size()).norm();
        
        // Condition A: Have we reached the target?
        bool is_at_target = (current_error_norm < ERROR_TOLERANCE);
        
        // Condition B: Is the robot stopped? (either finished or blocked)
        bool is_stuck_or_done = (v_current_norm < VEL_TOLERANCE);
        
        // Condition C: Are we blocked by an obstacle away from the target?
        bool is_blocked_by_obstacle = (is_stuck_or_done && !is_at_target && current_slack_norm > 1e-4);

        // Condition C: Are we blocked by Physic Simulation?
        bool is_blocked_by_physics = (is_stuck_or_done && !is_at_target && u_norm > 0.1 && !is_blocked_by_obstacle);

        if (is_at_target || is_stuck_or_done) {
            stable_ticks++;
        } else {
            stable_ticks = 0;
        }

        // Evaluate current state string for the dashboard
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

        // =========================================================

        cmd_pub_head->publish(cmd_msg_head);
        cmd_pub_left->publish(cmd_msg_left);
        cmd_pub_right->publish(cmd_msg_right);

        u_prev_cmd_ = u_cmd; 

        //auto end_time = this->now();
        // double elapsed_ms = (end_time - start_time).seconds() * 1000.0;
        auto end_time = std::chrono::steady_clock::now();   
        std::chrono::duration<double> elapsed_compute = end_time - start_time;

            // --- Debug Log Start ---
        // RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000, 
        //     "\n               QP CONTROLLER DASHBOARD                  \n"
        //     "  Current Status:      %s\n"
        //     "  Target Left:         [%.3f, %.3f, %.3f]\n"
        //     "  Pos Left:            [%.3f, %.3f, %.3f]\n"
        //     "  Target RPY Left:     [%.3f, %.3f, %.3f]\n"
        //     "  RPY Left:            [%.3f, %.3f, %.3f]\n"
        //     "  Target Right:        [%.3f, %.3f, %.3f]\n"
        //     "  Pos Right:           [%.3f, %.3f, %.3f]\n"
        //     "  Target RPY Right:    [%.3f, %.3f, %.3f]\n"
        //     "  RPY Right:           [%.3f, %.3f, %.3f]\n"
        //     "  Error Norm:          %.4f\n"
        //     "  Slack Left Norm:     %.4f\n"
        //     "  Slack Right Norm:    %.4f\n"
        //     "  Command Norm:        %.4f rad/s\n"
        //     "  Real Joint Vel Norm: %.4f rad/s\n"  
        //     "  Solve Time:          %.4f ms\n",
        //     current_status.c_str(),
        //     target_pose(0), target_pose(1), target_pose(2),
        //     pose_curr(0), pose_curr(1), pose_curr(2),
        //     target_pose(3), target_pose(4), target_pose(5),
        //     pose_curr(3), pose_curr(4), pose_curr(5),
        //     target_pose(6), target_pose(7), target_pose(8),
        //     pose_curr(6), pose_curr(7), pose_curr(8),
        //     target_pose(9), target_pose(10), target_pose(11),
        //     pose_curr(9), pose_curr(10), pose_curr(11),
        //     current_error_norm, current_slack_left_norm, current_slack_right_norm, u_norm, v_current_norm, elapsed_compute);

        static int loop_count = 0;
        if (loop_count++ % 10 == 0) {
            // A. SLACK variable
            std_msgs::msg::Float64MultiArray slack_msg;
            std_msgs::msg::Float64MultiArray slack_vis_msg;
            slack_msg.data.push_back(current_slack_left_norm);
            slack_msg.data.push_back(current_slack_right_norm);
            slack_pub_->publish(slack_msg);
            for(int i=0; i<current_delta_vis.size(); ++i) {
                slack_vis_msg.data.push_back(current_delta_vis(i));
            }
            slack_vis_pub_->publish(slack_vis_msg);


            // C. Real State (Plotter expects: [PosR, VelR, PosL, VelL] - 12 floats)
            // Compute Real Velocity via Jacobian (v_cart = J * v_joint)
            // Note: J_left_full_ is 6xNV. v_local is NV.
            Eigen::VectorXd twist_left_cart = J_left_full_ * v_local;
            Eigen::VectorXd twist_right_cart = J_right_full_ * v_local;
            Eigen::Quaterniond q_right_curr(R_right_curr_);
            Eigen::Quaterniond q_left_curr(R_left_curr_);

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
            
            real_state_pub_->publish(real_msg); //can additionall publish head state if needed

            // D. Lagrange Multipliers (Dual Variables)
            std::vector<double> lam_g = std::vector<double>(res_["lam_g"]);
            std::vector<double> lam_x = std::vector<double>(res_["lam_x"]);
            std_msgs::msg::Float64MultiArray lagrange_cbf_msg, lagrange_joints_msg, lagrange_vision_msg;

            if (lam_g.size()>1) {
                for(int i = 0; i < MAX_CBF_CONSTRAINTS; ++i) {
                    lagrange_cbf_msg.data.push_back(std::abs(lam_g[i])); // CBF constraints (first rows)
                }
                //skip one Lagrangian (CLF)
                lagrange_vision_msg.data.push_back(std::abs(lam_g[MAX_CBF_CONSTRAINTS + 1])); // Vision Left
                lagrange_vision_msg.data.push_back(std::abs(lam_g[MAX_CBF_CONSTRAINTS + 2])); // Vision Right
            }
            lagrange_cbf_pub_->publish(lagrange_cbf_msg);
            lagrange_vision_pub_->publish(lagrange_vision_msg);

            for(int i = 0; i < n_dof_; ++i) {
                lagrange_joints_msg.data.push_back(std::abs(lam_g[i]));
            }
            lagrange_joints_pub_->publish(lagrange_joints_msg);

            // E. Vision Cbf Value
            std_msgs::msg::Float64MultiArray vision_cbf_msg;
            vision_cbf_msg.data.push_back(h_val_left_);
            vision_cbf_msg.data.push_back(h_val_right_);
            vision_cbf_pub_->publish(vision_cbf_msg);

            // F. // E. Adaptive CLF Lambdas
            std_msgs::msg::Float64MultiArray lambda_msg;
            lambda_msg.data.push_back(lambda_left);
            lambda_msg.data.push_back(lambda_right);
            lambda_clf_pub_->publish(lambda_msg);

            std_msgs::msg::Float64MultiArray manipulability_msg;
            manipulability_msg.data.push_back(w_left);
            manipulability_msg.data.push_back(w_right);
            manip_info_pub_->publish(manipulability_msg);
        }

    } catch (std::exception& e) {
        RCLCPP_ERROR(this->get_logger(), "CasADi Error: %s", e.what());
    }

} 
void QPControllerNode::jointStateCallback(const sensor_msgs::msg::JointState::SharedPtr msg) {
    std::lock_guard<std::mutex> lock(state_mutex_);

    for (size_t i = 0; i < msg->name.size(); i++) {
        const std::string& name = msg->name[i];
        double position = msg->position[i];
        double velocity = msg->velocity[i];

        if (model_.existJointName(name)) {
            pinocchio::JointIndex joint_id = model_.getJointId(name);
            int q_idx = model_.joints[joint_id].idx_q();
            int v_idx = model_.joints[joint_id].idx_v();
            int nq = model_.joints[joint_id].nq();
            if(nq == 1) {
                q_current_[q_idx] = position;
                v_current_[v_idx] = velocity;
            }

             else if (nq == 2) {
                q_current_[q_idx] = cos(position);
                q_current_[q_idx + 1] = sin(position);                
             }
        }
    }

    if(!state_received_){
       RCLCPP_INFO(this->get_logger(), "First /joint_states msg received.");
       state_received_ = true;
    }
       

}

// ============================================================================
// Helper Functions - Part of QPControllerNode class
// ============================================================================

Eigen::Vector3d QPControllerNode::vee(const Eigen::Matrix3d& S) {
    // Extract vector from skew-symmetric matrix (inverse of skew operation)
    // For a skew-symmetric matrix S, vee(S) = [S(2,1); S(0,2); S(1,0)]
    Eigen::Vector3d v;
    v(0) = S(2, 1);
    v(1) = S(0, 2);
    v(2) = S(1, 0);
    return v;
}

Eigen::Matrix3d QPControllerNode::skew(const Eigen::Vector3d& v) {
    // Create skew-symmetric matrix from vector
    // skew([v1, v2, v3]) = [[0, -v3, v2], [v3, 0, -v1], [-v2, v1, 0]]
    Eigen::Matrix3d S;
    S << 0, -v(2), v(1),
         v(2), 0, -v(0),
         -v(1), v(0), 0;
    return S;
}

Eigen::Vector3d QPControllerNode::computeOrientationError(const Eigen::Matrix3d& R_des, const Eigen::Matrix3d& R_curr) {
    // Compute orientation error from rotation matrices
    // e_rot = 1/2 * vee(R_err - R_err^T) where R_err = R_des * R_curr^T
    Eigen::Matrix3d R_err = R_des * R_curr.transpose();
    Eigen::Matrix3d skew_err = R_err - R_err.transpose();
    return 0.5 * vee(skew_err);
}

void QPControllerNode::computeVisionConstraint(const std::string& arm_name, pinocchio::FrameIndex arm_ee_id, const Eigen::MatrixXd& J_arm_red, const Eigen::VectorXd& v_arm_red, Eigen::MatrixXd& A_vis_out, double& b_vis_out) 
{
    // Relative Transformation
    pinocchio::SE3 T_opt_to_hand = data_.oMf[ee_opt_id_].actInv(data_.oMf[arm_ee_id]);
    Eigen::Vector3d P_cam = T_opt_to_hand.translation();
    double Z = P_cam.z();

    // Singularity Protection
    if (Z <= 0.05) {
        A_vis_out.setZero();
        b_vis_out = 0.0;
        return;
    }

    // Normalized coordinates & Superellipse
    double X = P_cam.x() / Z;
    double Y = P_cam.y() / Z;
    double h_val = 1.0 - std::pow(std::abs(X - X_c_)/a_semiax_, p_) - std::pow(std::abs(Y - Y_c_)/b_semiax_, p_);

    Eigen::Matrix<double, 1, 2> dh_ds;
    dh_ds << -(p_ / a_semiax_) * std::pow(std::abs(X - X_c_), p_ - 1) * ((X - X_c_) > 0 ? 1.0 : -1.0),
             -(p_ / b_semiax_) * std::pow(std::abs(Y - Y_c_), p_ - 1) * ((Y - Y_c_) > 0 ? 1.0 : -1.0);

    Eigen::Matrix<double, 2, 6> L_s;
    L_s << -1.0/Z, 0.0,    X/Z,  X*Y,        -(1.0+X*X),  Y,
            0.0,  -1.0/Z,  Y/Z,  1.0+Y*Y,    -X*Y,       -X;

    Eigen::MatrixXd Gamma = Eigen::MatrixXd::Zero(6, 6);
    Gamma.block<3,3>(0,0) = -Eigen::Matrix3d::Identity();
    Gamma.block<3,3>(3,3) = -Eigen::Matrix3d::Identity();
    Gamma.block<3,3>(0,3) = -skew(P_cam);


    // A matrix (Head acting as decision variable, note the minus sign)
    for (size_t i = 0; i < head_arm_indices_v_.size(); ++i) {
        A_vis_out(0, i) = (dh_ds * L_s * J_head_optical_local_red_.col(i))(0,0);
    }

    // b vector (Arm acts as a disturbance)
    double disturbance = (dh_ds * L_s*  Gamma * R_block_base_to_opt_ * J_arm_red * v_arm_red)(0,0);
    
    const double safety_margin_vision = 0.2; 
    b_vis_out = -alpha_vis_ * (h_val - safety_margin_vision) - disturbance;
    
    if (arm_name == "Left") {
        h_val_left_ = h_val;
    } else if (arm_name == "Right") {
        h_val_right_ = h_val;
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
    double X_min, X_max, Y_min, Y_max;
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
       

    int marginal = 30;
    X_min = (marginal - camera_cx) / camera_fx;
    X_max = (camera_width - marginal - camera_cx) / camera_fx;
    Y_min = (marginal - camera_cy) / camera_fy;
    Y_max = (camera_height - marginal - camera_cy) / camera_fy;    
    
    X_c_ = (X_min + X_max) / 2.0;
    Y_c_ = (Y_min + Y_max) / 2.0;
    a_semiax_ = (X_max - X_min) / 2.0;
    b_semiax_ = (Y_max - Y_min) / 2.0;
    
    camera_info_received_ = true;
    RCLCPP_INFO(this->get_logger(), "Camera Info received. Intrinsic: fx=%.2f, fy=%.2f, cx=%.2f, cy=%.2f", camera_fx, camera_fy, camera_cx, camera_cy);
    }
    return;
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

}// namespace triago_qp_controller