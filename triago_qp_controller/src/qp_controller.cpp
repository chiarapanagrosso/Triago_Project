#include "triago_qp_controller/qp_controller.hpp"
#include <pinocchio/parsers/urdf.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>

using namespace casadi;


namespace triago_qp_controller {

QPControllerNode::QPControllerNode() : Node("qp_controller_node") {

    // 1. Builds Pinocchio Model (URDF path hardcoded per esempio, usa parameter server in prod)
    robot_description_sub_ = this->create_subscription<std_msgs::msg::String>(
        "/robot_description",
        rclcpp::QoS(rclcpp::KeepLast(1)).transient_local(),
        std::bind(&QPControllerNode::robotDescriptionCallback, this, std::placeholders::_1));
   
    auto start_time = std::chrono::steady_clock::now();
    rclcpp::Rate rate(10); // Check 100Hz
    
    while (!urdf_received_ && rclcpp::ok()) {
        rclcpp::spin_some(this->get_node_base_interface());
        
        // Controllo Timeout
        auto elapsed = std::chrono::steady_clock::now() - start_time;
        if (elapsed > std::chrono::seconds(10)) {
            RCLCPP_ERROR(this->get_logger(), "TIMEOUT: /robot_description not received within 5 seconds.");
            break; 
        }
        
        rate.sleep();
    }

    pinocchio::urdf::buildModelFromXML(urdf_string_, model_);


    // --- INJECT CUSTOM OPTICAL FRAME ---
    std::string camera_link_name = "gripper_head_camera_rgbd_link"; 
    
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
        // Default: usiamo i limiti hard
        double safe_min = hard_min;
        double safe_max = hard_max;

        // Chiediamo all'URDF se c'è un safety controller
        auto joint = urdf_model.getJoint(joint_name);
        if (joint && joint->safety) {
            double soft_min = joint->safety->soft_lower_limit;
            double soft_max = joint->safety->soft_upper_limit;

            // Logica di validazione: il soft limit deve essere "dentro" i limiti hard
            // A volte il parser restituisce 0 se non settato, quindi controlliamo se è un valore sensato
            // (Assumiamo che un limite valido sia diverso da 0 o che sia esplicitamente restrittivo)
            
            // Se soft_lower è più restrittivo (maggiore) di hard_min, usalo
            if (soft_min > hard_min && soft_min < hard_max) {
                safe_min = soft_min;
                RCLCPP_INFO(this->get_logger(), "  -> %s: Override Min Limit %.3f (Soft) vs %.3f (Hard)", 
                    joint_name.c_str(), safe_min, hard_min);
            } else { RCLCPP_INFO(this->get_logger(), " -> %s: Soft Lower Limit %.3f IGNORED (Hard Limit %.3f is more restrictive)", joint_name.c_str(), soft_min, hard_min); }

            // Se soft_upper è più restrittivo (minore) di hard_max, usalo
            if (soft_max < hard_max && soft_max > hard_min) {
                safe_max = soft_max;
                RCLCPP_INFO(this->get_logger(), "  -> %s: Override Max Limit %.3f (Soft) vs %.3f (Hard)", 
                    joint_name.c_str(), safe_max, hard_max);
            } else { RCLCPP_INFO(this->get_logger(), " -> %s: Soft Upper Limit %.3f IGNORED (Hard Limit %.3f is more restrictive)", joint_name.c_str(), soft_max, hard_max); }
        }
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

    // Central Configuration for Posture Reference (can be tuned or made a parameter)
    q_neutral_.resize(head_arm_indices_v_.size() + left_arm_indices_v_.size() + right_arm_indices_v_.size());
    for(int i=0; i<q_neutral_.size(); ++i) {
             q_neutral_(i) = (q_min_lims_[i] + q_max_lims_[i]) / 2.0;
         }
    
    // 2. Init ROS Communication
    joint_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
        "/joint_states", 10, std::bind(&QPControllerNode::jointStateCallback, this, std::placeholders::_1));
    
    cbf_sub_ = this->create_subscription<triago_cbf_msgs::msg::CBFParams>(
        "/triago/cbf_results", 10, std::bind(&QPControllerNode::cbfCallback, this, std::placeholders::_1));

    // vision_cbf_sub_ = this->create_subscription<triago_cbf_msgs::msg::CBFVision>(
    //     "/triago/cbf_vision_constraint", 10, std::bind(&QPControllerNode::visionCBFCallback, this, std::placeholders::_1));

    camera_info_sub_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
        "/gripper_head_camera_rgbd/color/camera_info", rclcpp::SensorDataQoS(), std::bind(&QPControllerNode::cameraInfoCallback, this, std::placeholders::_1));

    target_sub_right_ = this->create_subscription<std_msgs::msg::Float64MultiArray>(
        "/qp/target_state/right", 10, std::bind(&QPControllerNode::targetRightCallback, this, std::placeholders::_1));

    target_sub_left_ = this->create_subscription<std_msgs::msg::Float64MultiArray>(
        "/qp/target_state/left", 10, std::bind(&QPControllerNode::targetLeftCallback, this, std::placeholders::_1));

    cmd_pub_left = this->create_publisher<std_msgs::msg::Float64MultiArray>("/arm_left_joint_space_controller_vel/joint_velocity_cmd", 10);
    cmd_pub_right = this->create_publisher<std_msgs::msg::Float64MultiArray>("/arm_right_joint_space_controller_vel/joint_velocity_cmd", 10);
    cmd_pub_head = this->create_publisher<std_msgs::msg::Float64MultiArray>("/arm_head_joint_space_controller_vel/joint_velocity_cmd", 10); 


    slack_pub_ = this->create_publisher<std_msgs::msg::Float64>("/qp_debug/slack", 10);
    ref_state_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("/trajectory/reference_state", 10);
    real_state_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("/qp_debug/ee_real", 10);
    lagrange_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("/qp_debug/lagrange_multipliers", 10);
    freq_qp_pub_ = this->create_publisher<std_msgs::msg::Float64>("/qp_debug/freq_qp", 10);

    // Loop a 100Hz
    timer_ = this->create_wall_timer(std::chrono::milliseconds(10), std::bind(&QPControllerNode::controlLoop, this));
}

void QPControllerNode::initCasadiSolver() {
    // --- DEFINIZIONE SIMBOLICA DEL PROBLEMA ---
    
    // Variabili di Ottimizzazione: [u (velocity), delta (slack)]
    MX u = MX::sym("u", n_dof_);
    MX delta = MX::sym("delta", n_dof_);
    MX x_opt = vertcat(u, delta);

    // Parametri (Valori che cambiano ad ogni iterazione)
    MX H_cbf_sym = MX::sym("H_cbf", 1, n_dof_); // Assumiamo 1 vincolo CBF per ora
    MX d_cbf_sym = MX::sym("d_cbf", 1);
    MX J_clf_sym = MX::sym("J_clf", 6, n_dof_); // Jacobiano traslazionale (3xN)
    MX e_clf_sym = MX::sym("e_clf", 6);         // Errore posizione (Pos_curr - Pos_des)
    MX v_des_sym = MX::sym("v_des", 6);  
    MX lambda_clf = MX::sym("lambda", 1);       // Guadagno CLF
    MX u_posture_ref = MX::sym("u_posture", n_dof_); // Velocità di postura preferita (es. verso configurazione centrale)
    MX u_previous_cmd = MX::sym("u_previous", n_dof_); // Comando di velocità precedente
    MX A_vis_left_sym = MX::sym("A_vis_left", 1, n_dof_);
    MX b_vis_left_sym = MX::sym("b_vis_left", 1);
    MX A_vis_right_sym = MX::sym("A_vis_right", 1, n_dof_);
    MX b_vis_right_sym = MX::sym("b_vis_right", 1);

    // 1. Define the maximum conflict angle we want to tolerate before yielding to CBF
    // 90 degrees (M_PI/2) is the least aggressive, closer to 180 is more aggressive
    double theta_max_rad = 110 * (M_PI / 180.0); //or 120

    // 2. Calculate rho based on the amplification factor [cite: 315]
    double sin_theta = std::sin(theta_max_rad);
    double rho = 1.0 / (sin_theta * sin_theta);

    // 3. Select a gain margin kappa such that 1 < kappa < rho [cite: 316-317]
   double desired_kappa = 2.0; 
        
    // Guarantee that 1 < kappa < rho
    double kappa = (desired_kappa < rho) ? desired_kappa : (1.0 + (rho - 1.0) * 0.5);

    // 4. Solve for m and gamma [
    double weight_slack = (rho - kappa) / (kappa - 1.0);
    double gamma_param = (rho / weight_slack) + 1.0;


    // --- 1. Cost Function ---
    // 1. Create a targeted weighting vector for velocities
    std::vector<double> weight_vel_vec(n_dof_, 1.0); // Default all joints (Arms) to 10.0
    for(size_t i = 0; i < head_arm_indices_v_.size(); ++i) {
        weight_vel_vec[i] = 0.1; // Make the Head joints "cheap" and agile
    }
    
    // Convert to a CasADi Dense Matrix (DM)
    casadi::DM W_vel = casadi::DM(weight_vel_vec);

    double weight_posture = 0.1; 
    double weight_vel = 1.0;
    double weight_smooth = 0.1; 
    
    MX obj = 0.5 * weight_vel * mtimes(u.T(), u) 
        //    + 0.5 * mtimes(u.T(), W_vel * u) 
           + 0.5 * weight_smooth * mtimes((u - u_previous_cmd).T(), (u - u_previous_cmd)) // Term smoothness 
           + 0.5 * weight_posture * mtimes((u - u_posture_ref).T(), (u - u_posture_ref)) 
           + 0.5 * weight_slack * mtimes(delta.T(), delta);

    // --- 2. Constraints ---
    std::vector<MX> g; // Vettore dei vincoli
    std::vector<double> lbg_values, ubg_values; // Lower e Upper bounds numerici

    // A. CBF Constraint: H * u <= d  =>  -inf <= H*u <= d
    g.push_back(mtimes(H_cbf_sym, u) - d_cbf_sym); 
    lbg_values.push_back(-inf); 
    ubg_values.push_back(0.0); 

    // B. CLF Constraint: V_dot <= -lambda * V + delta
    // V = 0.5 * e^T * e
    // V_dot = e^T * (J * u - v_des)
    // Constraint: e^T * (J * u - v_des) - delta <= -lambda * V
    MX V_val = 0.5 * mtimes(e_clf_sym.T(), e_clf_sym);
    MX LgV = mtimes(e_clf_sym.T(), J_clf_sym);
    MX LfV = mtimes(e_clf_sym.T(), -v_des_sym);
    MX a1 = LfV + lambda_clf * V_val;
    MX gamma_f_a1 = if_else(a1 >= 0.0, gamma_param * a1, a1);
    MX clf_constraint = gamma_f_a1 + mtimes(LgV, u) + mtimes(LgV, delta);
    
    g.push_back(clf_constraint);
    lbg_values.push_back(-inf);
    ubg_values.push_back(0.0);

    //C. Vision CBF Constraints: A_vis * u >= b_vis - slack  =>  -A_vis * u + slack >= -b_vis  =>  -inf <= -A_vis * u + slack + b_vis <= 0
    g.push_back(-mtimes(A_vis_left_sym, u) + b_vis_left_sym);
    lbg_values.push_back(-inf);
    ubg_values.push_back(0.0);

    g.push_back(-mtimes(A_vis_right_sym, u) + b_vis_right_sym);
    lbg_values.push_back(-inf);
    ubg_values.push_back(0.0);

    // D. Box Constraints on u: q_min <= q_current + u*dt <= q_max  =>  (q_min - q_current)/dt <= u <= (q_max - q_current)/dt (Built at each iteration)

    // --- 3. Solver QP ---
    MXDict qp = {{"x", x_opt}, {"f", obj}, {"g", vertcat(g)}, 
                 {"p", vertcat(std::vector<MX>{
                       reshape(H_cbf_sym, n_dof_, 1), 
                       d_cbf_sym, 
                       reshape(J_clf_sym, 6*n_dof_, 1), 
                       e_clf_sym, 
                       v_des_sym, 
                       lambda_clf, 
                       u_posture_ref,
                       u_previous_cmd,
                       reshape(A_vis_left_sym, n_dof_, 1),
                       b_vis_left_sym,
                       reshape(A_vis_right_sym, n_dof_, 1),
                       b_vis_right_sym })}
                };
       
    Dict opts;
 
    opts["print_time"] = false;
    opts["osqp"] = Dict{{"verbose", false}};
    
    solver_ = qpsol("solver", "osqp", qp, opts);

    args_["lbg"] = lbg_values;
    args_["ubg"] = ubg_values;

}


void QPControllerNode::controlLoop() {


    // static auto last_loop_time = std::chrono::steady_clock::now();
    //auto current_loop_time = std::chrono::steady_clock::now();
    // double dt_loop = std::chrono::duration<double>(current_loop_time - last_loop_time).count();
    static rclcpp::Time last_loop_time = this->now();
    rclcpp::Time current_loop_time = this->now();
    auto dt_loop = (current_loop_time - last_loop_time).seconds();
    last_loop_time = current_loop_time;

    if (dt_loop > 0.0) {
        std_msgs::msg::Float64 freq_msg;
        freq_msg.data = 1.0 / dt_loop;
        freq_qp_pub_->publish(freq_msg);
    }

    if (!state_received_ || !cbf_received_  || !urdf_received_ ) return;
    Eigen::VectorXd q_local;
    Eigen::VectorXd v_local;

    {
        // Blocca il mutex solo per il tempo della copia (pochi microsecondi)
        std::lock_guard<std::mutex> lock(state_mutex_);
        q_local = q_current_; 
        v_local = v_current_;
    }

    if (u_prev_cmd_.size()!=n_dof_) {
        u_prev_cmd_ = Eigen::VectorXd::Zero(n_dof_);
    }
    
    // auto start_time = std::chrono::steady_clock::now();
    rclcpp::Time start_time = this->now();

    // 1. Update Kinematics (Pinocchio)
    pinocchio::forwardKinematics(model_, data_, q_local,v_local);
    pinocchio::updateFramePlacements(model_, data_);
    pinocchio::computeJointJacobians(model_, data_, q_local);

    // 2. Calculate Error and Jacobian for CLF 
    pinocchio::FrameIndex ee_left_id = model_.getFrameId("arm_left_tool_link");
    pinocchio::FrameIndex ee_right_id = model_.getFrameId("arm_right_tool_link");
    Eigen::VectorXd pos_curr(6);
    Eigen::VectorXd target_pos(6);
    Eigen::VectorXd v_des(6);
    {
        std::lock_guard<std::mutex> lock(state_mutex_); 
        pos_left_curr_ = data_.oMf[ee_left_id].translation();
        pos_right_curr_ = data_.oMf[ee_right_id].translation();
        pos_curr << pos_left_curr_, pos_right_curr_; //(left + right)

        // if (!target_left_received_ && !target_right_received_) {
        //     target_pose_left_ = pos_left_curr_; 
        //     target_pose_right_ = pos_right_curr_; 
        //     v_des_left_ = Eigen::Vector3d::Zero();
        //     v_des_right_ = Eigen::Vector3d::Zero();
        //     target_right_received_= true; 
        //     target_left_received_ = true;
        // } 
        
        if (!target_left_received_) {
            target_pose_left_ = pos_left_curr_; 
            v_des_left_ = Eigen::Vector3d::Zero();
            target_left_received_ = true;
        } 
        
        if (!target_right_received_) {
            target_pose_right_ = pos_right_curr_; 
            v_des_right_ = Eigen::Vector3d::Zero();
            target_right_received_= true;
        }
        
        target_pos << target_pose_left_, target_pose_right_;
        v_des << v_des_left_, v_des_right_;
        

    }

    Eigen::VectorXd current_error = pos_curr - target_pos; // e = p_des - p_curr

    //Pinocchio gives us the full Jacobian (6xallDOF), we need to reduce it to 6xn_dof for our controller that only controls the arms
    Eigen::MatrixXd J_left_full(6, model_.nv);
    J_left_full.setZero();
    pinocchio::getFrameJacobian(model_, data_, ee_left_id, pinocchio::LOCAL_WORLD_ALIGNED, J_left_full); // TO DO: pinocchio expects a J that is 6xallDOF not only n_dof that is only arms

    Eigen::MatrixXd J_right_full(6, model_.nv);
    J_right_full.setZero();
    pinocchio::getFrameJacobian(model_, data_, ee_right_id, pinocchio::LOCAL_WORLD_ALIGNED, J_right_full); // TO DO: pinocchio expects a J that is 6xallDOF not only n_dof that is only arms

    Eigen::MatrixXd J_tot(6, n_dof_);
    J_tot.setZero();
    int left_col_offset = head_arm_indices_v_.size();
    int right_col_offset = head_arm_indices_v_.size() + left_arm_indices_v_.size();


    for (size_t i = 0; i < left_arm_indices_v_.size(); ++i) {
        int idx_v = left_arm_indices_v_[i];
            
            // Top-Left Block: Effect of Left Arm on Left Hand
            J_tot.block(0, i + left_col_offset, 3, 1) = J_left_full.block(0, idx_v, 3, 1);
            
            // Bottom-Left Block: Effect of Left Arm on Right Hand (Should be 0, but good to fill)
            J_tot.block(3, i + left_col_offset, 3, 1) = J_right_full.block(0, idx_v, 3, 1);
    }
    
    for (size_t i = 0; i < right_arm_indices_v_.size(); ++i) {
        int idx_v = right_arm_indices_v_[i];
            // Top-Right Block: Effect of Right Arm on Left Hand (Should be 0)
            J_tot.block(0, i + right_col_offset, 3, 1) = J_left_full.block(0, idx_v, 3, 1);
            // Bottom-Right Block: Effect of Right Arm on Right Hand
            J_tot.block(3, i + right_col_offset, 3, 1) = J_right_full.block(0, idx_v, 3, 1);
    }

    Eigen::MatrixXd J_pinv = J_tot.completeOrthogonalDecomposition().pseudoInverse();
    Eigen::MatrixXd NullSpaceProjector = Eigen::MatrixXd::Identity(n_dof_, n_dof_) - J_pinv * J_tot;

    // 2. Reduce Head Jacobian to n_dof_ space (just like J_tot) maybe done wrong, check if the columns are correctly mapped to the head joints
    Eigen::MatrixXd A_vis_left_joint;
    Eigen::MatrixXd A_vis_right_joint; 
    double b_vis_left_active = 0.0;
    double b_vis_right_active = 0.0;
    
    if(camera_info_received_) {
        RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000, 
            "[VISION DEBUG] Camera info received. Processing vision constraints...");
            
        // ABSOLUTE POSES OF HANDS AND CAMERA OPTICAL FRAME
        pinocchio::FrameIndex ee_opt_id = model_.getFrameId("camera_optical_frame");
        pinocchio::FrameIndex ee_left_id = model_.getFrameId("arm_left_tool_link");
        pinocchio::FrameIndex ee_right_id = model_.getFrameId("arm_right_tool_link");

        //  Compute Relative Transformations (HANDS w.r.t OPTICAL FRAME)
        pinocchio::SE3 T_opt_to_left = data_.oMf[ee_opt_id].actInv(data_.oMf[ee_left_id]);
        pinocchio::SE3 T_opt_to_right = data_.oMf[ee_opt_id].actInv(data_.oMf[ee_right_id]);

        // Extract the translation part (vector from camera to each hand in the optical frame)
        Eigen::Vector3d o_co_opt_left = T_opt_to_left.translation();
        Eigen::Vector3d o_co_opt_right = T_opt_to_right.translation();

        // TRANSLATE 3D COORDINATES TO 2D IMAGE PLANE 
        double Z_left = o_co_opt_left.z();
        double X_left = o_co_opt_left.x() / Z_left;
        double Y_left = o_co_opt_left.y() / Z_left;

        double Z_right = o_co_opt_right.z();
        double X_right = o_co_opt_right.x() / Z_right;
        double Y_right = o_co_opt_right.y() / Z_right;

        // Compute h_left and h_right (signed distances from the visibility boundary, positive if visible, negative if not)
        double h_val_left = 1.0 - std::pow((X_left - X_c_)/a_semiax_, p_) - std::pow((Y_left - Y_c_)/b_semiax_, p_);
        double h_val_right = 1.0 - std::pow((X_right - X_c_)/a_semiax_, p_) - std::pow((Y_right - Y_c_)/b_semiax_, p_);

        RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000, 
            "[VISION DEBUG] h_val_left=%.4f, h_val_right=%.4f | X_left=%.4f, Y_left=%.4f | X_right=%.4f, Y_right=%.4f",
            h_val_left, h_val_right, X_left, Y_left, X_right, Y_right);

        Eigen::Matrix<double, 1, 2> dh_ds_left;
        dh_ds_left << -(p_ / a_semiax_) * std::pow(std::abs(X_left - X_c_), p_ - 1) * ((X_left - X_c_) > 0 ? 1 : -1),
             -(p_ / b_semiax_) * std::pow(std::abs(Y_left - Y_c_), p_ - 1) * ((Y_left - Y_c_) > 0 ? 1 : -1);
        Eigen::Matrix<double, 1, 2> dh_ds_right;
        dh_ds_right << -(p_ / a_semiax_) * std::pow(std::abs(X_right - X_c_), p_ - 1) * ((X_right - X_c_) > 0 ? 1 : -1),
             -(p_ / b_semiax_) * std::pow(std::abs(Y_right - Y_c_), p_ - 1) * ((Y_right - Y_c_) > 0 ? 1 : -1);

        Eigen::Matrix<double, 2, 6> L_s_left;
        L_s_left << -1.0/Z_left, 0.0,    X_left/Z_left,  X_left*Y_left,        -(1.0+X_left*X_left),  Y_left,
            0.0,  -1.0/Z_left,  Y_left/Z_left,  1.0+Y_left*Y_left,    -X_left*Y_left,       -X_left;

        Eigen::Matrix<double, 2, 6> L_s_right;
        L_s_right << -1.0/Z_right, 0.0,    X_right/Z_right,  X_right*Y_right,        -(1.0+X_right*X_right),  Y_right,
            0.0,  -1.0/Z_right,  Y_right/Z_right,  1.0+Y_right*Y_right,    -X_right*Y_right,       -X_right;

       // 1. Get Jacobians NATIVELY and ZERO THEM OUT first to prevent RAM garbage!
        Eigen::MatrixXd J_head_optical_local = Eigen::MatrixXd::Zero(6, model_.nv);
        pinocchio::getFrameJacobian(model_, data_, ee_opt_id, pinocchio::LOCAL, J_head_optical_local);

        Eigen::MatrixXd J_left = Eigen::MatrixXd::Zero(6, model_.nv);
        pinocchio::getFrameJacobian(model_, data_, ee_left_id, pinocchio::LOCAL_WORLD_ALIGNED, J_left);

        Eigen::MatrixXd J_right = Eigen::MatrixXd::Zero(6, model_.nv);
        pinocchio::getFrameJacobian(model_, data_, ee_right_id, pinocchio::LOCAL_WORLD_ALIGNED, J_right);

        // 2. Reduce to controlled DoFs
        Eigen::MatrixXd J_head_optical_local_red = Eigen::MatrixXd::Zero(6, n_dof_);
        Eigen::MatrixXd J_left_red = Eigen::MatrixXd::Zero(6, n_dof_);
        Eigen::MatrixXd J_right_red = Eigen::MatrixXd::Zero(6, n_dof_);

        // 3. Map Kinematics correctly (using specific offsets for each limb)
        for (size_t i = 0; i < head_arm_indices_v_.size(); ++i) {
            J_head_optical_local_red.col(i) = J_head_optical_local.col(head_arm_indices_v_[i]);
        }
        for (size_t i = 0; i < left_arm_indices_v_.size(); ++i) {
            J_left_red.col(left_col_offset + i) = J_left.col(left_arm_indices_v_[i]);
        }
        for (size_t i = 0; i < right_arm_indices_v_.size(); ++i) {
            J_right_red.col(right_col_offset + i) = J_right.col(right_arm_indices_v_[i]);
        }

        // 4. Rotation from BASE to OPTICAL frame
        Eigen::Matrix3d R_base_to_opt = data_.oMf[ee_opt_id].rotation().transpose();
        Eigen::MatrixXd R_block_base_to_opt = Eigen::MatrixXd::Zero(6, 6);
        R_block_base_to_opt.block<3,3>(0,0) = R_base_to_opt;
        R_block_base_to_opt.block<3,3>(3,3) = R_base_to_opt;

        auto skew = [](const Eigen::Vector3d& v) -> Eigen::Matrix3d {
            Eigen::Matrix3d S;
            S <<  0,   -v(2),  v(1),
                  v(2),  0,   -v(0),
                 -v(1),  v(0),  0;
            return S;
        };

        // 6. Build Gamma Matrices
        Eigen::MatrixXd Gamma_left = Eigen::MatrixXd::Zero(6, 6);
        Gamma_left.block<3,3>(0,0) = -Eigen::Matrix3d::Identity();
        Gamma_left.block<3,3>(3,3) = -Eigen::Matrix3d::Identity();
        Gamma_left.block<3,3>(0,3) = -skew(o_co_opt_left);

        Eigen::MatrixXd Gamma_right = Eigen::MatrixXd::Zero(6, 6);
        Gamma_right.block<3,3>(0,0) = -Eigen::Matrix3d::Identity();
        Gamma_right.block<3,3>(3,3) = -Eigen::Matrix3d::Identity();
        Gamma_right.block<3,3>(0,3) = -skew(o_co_opt_right);

        // 7. Extract Measured Joint Velocities
        Eigen::VectorXd v_arms_red = Eigen::VectorXd::Zero(n_dof_);
        for(size_t i = 0; i < left_arm_indices_v_.size(); ++i) {
            v_arms_red(left_col_offset + i) = v_local(left_arm_indices_v_[i]);
        }
        for(size_t i = 0; i < right_arm_indices_v_.size(); ++i) {
            v_arms_red(right_col_offset + i) = v_local(right_arm_indices_v_[i]);
        }

        // 8. Assemble Final QP Constraints
        A_vis_left_joint = Eigen::MatrixXd::Zero(1, n_dof_);
        A_vis_right_joint = Eigen::MatrixXd::Zero(1, n_dof_);
        double left_hand_disturbance = 0.0;
        double right_hand_disturbance = 0.0;
            
        // A matrix: ONLY the Head acts as a decision variable
        for (size_t i = 0; i < head_arm_indices_v_.size(); ++i) {
            // We strictly use the camera Jacobian. Adding the arm Jacobian here is redundant.
            A_vis_left_joint(0, i)  = (dh_ds_left * L_s_left * J_head_optical_local_red.col(i)).value();
            A_vis_right_joint(0, i) = (dh_ds_right * L_s_right * J_head_optical_local_red.col(i)).value();
        }

        RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000, 
            "[VISION DEBUG] A_vis_left row: [%.6f, %.6f, %.6f, %.6f, %.6f, %.6f, %.6f] (first 7 elements)",
            A_vis_left_joint(0, 0), A_vis_left_joint(0, 1), A_vis_left_joint(0, 2), A_vis_left_joint(0, 3),
            A_vis_left_joint(0, 4), A_vis_left_joint(0, 5), (n_dof_ > 6 ? A_vis_left_joint(0, 6) : 0.0));

        // b vector: Arm motion acts as a known disturbance
        // We strictly use the arm Jacobian. Adding the head Jacobian here is redundant.
        left_hand_disturbance = (dh_ds_left * L_s_left  * Gamma_left * R_block_base_to_opt * J_left_red * v_arms_red).value();
        right_hand_disturbance = (dh_ds_right * L_s_right  * Gamma_right * R_block_base_to_opt * J_right_red * v_arms_red).value();
    
        const double safety_margin_vision = 0.2; // Minimum acceptable value for h to consider the hand "visible enough"
        b_vis_left_active =  -alpha_vis_ *(h_val_left - safety_margin_vision ) - left_hand_disturbance;
        b_vis_right_active =  -alpha_vis_ *(h_val_right - safety_margin_vision ) - right_hand_disturbance;
        
        RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000, 
            "[VISION DEBUG] b_vis_left=%.4f, b_vis_right=%.4f | disturbance_left=%.4f, disturbance_right=%.4f",
            b_vis_left_active, b_vis_right_active, left_hand_disturbance, right_hand_disturbance);
    } else {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000, 
            "[VISION DEBUG] Camera info NOT received. Vision constraints inactive!");
        A_vis_left_joint = Eigen::MatrixXd::Zero(1, n_dof_);
        A_vis_right_joint = Eigen::MatrixXd::Zero(1, n_dof_);
    }

    // --- MANIPULABILITY REFERENCE COMPUTATION ---
    Eigen::VectorXd q_arms_curr(n_dof_);
    for(int i=0; i<n_dof_; ++i) {
        q_arms_curr(i) = q_local[joint_q_indices_[i]];
    }

    Eigen::VectorXd u_ref_null = NullSpaceProjector * (q_neutral_ - q_arms_curr);
    u_ref_null.head(head_arm_indices_v_.size()).setZero(); // Velocità di postura preferita verso configurazione centrale, scalata da guadagno
    {
        std::lock_guard<std::mutex> lock(state_mutex_); 
        if(target_pose_left_ == pos_left_curr_ && target_pose_right_ == pos_right_curr_) {
            u_ref_null.setZero(); 
        } else if (target_pose_left_ == pos_left_curr_ ){
            u_ref_null.segment(head_arm_indices_v_.size(), left_arm_indices_v_.size()).setZero();
        } else if (target_pose_right_ == pos_right_curr_) {
            u_ref_null.tail(right_arm_indices_v_.size()).setZero();
        }
    }

    
    // --- DYNAMIC Box Constraints ---
    std::vector<double> current_lbx;
    std::vector<double> current_ubx;
    
    current_lbx.reserve(2*n_dof_);
    current_ubx.reserve(2*n_dof_);
    double dt = 0.01; 

    const double safety_margin = 0.1; 
    const double safety_gain = 0.2;   

    for(int i = 0; i < n_dof_; ++i) {
        
        double q_min = q_min_lims_[i];
        double q_max = q_max_lims_[i];
        double v_max = v_max_lims_[i];

        double q_curr = q_local[joint_q_indices_[i]];

        double dist_to_upper = q_max - q_curr - safety_margin;
        double dist_to_lower = q_curr - q_min - safety_margin;

        double v_to_max_pos = dist_to_upper * safety_gain / dt;
        double v_to_min_pos = -dist_to_lower * safety_gain / dt;

        // Check with physical velocity limits and apply safety clamp 
        // Lower Bound: the greater between the physical velocity limit negative and the velocity to not go below q_min
        double effective_lb = std::max(-v_max, v_to_min_pos);
        
        // Upper Bound: the lesser between the physical velocity limit positive and the velocity to not go above q_max
        double effective_ub = std::min(v_max, v_to_max_pos);

        // Safety Clamp
        if (effective_lb > effective_ub) {
             effective_lb = 0; 
             effective_ub = 0;
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 500,
            "SAFETY CLAMP ACTIVATED for joint [%s]. Conflicting bounds.", joint_names_[i].c_str());
        }

        if (dist_to_upper < 0.05 || dist_to_lower < 0.05) {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 500,
            "Joint [%s] Near Limit! q_curr: %.4f | Bounds: [%.4f, %.4f] | Cmd Bounds: [%.4f, %.4f]",
            joint_names_[i].c_str(), q_curr, q_min, q_max, effective_lb, effective_ub);
        }

        current_lbx.push_back(effective_lb);
        current_ubx.push_back(effective_ub);
    }

    // Slack Variable
    for (int i=0; i<n_dof_; ++i)
    {
        //current_lbx.push_back(0.0); 
        current_lbx.push_back(-inf); 
        current_ubx.push_back(inf); 
    }

    // 3. Prepara Input per CasADi (Parameter Vector 'p')
    std::vector<double> p_values;
    
    // A. CBF Params (Flattened)
    for(int i=0; i<Hb_cbf_.size(); ++i) p_values.push_back(Hb_cbf_(i));
    p_values.push_back(db_cbf_); // db

    // B. CLF Params (Flattened Jacobian + Error + Lambda)
    for(int c=0; c<n_dof_; ++c) 
        for(int r=0; r<6; ++r) 
             p_values.push_back(J_tot(r, c));
    
    for(int i=0; i<current_error.size(); ++i) 
        p_values.push_back(current_error(i));

    for (int i=0; i<v_des.size(); ++i)
        p_values.push_back(v_des(i)); 

    p_values.push_back(3.0); // Lambda = 1.0

    for (int i=0; i<n_dof_; ++i) { 
        p_values.push_back(u_ref_null(i)); 
    }

    for (int i=0; i<n_dof_; ++i) { 
        p_values.push_back(u_prev_cmd_(i)); 
    }

    for(int i=0; i<n_dof_; ++i) 
        p_values.push_back(A_vis_left_joint(0, i));

    p_values.push_back(b_vis_left_active);

    for(int i=0; i<n_dof_; ++i) 
        p_values.push_back(A_vis_right_joint(0, i));

    p_values.push_back(b_vis_right_active);
 

    // 4. Solve
    try {
        args_["lbx"] = current_lbx;
        args_["ubx"] = current_ubx;
        args_["p"] = p_values;
        
        res_ = solver_(args_);
        casadi::Dict stats = solver_.stats();
        std::string return_status = stats["return_status"];

        if (return_status != "solved") {
            RCLCPP_ERROR_THROTTLE(this->get_logger(), *this->get_clock(), 1000, 
                "QP Solver failed! Status: %s", return_status.c_str());
            return;
        } 
        
        RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000, 
        "QP Solver solved successfully! Status: %s", return_status.c_str());
        
        // 5. Estrai Risultati
        std::vector<double> sol = std::vector<double>(res_["x"]);
        Eigen::VectorXd u_cmd(n_dof_);
        for(int i=0; i<n_dof_; ++i) u_cmd(i) = sol[i];
        
        // Debug: Print head velocities
        double head_vel_norm = 0.0;
        for(int i=0; i < (int)head_arm_indices_v_.size(); ++i) {
            head_vel_norm += u_cmd(i) * u_cmd(i);
        }
        head_vel_norm = std::sqrt(head_vel_norm);
        
        RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000, 
            "[VISION DEBUG] Head velocity command: [%.6f, %.6f, %.6f, %.6f, %.6f, %.6f, %.6f] | Norm=%.6f",
            u_cmd(0), u_cmd(1), u_cmd(2), u_cmd(3), u_cmd(4), u_cmd(5), (n_dof_ > 6 ? u_cmd(6) : 0.0), head_vel_norm);
        
        // 6. Pubblica Comando        
        std_msgs::msg::Float64MultiArray cmd_msg_left;
        std_msgs::msg::Float64MultiArray cmd_msg_right;
        std_msgs::msg::Float64MultiArray cmd_msg_head;
        
        for(int i=0; i < (int)head_arm_indices_v_.size(); ++i) {
            cmd_msg_head.data.push_back(u_cmd(i));
        }
        
        for(int i=0; i < (int)left_arm_indices_v_.size(); ++i) {
            cmd_msg_left.data.push_back(u_cmd(i + left_col_offset));
        }

        for(int i=0; i < (int)right_arm_indices_v_.size(); ++i) {
            cmd_msg_right.data.push_back(u_cmd(i + right_col_offset));
        }       

        // =========================================================
        // CONVERGENCE / STABILIZATION LOGIC & DASHBOARD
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
        for (int i=0; i<n_dof_; ++i) {
            current_slack(i) = sol[n_dof_+ i];
        }
        double current_slack_norm = current_slack.norm(); // Extract slack variables norm
        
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

        auto end_time = this->now();
        double elapsed_ms = (end_time - start_time).seconds() * 1000.0;

            // --- DEBUG LOG START ---
        // RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000, 
        //     "\n               QP CONTROLLER DASHBOARD                  \n"
        //     "  Current Status: %s\n"
        //     "  Target Left:    [%.3f, %.3f, %.3f]\n"
        //     "  Pos Left:       [%.3f, %.3f, %.3f]\n"
        //     "  Target Right:   [%.3f, %.3f, %.3f]\n"
        //     "  Pos Right:      [%.3f, %.3f, %.3f]\n"
        //     "  Error Norm:          %.4f\n"
        //     "  Slack Norm:          %.4f\n"
        //     "  Command Norm:        %.4f rad/s\n"
        //     "  Real Joint Vel Norm: %.4f rad/s\n"  
        //     "  Solve Time:          %.4f ms\n",
        //     current_status.c_str(),
        //     target_pos(0), target_pos(1), target_pos(2),
        //     pos_curr(0), pos_curr(1), pos_curr(2),
        //     target_pos(3), target_pos(4), target_pos(5),
        //     pos_curr(3), pos_curr(4), pos_curr(5),
        //     current_error_norm, current_slack_norm, u_norm, v_current_norm, elapsed_ms);

        static int loop_count = 0;
        if (loop_count++ % 10 == 0) {
            // A. SLACK variable
            std_msgs::msg::Float64 slack_msg;
            slack_msg.data = current_slack_norm; 
            slack_pub_->publish(slack_msg);

            // B. REFERENCE STATE (Plotter expects: [PosR, VelR, PosL, VelL] - 12 floats)
            // Current Target is static position (Vel=0)
            std_msgs::msg::Float64MultiArray ref_msg;
            ref_msg.data.resize(12);
            // Right Pos
            ref_msg.data[0] = target_pos(3);
            ref_msg.data[1] = target_pos(4);
            ref_msg.data[2] = target_pos(5);
            // Right Vel 
            ref_msg.data[3] = v_des(3); 
            ref_msg.data[4] = v_des(4); 
            ref_msg.data[5] = v_des(5);
            // Left Pos
            ref_msg.data[6] = target_pos(0);
            ref_msg.data[7] = target_pos(1);
            ref_msg.data[8] = target_pos(2);
            // Left Vel (0)
            ref_msg.data[9]  =  v_des(0);
            ref_msg.data[10] =  v_des(1); 
            ref_msg.data[11] =  v_des(2);
            ref_state_pub_->publish(ref_msg);

            // C. REAL STATE (Plotter expects: [PosR, VelR, PosL, VelL] - 12 floats)
            // Compute Real Velocity via Jacobian (v_cart = J * v_joint)
            // Note: J_left_full is 6xNV. v_local is NV.
            Eigen::VectorXd vel_left_cart = J_left_full * v_local;
            Eigen::VectorXd vel_right_cart = J_right_full * v_local;

            std_msgs::msg::Float64MultiArray real_msg;
            real_msg.data.resize(12);
            // Right Pos
            real_msg.data[0] = pos_curr(3);
            real_msg.data[1] = pos_curr(4);
            real_msg.data[2] = pos_curr(5);
            // Right Vel
            real_msg.data[3] = vel_right_cart(0);
            real_msg.data[4] = vel_right_cart(1);
            real_msg.data[5] = vel_right_cart(2);
            // Left Pos
            real_msg.data[6] = pos_curr(0);
            real_msg.data[7] = pos_curr(1);
            real_msg.data[8] = pos_curr(2);
            // Left Vel
            real_msg.data[9] = vel_left_cart(0);
            real_msg.data[10] = vel_left_cart(1);
            real_msg.data[11] = vel_left_cart(2);
            real_state_pub_->publish(real_msg);

            // D. Lagrange Multipliers (Dual Variables)
            std::vector<double> lam_g = std::vector<double>(res_["lam_g"]);
            std::vector<double> lam_x = std::vector<double>(res_["lam_x"]);
            std_msgs::msg::Float64MultiArray lagrange_msg, lagrange_vision_msg;

            if (lam_g.size()>1) {
                lagrange_msg.data.push_back(std::abs(lam_g[0])); //CBF
                lagrange_msg.data.push_back(std::abs(lam_g[2]));
                lagrange_msg.data.push_back(std::abs(lam_g[3]));
            }

            for(int i = 0; i < n_dof_; ++i) {
                lagrange_msg.data.push_back(std::abs(lam_x[i]));
            }
            lagrange_pub_->publish(lagrange_msg);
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

void QPControllerNode::cbfCallback(const triago_cbf_msgs::msg::CBFParams::SharedPtr msg) {
    
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (!cbf_received_) {
            n_dof_ = msg -> n_dof;
            alpha_cbf_ = msg->alpha;
        }
        Hb_cbf_ = Eigen::Map<const Eigen::MatrixXd>(msg->hb_msg.data(), 1, n_dof_);
        db_cbf_ = msg->db_msg;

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

// void QPControllerNode::visionCBFCallback(const triago_cbf_msgs::msg::CBFVision::SharedPtr msg) {
//     std::lock_guard<std::mutex> lock(state_mutex_);

//     A_cam_left_ = Eigen::Map<const Eigen::Matrix<double, 1, 6>>(msg->a_cbf_left.data());
//     b_cam_left_ = msg->b_cbf_left;
    
//     A_cam_right_ = Eigen::Map<const Eigen::Matrix<double, 1, 6>>(msg->a_cbf_right.data());
//     b_cam_right_ = msg->b_cbf_right;
//     vision_frame_id_ = msg->camera_frame;
    
//     vision_received_ = true;
// }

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


void QPControllerNode::targetRightCallback(const std_msgs::msg::Float64MultiArray::SharedPtr msg) {
    std::lock_guard<std::mutex> lock(state_mutex_);
    target_pose_right_ << msg->data[0], msg->data[1], msg->data[2];
    v_des_right_ <<  msg->data[3], msg->data[4], msg->data[5];
    target_right_received_ = true;
}


void QPControllerNode::targetLeftCallback(const std_msgs::msg::Float64MultiArray::SharedPtr msg) {
    std::lock_guard<std::mutex> lock(state_mutex_);
    target_pose_left_ << msg->data[0], msg->data[1], msg->data[2];
    v_des_left_ <<  msg->data[3], msg->data[4], msg->data[5];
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