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
    q_neutral_.resize(left_arm_indices_v_.size() + right_arm_indices_v_.size());
    for(int i=0; i<q_neutral_.size(); ++i) {
             q_neutral_(i) = (q_min_lims_[i] + q_max_lims_[i]) / 2.0;
         } // Configurazione centrale tra limiti } Eigen::VectorXd u_ref = (q_neutral - q_local).normalized() * 0.1; // Velocità di postura preferita verso configurazione centrale, scalata a 0.1 rad/s

    
    // 2. Init ROS Communication
    joint_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
        "/joint_states", 10, std::bind(&QPControllerNode::jointStateCallback, this, std::placeholders::_1));
    
    cbf_sub_ = this->create_subscription<triago_cbf_msgs::msg::CBFParams>(
        "/triago/cbf_results", 10, std::bind(&QPControllerNode::cbfCallback, this, std::placeholders::_1));

    // target_sub_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
    //     "/target_pose", 10, std::bind(&QPControllerNode::targetCallback, this, std::placeholders::_1));

    target_sub_right_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
        "/target_pose/right", 10, std::bind(&QPControllerNode::targetRightCallback, this, std::placeholders::_1));

    target_sub_left_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
        "/target_pose/left", 10, std::bind(&QPControllerNode::targetLeftCallback, this, std::placeholders::_1));

    cmd_pub_left = this->create_publisher<std_msgs::msg::Float64MultiArray>("/arm_left_joint_space_controller_vel/joint_velocity_cmd", 10);
    cmd_pub_right = this->create_publisher<std_msgs::msg::Float64MultiArray>("/arm_right_joint_space_controller_vel/joint_velocity_cmd", 10);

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


    // --- 1. Funzione Obiettivo (Cost) ---
    // Min: 0.5 * u^T * u + 0.5 * w_s * delta^2 + 0.5 * w_p * (u - u_ref)^T * (u - u_ref)
    // Vogliamo minimizzare l'input (minimum effort) e penalizzare pesantemente la violazione CLF

    double weight_posture = 0.1; //To be tuned old (0.1)
    double weight_vel = 1.0;
    double weight_smooth =0.1; 
    
    MX obj = 0.5 * weight_vel * mtimes(u.T(), u) 
           + 0.5 * weight_smooth * mtimes((u - u_previous_cmd).T(), (u - u_previous_cmd)) // Term smoothness 
           + 0.5 * weight_posture * mtimes((u - u_posture_ref).T(), (u - u_posture_ref)) 
           + 0.5 * weight_slack * mtimes(delta.T(), delta);

    // --- 2. Vincoli (Constraints) ---
    std::vector<MX> g; // Vettore dei vincoli
    std::vector<double> lbg_values, ubg_values; // Lower e Upper bounds numerici

    // A. CBF Constraint: H * u <= d  =>  -inf <= H*u <= d
    g.push_back(mtimes(H_cbf_sym, u) - d_cbf_sym); // Corretto: H*u - d <= 0
    lbg_values.push_back(-inf); 
    ubg_values.push_back(0.0); // Nota: d_cbf verrà sottratto nel loop o passato come parametro bound, qui usiamo g <= d_cbf

    // B. CLF Constraint: V_dot <= -lambda * V + delta
    // V = 0.5 * e^T * e
    // V_dot = e^T * (J * u - v_des)
    // Constraint: e^T * (J * u - v_des) - delta <= -lambda * V
    MX V_val = 0.5 * mtimes(e_clf_sym.T(), e_clf_sym);
    MX LgV = mtimes(e_clf_sym.T(), J_clf_sym);
    MX LfV = mtimes(e_clf_sym.T(), -v_des_sym);
    MX a1 = LfV + lambda_clf * V_val;
    // MX clf_constraint = LgV - delta + lambda_clf * V_val;
    MX gamma_f_a1 = if_else(a1 >= 0.0, gamma_param * a1, a1);
    MX clf_constraint = gamma_f_a1 + mtimes(LgV, u) + mtimes(LgV, delta);
    
    g.push_back(clf_constraint);
    lbg_values.push_back(-inf);
    ubg_values.push_back(0.0);

    // C. Box Constraints su u: q_min <= q_current + u*dt <= q_max  =>  (q_min - q_current)/dt <= u <= (q_max - q_current)/dt
    // Questi saranno aggiornati ad ogni iterazione del loop di controllo in base alla posizione corrente e ai limiti di giunto

    // --- 3. Creazione Solver QP ---
    // Usiamo il plugin 'osqp' o 'qpoases' tramite l'interfaccia 'conic' o 'qpsol' di CasADi
    MXDict qp = {{"x", x_opt}, {"f", obj}, {"g", vertcat(g)}, 
                 {"p", vertcat(std::vector<MX>{
                       reshape(H_cbf_sym, n_dof_, 1), 
                       d_cbf_sym, 
                       reshape(J_clf_sym, 6*n_dof_, 1), 
                       e_clf_sym, 
                       v_des_sym, 
                       lambda_clf, 
                       u_posture_ref,
                       u_previous_cmd })}
                };
       
    Dict opts;
 
    // Se usi OSQP:
    opts["print_time"] = false;
    opts["osqp"] = Dict{{"verbose", false}};
    
    solver_ = qpsol("solver", "osqp", qp, opts);

    args_["lbg"] = lbg_values;
    args_["ubg"] = ubg_values;

}


void QPControllerNode::computeMinimumJerk(const Eigen::Vector3d& start, const Eigen::Vector3d& goal, 
                        double t,
                        Eigen::Vector3d& p_out, Eigen::Vector3d& v_out) {
    if (t <= 0.0) {
        p_out = start;
        v_out.setZero();
    } else if (t >= traj_duration_) {
        p_out = goal;
        v_out.setZero();
    } else {
        double tau = t / traj_duration_;
        double tau2 = tau * tau;
        double tau3 = tau2 * tau;
        double tau4 = tau3 * tau;
        double tau5 = tau4 * tau;

        // p(t) = p0 + (pf - p0) * (10*t^3 - 15*t^4 + 6*t^5)
        p_out = start + (goal - start) * (10 * tau3 - 15 * tau4 + 6 * tau5);

        // v(t) = (pf - p0)/T * (30*t^2 - 60*t^3 + 30*t^4)
        v_out = (goal - start) / traj_duration_ * (30 * tau2 - 60 * tau3 + 30 * tau4);
    }
}

void QPControllerNode::controlLoop() {


    static auto last_loop_time = std::chrono::steady_clock::now();
    auto current_loop_time = std::chrono::steady_clock::now();
    double dt_loop = std::chrono::duration<double>(current_loop_time - last_loop_time).count();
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
    
    auto start_time = std::chrono::steady_clock::now();

    // 1. Aggiorna Cinematica (Pinocchio)
    // pinocchio::forwardKinematics(model_, data_, q_local);
    pinocchio::forwardKinematics(model_, data_, q_local,v_local);
    pinocchio::updateFramePlacements(model_, data_);
    pinocchio::computeJointJacobians(model_, data_, q_local);

    // 2. Calcola dati per CLF (Errore e Jacobiano)
    // Supponiamo che il target sia per l'end-effector (frame index X)
    pinocchio::FrameIndex ee_left_id = model_.getFrameId("arm_left_tool_link");
    pinocchio::FrameIndex ee_right_id = model_.getFrameId("arm_right_tool_link");
    Eigen::VectorXd pos_curr(6);
    {
        std::lock_guard<std::mutex> lock(state_mutex_); 
        pos_left_curr_ = data_.oMf[ee_left_id].translation();
        pos_right_curr_ = data_.oMf[ee_right_id].translation();
        pos_curr << pos_left_curr_, pos_right_curr_; // 6D posizione combinata (left + right)

        if (!target_left_received_ && !target_right_received_) {
            target_pose_left_ = pos_left_curr_; 
            target_pose_right_ = pos_right_curr_; 
            p_goal_left_ = pos_left_curr_;
            p_goal_right_ = pos_right_curr_;
            p_start_left_ = pos_left_curr_;
            p_start_right_ = pos_right_curr_;
            target_right_received_= true; 
            target_left_received_ = true;
        }

    }

    Eigen::Vector3d v_des_left = Eigen::Vector3d::Zero();
    Eigen::Vector3d v_des_right = Eigen::Vector3d::Zero();
    rclcpp::Time now = this->now();

    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        
        // Destro
        if (is_tracking_right_) {
            double t = (now - traj_start_time_right_).seconds();
            computeMinimumJerk(p_start_right_, p_goal_right_, t,  target_pose_right_, v_des_right);
            if (t >= traj_duration_) {
                is_tracking_right_ = false;
                target_pose_right_ = p_goal_right_;
            }
        }
        // Sinistro
        if (is_tracking_left_) {
            double t = (now - traj_start_time_left_).seconds();
            computeMinimumJerk(p_start_left_, p_goal_left_, t,  target_pose_left_, v_des_left);
            if (t >= traj_duration_) {
                is_tracking_left_ = false;
                target_pose_left_ = p_goal_left_;
            }
        }
    }

    Eigen::VectorXd target_pos(6);
    target_pos << target_pose_left_, target_pose_right_;
    Eigen::VectorXd v_des(6);
    v_des << v_des_left, v_des_right;
    Eigen::VectorXd current_error = pos_curr - target_pos; // e = p_des - p_curr
   
    Eigen::VectorXd p_goal(6);
    p_goal << p_goal_left_, p_goal_right_;
    Eigen::VectorXd total_error = p_goal - pos_curr; 

    //Pinocchio gives us the full Jacobian (6xallDOF), we need to reduce it to 6xn_dof for our controller that only controls the arms
    Eigen::MatrixXd J_left_full(6, model_.nv);
    J_left_full.setZero();
    pinocchio::getFrameJacobian(model_, data_, ee_left_id, pinocchio::LOCAL_WORLD_ALIGNED, J_left_full); // TO DO: pinocchio expects a J that is 6xallDOF not only n_dof that is only arms

    Eigen::MatrixXd J_right_full(6, model_.nv);
    J_right_full.setZero();
    pinocchio::getFrameJacobian(model_, data_, ee_right_id, pinocchio::LOCAL_WORLD_ALIGNED, J_right_full); // TO DO: pinocchio expects a J that is 6xallDOF not only n_dof that is only arms

    Eigen::MatrixXd J_tot(6, n_dof_);
    J_tot.setZero();

    for (size_t i = 0; i < left_arm_indices_v_.size(); ++i) {
        int idx_v = left_arm_indices_v_[i];
            
            // Top-Left Block: Effect of Left Arm on Left Hand
            J_tot.block(0, i, 3, 1) = J_left_full.block(0, idx_v, 3, 1);
            
            // Bottom-Left Block: Effect of Left Arm on Right Hand (Should be 0, but good to fill)
            J_tot.block(3, i, 3, 1) = J_right_full.block(0, idx_v, 3, 1);
    }
    
    for (size_t i = 0; i < right_arm_indices_v_.size(); ++i) {
        int idx_v = right_arm_indices_v_[i];
                        // Top-Right Block: Effect of Right Arm on Left Hand (Should be 0)
            J_tot.block(0, i + 7, 3, 1) = J_left_full.block(0, idx_v, 3, 1);

            // Bottom-Right Block: Effect of Right Arm on Right Hand
            J_tot.block(3, i + 7, 3, 1) = J_right_full.block(0, idx_v, 3, 1);
    }

    Eigen::MatrixXd J_pinv = J_tot.completeOrthogonalDecomposition().pseudoInverse();
    Eigen::MatrixXd NullSpaceProjector = Eigen::MatrixXd::Identity(n_dof_, n_dof_) - J_pinv * J_tot;

    // --- MANIPULABILITY REFERENCE COMPUTATION ---
    Eigen::VectorXd q_arms_curr(n_dof_);
    for(int i=0; i<n_dof_; ++i) {
        q_arms_curr(i) = q_local[joint_q_indices_[i]];
    }

    // double K_posture = 2.0; 
    Eigen::VectorXd u_ref_null = NullSpaceProjector * (q_neutral_ - q_arms_curr); // Velocità di postura preferita verso configurazione centrale, scalata da guadagno
    Eigen::VectorXd test_product = J_tot * u_ref_null;
    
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
    // Hb_cbf_ viene dal topic callback
    for(int i=0; i<Hb_cbf_.size(); ++i) p_values.push_back(Hb_cbf_(i));
    p_values.push_back(db_cbf_); // db

    // B. CLF Params (Flattened Jacobian + Error + Lambda)
    // CasADi si aspetta Column-Major per default se usiamo vettori piatti, attenzione!
    // Facciamo loop manuale per sicurezza o map Eigen
    for(int c=0; c<n_dof_; ++c) 
        for(int r=0; r<6; ++r) 
             p_values.push_back(J_tot(r, c));
    
    for(int i=0; i<current_error.size(); ++i) 
        p_values.push_back(current_error(i));

    for (int i=0; i<v_des.size(); ++i)
        p_values.push_back(v_des(i)); 

    p_values.push_back(1.0); // Lambda = 5.0

    for (int i=0; i<n_dof_; ++i) { 
        p_values.push_back(u_ref_null(i)); 
    }

    for (int i=0; i<n_dof_; ++i) { 
        p_values.push_back(u_prev_cmd_(i)); 
    }
 

    // 4. Risolvi
    try {
        args_["lbx"] = current_lbx;
        args_["ubx"] = current_ubx;
        args_["p"] = p_values;
        
        // Risolvi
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
        
        // 6. Pubblica Comando        
        std_msgs::msg::Float64MultiArray cmd_msg_left;
        std_msgs::msg::Float64MultiArray cmd_msg_right;
        
        for(int i=0; i < n_dof_/2; ++i) {
            cmd_msg_left.data.push_back(u_cmd(i));
        }

        for(int i=0; i < n_dof_/2; ++i) {
            cmd_msg_right.data.push_back(u_cmd(i + n_dof_/2));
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
        double total_error_norm = total_error.norm();
        double v_current_norm = v_local.norm();
         Eigen::VectorXd current_slack(n_dof_);
        for (int i=0; i<n_dof_; ++i) {
            current_slack(i) = sol[n_dof_+ i];
        }
        double current_slack_norm = current_slack.norm(); // Extract slack variables norm
        
        // Condition A: Have we reached the target?
        bool is_at_target = (total_error_norm < ERROR_TOLERANCE);
        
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



        cmd_pub_left->publish(cmd_msg_left);
        cmd_pub_right->publish(cmd_msg_right);

        u_prev_cmd_ = u_cmd; 

        auto end_time = std::chrono::steady_clock::now();
        double elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time).count();

            // --- DEBUG LOG START ---
        RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000, 
            "\n               QP CONTROLLER DASHBOARD                  \n"
            "  Current Status: %s\n"
            "  Target Left:    [%.3f, %.3f, %.3f]\n"
            "  Pos Left:       [%.3f, %.3f, %.3f]\n"
            "  Target Right:   [%.3f, %.3f, %.3f]\n"
            "  Pos Right:      [%.3f, %.3f, %.3f]\n"
            "  Error Norm:          %.4f\n"
            "  Slack Norm:          %.4f\n"
            "  Command Norm:        %.4f rad/s\n"
            "  Real Joint Vel Norm: %.4f rad/s\n"  
            "  Solve Time:          %.4f ms\n",
            current_status.c_str(),
            p_goal(0), p_goal(1), p_goal(2),
            pos_curr(0), pos_curr(1), pos_curr(2),
            p_goal(3), p_goal(4), p_goal(5),
            pos_curr(3), pos_curr(4), pos_curr(5),
            total_error_norm, current_slack_norm, u_norm, v_current_norm, elapsed_ms);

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
            ref_msg.data[3] = v_des_right(0); 
            ref_msg.data[4] = v_des_right(1); 
            ref_msg.data[5] = v_des_right(2);
            // Left Pos
            ref_msg.data[6] = target_pos(0);
            ref_msg.data[7] = target_pos(1);
            ref_msg.data[8] = target_pos(2);
            // Left Vel (0)
            ref_msg.data[9]  =  v_des_left(0);
            ref_msg.data[10] =  v_des_left(1); 
            ref_msg.data[11] =  v_des_left(2);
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
            std_msgs::msg::Float64MultiArray lagrange_msg;

            if (lam_g.size()>1) {
                lagrange_msg.data.push_back(std::abs(lam_g[0]));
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
        // q_k_cbf_ = Eigen::Map<const Eigen::VectorXd>(msg->q_k.data(), msg->q_k.size());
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


void QPControllerNode::targetRightCallback(const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
    std::lock_guard<std::mutex> lock(state_mutex_);
    p_start_right_ = pos_right_curr_;
    p_goal_right_ <<  msg->pose.position.x, msg->pose.position.y, msg->pose.position.z;
    RCLCPP_INFO(this->get_logger(), "New Right Target: [%.2f, %.2f, %.2f]", 
    msg->pose.position.x, msg->pose.position.y, msg->pose.position.z);
    is_tracking_right_ = true;
    traj_start_time_right_ = this->now();
}


void QPControllerNode::targetLeftCallback(const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
    std::lock_guard<std::mutex> lock(state_mutex_);
    p_start_left_ = pos_left_curr_;
    p_goal_left_ <<  msg->pose.position.x, msg->pose.position.y, msg->pose.position.z;
    RCLCPP_INFO(this->get_logger(), "New Left Target: [%.2f, %.2f, %.2f]", 
        msg->pose.position.x, msg->pose.position.y, msg->pose.position.z);
    is_tracking_left_ = true;
    traj_start_time_left_ = this->now();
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