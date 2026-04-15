#ifndef TRIAGO_QP_CONTROLLER_
#define TRIAGO_QP_CONTROLLER_

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <triago_cbf_msgs/msg/cbf_params.hpp>
#include <triago_cbf_msgs/msg/cbf_vision.hpp>
#include <std_msgs/msg/string.hpp>

#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>

#include <casadi/casadi.hpp>
#include <pinocchio/multibody/model.hpp>
#include <pinocchio/multibody/data.hpp>
#include <urdf/model.h>

#include <Eigen/Dense>

namespace triago_qp_controller {

    class QPControllerNode : public rclcpp::Node {
    public:
    QPControllerNode();

    private:
    // --- Callbacks ---
    void jointStateCallback(const sensor_msgs::msg::JointState::SharedPtr msg);
    void cbfCallback(const triago_cbf_msgs::msg::CBFParams::SharedPtr msg);
    void targetRightCallback(const std_msgs::msg::Float64MultiArray::SharedPtr msg);
    void targetLeftCallback(const std_msgs::msg::Float64MultiArray::SharedPtr msg);
    void robotDescriptionCallback(std::shared_ptr<std_msgs::msg::String> msg);
    void cameraInfoCallback(const sensor_msgs::msg::CameraInfo::SharedPtr msg);

    // --- Control Loop ---
    void controlLoop();

    // --- CasADi Setup ---
    void initCasadiSolver();

    // --- Trajectory Generation ---
    void computeMinimumJerk(const Eigen::Vector3d& start, const Eigen::Vector3d& goal, double t, Eigen::Vector3d& p_out, Eigen::Vector3d& v_out);

    // --- CBF Vision Constraint ---
    void computeVisionConstraint(const std::string& arm_name, pinocchio::FrameIndex arm_ee_id, const Eigen::MatrixXd& J_arm_red, const Eigen::VectorXd& v_arm_red, Eigen::MatrixXd& A_vis_out, double& b_vis_out);
    // --- ROS Data ---
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr robot_description_sub_;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_sub_;
    rclcpp::Subscription<triago_cbf_msgs::msg::CBFParams>::SharedPtr cbf_sub_;
    rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr target_sub_right_;
    rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr target_sub_left_;
    rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr camera_info_sub_;
    // Publishers for Commands
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr cmd_pub_left; 
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr cmd_pub_right; 
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr cmd_pub_head; 

    // Publishers for Live Plotter
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr slack_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr slack_vis_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr ref_state_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr real_state_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr lagrange_cbf_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr lagrange_joints_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr lagrange_vision_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr freq_qp_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr vision_cbf_pub_;

    rclcpp::TimerBase::SharedPtr timer_;

    // --- Stato Robot & Pinocchio ---
    std::string urdf_string_;
    pinocchio::Model model_;
    pinocchio::Data data_;
    Eigen::VectorXd q_current_, v_current_;
    bool urdf_received_ = false;
    bool state_received_ = false;

    // --- Mutex for accessing joint states from callbacks and main loop ---
    std::mutex state_mutex_;

    // --- Dati CBF ---
    Eigen::MatrixXd Hb_cbf_;
    Eigen::VectorXd db_cbf_;
    double alpha_cbf_;
    bool cbf_received_ = false;
    bool camera_info_received_ = false;
    int num_constraints_cbf_;
    const int MAX_CBF_CONSTRAINTS = 50;

    // Dati CBF Vision
    double a_semiax_, b_semiax_;
    double X_c_, Y_c_;
    int p_ = 4;
    double alpha_vis_ = 0.5; // To be tuned

    Eigen::MatrixXd A_vis_left_joint;
    Eigen::MatrixXd A_vis_right_joint; 
    double b_vis_left_active = 0.0;
    double b_vis_right_active = 0.0;
    double h_val_left_ = 0.0;
    double h_val_right_ = 0.0;


    // --- Dati Target (CLF) ---
    // Eigen::VectorXd target_pos_;
    Eigen::Vector3d target_pos_right_;  // 3D: [x, y, z] 
    Eigen::Vector3d target_pos_left_;   // 3D: [x, y, z] 
    Eigen::Matrix3d target_rot_left_;  // SO(3) from [roll, pitch, yaw]
    Eigen::Matrix3d target_rot_right_; // SO(3) from [roll, pitch, yaw]
    Eigen::Vector3d v_des_right_;        // 6D twist: [v_x, v_y, v_z, w_x, w_y, w_z]
    Eigen::Vector3d v_des_left_;         // 6D twist: [v_x, v_y, v_z, w_x, w_y, w_z]
    Eigen::Vector3d w_des_left_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d w_des_right_ = Eigen::Vector3d::Zero();

    bool target_right_received_ = false;
    bool target_left_received_ = false;

    // --- Trajectory Tracking State ---
    Eigen::Vector3d pos_left_curr_, pos_right_curr_;
    Eigen::Matrix3d R_left_curr_, R_right_curr_;

    // --- CasADi Objects ---
    casadi::Function solver_; // L'oggetto solver compilato
    // Mappe per passare dati numerici al solver simbolico
    std::map<std::string, casadi::DM> args_, res_;
    bool solver_initialized_ = false;

    // --- Cached IDs & Offsets ---
    pinocchio::FrameIndex ee_opt_id_, ee_left_id_, ee_right_id_;
    int left_col_offset_, right_col_offset_;

    // --- Pre-allocated Matrices ---
    Eigen::MatrixXd J_left_full_, J_right_full_, J_tot_;
    Eigen::MatrixXd J_head_optical_local_, J_head_optical_local_red_;
    Eigen::MatrixXd J_left_red_, J_right_red_;
    Eigen::MatrixXd R_block_base_to_opt_;

    // Dimensioni
    int n_dof_;
    std::vector<int> head_arm_indices_v_;
    std::vector<int> left_arm_indices_v_;
    std::vector<int> right_arm_indices_v_;
    std::vector<int> joint_q_indices_;
    std::vector<std::string> joint_names_;
    
    std::vector<double> q_min_lims_, q_max_lims_, v_max_lims_; 
    Eigen::VectorXd q_neutral_;
    Eigen::VectorXd u_prev_cmd_;

    };


} 

#endif