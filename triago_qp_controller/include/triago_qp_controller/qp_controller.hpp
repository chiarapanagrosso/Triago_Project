#ifndef TRIAGO_QP_CONTROLLER_
#define TRIAGO_QP_CONTROLLER_

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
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
    void visionCBFCallback(const triago_cbf_msgs::msg::CBFVision::SharedPtr msg);
    void targetRightCallback(const std_msgs::msg::Float64MultiArray::SharedPtr msg);
    void targetLeftCallback(const std_msgs::msg::Float64MultiArray::SharedPtr msg);
    void robotDescriptionCallback(std::shared_ptr<std_msgs::msg::String> msg);

    // --- Control Loop ---
    void controlLoop();

    // --- CasADi Setup ---
    void initCasadiSolver();

    // --- Trajectory Generation ---
    void computeMinimumJerk(const Eigen::Vector3d& start, const Eigen::Vector3d& goal, double t, Eigen::Vector3d& p_out, Eigen::Vector3d& v_out);

    // --- ROS Data ---
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr robot_description_sub_;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_sub_;
    rclcpp::Subscription<triago_cbf_msgs::msg::CBFParams>::SharedPtr cbf_sub_;
    rclcpp::Subscription<triago_cbf_msgs::msg::CBFVision>::SharedPtr vision_cbf_sub_;
    rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr target_sub_right_;
    rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr target_sub_left_;

    // Publishers for Commands
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr cmd_pub_left; 
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr cmd_pub_right; 
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr cmd_pub_head; 

    // Publishers for Live Plotter
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr slack_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr slack_vision_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr ref_state_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr real_state_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr lagrange_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr freq_qp_pub_;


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
    double db_cbf_;
    double alpha_cbf_;
    bool cbf_received_ = false;
    bool vision_received_ = false;

    // Dati CBF Vision
    Eigen::MatrixXd A_cam_left_;
    double b_cam_left_;
    Eigen::MatrixXd A_cam_right_;
    double b_cam_right_;
    std::string vision_frame_id_;

    // --- Dati Target (CLF) ---
    // Eigen::VectorXd target_pos_;
    Eigen::Vector3d target_pose_right_;
    Eigen::Vector3d target_pose_left_;
    Eigen::Vector3d v_des_right_;
    Eigen::Vector3d v_des_left_;

    bool target_right_received_ = false;
    bool target_left_received_ = false;

    // --- Trajectory Tracking State ---
    Eigen::Vector3d pos_left_curr_, pos_right_curr_;
    // Eigen::Vector3d p_start_right_, p_goal_right_;
    // Eigen::Vector3d p_start_left_, p_goal_left_;
    
    // rclcpp::Time traj_start_time_right_;
    // rclcpp::Time traj_start_time_left_;
    
    // bool is_tracking_right_ = false;
    // bool is_tracking_left_ = false;

    // double traj_duration_ = 10.0; // Durata di default della traiettoria in secondi



    // --- CasADi Objects ---
    casadi::Function solver_; // L'oggetto solver compilato
    // Mappe per passare dati numerici al solver simbolico
    std::map<std::string, casadi::DM> args_, res_;
    bool solver_initialized_ = false;

    // Dimensioni
    int n_dof_;
    int n_controls_; // n_dof + 1 (velocità + slack delta)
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