#ifndef TRIAGO_CBF_CONSTRUCTOR_CBF_OPTIMIZER_
#define TRIAGO_CBF_CONSTRUCTOR_CBF_OPTIMIZER_

// --- 1. Standard C++ Libraries ---
#include <vector>
#include <string>
#include <map>
#include <memory>       // std::shared_ptr, std::unique_ptr
#include <random>       // std::mt19937, distributions
#include <mutex>        // std::mutex (Required for thread safety)
#include <limits>

// --- 2. Linear Algebra (Eigen) ---
#include <Eigen/Dense>
#include <Eigen/SVD>

// --- 3. Pinocchio (Robotics Library) ---
#include <pinocchio/fwd.hpp>               // Forward declarations
#include <pinocchio/multibody/model.hpp>   // Model structure
#include <pinocchio/multibody/data.hpp>    // Data cache
#include <pinocchio/multibody/geometry.hpp>// Geometry model

// --- Drake Optimization Libraries ---
#include <drake/solvers/mathematical_program.h>
#include <drake/solvers/solve.h>
#include <drake/solvers/clarabel_solver.h>
#include <drake/solvers/mosek_solver.h>
#include <drake/common/symbolic/polynomial.h>
#include <drake/common/symbolic/expression/variables.h>

// --- 4. ROS 2 Core & TF ---
#include <rclcpp/rclcpp.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

// --- 5. ROS 2 Messages ---
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/string.hpp>   
#include <std_msgs/msg/float64.hpp>      
#include "triago_cbf_msgs/msg/cbf_params.hpp" // Custom message for QP constraints

// --- 6. FCL (Collision Library) ---
#include <hpp/fcl/collision.h>
#include <hpp/fcl/distance.h>

// --- Visual Debugging
#include <visualization_msgs/msg/marker_array.hpp>
#include <visualization_msgs/msg/marker.hpp>

namespace triago_cbf {

class CBFConstructor : public rclcpp::Node {

public:
    struct CBFResult {
        Eigen::MatrixXd Hb;
        double db;
        bool solver_converged;
    };

    /* Constructor initializes Pinocchio models and FCL geometry.
     * Reads URDF from /robot_description topic and filters to include only arm links.
     * Params:
     * - dt Control time interval (e.g., 0.01-0.04s).
     * - num_samples Number of samples N (e.g., 400).*/

    CBFConstructor(double dt, 
                   int num_samples);

    /* Main loop: computes Reachable Set -> Samples -> Computes SDF -> (SOS Solver).
     * - q_k Current joint configuration [rad].
     * - q_goal Desired joint configuration [rad] (for smart sampling bias). (Think of a smarter way, q_goal could not be in C reach)
     */
    CBFResult solve();
    CBFResult solveSDP();

    int getConfigSpaceDim(){return arms_q_indices_.end()-arms_q_indices_.begin();}

private:
    struct ChainConfig {
        std::string name_id;      
        std::string search_prefix; 
        double capsule_radius;  
        bool active_for_control;
        bool use_urdf_geometry;
        double scale_factor = 1.0;
    };

    void jointStateCallback(const sensor_msgs::msg::JointState::SharedPtr msg); 
    // Helper: Subscribe to /robot_description and get URDF string
    void robotDescriptionCallback(std::shared_ptr<std_msgs::msg::String> msg);

    // Helper: Extract sorted chain of links for a given arm prefix (e.g., "arm_right_")
    std::vector<std::vector<std::string>> extractChainFromURDF(const std::string& chain_prefix);

    // Helper: Wait for TF to stabilize (all links visible in TF tree)
    bool waitForTFStability(std::shared_ptr<tf2_ros::Buffer> tf_buffer, 
                            const std::vector<std::string>& link_names,
                            const std::string& ref_frame);

    // Helper: Calculate cylinder offsets between consecutive links using TF
    std::map<std::string, std::pair<pinocchio::SE3, double>> calculateOffsets(
        const std::vector<std::string>& chain,
        const std::string& tool_link_name,
        std::shared_ptr<tf2_ros::Buffer> tf_buffer,
        const std::string& ref_frame);

    // Helper: Build collision model from capsules placed between consecutive links
    void buildCollisionModelWithCapsules(
        const std::map<std::string, std::pair<pinocchio::SE3, double>>& right_offsets,
        const std::map<std::string, std::pair<pinocchio::SE3, double>>& left_offsets,
        double capsule_radius);
    
    // Helper: Define collision pairs for collision checking in FCL
    void defineCollisionPairs();

    // Helper: Build auto-capsules using Pinocchio kinematics (NEW LOGIC)
    void buildAutoCapsules();
    
    // Helper: Initialize the optimization problem with Drake (decision variables, constraints, etc.)
    void initOptimization();

    // Computes the radius of the ball C: ||delta_x|| = max_vel * dt
    double computeReachableRadius();

    // Dummy Sampling Strategy: Generates N samples: 70% uniform in C, 30% directed towards q_goal
    std::vector<Eigen::VectorXd> generateSamples(const Eigen::VectorXd& q_k);

    //SDF Computation Logic: Uses Pinocchio FK + FCL GJK to find min distance h(x) for each sample
    std::vector<double> computeSDF(const std::vector<Eigen::VectorXd>& samples);

    // Visualization Helpers
    void publishCollisionMarkers(const Eigen::VectorXd& q);
    void publishDistanceMarker(const Eigen::Vector3d& p1, const Eigen::Vector3d& p2, double distance);
   

    // --- Robot-URDF-Message ---
    std::string urdf_string_;
    bool urdf_received_ = false;

    // --- ROS 2 Subscribers ---
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_state_sub_;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr robot_description_sub_;
    // --- ROS 2 Publisher ---
    rclcpp::Publisher<triago_cbf_msgs::msg::CBFParams>::SharedPtr cbf_result_pub_;
    
    // Publishers for Live Plotter
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr cbf_value_pub_;

    // --- ROS 2 Timer for control loop ---
    rclcpp::TimerBase::SharedPtr timer_;
    
    // --- Current State ---
    Eigen::VectorXd current_q_;
    Eigen::VectorXd current_v_;
    // --- Mutex for accessing joint states from callbacks and main loop ---
    std::mutex state_mutex_;
    // --- Arms Configuration Space Radius ---
    double reachable_radius_;
    // --- Arms Extracted 
    std::vector<int> arms_q_indices_; // Stores the specific indices of the arm joints in the state vector
    std::vector<int> arms_v_indices_; // Stores the specific indices of the arm joints in the velocity vector
    // --- Pinocchio Data Structures ---
    pinocchio::Model model_;           // Kinematic model (joints, limits)
    pinocchio::Data data_;             // Kinematic data (cache)
    pinocchio::GeometryModel geom_model_; // Collision model (meshes)
    pinocchio::GeometryData geom_data_;   // Collision data (cache)
    pinocchio::GeometryModel geom_model_from_urdf_; //Original

    // // --- Extracted Chains ---
      std::vector<ChainConfig> robot_parts_;
    std::map<std::string, std::vector<std::vector<std::string>>> chains_map_;

    // --- CBF Results ---
    Eigen::MatrixXd Hb_result;
    double db_result;
    bool solver_converged_;

    // --- Parameters ---
    double dt_;
    int N_;
    
    // --- Random Number Generator ---
    std::mt19937 gen_;

    // -- Drake Optimization Variables---
    std::unique_ptr<drake::solvers::MathematicalProgram> prog_;
    drake::solvers::MatrixXDecisionVariable Hb_;
    drake::solvers::VectorXDecisionVariable db_;
    
    // --- Drake Solver Bindings for Scenario Constraints ---
    std::vector<drake::solvers::Binding<drake::solvers::LinearConstraint>> scenario_b_val_bindings_;
    std::vector<drake::solvers::Binding<drake::solvers::LinearConstraint>> scenario_b_dot_bindings_;
    
    // --- Drake Solver ---
    drake::solvers::VectorXDecisionVariable flat_decision_vars_;
    drake::solvers::ClarabelSolver solver_;
    drake::solvers::SolverOptions solver_options_;

    // --- Visualization ---
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr capsule_pub_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr distance_marker_pub_;    
    Eigen::Vector3d p1_curr_;
    Eigen::Vector3d p2_curr_;
    std::string closest_geom1_;
    std::string closest_geom2_;
};

} 

#endif 