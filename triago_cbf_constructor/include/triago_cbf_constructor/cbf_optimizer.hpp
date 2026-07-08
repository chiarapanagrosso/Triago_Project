#ifndef TRIAGO_CBF_CONSTRUCTOR_CBF_OPTIMIZER_
#define TRIAGO_CBF_CONSTRUCTOR_CBF_OPTIMIZER_

// --- 1. Standard C++ Libraries ---
#include <vector>
#include <string>
#include <set>
#include <map>
#include <memory>       // std::shared_ptr, std::unique_ptr
#include <random>       // std::mt19937, distributions
#include <mutex>        // std::mutex (Required for thread safety)

// --- 2. Linear Algebra (Eigen) ---
#include <Eigen/Dense>
#include <Eigen/SVD>

// --- 3. Pinocchio (Robotics Library) ---
#include <pinocchio/fwd.hpp>               // Forward declarations
#include <pinocchio/multibody/model.hpp>   // Model structure
#include <pinocchio/multibody/data.hpp>    // Data cache
#include <pinocchio/multibody/geometry.hpp>// Geometry model
#include <pinocchio/algorithm/jacobian.hpp>

// --- 4. ROS 2 Core & TF ---
#include <rclcpp/rclcpp.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

// --- 5. ROS 2 Messages ---
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/string.hpp>        
#include <std_msgs/msg/float64.hpp>   
#include <std_msgs/msg/float64_multi_array.hpp> 
#include "triago_cbf_msgs/msg/cbf_params.hpp" // Custom message for QP constraints
#include "triago_cbf_msgs/msg/grasp_state_update.hpp" // Grasp-phase collision management

// --- 6. FCL (Collision Library) ---
#include <hpp/fcl/collision.h>
#include <hpp/fcl/distance.h>

// --- Visual Debugging
#include <visualization_msgs/msg/marker_array.hpp>
#include <visualization_msgs/msg/marker.hpp>

// --- Environment & Geometry ---
#include <octomap/octomap.h>
#include <octomap_msgs/msg/octomap.hpp>
#include <octomap_msgs/conversions.h>
#include <hpp/fcl/octree.h>



namespace triago_cbf {

class CBFConstructor : public rclcpp::Node {

public:
    struct CBFResult {
        Eigen::MatrixXd Hb;
        Eigen::VectorXd db;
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
    CBFResult solveWLS(); 
    CBFResult solveHyperplane();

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


    struct ActivePair {
        size_t id;
        double dist;
        Eigen::Vector3d p1, p2, normal;
    };

    void jointStateCallback(const sensor_msgs::msg::JointState::SharedPtr msg); 
    // Helper: Subscribe to /robot_description and get URDF string
    void robotDescriptionCallback(std::shared_ptr<std_msgs::msg::String> msg);

    void obstacleCallback(const visualization_msgs::msg::MarkerArray::SharedPtr msg);
    void octomapCallback(const octomap_msgs::msg::Octomap::SharedPtr msg);

    // --- Grasp-State Collision Management ---
    // Callback for grasp-phase transitions from the grasp module.
    void graspStateCallback(const triago_cbf_msgs::msg::GraspStateUpdate::SharedPtr msg);

    // Adds a world object as a collision obstacle in the geometry model.
    // Returns the geometry index assigned. Thread-safe (acquires geom_mutex_).
    size_t addWorldObject(const std::string& object_id,
                          uint8_t shape_type,
                          const double dimensions[3],
                          const Eigen::Vector3d& position,
                          const Eigen::Quaterniond& orientation);

    // Updates the pose of an existing world object obstacle.
    void updateWorldObjectPose(const std::string& object_id,
                               const Eigen::Vector3d& position,
                               const Eigen::Quaterniond& orientation);

    // Relaxes collision pairs between a specific gripper geometry and a world
    // object during the approach phase (so QP can bring gripper to object).
    void relaxGripperObjectPairs(const std::string& arm, const std::string& object_id);

    // After attachment: sets up collision pairs so the grasped object avoids
    // collisions with the OTHER arm and remaining world obstacles, but does NOT
    // self-collide with the grasping arm.
    void configureAttachedObjectPairs(const std::string& arm, const std::string& object_id);

    // Restores the collision pairs removed for ``arm``'s interaction with
    // ``object_id`` (both the approach-phase gripper<->object relax and the
    // attach-phase arm<->object removal). Called when ``arm`` releases the
    // object -- either a normal release or the "giver" side of a handover.
    void restoreObjectCollisionPairs(const std::string& arm, const std::string& object_id);

    // Re-activates collision pairs that were deferred at release time because
    // the releasing arm was still geometrically inside/near the just-released
    // object (restoring them immediately would create an already-violated CBF
    // barrier and make the QP infeasible). Called every control tick; a pending
    // group is activated once the arm has moved clear (min distance to the
    // object exceeds the detection horizon).
    void processPendingRestorations();

    // --- Handover-specific collision management. ---------------------------
    // During a handover the two end-effectors must occupy nearly the same
    // space (both hold the object at once). Relaxing only gripper<->gripper is
    // not enough: gripper<->wrist and wrist<->wrist cross-arm pairs also
    // survive defineCollisionPairs() and would still block the approach. This
    // relaxes every collision pair between the two arms' end-effector regions
    // (gripper + wrist) for the duration of the transfer.
    void relaxHandoverContactPairs(const std::string& giver, const std::string& receiver,
                                   const std::string& object_id);

    // Restores the end-effector<->end-effector collision pairs relaxed for a
    // handover of ``object_id`` once the giver has physically retreated clear
    // of the receiver. No-op if no handover relaxation is on record.
    void restoreHandoverContactPairs(const std::string& object_id);

    // Helper: Identifies which geometry indices belong to a given arm's gripper.
    std::vector<size_t> getGripperGeomIndices(const std::string& arm) const;

    // Helper: geometry indices of an arm's end-effector contact region used for
    // handover relaxation -- the gripper plus the wrist links of that arm.
    std::vector<size_t> getHandoverContactGeomIndices(const std::string& arm) const;

    // Helper: Identifies which geometry indices belong to a given arm (all links).
    std::vector<size_t> getArmGeomIndices(const std::string& arm) const;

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


    // Computes the radius of the ball C: ||delta_x|| = max_vel * dt
    double computeReachableRadius();

    // Dummy Sampling Strategy: Generates N samples: 70% uniform in C, 30% directed towards q_goal
    std::vector<Eigen::VectorXd> generateSamples(const Eigen::VectorXd& q_k);
    
    // Smart Sampling Strategy: Generates N samples: 70% uniform in C, 30% directed towards q_goal 
    // std::vector<Eigen::VectorXd> generateIntelligentSamples(const Eigen::VectorXd& q_k, const Eigen::VectorXd& q_k, double radius);

    //SDF Computation Logic: Uses Pinocchio FK + FCL GJK to find min distance h(x) for each sample
    std::vector<double> computeSDF(const std::vector<Eigen::VectorXd>& samples);
    std::vector<double> computeSDFparallel(const std::vector<Eigen::VectorXd>& samples);

    // Visualization Helpers
    void publishCollisionMarkers(const Eigen::VectorXd& q);
    void publishDistanceMarker(const Eigen::Vector3d& p1, const Eigen::Vector3d& p2, double distance);

    // --- Robot-URDF-Message ---
    std::string urdf_string_;
    bool urdf_received_ = false;

    // --- ROS 2 Subscribers ---
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_state_sub_;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr robot_description_sub_;
    rclcpp::Subscription<visualization_msgs::msg::MarkerArray>::SharedPtr obstacle_sub_;
    //rclcpp::Subscription<octomap_msgs::msg::Octomap>::SharedPtr octomap_sub_;

    // --- Grasp-State Subscriber ---
    rclcpp::Subscription<triago_cbf_msgs::msg::GraspStateUpdate>::SharedPtr grasp_state_sub_;
    // --- ROS 2 Publisher ---
    rclcpp::Publisher<triago_cbf_msgs::msg::CBFParams>::SharedPtr cbf_result_pub_;

    // Publishers for Live Plotter
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr cbf_value_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr wls_metrics_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr freq_cbf_pub_;

    // --- ROS 2 Timer for control loop ---
    rclcpp::TimerBase::SharedPtr timer_;
    
    // --- Current State ---
    Eigen::VectorXd current_q_;
    Eigen::VectorXd current_q_arms_;
    Eigen::VectorXd current_v_;
    // --- Mutex for accessing joint states from callbacks and main loop ---
    std::mutex state_mutex_;
    std::mutex geom_mutex_; // Protects geom_model_ and geom_data_ during async updates

    // --- Arms Configuration Space Radius ---
    double reachable_radius_;
    // --- Arms Extracted 
    std::vector<int> arms_q_indices_; 
    std::vector<int> arms_v_indices_; 

    // --- Pinocchio Data Structures ---
    pinocchio::Model model_;           // Kinematic model (joints, limits)
    pinocchio::Data data_;             // Kinematic data (cache)
    pinocchio::GeometryModel geom_model_; // Collision model (meshes)
    pinocchio::GeometryData geom_data_;   // Collision data (cache)
    pinocchio::GeometryModel geom_model_from_urdf_; //Original

    // // --- Extracted Arm Chains ---
    std::vector<ChainConfig> robot_parts_;
    std::map<std::string, std::vector<std::vector<std::string>>> chains_map_;

    // --- CBF Results ---
    Eigen::MatrixXd Hb_result;
    Eigen::VectorXd db_result;
    bool solver_converged_;

    // --- Parameters ---
    double dt_;
    int N_;
    // --- CBF safety parameters (exposed as ROS params; see constructor) ---
    // alpha_            : class-K gain. Allowed approach rate = alpha*(h - margin).
    // safety_margin_    : hard standoff distance kept from contact [m].
    // detection_horizon_: distance at which a pair starts generating a constraint [m].
    //                     Beyond this the arm is UNCONSTRAINED, so it must be large
    //                     enough to brake from the max approach speed.
    // k_brake_          : predictive lookahead [s]; margin grows with approach speed.
    double alpha_ = 0.5;                 // tunable
    double safety_margin_ = 0.03;        // raised from 0.01 (1cm -> 3cm standoff)
    double detection_horizon_ = 0.20;    // raised from 0.10 (10cm -> 20cm braking room)
    double k_brake_ = 0.5;               // predictive braking lookahead [s]
    
    // --- Random Number Generator ---
    std::mt19937 gen_;

    // --- Visualization ---
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr capsule_pub_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr distance_marker_pub_;    
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr ee_push_pub_;
    Eigen::Vector3d p1_curr_;
    Eigen::Vector3d p2_curr_;
    std::string closest_geom1_;
    std::string closest_geom2_;

    // --- Member for h_wls Calculationd
    bool is_first_iter_ = true;
    double prev_h_ = 0.0;
    double expected_h_ = 0.0;
    Eigen::VectorXd prev_q_;
    Eigen::VectorXd prev_gradient_;

    // =========================================================================
    // WORLD OBJECT & GRASP-STATE COLLISION MANAGEMENT
    // =========================================================================
    // Tracks registered world objects (graspable obstacles) by their object_id.
    // Each entry stores the geometry index in geom_model_ and its metadata.
    struct WorldObjectInfo {
        size_t geom_index;              // Index in geom_model_.geometryObjects
        std::string object_id;          // Unique identifier (e.g., "red_cylinder")
        uint8_t shape_type;             // 0=cylinder, 1=box, 2=sphere
        double dimensions[3];           // Shape half-dims
    };
    std::map<std::string, WorldObjectInfo> world_objects_;

    // Current grasp state per arm: which object is being approached or held.
    struct ArmGraspState {
        uint8_t phase = 0;              // 0=IDLE, 1=APPROACHING, 2=ATTACHED, 3=RELEASED
        std::string object_id;          // Target object (empty when IDLE)
    };
    std::map<std::string, ArmGraspState> arm_grasp_states_;

    // Stores the set of collision pairs that were REMOVED during approach/attach
    // so they can be restored upon release. Keyed by "<object_id>@<arm>" so
    // that, during a handover, the giver's and receiver's removed pairs for
    // the SAME object are tracked independently (only the releasing arm's
    // pairs are restored, not the arm that is still holding the object).
    std::map<std::string, std::vector<pinocchio::CollisionPair>> removed_pairs_;

    // Collision pairs whose restoration was DEFERRED at release time because the
    // releasing arm was still too close to (or overlapping) the just-released
    // object. Keyed by "<object_id>@<arm>". processPendingRestorations() adds
    // each group back once the arm has moved clear, avoiding a QP-infeasible
    // "born-violated" barrier constraint. Also stores the object geometry index
    // used to measure clearance.
    std::map<std::string, std::vector<pinocchio::CollisionPair>> pending_restore_pairs_;
    // Throttle counter so the (relatively expensive) clearance check does not
    // run at the full control rate.
    int pending_restore_tick_ = 0;

    // Helper: build the compound key used by removed_pairs_.
    static std::string objectArmKey(const std::string& object_id, const std::string& arm) {
        return object_id + "@" + arm;
    }

    // Stores the end-effector<->end-effector collision pairs relaxed for a
    // handover in progress, keyed by object_id (one handover per object at a
    // time). Restored once the giver has retreated clear of the receiver.
    std::map<std::string, std::vector<pinocchio::CollisionPair>> handover_contact_pairs_;

    // The full set of collision pairs after initial defineCollisionPairs().
    // Used as a baseline for restoring pairs after release.
    std::vector<pinocchio::CollisionPair> baseline_collision_pairs_;
};

} 

#endif 