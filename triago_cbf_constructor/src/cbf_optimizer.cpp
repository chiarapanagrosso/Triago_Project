#ifndef DEBUG_MODE
#define DEBUG_MODE 1
#endif

#if DEBUG_MODE
#define LOG_DEBUG(stmt) stmt
#else
#define LOG_DEBUG(stmt) do {} while(0)
#endif

#include "triago_cbf_constructor/cbf_optimizer.hpp"

// --- Standard C++ Utils ---
#include <iostream>
#include <algorithm> // std::max, std::min_element
#include <sstream>
#include <fstream>
#include <thread>
#include <chrono>
#include <cmath> // std::isfinite (obstacleCallback dimension/pose validation)
#include <omp.h> 

// Pinocchio Parsers & Algorithms
#include <pinocchio/parsers/urdf.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/geometry.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/collision/collision.hpp>

// FCL Geometry 
#include <hpp/fcl/shape/geometric_shapes.h>

#include <omp.h> // For parallel SDF computation
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tinyxml2.h>



namespace triago_cbf {

CBFConstructor::CBFConstructor(double dt, int num_samples)
                : Node("cbf_constructor_node"), solver_converged_(false), dt_(dt), N_(num_samples), gen_(std::random_device{}()){
    // 1. Subscribe to /robot_description topic and retrieve URDF. Subscribe to /joint_states
    RCLCPP_INFO(this->get_logger(), "Initializing ROS 2 node. Waiting for URDF...");

    // --- Safety parameters (tunable at runtime; conservative defaults) ---
    alpha_             = this->declare_parameter<double>("cbf_alpha", alpha_);
    safety_margin_     = this->declare_parameter<double>("cbf_safety_margin", safety_margin_);
    detection_horizon_ = this->declare_parameter<double>("cbf_detection_horizon", detection_horizon_);
    k_brake_           = this->declare_parameter<double>("cbf_k_brake", k_brake_);
    RCLCPP_INFO(this->get_logger(),
        "[CBF] Safety params: alpha=%.3f, safety_margin=%.3f m, detection_horizon=%.3f m, k_brake=%.3f s",
        alpha_, safety_margin_, detection_horizon_, k_brake_);

    robot_description_sub_ = this->create_subscription<std_msgs::msg::String>(
        "/robot_description",
        rclcpp::QoS(rclcpp::KeepLast(1)).transient_local(),
        std::bind(&CBFConstructor::robotDescriptionCallback, this, std::placeholders::_1));

    // auto start_time = std::chrono::steady_clock::now();
    rclcpp::Time start_time = this->now();
    rclcpp::Rate rate(10); // Check 10Hz
    
    while (!urdf_received_ && rclcpp::ok()) {
        rclcpp::spin_some(this->get_node_base_interface());
        
        // Controllo Timeout
        //auto elapsed = std::chrono::steady_clock::now() - start_time;
        rclcpp::Time current_time = this->now();
        auto elapsed = current_time - start_time;
        if (elapsed > std::chrono::seconds(5)) {
            RCLCPP_ERROR(this->get_logger(), "TIMEOUT: /robot_description not received within 5 seconds.");
            break; 
        }
        
        rate.sleep();
    }

    // 2. Build Pinocchio model from FULL URDF (no filtering)
    pinocchio::urdf::buildModelFromXML(urdf_string_, model_);

    std::stringstream ss(urdf_string_);
    std::vector<std::string> package_dirs;
    package_dirs.push_back("/opt/pal/alum/share");
     
    try {
        pinocchio::urdf::buildGeom(model_, ss, pinocchio::COLLISION, 
                                   geom_model_from_urdf_, package_dirs);
        
        RCLCPP_INFO(this->get_logger(), 
            "[CBFConstructor] Full Geometry Loaded: %zu objects (Meshes included).", 
            geom_model_from_urdf_.ngeoms);
    } 
    catch (const std::exception& e) {
        RCLCPP_ERROR(this->get_logger(), "Geometry Load Error: %s", e.what());
    }


    // Debug dump of model metadata
    LOG_DEBUG(std::cout << "[CBFConstructor] URDF successfully parsed! " << std::endl);
    LOG_DEBUG(std::cout << "Total Config Size (nq): " << model_.nq << std::endl);
    LOG_DEBUG(std::cout << "Total Velocity Size (nv): " << model_.nv << std::endl);
    LOG_DEBUG(for (int i = 1; i < model_.njoints; i++) {
        std::cout << "Index: " << i 
                  << " | Name: " << model_.names[i] 
                  << " | q_idx: " << model_.idx_qs[i] 
                  << " | # of coordinates consumed: " << model_.nqs[i] << std::endl;
    });

    data_ = pinocchio::Data(model_);

    // Subscribe to /joint_states
    current_q_ = pinocchio::neutral(model_);
    current_v_ = Eigen::VectorXd::Zero(model_.nv);

    std::cout << "[CBFConstructor] Initializing subscription to /joint_states topic..." << std::endl;
    joint_state_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
    "/joint_states",
    rclcpp::QoS(rclcpp::KeepLast(1)).durability_volatile(),
    std::bind(&CBFConstructor::jointStateCallback, this, std::placeholders::_1));


    // 4. Setup Robot buffer and wait for TF tree to stabilize
  robot_parts_ = {
        {"right_arm", "arm_right_", 0.072, true, false, 0.0},
        {"right_wrist", "wrist_right_", 0.0, false, false, 2.0},
        {"right_gripper", "gripper_right_", 0.0, false, false,0.0},
 
        {"left_arm", "arm_left_",0.072, true, false, 0.0},
        {"left_wrist", "wrist_left_", 0.0, false,false, 2.0},
        {"left_gripper", "gripper_left_", 0.0, false, false,0.0},

        {"mobile_base", "base_", 0.0, false, false, 0.0}, 
        {"torso", "torso_", 0.0, false, false, 0.0}, 

       {"head_arm", "arm_head_", 0.075, true, false, 0.0}
    };

 
    std::vector<std::string> controlled_links_names;
    arms_q_indices_.clear();
    arms_v_indices_.clear();

    RCLCPP_INFO(this->get_logger(), "=== ROBOT CHAIN EXTRACTION REPORT ===");

    for (const auto& part : robot_parts_) {
        
        std::vector<std::vector<std::string>> full_chain = extractChainFromURDF(part.search_prefix);
        

        if (full_chain.empty()) {
            LOG_DEBUG(std::cout << "[CBFConstructor] Skipping " << part.search_prefix << " from chain extraction." << std::endl;)
            continue;
        }

        size_t total_links = 0;

        for(auto& chain : full_chain){
            if(!chain.empty()) {
                chain.erase(chain.begin());
            }
            total_links += chain.size();
            // full_chain.pop_back(); 
        }

        chains_map_[part.name_id] = full_chain;

        LOG_DEBUG(
            std::cout << "[CBFConstructor] Extracted " << total_links
                    << " links for " << part.search_prefix.c_str() << std::endl;
            for (const auto& chain : full_chain) {
                for(const auto& name : chain)
                std::cout << "  - " << name << std::endl;
            };
        )


        if (part.active_for_control) {    
            for(const auto& chain : full_chain){
                for(const auto& link_name : chain){
                    pinocchio::FrameIndex frame_id = model_.getBodyId(link_name);
                    pinocchio::JointIndex joint_id = model_.frames[frame_id].parentJoint;

                    std::string j_name = model_.names[joint_id];
                    bool is_part_joint = (j_name.find(part.search_prefix) != std::string::npos); 
                    if(model_.joints[joint_id].nv()>0 && is_part_joint){
                        arms_q_indices_.push_back(model_.joints[joint_id].idx_q());
                        arms_v_indices_.push_back(model_.joints[joint_id].idx_v());
                        controlled_links_names.push_back(link_name);
                        LOG_DEBUG(std::cout << "[CBFConstructor] Adding Joint " << model_.names[joint_id] << " to DoFs" << std::endl;)
                    }

                    
                }
            }

        }
    }

    // Keep q/v indices aligned: sort and unique as paired entries by q index
    std::vector<std::pair<int, int>> arm_dof_pairs;
    arm_dof_pairs.reserve(arms_q_indices_.size());
    for (size_t i = 0; i < arms_q_indices_.size(); ++i) {
        arm_dof_pairs.emplace_back(arms_q_indices_[i], arms_v_indices_[i]);
    }

    std::sort(arm_dof_pairs.begin(), arm_dof_pairs.end(),
        [](const std::pair<int, int>& a, const std::pair<int, int>& b) {
            if (a.first != b.first) return a.first < b.first;
            return a.second < b.second;
        });

    arm_dof_pairs.erase(
        std::unique(arm_dof_pairs.begin(), arm_dof_pairs.end(),
            [](const std::pair<int, int>& a, const std::pair<int, int>& b) {
                return a.first == b.first;
            }),
        arm_dof_pairs.end());

    arms_q_indices_.clear();
    arms_v_indices_.clear();
    arms_q_indices_.reserve(arm_dof_pairs.size());
    arms_v_indices_.reserve(arm_dof_pairs.size());

    for (const auto& p : arm_dof_pairs) {
        arms_q_indices_.push_back(p.first);
        arms_v_indices_.push_back(p.second);
    }


    LOG_DEBUG(std::cout << "[CBFConstructor] Registered " << arms_q_indices_.size() << " arm DoFs for sampling." << std::endl;)
        
    obstacle_sub_ = this->create_subscription<visualization_msgs::msg::MarkerArray>(
        "/perception/bounding_boxes", 10,
        std::bind(&CBFConstructor::obstacleCallback, this, std::placeholders::_1)
    );

    // --- Grasp-State Subscription (from grasp module) ---
    grasp_state_sub_ = this->create_subscription<triago_cbf_msgs::msg::GraspStateUpdate>(
        "/grasp_module/grasp_state", 10,
        std::bind(&CBFConstructor::graspStateCallback, this, std::placeholders::_1)
    );

    // Initialize arm grasp states
    arm_grasp_states_["left"] = {0, ""};
    arm_grasp_states_["right"] = {0, ""};

      

    // octomap_sub_ = this->create_subscription<octomap_msgs::msg::Octomap>(
    // "/octomap_binary", 1, 
    // std::bind(&CBFConstructor::octomapCallback, this, std::placeholders::_1));

    // 7. Build auto-capsules using Pinocchio kinematics (NEW LOGIC)
    buildAutoCapsules();
 
    geom_data_ = pinocchio::GeometryData(geom_model_);

    // Save the baseline collision pairs for later restoration after grasp release.
    baseline_collision_pairs_ = geom_model_.collisionPairs;

    reachable_radius_ = computeReachableRadius();

    // 8. Inizialize Publisher for CBF Results and Plot
    cbf_result_pub_ = this->create_publisher<triago_cbf_msgs::msg::CBFParams>("/triago/cbf_results", 10);

    // Initialize Result 
    // Hb_result = -Eigen::MatrixXd::Identity(this->getConfigSpaceDim(), this->getConfigSpaceDim()); 
    // db_result = 0.0;

    // 9. Visualization Publishers
    capsule_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>("/triago/debug/capsules", 10);
    distance_marker_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>("/triago/debug/closest_distance", 10);

    // 9. Plot Publishers
    cbf_value_pub_ = this->create_publisher<std_msgs::msg::Float64>("/triago/cbf_val", 10);
    wls_metrics_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("/triago/wls_metrics", 10);
    freq_cbf_pub_ = this->create_publisher<std_msgs::msg::Float64>("/triago/freq_cbf", 10);
    std::cout << "[CBFConstructor] Initialized." << "Samples: " << N_  << ", dt: " << dt_ << "s" << std::endl;

    timer_ = this->create_wall_timer(std::chrono::milliseconds(static_cast<int>(dt_*1000)), std::bind(&CBFConstructor::solveHyperplane, this));
}



// Helper: Subscribe to /robot_description topic and retrieve URDF string
void CBFConstructor::robotDescriptionCallback(std::shared_ptr<std_msgs::msg::String> msg) {
    if (msg->data.empty()) {
        RCLCPP_WARN(this->get_logger(), "Received empty URDF on /robot_description");
        return;
    }

    urdf_string_ = msg->data;
    urdf_received_ = true;
    RCLCPP_INFO(this->get_logger(), "URDF successfully received.");
}

// Callback: Update current joint states from /joint_states topic
void CBFConstructor::jointStateCallback(const sensor_msgs::msg::JointState::SharedPtr msg) {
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
            current_q_[q_idx] = position;
            current_v_[v_idx] = velocity;
        }
        else if (nq == 2) {
            current_q_[q_idx] = cos(position);
            current_q_[q_idx + 1] = sin(position);          
            current_v_[v_idx] = velocity;      
        } else {
            LOG_DEBUG(std::cerr << "[CBFConstructor] Joint name not found in model: " << name << std::endl);
        }
    }

    }


}

void CBFConstructor::octomapCallback(const octomap_msgs::msg::Octomap::SharedPtr msg)
{
    // 1. Lock the geometry model (Thread Safety)
    std::lock_guard<std::mutex> lock(geom_mutex_);

    // 2. Convert the ROS2 binary message into a native C++ OctoMap Tree
    std::shared_ptr<octomap::OcTree> octree(
        dynamic_cast<octomap::OcTree*>(octomap_msgs::binaryMsgToMap(*msg))
    );

    if (!octree) {
        RCLCPP_ERROR(this->get_logger(), "Failed to create octree from ROS2 message");
        return;
    }

    // 3. Wrap the C++ OctoMap into an HPP-FCL Collision Geometry
    hpp::fcl::CollisionGeometryPtr_t fcl_octree(new hpp::fcl::OcTree(octree));

    // We treat the entire environment as a single, massive collision object
    std::string obs_name = "global_environment_octomap";

    if (geom_model_.existGeometryName(obs_name)) {
        // OBSTACLE EXISTS: Dynamically update the internal voxel structure
        pinocchio::GeomIndex geom_id = geom_model_.getGeometryId(obs_name);
        
        // Instead of updating translation, we replace the entire geometry pointer.
        // Pinocchio/FCL will automatically use the new voxel grid for the next computation.
        geom_model_.geometryObjects[geom_id].geometry = fcl_octree;
        
    } 
    else {
        // NEW OBSTACLE (First loop): Add the global OctoMap to the Pinocchio model
        RCLCPP_INFO(this->get_logger(), "Initializing Global OctoMap in CBF...");
        
        // The OctoMap is already natively expressed in the base frame, so placement is Identity
        pinocchio::SE3 placement = pinocchio::SE3::Identity();
        
        // 0 is the universe (world) frame in Pinocchio
        pinocchio::GeometryObject octomap_obj(obs_name, 0, placement, fcl_octree);
        size_t new_obs_geom_id = geom_model_.addGeometryObject(octomap_obj);
        
        // --- INTELLIGENT COLLISION PAIRING ---
        // Add collision pairs between the Robot Links and the massive OctoMap.
        for (size_t i = 0; i < geom_model_.geometryObjects.size(); ++i) {
            const auto& go = geom_model_.geometryObjects[i];

            // ParentJoint > 0 means it's a moving part of the robot
            if (go.parentJoint > 0) {
                geom_model_.addCollisionPair(pinocchio::CollisionPair(i, new_obs_geom_id));
            }
        }
        
        // Reinitialize geom_data_ ONLY on the very first frame when the object is added.
        // Subsequent updates just swap the pointer, so we save CPU time by not re-allocating.
        geom_data_ = pinocchio::GeometryData(geom_model_);
    }
}

namespace {
// Shape types matching the visualization_msgs/Marker::{CUBE,CYLINDER,SPHERE}
// constants that gazebo_groundtruth_obstacles.py and tabletop_perception_node
// already emit (see triago_perception's marker-construction code). This is
// the Phase-1 "respect the reported shape type" fix (engineering brief,
// Section 1.3): every perceived object was previously boxed regardless of
// marker.type, which is INCORRECT TODAY for any CYLINDER marker (e.g. a
// "red_cylinder" obstacle gets approximated as a box using scale.x/y/z as if
// they were box side lengths, rather than [diameter, diameter, length]).
bool isFiniteAndPositive(double v) { return std::isfinite(v) && v > 0.0; }
}  // namespace

void CBFConstructor::obstacleCallback(const visualization_msgs::msg::MarkerArray::SharedPtr msg)
{
    // Lock the geometry model to prevent the QP solver from reading while we write
    std::lock_guard<std::mutex> lock(geom_mutex_);

    bool model_changed = false;

    for (const auto& marker : msg->markers) {
        // --- Frame validation (Section 1.3: "Validate header.frame_id"). ---
        // obstacleCallback places geometry directly in the universe/world
        // frame (joint 0), which is what the CBF/QP pipeline treats as
        // base_footprint. A marker in any other frame would be silently
        // misplaced with no TF transform applied, corrupting collision
        // geometry. We do not yet have a generic TF lookup here (Phase 2+ if
        // a real sensor-frame source is added); for now, reject anything that
        // isn't already in the expected frame rather than silently
        // mis-placing it.
        static const std::string kExpectedFrame = "base_footprint";
        if (!marker.header.frame_id.empty() && marker.header.frame_id != kExpectedFrame) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                "[Obstacle] Marker ns='%s' has frame_id='%s' (expected '%s'). "
                "obstacleCallback does not transform obstacle poses; dropping "
                "this marker to avoid placing geometry in the wrong frame.",
                marker.ns.c_str(), marker.header.frame_id.c_str(), kExpectedFrame.c_str());
            continue;
        }

        // Use the marker namespace directly as the obstacle name.
        // The groundtruth node sets ns = gazebo_model_name (e.g., "red_cylinder",
        // "picking_table"), which is the same identifier the grasp module uses
        // in GraspStateUpdate.object_id. This ensures both systems refer to the
        // same obstacle by the same name. tabletop_perception_node (Phase 1)
        // now sets ns = "<role>_<track_id>" (e.g. "target_17"), which is
        // likewise unique per tracked object -- both sources satisfy the
        // "one CBF object per perceived object" identity contract without any
        // change to this key-extraction line.
        std::string obs_name = marker.ns;

        // Handle DELETEALL: clear every obstacle this callback has ever
        // registered (Section 1.3: "Handle DELETE and DELETEALL"). We only
        // clear the marker-sourced obstacles -- world_objects_ registered via
        // GraspStateUpdate are a distinct registry and are intentionally left
        // alone (they are managed by the grasp lifecycle, not this topic).
        if (marker.action == visualization_msgs::msg::Marker::DELETEALL) {
            for (auto& go : geom_model_.geometryObjects) {
                if (world_objects_.find(go.name) == world_objects_.end()) {
                    go.placement.translation() = Eigen::Vector3d(100, 100, 100);
                }
            }
            RCLCPP_INFO(this->get_logger(), "[Obstacle] DELETEALL: parked all non-grasp obstacles.");
            continue;
        }

        // Handle DELETE action: remove the obstacle from the geometry model.
        if (marker.action == visualization_msgs::msg::Marker::DELETE) {
            if (geom_model_.existGeometryName(obs_name)) {
                // Never let this topic delete/park a grasp-managed object: the
                // grasp module owns that lifecycle via GraspStateUpdate, and a
                // stray DELETE here (e.g. a tracker churn on the perception
                // side while an object is attached) must not yank it out from
                // under an in-progress grasp.
                if (world_objects_.find(obs_name) != world_objects_.end()) {
                    RCLCPP_WARN(this->get_logger(),
                        "[Obstacle] Ignoring DELETE for '%s': object is grasp-managed "
                        "(owned by GraspStateUpdate lifecycle, not this topic).",
                        obs_name.c_str());
                    continue;
                }
                // We cannot easily remove a geometry from Pinocchio's geom_model_
                // at runtime without rebuilding. Instead, move it far away so it
                // doesn't generate constraints.
                pinocchio::GeomIndex geom_id = geom_model_.getGeometryId(obs_name);
                geom_model_.geometryObjects[geom_id].placement.translation() = Eigen::Vector3d(100, 100, 100);
            }
            continue;
        }

        double x = marker.pose.position.x;
        double y = marker.pose.position.y;
        double z = marker.pose.position.z;
        double quat_x = marker.pose.orientation.x;
        double quat_y = marker.pose.orientation.y;
        double quat_z = marker.pose.orientation.z;
        double quat_w = marker.pose.orientation.w;
        double sx = marker.scale.x;
        double sy = marker.scale.y;
        double sz = marker.scale.z;

        // --- Reject invalid geometry/pose (Section 1.3: "Reject zero, NaN or
        // invalid dimensions"). A malformed marker must never reach FCL: a
        // zero or NaN dimension can produce an FCL shape with undefined
        // collision behaviour, silently defeating the safety boundary this
        // callback exists to enforce. ---
        bool pose_finite = std::isfinite(x) && std::isfinite(y) && std::isfinite(z)
            && std::isfinite(quat_x) && std::isfinite(quat_y) && std::isfinite(quat_z) && std::isfinite(quat_w);
        bool quat_norm_ok = std::abs(quat_x*quat_x + quat_y*quat_y + quat_z*quat_z + quat_w*quat_w - 1.0) < 0.1;
        if (!pose_finite || !quat_norm_ok) {
            RCLCPP_WARN(this->get_logger(),
                "[Obstacle] Rejecting marker ns='%s': non-finite or non-unit pose/orientation.",
                obs_name.c_str());
            continue;
        }

        Eigen::Quaterniond quat(quat_w, quat_x, quat_y, quat_z);
        quat.normalize();

        // --- Shape-aware geometry construction (Section 1.3). ---
        // Mirrors the marker-construction convention documented in
        // triago_perception/scripts/gazebo_groundtruth_obstacles.py:
        //   CUBE     -> Box with FULL side lengths (scale.x/y/z), not half-extents.
        //   CYLINDER -> scale.x = scale.y = diameter, scale.z = length.
        //   SPHERE   -> scale.x = scale.y = scale.z = diameter.
        // Anything else (LINE_LIST, TEXT_VIEW_FACING, etc.) is not a
        // collision-relevant shape and is skipped rather than mis-boxed.
        hpp::fcl::CollisionGeometryPtr_t fcl_shape;
        bool dims_valid = false;
        switch (marker.type) {
            case visualization_msgs::msg::Marker::CYLINDER: {
                double diameter = sx; // sx == sy by convention
                double length = sz;
                dims_valid = isFiniteAndPositive(diameter) && isFiniteAndPositive(length);
                if (dims_valid) {
                    fcl_shape.reset(new hpp::fcl::Cylinder(diameter / 2.0, length));
                }
                break;
            }
            case visualization_msgs::msg::Marker::SPHERE: {
                double diameter = sx;
                dims_valid = isFiniteAndPositive(diameter);
                if (dims_valid) {
                    fcl_shape.reset(new hpp::fcl::Sphere(diameter / 2.0));
                }
                break;
            }
            case visualization_msgs::msg::Marker::CUBE:
            default: {
                // Unknown/unspecified marker types fall back to a conservative
                // box using the reported scale, matching prior behaviour for
                // any producer that only ever sends CUBE (the default type
                // when a Marker is default-constructed).
                dims_valid = isFiniteAndPositive(sx) && isFiniteAndPositive(sy) && isFiniteAndPositive(sz);
                if (dims_valid) {
                    fcl_shape.reset(new hpp::fcl::Box(sx, sy, sz));
                }
                break;
            }
        }

        if (!dims_valid || !fcl_shape) {
            RCLCPP_WARN(this->get_logger(),
                "[Obstacle] Rejecting marker ns='%s' (type=%d): zero/NaN/invalid dimensions "
                "(scale=[%.4f, %.4f, %.4f]).",
                obs_name.c_str(), marker.type, sx, sy, sz);
            continue;
        }

        if (geom_model_.existGeometryName(obs_name)) {
            // OBSTACLE EXISTS: update its pose AND geometry.
            pinocchio::GeomIndex geom_id = geom_model_.getGeometryId(obs_name);
            geom_model_.geometryObjects[geom_id].placement.translation() = Eigen::Vector3d(x, y, z);
            geom_model_.geometryObjects[geom_id].placement.rotation() = quat.toRotationMatrix();

            // --- Update dimensions/shape when changed (Section 1.3: "Update
            // geometry when dimensions change beyond a configurable
            // threshold"). The previous implementation only ever updated
            // pose; a shrinking/growing perceived object (or a shape-type
            // change, e.g. UNKNOWN->CYLINDER once enough points accumulate)
            // never reached the collision model after creation.
            //
            // Determine "did the shape category change" by comparing the
            // just-built fcl_shape's runtime type against the existing
            // geometry's runtime type (rather than re-deriving it from
            // marker.type), so this stays correct regardless of which marker
            // types map to which FCL shape above. ---
            auto* existing_geom = geom_model_.geometryObjects[geom_id].geometry.get();
            bool shape_type_changed =
                (dynamic_cast<hpp::fcl::Cylinder*>(fcl_shape.get()) && !dynamic_cast<hpp::fcl::Cylinder*>(existing_geom))
                || (dynamic_cast<hpp::fcl::Sphere*>(fcl_shape.get()) && !dynamic_cast<hpp::fcl::Sphere*>(existing_geom))
                || (dynamic_cast<hpp::fcl::Box*>(fcl_shape.get()) && !dynamic_cast<hpp::fcl::Box*>(existing_geom));

            bool dims_changed = false;
            if (!shape_type_changed) {
                // Compare against the current geometry's extent using the
                // same convention used to build it, gated by a small
                // configurable threshold so pose-only republishes (the common
                // case) don't trigger a swap every frame.
                const double kDimChangeThresholdM = 0.01; // 1cm, matches Section 1.3's "configurable threshold"
                if (auto* box = dynamic_cast<hpp::fcl::Box*>(geom_model_.geometryObjects[geom_id].geometry.get())) {
                    Eigen::Vector3d full_side = box->halfSide * 2.0;
                    dims_changed = (std::abs(full_side.x() - sx) > kDimChangeThresholdM)
                        || (std::abs(full_side.y() - sy) > kDimChangeThresholdM)
                        || (std::abs(full_side.z() - sz) > kDimChangeThresholdM);
                } else if (auto* cyl = dynamic_cast<hpp::fcl::Cylinder*>(geom_model_.geometryObjects[geom_id].geometry.get())) {
                    dims_changed = (std::abs(cyl->radius * 2.0 - sx) > kDimChangeThresholdM)
                        || (std::abs(cyl->halfLength * 2.0 - sz) > kDimChangeThresholdM);
                } else if (auto* sph = dynamic_cast<hpp::fcl::Sphere*>(geom_model_.geometryObjects[geom_id].geometry.get())) {
                    dims_changed = std::abs(sph->radius * 2.0 - sx) > kDimChangeThresholdM;
                }
            }

            if (shape_type_changed || dims_changed) {
                geom_model_.geometryObjects[geom_id].geometry = fcl_shape;
                RCLCPP_INFO(this->get_logger(),
                    "[Obstacle] Updated geometry for '%s' (shape_type_changed=%d, dims_changed=%d).",
                    obs_name.c_str(), shape_type_changed, dims_changed);
                // Replacing the geometry pointer in place does not change the
                // number of geometry objects or collision pairs, so no
                // model_changed/geom_data_ reinit is required for this case
                // alone -- FCL reads geometryObjects[i].geometry fresh each
                // distance query.
            }
        } 

        else {
            // NEW OBSTACLE: Add it to the Pinocchio model
            RCLCPP_INFO(this->get_logger(), "Adding new collision object to CBF: %s (type=%d)",
                        obs_name.c_str(), marker.type);
            
            pinocchio::SE3 placement(quat.toRotationMatrix(), Eigen::Vector3d(x, y, z));
            
            // 0 is the universe (world) frame in Pinocchio
            pinocchio::GeometryObject new_obj(obs_name, 0, placement, fcl_shape);
            size_t new_obs_geom_id = geom_model_.addGeometryObject(new_obj);
            
            // Add collision pairs between the new obstacle and all robot links
            for (size_t i = 0; i < geom_model_.geometryObjects.size(); ++i) {
                const auto& go = geom_model_.geometryObjects[i];

                if (go.parentJoint > 0) {
                    geom_model_.addCollisionPair(pinocchio::CollisionPair(i, new_obs_geom_id));
                }
            }
            model_changed = true;
        }
    }

    // If a new object was added, we MUST reinitialize the geom_data_ struct
    // so FCL knows about the new collision pairs (Section 1.3: "Reinitialize
    // GeometryData when geometry objects or collision pairs change").
    if (model_changed) {
        geom_data_ = pinocchio::GeometryData(geom_model_);
    }
}

// Helper: Extract arms links names to define right and left chain
std::vector<std::vector<std::string>> CBFConstructor::extractChainFromURDF(const std::string& chain_prefix) {
    tinyxml2::XMLDocument doc;
    if(doc.Parse(urdf_string_.c_str()) != tinyxml2::XML_SUCCESS) {
        throw std::runtime_error("[CBFConstructor] Failed to parse URDF XML!");
    }   
    
    auto robot_elem = doc.FirstChildElement("robot");
    if(!robot_elem) throw std::runtime_error("[CBFConstructor] Invalid URDF: No <robot> tag.");

    // Data structures for topological sorting
    // We map Parent -> Child to recreate the tree structure
    std::map<std::string, std::vector<std::string>> adjacency_list; 
    std::set<std::string> all_children; 
    std::set<std::string> chain_links;

    // 1. Scan ALL joints to build the connectivity graph for the requested chain
    for(auto joint_elem = robot_elem->FirstChildElement("joint"); joint_elem; 
        joint_elem = joint_elem->NextSiblingElement("joint")) {
        
        const char* name_ptr = joint_elem->Attribute("name");
        if(!name_ptr) continue;
        std::string joint_name = name_ptr;

        // Logic: If joint name contains prefix we passed it belongs to the chain
        if (joint_name.find(chain_prefix) == 0) {
            auto parent_elem = joint_elem->FirstChildElement("parent");
            auto child_elem = joint_elem->FirstChildElement("child");

            if(parent_elem && child_elem) {
                std::string p = parent_elem->Attribute("link");
                std::string c = child_elem->Attribute("link");
                
                adjacency_list[p].push_back(c);
                all_children.insert(c);
                chain_links.insert(p); // Track all involved links
                chain_links.insert(c);
            }
        }
    }

    if(adjacency_list.empty()) {
        std::cerr << "[CBFConstructor] Warning: No joints found for chain prefix: " << chain_prefix << std::endl;
        return {};
    }

    // 2. Find the Root(s) of this specific chain
    // The root is the only link in the chain that is a Parent but never a Child (within this chain's context)
    std::vector<std::string> roots;
    bool found_root=false;
    for(const auto& link : chain_links) {
        // If 'link' is a parent in our list, but NOT a child in our list, it's the start.
        if(adjacency_list.count(link) && all_children.find(link) == all_children.end()) {
            roots.push_back(link);
            found_root = true;
        }
    }

    if(!found_root) {
         std::cerr << "[CBFConstructor] Error: Cyclic or broken chain for " << chain_prefix << std::endl;
         return {};
    }

    // 3. Traverse the graph to build all paths from Root to Leafs
    std::vector<std::vector<std::string>> all_chains;
    

   // Recursive Lambda for DFS
    std::function<void(std::string, std::vector<std::string>)> dfs = 
        [&](std::string current, std::vector<std::string> path) {
        
        path.push_back(current);

        // If leaf node (no children in this context), save path
        if(adjacency_list.find(current) == adjacency_list.end()) {
            all_chains.push_back(path);
            return;
        }

        // Recurse on children
        for(const auto& child : adjacency_list[current]) {
            dfs(child, path);
        }
    };

    for(const auto& root : roots) {
        dfs(root, {});
    }


    LOG_DEBUG(std::cout << "[CBFConstructor] For '" << chain_prefix << "' extracted " << all_chains.size() << " chains in order from URDF." << std::endl);
    return all_chains;
}

void CBFConstructor::buildAutoCapsules() {

    
    geom_model_ = pinocchio::GeometryModel(); 
    Eigen::VectorXd q_neutral = pinocchio::neutral(model_); 
       
    // Update kinematics to get global poses in the neutral configuration
    pinocchio::forwardKinematics(model_, data_, q_neutral);
    pinocchio::updateFramePlacements(model_, data_);

    std::set<std::string> processed_links;
    std::set<size_t> global_processed_geom_indices;

    auto process_chain_generic = [&](const ChainConfig& cfg) {
        
      
        // A. Extract chain links based on prefix
        // std::vector<std::vector<std::string>> all_chains = chains_map_.at(cfg.name_id);
        
        // if(all_chains.empty()) {
        //      return; 
        // }

        auto chain_it = chains_map_.find(cfg.name_id);
        if (chain_it == chains_map_.end()) {
            RCLCPP_WARN(this->get_logger(), "[CBFConstructor] Chain name '%s' not found in chains_map_. Skipping.", cfg.name_id.c_str());
            return; 
        }

        std::vector<std::vector<std::string>> all_chains = chain_it->second;
        
        LOG_DEBUG(std::cout << "[DEBUG] Processing chain '" << cfg.name_id << "' with " << all_chains.size() << " sub-chains." << std::endl);
        if(all_chains.empty()) {
             return; 
        }

        // =========================================================
        // CASE A: USE NATIVE URDF GEOMETRY
        // =========================================================
        if (cfg.use_urdf_geometry) {
            int copied_count = 0;
            // Iterate over all chains (e.g., fingers) and all links within them
            for (const auto& chain : all_chains) {                             
                for (const auto& link_name : chain) {
                    if (processed_links.count(link_name)) {
                        continue; 
                    }
                    processed_links.insert(link_name);
                    
                    if (!model_.existBodyName(link_name)) continue;

                    pinocchio::FrameIndex body_id = model_.getBodyId(link_name);
                    int mesh_for_link = 0;

                    // Search in the original URDF model for all geometries attached to this joint
                    for (size_t k = 0; k < geom_model_from_urdf_.ngeoms; ++k) {
                        const auto& geom_obj = geom_model_from_urdf_.geometryObjects[k];
                        
                        // 1. Logica di match: o per Frame ID o per Nome
                        bool match_frame = (geom_obj.parentFrame == body_id);
                        bool match_name = (geom_obj.name.find(link_name) != std::string::npos);

                        // 2. SE la mesh appartiene a questo link...
                        if (match_frame || match_name) {
                            
                            // 3. ... e NON l'abbiamo già caricata prima in un'altra catena...
                            if (global_processed_geom_indices.count(k)) {
                                continue;
                            }

                            // 4. ... ALLORA la segniamo come processata e la carichiamo!
                            global_processed_geom_indices.insert(k);
                            
                            pinocchio::GeometryObject new_geom = geom_obj;
                            new_geom.meshScale *= cfg.scale_factor;
                            new_geom.name = cfg.name_id + "_" + std::to_string(k) + "_" + geom_obj.name;
                            new_geom.meshColor << 0.0, 1.0, 0.0, 0.5; // Green for URDF parts
                            
                            geom_model_.addGeometryObject(new_geom);
                            copied_count++;
                        }
                    }
                }
            }
                        if(copied_count > 0) {
                 RCLCPP_INFO(this->get_logger(), "Part '%s': Copied %d native collision objects from URDF.", 
                    cfg.name_id.c_str(), copied_count);
            }
            return; 
        }
        
        // =========================================================
        // CASE B: SIMPLIFIED GRIPPER CAPSULE (PAL-pro / Allegro)
        // =========================================================
        // A capsule aligned along the finger direction (Z) provides a tighter
        // fit than the previous bounding box: rounded caps eliminate the sharp
        // corner over-approximation that blocked valid approach angles.
        else if (!cfg.use_urdf_geometry && cfg.name_id.find("gripper") != std::string::npos) {
            
            // 1. Find the palm link to attach the capsule
            std::string palm_link = "";
            bool is_allegro_hand = false;
            for(const auto& chain : all_chains) {
                for(const auto& link : chain) {
                    if(link.find("palm_link") != std::string::npos) {
                        palm_link = link;
                        is_allegro_hand = true;
                        break;
                    }
                }
                if(!palm_link.empty()) break;
            }
            
            // Fallback to the first link if palm_link isn't found
            if (palm_link.empty()) palm_link = all_chains[0][0]; 

            double capsule_radius, capsule_half_length;
            if (is_allegro_hand) {
                // Allegro hand: wider fingers, larger envelope
                capsule_radius = 0.12;
                capsule_half_length = 0.06;
            } else {
                // PAL-pro-gripper: narrow parallel-jaw gripper
                // Capsule covers the closed fingers + palm housing.
                // radius=0.065 covers the widest cross-section (finger span)
                // half_length=0.035 gives total capsule length ~0.20m (covers fingertips)
                capsule_radius = 0.065;
                capsule_half_length = 0.035;
            }

            if (model_.existBodyName(palm_link)) {
                pinocchio::FrameIndex body_id = model_.getBodyId(palm_link);
                pinocchio::JointIndex joint_id = model_.frames[body_id].parentJoint;

                auto capsule_shape = std::make_shared<hpp::fcl::Capsule>(capsule_radius, capsule_half_length);

                // Offset so the capsule covers from the palm forward over the fingers.
                // The capsule Z-axis aligns with the finger direction (link local Z).
                pinocchio::SE3 T_offset = pinocchio::SE3::Identity();
                if (is_allegro_hand) {
                    if (palm_link.find("left") != std::string::npos)
                        T_offset.translation() << 0.01, -0.057, 0.03;
                    else if (palm_link.find("right") != std::string::npos)
                        T_offset.translation() << 0.01, 0.057, 0.03;
                } else {
                    // PAL-pro-gripper: capsule centered along finger axis
                    // Slightly further forward (11cm) to cover fingertips fully
                    T_offset.translation() << 0.00, 0.00, 0.11;
                }

                pinocchio::SE3 T_world_joint = data_.oMi[joint_id];
                pinocchio::SE3 T_world_link = data_.oMf[body_id];
                pinocchio::SE3 T_world_capsule = T_world_link * T_offset;
                pinocchio::SE3 T_joint_capsule = T_world_joint.actInv(T_world_capsule);

                pinocchio::GeometryObject geom(cfg.name_id + "_bbox", joint_id, T_joint_capsule, capsule_shape);
                geom.meshColor << 1.0, 0.5, 0.0, 0.6; 
                geom_model_.addGeometryObject(geom);

                RCLCPP_INFO(this->get_logger(), "Part '%s': Placed Capsule (r=%.3f, hl=%.3f) on %s.", 
                    cfg.name_id.c_str(), capsule_radius, capsule_half_length, palm_link.c_str());
            }
            
            LOG_DEBUG(std::cout << "bEFORE FOR CICLE building" << std::endl;)
            // Mark all links in this gripper as processed so we don't do anything else
            for(const auto& chain : all_chains) {
                   LOG_DEBUG(std::cout << "Inside FOR CICLE building" << std::endl;)
                for(const auto& link : chain) processed_links.insert(link);
            }
            return; // Exit here, do not run the auto-capsule logic for the fingers
        }

        // =========================================================
        // CASE C: SIMPLIFIED TORSO BOUNDING BOX (Fixed + Lift)
        // =========================================================
        else if (!cfg.use_urdf_geometry && cfg.name_id.find("torso") != std::string::npos) {
            
            std::string fixed_link = "torso_fixed_link"; // Default fallback
            std::string lift_link = "torso_lift_link";   // Default fallback
           
            for(const auto& chain : all_chains) {
                for(const auto& link : chain) {
                    if(link.find("fixed") != std::string::npos || link.find("column") != std::string::npos) fixed_link = link;
                    if(link.find("lift") != std::string::npos) lift_link = link;
                }
            }

            // 1. 1. FIXED PART BOX
            if (model_.existBodyName(fixed_link)) {
                pinocchio::FrameIndex body_id = model_.getBodyId(fixed_link);
                pinocchio::JointIndex joint_id = model_.frames[body_id].parentJoint;

                auto box_shape = std::make_shared<hpp::fcl::Box>(0.25, 0.27, 0.57); //original (0.22, 0.24, 0.45) * scale factor (1.2)

                pinocchio::SE3 T_offset = pinocchio::SE3::Identity();
                T_offset.translation() << 0.0, 0.0, 0.28; 
                
                pinocchio::SE3 T_world_joint = data_.oMi[joint_id];
                pinocchio::SE3 T_joint_box = T_world_joint.actInv(data_.oMf[body_id] * T_offset);

                pinocchio::GeometryObject geom(cfg.name_id + "_fixed_box", joint_id, T_joint_box, box_shape);
                geom_model_.addGeometryObject(geom);
                RCLCPP_INFO(this->get_logger(), "Placed Fixed Torso Box on %s", fixed_link.c_str());
            }

            // 2. MOBILE PART BOX 
            if (model_.existBodyName(lift_link)) {
                pinocchio::FrameIndex body_id = model_.getBodyId(lift_link);
                pinocchio::JointIndex joint_id = model_.frames[body_id].parentJoint;

                // auto box_shape = std::make_shared<hpp::fcl::Box>(0.39, 0.39, 0.51);
                auto box_shape = std::make_shared<hpp::fcl::Box>(0.39, 0.305, 0.47);
                pinocchio::SE3 T_offset = pinocchio::SE3::Identity();
                // T_offset.translation() << -0.06, 0.0, 0.42; 
                T_offset.translation() << -0.06, 0.0, 0.38; 
                
                pinocchio::SE3 T_world_joint = data_.oMi[joint_id];
                pinocchio::SE3 T_joint_box = T_world_joint.actInv(data_.oMf[body_id] * T_offset);

                pinocchio::GeometryObject geom(cfg.name_id + "_lift_box", joint_id, T_joint_box, box_shape);
                 geom_model_.addGeometryObject(geom);
                RCLCPP_INFO(this->get_logger(), "Placed Mobile Torso Box on %s", lift_link.c_str());
            }

            for(const auto& chain : all_chains) {
                for(const auto& link : chain) processed_links.insert(link);
            }
        }

        // =========================================================
        // CASE D: SIMPLIFIED MOBILE BASE BOUNDING BOX
        // =========================================================
        else if (!cfg.use_urdf_geometry &&  cfg.name_id.find("base")!= std::string::npos) {
            
            std::string anchor_link = "";
            for(const auto& chain : all_chains) {
                for(const auto& link : chain) {
                    if(link.find("base_link") != std::string::npos) {
                        anchor_link = link; break;
                    }
                }
                if(!anchor_link.empty()) break;
            }
            if (anchor_link.empty()) anchor_link = all_chains[0][0]; 

            if (model_.existBodyName(anchor_link)) {
                pinocchio::FrameIndex body_id = model_.getBodyId(anchor_link);
                pinocchio::JointIndex joint_id = model_.frames[body_id].parentJoint;

                // Real dimensions of PAL Robotics TRIAGo OMNI Base
                auto box_shape = std::make_shared<hpp::fcl::Box>(0.78, 0.51, 0.36); //original (0.65, 0.42, 0.30) * scale factor (1.2)

                pinocchio::SE3 T_offset = pinocchio::SE3::Identity();
                // Shift Z up by half height so it sits on the floor
                T_offset.translation() << 0.0, 0.0, 0.1; 

                pinocchio::SE3 T_world_joint = data_.oMi[joint_id];
                pinocchio::SE3 T_world_link = data_.oMf[body_id];
                pinocchio::SE3 T_world_box = T_world_link * T_offset;
                pinocchio::SE3 T_joint_box = T_world_joint.actInv(T_world_box);

                pinocchio::GeometryObject geom(cfg.name_id + "_bbox", joint_id, T_joint_box, box_shape);
                geom_model_.addGeometryObject(geom);

                RCLCPP_INFO(this->get_logger(), "Part '%s': Placed Bounding Box on %s.", cfg.name_id.c_str(), anchor_link.c_str());
            }

            for(const auto& chain : all_chains) {
                for(const auto& link : chain) processed_links.insert(link);
            }
        }

        // =========================================================
        // CASE E: AUTO CAPSULES (For Arms/Wrists)
        // =========================================================

        else if (!cfg.use_urdf_geometry && cfg.name_id.find("arm") != std::string::npos) {

            for(const auto& chain_links : all_chains) {
            pinocchio::FrameIndex id_start = model_.getBodyId(chain_links[0]);
            Eigen::Vector3d current_chain_tip = data_.oMf[id_start].translation();

                for(size_t i = 0; i < chain_links.size() - 1; ++i) {
                    std::string curr_link = chain_links[i];
                    std::string next_link = chain_links[i+1];

                    if(!model_.existBodyName(curr_link) || !model_.existBodyName(next_link)) continue;
                    
                    if (processed_links.count(curr_link)) {
                        continue; 
                    }

                    processed_links.insert(curr_link);
                    pinocchio::FrameIndex id_curr = model_.getBodyId(curr_link);
                    pinocchio::FrameIndex id_next = model_.getBodyId(next_link);
                    pinocchio::JointIndex joint_curr = model_.frames[id_curr].parentJoint;


                    
                    // 1. Calculate relative transform (Where is 'next' seen from 'curr'?)
                    pinocchio::SE3 T_curr = data_.oMf[id_curr];
                    pinocchio::SE3 T_next = data_.oMf[id_next];
                    pinocchio::SE3 T_rel = T_curr.actInv(T_next);
                    Eigen::Vector3d p_rel = T_rel.translation();

                    // 2. Identify Dominant Axis (X, Y, or Z) to avoid diagonal capsules
                    int axis_idx = 0;
                    if (std::abs(p_rel.y()) > std::abs(p_rel.x())) axis_idx = 1;
                    if (std::abs(p_rel.z()) > std::abs(p_rel(axis_idx))) axis_idx = 2;

                    double length = std::abs(p_rel(axis_idx));
                    double sign = (p_rel(axis_idx) >= 0) ? 1.0 : -1.0;

                    // Handle overlapping joints (length ~ 0)
                    if(length < 1e-4) {
                        auto shape = std::make_shared<hpp::fcl::Sphere>(cfg.capsule_radius);
                        
                        // Compute relative placement for the pivot sphere
                        pinocchio::SE3 T_world_joint = data_.oMi[joint_curr];
                        pinocchio::SE3 T_world_sphere(Eigen::Matrix3d::Identity(), current_chain_tip);
                        pinocchio::SE3 T_final = T_world_joint.actInv(T_world_sphere);
                        
                        pinocchio::GeometryObject geom(curr_link + "_pivot", joint_curr, T_final, shape);
                        geom.meshColor << 0.0, 0.0, 1.0, 0.5; // Blue for pivots
                        geom_model_.addGeometryObject(geom);
                        continue;
                    }

                    // 3. Orient and Position the Capsule in the World
                    Eigen::Vector3d local_axis_vec = Eigen::Vector3d::Zero();
                    local_axis_vec(axis_idx) = 1.0;
                    // Rotate local axis to world frame
                    Eigen::Vector3d world_axis_vec = T_curr.rotation() * local_axis_vec;

                    // Start: Where the previous capsule ended
                    Eigen::Vector3d p_start_world = current_chain_tip;
                    // End: Projected along the dominant axis
                    Eigen::Vector3d p_end_world = p_start_world + (world_axis_vec * length * sign);
                    Eigen::Vector3d center_world = (p_start_world + p_end_world) / 2.0;

                    // 4. Compute Rotation for FCL Capsule (align Z to world_axis_vec)
                    Eigen::Vector3d fcl_z(0, 0, 1);
                    Eigen::Quaterniond quat;
                    quat.setFromTwoVectors(fcl_z, world_axis_vec);

                    // 5. Convert back to Joint Frame (required by Pinocchio)
                    pinocchio::SE3 T_world_joint = data_.oMi[joint_curr];
                    pinocchio::SE3 T_world_capsule(quat.toRotationMatrix(), center_world);
                    pinocchio::SE3 T_final = T_world_joint.actInv(T_world_capsule);

                    auto shape = std::make_shared<hpp::fcl::Capsule>(cfg.capsule_radius, length);
                    pinocchio::GeometryObject geom(curr_link, joint_curr, T_final, shape);
                    
                    geom_model_.addGeometryObject(geom);

                    // Update tip for next iteration
                    current_chain_tip = p_end_world;
                }
            }
            return;
        }

    };

    for(const auto& cfg : robot_parts_) {
        process_chain_generic(cfg);
    }
    
    defineCollisionPairs();
}


void CBFConstructor::defineCollisionPairs() {
    
    geom_model_.addAllCollisionPairs();
    std::vector<pinocchio::CollisionPair> valid_pairs;
    valid_pairs.reserve(geom_model_.collisionPairs.size());
    
    // Lambda function to categorize each geometry into logical groups
    auto getGroup = [](const std::string& name) -> std::string {
        if (name.find("right") != std::string::npos) return "right";
        if (name.find("left") != std::string::npos) return "left";
        if (name.find("head") != std::string::npos) return "head";
        if (name.find("base") != std::string::npos) return "base";
        if (name.find("torso") != std::string::npos) return "torso";
        return "other";
    };

    // Lambda function to extract the arm link index (1, 2, 3...)
    auto getArmLinkIndex = [](const std::string& name) -> int {
        if (name.find("arm_") != std::string::npos) {
            if (name.find("_1") != std::string::npos) return 1;
            if (name.find("_2") != std::string::npos) return 2;
            if (name.find("_3") != std::string::npos) return 3;
        }
        return 0; // Not a numbered link or not relevant
    };

    auto isTorsoFixed = [](const std::string& name) -> bool {
        return (name.find("torso") != std::string::npos) &&
               (name.find("fixed") != std::string::npos || name.find("column") != std::string::npos);
    };

    const auto collisionPairs = geom_model_.collisionPairs;
       
    for(const auto& pair : collisionPairs) {
        const auto& obj1 = geom_model_.geometryObjects[pair.first];
        const auto& obj2 = geom_model_.geometryObjects[pair.second];
        
        pinocchio::JointIndex j1 = obj1.parentJoint;
        pinocchio::JointIndex j2 = obj2.parentJoint;

        // --- FILTER 1: KINEMATIC ADJACENCY ---
        // Ignore self-collisions, Parent-Child collisions
        // This prevents false positive collisions when the arm bends locally.
        if (j1 == j2 || 
            model_.parents[j2] == j1 || model_.parents[j1] == j2) 
        {
            continue;
        }

        // --- FILTER 2: GROUP RULES ---
        std::string group1 = getGroup(obj1.name);
        std::string group2 = getGroup(obj2.name);

        // RULE 2A: The core logic filter.
        // If NEITHER object in the pair is an actively controlled arm ("right", "left") 
        // or the "head", the QP controller cannot do anything to avoid the collision. 
        // This automatically safely discards "base vs torso", "base vs base", etc.
        if (group1 != "right" && group1 != "left" && group1 != "head" && 
            group2 != "right" && group2 != "left" && group2 != "head") 
        {
            continue; 
        }

        // B. Ignore self-collisions of the SAME Group
        if (group1 == group2) {
            continue; 
        }

         //C. Head chain cannot collide with the mobile base
        if ((group1 == "head" && group2 == "base") ||
            (group2 == "head" && group1 == "base")) {
            continue;
        }


        // --- FILTER 3: PHYSICAL IMPOSSIBILITIES ---
        int arm_link_num_1 = getArmLinkIndex(obj1.name);
        int arm_link_num_2 = getArmLinkIndex(obj2.name);         

        // Rule A: Arm links 1 and 2 CANNOT physically collide with the torso
        if (((arm_link_num_1 == 1 || arm_link_num_1 == 2) && group2 == "torso") ||
            ((arm_link_num_2 == 1 || arm_link_num_2 == 2) && group1 == "torso")) {
            continue;
        }

        // Rule B Arm links 1, 2, and 3 CANNOT physically collide with the base
        if (((arm_link_num_1 >= 1 && arm_link_num_1 <= 3) && group2 == "base") ||
            ((arm_link_num_2 >= 1 && arm_link_num_2 <= 3) && group1 == "base")) {
            continue;
        }
         // Rule C: Arm links 1 and 2 CANNOT physically collide
        if ((arm_link_num_1 == 1 || arm_link_num_1 == 2) && 
            (arm_link_num_2 == 1 || arm_link_num_2 == 2)) {
            continue;
        }

       
        // Rule D: Head chain cannot collide with fixed torso link/column
        bool obj1_is_torso_fixed = isTorsoFixed(obj1.name);
        bool obj2_is_torso_fixed = isTorsoFixed(obj2.name);
        if ((group1 == "head" && obj2_is_torso_fixed) ||
            (group2 == "head" && obj1_is_torso_fixed)) {
            continue;
        }

        // If we pass all filter it is a valid collision
        valid_pairs.push_back(pair);
    }
    
    geom_model_.collisionPairs = valid_pairs;
    RCLCPP_INFO(this->get_logger(), "Collision pairs explicitly filtered from %zu to %zu pairs.", 
                collisionPairs.size(), geom_model_.collisionPairs.size());
}



// ============================================================================
// VISUALIZATION HELPERS
// ============================================================================

void CBFConstructor::publishCollisionMarkers(const Eigen::VectorXd& q) {
    if (capsule_pub_->get_subscription_count() == 0) return;

    // 1. Aggiorna la geometria alla configurazione corrente q
    // Nota: È fondamentale farlo qui perché computeSDF sporca geom_data_ con i campioni
    pinocchio::forwardKinematics(model_, data_, q);
    pinocchio::updateGeometryPlacements(model_, data_, geom_model_, geom_data_, q);

    visualization_msgs::msg::MarkerArray markers;
    int id_counter = 0;

    for (size_t i = 0; i < geom_model_.ngeoms; ++i) {
        const auto& geom_obj = geom_model_.geometryObjects[i];
        
        //Common Properties
        visualization_msgs::msg::Marker marker;
        marker.header.frame_id = "base_footprint"; // O "base_footprint" / "odom" a seconda del tuo setup TF
        marker.header.stamp = this->now();
        marker.ns = "cbf_collision_shapes";
        marker.id = id_counter++;
        marker.action = visualization_msgs::msg::Marker::ADD;
        marker.color.r = 0.0; marker.color.g = 0.5; marker.color.b = 1.0; marker.color.a = 0.5;

        // Get Pose from Pinocchio
        const auto& placement = geom_data_.oMg[i];
        const Eigen::Vector3d& pos = placement.translation();
        const Eigen::Matrix3d& rot_mat = placement.rotation();
        const Eigen::Quaterniond rot(rot_mat);

        marker.pose.position.x = pos.x(); marker.pose.position.y = pos.y(); marker.pose.position.z = pos.z();
        marker.pose.orientation.x = rot.x(); marker.pose.orientation.y = rot.y(); marker.pose.orientation.z = rot.z(); marker.pose.orientation.w = rot.w();


        // Controlliamo se è una capsula (dal tuo codice usi hpp::fcl::Capsule)
        if(auto* capsule = dynamic_cast<hpp::fcl::Capsule*>(geom_obj.geometry.get())){
            double radius = capsule -> radius;
            double halflength = capsule -> halfLength;

            marker.type = visualization_msgs::msg::Marker::CYLINDER;
            marker.scale.x = radius * 2.0; // Diameter
            marker.scale.y = radius * 2.0; // Diameter
            marker.scale.z = halflength * 2.0; // Total Length
            markers.markers.push_back(marker);


            //Upper Sphere Construction
            Eigen::Vector3d top_center = pos + rot_mat * Eigen::Vector3d(0, 0, halflength);
            visualization_msgs::msg::Marker m_top = marker; // Copia base
            m_top.id = id_counter++;
            m_top.type = visualization_msgs::msg::Marker::SPHERE;
            m_top.pose.position.x = top_center.x(); m_top.pose.position.y = top_center.y(); m_top.pose.position.z = top_center.z();
            m_top.pose.orientation.x = 0; m_top.pose.orientation.y = 0; m_top.pose.orientation.z = 0; m_top.pose.orientation.w = 1.0;
            m_top.scale.x = radius * 2.0; 
            m_top.scale.y = radius * 2.0; 
            m_top.scale.z = radius * 2.0;
            markers.markers.push_back(m_top);

            //Bottom Sphere Construction
            Eigen::Vector3d bottom_center = pos + rot_mat * Eigen::Vector3d(0, 0, -halflength);
            visualization_msgs::msg::Marker m_bot = m_top;
            m_bot.id = id_counter++;
            m_bot.pose.position.x = bottom_center.x(); m_bot.pose.position.y = bottom_center.y(); m_bot.pose.position.z = bottom_center.z();
            markers.markers.push_back(m_bot);
        } else if (auto* box = dynamic_cast<hpp::fcl::Box*>(geom_obj.geometry.get())) {
            Eigen::Vector3d halfSide = box -> halfSide;
            marker.type = visualization_msgs::msg::Marker::CUBE;
            marker.scale.x = halfSide[0] * 2.0; 
            marker.scale.y = halfSide[1] * 2.0; 
            marker.scale.z = halfSide[2] * 2.0;
            markers.markers.push_back(marker);
        } else if (auto* sphere = dynamic_cast<hpp::fcl::Sphere*>(geom_obj.geometry.get())){
            double radius = sphere -> radius;
            marker.type = visualization_msgs::msg::Marker::SPHERE;
            marker.scale.x = radius * 2.0;
            marker.scale.y = radius * 2.0;
            marker.scale.z = radius * 2.0;
            markers.markers.push_back(marker);
        } else if (auto* cyl = dynamic_cast<hpp::fcl::Cylinder*>(geom_obj.geometry.get())){
            double radius = cyl -> radius;
            double halflength = cyl -> halfLength;
            marker.type = visualization_msgs::msg::Marker::CYLINDER;
            marker.scale.x = radius * 2.0; // Diameter
            marker.scale.y = radius * 2.0; // Diameter
            marker.scale.z = halflength * 2.0; // Total Length
            markers.markers.push_back(marker);

        }    

    }
    
    capsule_pub_->publish(markers);
}

void CBFConstructor::publishDistanceMarker(const Eigen::Vector3d& p1, const Eigen::Vector3d& p2, double distance) {
    
    if (distance_marker_pub_->get_subscription_count() == 0) return;
    visualization_msgs::msg::MarkerArray markers;

    visualization_msgs::msg::Marker marker_line;
    marker_line.header.frame_id = "base_footprint"; // O "base_footprint" / "odom" a seconda del tuo setup TF
    marker_line.header.stamp = this->now();
    marker_line.ns = "min_curr_distance";
    marker_line.id = 0;
    marker_line.type = visualization_msgs::msg::Marker::LINE_LIST;
    marker_line.action = visualization_msgs::msg::Marker::ADD;
    marker_line.scale.x = 0.01;
    marker_line.scale.y = 0.01;
    marker_line.scale.z = 0.01;
    marker_line.pose.orientation.w = 1.0;

    if(distance < 0){
        marker_line.color.r = 1.0; marker_line.color.g = 1.0; marker_line.color.b = 1.0;
    }
    else if(distance < 0.02) { //Critical
        marker_line.color.r = 1.0; marker_line.color.g = 0.0; marker_line.color.b = 0.0;
    } else if (distance < 0.15) { // Warning
        marker_line.color.r = 1.0; marker_line.color.g = 1.0; marker_line.color.b = 0.0;
    } else { // Safe
        marker_line.color.r = 0.0; marker_line.color.g = 1.0; marker_line.color.b = 0.0;
    }
    marker_line.color.a = 1.0;

    // Aggiungi i due punti come linee
    geometry_msgs::msg::Point pt1, pt2;
    pt1.x = p1.x(); pt1.y = p1.y(); pt1.z = p1.z();
    pt2.x = p2.x(); pt2.y = p2.y(); pt2.z = p2.z();

    marker_line.points.push_back(pt1);
    marker_line.points.push_back(pt2);
    markers.markers.push_back(marker_line);


    visualization_msgs::msg::Marker marker_sphere1;
    marker_sphere1.header = marker_line.header;
    marker_sphere1.ns = "min_dist_points";
    marker_sphere1.id = 1;
    marker_sphere1.type = visualization_msgs::msg::Marker::SPHERE;
    marker_sphere1.action = visualization_msgs::msg::Marker::ADD;
    marker_sphere1.pose.position = pt1;
    marker_sphere1.pose.orientation.w = 1.0;
    marker_sphere1.scale.x = 0.04; marker_sphere1.scale.y = 0.04; marker_sphere1.scale.z = 0.04; // Sfera di 4cm
    marker_sphere1.color.r = 0.0; marker_sphere1.color.g = 0.0; marker_sphere1.color.b = 0.0; marker_sphere1.color.r = 1.0;
    markers.markers.push_back(marker_sphere1);

    visualization_msgs::msg::Marker marker_sphere2 = marker_sphere1;
    marker_sphere2.header = marker_line.header;
    marker_sphere2.id = 2;
    marker_sphere2.pose.position = pt2;
    markers.markers.push_back(marker_sphere2);


    distance_marker_pub_->publish(markers);
}


// ============================================================================
// STEP 1: COMPUTE REACHABLE SPACE (FIXED, ONLY ONCE)
// ============================================================================
double CBFConstructor::computeReachableRadius() {
    
    double max_disp_sq = 0.0;
    // Logic: Get Max Velocity Only for Registered Arm Joints
    for (int idx : arms_q_indices_) {
        double v_lim = model_.velocityLimit[idx];
        // Safety cap on velocity limits to avoid huge jumps
        if (v_lim > 100.0) 
            v_lim = 2.0; 
        double disp = v_lim * dt_;
        max_disp_sq += disp * disp; //Max disp = sum of squares of each joint's max displacement
    }
    
    double radius = std::sqrt(max_disp_sq);
    return radius;
   
}


// ============================================================================
// STEP 2: SAMPLING STRATEGY
// ============================================================================

std::vector<Eigen::VectorXd> CBFConstructor::generateSamples(const Eigen::VectorXd& q_k_full) {

    RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 5000, "Generating %d samples in Current Reachable Space", N_);
    int arms_q_indices_dim = static_cast<int> (arms_q_indices_.size());
    Eigen::VectorXd q_k(arms_q_indices_dim); 
        for (int i=0; i<arms_q_indices_dim; i++)
            q_k[i] = q_k_full[arms_q_indices_[i]];

    current_q_arms_ = q_k;
    std::vector<Eigen::VectorXd> samples;
    samples.reserve(N_);

    // 1. Normal Distribution -> For random Direction
    std::normal_distribution<double> normal_dist(0.0, 1.0);
    // 2. Uniform Distribution -> For random Radius (Volume density)
    std::uniform_real_distribution<double> uniform_dist(0.0, 1.0);

    //Uniform sampling in Ball)
    for (int i = 0; i < N_; ++i) {
        Eigen::VectorXd u(getConfigSpaceDim());
        for (int j = 0; j < u.size(); j++) 
            u[j] = normal_dist(gen_);
        u.normalize(); // Random direction
        
        // Scale by random radius (r^(1/n) for uniform volume distribution)
        double r = reachable_radius_ * std::pow(uniform_dist(gen_), 1.0 / u.size()); 
        Eigen::VectorXd q_k_sample = q_k + u * r;
        
        Eigen::VectorXd q_k_full_sample = q_k_full;

        for(int j=0; j<arms_q_indices_dim; j++)
            q_k_full_sample[arms_q_indices_[j]] = q_k_sample[j];
    
        samples.push_back(q_k_full_sample);
    }

    return samples;
}


// ============================================================================
// STEP 3: DISTANCE COMPUTATION h(x)
// ============================================================================
std::vector<double> CBFConstructor::computeSDF(const std::vector<Eigen::VectorXd>& samples) {
    std::vector<double> h_values;
    h_values.reserve(samples.size());

    
    for (size_t i = 0; i < samples.size(); ++i) {

        const auto& q = samples[i];
    
        // 1. Update Kinematics (FK) for this sample
        pinocchio::forwardKinematics(model_, data_, q); 
        
        // 2. Update Geometry Placements (Move meshes to new positions)
        pinocchio::updateGeometryPlacements(model_, data_, geom_model_, geom_data_, q);

        // 3. Compute Distances
        // This checks all defined collision pairs in geom_model_ and computes the distance
        pinocchio::computeDistances(geom_model_, geom_data_);
        
        // 4. Find the Minimum Distance (h(x))
        double min_dist = 1e9;
        int pair_indx_min_ = -1;
        
        // size_t is the type returned by .size(), unsigned integer
        for (size_t k = 0; k < geom_model_.collisionPairs.size(); k++) { 
            const auto& res = geom_data_.distanceResults[k]; //Cointains also coordinates of the pair k two closest points
            
            // Note: FCL GJK returns positive distance if separated.
            // If penetrating, behavior depends on solver config, usually small negative or zero.
            if(res.min_distance < min_dist) {
                min_dist = res.min_distance;
                pair_indx_min_ = k; 
            }
        }

        if(pair_indx_min_ != -1 && i == 0) {
            p1_curr_ = geom_data_.distanceResults[pair_indx_min_].nearest_points[0];
            p2_curr_ = geom_data_.distanceResults[pair_indx_min_].nearest_points[1];

            auto pair = geom_model_.collisionPairs[pair_indx_min_];
            closest_geom1_ = geom_model_.geometryObjects[pair.first].name;
            closest_geom2_ = geom_model_.geometryObjects[pair.second].name;
        }              
        
 

        h_values.push_back(min_dist);
    }

    return h_values;
}



// ============================================================================
// STEP 3: DISTANCE COMPUTATION h(x) parallelized with OpenMP
// ============================================================================

std::vector<double> CBFConstructor::computeSDFparallel(const std::vector<Eigen::VectorXd>& samples) {
    std::vector<double> h_values(samples.size(), 0.0);

    // 1. Calcoliamo prima il campione 0 (lo stato corrente) nel thread principale
    // Questo ci serve per salvare in sicurezza p1_curr_ e p2_curr_ senza race conditions
    pinocchio::forwardKinematics(model_, data_, samples[0]); 
    pinocchio::updateGeometryPlacements(model_, data_, geom_model_, geom_data_, samples[0]);
    pinocchio::computeDistances(geom_model_, geom_data_);
    
    double min_dist_0 = 1e9;
    int pair_indx_min_ = -1;
    for (size_t k = 0; k < geom_model_.collisionPairs.size(); k++) { 
        if(geom_data_.distanceResults[k].min_distance < min_dist_0) {
            min_dist_0 = geom_data_.distanceResults[k].min_distance;
            pair_indx_min_ = k;
        }
    }
    h_values[0] = min_dist_0;
    
    if(pair_indx_min_ != -1) {
        p1_curr_ = geom_data_.distanceResults[pair_indx_min_].nearest_points[0];
        p2_curr_ = geom_data_.distanceResults[pair_indx_min_].nearest_points[1];
        auto pair = geom_model_.collisionPairs[pair_indx_min_];
        closest_geom1_ = geom_model_.geometryObjects[pair.first].name;
        closest_geom2_ = geom_model_.geometryObjects[pair.second].name;
    }

    #pragma omp parallel
    {
        // Allocazione locale per thread (fondamentale per evitare crash!)
        pinocchio::Data local_data(model_);
        pinocchio::GeometryData local_geom_data(geom_model_);

        #pragma omp for schedule(dynamic)
        for (size_t i = 1; i < samples.size(); ++i) { // Partiamo da 1
            pinocchio::forwardKinematics(model_, local_data, samples[i]); 
            pinocchio::updateGeometryPlacements(model_, local_data, geom_model_, local_geom_data, samples[i]);
            pinocchio::computeDistances(geom_model_, local_geom_data);
            
            double min_dist = 1e9;
            for (size_t k = 0; k < geom_model_.collisionPairs.size(); k++) { 
                if(local_geom_data.distanceResults[k].min_distance < min_dist) {
                    min_dist = local_geom_data.distanceResults[k].min_distance;
                }
            }
            h_values[i] = min_dist;
        }
    }

    return h_values;
}


// ============================================================================
// MAIN SOLVE LOOP
// ============================================================================
CBFConstructor::CBFResult CBFConstructor::solveWLS() {

    // ============================================================================
    // 1. TIMING & STATE RETRIEVAL
    // ============================================================================
    static auto last_loop_time = std::chrono::steady_clock::now();
    auto current_loop_time = std::chrono::steady_clock::now();
    double dt_loop = std::chrono::duration<double>(current_loop_time - last_loop_time).count();

    // static rclcpp::Time last_loop_time = this->now();
    // rclcpp::Time current_loop_time = this->now();
    // double dt_loop = (current_loop_time - last_loop_time).seconds();

    last_loop_time = current_loop_time;

    if (dt_loop > 0.0 && freq_cbf_pub_) {
        std_msgs::msg::Float64 freq_msg;
        freq_msg.data = 1.0 / dt_loop;
        freq_cbf_pub_->publish(freq_msg);
    }

    // Copy the current state while we read it for sampling (thread safety)
    Eigen::VectorXd q_local, v_local;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        q_local = current_q_;
        v_local = current_v_;
    }

    //auto start_time = std::chrono::steady_clock::now();
    rclcpp::Time start_time = this->now();

    // ============================================================================
    // 2. SAMPLE GENERATION & ORACLE EVALUATION (SDF)
    // ============================================================================
    std::vector<Eigen::VectorXd> samples = generateSamples(q_local);
    // Always include current state as the first sample for absolute reference
    samples.insert(samples.begin(), q_local); 
    
    // Compute distance h(x) for all samples in parallel
    std::vector<double> h_values = computeSDFparallel(samples);  
    auto h_min_sample = std::min_element(h_values.begin(), h_values.end());
    const double h_curr = h_values[0]; // Exact distance at current state

    // // Expected h_wls calculation based on previous linearization
    // if (!is_first_iter_ && prev_q_.size() == current_q_arms_.size() && prev_gradient_.size() == current_q_arms_.size()) {
    //     Eigen::VectorXd delta_q = current_q_arms_ - prev_q_;
    //     expected_h_ = prev_h_ + prev_gradient_.dot(delta_q);
    // } else {
    //     expected_h_ = h_curr;
    // }

    int min_index = std::distance(h_values.begin(), h_min_sample);

    // Critical state warnings
    if (h_curr < 0) {
        RCLCPP_ERROR(this->get_logger(),
                     "CRITICAL: Current State (idx 0) is critical! h_curr = %.4f. Robot parts [%s] <--> [%s] might be  in deep collision. \n", h_curr, closest_geom1_.c_str(), closest_geom2_.c_str());
    } else if (h_curr <= 0.02 && min_index == 0) {
        RCLCPP_WARN(this->get_logger(), 
            "Warning: Current State (idx 0) is the local minimizer with h_curr = %.4f.", *h_min_sample);
    }
    
    // ============================================================================
    // 3. WLS MATRIX SETUP (A, b, W)
    // ============================================================================
    int n_samples_total = N_ + 1;
    int n_dof = getConfigSpaceDim(); 

    Eigen::MatrixXd A(n_samples_total, n_dof);
    Eigen::VectorXd b(n_samples_total);
    Eigen::VectorXd weights(n_samples_total);
    Eigen::VectorXd dh(n_samples_total);

    // WLS Tuning Parameters
    const double W_MAX = 1e6;       // Max weight for critical samples

    // Populate WLS matrices directly (Optimized: avoiding temporary vector allocations)
    for (int i = 0; i < n_samples_total; ++i) {

        // 1. Delta Q computation
        Eigen::VectorXd dq_full = samples[i] -  q_local; //still contain all DoFs, but only arm DoFs are relevant for optimization
        Eigen::VectorXd dq_arm(n_dof);
        
        for (int j = 0; j < n_dof; j++) {
            dq_arm[j] = dq_full[arms_q_indices_[j]];
        }
        dh(i) = h_values[i] - h_curr; 
        
        double dist = h_values[i];
        if (dist < 0.02) {
            weights[i] = W_MAX; // Critical samples get max weight
        } else if (dist < 0.2) {
            weights[i] = W_MAX * (0.2 - dist) / 0.18; // Linear decay
        } else {
            weights[i] = std::min(W_MAX, 1.0 / (dist * dist)); // Safe samples: inverse square
        }
        
        // 4. Fill A and b for WLS
        double sqrt_w = std::sqrt(weights[i]);
        A.row(i) = dq_arm.transpose() * sqrt_w; // Arm DoFs weighted
        b[i] = dh(i) * sqrt_w; // Weighted delta h
    }
 
    // ============================================================================
    // 4. WLS SOLVER & SVD (Optimized: Computed only ONCE)
    // ============================================================================
    Eigen::BDCSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeThinU | Eigen::ComputeThinV);
    Eigen::VectorXd gradient_h = svd.solve(b);
    const auto& singular_values = svd.singularValues();
    
    if (!gradient_h.allFinite()) {
        RCLCPP_WARN(this->get_logger(), "WLS Gradient contains NaNs! Resetting to zero.");
        gradient_h.setZero();
        solver_converged_ = false;
    } else {
        solver_converged_ = true;
    }

    for (int i = 0; i < gradient_h.size(); ++i) {
        if (std::abs(gradient_h(i)) < 0.001) { 
            gradient_h(i) = 0.0;
        }
    }

    double grad_norm = gradient_h.norm();
    if (grad_norm > 1e-4) {
        gradient_h = (gradient_h / grad_norm) * 1.0; 
    }

    rclcpp::Time end_time = this->now();
    auto elapsed_ms = (end_time - start_time).seconds() * 1000.0;

    // Extract current velocity for arm DoFs
    Eigen::VectorXd v_local_arm(n_dof);
    for (int j = 0; j < n_dof; j++) {
        v_local_arm[j] = v_local[arms_v_indices_[j]]; 
    }

    // ============================================================================
    // 5. RESIDUALS, QUALITY METRICS & VARIANCE ESTIMATION
    // ============================================================================
    double V_max_cartesian = 1.0; // Max linear velocity of Tiago (m/s)
    double R_horizon = h_curr + (V_max_cartesian * dt_); // Topological boundary

    double rss_w = 0.0;
    double tss_w = 0.0;
    double sum_weights = weights.sum();
    double weighted_mean_b = weights.dot(dh) / sum_weights;

    Eigen::VectorXd residuals(n_samples_total);
    double worst_case_violation = 1e9;
    double mu_geom = 0.0;

    std::ofstream debug_file("residui_cbf.csv", std::ios::trunc);
    if (debug_file.is_open()) {
        debug_file << "true_h,res_vero,is_valid\n";
    }

    for (int i = 0; i < n_samples_total; ++i) {
        double sqrt_w = std::sqrt(weights[i]); 
        // True unweighted residual
        residuals(i) = (b(i) - A.row(i).dot(gradient_h)) / sqrt_w; 
        
        tss_w += weights[i] * std::pow(dh(i), 2);
        rss_w += weights[i] * std::pow(residuals(i), 2);
        mu_geom += weights[i] * residuals(i);

        double true_h = h_values[i]; 
        bool is_valid = (true_h <= R_horizon); // Trust region check

        if (debug_file.is_open()) {
            debug_file << true_h << "," << residuals(i) << "," << (is_valid ? 1 : 0) << "\n";
        }
        if (is_valid && residuals(i) < worst_case_violation) {
            worst_case_violation = residuals(i); // Extract Worst-Case Penetration
        }
    }
    if (debug_file.is_open()) debug_file.close();

    mu_geom /= sum_weights; // Average Geometric Bias
    double wrmse = std::sqrt(rss_w / sum_weights);  
    double r_squared_w = (tss_w > 1e-12) ? (1.0 - (rss_w / tss_w)) : 1.0;

    // Control Variance (Trace of Covariance Matrix)
    int dof_residual = std::max(1, n_samples_total - n_dof);
    double sigma_sq_design = rss_w / dof_residual;
    double trace_inverse_info = 0.0;
    for (int i = 0; i < singular_values.size(); ++i) {
        if (singular_values(i) > 1e-8) {
            trace_inverse_info += 1.0 / (singular_values(i) * singular_values(i));
        } else {
            trace_inverse_info += 1e6; // Singularity penalty
        }
    }
    double trace_var_ctrl = sigma_sq_design * trace_inverse_info;

    // Condition Number & Stability
    double min_singular_value = singular_values(singular_values.size() - 1);
    double cond_number = (min_singular_value > 1e-12) 
                        ? (singular_values(0) / min_singular_value) 
                        : std::numeric_limits<double>::infinity();

    static Eigen::VectorXd prev_gradient = Eigen::VectorXd::Zero(n_dof);
    double grad_cos_sim = 0.0;
    if (prev_gradient.norm() > 1e-6 && gradient_h.norm() > 1e-6) {
        grad_cos_sim = gradient_h.dot(prev_gradient) / (gradient_h.norm() * prev_gradient.norm());
    }
    prev_gradient = gradient_h;

    // ESS and Relative ESS
    double effective_sample_size = (sum_weights * sum_weights) / weights.squaredNorm();
    double ess_rel = 0.0;
    for(int i = 0; i < n_samples_total; ++i) {
        ess_rel += weights[i] / W_MAX;
    }


    // ============================================================================
    // 6. CBF FORMULATION & DUAL-BUFFER CALCULATION
    // ============================================================================
    // double alpha = 0.5; // CBF Class K Gain
    // double safety_margin = 0.02; // Static base margin (2 cm)
    
    // A. Stochastic Buffer (B_stoc)
    double Z_score = 2.74; // ~99.7% confidence (one-sided)
    double B_stoc = (Z_score * v_local_arm.norm() / alpha_) * std::sqrt(trace_var_ctrl);
    if (!std::isfinite(B_stoc) || B_stoc > 0.15) B_stoc = 0.15; // Cap at 15cm

    // B. Dynamic Margin (Approach velocity based)
    double h_dot_wls = gradient_h.dot(v_local_arm);
    double approach_velocity = std::max(0.0, -h_dot_wls);
    double k_brake = 0.8; // Lookahead time (seconds)
    double dynamic_margin = safety_margin_ + (k_brake * approach_velocity);

    // --- EXPERIMENTAL CBF MODES ---
    // 1 = Dynamic Margin
    // 2 = CC-CBF (Average Bias)
    // 3 = CC-CBF (Worst-Case Bias - Strict Safety)
    int cbf_formulation_mode = 1; // SET THIS TO TEST DIFFERENT MODES

    double h_virtual = 0.0;
    std::string mode_name = "";

    switch (cbf_formulation_mode) {
        case 1:
        default:
            h_virtual = h_curr - dynamic_margin;
            mode_name = "1_DYNAMIC_MARGIN";
            break;
        case 2:
            h_virtual = h_curr + mu_geom - B_stoc;
            mode_name = "2_CC_CBF_AVERAGE";
            break;
        case 3:
            double B_geom = std::max(0.0, -worst_case_violation);
            h_virtual = h_curr - B_geom - B_stoc;
            mode_name = "3_CC_CBF_WORST_CASE";
            break;
    }

    // Assign final QP bounds: Hb * u <= db
    Hb_result = -gradient_h;
    db_result = Eigen::VectorXd::Constant(1, alpha_ * h_virtual);

    CBFResult result;
    result.Hb = Hb_result;
    result.db = db_result;
    result.solver_converged = solver_converged_;

    // ============================================================================
    // 7. ROS PUBLISHING & LOGGING
    // ============================================================================
    triago_cbf_msgs::msg::CBFParams msg;
    msg.header.stamp = this->now();
    msg.n_dof = n_dof;
    msg.num_constraints = db_result.size();
    msg.hb_msg.resize(Hb_result.size());
    Eigen::VectorXd::Map(msg.hb_msg.data(), msg.hb_msg.size()) = Hb_result;
    msg.db_msg.resize(db_result.size());
    Eigen::Map<Eigen::VectorXd>(msg.db_msg.data(), db_result.size()) = db_result;
    msg.solver_converged = solver_converged_;

    cbf_result_pub_->publish(msg);
    
    std_msgs::msg::Float64 cbf_msg;
    cbf_msg.data = h_curr; 
    cbf_value_pub_->publish(cbf_msg);

    static int vis_counter = 0;
    if (vis_counter++ % 10 == 0) {
        publishCollisionMarkers(q_local);
        publishDistanceMarker(p1_curr_, p2_curr_, h_curr);

        double h_dot_true = 0.0;
        if (!is_first_iter_ && dt_loop > 0.0) {
            h_dot_true = (h_curr - prev_h_) / dt_loop;
        }
        
        if (!is_first_iter_ && prev_q_.size() == current_q_arms_.size() && prev_gradient_.size() == current_q_arms_.size()) {
            Eigen::VectorXd delta_q = current_q_arms_ - prev_q_;
            expected_h_ = prev_h_ + prev_gradient_.dot(delta_q);
        } else {
            expected_h_ = h_curr;
        }

        

        std_msgs::msg::Float64MultiArray wls_msg;
        wls_msg.data = {h_curr, wrmse, r_squared_w, worst_case_violation, 
                        effective_sample_size, ess_rel, cond_number, trace_var_ctrl, expected_h_, h_dot_wls, h_dot_true};
        wls_metrics_pub_->publish(wls_msg);
    }

    // Memory Update for next iteration
    prev_h_ = h_curr;
    prev_q_ = current_q_arms_;
    prev_gradient_ = gradient_h; 
    is_first_iter_ = false;

    // Logging formatting
    std::stringstream ss;
    ss << "[";
    ss << std::fixed << std::setprecision(6) << gradient_h.transpose();
    ss << "...]";
    

    RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000, 
        "\n--- WLS SOLVER & CBF REPORT [%s] ---\n"
        "  Current Dist (h_curr) : %.4f m\n"
        "  Virtual Dist (h_vir)  : %.4f m\n"
        "  Closest Pair          : [%s] <--> [%s]\n"
        // "  Average Bias (mu_geom): %.4f m\n"
        // "  Worst Viol. (B_geom)  : %.4f m\n"
        // "  Stoch. Buffer (B_stoc): %.4f m\n"
        "  Head of Hb (Gradient)  : %s\n"
        "  Gradient Norm         : %.4f\n"
        "  Condition Number      : %.1f\n"
        "  Effective Samples Size    : %.1f / %d\n"
        "  ESS (Relative)            : %.1f \n "
        "  Elapsed Time          : %.2f ms\n"
        "-----------------------------------------",
        mode_name.c_str(), h_curr, h_virtual, closest_geom1_.c_str(),closest_geom2_.c_str(), ss.str().c_str(),
        gradient_h.norm(), cond_number, effective_sample_size, N_,
        ess_rel, elapsed_ms
    );

    return result;
}

CBFConstructor::CBFResult CBFConstructor::solveHyperplane() {
    
    // --- 1. TIMING & STATE RETRIEVAL ---
    static auto last_loop_time = std::chrono::steady_clock::now();
    auto current_loop_time = std::chrono::steady_clock::now();
    double dt_loop = std::chrono::duration<double>(current_loop_time - last_loop_time).count();
    last_loop_time = current_loop_time;

    if (dt_loop > 0.0 && freq_cbf_pub_) {
        std_msgs::msg::Float64 freq_msg;
        freq_msg.data = 1.0 / dt_loop;
        freq_cbf_pub_->publish(freq_msg);
    }

    Eigen::VectorXd q_local, v_local;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        q_local = current_q_;
        v_local = current_v_;
    }

    int n_dof = getConfigSpaceDim();
    Eigen::VectorXd v_arm_local(n_dof);
    for (int j = 0; j < n_dof; j++) {
        v_arm_local[j] = v_local[arms_v_indices_[j]]; 
    }

    rclcpp::Time start_time = this->now();

    auto computePointJacobian = [&](size_t geom_id, const Eigen::Vector3d& p_world) -> Eigen::MatrixXd {
        const auto& geom_obj = geom_model_.geometryObjects[geom_id];
        pinocchio::JointIndex joint_id = geom_obj.parentJoint;
        
        Eigen::MatrixXd J_joint(6, model_.nv); 
        J_joint.setZero();
        pinocchio::getJointJacobian(model_, data_, joint_id, pinocchio::LOCAL_WORLD_ALIGNED, J_joint);

        Eigen::Vector3d p_joint = data_.oMi[joint_id].translation();
        Eigen::Vector3d lever = p_world - p_joint;
        
        Eigen::Matrix3d skew_lever;
        skew_lever << 0, -lever.z(), lever.y(),
                      lever.z(), 0, -lever.x(),
                      -lever.y(), lever.x(), 0;
        
        // J_point_lin = J_lin - skew(lever) * J_ang
        return J_joint.topRows(3) - skew_lever * J_joint.bottomRows(3);
    };


    std::vector<ActivePair> active_pairs;
    double h_curr_min = 1e9; 
    int pair_indx_min_ = -1;
    double detection_horizon = detection_horizon_; 

    // --- 2. UPDATE KINEMATICS & DISTANCES ---
    pinocchio::forwardKinematics(model_, data_, q_local);
    pinocchio::updateFramePlacements(model_, data_);
    pinocchio::computeJointJacobians(model_, data_, q_local);


    {
        std::lock_guard<std::mutex> lock(geom_mutex_); 

        pinocchio::updateGeometryPlacements(model_, data_, geom_model_, geom_data_, q_local);
        pinocchio::computeDistances(geom_model_, geom_data_);

        // Eseguiamo il filtraggio MENTRE il mutex è ancora bloccato,
        // perché stiamo leggendo da geom_data_.distanceResults
        for (size_t k = 0; k < geom_model_.collisionPairs.size(); ++k) {
            const auto& res = geom_data_.distanceResults[k];
            
            if(res.min_distance < h_curr_min){
                h_curr_min = res.min_distance;
                pair_indx_min_ = k;
            } 

            if (res.min_distance < detection_horizon) {
                ActivePair ap;
                ap.id = k;
                ap.dist = res.min_distance;
                ap.p1 = res.nearest_points[0];
                ap.p2 = res.nearest_points[1];
                
                Eigen::Vector3d n = (ap.p2 - ap.p1);
                if(n.norm() > 1e-9) n.normalize();
                else n << 0, 0, 1; 
                ap.normal = n;

                active_pairs.push_back(ap);
            }
        }

        if(pair_indx_min_ != -1) {
            p1_curr_ = geom_data_.distanceResults[pair_indx_min_].nearest_points[0];
            p2_curr_ = geom_data_.distanceResults[pair_indx_min_].nearest_points[1];
            auto pair = geom_model_.collisionPairs[pair_indx_min_];
            closest_geom1_ = geom_model_.geometryObjects[pair.first].name;
            closest_geom2_ = geom_model_.geometryObjects[pair.second].name;
        }

    }

    if (h_curr_min < safety_margin_) {
        RCLCPP_ERROR_THROTTLE(this->get_logger(), *this->get_clock(), 1000,  "CRITICAL: Robot is in deep collision! h_curr = %.4f. Robot parts [%s] <--> [%s] might be  in deep collision. \n", 
            h_curr_min, closest_geom1_.c_str(), closest_geom2_.c_str());
    }

    std::sort(active_pairs.begin(), active_pairs.end(), [](const ActivePair& a, const ActivePair& b) {
        return a.dist < b.dist; 
    });

    int num_constraints = 0;
    CBFResult result;

    // --- 4. BUILD MATRICES FOR QP SOLVER ---
    std::vector<Eigen::VectorXd> valid_H;
    std::vector<double> valid_d;
    

    for (size_t i = 0; i < active_pairs.size(); ++i) {
        const auto& pair = active_pairs[i];

        Eigen::MatrixXd J1 = computePointJacobian(geom_model_.collisionPairs[pair.id].first, pair.p1);
        Eigen::MatrixXd J2 = computePointJacobian(geom_model_.collisionPairs[pair.id].second, pair.p2);
        
        Eigen::VectorXd grad_d_full = (J2 - J1).transpose() * pair.normal; 

        Eigen::VectorXd H_cbf(n_dof);
        H_cbf.setZero();
        for (int j = 0; j < n_dof; ++j) {
            int v_idx = arms_v_indices_[j];
            if(v_idx < grad_d_full.size()) {
                H_cbf(j) = grad_d_full(v_idx);
            }
        }

        // FILTRO CRITICO: Se le braccia controllate non possono muovere 
        // questi punti (gradiente nullo), ignoriamo il vincolo per evitare crash.
        if (H_cbf.norm() < 1e-4) {
            continue; 
        }

        // =========================================================
        // NUOVO: CALCOLO DEL MARGINE DINAMICO (Predictive Margin)
        // =========================================================
        // 1. Quanto velocemente stiamo andando contro questo specifico ostacolo?
        double h_dot_i = H_cbf.dot(v_arm_local); 
        
        // 2. Se h_dot_i è negativo, stiamo convergendo verso l'ostacolo.
        double approach_velocity = std::max(0.0, -h_dot_i); 
        
        // 3. Orizzonte predittivo (Lookahead time in secondi). 
        // 0.2 significa "Vedi dove sarà il robot tra 200 millisecondi".
        double k_brake = k_brake_; //tunable ROS param (was hardcoded 0.5)
        
        // 4. Margine totale = Margine Base (1.5cm) + Spazio di Frenata
        double dynamic_margin_i = safety_margin_ + (k_brake * approach_velocity);
        // =========================================================

        valid_H.push_back(H_cbf);
        // Usiamo il dynamic_margin_i invece del safety_margin_ fisso
        valid_d.push_back(alpha_ * (pair.dist - dynamic_margin_i));
    }

    num_constraints = valid_H.size();

    // Se non ci sono ostacoli validi, passiamo un vincolo fittizio per OSQP
    if (num_constraints == 0) {
        Hb_result = Eigen::MatrixXd::Zero(1, n_dof);
        db_result = Eigen::VectorXd::Constant(1, 10.0);
        num_constraints = 1; 
    } else {
        Hb_result = Eigen::MatrixXd::Zero(num_constraints, n_dof);
        db_result = Eigen::VectorXd::Zero(num_constraints);
        for (int i = 0; i < num_constraints; ++i) {
            Hb_result.row(i) = -valid_H[i].transpose();
            db_result(i) = valid_d[i];
        }
    }
        
    result.Hb = Hb_result;
    result.db = db_result;

    double db_min = db_result.minCoeff();

    result.solver_converged = true;
        

    rclcpp::Time end_time = this->now();
    auto elapsed_ms = (end_time - start_time).seconds() * 1000.0;

    // --- 5. PUBLISH & LOG ---
    triago_cbf_msgs::msg::CBFParams msg;
    msg.header.stamp = this->now();
    msg.n_dof = n_dof;
    msg.num_constraints = num_constraints;
    // Serializzazione Matrice -> Vettore (Row-Major) per il messaggio ROS
    // 1. Creiamo una copia temporanea forzando il formato Row-Major
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> Hb_row_major = Hb_result;

    // 2. Ora serializziamo la matrice Row-Major nel vettore del messaggio ROS
    msg.hb_msg.resize(Hb_row_major.size());
    Eigen::Map<Eigen::VectorXd>(msg.hb_msg.data(), Hb_row_major.size()) = 
        Eigen::Map<const Eigen::VectorXd>(Hb_row_major.data(), Hb_row_major.size());

    msg.db_msg.resize(db_result.size());
    Eigen::Map<Eigen::VectorXd>(msg.db_msg.data(), db_result.size()) = db_result;
    msg.solver_converged = true;

    cbf_result_pub_->publish(msg);
    
    std_msgs::msg::Float64 cbf_msg;
    cbf_msg.data = h_curr_min; 
    cbf_value_pub_->publish(cbf_msg);

    static int vis_counter = 0;
    if (vis_counter++ % 10 == 0) {
        publishCollisionMarkers(q_local);
        publishDistanceMarker(p1_curr_, p2_curr_, h_curr_min);
    }

    // RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000, 
    //     "\n--- HYPERPLANE SOLVER REPORT ---\n"
    //     "  Active Constraints : %zu\n"
    //     "  Current Distance : %.4f m\n"
    //     "  Closest Pair     : [%s] <--> [%s]\n"
    //     "  Elapsed Time     : %.4f ms\n"
    //     "  Maximum Demand (d_val) : %.4f \n"
    //     "-------------------------",
    //     active_pairs.size(), h_curr_min, closest_geom1_.c_str(), closest_geom2_.c_str(), elapsed_ms, db_min);

    return result;
}

CBFConstructor::CBFResult CBFConstructor::solve() {


    static auto last_loop_time = std::chrono::steady_clock::now();
    auto current_loop_time = std::chrono::steady_clock::now();
    double dt_loop = std::chrono::duration<double>(current_loop_time - last_loop_time).count();

    // static rclcpp::Time last_loop_time = this->now();
    // rclcpp::Time current_loop_time = this->now();
    // double dt_loop = (current_loop_time - last_loop_time).seconds();

    last_loop_time = current_loop_time;

    if (dt_loop > 0.0)
    {
        std_msgs::msg::Float64 freq_msg;
        freq_msg.data = 1.0 / dt_loop;
        if (freq_cbf_pub_)
            freq_cbf_pub_->publish(freq_msg);
    }
    // Copy the current state while we read it for sampling
    Eigen::VectorXd q_local_;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        q_local_ = current_q_;
    }

    // Start Clock for Timing
    //auto start_time = std::chrono::steady_clock::now();
    rclcpp::Time start_time = this->now();

    // 1. Update Pinocchio (Cinematica + Jacobiani + Distanze)
    pinocchio::forwardKinematics(model_, data_, current_q_);
    pinocchio::updateFramePlacements(model_, data_);
    pinocchio::computeJointJacobians(model_, data_, current_q_); 
    pinocchio::updateGeometryPlacements(model_, data_, geom_model_, geom_data_, current_q_);
    pinocchio::computeDistances(geom_model_, geom_data_);


    auto computePointJacobian = [&](size_t geom_id, const Eigen::Vector3d& p_world) -> Eigen::MatrixXd {
        const auto& geom_obj = geom_model_.geometryObjects[geom_id];
        pinocchio::JointIndex joint_id = geom_obj.parentJoint;
        
        // Jacobiano del GIUNTO in frame WORLD (6 x nv)
        Eigen::MatrixXd J_joint(6, model_.nv); 
        J_joint.setZero();
        pinocchio::getJointJacobian(model_, data_, joint_id, pinocchio::LOCAL_WORLD_ALIGNED, J_joint);

        // Trasporto dello Jacobiano dal giunto al punto di collisione
        Eigen::Vector3d p_joint = data_.oMi[joint_id].translation();
        Eigen::Vector3d lever = p_world - p_joint;
        
        Eigen::Matrix3d skew_lever;
        skew_lever << 0, -lever.z(), lever.y(),
                      lever.z(), 0, -lever.x(),
                      -lever.y(), lever.x(), 0;
        
        // J_point_lin = J_lin - skew(lever) * J_ang
        Eigen::MatrixXd J_point_lin = J_joint.topRows(3) - skew_lever * J_joint.bottomRows(3);
        
        return J_point_lin;
    };

    // 2. Raccogli TUTTE le distanze rilevanti (Filtro di prossimità)
    // Non guardiamo solo la minima, ma tutte quelle sotto una soglia (es. 50cm)
    double detection_horizon = 0.50; 
    
    struct ActivePair {
        size_t id;
        double dist;
        Eigen::Vector3d p1, p2, normal;
    };

    std::vector<ActivePair> active_pairs;
    int pair_indx_min_ = -1; // Per riferimento al minimo assoluto
    double h_curr = 1e9; // Per il Log-Sum-Exp trick

    for (size_t k = 0; k < geom_model_.collisionPairs.size(); ++k) {
        const auto& res = geom_data_.distanceResults[k];
        
        // Salviamo la minima assoluta solo per riferimento/trick
        if(res.min_distance < h_curr){
            h_curr = res.min_distance;
            pair_indx_min_ = k;
        } 

        // Consideriamo solo coppie "vicine" per efficienza e stabilità
        if (res.min_distance < detection_horizon) {
            ActivePair ap;
            ap.id = k;
            ap.dist = res.min_distance;
            ap.p1 = res.nearest_points[0];
            ap.p2 = res.nearest_points[1];
            
            // Normale da p1 a p2
            Eigen::Vector3d n = (ap.p2 - ap.p1);
            if(n.norm() > 1e-9) n.normalize();
            else n << 0,0,1; // Caso degenere
            ap.normal = n;

            active_pairs.push_back(ap);
        }
    }


    auto pair = geom_model_.collisionPairs[pair_indx_min_];
    closest_geom1_ = geom_model_.geometryObjects[pair.first].name;
    closest_geom2_ = geom_model_.geometryObjects[pair.second].name;

        // Se h è anche negativo o molto piccolo, è una situazione critica
    if (h_curr < 0) { // Soglia di avviso (2cm o collisione)
        RCLCPP_ERROR_THROTTLE(this->get_logger(), *this->get_clock(), 1000, 
            "CRITICAL: Current State (idx 0) is critical! h_curr = %.4f. Robot might be already trapped or in deep collision.", h_curr); //what to do in this case? maybe return immediately with a warning flag and skip optimization?
    } else if (h_curr<= 0.02){
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000, 
            "Warning: Current State (idx 0) is the local minimizer with h_curr = %.4f.", 
            h_curr);
    }

    // Se non c'è nulla nelle vicinanze, vincolo rilassato
    if (active_pairs.empty()) {
        CBFResult res; res.solver_converged = true;
        res.Hb = Eigen::MatrixXd::Zero(1, getConfigSpaceDim());
        res.db = Eigen::VectorXd::Constant(1, 10.0);
        return res; // Valore alto sicuro
    } else {
        p1_curr_ = geom_data_.distanceResults[pair_indx_min_].nearest_points[0];
        p2_curr_ = geom_data_.distanceResults[pair_indx_min_].nearest_points[1];
    }

    // 3. Calcolo KS Function (Soft-Min) e Gradiente Aggregato
    double rho = 40.0; // Tuning: Più alto = più simile al min reale (più 'sharp')
    
    double sum_exp = 0.0;
    Eigen::VectorXd grad_h_accum(model_.nv); 
    grad_h_accum.setZero();

    // Passaggio A: Calcoliamo il denominatore (Sum Exp) e i termini per il gradiente
    // Usiamo il 'trick': sum(exp(-rho * (d_i - d_min))) per stabilità
    for (const auto& pair : active_pairs) {
        // Peso esponenziale non normalizzato
        double weight_unnorm = std::exp(-rho * (pair.dist - h_curr));
        sum_exp += weight_unnorm;
    }

    // Passaggio B: Calcolo Gradiente Pesato
    for (const auto& pair : active_pairs) {
        // Peso normalizzato w_i
        double weight_unnorm = std::exp(-rho * (pair.dist - h_curr));
        double w_i = weight_unnorm / sum_exp; // w_i ora somma a 1 su tutte le coppie

        // Calcolo Jacobiano Analitico per QUESTA coppia (J_dist = n^T * (J2 - J1))
        // (Riutilizziamo la lambda computePointJacobian definita nella risposta precedente)
        Eigen::MatrixXd J1 = computePointJacobian(geom_model_.collisionPairs[pair.id].first, pair.p1);
        Eigen::MatrixXd J2 = computePointJacobian(geom_model_.collisionPairs[pair.id].second, pair.p2);
        
        // Gradiente della distanza i-esima
        Eigen::VectorXd grad_d_i = (J2 - J1).transpose() * pair.normal;// (1 x nv)

        // Accumulo nella media pesata
        grad_h_accum += w_i * grad_d_i;
    }

    // Passaggio C: Valore della funzione h_KS
    // h_ks = -1/rho * ln( sum(exp(-rho * d_i)) )
    // col trick: h_ks = d_min - 1/rho * ln( sum(exp(-rho*(d_i - d_min))) )
    double h_ks = h_curr - (1.0 / rho) * std::log(sum_exp);

    // 4. Mapping sui DoF Controllati (QP)
    // (Stesso codice di mapping della risposta precedente per estrarre H_cbf da grad_h_accum)
    int n_dof = getConfigSpaceDim();
    Eigen::VectorXd H_cbf(n_dof);
    H_cbf.setZero();
    
    // ... [Inserire qui il loop di mapping V_idx -> QP_idx come prima] ...
    // Esempio rapido (se indici allineati):
    for (int i = 0; i < n_dof; ++i) {
        int v_idx = arms_v_indices_[i];
        if(v_idx < grad_h_accum.size()) {
            H_cbf(i) = grad_h_accum(v_idx);
        }
    }

    // 5. Costruzione Vincolo QP Finale
    // double alpha = 0.5;
    // double safety_margin = 0.02;

    // Vincolo: H_cbf * u >= -alpha * (h_ks - margin)
    Hb_result = -H_cbf; // Invertiamo per formato <=
    db_result = Eigen::VectorXd::Constant(1, alpha_ * (h_ks - safety_margin_));

    // Start Clock for Timing
    // auto end_time = std::chrono::steady_clock::now();
    // double elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time).count();

    rclcpp::Time end_time = this->now();
    auto elapsed_ms = (end_time - start_time).seconds() * 1000.0;

    CBFResult result;
    result.Hb = Hb_result;
    result.db = db_result;
    result.solver_converged = solver_converged_;

    // Construction and Publishing of CBF Result Message
    triago_cbf_msgs::msg::CBFParams msg;
    msg.header.stamp = this->now();
    msg.n_dof = n_dof;
    msg.hb_msg.resize(Hb_result.size());
    Eigen::VectorXd::Map(msg.hb_msg.data(), msg.hb_msg.size()) = Hb_result;
    msg.db_msg.resize(db_result.size());
    Eigen::Map<Eigen::VectorXd>(msg.db_msg.data(), db_result.size()) = db_result;
    msg.solver_converged = solver_converged_;

    cbf_result_pub_->publish(msg);
    
    std_msgs::msg::Float64 cbf_msg;
    cbf_msg.data = h_ks; 
    cbf_value_pub_->publish(cbf_msg);

    static int vis_counter = 0;
    if (vis_counter++ % 10 == 0) {
        publishCollisionMarkers(q_local_);
        publishDistanceMarker(p1_curr_, p2_curr_, h_curr);
    }

    double grad_norm = grad_h_accum.norm();
        // Creiamo una stringa con i primi 3 valori di Hb per vedere la direzione
        std::stringstream ss;
        ss << "[";
        for(int k=0; k<Hb_result.size(); k++) ss << Hb_result(k) << " ";
        ss << "...]";

        RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000, 
            "\n--- SOFT-MIN SOLVER REPORT ---\n"
            "  Current Distance : %.4f m\n"
            "  Closest Pair     : [%s] <--> [%s]\n"
            "  Gradient Norm    : %.4f\n"
            "  Result db        : %.4f\n"
            "  Result Hb        : %s\n"
            "  Elapsed Time     : %.4f ms\n"
            "-------------------------",
            h_curr, closest_geom1_.c_str(),closest_geom2_.c_str(), grad_norm, db_result(0), ss.str().c_str(), elapsed_ms);


    return result;
}

// ============================================================================
// GRASP-STATE COLLISION MANAGEMENT
// ============================================================================

void CBFConstructor::graspStateCallback(const triago_cbf_msgs::msg::GraspStateUpdate::SharedPtr msg) {
    const std::string& arm = msg->arm;
    const std::string& object_id = msg->object_id;
    uint8_t phase = msg->grasp_phase;

    if (arm != "left" && arm != "right") {
        RCLCPP_ERROR(this->get_logger(), "[GraspState] Invalid arm: '%s'", arm.c_str());
        return;
    }

    // The grasp module republishes ATTACHED for a held object every control
    // tick (~100 Hz) so the CBF can track the object's pose as the arm moves.
    // Those are POSE-ONLY updates: the collision-pair configuration for that
    // (arm, object, phase) has not changed. Detect this "repeat" so we can
    // refresh the pose without re-running the expensive collision-pair
    // reconfiguration (which rebuilds GeometryData) or spamming the log.
    bool is_repeat_update = false;
    {
        auto it = arm_grasp_states_.find(arm);
        is_repeat_update = (it != arm_grasp_states_.end()
                            && it->second.phase == phase
                            && it->second.object_id == object_id);
    }

    if (!is_repeat_update) {
        RCLCPP_INFO(this->get_logger(), "[GraspState] arm=%s, object=%s, phase=%d",
                    arm.c_str(), object_id.c_str(), phase);
    }

    // Update pose & register object if needed
    Eigen::Vector3d position(msg->object_position[0], msg->object_position[1], msg->object_position[2]);
    Eigen::Quaterniond orientation(msg->object_orientation[3], msg->object_orientation[0],
                                    msg->object_orientation[1], msg->object_orientation[2]);

    // If object not yet registered in world_objects_, check if obstacleCallback
    // already added it to geom_model_ (both use the same name: the gazebo_model name).
    if (world_objects_.find(object_id) == world_objects_.end()) {
        if (geom_model_.existGeometryName(object_id)) {
            // Already in geom_model_ from obstacleCallback — link it to world_objects_.
            pinocchio::GeomIndex geom_id = geom_model_.getGeometryId(object_id);
            WorldObjectInfo info;
            info.geom_index = geom_id;
            info.object_id = object_id;
            info.shape_type = msg->shape_type;
            info.dimensions[0] = msg->shape_dimensions[0];
            info.dimensions[1] = msg->shape_dimensions[1];
            info.dimensions[2] = msg->shape_dimensions[2];
            world_objects_[object_id] = info;
            RCLCPP_INFO(this->get_logger(),
                "[GraspState] Linked object '%s' to existing geometry (geom_id=%zu)",
                object_id.c_str(), (size_t)geom_id);
        } else {
            // Not in geom_model_ at all — register it fresh.
            addWorldObject(object_id, msg->shape_type, msg->shape_dimensions.data(), position, orientation);
        }
    } else {
        // Update pose of existing object
        updateWorldObjectPose(object_id, position, orientation);
    }

    // Pose-only republish: the object pose has just been refreshed above and
    // the collision-pair configuration is unchanged, so there is nothing more
    // to do. Returning here avoids rebuilding GeometryData at the publish rate
    // and keeps the log readable.
    if (is_repeat_update) {
        return;
    }

    // --- Handover detection. ------------------------------------------------
    // A handover is in progress when THIS arm is APPROACHING an object that
    // the OTHER arm currently reports as ATTACHED (or its later, more
    // detailed HOLDING state -- the object is still rigidly held either way;
    // HOLDING only adds the "LIFT has completed" coordination signal on top
    // of ATTACHED, it does not change collision-pair ownership). Detected
    // purely from the existing per-arm state map -- no new message fields
    // required.
    const std::string other_arm = (arm == "left") ? "right" : "left";
    bool other_arm_holds_object = false;
    {
        auto other_it = arm_grasp_states_.find(other_arm);
        other_arm_holds_object = (other_it != arm_grasp_states_.end()
            && (other_it->second.phase == triago_cbf_msgs::msg::GraspStateUpdate::ATTACHED
                || other_it->second.phase == triago_cbf_msgs::msg::GraspStateUpdate::HOLDING)
            && other_it->second.object_id == object_id);
    }

    // State machine per arm
    arm_grasp_states_[arm].phase = phase;
    arm_grasp_states_[arm].object_id = object_id;

    switch (phase) {
        case triago_cbf_msgs::msg::GraspStateUpdate::APPROACHING:
            // Relax collision between the approaching arm's gripper and the target object
            // so the QP can bring the end-effector to the object without the CBF blocking it.
            relaxGripperObjectPairs(arm, object_id);

            if (other_arm_holds_object) {
                // Handover: the object is still held by `other_arm` while `arm`
                // (the receiver) approaches it. The two end-effectors will end
                // up touching at the object -- relax the end-effector<->
                // end-effector collision pairs (gripper + wrist of both arms)
                // for the duration of the transfer so the CBF does not treat
                // the approach as an imminent self-collision.
                RCLCPP_INFO(this->get_logger(),
                    "[GraspState] Handover detected: %s approaching '%s' held by %s. "
                    "Relaxing end-effector collision pairs.",
                    arm.c_str(), object_id.c_str(), other_arm.c_str());
                relaxHandoverContactPairs(other_arm, arm, object_id);
            }
            break;

        case triago_cbf_msgs::msg::GraspStateUpdate::ATTACHED:
            // Object is now attached to the arm. Configure collision pairs:
            // - No self-collision between object and grasping arm
            // - Object must avoid collisions with the OTHER arm and other world obstacles
            //
            // NOTE: during a handover the object is briefly reported ATTACHED
            // to `arm` (the receiver) while `other_arm` (the giver) has not
            // yet published RELEASED. configureAttachedObjectPairs only ever
            // removes arm<->object pairs for the arm named in the call, so it
            // does not disturb the giver's still-active (relaxed) pairs.
            configureAttachedObjectPairs(arm, object_id);
            break;

        case triago_cbf_msgs::msg::GraspStateUpdate::HOLDING:
            // Coordination-only signal (LIFT has completed and the grasp
            // transaction is in its stable held state): the collision-pair
            // configuration established at ATTACHED is still correct and
            // must NOT be touched here. This case exists only so HOLDING does
            // not fall through to `default` below, which would incorrectly
            // wipe arm_grasp_states_[arm] and make the CBF forget the arm is
            // still holding the object. Consumers outside the CBF (e.g.
            // triago_teleop_arms/handover_task_coordinator.py) use HOLDING to
            // gate the second arm's handover-approach skill; the CBF itself
            // has no work to do for this phase.
            break;

        case triago_cbf_msgs::msg::GraspStateUpdate::RELEASED:
            // Object released by `arm`: restore the collision pairs that were
            // relaxed/removed for THIS arm's interaction with the object. If
            // this release is the tail end of a handover (the other arm now
            // holds the object), also restore the end-effector<->end-effector
            // pairs that were relaxed for the transfer -- the giver has
            // retreated clear by the time this is published (see
            // grasp_module_manager.py).
            restoreObjectCollisionPairs(arm, object_id);
            restoreHandoverContactPairs(object_id);
            arm_grasp_states_[arm].phase = 0;
            arm_grasp_states_[arm].object_id = "";
            break;

        case triago_cbf_msgs::msg::GraspStateUpdate::IDLE:
        default:
            // No action needed
            arm_grasp_states_[arm].phase = 0;
            arm_grasp_states_[arm].object_id = "";
            break;
    }
}

size_t CBFConstructor::addWorldObject(const std::string& object_id,
                                       uint8_t shape_type,
                                       const double dimensions[3],
                                       const Eigen::Vector3d& position,
                                       const Eigen::Quaterniond& orientation) {
    std::lock_guard<std::mutex> lock(geom_mutex_);

    // Create the FCL collision geometry based on shape type
    hpp::fcl::CollisionGeometryPtr_t fcl_shape;
    switch (shape_type) {
        case 0: // CYLINDER: dimensions = [radius, half_length, 0]
            fcl_shape.reset(new hpp::fcl::Cylinder(dimensions[0], dimensions[1] * 2.0));
            break;
        case 1: // BOX: dimensions = [half_x, half_y, half_z]
            fcl_shape.reset(new hpp::fcl::Box(dimensions[0] * 2.0, dimensions[1] * 2.0, dimensions[2] * 2.0));
            break;
        case 2: // SPHERE: dimensions = [radius, 0, 0]
            fcl_shape.reset(new hpp::fcl::Sphere(dimensions[0]));
            break;
        default:
            RCLCPP_ERROR(this->get_logger(), "[GraspState] Unknown shape_type=%d for '%s'", shape_type, object_id.c_str());
            return 0;
    }

    // Place the object in the world (attached to universe frame, joint 0)
    pinocchio::SE3 placement(orientation.toRotationMatrix(), position);
    pinocchio::GeometryObject geom_obj(object_id, 0, placement, fcl_shape);
    geom_obj.meshColor << 0.8, 0.8, 0.0, 0.4; // Yellow semi-transparent for world obstacles

    size_t new_geom_id = geom_model_.addGeometryObject(geom_obj);

    // Add collision pairs: this object vs ALL robot moving parts
    for (size_t i = 0; i < geom_model_.geometryObjects.size(); ++i) {
        if (i == new_geom_id) continue;
        const auto& go = geom_model_.geometryObjects[i];
        // Only pair with moving robot parts (parentJoint > 0)
        if (go.parentJoint > 0) {
            geom_model_.addCollisionPair(pinocchio::CollisionPair(i, new_geom_id));
        }
    }

    // Also pair with other world objects (so attached objects avoid other obstacles)
    for (const auto& [other_id, other_info] : world_objects_) {
        if (other_id == object_id) continue;
        geom_model_.addCollisionPair(pinocchio::CollisionPair(other_info.geom_index, new_geom_id));
    }

    // Reinitialize geom_data_ since we added new geometry
    geom_data_ = pinocchio::GeometryData(geom_model_);

    // Store in tracking map
    WorldObjectInfo info;
    info.geom_index = new_geom_id;
    info.object_id = object_id;
    info.shape_type = shape_type;
    info.dimensions[0] = dimensions[0];
    info.dimensions[1] = dimensions[1];
    info.dimensions[2] = dimensions[2];
    world_objects_[object_id] = info;

    // Update baseline to include new object's default pairs
    baseline_collision_pairs_ = geom_model_.collisionPairs;

    RCLCPP_INFO(this->get_logger(), "[GraspState] Registered world object '%s' (geom_id=%zu, shape=%d)",
                object_id.c_str(), new_geom_id, shape_type);

    return new_geom_id;
}

void CBFConstructor::updateWorldObjectPose(const std::string& object_id,
                                            const Eigen::Vector3d& position,
                                            const Eigen::Quaterniond& orientation) {
    std::lock_guard<std::mutex> lock(geom_mutex_);

    auto it = world_objects_.find(object_id);
    if (it == world_objects_.end()) {
        RCLCPP_WARN(this->get_logger(), "[GraspState] Cannot update pose: '%s' not registered.", object_id.c_str());
        return;
    }

    size_t geom_id = it->second.geom_index;
    geom_model_.geometryObjects[geom_id].placement.translation() = position;
    geom_model_.geometryObjects[geom_id].placement.rotation() = orientation.toRotationMatrix();
}

std::vector<size_t> CBFConstructor::getGripperGeomIndices(const std::string& arm) const {
    std::vector<size_t> indices;
    std::string gripper_prefix = (arm == "left") ? "left_gripper" : "right_gripper";
    std::string gripper_alt = (arm == "left") ? "gripper_left" : "gripper_right";

    for (size_t i = 0; i < geom_model_.geometryObjects.size(); ++i) {
        const auto& name = geom_model_.geometryObjects[i].name;
        if (name.find(gripper_prefix) != std::string::npos ||
            name.find(gripper_alt) != std::string::npos) {
            indices.push_back(i);
        }
    }
    return indices;
}

std::vector<size_t> CBFConstructor::getArmGeomIndices(const std::string& arm) const {
    std::vector<size_t> indices;
    // Match all geometries belonging to this arm (arm links + wrist + gripper)
    std::string arm_prefix = (arm == "left") ? "left" : "right";

    for (size_t i = 0; i < geom_model_.geometryObjects.size(); ++i) {
        const auto& name = geom_model_.geometryObjects[i].name;
        if (name.find(arm_prefix) != std::string::npos) {
            indices.push_back(i);
        }
    }
    return indices;
}

void CBFConstructor::relaxGripperObjectPairs(const std::string& arm, const std::string& object_id) {
    std::lock_guard<std::mutex> lock(geom_mutex_);

    auto obj_it = world_objects_.find(object_id);
    if (obj_it == world_objects_.end()) {
        RCLCPP_WARN(this->get_logger(), "[GraspState] Cannot relax pairs: object '%s' not found.", object_id.c_str());
        return;
    }

    size_t obj_geom_id = obj_it->second.geom_index;
    std::vector<size_t> gripper_indices = getGripperGeomIndices(arm);

    // Remove collision pairs between the gripper and the target object
    std::vector<pinocchio::CollisionPair> pairs_to_remove;
    std::vector<pinocchio::CollisionPair> remaining_pairs;
    remaining_pairs.reserve(geom_model_.collisionPairs.size());

    for (const auto& pair : geom_model_.collisionPairs) {
        bool involves_object = (pair.first == obj_geom_id || pair.second == obj_geom_id);
        bool involves_gripper = false;
        for (size_t gi : gripper_indices) {
            if (pair.first == gi || pair.second == gi) {
                involves_gripper = true;
                break;
            }
        }

        if (involves_object && involves_gripper) {
            pairs_to_remove.push_back(pair);
        } else {
            remaining_pairs.push_back(pair);
        }
    }

    if (!pairs_to_remove.empty()) {
        // Store removed pairs for potential restoration, keyed per-arm so a
        // handover (where BOTH arms interact with the same object_id in
        // overlapping phases) tracks each arm's removed pairs independently.
        removed_pairs_[objectArmKey(object_id, arm)] = pairs_to_remove;
        geom_model_.collisionPairs = remaining_pairs;
        geom_data_ = pinocchio::GeometryData(geom_model_);

        RCLCPP_INFO(this->get_logger(),
            "[GraspState] APPROACHING: Relaxed %zu collision pairs between %s gripper and '%s'.",
            pairs_to_remove.size(), arm.c_str(), object_id.c_str());
    } else {
        // No gripper<->object pair was found to relax. This is almost always a
        // symptom of a problem (object not paired with the gripper geometry, a
        // stale geometry index, or a prior release that failed to restore the
        // pair), so surface it instead of silently succeeding.
        RCLCPP_WARN(this->get_logger(),
            "[GraspState] APPROACHING: No gripper<->object collision pairs found to relax "
            "for %s gripper and '%s' (obj_geom_id=%zu, %zu gripper geoms). The gripper<->object "
            "collision was likely never active -- check object registration/restoration.",
            arm.c_str(), object_id.c_str(), obj_geom_id, gripper_indices.size());
    }
}

void CBFConstructor::configureAttachedObjectPairs(const std::string& arm, const std::string& object_id) {
    std::lock_guard<std::mutex> lock(geom_mutex_);

    auto obj_it = world_objects_.find(object_id);
    if (obj_it == world_objects_.end()) {
        RCLCPP_WARN(this->get_logger(), "[GraspState] Cannot configure attached: object '%s' not found.", object_id.c_str());
        return;
    }

    size_t obj_geom_id = obj_it->second.geom_index;

    // Get all geometry indices for the grasping arm (arm + wrist + gripper)
    std::vector<size_t> grasping_arm_indices = getArmGeomIndices(arm);

    // Remove ALL collision pairs between the grasped object and the grasping arm.
    // The object is now rigidly attached, so self-collision is impossible and
    // would only generate phantom constraints.
    std::vector<pinocchio::CollisionPair> remaining_pairs;
    std::vector<pinocchio::CollisionPair> pairs_removed_for_attach;
    remaining_pairs.reserve(geom_model_.collisionPairs.size());

    for (const auto& pair : geom_model_.collisionPairs) {
        bool involves_object = (pair.first == obj_geom_id || pair.second == obj_geom_id);
        bool involves_grasping_arm = false;
        if (involves_object) {
            size_t other = (pair.first == obj_geom_id) ? pair.second : pair.first;
            for (size_t ai : grasping_arm_indices) {
                if (other == ai) {
                    involves_grasping_arm = true;
                    break;
                }
            }
        }

        if (involves_object && involves_grasping_arm) {
            pairs_removed_for_attach.push_back(pair);
        } else {
            remaining_pairs.push_back(pair);
        }
    }

    // Merge the removed pairs with previously stored ones (from approach phase),
    // keyed per-arm so a handover tracks the giver's and receiver's removed
    // pairs for this object independently.
    auto& stored = removed_pairs_[objectArmKey(object_id, arm)];
    for (const auto& p : pairs_removed_for_attach) {
        stored.push_back(p);
    }

    geom_model_.collisionPairs = remaining_pairs;
    geom_data_ = pinocchio::GeometryData(geom_model_);

    RCLCPP_INFO(this->get_logger(),
        "[GraspState] ATTACHED: Object '%s' is now part of %s arm. "
        "Removed %zu self-collision pairs. Remaining active pairs: %zu. "
        "Object still avoids: other arm, other obstacles.",
        object_id.c_str(), arm.c_str(), pairs_removed_for_attach.size(),
        geom_model_.collisionPairs.size());
}

void CBFConstructor::restoreObjectCollisionPairs(const std::string& arm, const std::string& object_id) {
    std::lock_guard<std::mutex> lock(geom_mutex_);

    // Drop any stale per-arm bookkeeping. The rebuild below does NOT rely on it:
    // the previous approach (store the removed CollisionPair objects, then
    // addCollisionPair() them back on release) proved fragile. Pinocchio's
    // addCollisionPair() skips any pair that existCollisionPair() considers
    // already-present, and CollisionPair equality is order-independent, so the
    // round-trip could silently fail to re-insert the pairs -- leaving the
    // gripper<->object and arm<->object collisions permanently unenforced after
    // release (observed: "Restored N" logged but the active pair count did not
    // grow, and the next approach found nothing to relax). We now rebuild the
    // object's pairs deterministically instead.
    removed_pairs_.erase(objectArmKey(object_id, arm));

    // Re-resolve the object's geometry index fresh (defends against a stale
    // cached index) and confirm the geometry still exists.
    if (!geom_model_.existGeometryName(object_id)) {
        RCLCPP_WARN(this->get_logger(),
            "[GraspState] RELEASED: geometry '%s' not found; cannot restore pairs (%s).",
            object_id.c_str(), arm.c_str());
        return;
    }
    const size_t obj_geom_id = geom_model_.getGeometryId(object_id);
    auto obj_it = world_objects_.find(object_id);
    if (obj_it != world_objects_.end()) {
        obj_it->second.geom_index = obj_geom_id;  // refresh cached index
    }

    // If the OTHER arm still holds this object (e.g. the receiver mid-handover
    // while this giver releases), do NOT re-pair the object against that arm's
    // links -- the object is rigidly attached to it and those pairs would be
    // permanent phantom self-collisions. Collect that arm's geom indices to skip.
    const std::string other_arm = (arm == "left") ? "right" : "left";
    std::set<size_t> skip_indices;
    {
        auto other_it = arm_grasp_states_.find(other_arm);
        if (other_it != arm_grasp_states_.end()
            && other_it->second.phase == triago_cbf_msgs::msg::GraspStateUpdate::ATTACHED
            && other_it->second.object_id == object_id) {
            for (size_t gi : getArmGeomIndices(other_arm)) {
                skip_indices.insert(gi);
            }
        }
    }

    // Deterministic rebuild: strip every existing pair that involves the object,
    // then re-pair it against every robot moving link (parentJoint > 0) except
    // any arm still holding it, plus every other world object. This is
    // idempotent and immune to the add/remove bookkeeping drift.
    std::vector<pinocchio::CollisionPair> rebuilt;
    rebuilt.reserve(geom_model_.collisionPairs.size() + 16);
    for (const auto& p : geom_model_.collisionPairs) {
        if (p.first != obj_geom_id && p.second != obj_geom_id) {
            rebuilt.push_back(p);
        }
    }

    size_t restored_count = 0;
    for (size_t i = 0; i < geom_model_.geometryObjects.size(); ++i) {
        if (i == obj_geom_id) continue;
        if (skip_indices.count(i)) continue;
        const auto& go = geom_model_.geometryObjects[i];
        if (go.parentJoint > 0) {  // robot moving link (arm/gripper/wrist/torso/head/base)
            rebuilt.emplace_back(i, obj_geom_id);
            ++restored_count;
        }
    }

    // Keep the object paired with the other world objects it must still avoid.
    for (const auto& [other_id, other_info] : world_objects_) {
        if (other_id == object_id) continue;
        rebuilt.emplace_back(other_info.geom_index, obj_geom_id);
        ++restored_count;
    }

    geom_model_.collisionPairs = rebuilt;
    geom_data_ = pinocchio::GeometryData(geom_model_);

    RCLCPP_INFO(this->get_logger(),
        "[GraspState] RELEASED: Rebuilt %zu object collision pairs for '%s' (%s). Total pairs: %zu.",
        restored_count, object_id.c_str(), arm.c_str(), geom_model_.collisionPairs.size());
}

// =========================================================================
// HANDOVER-SPECIFIC COLLISION MANAGEMENT
// =========================================================================

std::vector<size_t> CBFConstructor::getHandoverContactGeomIndices(const std::string& arm) const {
    // The end-effector contact region of an arm = its gripper plus its wrist.
    // Both the gripper capsule ("<side>_gripper_bbox") and the wrist capsules
    // ("<side>_wrist..." / "wrist_<side>...") carry the side substring, so we
    // match on side AND (gripper|wrist). Arm links (arm_<side>_*) are excluded
    // so the forearms keep their inter-arm collision protection.
    std::vector<size_t> indices;
    const std::string side = (arm == "left") ? "left" : "right";
    const std::string side_alt = (arm == "left") ? "gripper_left" : "gripper_right";
    const std::string wrist_alt = (arm == "left") ? "wrist_left" : "wrist_right";

    for (size_t i = 0; i < geom_model_.geometryObjects.size(); ++i) {
        const auto& name = geom_model_.geometryObjects[i].name;
        const bool is_side = (name.find(side) != std::string::npos)
            || (name.find(side_alt) != std::string::npos)
            || (name.find(wrist_alt) != std::string::npos);
        const bool is_end_effector = (name.find("gripper") != std::string::npos)
            || (name.find("wrist") != std::string::npos);
        if (is_side && is_end_effector) {
            indices.push_back(i);
        }
    }
    return indices;
}

void CBFConstructor::relaxHandoverContactPairs(const std::string& giver, const std::string& receiver,
                                               const std::string& object_id) {
    std::lock_guard<std::mutex> lock(geom_mutex_);

    if (handover_contact_pairs_.find(object_id) != handover_contact_pairs_.end()) {
        // Already relaxed for this object's handover -- avoid double-removal.
        return;
    }

    std::vector<size_t> giver_ee = getHandoverContactGeomIndices(giver);
    std::vector<size_t> receiver_ee = getHandoverContactGeomIndices(receiver);

    std::vector<pinocchio::CollisionPair> pairs_to_remove;
    std::vector<pinocchio::CollisionPair> remaining_pairs;
    remaining_pairs.reserve(geom_model_.collisionPairs.size());

    for (const auto& pair : geom_model_.collisionPairs) {
        const bool first_is_giver = std::find(giver_ee.begin(), giver_ee.end(), pair.first) != giver_ee.end();
        const bool second_is_giver = std::find(giver_ee.begin(), giver_ee.end(), pair.second) != giver_ee.end();
        const bool first_is_receiver = std::find(receiver_ee.begin(), receiver_ee.end(), pair.first) != receiver_ee.end();
        const bool second_is_receiver = std::find(receiver_ee.begin(), receiver_ee.end(), pair.second) != receiver_ee.end();

        // Remove any pair that connects the giver's end-effector region to the
        // receiver's end-effector region (gripper<->gripper, gripper<->wrist,
        // wrist<->wrist).
        const bool is_cross_ee_pair = (first_is_giver && second_is_receiver)
            || (first_is_receiver && second_is_giver);

        if (is_cross_ee_pair) {
            pairs_to_remove.push_back(pair);
        } else {
            remaining_pairs.push_back(pair);
        }
    }

    if (!pairs_to_remove.empty()) {
        handover_contact_pairs_[object_id] = pairs_to_remove;
        geom_model_.collisionPairs = remaining_pairs;
        geom_data_ = pinocchio::GeometryData(geom_model_);

        RCLCPP_INFO(this->get_logger(),
            "[GraspState] HANDOVER: Relaxed %zu end-effector collision pairs between %s and %s for '%s'.",
            pairs_to_remove.size(), giver.c_str(), receiver.c_str(), object_id.c_str());
    } else {
        RCLCPP_WARN(this->get_logger(),
            "[GraspState] HANDOVER: No end-effector collision pairs found to relax between %s and %s "
            "for '%s' (check gripper/wrist geometry naming).",
            giver.c_str(), receiver.c_str(), object_id.c_str());
    }
}

void CBFConstructor::restoreHandoverContactPairs(const std::string& object_id) {
    std::lock_guard<std::mutex> lock(geom_mutex_);

    auto it = handover_contact_pairs_.find(object_id);
    if (it == handover_contact_pairs_.end() || it->second.empty()) {
        return;
    }

    // Append the relaxed end-effector<->end-effector pairs back directly rather
    // than via addCollisionPair(): that helper silently skips pairs it thinks
    // already exist (order-independent equality) and, in practice, could fail
    // to re-insert them -- the same defect that broke object-pair restoration.
    // A manual presence check + push_back guarantees the pairs are enforced again.
    std::vector<pinocchio::CollisionPair> updated = geom_model_.collisionPairs;
    size_t restored_count = 0;
    for (const auto& pair : it->second) {
        bool present = false;
        for (const auto& e : updated) {
            if ((e.first == pair.first && e.second == pair.second) ||
                (e.first == pair.second && e.second == pair.first)) {
                present = true;
                break;
            }
        }
        if (!present) {
            updated.push_back(pair);
            ++restored_count;
        }
    }
    geom_model_.collisionPairs = updated;
    handover_contact_pairs_.erase(it);

    geom_data_ = pinocchio::GeometryData(geom_model_);

    RCLCPP_INFO(this->get_logger(),
        "[GraspState] HANDOVER: Restored %zu end-effector collision pairs for '%s'. Total pairs: %zu.",
        restored_count, object_id.c_str(), geom_model_.collisionPairs.size());
}

} // namespace triago_cbfc