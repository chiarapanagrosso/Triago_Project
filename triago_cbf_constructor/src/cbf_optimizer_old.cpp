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
    
    robot_description_sub_ = this->create_subscription<std_msgs::msg::String>(
        "/robot_description",
        rclcpp::QoS(rclcpp::KeepLast(1)).transient_local(),
        std::bind(&CBFConstructor::robotDescriptionCallback, this, std::placeholders::_1));

    auto start_time = std::chrono::steady_clock::now();
    rclcpp::Rate rate(10); // Check 10Hz
    
    while (!urdf_received_ && rclcpp::ok()) {
        rclcpp::spin_some(this->get_node_base_interface());
        
        // Controllo Timeout
        auto elapsed = std::chrono::steady_clock::now() - start_time;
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
        {"right_arm", "arm_right_", 0.075, true, false, 0.0},
        {"right_wrist", "wrist_right_", 0.0, false, true, 2.0},
        {"right_gripper", "gripper_right_", 0.0, false, false,0.0},
 
        {"left_arm", "arm_left_",0.075, true, false, 0.0},
        {"left_wrist", "wrist_left_", 0.0, false,true, 2.0},
        {"left_gripper", "gripper_left_", 0.0, false, false,0.0},

        {"mobile_base", "base_", 0.0, false, false, 0.0}, 
        {"torso", "torso_", 0.0, false, false, 0.0}, 

        // {"head_arm", "arm_head_", 0.075, false, false, 0.0}
    };

 
    std::vector<std::string> controlled_links_names;
    arms_q_indices_.clear();
    arms_v_indices_.clear();

    RCLCPP_INFO(this->get_logger(), "=== ROBOT CHAIN EXTRACTION REPORT ===");

    for (const auto& part : robot_parts_) {
        
        std::vector<std::vector<std::string>> full_chain = extractChainFromURDF(part.search_prefix);
        

        if (full_chain.empty()) continue;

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
                        LOG_DEBUG(std::cout << "[CBFConstructor] Adding Joint " << model_.names[model_.joints[joint_id].idx_q()] << " to DoFs" << std::endl;)
                    }

                    
                }
            }

        }
    }

    std::sort(arms_q_indices_.begin(), arms_q_indices_.end());
    arms_q_indices_.erase(std::unique(arms_q_indices_.begin(), arms_q_indices_.end()), arms_q_indices_.end());


    LOG_DEBUG(std::cout << "[CBFConstructor] Registered " << arms_q_indices_.size() << " arm DoFs for sampling." << std::endl;)
        

    // 7. Build auto-capsules using Pinocchio kinematics (NEW LOGIC)
    buildAutoCapsules();
 
    geom_data_ = pinocchio::GeometryData(geom_model_);

    reachable_radius_ = computeReachableRadius();

    // 8. Inizialize Publisher for CBF Results and Plot
    cbf_result_pub_ = this->create_publisher<triago_cbf_msgs::msg::CBFParams>("/triago/cbf_results", 10);

    // Initialize Result 
    Hb_result = -Eigen::MatrixXd::Identity(this->getConfigSpaceDim(), this->getConfigSpaceDim()); 
    db_result = 0.0;

    // 9. Visualization Publishers
    capsule_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>("/triago/debug/capsules", 10);
    distance_marker_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>("/triago/debug/closest_distance", 10);

    // 9. Plot Publishers
    cbf_value_pub_ = this->create_publisher<std_msgs::msg::Float64>("/triago/cbf_val", 10);
    wls_metrics_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("/triago/wls_metrics", 10);
    freq_cbf_pub_ = this->create_publisher<std_msgs::msg::Float64>("/triago/freq_cbf", 10);
    std::cout << "[CBFConstructor] Initialized." << "Samples: " << N_  << ", dt: " << dt_ << "s" << std::endl;

    timer_ = this->create_wall_timer(std::chrono::milliseconds(static_cast<int>(dt_*1000)), std::bind(&CBFConstructor::solveWLS, this));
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
        std::vector<std::vector<std::string>> all_chains = chains_map_.at(cfg.name_id);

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
        // CASE B: SIMPLIFIED GRIPPER BOUNDING BOX (Allegro Hand)
        // =========================================================
        else if (!cfg.use_urdf_geometry && cfg.name_id.find("gripper") != std::string::npos) {
            
            // 1. Find the palm link to attach the bounding box
            std::string palm_link = "";
            for(const auto& chain : all_chains) {
                for(const auto& link : chain) {
                    if(link.find("palm_link") != std::string::npos) {
                        palm_link = link;
                        break;
                    }
                }
                if(!palm_link.empty()) break;
            }
            
            // Fallback to the first link if palm_link isn't found
            if (palm_link.empty()) palm_link = all_chains[0][0]; 

            if (model_.existBodyName(palm_link)) {
                pinocchio::FrameIndex body_id = model_.getBodyId(palm_link);
                pinocchio::JointIndex joint_id = model_.frames[body_id].parentJoint;

                // 2. Define Allegro Hand Bounding Box Dimensions (in meters)
                // Tune these values if the box is too big/small
                double width_x = 0.13;  // thickness original 0.11 * scale factor (1.2)
                double thick_y = 0.27;  // width original 0.22 * scale factor (1.2)
                double length_z = 0.28; // length original 0.23 * scale factor (1.2)
                
                auto box_shape = std::make_shared<hpp::fcl::Box>(width_x, thick_y, length_z);

                // 3. Offset the box so it starts at the palm and extends over the fingers
                // Assuming the Z-axis of the palm_link points forward along the fingers.
                pinocchio::SE3 T_offset = pinocchio::SE3::Identity();
                if(palm_link.find("left") != std::string::npos)
                    T_offset.translation() << 0.01, -0.057, 0.03; 
                else if(palm_link.find("right") != std::string::npos)
                    T_offset.translation() << 0.01, 0.057, 0.03;

                // 4. Place relative to the joint
                pinocchio::SE3 T_world_joint = data_.oMi[joint_id];
                pinocchio::SE3 T_world_link = data_.oMf[body_id];
                pinocchio::SE3 T_world_box = T_world_link * T_offset;
                pinocchio::SE3 T_joint_box = T_world_joint.actInv(T_world_box);

                pinocchio::GeometryObject geom(cfg.name_id + "_bbox", joint_id, T_joint_box, box_shape);
                geom.meshColor << 1.0, 0.5, 0.0, 0.6; // Orange semi-transparent box
                geom_model_.addGeometryObject(geom);

                RCLCPP_INFO(this->get_logger(), "Part '%s': Placed Simplified Bounding Box on %s.", 
                    cfg.name_id.c_str(), palm_link.c_str());
            }

            // Mark all links in this gripper as processed so we don't do anything else
            for(const auto& chain : all_chains) {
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

                auto box_shape = std::make_shared<hpp::fcl::Box>(0.27, 0.29, 0.55); //original (0.22, 0.24, 0.45) * scale factor (1.2)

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

                auto box_shape = std::make_shared<hpp::fcl::Box>(0.39, 0.39, 0.51); //original (0.32, 0.32, 0.42) * scale factor (1.2)
                pinocchio::SE3 T_offset = pinocchio::SE3::Identity();
                T_offset.translation() << -0.06, 0.0, 0.42; 
                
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
        
        // C. Head chain cannot collide with the mobile base
        if ((group1 == "head" && group2 == "base") ||
            (group2 == "head" && group1 == "base")) {
            continue;
        }

        // B. Ignore self-collisions of the SAME Group
        if (group1 == group2) {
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
// SMART SAMPLING STRATEGY GOES HERE
// ============================================================================


// ============================================================================
// STEP 3: DISTANCE COMPUTATION h(x)
// ============================================================================
std::vector<double> CBFConstructor::computeSDF(const std::vector<Eigen::VectorXd>& samples) {
    std::vector<double> h_values;
    h_values.reserve(samples.size());

    // FCL Note: To make this fast (<40ms), this loop should be parallelized 
    // using #pragma omp parallel for in the future optimization phase.
    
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

    static auto last_loop_time = std::chrono::steady_clock::now();
    auto current_loop_time = std::chrono::steady_clock::now();
    double dt_loop = std::chrono::duration<double>(current_loop_time - last_loop_time).count();
    last_loop_time = current_loop_time;

    if (dt_loop > 0.0)
    {
        std_msgs::msg::Float64 freq_msg;
        freq_msg.data = 1.0 / dt_loop;
        if (freq_cbf_pub_)
            freq_cbf_pub_->publish(freq_msg);
    }
    // Copy the current state while we read it for sampling
    Eigen::VectorXd q_local, v_local;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        q_local = current_q_;
        v_local = current_v_;
    }

    // Start Clock for Timing
    auto start_time = std::chrono::steady_clock::now();

    // Step 1: Sample Generation
    std::vector<Eigen::VectorXd> samples = generateSamples(q_local);

    samples.insert(samples.begin(), q_local); // Always include current state as first sample for safety 

    //Reminder, samples contains full configuration vectors (nq), but for optimization we will only consider the arm DoFs (arms_q_indices_)
    
    // Step 2: Compute h(x)
    std::vector<double> h_values = computeSDFparallel(samples);  
    auto h_min_sample = std::min_element(h_values.begin(), h_values.end()); //Pointer to minimum h value among samples
    const double h_curr = h_values[0]; // h at current state (first sample)
    
    // --- EXPECTED h_wls calculations ---
    if (!is_first_iter_ && prev_q_.size() == current_q_arms_.size() && prev_gradient_.size() == current_q_arms_.size()) {
        Eigen::VectorXd delta_q = current_q_arms_ - prev_q_;
        // Calculate expected distance based on PREVIOUS linearization
        expected_h_ = prev_h_ + prev_gradient_.dot(delta_q);
    } else 
        expected_h_ = h_curr;

    int min_index = std::distance(h_values.begin(), h_min_sample); //Index of the sample with minimum h value

    // Se h è anche negativo o molto piccolo, è una situazione critica
    if (h_curr < 0) { // Soglia di avviso (2cm o collisione)
        RCLCPP_ERROR(this->get_logger(), 
            "CRITICAL: Current State (idx 0) is critical! h_curr = %.4f. Robot might be already trapped or in deep collision.", h_curr); //what to do in this case? maybe return immediately with a warning flag and skip optimization?
    } else if (h_curr<= 0.02 && min_index == 0){
        RCLCPP_WARN(this->get_logger(), 
            "Warning: Current State (idx 0) is the local minimizer with h_curr = %.4f.", 
            *h_min_sample);
    }
    
    // Step 3: Optimization (Weighted Least Squares Implementation)
    
    int n_samples_total = N_ + 1;
    int n_dof = getConfigSpaceDim(); 

    Eigen::MatrixXd A(n_samples_total, n_dof);
    Eigen::VectorXd b(n_samples_total);
    Eigen::VectorXd weights(n_samples_total);
    

    //  Tuning Params WLS
    const double W_MAX = 1e6;       // weight for samples with h negative or very small (critical)
    const double EPSILON_H = 1e-4;  // Tolerance for considering h as "zero" (on the barrier) (necessary?)

    Eigen::VectorXd dh(n_samples_total); // Difference from current state h 
   
    // Loop through samples to fill A, b, and weights for WLS
    for (int i = 0; i < n_samples_total; ++i) {

        // 1. Delta Q computation
        Eigen::VectorXd dq_full = samples[i] -  q_local; //still contain all DoFs, but only arm DoFs are relevant for optimization
        Eigen::VectorXd dq_arm(n_dof);
        
        for (int j = 0; j < n_dof; j++) {
            dq_arm[j] = dq_full[arms_q_indices_[j]];
        }

        // 2. Delta h computation
        dh(i)= h_values[i] - h_curr; 
        // 3. Weights computation
        double dist = h_values[i];
        if(dist < 0.02) {
            weights[i] = W_MAX; // Critical samples get max weight
        } else if (dist < 0.2) {
            weights[i] = W_MAX * (0.2 - dist) / 0.18; // Linearly decrease weight as distance increases
        } else {
            weights[i] = std::min(W_MAX, 1/(dist*dist)); // Safe samples get normal weight
        }
        // 4. Fill A and b for WLS
        double sqrt_w = std::sqrt(weights[i]);
        A.row(i) = dq_arm.transpose() * sqrt_w; // Arm DoFs weighted
        b[i] = dh(i) * sqrt_w; // Weighted delta h
    }
 
    //Solve for db and Hb using Weighted Least Squares: minimize ||A*x- b||^2
    Eigen::VectorXd gradient_h = A.bdcSvd(Eigen::ComputeThinU | Eigen::ComputeThinV).solve(b);

    if (!gradient_h.allFinite()) {
        RCLCPP_WARN(this->get_logger(), "WLS Gradient contains NaNs! Resetting to zero.");
        gradient_h.setZero();
        solver_converged_ = false;
    } else {
        solver_converged_ = true;
    }

    //Stop clock and log timing 
    auto end_time = std::chrono::steady_clock::now();
    double elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time).count();
    
    // Return Values for CBF Constraint h_dot >= - alpha * h, i.e. for solver QP -gradient_h^T*u <= alpha * h -> Constraint for QP becomes Hb *u <= db
    double alpha = 0.5; // CBF Class K function parameter (can be tuned: Higher values -> State moves faster towards barrier and stops brutally, Lower values -> Slower approach to barrier.
    
    double safety_margin = 0.02; // Desired safety margin from the barrier (in meters). If h_curr is above this margin, the controller will be less aggressive. If h_curr is below this margin, the controller will react strongly to push the state away from the barrier. 
    double k_brake = 0.8;       // Guadagno di anticipo (es. 0.2 secondi di tempo di reazione)
    double max_margin = 0.20;    // Tetto massimo al margine (20 cm) per evitare di bloccare il robot troppo presto

    Eigen::VectorXd v_local_arm(n_dof);
        for (int j = 0; j < n_dof; j++) {
           v_local_arm[j] = v_local[arms_v_indices_[j]]; // Also extract current velocity for arm DoFs for later use in dynamic margin
        }

    double h_dot = gradient_h.dot(v_local_arm);

    // Se h_dot < 0, significa che la distanza sta diminuendo (ci stiamo avvicinando all'ostacolo).
    // Estraiamo solo la componente di avvicinamento (positiva) per ingrandire il margine.
    double approach_velocity = 0.0;
    if (h_dot < 0.0) {
        approach_velocity = -h_dot; // In m/s
    }

    double dynamic_margin = safety_margin + (k_brake * approach_velocity);


    //Risk buffer
    double Z_score = 1.645; // Valore per 95% di confidenza (Z-score tabulato)

    // 2. Calcola il termine costante di compensazione del rischio in C++ normale
    // (v_local è la velocità attuale letta da /joint_states)
    double v_norm = v_local_arm.norm();    
    double rss_w = 0.0;
    double tss_w = 0.0;
    double r_squared_w = 1.0;
    double sum_weights = weights.sum();
    double weighted_mean_b = weights.dot(dh)/sum_weights;

    Eigen::VectorXd residuals(n_samples_total);
    Eigen::VectorXd sq_residuals(n_samples_total);

    for(int i = 0; i < n_samples_total; ++i) {
        double sqrt_w = std::sqrt(weights[i]); 
        residuals(i) = (b(i) - A.row(i).dot(gradient_h)) / sqrt_w; 
        sq_residuals(i) = residuals(i) * residuals(i);
        double diff = dh(i) - weighted_mean_b;
        tss_w += weights[i] * std::pow(dh(i),2);
    }

    
    rss_w = weights.dot(sq_residuals);
    // double rmse = residuals.norm() / std::sqrt(n_samples_total);
    double wrmse = std::sqrt(rss_w / (sum_weights));  

    r_squared_w = 1.0 - (rss_w / tss_w);

    // L'incertezza totale diventa uno scalare costante (il tuo "buffer")
    // double risk_buffer = Z_score * weighted_mean_residual * v_norm;

    Hb_result = -gradient_h;
    db_result = alpha * (h_curr - dynamic_margin) - dynamic_margin; //- risk_buffer; 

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
    msg.db_msg = db_result;
    msg.solver_converged = solver_converged_;

    cbf_result_pub_->publish(msg);
    
    std_msgs::msg::Float64 cbf_msg;
    cbf_msg.data = h_curr; 
    cbf_value_pub_->publish(cbf_msg);

    static int vis_counter1 = 0;
    if (vis_counter1++ % 10 == 0) {
        publishCollisionMarkers(q_local);
        publishDistanceMarker(p1_curr_, p2_curr_, h_curr);
    }

    // --- EXPECTED h_wls Memory Update ---

    prev_h_ = h_curr;
    prev_q_ = current_q_arms_;
    prev_gradient_ = gradient_h; // The one you just calculated with WLS
    is_first_iter_ = false;


    // --- QUALITY METRICS CALCULATION ---

    // 1. Calcolo dei RESIDUI (Quanto il modello sbaglia sui campioni)
    // b contiene i delta_h reali, A*x contiene i delta_h predetti
    // Eigen::VectorXd residuals = b - A * gradient_h;
    double worst_case_violation = residuals.minCoeff(); // Il valore più negativo è il più pericoloso

    // 2. Calcolo della STABILITÀ (Chattering)
    static Eigen::VectorXd prev_gradient = Eigen::VectorXd::Zero(n_dof);
    double grad_cos_sim = 0.0;
    if (prev_gradient.norm() > 1e-6 && gradient_h.norm() > 1e-6) {
        grad_cos_sim = gradient_h.dot(prev_gradient) / (gradient_h.norm() * prev_gradient.norm());
    }
    prev_gradient = gradient_h; // Salva per il prossimo ciclo

    // 3. Calcolo del CONDITION NUMBER (Salute Numerica)
    // Usiamo la SVD già calcolata se possibile, o una stima veloce
    // Eigen::JacobiSVD<Eigen::MatrixXd> svd(A);
    // double cond_number = svd.singularValues()(0) / svd.singularValues()(svd.singularValues().size()-1);

    Eigen::BDCSVD<Eigen::MatrixXd> svd(A); 
    const auto& singular_values = svd.singularValues();

    // Prevent division by zero if the matrix is completely singular
    double min_singular_value = singular_values(singular_values.size() - 1);
    double cond_number = (min_singular_value > 1e-12) 
                        ? (singular_values(0) / min_singular_value) 
                        : std::numeric_limits<double>::infinity();

    // --- 4. Calcolo dell'Effective Sample Size (ESS) ---
    double sum_w = weights.sum();
    double sum_w_sq = weights.squaredNorm();
    double effective_sample_size = (sum_w * sum_w) / sum_w_sq;

    // --- 5. Calcolo ESS Relativo (Massa Algoritmica) ---
    double ess_rel = 0.0;
    for(int i = 0; i < n_samples_total; ++i) {
        ess_rel += weights[i] / W_MAX;
    }

    // --- 6. Calcolo Varianza del Controllo --- 
    int dof_residual = std::max(1, n_samples_total - n_dof);
    double sigma_sq_design = rss_w / dof_residual;
    double trace_inverse_info = 0.0;
    for (int i = 0; i < singular_values.size(); ++i) {
        if (singular_values(i) > 1e-8) {
            trace_inverse_info += 1.0 / (singular_values(i) * singular_values(i));
        } else {
            trace_inverse_info += 1e6; 
        }
    }
    double trace_var_ctrl = sigma_sq_design * trace_inverse_info;

    // Calcoliamo la norma del gradiente per capire quanto è "forte" la reazione
    double grad_norm = gradient_h.norm();
    auto max_assigned_weight = std::max_element(weights.begin(), weights.end()); 

    static int vis_counter2 = 0;
    if (vis_counter2++ % 10 == 0) {
        std_msgs::msg::Float64MultiArray wls_msg;
        wls_msg.data.push_back(h_curr);
        wls_msg.data.push_back(wrmse);
        wls_msg.data.push_back(r_squared_w);
        wls_msg.data.push_back(worst_case_violation);
        wls_msg.data.push_back(effective_sample_size);
        wls_msg.data.push_back(ess_rel);
        wls_msg.data.push_back(cond_number);
        wls_msg.data.push_back(trace_var_ctrl);
        wls_msg.data.push_back(expected_h_);

        wls_metrics_pub_ ->publish(wls_msg);
    }

    // Creiamo una stringa con i primi 3 valori di Hb per vedere la direzione
    std::stringstream ss;
    ss << "[";
    for(int k=0; k<Hb_result.size(); k++) ss << Hb_result(k) << " ";
    ss << "...]";

        RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000, 
            "\n--- WLS SOLVER REPORT ---\n"
            "  Current Distance : %.4f m\n"
            "  Closest Pair     : [%s] <--> [%s]\n"
            "  Dynamic Margin   : %.4f m\n"
            "  Min Sample Dist  : %.4f m\n"
            "  Max Weight Used  : %.1f\n"
            "  Gradient Norm    : %.4f\n"
            "  Result db        : %.4f\n"
            "  Result Hb        : %s\n"
            "  Elapsed Time     : %.4f ms\n"
            "-------------------------",
            h_curr, 
            closest_geom1_.c_str(), 
            closest_geom2_.c_str(), 
            dynamic_margin, 
            *h_min_sample, 
            *max_assigned_weight, 
            grad_norm, 
            db_result, 
            ss.str().c_str(), 
            elapsed_ms
        );

        RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000, 
            "\n--- WLS QUALITY CHECK ---\n"
            "  Fit WRMSE                 : %.5f m\n"
            "  Fit R^2 (Weighted)        : %.3f\n"
            //"  Risk Buffer           : %.5f m\n"
            "  Worst Violation           : %.5f m\n"
            "  Gradient Stability        : %.3f\n"
            "  Condition Number          : %.1f\n"
            "  Effective Samples Size    : %.1f / %d\n"
            "  ESS (Relative)            : %.1f \n "
            "-------------------------",
            wrmse, 
            r_squared_w,
            //risk_buffer,
            worst_case_violation, 
            grad_cos_sim, 
            cond_number,
            effective_sample_size, N_,
            ess_rel
        );

    return result;
}


CBFConstructor::CBFResult CBFConstructor::solve() {


    static auto last_loop_time = std::chrono::steady_clock::now();
    auto current_loop_time = std::chrono::steady_clock::now();
    double dt_loop = std::chrono::duration<double>(current_loop_time - last_loop_time).count();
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
    auto start_time = std::chrono::steady_clock::now();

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
        RCLCPP_ERROR(this->get_logger(), 
            "CRITICAL: Current State (idx 0) is critical! h_curr = %.4f. Robot might be already trapped or in deep collision.", h_curr); //what to do in this case? maybe return immediately with a warning flag and skip optimization?
    } else if (h_curr<= 0.02){
        RCLCPP_WARN(this->get_logger(), 
            "Warning: Current State (idx 0) is the local minimizer with h_curr = %.4f.", 
            h_curr);
    }

    // Se non c'è nulla nelle vicinanze, vincolo rilassato
    if (active_pairs.empty()) {
        CBFResult res; res.solver_converged = true;
        res.Hb = Eigen::VectorXd::Zero(getConfigSpaceDim());
        res.db = 10.0; return res; // Valore alto sicuro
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
        Eigen::VectorXd grad_d_i = pair.normal.transpose() * (J2 - J1); // (1 x nv)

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
        int q_idx_target = arms_q_indices_[i];
        int v_idx = -1;
        
        // --- CONVERSIONE Q-Index -> V-Index ---
        // Cerchiamo quale giunto possiede questo q_idx
        // (Nota: in Pinocchio Joints[j].idx_q() è l'inizio dell'indice Q)
        for(size_t j=1; j < model_.joints.size(); ++j) {
            if(model_.joints[j].idx_q() == q_idx_target) {
                v_idx = model_.joints[j].idx_v();
                break;
            }
        }
        
        // Se abbiamo trovato l'indice di velocità valido, estraiamo la colonna corrispondente
        if(v_idx != -1 && v_idx < grad_h_accum.size()) {
            H_cbf(i) = grad_h_accum(v_idx);
        }
    }

    // 5. Costruzione Vincolo QP Finale
    double alpha = 0.5;
    double safety_margin = 0.04;

    // Vincolo: H_cbf * u >= -alpha * (h_ks - margin)
    Hb_result = -H_cbf; // Invertiamo per formato <=
    db_result = alpha * (h_ks - safety_margin);

    // Start Clock for Timing
    auto end_time = std::chrono::steady_clock::now();
    double elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time).count();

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
    msg.db_msg = db_result;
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
            "\n--- WLS SOLVER REPORT ---\n"
            "  Current Distance : %.4f m\n"
            "  Closest Pair     : [%s] <--> [%s]\n"
            "  Gradient Norm    : %.4f\n"
            "  Result db        : %.4f\n"
            "  Result Hb        : %s\n"
            "  Elapsed Time     : %.4f ms\n"
            "-------------------------",
            h_curr, closest_geom1_.c_str(),closest_geom2_.c_str(), grad_norm, db_result, ss.str().c_str(), elapsed_ms);


    return result;
}

} // namespace triago_cbfc