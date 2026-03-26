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

// Pinocchio Parsers & Algorithms
#include <pinocchio/parsers/urdf.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/geometry.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/collision/collision.hpp>

// FCL Geometry 
#include <hpp/fcl/shape/geometric_shapes.h>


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
        {"right_wrist", "wrist_right_", 0.0, false, true, 1.2},
        {"right_gripper", "gripper_right_", 0.0, false, false,0.0},
 
        {"left_arm", "arm_left_",0.075, true, false, 0.0},
        {"left_wrist", "wrist_left_", 0.0, false,true, 1.2},
        {"left_gripper", "gripper_left_", 0.0, false, false,0.0},

        {"mobile_base", "base_", 0.0, false, false, 0.0}, 
        {"torso", "torso_", 0.0, false, false, 0.0}, 

        // {"head_arm", "arm_head_", 0.075, false, false, 0.0}
    };

 
    std::vector<std::string> controlled_links_names;
    arms_q_indices_.clear();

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

    std::sort(arms_v_indices_.begin(), arms_v_indices_.end());
    arms_v_indices_.erase(std::unique(arms_v_indices_.begin(), arms_v_indices_.end()), arms_v_indices_.end());


    LOG_DEBUG(std::cout << "[CBFConstructor] Registered " << arms_v_indices_.size() << " arm DoFs for sampling." << std::endl;)
        

    // 7. Build auto-capsules using Pinocchio kinematics (NEW LOGIC)
    buildAutoCapsules();
 
    geom_data_ = pinocchio::GeometryData(geom_model_);

    reachable_radius_ = computeReachableRadius();

    // 8. Inizialize Optimization Problem 
    // initOptimization();

    // 9. Inizialize Publisher for CBF Results
    cbf_result_pub_ = this->create_publisher<triago_cbf_msgs::msg::CBFParams>("/triago/cbf_results", 10);
    // Initialize Result 
    Hb_result = -Eigen::MatrixXd::Identity(this->getConfigSpaceDim(), this->getConfigSpaceDim()); 
    db_result = 0.0;

    // 10. Visualization Publishers
    capsule_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>("/triago/debug/capsules", 10);
    distance_marker_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>("/triago/debug/closest_distance", 10);
    std::cout << "[CBFConstructor] Initialized." << "Samples: " << N_  << ", dt: " << dt_ << "s" << std::endl;

    timer_ = this->create_wall_timer(std::chrono::milliseconds(static_cast<int>(dt_*1000)), std::bind(&CBFConstructor::solveSDP, this));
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
            }else if (nq == 2) {
                current_q_[q_idx] = cos(position);
                current_q_[q_idx + 1] = sin(position);                
             }
        } else {
            LOG_DEBUG(std::cerr << "[CBFConstructor] Joint name not found in model: " << name << std::endl);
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
                double width_x = 0.11;  // thickness
                double thick_y = 0.22;  // width
                double length_z = 0.23; // length
                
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

                auto box_shape = std::make_shared<hpp::fcl::Box>(0.22, 0.24, 0.45);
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

                auto box_shape = std::make_shared<hpp::fcl::Box>(0.32, 0.32, 0.42);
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

                // Real dimensions of PAL Robotics TIAGo OMNI Base
                auto box_shape = std::make_shared<hpp::fcl::Box>(0.65, 0.42, 0.30);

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

        // Rule D: Head chain cannot collide with the mobile base
        if ((group1 == "head" && group2 == "base") ||
            (group2 == "head" && group1 == "base")) {
            continue;
        }

        // Rule E: Head chain cannot collide with fixed torso link/column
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
// OPTIMIZATION PROBLEM SETUP
// ============================================================================

    void CBFConstructor::initOptimization() {
    int n_dof = getConfigSpaceDim();
    int n_samples_total = N_ + 1; // N sampled points + 1 current state
    
    prog_ = std::make_unique<drake::solvers::MathematicalProgram>();

    // 1. DECISION VARIABLES
    Hb_ = prog_->NewSymmetricContinuousVariables(n_dof, "Hb");
    db_ = prog_->NewContinuousVariables<1>("db");

    // Extract unique variables for fast constraint updates to avoid aliasing issues.
    // Hb is symmetric, so we only extract the lower triangular part to form a flat vector.
    int num_matrix_vars = n_dof * (n_dof + 1) / 2;
    flat_decision_vars_.resize(num_matrix_vars + 1);
    
    int idx = 0;
    for (int c = 0; c < n_dof; ++c) {
        for (int r = c; r < n_dof; ++r) {
            flat_decision_vars_(idx++) = Hb_(r, c);
        }
    }
    flat_decision_vars_(idx) = db_(0);

    // 2. OBJECTIVE AND STRUCTURAL CONSTRAINTS (STATIC)
    // Maximize db equivalent to minimize -db
    prog_->AddLinearCost(-db_(0));


    // Strict Negative Definiteness: -Hb - epsilon*I >= 0 (PSD)
    double epsilon = 1e-4;
    drake::MatrixX<drake::symbolic::Expression> neg_Hb_shifted(n_dof, n_dof);
    for (int r = 0; r < n_dof; ++r) {
        for (int c = 0; c < n_dof; ++c) {
            neg_Hb_shifted(r, c) = -Hb_(r, c);
            if (r == c) neg_Hb_shifted(r, c) -= epsilon;
        }
    }
    prog_->AddPositiveSemidefiniteConstraint(neg_Hb_shifted);
    
    // Strict Positivity of db
    prog_->AddBoundingBoxConstraint(epsilon,  std::numeric_limits<double>::infinity(), db_(0));



    // Lorentz Cone Regularization ||Hb||_F <= 1
    drake::VectorX<drake::symbolic::Expression> lorentz_vars(n_dof * n_dof + 1);
    lorentz_vars(0) = 1.0; 
    int l_idx = 1;
    for (int r = 0; r < n_dof; ++r) {
        for (int c = 0; c < n_dof; ++c) {
            lorentz_vars(l_idx++) = Hb_(r, c);
        }
    }
    prog_->AddLorentzConeConstraint(lorentz_vars);

    // 3. SCENARIO CONSTRAINTS PLACEHOLDERS
    // Add constraints with dummy zero matrices. They will be updated online via memory bindings.
    Eigen::MatrixXd A_dummy = Eigen::MatrixXd::Zero(1, flat_decision_vars_.size());
    Eigen::VectorXd lb_dummy = Eigen::VectorXd::Constant(1, - std::numeric_limits<double>::infinity());
    Eigen::VectorXd ub_dummy = Eigen::VectorXd::Zero(1);

    for (int i = 0; i < n_samples_total; ++i) {
        scenario_b_val_bindings_.push_back(
            prog_->AddLinearConstraint(A_dummy, lb_dummy, ub_dummy, flat_decision_vars_)
        );
        // scenario_b_dot_bindings_.push_back(
        //     prog_->AddLinearConstraint(A_dummy, Eigen::VectorXd::Zero(1), Eigen::VectorXd::Constant(1, std::numeric_limits<double>::infinity()), flat_decision_vars_)
        // );
    }

    // 4. GLOBAL SOS CONSTRAINT (STATIC - LOCAL COORDINATES)
    // x_tilde represents the local coordinate (x - x^k). 
    // This makes the confidence ball c(x_tilde) strictly static regardless of the current robot position.
    auto x_tilde = prog_->NewIndeterminates(n_dof, "x_tilde");
    
    drake::symbolic::Expression b_tilde = db_(0);
    for(int r = 0; r < n_dof; ++r) {
        for(int c = 0; c < n_dof; ++c) {
            b_tilde += x_tilde(r) * Hb_(r, c) * x_tilde(c);
        }
    }

    drake::symbolic::Expression c_tilde = std::pow(reachable_radius_, 2);
    for (int r = 0; r < n_dof; ++r) {
        c_tilde -= x_tilde(r) * x_tilde(r);
    }

    auto sigma = prog_->NewContinuousVariables<1>("sigma")(0);
    drake::symbolic::Expression sos_condition = -b_tilde + sigma* c_tilde;
    
    // This heavy symbolic reduction happens ONLY ONCE during node initialization
    prog_->AddSosConstraint(sos_condition);

    // Configure solver options
    solver_options_.SetOption(drake::solvers::ClarabelSolver::id(), "max_iter", 100);
    solver_options_.SetOption(drake::solvers::ClarabelSolver::id(), "tol_gap_abs", 1e-4);
    
    RCLCPP_INFO(this->get_logger(), "Fast pre-compiled SOS-SDP Optimization initialized.");
}

// CBFConstructor::CBFResult CBFConstructor::solveSDP() {
//     Eigen::VectorXd q_local;
//     Eigen::VectorXd v_local; 
//     {
//         std::lock_guard<std::mutex> lock(state_mutex_);
//         q_local = current_q_; 
//         v_local = current_v_; 
//     }

//     auto start_time = std::chrono::steady_clock::now();

//     // Generate samples and evaluate SDF
//     std::vector<Eigen::VectorXd> samples = generateSamples(q_local);
//     samples.insert(samples.begin(), q_local); // Always include current state at idx 0
    
//     std::vector<double> h_values = computeSDF(samples);  
//     auto h_min_sample = std::min_element(h_values.begin(), h_values.end()); 
//     const double h_curr = h_values[0]; 
//     int min_index = std::distance(h_values.begin(), h_min_sample); 

//     if (h_curr < 0) { 
//         RCLCPP_ERROR(this->get_logger(), "CRITICAL: Current State is in deep collision! h_curr = %.4f.", h_curr); 
//     }
    
//     int n_samples_total = samples.size(); 
//     int n_dof = getConfigSpaceDim(); 

//     // Extract active DoFs for current state and velocity
//     Eigen::VectorXd q_local_arm(n_dof);
//     Eigen::VectorXd v_local_arm(n_dof);
//     for (int j = 0; j < n_dof; j++) {
//         q_local_arm[j] = q_local[arms_q_indices_[j]];
//         v_local_arm[j] = v_local[arms_v_indices_[j]];
//     }

//     // UPDATE PRE-COMPILED SCENARIO CONSTRAINTS ONLINE
//     double alpha = 2.0; 
    
//     for (int i = 0; i < n_samples_total; ++i) {
//         Eigen::VectorXd x_i(n_dof);
//         for (int j = 0; j < n_dof; j++) {
//             x_i[j] = samples[i][arms_q_indices_[j]];
//         }
        
//         // Convert to local coordinates relative to the current state
//         Eigen::VectorXd x_tilde_i = x_i - q_local_arm; 
//         double h_i = h_values[i];

//         // Evaluate nominal control (e.g. current velocity for invariance prediction)
//         Eigen::VectorXd u_eval = (i == 0)? v_local_arm : Eigen::VectorXd::Zero(n_dof);

//         // Update constraint 17a: b(x_tilde_i) <= h_i
//         Eigen::MatrixXd A_val = Eigen::MatrixXd::Zero(1, flat_decision_vars_.size());
//         int var_idx = 0;
//         for (int c = 0; c < n_dof; ++c) {
//             for (int r = c; r < n_dof; ++r) {
//                 if (r == c) {
//                     A_val(0, var_idx) = x_tilde_i(r) * x_tilde_i(r);
//                 } else {
//                     // Account for symmetry: H(r,c) appears twice in x^T H x
//                     A_val(0, var_idx) = 2.0 * x_tilde_i(r) * x_tilde_i(c);
//                 }
//                 var_idx++;
//             }
//         }
//         A_val(0, var_idx) = 1.0; // Coefficient for db
        
//         Eigen::VectorXd ub_val(1); ub_val << h_i;
//         Eigen::VectorXd lb_val(1); lb_val << - std::numeric_limits<double>::infinity();
//         scenario_b_val_bindings_[i].evaluator()->UpdateCoefficients(A_val, lb_val, ub_val);

//         // // Update constraint 17b: \dot{b}(x_tilde_i, u_eval) + \alpha * b(x_tilde_i) >= 0
//         // Eigen::MatrixXd A_dot = Eigen::MatrixXd::Zero(1, flat_decision_vars_.size());
//         // var_idx = 0;
//         // for (int c = 0; c < n_dof; ++c) {
//         //     for (int r = c; r < n_dof; ++r) {
//         //         if (r == c) {
//         //             A_dot(0, var_idx) = 2.0 * x_tilde_i(r) * u_eval(r) + alpha * (x_tilde_i(r) * x_tilde_i(r));
//         //         } else {
//         //             // Account for symmetry in both derivative and function evaluation
//         //             A_dot(0, var_idx) = 2.0 * (x_tilde_i(r) * u_eval(c) + x_tilde_i(c) * u_eval(r)) + 
//         //                                 2.0 * alpha * (x_tilde_i(r) * x_tilde_i(c));
//         //         }
//         //         var_idx++;
//         //     }
//         // }
//         // A_dot(0, var_idx) = alpha; // Coefficient for kappa * db
        
//         // Eigen::VectorXd lb_dot(1); lb_dot << 0.0;
//         // Eigen::VectorXd ub_dot(1); ub_dot <<  std::numeric_limits<double>::infinity();
//         // scenario_b_dot_bindings_[i].evaluator()->UpdateCoefficients(A_dot, lb_dot, ub_dot);
//     }

//     // =========================================================================
//     // SOLVE THE PRE-COMPILED PROBLEM
//     // =========================================================================
//     drake::solvers::MathematicalProgramResult prog_result;
//     solver_.Solve(*prog_, std::nullopt, solver_options_, &prog_result);
    
//     auto end_time = std::chrono::steady_clock::now();
//     double elapsed_ms = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time).count() / 1000.0;

//     CBFResult result;
//     if (prog_result.is_success()) {
//         result.Hb = prog_result.GetSolution(Hb_);
//         result.db = prog_result.GetSolution(db_(0));
//         result.solver_converged = true;
//     } else {
//         RCLCPP_WARN(this->get_logger(), "SCSOS-CBF Solver failed! Applying fallback safe constraints.");
//         result.Hb = Eigen::MatrixXd::Identity(n_dof, n_dof) * -1e-3; 
//         result.db = 0.01; 
//         result.solver_converged = false;
//     }

//     // --- PUBLISH RESULTS ---
//     triago_cbf_msgs::msg::CBFParams msg;
//     msg.header.stamp = this->now();
//     msg.n_dof = n_dof;
//     msg.hb_msg.resize(result.Hb.size());
//     Eigen::Map<Eigen::MatrixXd>(msg.hb_msg.data(), n_dof, n_dof) = result.Hb;
//     msg.db_msg = result.db;
//     msg.solver_converged = result.solver_converged;
//     msg.alpha = alpha;
//     msg.q_k.resize(n_dof);
//     Eigen::Map<Eigen::VectorXd>(msg.q_k.data(), n_dof) = q_local_arm;
    
//     cbf_result_pub_->publish(msg);

//     static int vis_counter = 0;
//     if (vis_counter++ % 10 == 0) {
//         publishCollisionMarkers(q_local);
//         publishDistanceMarker(p1_curr_, p2_curr_, h_curr);
//     }


//     // --- LOGGING ---
//     std::stringstream ss;
//     ss << "[" << result.Hb.diagonal().transpose() << "]";

//     RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000, 
//         "\n--- FAST SCSOS-CBF SOLVER REPORT ---\n"
//         "  Current Distance : %.4f m\n"
//         "  Min Sample Dist  : %.4f m\n"
//         "  Result db        : %.4f\n"
//         "  Result Hb (diag) : %s\n"
//         "  Elapsed Time     : %.4f ms\n"
//         "  Converged        : %s\n"
//         "------------------------------------",
//         h_curr, *h_min_sample, result.db, ss.str().c_str(), elapsed_ms, result.solver_converged? "TRUE" : "FALSE");

//     return result;
// }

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
            double scaling = 1.2;
            marker.type = visualization_msgs::msg::Marker::CUBE;
            marker.scale.x = scaling *  halfSide[0] * 2.0; 
            marker.scale.y = scaling *  halfSide[1] * 2.0; 
            marker.scale.z = scaling * halfSide[2] * 2.0;
            markers.markers.push_back(marker);
        } else if (auto* sphere = dynamic_cast<hpp::fcl::Sphere*>(geom_obj.geometry.get())){
            double radius = sphere -> radius;
            double scaling = 1.5;
            marker.type = visualization_msgs::msg::Marker::SPHERE;
            marker.scale.x = scaling *  radius * 2.0;
            marker.scale.y = scaling *  radius * 2.0;
            marker.scale.z = scaling *  radius * 2.0;
            markers.markers.push_back(marker);
        } else if (auto* cyl = dynamic_cast<hpp::fcl::Cylinder*>(geom_obj.geometry.get())){
            double scaling = 1.2;
            double radius = cyl -> radius;
            double halflength = cyl -> halfLength;
            marker.type = visualization_msgs::msg::Marker::CYLINDER;
            marker.scale.x = scaling * radius * 2.0; // Diameter
            marker.scale.y = scaling * radius * 2.0; // Diameter
            marker.scale.z = scaling * halflength * 2.0; // Total Length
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
    h_values.reserve(N_+1);

    // FCL Note: To make this fast (<40ms), this loop should be parallelized 
    // using #pragma omp parallel for in the future optimization phase.
    
    for (size_t i = 0; i < N_+1; ++i) {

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
// MAIN SOLVE LOOP (with WLS Optimization)
// ============================================================================
CBFConstructor::CBFResult CBFConstructor::solve() {
    //Copy the current state while we read it for sampling
    Eigen::VectorXd q_local_;
    {
    std::lock_guard<std::mutex> lock(state_mutex_) ;
        q_local_ = current_q_; 
    }

       
    //Start Clock for Timing
    auto start_time = std::chrono::steady_clock::now();

    // Step 1: Sample Generation
    std::vector<Eigen::VectorXd> samples = generateSamples(q_local_);

    samples.insert(samples.begin(), q_local_); // Always include current state as first sample for safety 

    //Reminder, samples contains full configuration vectors (nq), but for optimization we will only consider the arm DoFs (arms_q_indices_)
    
    // Step 2: Compute h(x)
    std::vector<double> h_values = computeSDF(samples);  
    auto h_min_sample = std::min_element(h_values.begin(), h_values.end()); //Pointer to minimum h value among samples
    const double h_curr = h_values[0]; // h at current state (first sample)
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
    
    int n_dof = getConfigSpaceDim(); 

    Eigen::MatrixXd A(N_, n_dof);
    Eigen::VectorXd b(N_);
    Eigen::VectorXd weights(N_);
    

    //  Tuning Params WLS
    const double W_MAX = 1e6;       // weight for samples with h negative or very small (critical)
    const double EPSILON_H = 1e-4;  // Tolerance for considering h as "zero" (on the barrier) (necessary?)

   
    // Loop through samples to fill A, b, and weights for WLS
    for (int i = 0; i < N_; ++i) {


        // 1. Delta Q computation
        Eigen::VectorXd dq_full = samples[i] -  q_local_; //still contain all DoFs, but only arm DoFs are relevant for optimization
        Eigen::VectorXd dq_arm(n_dof);
        for (int j = 0; j < n_dof; j++) {
            dq_arm[j] = dq_full[arms_q_indices_[j]];
        }

        // 2. Delta h computation
        double dh = h_values[i] - h_curr; // Difference from current state h 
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
        b[i] = dh * sqrt_w; // Weighted delta h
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
    double alpha = 2.0; // CBF Class K function parameter (can be tuned: Higher values -> State moves faster towards barrier and stops brutally, Lower values -> Slower approach to barrier.
    // double v_max = 2.5;
    double safety_margin = 0.02; // + v_max * dt_; // Safety margin from barrier

    Hb_result = -gradient_h;
    db_result = alpha * (h_curr - safety_margin);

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
    static int vis_counter = 0;
    if (vis_counter++ % 10 == 0) {
        publishCollisionMarkers(q_local_);
        publishDistanceMarker(p1_curr_, p2_curr_, h_curr);
    }

        // Calcoliamo la norma del gradiente per capire quanto è "forte" la reazione
        double grad_norm = gradient_h.norm();
        auto max_assigned_weight = std::max_element(weights.begin(), weights.end()); 
        // Creiamo una stringa con i primi 3 valori di Hb per vedere la direzione
        std::stringstream ss;
        ss << "[";
        for(int k=0; k<Hb_result.size(); k++) ss << Hb_result(k) << " ";
        ss << "...]";

        RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000, 
            "\n--- WLS SOLVER REPORT ---\n"
            "  Current Distance : %.4f m\n"
            "  Closest Pair     : [%s] <--> [%s]\n"
            "  Min Sample Dist  : %.4f m\n"
            "  Max Weight Used  : %.1f\n"
            "  Gradient Norm    : %.4f\n"
            "  Result db        : %.4f\n"
            "  Result Hb        : %s\n"
            "  Elapsed Time     : %.4f ms\n"
            "-------------------------",
            h_curr, closest_geom1_.c_str(),closest_geom2_.c_str(),*h_min_sample, *max_assigned_weight, grad_norm, db_result, ss.str().c_str(), elapsed_ms);


    return result;
}



// // ============================================================================
// // MAIN SOLVE LOOP (with SDP Optimization)
// // ============================================================================

CBFConstructor::CBFResult CBFConstructor::solveSDP() {

 
    int n_dof = getConfigSpaceDim(); 
    
    //Copy the current state while we read it for sampling
    Eigen::VectorXd q_local_, v_local_;
    Eigen::VectorXd q_local_arms(n_dof), v_local_arms(n_dof);
    {
        std::lock_guard<std::mutex> lock(state_mutex_) ;
        q_local_ = current_q_; 
        v_local_ = current_v_;
    }

    for (int j = 0; j < n_dof; j++) {
        q_local_arms[j] = q_local_[arms_q_indices_[j]];
        v_local_arms[j] = v_local_[arms_v_indices_[j]];
    }
       
    //Start Clock for Timing
    // auto start_time = std::chrono::steady_clock::now();

    // Step 1: Sample Generation
    std::vector<Eigen::VectorXd> samples = generateSamples(q_local_);

    samples.insert(samples.begin(), q_local_); // Always include current state as first sample for safety 

 
    //Reminder, samples contains full configuration vectors (nq), but for optimization we will only consider the arm DoFs (arms_q_indices_)
    
    // Step 2: Compute h(x)
    std::vector<double> h_values = computeSDF(samples);  
    auto h_min_sample = std::min_element(h_values.begin(), h_values.end()); //Pointer to minimum h value among samples
    const double h_curr = h_values[0]; // h at current state (first sample)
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
    
    //Step 3: Optimization (Semidefinite Programming Implementation)
    drake::solvers::MathematicalProgram prog;

    // Hb: n_dof x n_dof symmetric matrix
    auto Hb = prog.NewSymmetricContinuousVariables(n_dof, "Hb");
    // db: scalar continuous variable
    auto db = prog.NewContinuousVariables<1>("db")(0);
    //Sigma: scalar multiplier for SOS
    auto sigma = prog.NewContinuousVariables<1>("sigma")(0);


    //Cost Function:
    prog.AddLinearCost(-db);

    //Constraints
    //1. Strict Negative Definiteness: Hb < 0 ---> -Hb >= epsilon * I
    double epsilon = 1e-4; // Small positive constant for strict negativity
    // prog.AddPositiveSemidefiniteConstraint(-Hb + epsilon * Eigen::MatrixXd::Identity(n_dof, n_dof));

    drake::MatrixX<drake::symbolic::Expression> neg_Hb_shifted(n_dof, n_dof);
    for (int r = 0; r < n_dof; ++r) {
        for (int c = 0; c < n_dof; ++c) {
            neg_Hb_shifted(r, c) = -Hb(r, c);
            if (r == c) neg_Hb_shifted(r, c) -= epsilon;
        }
    }
    prog.AddPositiveSemidefiniteConstraint(neg_Hb_shifted);

    //2. Strict Positivity of db: db > 0 ---> db >= epsilon
    prog.AddBoundingBoxConstraint(epsilon, std::numeric_limits<double>::infinity(), db);

    //2. Non-Negativity Positivity of sigma:
    prog.AddBoundingBoxConstraint(0.0, std::numeric_limits<double>::infinity(), sigma);
   
    //3. Norm Regularization
    drake::VectorX<drake::symbolic::Expression> lorentz_vars(n_dof * n_dof + 1);
    lorentz_vars(0) = 1.0; 
    int idx = 1;
    for (int r = 0; r < n_dof; ++r) {
        for (int c = 0; c < n_dof; ++c) {
            lorentz_vars(idx++) = Hb(r, c);
        }
    }
    prog.AddLorentzConeConstraint(lorentz_vars);


    // // 4. Build the Q_LMI matrix of size (n_dof + 1) x (n_dof + 1) (shifted for the local arms configuration)


        // auto x_vars = prog.NewIndeterminates(n_dof, "x");
        // drake::symbolic::Expression b_x;
        // drake::symbolic::Expression c_x = std::pow(reachable_radius_, 2);
        // for (int r = 0; r < n_dof; ++r) {
        //     drake::symbolic::Expression row_sum = 0;
        //     for (int c = 0; c < n_dof; ++c) {
        //         b_x += x_vars(r) * Hb(r, c) * x_vars(c);
                
        //     }
        //     c_x -= (x_vars(r) - q_local_arms(r))*(x_vars(r) - q_local_arms(r));
        // }
        
        // auto sigma_sos = prog.NewContinuousVariables<1>("sigma")(0);

        // drake::symbolic::Expression sos_expr = -b_x + sigma_sos * c_x;
        // prog.AddSosConstraint(sos_expr);

    double R2 = std::pow(reachable_radius_, 2);
    drake::symbolic::Expression qk_Hb_qk =0.0;
    drake::VectorX<drake::symbolic::Expression> H_qk(n_dof);
    drake::MatrixX<drake::symbolic::Expression> Q(n_dof + 1, n_dof + 1);

    for (int r = 0; r < n_dof; ++r) {
        H_qk(r) = 0.0;
        // TOP-LEFT BLOCK (n_dof x n_dof): -H_b - sigma * I
       for (int c = 0; c < n_dof; ++c) {
            qk_Hb_qk += q_local_arms(r) * Hb(r, c)* q_local_arms(c);
            H_qk(r) += Hb(r, c) * q_local_arms(c);
            Q(r + 1, c + 1) = -Hb(r, c);
            if (r == c) {
                Q(r+1, c+1) -= sigma;
            }
        }
        Q(0, r + 1) = -H_qk(r);
        Q(r + 1, 0) = -H_qk(r);
     }


    Q(0, 0) = -db + sigma * (R2) - qk_Hb_qk; 

    double alpha = 10;
    //Scenario based constraints

    //Decision Variables Flattening for easier constraint formulation
    int num_matrix_vars = n_dof * (n_dof + 1) / 2; // HB is symmetric, so we only consider upper triangular part
    drake::solvers::VectorXDecisionVariable flat_vars(num_matrix_vars + 1); //Add db
    int flat_idx = 0;

    for (int c = 0; c < n_dof; ++c) {
        for (int r = c; r < n_dof; ++r) {
            flat_vars(flat_idx++) = Hb(r, c);
        }
    }
    flat_vars(flat_idx) = db;

    Eigen::MatrixXd A_val = Eigen::MatrixXd::Zero(1, flat_vars.size());
    Eigen::VectorXd lb_val(1); 
    lb_val << -std::numeric_limits<double>::infinity();
    Eigen::VectorXd ub_val(1);

    Eigen::VectorXd u_nom = v_local_arms; // Use current velocity as nominal control input

// Update constraint 17b: \dot{b}(x_tilde_i, u_nom) + \alpha * b(x_tilde_i) >= 0
    Eigen::MatrixXd A_dot_val = Eigen::MatrixXd::Zero(1, flat_vars.size());
    Eigen::VectorXd lb_dot(1); 
    lb_dot << 0.0;
    Eigen::VectorXd ub_dot(1); ub_dot <<  std::numeric_limits<double>::infinity();


    for (int i = 0; i < N_; ++i) {
        
        // Extract arm DoFs for the i-th sample (x^{(i)})
        Eigen::VectorXd q_k(n_dof);
        for (int j = 0; j < n_dof; j++) {
            q_k[j] = samples[i][arms_q_indices_[j]];
        }
        double h_i = h_values[i];
        ub_val(0) = h_i -0.05; 

        // Formulate b(x^{(i)}) = x_i^T * Hb * x_i + db manually to avoid casting issues
        // Since \dot{b} = (\partial b / \partial x) \dot{x} = 2 * x_i^T * Hb * u
        // we must fix a nominal control input u for the i-th sample to maintain convexity.
        // Assuming a simple nominal velocity vector directed towards the goal or derived from trajectory:
        
        int var_idx = 0;
        for (int c = 0; c < n_dof; ++c) {
            for (int r = c; r < n_dof; ++r) {
                if (r == c) {
                    A_val(0, var_idx) = q_k(r) * q_k(c); 
                } else {
                    A_val(0, var_idx) = 2.0 * q_k(r) * q_k(c); 
                }
                var_idx++;
            }
        }
        A_val(0, var_idx) = 1.0; // Coefficiente moltiplicativo per d_b

  
        prog.AddLinearConstraint(A_val, lb_val, ub_val, flat_vars);

        
        var_idx = 0;
        for (int c = 0; c < n_dof; ++c) {
            for (int r = c; r < n_dof; ++r) {
                if (r == c) {
                    A_dot_val(0, var_idx) = 2.0 * q_k(r) * u_nom(r) + alpha * (q_k(r) * q_k(r));
                } else {
                    // Account for symmetry in both derivative and function evaluation
                    A_dot_val(0, var_idx) = 2.0 * (q_k(r) * u_nom(c) + q_k(c) * u_nom(r)) + 
                                        2.0 * alpha * (q_k(r) * q_k(c));
                }
                var_idx++;
            }
        }
        A_dot_val(0, var_idx) = alpha; // Coefficient for kappa * db
               

        prog.AddLinearConstraint(A_dot_val, lb_dot, ub_dot, flat_vars);

            
        // drake::symbolic::Expression b_val = db;
        // drake::symbolic::Expression b_dot_val = 0;
        // for (int r = 0; r < n_dof; ++r) {
        //     drake::symbolic::Expression row_sum = 0;
        //     for (int c = 0; c < n_dof; ++c) {
        //         b_val += q_k(r) * Hb(r, c) * q_k(c);
        //         row_sum += Hb(r, c) * u_nom(c);
        //     }
        //     b_dot_val += 2 * q_k(r) * row_sum;
        // }

        // prog.AddLinearConstraint(b_val <= h_i);
        // prog.AddLinearConstraint(b_dot_val + alpha * b_val >= 0);


    }


    // =========================================================================
    // STEP 4: SOLVE THE SDP
    // =========================================================================
    drake::solvers::MosekSolver solver;
    auto start_time = std::chrono::steady_clock::now();
    drake::solvers::MathematicalProgramResult prog_result = solver.Solve(prog, std::nullopt);
    
    auto end_time = std::chrono::steady_clock::now();
    double elapsed_ms = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time).count() / 1000.0;

    // --- EXTRACT RESULTS AND PUBLISH ---
    CBFResult result;
    if (prog_result.is_success()) {
        result.Hb = prog_result.GetSolution(Hb);
        result.db = prog_result.GetSolution(db);
        solver_converged_ = true;
    } else {
        RCLCPP_WARN(this->get_logger(), "SCSOS-CBF Solver failed! Applying fallback values.");
        result.Hb = Eigen::MatrixXd::Identity(n_dof, n_dof) * -1e-3; // Safe negative definite matrix
        result.db = 0.01; 
        solver_converged_ = false;
    }
    result.solver_converged = solver_converged_;

    // Construction and Publishing of CBF Result Message
    triago_cbf_msgs::msg::CBFParams msg;
    msg.header.stamp = this->now();
    msg.n_dof = n_dof;
    msg.hb_msg.resize(result.Hb.size());
    Eigen::VectorXd::Map(msg.hb_msg.data(), msg.hb_msg.size()) = Eigen::Map<Eigen::VectorXd>(result.Hb.data(), result.Hb.size());
    msg.db_msg = result.db;
    msg.solver_converged = solver_converged_;
    msg.alpha = alpha;
    

    cbf_result_pub_->publish(msg);

    static int vis_counter = 0;
    if (vis_counter++ % 10 == 0) {
        publishCollisionMarkers(q_local_);
        publishDistanceMarker(p1_curr_, p2_curr_, h_curr);
    }

    double db_out = result.db;
    // Creiamo una stringa con i primi 3 valori di Hb per vedere la direzione
    std::stringstream ss;
    ss << "[";
    for(int k=0; k<result.Hb.size(); k++) ss << result.Hb(k) << " ";
    ss << "...]";

    RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000, 
        "\n--- SCSOS-CBF SOLVER REPORT ---\n"
        "  Reachable Radius     : %.4f m\n"
        "  Current Min Distance : %.4f m\n"
        "  Closest Pair         : [%s] <--> [%s]\n"
        "  Min Sample Dist      : %.4f m\n"
        "  Result db            : %.4f\n"
        "  Result Hb            : %s\n"
        "  Elapsed Time         : %.4f ms\n"
        "-------------------------",
        reachable_radius_, h_curr, closest_geom1_.c_str(),closest_geom2_.c_str(),*h_min_sample, db_out, ss.str().c_str(), elapsed_ms);


    return result;
}

}// namespace triago_cbfc