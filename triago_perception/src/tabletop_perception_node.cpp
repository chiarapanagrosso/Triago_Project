#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <std_msgs/msg/bool.hpp>

#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_sensor_msgs/tf2_sensor_msgs.hpp>

// PCL specific includes
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/filters/passthrough.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/common/common.h> 
#include <pcl/common/centroid.h> 
#include <pcl/common/transforms.h>
#include <pcl/segmentation/extract_clusters.h> 
#include <visualization_msgs/msg/marker_array.hpp>

#include <cmath>

// --- MEMORY TRACKING STRUCTURE ---
struct TrackedObject {
    int id;
    Eigen::Vector3f position;
    Eigen::Quaternionf orientation;
    Eigen::Vector3f dimensions;
    int frames_unseen;
    bool matched_this_frame;
    bool is_obstacle; // To remember its classification for safe deletion
};

class TabletopPerceptionNode : public rclcpp::Node
{
public:
    TabletopPerceptionNode() : Node("tabletop_perception_node")
    {
        tf_buffer_ = std::make_shared<tf2_ros::Buffer>(this->get_clock());
        tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

        // --- Parameterize everything that was previously hard-coded. -------
        // (Phase 1, Section 1 of the engineering brief: correctness before
        // tuning. Defaults below match the previous hard-coded behaviour so
        // this change is behavior-preserving unless overridden via YAML.)
        target_frame_ = this->declare_parameter<std::string>("target_frame", "base_footprint");
        cloud_topic_ = this->declare_parameter<std::string>("cloud_topic", "/filtered_cloud");

        plane_max_iterations_ = this->declare_parameter<int>("plane.max_iterations", 100);
        plane_distance_threshold_ = this->declare_parameter<double>("plane.distance_threshold_m", 0.02);

        cluster_tolerance_ = this->declare_parameter<double>("clustering.tolerance_m", 0.03);
        cluster_min_points_ = this->declare_parameter<int>("clustering.min_points", 50);
        cluster_max_points_ = this->declare_parameter<int>("clustering.max_points", 25000);

        matching_distance_threshold_ = static_cast<float>(
            this->declare_parameter<double>("tracking.matching_distance_m", 0.15));
        max_unseen_frames_ = this->declare_parameter<int>("tracking.max_unseen_frames", 10);

        max_cloud_timeout_s_ = this->declare_parameter<double>("watchdog.max_cloud_timeout_s", 1.0);
        watchdog_check_rate_hz_ = this->declare_parameter<double>("watchdog.check_rate_hz", 2.0);

        cloud_subscriber_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
            cloud_topic_, 
            rclcpp::SensorDataQoS(),
            std::bind(&TabletopPerceptionNode::cloudCallback, this, std::placeholders::_1)
        );

        table_publisher_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("perception/table_cloud", 10);
        objects_publisher_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("perception/objects_cloud", 10);
        bbox_publisher_ = this->create_publisher<visualization_msgs::msg::MarkerArray>("perception/bounding_boxes", 10);
        target_pose_publisher_ = this->create_publisher<geometry_msgs::msg::PoseStamped>("perception/target_pose", 10);
        table_pose_publisher_ = this->create_publisher<geometry_msgs::msg::PoseStamped>("perception/table_pose", 10);

        // --- Cloud watchdog (Section 16 of the brief, minimal Phase-1 form). ---
        // Independent of the cloud callback: if no cloud has arrived recently
        // (or ever), publish scene_stale=true so downstream consumers know not
        // to trust the last collision/target scene as current.
        scene_stale_publisher_ = this->create_publisher<std_msgs::msg::Bool>("perception/scene_stale", 10);
        double watchdog_period_s = 1.0 / std::max(0.1, watchdog_check_rate_hz_);
        watchdog_timer_ = this->create_wall_timer(
            std::chrono::duration<double>(watchdog_period_s),
            std::bind(&TabletopPerceptionNode::checkStaleness, this));

        // --- One-shot multi-source guard (Section 1.4 of the brief). --------
        // If another node is already publishing on /perception/bounding_boxes
        // (e.g. gazebo_groundtruth_obstacles.py started in parallel), the CBF
        // will receive interleaved/conflicting obstacle data. This can only be
        // fully prevented by launch-file wiring (perception_source arg), but a
        // runtime check gives an unmissable diagnostic even if that wiring is
        // bypassed or a second node is started manually.
        multi_source_check_timer_ = this->create_wall_timer(
            std::chrono::seconds(2),
            std::bind(&TabletopPerceptionNode::checkMultiplePublishers, this));

        RCLCPP_INFO(this->get_logger(),
            "Tabletop Perception Node initialized with Memory Tracking. "
            "cloud_topic='%s', target_frame='%s'.",
            cloud_topic_.c_str(), target_frame_.c_str());
    }

private:
    // --- TRACKING PARAMETERS (populated from ROS params in the constructor) ---
    std::vector<TrackedObject> tracked_objects_;
    int next_marker_id_ = 10; // Start at 10 to avoid conflict with table marker
    int max_unseen_frames_ = 10; // E.g., 2 seconds at 5Hz
    float matching_distance_threshold_ = 0.15f; // 15 cm tolerance for matching objects

    std::string target_frame_;
    std::string cloud_topic_;
    int plane_max_iterations_ = 100;
    double plane_distance_threshold_ = 0.02;
    double cluster_tolerance_ = 0.03;
    int cluster_min_points_ = 50;
    int cluster_max_points_ = 25000;

    // --- Watchdog state ---
    double max_cloud_timeout_s_ = 1.0;
    double watchdog_check_rate_hz_ = 2.0;
    bool received_any_cloud_ = false;
    bool was_stale_ = false;
    rclcpp::Time last_cloud_time_;

    // Returns a namespace that is unique PER TRACKED OBJECT (not just per
    // role). This is the Phase-1 identity fix: the CBF keys obstacles solely
    // by marker.ns (see triago_cbf_constructor/src/cbf_optimizer.cpp), so
    // publishing every target under "target_obb" and every obstacle under
    // "obstacle_obb" collapsed all targets into one CBF object and all
    // obstacles into another. Encoding the persistent track id in the
    // namespace gives every object its own CBF collision geometry while
    // requiring no change to the CBF's key-extraction logic.
    static std::string trackNamespace(const TrackedObject& obj)
    {
        return (obj.is_obstacle ? "obstacle_" : "target_") + std::to_string(obj.id);
    }

    void checkStaleness()
    {
        bool stale;
        if (!received_any_cloud_) {
            stale = true;
        } else {
            double dt = (this->now() - last_cloud_time_).seconds();
            stale = dt > max_cloud_timeout_s_;
        }

        std_msgs::msg::Bool msg;
        msg.data = stale;
        scene_stale_publisher_->publish(msg);

        if (stale && !was_stale_) {
            RCLCPP_WARN(this->get_logger(),
                "perception/scene_stale = true: no point cloud received on '%s' "
                "within %.2fs. Downstream consumers should not treat the last "
                "published scene as current.", cloud_topic_.c_str(), max_cloud_timeout_s_);
        } else if (!stale && was_stale_) {
            RCLCPP_INFO(this->get_logger(), "perception/scene_stale = false: cloud stream recovered.");
        }
        was_stale_ = stale;
    }

    void checkMultiplePublishers()
    {
        // count_publishers() includes this node's own publisher, so >1 means
        // at least one other node is also publishing on this topic.
        size_t count = this->count_publishers("perception/bounding_boxes");
        if (count > 1) {
            RCLCPP_ERROR(this->get_logger(),
                "MULTIPLE PERCEPTION SOURCES DETECTED: %zu publishers on "
                "'perception/bounding_boxes' (this node + %zu other(s)). The CBF "
                "will receive interleaved/conflicting obstacle data. Ensure only "
                "one of {tabletop_perception_node, gazebo_groundtruth_obstacles.py, "
                "...} is active at a time (see the perception_source launch arg).",
                count, count - 1);
        }
        // One-shot: cancel after the check so it doesn't spam every 2 seconds.
        multi_source_check_timer_->cancel();
    }

    void cloudCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
    {
        // Mark liveness as soon as a message arrives, independent of whether
        // the TF lookup/transform below succeeds. This is what makes the
        // watchdog above meaningful: a persistent TF failure should surface
        // as "no valid scene", but it must not silently masquerade as "the
        // camera stream is fine" just because callbacks keep firing.
        received_any_cloud_ = true;
        last_cloud_time_ = this->now();

        sensor_msgs::msg::PointCloud2 transformed_msg;
        try {
            geometry_msgs::msg::TransformStamped transform = tf_buffer_->lookupTransform(
                target_frame_, msg->header.frame_id, 
                tf2_ros::fromMsg(msg->header.stamp), // Exact time sync
                tf2::durationFromSec(0.05)
            );
            
            tf2::doTransform(*msg, transformed_msg, transform);
        } 
        catch (const tf2::TransformException & ex) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000, 
                "Could not transform cloud: %s", ex.what());
            return;
        }

        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>());
        pcl::fromROSMsg(transformed_msg, *cloud);

        // 2. RANSAC Planar Segmentation
        pcl::ModelCoefficients::Ptr coefficients(new pcl::ModelCoefficients());
        pcl::PointIndices::Ptr inliers(new pcl::PointIndices());
        
        pcl::SACSegmentation<pcl::PointXYZ> seg;
        seg.setOptimizeCoefficients(true);
        seg.setModelType(pcl::SACMODEL_PLANE);
        seg.setMethodType(pcl::SAC_RANSAC);
        seg.setMaxIterations(plane_max_iterations_);
        seg.setDistanceThreshold(plane_distance_threshold_);
        seg.setInputCloud(cloud);
        seg.segment(*inliers, *coefficients);

        if (inliers->indices.empty()) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000, "Table not found.");
            return;
        }

        // 3. Extract Table and Objects
        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_table(new pcl::PointCloud<pcl::PointXYZ>());
        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_objects(new pcl::PointCloud<pcl::PointXYZ>());
        
        pcl::ExtractIndices<pcl::PointXYZ> extract;
        extract.setInputCloud(cloud);
        extract.setIndices(inliers);
        extract.setNegative(false); 
        extract.filter(*cloud_table);
        extract.setNegative(true);  
        extract.filter(*cloud_objects);

        // 4. Compute AABB for the Table
        pcl::PointXYZ min_pt_table, max_pt_table;
        pcl::getMinMax3D(*cloud_table, min_pt_table, max_pt_table);
        min_pt_table.z = 0.0; // Monolithic extension
        float table_surface_z = max_pt_table.z;

        visualization_msgs::msg::MarkerArray marker_array;
        visualization_msgs::msg::Marker table_marker = createBoundingBoxMarker(
            min_pt_table, max_pt_table, "table_bbox", 0, 0.0, 1.0, 0.0, 
            transformed_msg.header.frame_id, 0.005);
        marker_array.markers.push_back(table_marker);

        geometry_msgs::msg::PoseStamped table_pose_msg;
        table_pose_msg.header.frame_id = transformed_msg.header.frame_id;
        table_pose_msg.header.stamp = transformed_msg.header.stamp;
        table_pose_msg.pose.position.x = (max_pt_table.x + min_pt_table.x) / 2.0;
        table_pose_msg.pose.position.y = (max_pt_table.y + min_pt_table.y) / 2.0;
        table_pose_msg.pose.position.z = table_surface_z;
        table_pose_msg.pose.orientation.w = 1.0;
        table_pose_publisher_->publish(table_pose_msg);

        // 5. Euclidean Cluster Extraction
        std::vector<pcl::PointIndices> cluster_indices;
        pcl::EuclideanClusterExtraction<pcl::PointXYZ> ec;
        ec.setClusterTolerance(cluster_tolerance_); 
        ec.setMinClusterSize(cluster_min_points_);     
        ec.setMaxClusterSize(cluster_max_points_);
        ec.setInputCloud(cloud_objects);
        ec.extract(cluster_indices);

        // --- RESET MATCHING FLAGS FOR MEMORY ---
        for (auto& obj : tracked_objects_) {
            obj.matched_this_frame = false;
        }

        // 6. Process New Clusters & Match to Memory
        for (const auto& indices : cluster_indices)
        {
            pcl::PointCloud<pcl::PointXYZ>::Ptr cluster(new pcl::PointCloud<pcl::PointXYZ>());
            for (const auto& idx : indices.indices) {
                cluster->push_back((*cloud_objects)[idx]);
            }
            cluster->width = cluster->size();
            cluster->height = 1;
            cluster->is_dense = true;

            // Compute Z-Aligned PCA (2D)
            Eigen::Vector4f centroid_3d;
            pcl::compute3DCentroid(*cluster, centroid_3d);
            
            pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_2d(new pcl::PointCloud<pcl::PointXYZ>);
            *cloud_2d = *cluster;
            for (auto& p : cloud_2d->points) { p.z = 0.0; }

            Eigen::Vector4f centroid_2d;
            pcl::compute3DCentroid(*cloud_2d, centroid_2d);
            
            Eigen::Matrix3f covariance_3d;
            pcl::computeCovarianceMatrixNormalized(*cloud_2d, centroid_2d, covariance_3d);
            
            Eigen::Matrix2f covariance_2d = covariance_3d.block<2,2>(0,0);
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix2f> eigen_solver(covariance_2d, Eigen::ComputeEigenvectors);
            Eigen::Matrix2f eig_vecs2d = eigen_solver.eigenvectors();
            
            Eigen::Matrix3f eigenVectorsPCA = Eigen::Matrix3f::Identity();
            eigenVectorsPCA.block<2,2>(0,0) = eig_vecs2d;
            eigenVectorsPCA.col(1) = eigenVectorsPCA.col(2).cross(eigenVectorsPCA.col(0)).normalized();

            Eigen::Matrix4f projectionTransform(Eigen::Matrix4f::Identity());
            projectionTransform.block<3,3>(0,0) = eigenVectorsPCA.transpose();
            projectionTransform.block<3,1>(0,3) = -1.f * (projectionTransform.block<3,3>(0,0) * centroid_3d.head(3));
            
            pcl::PointCloud<pcl::PointXYZ>::Ptr cloudPointsProjected(new pcl::PointCloud<pcl::PointXYZ>);
            pcl::transformPointCloud(*cluster, *cloudPointsProjected, projectionTransform);
            
            pcl::PointXYZ minPoint, maxPoint;
            pcl::getMinMax3D(*cloudPointsProjected, minPoint, maxPoint);
            
            Eigen::Vector3f dimensions(
                maxPoint.x - minPoint.x,
                maxPoint.y - minPoint.y,
                maxPoint.z - minPoint.z
            );
            
            const Eigen::Vector3f meanDiagonal = 0.5f * (maxPoint.getVector3fMap() + minPoint.getVector3fMap());
            Eigen::Vector3f obb_position = eigenVectorsPCA * meanDiagonal + centroid_3d.head(3);
            Eigen::Quaternionf obb_orientation(eigenVectorsPCA);

            // --- REJECT DEGENERATE GEOMETRY (Section 1.3 / 6 of the brief). ---
            // A cluster with zero/negative/NaN extent, or a non-finite pose,
            // must never reach the tracker: it would otherwise either corrupt
            // an existing track (via hysteresis-only-grows dimensions) or seed
            // a new one that the CBF/grasp module cannot safely reason about.
            bool dims_valid = dimensions.allFinite()
                && dimensions.x() > 0.0f && dimensions.y() > 0.0f && dimensions.z() > 0.0f;
            bool pose_valid = obb_position.allFinite() && obb_orientation.coeffs().allFinite();
            if (!dims_valid || !pose_valid) {
                RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                    "Skipping cluster with degenerate dimensions/pose (dims=[%.4f, %.4f, %.4f]).",
                    dimensions.x(), dimensions.y(), dimensions.z());
                continue;
            }

            // --- HYSTERESIS & MATCHING LOGIC ---
            float min_dist = 1e9;
            TrackedObject* best_match = nullptr;
            
            for (auto& obj : tracked_objects_) {
                float dist = (obj.position - obb_position).norm();
                if (dist < min_dist && dist < matching_distance_threshold_) {
                    min_dist = dist;
                    best_match = &obj;
                }
            }

            if (best_match != nullptr) {
                // Update existing object
                best_match->position = obb_position; 
                best_match->orientation = obb_orientation;
                
                // HYSTERESIS: Dimensions can only grow, never shrink from occlusion
                best_match->dimensions.x() = std::max(best_match->dimensions.x(), dimensions.x());
                best_match->dimensions.y() = std::max(best_match->dimensions.y(), dimensions.y());
                best_match->dimensions.z() = std::max(best_match->dimensions.z(), dimensions.z());
                
                best_match->frames_unseen = 0;
                best_match->matched_this_frame = true;
            } else {
                // Create new object
                TrackedObject new_obj;
                new_obj.id = next_marker_id_++;
                new_obj.position = obb_position;
                new_obj.orientation = obb_orientation;
                new_obj.dimensions = dimensions;
                new_obj.frames_unseen = 0;
                new_obj.matched_this_frame = true;
                tracked_objects_.push_back(new_obj);
            }
        }

        // 7. PUBLISH TRACKED OBJECTS & HANDLE PERSISTENCE
        bool primary_target_published = false;

        for (auto it = tracked_objects_.begin(); it != tracked_objects_.end(); ) 
        {
            if (!it->matched_this_frame) {
                it->frames_unseen++;
            }

            // If object has been occluded/missing for too long, remove it
            if (it->frames_unseen >= max_unseen_frames_) {
                visualization_msgs::msg::Marker delete_marker;
                delete_marker.header.frame_id = transformed_msg.header.frame_id;
                delete_marker.ns = trackNamespace(*it);
                delete_marker.id = it->id;
                delete_marker.action = visualization_msgs::msg::Marker::DELETE;
                marker_array.markers.push_back(delete_marker);
                
                it = tracked_objects_.erase(it); // Safe erasure
                continue;
            }

            // Classify current object based on Z height vs Table
            it->is_obstacle = (it->position.z() < table_surface_z);

            if (it->is_obstacle) 
            {
                float obstacle_padding = 0.005; 
                visualization_msgs::msg::Marker obs_marker = createOrientedBoundingBoxMarker(
                    it->position, it->orientation, it->dimensions, 
                    trackNamespace(*it), it->id, 1.0, 0.5, 0.0, transformed_msg.header.frame_id, obstacle_padding);
                marker_array.markers.push_back(obs_marker);
            }
            else 
            {
                float target_padding = 0.005; 
                visualization_msgs::msg::Marker target_marker = createOrientedBoundingBoxMarker(
                    it->position, it->orientation, it->dimensions, 
                    trackNamespace(*it), it->id, 1.0, 0.0, 0.0, transformed_msg.header.frame_id, target_padding);
                marker_array.markers.push_back(target_marker);
                
                // Publish ProDMP Attractor for the most reliable target
                if (!primary_target_published && it->frames_unseen == 0) 
                {
                    geometry_msgs::msg::PoseStamped target_pose_msg;
                    target_pose_msg.header.frame_id = transformed_msg.header.frame_id;
                    target_pose_msg.header.stamp = transformed_msg.header.stamp;
                    
                    target_pose_msg.pose.position.x = it->position.x();
                    target_pose_msg.pose.position.y = it->position.y();
                    target_pose_msg.pose.position.z = it->position.z();
                    
                    target_pose_msg.pose.orientation.x = it->orientation.x();
                    target_pose_msg.pose.orientation.y = it->orientation.y();
                    target_pose_msg.pose.orientation.z = it->orientation.z();
                    target_pose_msg.pose.orientation.w = it->orientation.w();
                    
                    target_pose_publisher_->publish(target_pose_msg);
                    primary_target_published = true;
                }
            }
            ++it; // Move to next tracked object
        }

        // Convert and publish clouds
        sensor_msgs::msg::PointCloud2 table_msg, objects_msg;
        pcl::toROSMsg(*cloud_table, table_msg);
        pcl::toROSMsg(*cloud_objects, objects_msg);
        
        table_msg.header = transformed_msg.header;
        objects_msg.header = transformed_msg.header;
        
        table_publisher_->publish(table_msg);
        objects_publisher_->publish(objects_msg);
        bbox_publisher_->publish(marker_array);
    }

    visualization_msgs::msg::Marker createBoundingBoxMarker(
        const pcl::PointXYZ& min_pt, const pcl::PointXYZ& max_pt, 
        const std::string& ns, int id, float r, float g, float b, const std::string& frame_id, float padding = 0.0)
    {
        visualization_msgs::msg::Marker marker;
        marker.header.frame_id = frame_id;
        marker.ns = ns;
        marker.id = id;
        marker.type = visualization_msgs::msg::Marker::CUBE;
        marker.action = visualization_msgs::msg::Marker::ADD;
        
        marker.pose.position.x = (max_pt.x + min_pt.x) / 2.0;
        marker.pose.position.y = (max_pt.y + min_pt.y) / 2.0;
        marker.pose.position.z = (max_pt.z + min_pt.z) / 2.0;
        marker.pose.orientation.w = 1.0;
        
        marker.scale.x = max_pt.x - min_pt.x + padding; 
        marker.scale.y = max_pt.y - min_pt.y + padding; 
        marker.scale.z = max_pt.z - min_pt.z + padding; 
        
        marker.color.r = r;
        marker.color.g = g;
        marker.color.b = b;
        marker.color.a = 0.5; 
        
        return marker;
    }

    visualization_msgs::msg::Marker createOrientedBoundingBoxMarker(
        const Eigen::Vector3f& position, const Eigen::Quaternionf& orientation, 
        const Eigen::Vector3f& dimensions,
        const std::string& ns, int id, float r, float g, float b, 
        const std::string& frame_id, float padding = 0.0)
    {
        visualization_msgs::msg::Marker marker;
        marker.header.frame_id = frame_id;
        marker.ns = ns;
        marker.id = id;
        marker.type = visualization_msgs::msg::Marker::CUBE;
        marker.action = visualization_msgs::msg::Marker::ADD;
        
        marker.pose.position.x = position.x();
        marker.pose.position.y = position.y();
        marker.pose.position.z = position.z();
        
        marker.pose.orientation.x = orientation.x();
        marker.pose.orientation.y = orientation.y();
        marker.pose.orientation.z = orientation.z();
        marker.pose.orientation.w = orientation.w();
        
        marker.scale.x = dimensions.x() + (padding * 2.0);
        marker.scale.y = dimensions.y() + (padding * 2.0);
        marker.scale.z = dimensions.z() + (padding * 2.0);
        
        if(marker.scale.x < 0.01) marker.scale.x = 0.01;
        if(marker.scale.y < 0.01) marker.scale.y = 0.01;
        if(marker.scale.z < 0.01) marker.scale.z = 0.01;
        
        marker.color.r = r;
        marker.color.g = g;
        marker.color.b = b;
        marker.color.a = 0.5; 
        
        return marker;
    }

    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_subscriber_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr table_publisher_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr objects_publisher_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr bbox_publisher_;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr target_pose_publisher_;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr table_pose_publisher_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr scene_stale_publisher_;
    rclcpp::TimerBase::SharedPtr watchdog_timer_;
    rclcpp::TimerBase::SharedPtr multi_source_check_timer_;

    std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
    std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<TabletopPerceptionNode>());
    rclcpp::shutdown();
    return 0;
}
