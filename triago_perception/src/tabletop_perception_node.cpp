#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>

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

        target_frame_ = "base_footprint";
       
        std::string cloud_topic = "/filtered_cloud";
        
        cloud_subscriber_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
            cloud_topic, 
            rclcpp::SensorDataQoS(),
            std::bind(&TabletopPerceptionNode::cloudCallback, this, std::placeholders::_1)
        );

        table_publisher_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("perception/table_cloud", 10);
        objects_publisher_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("perception/objects_cloud", 10);
        bbox_publisher_ = this->create_publisher<visualization_msgs::msg::MarkerArray>("perception/bounding_boxes", 10);
        target_pose_publisher_ = this->create_publisher<geometry_msgs::msg::PoseStamped>("perception/target_pose", 10);
        table_pose_publisher_ = this->create_publisher<geometry_msgs::msg::PoseStamped>("perception/table_pose", 10);

        RCLCPP_INFO(this->get_logger(), "Tabletop Perception Node initialized with Memory Tracking.");
    }

private:
    // --- TRACKING PARAMETERS ---
    std::vector<TrackedObject> tracked_objects_;
    int next_marker_id_ = 10; // Start at 10 to avoid conflict with table marker
    const int MAX_UNSEEN_FRAMES = 10; // E.g., 2 seconds at 5Hz
    const float MATCHING_DISTANCE_THRESHOLD = 0.15; // 15 cm tolerance for matching objects

    void cloudCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
    {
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
        seg.setMaxIterations(100);
        seg.setDistanceThreshold(0.02);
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
        ec.setClusterTolerance(0.03); 
        ec.setMinClusterSize(50);     
        ec.setMaxClusterSize(25000);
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

            // --- HYSTERESIS & MATCHING LOGIC ---
            float min_dist = 1e9;
            TrackedObject* best_match = nullptr;
            
            for (auto& obj : tracked_objects_) {
                float dist = (obj.position - obb_position).norm();
                if (dist < min_dist && dist < MATCHING_DISTANCE_THRESHOLD) {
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
            if (it->frames_unseen >= MAX_UNSEEN_FRAMES) {
                visualization_msgs::msg::Marker delete_marker;
                delete_marker.header.frame_id = transformed_msg.header.frame_id;
                delete_marker.ns = it->is_obstacle ? "obstacle_obb" : "target_obb";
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
                    "obstacle_obb", it->id, 1.0, 0.5, 0.0, transformed_msg.header.frame_id, obstacle_padding);
                marker_array.markers.push_back(obs_marker);
            }
            else 
            {
                float target_padding = 0.005; 
                visualization_msgs::msg::Marker target_marker = createOrientedBoundingBoxMarker(
                    it->position, it->orientation, it->dimensions, 
                    "target_obb", it->id, 1.0, 0.0, 0.0, transformed_msg.header.frame_id, target_padding);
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

    std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
    std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
    std::string target_frame_;
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<TabletopPerceptionNode>());
    rclcpp::shutdown();
    return 0;
}
