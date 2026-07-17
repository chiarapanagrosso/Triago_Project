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
#include <pcl/filters/crop_box.h>
#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/common/common.h> 
#include <pcl/common/centroid.h> 
#include <pcl/common/transforms.h>
#include <pcl/segmentation/extract_clusters.h> 
#include <visualization_msgs/msg/marker_array.hpp>

// Phase 4: PerceivedScene interface
#include <triago_perception_msgs/msg/perceived_scene.hpp>
#include <triago_perception_msgs/msg/perceived_object.hpp>
#include <triago_perception_msgs/msg/support_surface.hpp>
#include <triago_perception_msgs/srv/request_snapshot.hpp>

#include <cmath>
#include <algorithm>
#include <chrono>
#include <optional>
#include <numeric>
#include <iterator>

namespace {
// M_PI is a POSIX/GNU extension, not guaranteed by <cmath> in strict C++;
// define our own constant to avoid relying on it.
constexpr float kPi = 3.14159265358979323846f;
}  // namespace

// --- Phase 3: MEMORY TRACKING STRUCTURE (replaces Phase 1/2 TrackedObject). ---
// Implements Section 10 (one-to-one assignment), 11 (filtered dimensions),
// 9 (orientation stabilization), and 12 (confidence/uncertainty) of the
// engineering brief. Track lifecycle from Section 10:
//   TENTATIVE -> CONFIRMED -> OCCLUDED -> STALE -> DELETED
enum class TrackState : uint8_t {
    TENTATIVE = 0,  // Recently created, not yet confirmed
    CONFIRMED = 1,  // Seen enough consecutive frames to trust
    OCCLUDED  = 2,  // Was confirmed but currently not observed
    STALE     = 3,  // Occluded for too long, about to be deleted
    DELETED   = 4   // Marked for removal this frame
};

struct TrackedObject {
    int id;

    // --- Pose (filtered) ---
    Eigen::Vector3f position = Eigen::Vector3f::Zero();
    Eigen::Quaternionf orientation = Eigen::Quaternionf::Identity();
    Eigen::Vector3f velocity = Eigen::Vector3f::Zero(); // Phase 3: constant-velocity prediction

    // --- Dimensions (EMA-filtered, Section 11) ---
    Eigen::Vector3f dimensions = Eigen::Vector3f::Zero();
    Eigen::Vector3f dimensions_variance = Eigen::Vector3f(0.01f, 0.01f, 0.01f);

    // --- Lifecycle (Section 10) ---
    TrackState state = TrackState::TENTATIVE;
    int consecutive_hits = 0;        // How many consecutive frames matched
    int frames_unseen = 0;
    double last_seen_time_s = 0.0;   // Wall-clock time of last observation
    double creation_time_s = 0.0;

    // --- Matching bookkeeping ---
    bool matched_this_frame = false;
    bool is_obstacle = false;

    // --- Confidence (Section 12) ---
    float confidence = 0.0f;

    // --- Orientation stability (Section 9) ---
    bool yaw_observable = true;      // false for near-square/near-circular footprints
};

// --- Phase 2: support-plane candidate under evaluation. -------------------
// One instance is built per RANSAC iteration inside findSupportSurface().
// See "5. Improve support-surface detection" in the engineering brief.
struct PlaneCandidate {
    pcl::ModelCoefficients::Ptr coefficients;
    Eigen::Vector3f centroid = Eigen::Vector3f::Zero();
    // Plane normal, sign-oriented so it agrees with the configured
    // expected_normal (i.e. "up" for a horizontal table).
    Eigen::Vector3f normal_up = Eigen::Vector3f::Zero();
    Eigen::Vector3f u_axis = Eigen::Vector3f::UnitX();
    Eigen::Vector3f v_axis = Eigen::Vector3f::UnitY();
    int inlier_count = 0;
    float inlier_ratio = 0.0f;
    float normal_angle_deg = 180.0f;
    // Cheap axis-aligned-in-plane rectangle area, used only for gating/
    // scoring. NOT a true convex-hull footprint (see findSupportSurface()
    // header comment for the reasoning behind this trade-off).
    float rectangle_area_m2 = 0.0f;
    float score = -1.0f;
    bool passed_gate = false;
    std::string rejection_reason;
};

class TabletopPerceptionNode : public rclcpp::Node
{
public:
    TabletopPerceptionNode() : Node("tabletop_perception_node")
    {
        tf_buffer_ = std::make_shared<tf2_ros::Buffer>(this->get_clock());
        tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

        // --- Core / Phase-1 parameters. -------------------------------------
        target_frame_ = this->declare_parameter<std::string>("target_frame", "base_footprint");
        cloud_topic_ = this->declare_parameter<std::string>("cloud_topic", "/filtered_cloud");

        // --- Phase 2, Section 3: preprocessing pipeline parameters. --------
        // NOTE: no robot self-filter stage here. /filtered_cloud (this
        // node's input topic) is already produced upstream with robot
        // self-points removed, so a second self-filter in this node would be
        // redundant. If that upstream guarantee ever changes, self-filtering
        // should be reintroduced here (see Section 4 of the engineering
        // brief for the recommended approaches).
        range_min_m_ = this->declare_parameter<double>("range.min_m", 0.25);
        range_max_m_ = this->declare_parameter<double>("range.max_m", 2.5);

        workspace_enabled_ = this->declare_parameter<bool>("workspace.enabled", true);
        workspace_min_x_ = this->declare_parameter<double>("workspace.min_x", 0.2);
        workspace_max_x_ = this->declare_parameter<double>("workspace.max_x", 1.8);
        workspace_min_y_ = this->declare_parameter<double>("workspace.min_y", -1.0);
        workspace_max_y_ = this->declare_parameter<double>("workspace.max_y", 1.0);
        workspace_min_z_ = this->declare_parameter<double>("workspace.min_z", 0.05);
        workspace_max_z_ = this->declare_parameter<double>("workspace.max_z", 1.8);

        voxel_enabled_ = this->declare_parameter<bool>("voxel.enabled", true);
        voxel_leaf_size_m_ = this->declare_parameter<double>("voxel.leaf_size_m", 0.005);

        outlier_enabled_ = this->declare_parameter<bool>("outlier_filter.enabled", true);
        outlier_mean_k_ = this->declare_parameter<int>("outlier_filter.mean_k", 20);
        outlier_stddev_mult_ = this->declare_parameter<double>("outlier_filter.stddev_multiplier", 1.0);

        // --- Phase 2, Section 5: constrained support-plane detection. ------
        // Defaults adopted from the brief's Section 5 (intentional behaviour
        // change from Phase 1's plain-RANSAC defaults -- Phase 2 exists to
        // change plane-detection behaviour, not preserve it).
        plane_max_iterations_ = this->declare_parameter<int>("plane.max_iterations", 200);
        plane_distance_threshold_ = this->declare_parameter<double>("plane.distance_threshold_m", 0.01);
        plane_min_inlier_count_ = this->declare_parameter<int>("plane.min_inlier_count", 200);
        plane_min_inlier_ratio_ = this->declare_parameter<double>("plane.min_inlier_ratio", 0.08);
        std::vector<double> expected_normal_param = this->declare_parameter<std::vector<double>>(
            "plane.expected_normal", std::vector<double>{0.0, 0.0, 1.0});
        if (expected_normal_param.size() == 3) {
            expected_normal_ = Eigen::Vector3f(
                static_cast<float>(expected_normal_param[0]),
                static_cast<float>(expected_normal_param[1]),
                static_cast<float>(expected_normal_param[2])).normalized();
        }
        plane_max_normal_angle_deg_ = this->declare_parameter<double>("plane.max_normal_angle_deg", 15.0);
        plane_min_height_m_ = this->declare_parameter<double>("plane.min_height_m", 0.3);
        plane_max_height_m_ = this->declare_parameter<double>("plane.max_height_m", 1.3);
        plane_min_area_m2_ = this->declare_parameter<double>("plane.min_area_m2", 0.08);
        plane_max_candidates_ = this->declare_parameter<int>("plane.max_candidates", 4);
        // Robust footprint (percentile-trimmed extents + outward margin).
        plane_footprint_percentile_ = this->declare_parameter<double>("plane.footprint_trim_percentile", 2.0);
        plane_footprint_outward_margin_m_ = this->declare_parameter<double>("plane.footprint_outward_margin_m", 0.02);
        // Candidate-scoring weights (Section 5 "Candidate scoring" bullets).
        score_w_normal_ = this->declare_parameter<double>("plane.score_weights.normal_alignment", 1.0);
        score_w_inliers_ = this->declare_parameter<double>("plane.score_weights.inlier_count", 1.0);
        score_w_area_ = this->declare_parameter<double>("plane.score_weights.area", 1.0);
        score_w_height_ = this->declare_parameter<double>("plane.score_weights.height_plausibility", 0.5);
        score_w_distance_ = this->declare_parameter<double>("plane.score_weights.distance_from_robot", 0.5);
        score_w_temporal_ = this->declare_parameter<double>("plane.score_weights.temporal_consistency", 1.0);

        // --- Phase 2, Section 6: above-plane object filtering. -------------
        objects_min_height_above_plane_m_ = this->declare_parameter<double>("objects.min_height_above_plane_m", 0.008);
        objects_max_height_above_plane_m_ = this->declare_parameter<double>("objects.max_height_above_plane_m", 0.50);
        objects_footprint_margin_m_ = this->declare_parameter<double>("objects.footprint_margin_m", 0.03);

        // --- Phase 2, Section 7: clustering (brief's recommended defaults). -
        cluster_tolerance_ = this->declare_parameter<double>("clustering.tolerance_m", 0.02);
        cluster_min_points_ = this->declare_parameter<int>("clustering.min_points", 30);
        cluster_max_points_ = this->declare_parameter<int>("clustering.max_points", 100000);

        // --- Phase 3 tracking parameters (replaces Phase 1 minimal set). ----
        matching_distance_threshold_ = static_cast<float>(
            this->declare_parameter<double>("tracking.assignment_position_gate_m", 0.12));
        max_unseen_frames_ = this->declare_parameter<int>("tracking.max_missed_frames", 10);
        max_unseen_seconds_ = this->declare_parameter<double>("tracking.max_missed_seconds", 1.0);
        confirmation_hits_ = this->declare_parameter<int>("tracking.confirmation_hits", 3);
        position_alpha_ = static_cast<float>(
            this->declare_parameter<double>("tracking.position_ema_alpha", 0.3));
        dimension_alpha_ = static_cast<float>(
            this->declare_parameter<double>("tracking.dimension_ema_alpha", 0.3));
        orientation_degeneracy_threshold_ = static_cast<float>(
            this->declare_parameter<double>("tracking.orientation_degeneracy_threshold", 0.15));
        velocity_alpha_ = static_cast<float>(
            this->declare_parameter<double>("tracking.velocity_ema_alpha", 0.2));

        max_cloud_timeout_s_ = this->declare_parameter<double>("watchdog.max_cloud_timeout_s", 3.0);
        watchdog_check_rate_hz_ = this->declare_parameter<double>("watchdog.check_rate_hz", 2.0);

        cloud_subscriber_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
            cloud_topic_, 
            rclcpp::SensorDataQoS(),
            std::bind(&TabletopPerceptionNode::cloudCallback, this, std::placeholders::_1)
        );
        integration_enabled_topic_ = this->declare_parameter<std::string>(
            "active_observation.integration_enabled_topic",
            "/perception/integration_enabled");
        integration_gate_lease_s_ = this->declare_parameter<double>(
            "active_observation.integration_gate_lease_s", 1.0);
        integration_enabled_subscriber_ = this->create_subscription<std_msgs::msg::Bool>(
            integration_enabled_topic_, 10,
            [this](const std_msgs::msg::Bool::SharedPtr msg) {
                integration_enabled_ = msg->data;
                integration_gate_last_update_ = std::chrono::steady_clock::now();
            });

        table_publisher_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("perception/table_cloud", 10);
        objects_publisher_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("perception/objects_cloud", 10);
        bbox_publisher_ = this->create_publisher<visualization_msgs::msg::MarkerArray>("perception/bounding_boxes", 10);
        target_pose_publisher_ = this->create_publisher<geometry_msgs::msg::PoseStamped>("perception/target_pose", 10);
        table_pose_publisher_ = this->create_publisher<geometry_msgs::msg::PoseStamped>("perception/table_pose", 10);

        // --- Phase 4: PerceivedScene publishers + RequestSnapshot service. ---
        tracked_scene_publisher_ = this->create_publisher<triago_perception_msgs::msg::PerceivedScene>(
            "perception/tracked_scene", 10);
        // world_snapshot uses transient-local + reliable QoS so late-joining
        // subscribers immediately get the last converged scene.
        rclcpp::QoS snapshot_qos(1);
        snapshot_qos.transient_local();
        snapshot_qos.reliable();
        world_snapshot_publisher_ = this->create_publisher<triago_perception_msgs::msg::PerceivedScene>(
            "perception/world_snapshot", snapshot_qos);
        request_snapshot_service_ = this->create_service<triago_perception_msgs::srv::RequestSnapshot>(
            "perception/request_snapshot",
            std::bind(&TabletopPerceptionNode::handleRequestSnapshot, this,
                      std::placeholders::_1, std::placeholders::_2));

        // Convergence parameters (Section 13 of the brief).
        convergence_enabled_ = this->declare_parameter<bool>("convergence.enabled", true);
        convergence_min_confidence_ = this->declare_parameter<double>("convergence.min_object_confidence", 0.60);
        convergence_max_position_drift_m_ = this->declare_parameter<double>("convergence.max_position_drift_m", 0.01);
        convergence_max_dimension_drift_m_ = this->declare_parameter<double>("convergence.max_dimension_drift_m", 0.01);
        convergence_stable_frames_required_ = this->declare_parameter<int>("convergence.stable_frames_required", 5);
        convergence_max_cloud_age_s_ = this->declare_parameter<double>("convergence.max_cloud_age_s", 3.0);

        // --- Cloud watchdog (Section 16 of the brief, minimal Phase-1 form). ---
        scene_stale_publisher_ = this->create_publisher<std_msgs::msg::Bool>("perception/scene_stale", 10);
        double watchdog_period_s = 1.0 / std::max(0.1, watchdog_check_rate_hz_);
        watchdog_timer_ = this->create_wall_timer(
            std::chrono::duration<double>(watchdog_period_s),
            std::bind(&TabletopPerceptionNode::checkStaleness, this));

        RCLCPP_INFO(this->get_logger(),
            "Cloud watchdog active: publishing 'perception/scene_stale' every %.2fs "
            "(timeout=%.2fs).", watchdog_period_s, max_cloud_timeout_s_);

        // --- One-shot multi-source guard (Section 1.4 of the brief). --------
        multi_source_check_timer_ = this->create_wall_timer(
            std::chrono::seconds(2),
            std::bind(&TabletopPerceptionNode::checkMultiplePublishers, this));

        RCLCPP_INFO(this->get_logger(),
            "Tabletop Perception Node initialized (Phase 2: preprocessing + constrained "
            "support-plane detection). cloud_topic='%s', target_frame='%s'.",
            cloud_topic_.c_str(), target_frame_.c_str());
    }

private:
    // ============================================================
    // Parameters
    // ============================================================
    std::string target_frame_;
    std::string cloud_topic_;

    // Preprocessing (Section 3). No robot self-filter stage: /filtered_cloud
    // (this node's input) is already produced with robot self-points
    // removed upstream.
    double range_min_m_ = 0.25;
    double range_max_m_ = 2.5;
    bool workspace_enabled_ = true;
    double workspace_min_x_ = 0.2, workspace_max_x_ = 1.8;
    double workspace_min_y_ = -1.0, workspace_max_y_ = 1.0;
    double workspace_min_z_ = 0.05, workspace_max_z_ = 1.8;
    bool voxel_enabled_ = true;
    double voxel_leaf_size_m_ = 0.005;
    bool outlier_enabled_ = true;
    int outlier_mean_k_ = 20;
    double outlier_stddev_mult_ = 1.0;

    // Support-plane detection (Section 5)
    int plane_max_iterations_ = 200;
    double plane_distance_threshold_ = 0.01;
    int plane_min_inlier_count_ = 200;
    double plane_min_inlier_ratio_ = 0.08;
    Eigen::Vector3f expected_normal_ = Eigen::Vector3f(0.0f, 0.0f, 1.0f);
    double plane_max_normal_angle_deg_ = 15.0;
    double plane_min_height_m_ = 0.3;
    double plane_max_height_m_ = 1.3;
    double plane_min_area_m2_ = 0.08;
    int plane_max_candidates_ = 4;
    double plane_footprint_percentile_ = 2.0;
    double plane_footprint_outward_margin_m_ = 0.02;
    double score_w_normal_ = 1.0, score_w_inliers_ = 1.0, score_w_area_ = 1.0;
    double score_w_height_ = 0.5, score_w_distance_ = 0.5, score_w_temporal_ = 1.0;

    // Above-plane object filtering (Section 6)
    double objects_min_height_above_plane_m_ = 0.008;
    double objects_max_height_above_plane_m_ = 0.50;
    double objects_footprint_margin_m_ = 0.03;

    // Clustering (Section 7)
    double cluster_tolerance_ = 0.02;
    int cluster_min_points_ = 30;
    int cluster_max_points_ = 100000;

    // Tracking (Phase 3)
    std::vector<TrackedObject> tracked_objects_;
    int next_marker_id_ = 10;
    int max_unseen_frames_ = 10;
    double max_unseen_seconds_ = 1.0;
    float matching_distance_threshold_ = 0.12f;
    int confirmation_hits_ = 3;
    float position_alpha_ = 0.3f;   // EMA smoothing for object centres
    float dimension_alpha_ = 0.3f;  // EMA smoothing for dimensions
    float orientation_degeneracy_threshold_ = 0.15f; // |length-width|/max(l,w) below this -> yaw unobservable
    float velocity_alpha_ = 0.2f;   // EMA smoothing for velocity estimation
    double prev_cloud_time_s_ = 0.0; // For dt computation between frames

    // --- Phase 4: convergence state ---
    bool convergence_enabled_ = true;
    double convergence_min_confidence_ = 0.60;
    double convergence_max_position_drift_m_ = 0.01;
    double convergence_max_dimension_drift_m_ = 0.01;
    int convergence_stable_frames_required_ = 5;
    double convergence_max_cloud_age_s_ = 3.0;
    int convergence_stable_frame_count_ = 0;
    bool scene_converged_ = false;
    uint64_t scene_version_ = 0;
    // Snapshot of positions/dims from last frame, used to detect drift.
    std::vector<std::pair<int, Eigen::Vector3f>> prev_positions_; // track_id -> position
    std::vector<std::pair<int, Eigen::Vector3f>> prev_dimensions_; // track_id -> dimensions

    // Watchdog state
    double max_cloud_timeout_s_ = 3.0;
    double watchdog_check_rate_hz_ = 2.0;
    bool received_any_cloud_ = false;
    bool was_stale_ = false;
    rclcpp::Time last_cloud_time_;
    bool integration_enabled_ = true;
    std::string integration_enabled_topic_;
    double integration_gate_lease_s_ = 1.0;
    std::chrono::steady_clock::time_point integration_gate_last_update_ =
        std::chrono::steady_clock::now();

    // Previous accepted support-surface state, used for the "temporal
    // consistency" scoring bonus (Section 5) and to keep the in-plane (u,v)
    // footprint basis from spinning arbitrarily frame-to-frame.
    bool has_previous_plane_ = false;
    Eigen::Vector3f prev_plane_normal_ = Eigen::Vector3f(0.0f, 0.0f, 1.0f);
    Eigen::Vector3f prev_plane_centroid_ = Eigen::Vector3f::Zero();
    Eigen::Vector3f prev_plane_u_axis_ = Eigen::Vector3f::UnitX();

    static std::string trackNamespace(const TrackedObject& obj)
    {
        return (obj.is_obstacle ? "obstacle_" : "target_") + std::to_string(obj.id);
    }

    // ============================================================
    // Watchdog / multi-source guard (Phase 1, unchanged)
    // ============================================================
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
        multi_source_check_timer_->cancel();
    }

    void handleRequestSnapshot(
        const std::shared_ptr<triago_perception_msgs::srv::RequestSnapshot::Request> /*request*/,
        std::shared_ptr<triago_perception_msgs::srv::RequestSnapshot::Response> response)
    {
        // Reset convergence state so the pipeline re-acquires a fresh snapshot.
        convergence_stable_frame_count_ = 0;
        scene_converged_ = false;
        response->accepted = true;
        response->message = "Convergence reset. Pipeline will re-converge and publish a new world_snapshot.";
        RCLCPP_INFO(this->get_logger(), "RequestSnapshot service called: convergence reset.");
    }

    // Build a PerceivedScene message from the current tracked_objects_ state.
    triago_perception_msgs::msg::PerceivedScene buildPerceivedScene(
        const std_msgs::msg::Header& header, bool converged, bool stale,
        float table_surface_z, const std::optional<PlaneCandidate>& accepted_plane)
    {
        triago_perception_msgs::msg::PerceivedScene scene;
        scene.header = header;
        scene.scene_version = scene_version_;
        scene.converged = converged;
        scene.stale = stale;
        scene.source = "rgbd";

        // Support surface
        if (accepted_plane.has_value()) {
            triago_perception_msgs::msg::SupportSurface surf;
            surf.surface_id = "table_0";
            const auto& c = accepted_plane->coefficients->values;
            surf.plane_coefficients = {c[0], c[1], c[2], c[3]};
            surf.centroid.x = accepted_plane->centroid.x();
            surf.centroid.y = accepted_plane->centroid.y();
            surf.centroid.z = accepted_plane->centroid.z();
            surf.normal.x = accepted_plane->normal_up.x();
            surf.normal.y = accepted_plane->normal_up.y();
            surf.normal.z = accepted_plane->normal_up.z();
            surf.surface_height_m = table_surface_z;
            surf.confidence = 1.0; // TODO: real surface confidence in Phase 5+
            scene.surfaces.push_back(surf);
        }

        // Objects
        for (const auto& trk : tracked_objects_) {
            if (trk.state == TrackState::DELETED) continue;
            triago_perception_msgs::msg::PerceivedObject obj;
            obj.object_id = trackNamespace(trk);
            obj.track_id = static_cast<uint32_t>(trk.id);
            obj.role = trk.is_obstacle
                ? triago_perception_msgs::msg::PerceivedObject::ROLE_OBSTACLE
                : triago_perception_msgs::msg::PerceivedObject::ROLE_GRASPABLE;
            obj.shape_type = triago_perception_msgs::msg::PerceivedObject::SHAPE_BOX; // TODO: Phase 5 shape estimators
            obj.pose.position.x = trk.position.x();
            obj.pose.position.y = trk.position.y();
            obj.pose.position.z = trk.position.z();
            obj.pose.orientation.x = trk.orientation.x();
            obj.pose.orientation.y = trk.orientation.y();
            obj.pose.orientation.z = trk.orientation.z();
            obj.pose.orientation.w = trk.orientation.w();
            obj.velocity.linear.x = trk.velocity.x();
            obj.velocity.linear.y = trk.velocity.y();
            obj.velocity.linear.z = trk.velocity.z();
            obj.dimensions = {
                static_cast<double>(trk.dimensions.x()),
                static_cast<double>(trk.dimensions.y()),
                static_cast<double>(trk.dimensions.z())};
            obj.confidence = trk.confidence;
            // Dimension variance
            obj.dimension_variance = {
                static_cast<double>(trk.dimensions_variance.x()),
                static_cast<double>(trk.dimensions_variance.y()),
                static_cast<double>(trk.dimensions_variance.z())};
            obj.last_seen.sec = static_cast<int32_t>(trk.last_seen_time_s);
            obj.last_seen.nanosec = static_cast<uint32_t>(
                (trk.last_seen_time_s - std::floor(trk.last_seen_time_s)) * 1e9);
            switch (trk.state) {
                case TrackState::TENTATIVE: obj.lifecycle_state = triago_perception_msgs::msg::PerceivedObject::STATE_TENTATIVE; break;
                case TrackState::CONFIRMED: obj.lifecycle_state = triago_perception_msgs::msg::PerceivedObject::STATE_CONFIRMED; break;
                case TrackState::OCCLUDED:  obj.lifecycle_state = triago_perception_msgs::msg::PerceivedObject::STATE_OCCLUDED; break;
                case TrackState::STALE:     obj.lifecycle_state = triago_perception_msgs::msg::PerceivedObject::STATE_STALE; break;
                default: break;
            }
            scene.objects.push_back(obj);
        }
        return scene;
    }

    // Evaluate convergence criteria (Section 13 of the brief).
    bool evaluateConvergence(double now_s)
    {
        if (!convergence_enabled_) return false;
        if (!received_any_cloud_) return false;

        // Cloud must be current.
        double cloud_age = now_s - prev_cloud_time_s_;
        if (cloud_age > convergence_max_cloud_age_s_) {
            convergence_stable_frame_count_ = 0;
            return false;
        }

        // All confirmed tracks must meet confidence threshold.
        bool all_confident = true;
        for (const auto& trk : tracked_objects_) {
            if (trk.state != TrackState::CONFIRMED) continue;
            if (trk.confidence < convergence_min_confidence_) {
                all_confident = false;
                break;
            }
        }
        if (!all_confident) {
            convergence_stable_frame_count_ = 0;
            return false;
        }

        // Check position and dimension drift against previous frame.
        bool stable = true;
        for (const auto& trk : tracked_objects_) {
            if (trk.state != TrackState::CONFIRMED) continue;
            // Find this track in previous state
            for (const auto& pp : prev_positions_) {
                if (pp.first == trk.id) {
                    float pos_drift = (trk.position - pp.second).norm();
                    if (pos_drift > convergence_max_position_drift_m_) {
                        stable = false;
                        break;
                    }
                }
            }
            if (!stable) break;
            for (const auto& pd : prev_dimensions_) {
                if (pd.first == trk.id) {
                    float dim_drift = (trk.dimensions - pd.second).norm();
                    if (dim_drift > convergence_max_dimension_drift_m_) {
                        stable = false;
                        break;
                    }
                }
            }
            if (!stable) break;
        }

        if (stable) {
            convergence_stable_frame_count_++;
        } else {
            convergence_stable_frame_count_ = 0;
        }

        // Save current state for next frame's drift check.
        prev_positions_.clear();
        prev_dimensions_.clear();
        for (const auto& trk : tracked_objects_) {
            if (trk.state == TrackState::CONFIRMED) {
                prev_positions_.push_back({trk.id, trk.position});
                prev_dimensions_.push_back({trk.id, trk.dimensions});
            }
        }

        return convergence_stable_frame_count_ >= convergence_stable_frames_required_;
    }

    // ============================================================
    // Phase 2, Section 3: preprocessing pipeline
    // ============================================================
    //
    // Order (per the brief, minus the robot self-filter stage):
    //   PointCloud2 -> remove NaN/Inf -> range filter
    //   -> configurable workspace crop -> voxel downsample
    //   -> optional statistical outlier removal -> support-plane detection
    //
    // No robot self-filter stage: /filtered_cloud (this node's input topic)
    // is already produced upstream with robot self-points removed, so a
    // second self-filter here would be redundant (see Section 4 of the
    // brief for the recommended approaches if that upstream guarantee ever
    // changes).
    //
    // NaN/Inf removal and range filtering are folded into a single
    // point-by-point pass for efficiency (both are cheap, independent
    // per-point predicates); this is logically equivalent to running them as
    // two separate stages, and each remains individually configurable via
    // its own parameters.
    pcl::PointCloud<pcl::PointXYZ>::Ptr preprocessCloud(
        const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud_in,
        const Eigen::Vector3f& sensor_origin,
        const rclcpp::Time& stamp)
    {
        (void)stamp; // Reserved for future preprocessing stages needing TF at this exact time.

        pcl::PointCloud<pcl::PointXYZ>::Ptr filtered(new pcl::PointCloud<pcl::PointXYZ>());
        filtered->points.reserve(cloud_in->points.size());
        float range_min_sq = static_cast<float>(range_min_m_ * range_min_m_);
        float range_max_sq = static_cast<float>(range_max_m_ * range_max_m_);

        for (const auto& p : cloud_in->points) {
            // 1. Remove NaN/Inf.
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
                continue;
            }

            // 2. Range filter (radial distance from the sensor origin, not
            // from the target frame's origin).
            float dx = p.x - sensor_origin.x();
            float dy = p.y - sensor_origin.y();
            float dz = p.z - sensor_origin.z();
            float range_sq = dx * dx + dy * dy + dz * dz;
            if (range_sq < range_min_sq || range_sq > range_max_sq) {
                continue;
            }

            filtered->points.push_back(p);
        }
        filtered->width = filtered->points.size();
        filtered->height = 1;
        filtered->is_dense = true;

        // 3. Configurable workspace crop.
        if (workspace_enabled_) {
            pcl::CropBox<pcl::PointXYZ> crop;
            crop.setInputCloud(filtered);
            crop.setMin(Eigen::Vector4f(
                static_cast<float>(workspace_min_x_), static_cast<float>(workspace_min_y_),
                static_cast<float>(workspace_min_z_), 1.0f));
            crop.setMax(Eigen::Vector4f(
                static_cast<float>(workspace_max_x_), static_cast<float>(workspace_max_y_),
                static_cast<float>(workspace_max_z_), 1.0f));
            pcl::PointCloud<pcl::PointXYZ>::Ptr cropped(new pcl::PointCloud<pcl::PointXYZ>());
            crop.filter(*cropped);
            filtered = cropped;
        }

        // 4. Voxel downsample.
        if (voxel_enabled_ && !filtered->points.empty()) {
            pcl::VoxelGrid<pcl::PointXYZ> voxel;
            voxel.setInputCloud(filtered);
            float leaf = static_cast<float>(voxel_leaf_size_m_);
            voxel.setLeafSize(leaf, leaf, leaf);
            pcl::PointCloud<pcl::PointXYZ>::Ptr downsampled(new pcl::PointCloud<pcl::PointXYZ>());
            voxel.filter(*downsampled);
            filtered = downsampled;
        }

        // 5. Optional statistical outlier removal.
        if (outlier_enabled_ && static_cast<int>(filtered->points.size()) > outlier_mean_k_) {
            pcl::StatisticalOutlierRemoval<pcl::PointXYZ> sor;
            sor.setInputCloud(filtered);
            sor.setMeanK(outlier_mean_k_);
            sor.setStddevMulThresh(static_cast<float>(outlier_stddev_mult_));
            pcl::PointCloud<pcl::PointXYZ>::Ptr denoised(new pcl::PointCloud<pcl::PointXYZ>());
            sor.filter(*denoised);
            filtered = denoised;
        }

        return filtered;
    }

    // ============================================================
    // Phase 2, Section 5: constrained, scored support-plane detection
    // ============================================================
    //
    // Replaces the Phase-1 single-shot "biggest plane wins" RANSAC with an
    // iterative search over up to plane_max_candidates_ planes, each scored
    // against normal alignment, inlier count/ratio, footprint area, height
    // plausibility, distance from the robot, and temporal consistency with
    // the previously accepted surface. The highest-scoring candidate that
    // passes all hard gates is selected; candidates that fail any gate are
    // rejected (with a logged reason) but are NOT permanently removed from
    // consideration for the final "objects" cloud -- only the WINNING
    // candidate's inliers are excised from the cloud handed to clustering
    // (see cloudCallback). This means a rejected large plane (e.g. a wall)
    // does not silently vanish; its points remain and are later classified
    // as "unassociated" by the above-plane footprint test in Section 6.
    //
    // NOTE on "area": Section 5 also suggests using a convex hull for the
    // robust table footprint. This implementation approximates footprint
    // area, for GATING/SCORING purposes only, as the axis-aligned-in-plane
    // bounding rectangle of a candidate's inliers (cheap, no extra PCL
    // surface-module dependency). The FINAL accepted plane's footprint (used
    // for object association) additionally applies percentile-trimming
    // (see computeRobustFootprint()), which is the specific robustness
    // improvement the brief calls out ("Do not use raw min/max of plane
    // inliers"). A true convex-hull polygon footprint is a reasonable future
    // refinement if the rectangle approximation proves too permissive/tight
    // in practice.
    std::optional<PlaneCandidate> findSupportSurface(
        const pcl::PointCloud<pcl::PointXYZ>::Ptr& preprocessed_cloud,
        std::vector<PlaneCandidate>* all_candidates_out = nullptr)
    {
        if (preprocessed_cloud->points.empty()) {
            return std::nullopt;
        }

        pcl::PointCloud<pcl::PointXYZ>::Ptr working_cloud(
            new pcl::PointCloud<pcl::PointXYZ>(*preprocessed_cloud));
        const int total_points = static_cast<int>(preprocessed_cloud->points.size());

        std::optional<PlaneCandidate> best;

        for (int candidate_idx = 0; candidate_idx < plane_max_candidates_; ++candidate_idx) {
            if (static_cast<int>(working_cloud->points.size()) < std::max(30, plane_min_inlier_count_ / 4)) {
                break; // Not enough points left to plausibly find another plane.
            }

            pcl::ModelCoefficients::Ptr coefficients(new pcl::ModelCoefficients());
            pcl::PointIndices::Ptr inliers(new pcl::PointIndices());

            pcl::SACSegmentation<pcl::PointXYZ> seg;
            seg.setOptimizeCoefficients(true);
            seg.setModelType(pcl::SACMODEL_PLANE);
            seg.setMethodType(pcl::SAC_RANSAC);
            seg.setMaxIterations(plane_max_iterations_);
            seg.setDistanceThreshold(plane_distance_threshold_);
            seg.setInputCloud(working_cloud);
            seg.segment(*inliers, *coefficients);

            if (inliers->indices.empty()) {
                break;
            }

            PlaneCandidate cand;
            cand.coefficients = coefficients;
            cand.inlier_count = static_cast<int>(inliers->indices.size());
            cand.inlier_ratio = total_points > 0
                ? static_cast<float>(cand.inlier_count) / static_cast<float>(total_points) : 0.0f;

            Eigen::Vector3f raw_normal(
                static_cast<float>(coefficients->values[0]),
                static_cast<float>(coefficients->values[1]),
                static_cast<float>(coefficients->values[2]));
            if (raw_normal.norm() < 1e-6f) {
                // Degenerate plane fit; discard and keep searching.
                pcl::ExtractIndices<pcl::PointXYZ> extract;
                extract.setInputCloud(working_cloud);
                extract.setIndices(inliers);
                extract.setNegative(true);
                pcl::PointCloud<pcl::PointXYZ>::Ptr remainder(new pcl::PointCloud<pcl::PointXYZ>());
                extract.filter(*remainder);
                working_cloud = remainder;
                continue;
            }
            raw_normal.normalize();
            // Orient the normal to agree with expected_normal so "height" and
            // "up" are consistently signed regardless of which side RANSAC
            // happened to fit.
            cand.normal_up = (raw_normal.dot(expected_normal_) < 0.0f) ? -raw_normal : raw_normal;
            cand.normal_angle_deg = std::acos(
                std::clamp(cand.normal_up.dot(expected_normal_), -1.0f, 1.0f)) * 180.0f / kPi;

            // Extract inlier sub-cloud for centroid/height/area computation.
            pcl::PointCloud<pcl::PointXYZ>::Ptr inlier_cloud(new pcl::PointCloud<pcl::PointXYZ>());
            pcl::ExtractIndices<pcl::PointXYZ> extract_pos;
            extract_pos.setInputCloud(working_cloud);
            extract_pos.setIndices(inliers);
            extract_pos.setNegative(false);
            extract_pos.filter(*inlier_cloud);

            Eigen::Vector4f centroid4;
            pcl::compute3DCentroid(*inlier_cloud, centroid4);
            cand.centroid = centroid4.head<3>();

            buildPlaneBasis(cand.normal_up, cand.centroid, &cand.u_axis, &cand.v_axis);
            float min_u = 1e9f, max_u = -1e9f, min_v = 1e9f, max_v = -1e9f;
            for (const auto& p : inlier_cloud->points) {
                Eigen::Vector3f rel(p.x - cand.centroid.x(), p.y - cand.centroid.y(), p.z - cand.centroid.z());
                float u = rel.dot(cand.u_axis);
                float v = rel.dot(cand.v_axis);
                min_u = std::min(min_u, u); max_u = std::max(max_u, u);
                min_v = std::min(min_v, v); max_v = std::max(max_v, v);
            }
            cand.rectangle_area_m2 = std::max(0.0f, max_u - min_u) * std::max(0.0f, max_v - min_v);

            // --- Hard gates (Section 5 "Required plane constraints"). -----
            std::vector<std::string> reasons;
            if (cand.normal_angle_deg > plane_max_normal_angle_deg_) {
                reasons.push_back("normal_angle");
            }
            if (cand.inlier_count < plane_min_inlier_count_) {
                reasons.push_back("min_inlier_count");
            }
            if (cand.inlier_ratio < plane_min_inlier_ratio_) {
                reasons.push_back("min_inlier_ratio");
            }
            if (cand.centroid.z() < plane_min_height_m_ || cand.centroid.z() > plane_max_height_m_) {
                reasons.push_back("height_range");
            }
            if (cand.rectangle_area_m2 < plane_min_area_m2_) {
                reasons.push_back("min_area");
            }
            cand.passed_gate = reasons.empty();
            if (!reasons.empty()) {
                cand.rejection_reason = std::accumulate(
                    std::next(reasons.begin()), reasons.end(), reasons.front(),
                    [](std::string a, const std::string& b) { return a + "," + b; });
            }

            // --- Candidate scoring (only meaningful for gated-pass
            // candidates, but computed unconditionally for diagnostics). ---
            float score_normal = 1.0f - std::clamp(
                cand.normal_angle_deg / static_cast<float>(std::max(1.0, plane_max_normal_angle_deg_)), 0.0f, 1.0f);
            float score_inliers = std::clamp(cand.inlier_ratio / 0.5f, 0.0f, 1.0f); // saturate at 50% coverage
            float score_area = std::clamp(cand.rectangle_area_m2 / 1.0f, 0.0f, 1.0f); // saturate at 1 m^2
            float height_mid = static_cast<float>((plane_min_height_m_ + plane_max_height_m_) / 2.0);
            float height_half_range = static_cast<float>(std::max(1e-3, (plane_max_height_m_ - plane_min_height_m_) / 2.0));
            float score_height = 1.0f - std::clamp(std::abs(cand.centroid.z() - height_mid) / height_half_range, 0.0f, 1.0f);
            float score_distance = 1.0f / (1.0f + cand.centroid.norm());
            float score_temporal = 0.0f;
            if (has_previous_plane_) {
                float normal_dot = std::clamp(cand.normal_up.dot(prev_plane_normal_), -1.0f, 1.0f);
                float centroid_dist = (cand.centroid - prev_plane_centroid_).norm();
                score_temporal = std::clamp(normal_dot, 0.0f, 1.0f) * std::clamp(1.0f - centroid_dist / 0.5f, 0.0f, 1.0f);
            }
            cand.score = static_cast<float>(score_w_normal_) * score_normal
                + static_cast<float>(score_w_inliers_) * score_inliers
                + static_cast<float>(score_w_area_) * score_area
                + static_cast<float>(score_w_height_) * score_height
                + static_cast<float>(score_w_distance_) * score_distance
                + static_cast<float>(score_w_temporal_) * score_temporal;

            if (cand.passed_gate && (!best.has_value() || cand.score > best->score)) {
                best = cand;
            } else if (!cand.passed_gate) {
                RCLCPP_DEBUG(this->get_logger(),
                    "Plane candidate #%d rejected (inliers=%d, ratio=%.3f, angle=%.1fdeg, "
                    "height=%.2fm, area=%.3fm^2): %s",
                    candidate_idx, cand.inlier_count, cand.inlier_ratio, cand.normal_angle_deg,
                    cand.centroid.z(), cand.rectangle_area_m2, cand.rejection_reason.c_str());
            }
            if (all_candidates_out) {
                all_candidates_out->push_back(cand);
            }

            // Remove this candidate's inliers from the search cloud so the
            // next iteration can find the next-largest plane underneath.
            pcl::ExtractIndices<pcl::PointXYZ> extract_neg;
            extract_neg.setInputCloud(working_cloud);
            extract_neg.setIndices(inliers);
            extract_neg.setNegative(true);
            pcl::PointCloud<pcl::PointXYZ>::Ptr remainder(new pcl::PointCloud<pcl::PointXYZ>());
            extract_neg.filter(*remainder);
            working_cloud = remainder;
        }

        return best;
    }

    // Builds a stable, orthonormal in-plane (u, v) basis for a plane with the
    // given "up" normal. If the previous accepted plane's normal is close to
    // this one, reuses (a re-projected version of) its u_axis so the
    // table-footprint orientation does not spin arbitrarily frame-to-frame
    // (this doubles as part of the "temporal consistency" spirit of Section 5,
    // applied to the footprint basis rather than just the score).
    void buildPlaneBasis(const Eigen::Vector3f& normal_up, const Eigen::Vector3f& centroid,
                          Eigen::Vector3f* u_axis, Eigen::Vector3f* v_axis)
    {
        (void)centroid;
        if (has_previous_plane_ && normal_up.dot(prev_plane_normal_) > 0.99f) {
            // Re-orthogonalize the previous u_axis against the new normal.
            Eigen::Vector3f u = prev_plane_u_axis_ - normal_up * normal_up.dot(prev_plane_u_axis_);
            if (u.norm() > 1e-6f) {
                *u_axis = u.normalized();
                *v_axis = normal_up.cross(*u_axis).normalized();
                return;
            }
        }
        Eigen::Vector3f reference = (std::abs(normal_up.x()) < 0.9f)
            ? Eigen::Vector3f::UnitX() : Eigen::Vector3f::UnitY();
        *u_axis = normal_up.cross(reference).normalized();
        *v_axis = normal_up.cross(*u_axis).normalized();
    }

    // Robust footprint half-extents along (u, v), using percentile-trimmed
    // extents rather than raw min/max (Section 5: "Do not use raw min/max of
    // plane inliers"), plus a conservative outward margin.
    void computeRobustFootprint(
        const pcl::PointCloud<pcl::PointXYZ>::Ptr& table_cloud,
        const Eigen::Vector3f& centroid, const Eigen::Vector3f& u_axis, const Eigen::Vector3f& v_axis,
        float* half_extent_u, float* half_extent_v)
    {
        std::vector<float> u_vals, v_vals;
        u_vals.reserve(table_cloud->points.size());
        v_vals.reserve(table_cloud->points.size());
        for (const auto& p : table_cloud->points) {
            Eigen::Vector3f rel(p.x - centroid.x(), p.y - centroid.y(), p.z - centroid.z());
            u_vals.push_back(rel.dot(u_axis));
            v_vals.push_back(rel.dot(v_axis));
        }
        float lo_u = percentile(u_vals, static_cast<float>(plane_footprint_percentile_));
        float hi_u = percentile(u_vals, static_cast<float>(100.0 - plane_footprint_percentile_));
        float lo_v = percentile(v_vals, static_cast<float>(plane_footprint_percentile_));
        float hi_v = percentile(v_vals, static_cast<float>(100.0 - plane_footprint_percentile_));
        float margin = static_cast<float>(plane_footprint_outward_margin_m_);
        *half_extent_u = std::max(0.0f, (hi_u - lo_u) / 2.0f) + margin;
        *half_extent_v = std::max(0.0f, (hi_v - lo_v) / 2.0f) + margin;
    }

    static float percentile(std::vector<float> values, float pct)
    {
        if (values.empty()) return 0.0f;
        std::sort(values.begin(), values.end());
        float rank = (pct / 100.0f) * static_cast<float>(values.size() - 1);
        size_t lo = static_cast<size_t>(std::floor(rank));
        size_t hi = static_cast<size_t>(std::ceil(rank));
        if (hi >= values.size()) hi = values.size() - 1;
        float frac = rank - static_cast<float>(lo);
        return values[lo] + frac * (values[hi] - values[lo]);
    }

    // ============================================================
    // Main callback
    // ============================================================
    void cloudCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
    {
        received_any_cloud_ = true;
        last_cloud_time_ = this->now();

        // Active observation must never integrate a cloud while the camera is
        // moving.  Keep the transport watchdog alive, but leave the table,
        // object tracks and convergence state untouched until the explorer
        // reports that the camera has reached and settled at a viewpoint.
        if (!integration_enabled_) {
            const double gate_age_s = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - integration_gate_last_update_).count();
            if (gate_age_s <= integration_gate_lease_s_) {
                return;
            }
            integration_enabled_ = true;
            RCLCPP_WARN(this->get_logger(),
                "Active-observation integration gate lease expired after %.2fs; "
                "re-enabling perception updates because the explorer heartbeat stopped.",
                gate_age_s);
        }

        sensor_msgs::msg::PointCloud2 transformed_msg;
        geometry_msgs::msg::TransformStamped transform;
        try {
            transform = tf_buffer_->lookupTransform(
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

        pcl::PointCloud<pcl::PointXYZ>::Ptr raw_cloud(new pcl::PointCloud<pcl::PointXYZ>());
        pcl::fromROSMsg(transformed_msg, *raw_cloud);

        Eigen::Vector3f sensor_origin(
            static_cast<float>(transform.transform.translation.x),
            static_cast<float>(transform.transform.translation.y),
            static_cast<float>(transform.transform.translation.z));

        // --- Phase 2, Section 3: preprocessing pipeline. --------------------
        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud = preprocessCloud(
            raw_cloud, sensor_origin, transformed_msg.header.stamp);

        if (cloud->points.empty()) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                "Preprocessed cloud is empty (check range/workspace/self-filter parameters).");
            return;
        }

        // --- Phase 2, Section 5: constrained, scored support-plane search. -
        std::optional<PlaneCandidate> accepted = findSupportSurface(cloud);
        if (!accepted.has_value()) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                "No support surface found meeting the configured constraints "
                "(normal/height/area/inlier gates). Table not found.");
            return;
        }
        PlaneCandidate& plane = *accepted;

        // Recompute the winning plane's inliers against the ORIGINAL
        // preprocessed cloud (not the scratch "working_cloud" used during
        // the multi-candidate search) via a simple distance-to-plane
        // threshold. This keeps index bookkeeping simple and correct: the
        // search loop's iterative inlier removal is purely a mechanism for
        // finding successively smaller planes, not a permanent deletion.
        const auto& c = plane.coefficients->values;
        Eigen::Vector3f raw_normal(c[0], c[1], c[2]);
        float raw_norm = raw_normal.norm();
        pcl::PointIndices::Ptr table_inliers(new pcl::PointIndices());
        table_inliers->indices.reserve(cloud->points.size());
        for (size_t i = 0; i < cloud->points.size(); ++i) {
            const auto& p = cloud->points[i];
            float signed_d = (raw_normal.x() * p.x + raw_normal.y() * p.y + raw_normal.z() * p.z + c[3]) / raw_norm;
            if (std::abs(signed_d) <= plane_distance_threshold_) {
                table_inliers->indices.push_back(static_cast<int>(i));
            }
        }

        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_table(new pcl::PointCloud<pcl::PointXYZ>());
        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_objects_raw(new pcl::PointCloud<pcl::PointXYZ>());
        pcl::ExtractIndices<pcl::PointXYZ> extract;
        extract.setInputCloud(cloud);
        extract.setIndices(table_inliers);
        extract.setNegative(false);
        extract.filter(*cloud_table);
        extract.setNegative(true);
        extract.filter(*cloud_objects_raw);

        // --- Robust footprint + plane-equation table height (Section 5). --
        float half_extent_u, half_extent_v;
        computeRobustFootprint(cloud_table, plane.centroid, plane.u_axis, plane.v_axis,
                                &half_extent_u, &half_extent_v);
        // Table top Z from the FITTED PLANE EQUATION evaluated at the
        // centroid's (x, y), not the maximum inlier point Z.
        float table_surface_z = plane.centroid.z();
        if (std::abs(c[2]) > 1e-6f) {
            table_surface_z = static_cast<float>(-(c[0] * plane.centroid.x() + c[1] * plane.centroid.y() + c[3]) / c[2]);
        }

        // Persist this plane as "previous" for next frame's temporal scoring
        // and footprint-basis stability.
        has_previous_plane_ = true;
        prev_plane_normal_ = plane.normal_up;
        prev_plane_centroid_ = plane.centroid;
        prev_plane_u_axis_ = plane.u_axis;

        visualization_msgs::msg::MarkerArray marker_array;
        marker_array.markers.push_back(createOrientedRectangleMarker(
            plane.centroid, plane.u_axis, plane.v_axis, plane.normal_up,
            half_extent_u * 2.0f, half_extent_v * 2.0f, 0.01f,
            "table_bbox", 0, 0.0f, 1.0f, 0.0f, transformed_msg.header.frame_id));

        geometry_msgs::msg::PoseStamped table_pose_msg;
        table_pose_msg.header.frame_id = transformed_msg.header.frame_id;
        table_pose_msg.header.stamp = transformed_msg.header.stamp;
        table_pose_msg.pose.position.x = plane.centroid.x();
        table_pose_msg.pose.position.y = plane.centroid.y();
        table_pose_msg.pose.position.z = table_surface_z;
        {
            Eigen::Matrix3f rot;
            rot.col(0) = plane.u_axis;
            rot.col(1) = plane.v_axis;
            rot.col(2) = plane.normal_up;
            Eigen::Quaternionf q(rot);
            table_pose_msg.pose.orientation.x = q.x();
            table_pose_msg.pose.orientation.y = q.y();
            table_pose_msg.pose.orientation.z = q.z();
            table_pose_msg.pose.orientation.w = q.w();
        }
        table_pose_publisher_->publish(table_pose_msg);

        // --- Phase 2, Section 6: above-plane object filtering. -------------
        // Separate on-table objects, below-table obstacles, and unassociated
        // environment points (e.g. a wall picked up as a rejected plane
        // candidate, or clutter outside the table footprint). Only the first
        // two categories are handed to clustering.
        float footprint_u = half_extent_u + static_cast<float>(objects_footprint_margin_m_);
        float footprint_v = half_extent_v + static_cast<float>(objects_footprint_margin_m_);
        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_objects(new pcl::PointCloud<pcl::PointXYZ>());
        cloud_objects->points.reserve(cloud_objects_raw->points.size());
        for (const auto& p : cloud_objects_raw->points) {
            Eigen::Vector3f rel(p.x - plane.centroid.x(), p.y - plane.centroid.y(), p.z - plane.centroid.z());
            float signed_dist = rel.dot(plane.normal_up);
            float u = rel.dot(plane.u_axis);
            float v = rel.dot(plane.v_axis);
            bool within_footprint = std::abs(u) <= footprint_u && std::abs(v) <= footprint_v;

            bool is_on_table = within_footprint
                && signed_dist >= objects_min_height_above_plane_m_
                && signed_dist <= objects_max_height_above_plane_m_;
            bool is_below_table = signed_dist < -objects_min_height_above_plane_m_;

            if (is_on_table || is_below_table) {
                cloud_objects->points.push_back(p);
            }
            // else: unassociated environment point -- excluded from clustering.
        }
        cloud_objects->width = cloud_objects->points.size();
        cloud_objects->height = 1;
        cloud_objects->is_dense = true;

        // --- Euclidean Cluster Extraction (Section 7). ---------------------
        std::vector<pcl::PointIndices> cluster_indices;
        pcl::EuclideanClusterExtraction<pcl::PointXYZ> ec;
        ec.setClusterTolerance(cluster_tolerance_); 
        ec.setMinClusterSize(cluster_min_points_);     
        ec.setMaxClusterSize(cluster_max_points_);
        ec.setInputCloud(cloud_objects);
        ec.extract(cluster_indices);

        // ============================================================
        // Phase 3: one-to-one greedy assignment, EMA dimensions,
        // orientation stabilization, lifecycle, confidence.
        // ============================================================
        double now_s = this->now().seconds();
        double dt = (prev_cloud_time_s_ > 0.0) ? (now_s - prev_cloud_time_s_) : 0.2;
        dt = std::clamp(dt, 0.01, 2.0); // Guard against absurd dt
        prev_cloud_time_s_ = now_s;

        // --- Reset matching flags ---
        for (auto& obj : tracked_objects_) {
            obj.matched_this_frame = false;
        }

        // --- Extract per-cluster observations (OBB pose + dims). -----------
        struct ClusterObs {
            Eigen::Vector3f position;
            Eigen::Quaternionf orientation;
            Eigen::Vector3f dimensions;
            int num_points;
        };
        std::vector<ClusterObs> observations;
        observations.reserve(cluster_indices.size());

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

            // Percentile-trimmed extents (Section 8.1)
            std::vector<float> xs, ys, zs;
            xs.reserve(cloudPointsProjected->points.size());
            ys.reserve(cloudPointsProjected->points.size());
            zs.reserve(cloudPointsProjected->points.size());
            for (const auto& pp : cloudPointsProjected->points) {
                xs.push_back(pp.x); ys.push_back(pp.y); zs.push_back(pp.z);
            }
            const float kObbTrimPercentile = 1.0f;
            float min_x = percentile(xs, kObbTrimPercentile), max_x = percentile(xs, 100.0f - kObbTrimPercentile);
            float min_y = percentile(ys, kObbTrimPercentile), max_y = percentile(ys, 100.0f - kObbTrimPercentile);
            float min_z = percentile(zs, kObbTrimPercentile), max_z = percentile(zs, 100.0f - kObbTrimPercentile);

            Eigen::Vector3f dimensions(max_x - min_x, max_y - min_y, max_z - min_z);
            const Eigen::Vector3f meanDiagonal(
                0.5f * (max_x + min_x), 0.5f * (max_y + min_y), 0.5f * (max_z + min_z));
            Eigen::Vector3f obb_position = eigenVectorsPCA * meanDiagonal + centroid_3d.head(3);
            Eigen::Quaternionf obb_orientation(eigenVectorsPCA);

            // Reject degenerate geometry
            bool dims_valid = dimensions.allFinite()
                && dimensions.x() > 0.0f && dimensions.y() > 0.0f && dimensions.z() > 0.0f;
            bool pose_valid = obb_position.allFinite() && obb_orientation.coeffs().allFinite();
            if (!dims_valid || !pose_valid) {
                continue;
            }

            observations.push_back({obb_position, obb_orientation, dimensions, static_cast<int>(cluster->size())});
        }

        // --- One-to-one greedy sorted assignment (Section 10). -------------
        // Build cost matrix: distance from each observation to each track's
        // PREDICTED position (constant-velocity prediction).
        struct Assignment {
            size_t obs_idx;
            size_t track_idx;
            float cost;
        };
        std::vector<Assignment> candidates;
        candidates.reserve(observations.size() * tracked_objects_.size());

        for (size_t oi = 0; oi < observations.size(); ++oi) {
            for (size_t ti = 0; ti < tracked_objects_.size(); ++ti) {
                auto& trk = tracked_objects_[ti];
                if (trk.state == TrackState::DELETED) continue;
                // Predict position using constant-velocity model
                Eigen::Vector3f predicted_pos = trk.position + trk.velocity * static_cast<float>(dt);
                float dist = (predicted_pos - observations[oi].position).norm();
                if (dist < matching_distance_threshold_) {
                    candidates.push_back({oi, ti, dist});
                }
            }
        }

        // Sort by cost (cheapest first), then greedily assign ensuring
        // one-to-one exclusion (each observation matches at most one track
        // and vice versa).
        std::sort(candidates.begin(), candidates.end(),
            [](const Assignment& a, const Assignment& b) { return a.cost < b.cost; });

        std::vector<bool> obs_assigned(observations.size(), false);
        std::vector<bool> track_assigned(tracked_objects_.size(), false);

        for (const auto& c : candidates) {
            if (obs_assigned[c.obs_idx] || track_assigned[c.track_idx]) continue;
            obs_assigned[c.obs_idx] = true;
            track_assigned[c.track_idx] = true;

            auto& trk = tracked_objects_[c.track_idx];
            const auto& obs = observations[c.obs_idx];

            // --- Update velocity (EMA) ---
            Eigen::Vector3f obs_velocity = (obs.position - trk.position) / static_cast<float>(dt);
            trk.velocity = velocity_alpha_ * obs_velocity + (1.0f - velocity_alpha_) * trk.velocity;

            // --- EMA-filtered position. Real depth centroids fluctuate even
            // at a fixed view; do not freeze the scene on one noisy sample.
            trk.position = position_alpha_ * obs.position
                + (1.0f - position_alpha_) * trk.position;

            // --- EMA-filtered dimensions (Section 11, replaces grow-only). ---
            trk.dimensions = dimension_alpha_ * obs.dimensions + (1.0f - dimension_alpha_) * trk.dimensions;
            // Update variance estimate (simple running EMA of squared error)
            Eigen::Vector3f dim_err = (obs.dimensions - trk.dimensions);
            trk.dimensions_variance = dimension_alpha_ * dim_err.cwiseAbs2()
                + (1.0f - dimension_alpha_) * trk.dimensions_variance;

            // --- Orientation stabilization (Section 9). ---
            Eigen::Quaternionf q_new = obs.orientation;
            // 1. Sort horizontal axes by corresponding dimensions (stable axis ordering)
            if (trk.dimensions.x() < trk.dimensions.y()) {
                // Swap X/Y axes to ensure longest axis is always X
                Eigen::Matrix3f rot = q_new.toRotationMatrix();
                Eigen::Vector3f col0 = rot.col(0);
                rot.col(0) = rot.col(1);
                rot.col(1) = -col0; // maintain right-handedness
                q_new = Eigen::Quaternionf(rot);
            }
            // 2. Quaternion hemisphere consistency (Section 9, step 4)
            if (q_new.coeffs().dot(trk.orientation.coeffs()) < 0.0f) {
                q_new.coeffs() = -q_new.coeffs();
            }
            // 3. Select candidate minimizing angular distance (among sign-flipped variants)
            //    Since we already did hemisphere consistency, just use q_new directly.
            // 4. Detect orientation degeneracy (Section 9, step 5)
            float len = std::max(trk.dimensions.x(), trk.dimensions.y());
            float wid = std::min(trk.dimensions.x(), trk.dimensions.y());
            trk.yaw_observable = (len > 1e-6f) && (std::abs(len - wid) / len > orientation_degeneracy_threshold_);
            if (!trk.yaw_observable) {
                // Preserve previous orientation for near-square/near-circular objects
                // (don't update from the noisy PCA result)
            } else {
                trk.orientation = q_new;
            }

            // --- Lifecycle update ---
            trk.frames_unseen = 0;
            trk.last_seen_time_s = now_s;
            trk.consecutive_hits++;
            trk.matched_this_frame = true;

            if (trk.state == TrackState::TENTATIVE && trk.consecutive_hits >= confirmation_hits_) {
                trk.state = TrackState::CONFIRMED;
            } else if (trk.state == TrackState::OCCLUDED || trk.state == TrackState::STALE) {
                // Re-observed: promote back to confirmed
                trk.state = TrackState::CONFIRMED;
            }
        }

        // --- Create new tracks for unassigned observations. ----------------
        for (size_t oi = 0; oi < observations.size(); ++oi) {
            if (obs_assigned[oi]) continue;
            const auto& obs = observations[oi];
            TrackedObject new_obj;
            new_obj.id = next_marker_id_++;
            new_obj.position = obs.position;
            new_obj.orientation = obs.orientation;
            new_obj.dimensions = obs.dimensions;
            new_obj.velocity = Eigen::Vector3f::Zero();
            new_obj.state = TrackState::TENTATIVE;
            new_obj.consecutive_hits = 1;
            new_obj.frames_unseen = 0;
            new_obj.last_seen_time_s = now_s;
            new_obj.creation_time_s = now_s;
            new_obj.matched_this_frame = true;
            new_obj.yaw_observable = true;
            tracked_objects_.push_back(new_obj);
        }

        // --- Update unmatched tracks: advance lifecycle toward deletion. ----
        for (auto& trk : tracked_objects_) {
            if (trk.matched_this_frame) continue;
            trk.frames_unseen++;
            trk.consecutive_hits = 0;
            double time_since_seen = now_s - trk.last_seen_time_s;

            if (trk.state == TrackState::CONFIRMED) {
                trk.state = TrackState::OCCLUDED;
            } else if (trk.state == TrackState::OCCLUDED &&
                       (trk.frames_unseen >= max_unseen_frames_ || time_since_seen >= max_unseen_seconds_)) {
                trk.state = TrackState::STALE;
            } else if (trk.state == TrackState::STALE) {
                trk.state = TrackState::DELETED;
            } else if (trk.state == TrackState::TENTATIVE && trk.frames_unseen >= 2) {
                // Tentative tracks die quickly if not confirmed
                trk.state = TrackState::DELETED;
            }
        }

        // --- Compute confidence (Section 12). ------------------------------
        for (auto& trk : tracked_objects_) {
            if (trk.state == TrackState::DELETED) continue;
            // Temporal quality: how many consecutive successful observations
            // this track has, relative to what's needed for confirmation.
            // NOTE: this used to be "consecutive_hits / (track_age_s * 5.0)",
            // which silently assumed a 5Hz input rate (inherited from the
            // original Phase-1 "MAX_UNSEEN_FRAMES=10 // 2s at 5Hz" comment).
            // At the actual ~1Hz /filtered_cloud rate observed in practice,
            // consecutive_hits and track_age_s grow at the same pace, so that
            // formula was mathematically capped at ~0.2 forever regardless
            // of how long/well a track was observed -- confidence could
            // never reach any reasonable convergence threshold. Using a
            // frame-count ratio instead of a hardcoded rate assumption makes
            // this correct at any input rate.
            float temporal_q = std::clamp(
                static_cast<float>(trk.consecutive_hits) / (2.0f * static_cast<float>(confirmation_hits_)),
                0.0f, 1.0f);
            // Lifecycle quality
            float lifecycle_q = 0.0f;
            switch (trk.state) {
                case TrackState::CONFIRMED: lifecycle_q = 1.0f; break;
                case TrackState::OCCLUDED:  lifecycle_q = 0.7f; break;
                case TrackState::TENTATIVE: lifecycle_q = 0.3f; break;
                case TrackState::STALE:     lifecycle_q = 0.1f; break;
                default: break;
            }
            // Dimension stability quality
            float dim_stability = 1.0f / (1.0f + trk.dimensions_variance.norm());
            trk.confidence = temporal_q * lifecycle_q * dim_stability;
        }

        // --- Publish tracked objects and handle deletion. -------------------
        bool primary_target_published = false;

        for (auto it = tracked_objects_.begin(); it != tracked_objects_.end(); ) {
            if (it->state == TrackState::DELETED) {
                visualization_msgs::msg::Marker delete_marker;
                delete_marker.header.frame_id = transformed_msg.header.frame_id;
                delete_marker.ns = trackNamespace(*it);
                delete_marker.id = it->id;
                delete_marker.action = visualization_msgs::msg::Marker::DELETE;
                marker_array.markers.push_back(delete_marker);
                it = tracked_objects_.erase(it);
                continue;
            }

            // Only publish CONFIRMED and OCCLUDED tracks as safety geometry.
            // TENTATIVE tracks are NOT sent to the CBF (Section 2 of the
            // brief: "Do not publish every single-frame cluster directly as
            // safety-critical geometry").
            if (it->state == TrackState::TENTATIVE) {
                ++it;
                continue;
            }

            // Classify object based on plane-equation-derived table height.
            it->is_obstacle = (it->position.z() < table_surface_z);

            if (it->is_obstacle) {
                float obstacle_padding = 0.005;
                visualization_msgs::msg::Marker obs_marker = createOrientedBoundingBoxMarker(
                    it->position, it->orientation, it->dimensions,
                    trackNamespace(*it), it->id, 1.0, 0.5, 0.0, transformed_msg.header.frame_id, obstacle_padding);
                marker_array.markers.push_back(obs_marker);
            } else {
                float target_padding = 0.005;
                visualization_msgs::msg::Marker target_marker = createOrientedBoundingBoxMarker(
                    it->position, it->orientation, it->dimensions,
                    trackNamespace(*it), it->id, 1.0, 0.0, 0.0, transformed_msg.header.frame_id, target_padding);
                marker_array.markers.push_back(target_marker);

                if (!primary_target_published && it->state == TrackState::CONFIRMED && it->frames_unseen == 0) {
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
            ++it;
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

        // --- Phase 4: publish PerceivedScene and evaluate convergence. ------
        bool is_stale = was_stale_;
        bool converged = evaluateConvergence(now_s);
        if (converged && !scene_converged_) {
            scene_version_++;
            RCLCPP_INFO(this->get_logger(), "Scene CONVERGED (version=%lu, %d stable frames).",
                        scene_version_, convergence_stable_frames_required_);
        }
        scene_converged_ = converged;

        auto scene_msg = buildPerceivedScene(
            transformed_msg.header, scene_converged_, is_stale, table_surface_z, accepted);

        // Always publish the continuous tracked scene (all tracks, all states).
        tracked_scene_publisher_->publish(scene_msg);

        // Publish the reliable world_snapshot only when converged.
        if (scene_converged_) {
            // Filter to confirmed tracks only for the snapshot.
            triago_perception_msgs::msg::PerceivedScene snapshot = scene_msg;
            snapshot.objects.erase(
                std::remove_if(snapshot.objects.begin(), snapshot.objects.end(),
                    [](const triago_perception_msgs::msg::PerceivedObject& obj) {
                        return obj.lifecycle_state != triago_perception_msgs::msg::PerceivedObject::STATE_CONFIRMED;
                    }),
                snapshot.objects.end());
            world_snapshot_publisher_->publish(snapshot);
        }
    }

    // Oriented-rectangle marker (thin box) for the table footprint, built
    // from the plane's own (u, v, normal) basis instead of an axis-aligned
    // CUBE. This directly represents the robust, plane-equation-derived
    // footprint computed in computeRobustFootprint(), rather than an
    // axis-aligned min/max box.
    visualization_msgs::msg::Marker createOrientedRectangleMarker(
        const Eigen::Vector3f& centroid, const Eigen::Vector3f& u_axis, const Eigen::Vector3f& v_axis,
        const Eigen::Vector3f& normal, float extent_u, float extent_v, float thickness,
        const std::string& ns, int id, float r, float g, float b, const std::string& frame_id)
    {
        visualization_msgs::msg::Marker marker;
        marker.header.frame_id = frame_id;
        marker.ns = ns;
        marker.id = id;
        marker.type = visualization_msgs::msg::Marker::CUBE;
        marker.action = visualization_msgs::msg::Marker::ADD;

        marker.pose.position.x = centroid.x();
        marker.pose.position.y = centroid.y();
        marker.pose.position.z = centroid.z();

        Eigen::Matrix3f rot;
        rot.col(0) = u_axis;
        rot.col(1) = v_axis;
        rot.col(2) = normal;
        Eigen::Quaternionf q(rot);
        marker.pose.orientation.x = q.x();
        marker.pose.orientation.y = q.y();
        marker.pose.orientation.z = q.z();
        marker.pose.orientation.w = q.w();

        marker.scale.x = std::max(0.01f, extent_u);
        marker.scale.y = std::max(0.01f, extent_v);
        marker.scale.z = std::max(0.005f, thickness);

        marker.color.r = r;
        marker.color.g = g;
        marker.color.b = b;
        marker.color.a = 0.5f;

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
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr integration_enabled_subscriber_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr table_publisher_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr objects_publisher_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr bbox_publisher_;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr target_pose_publisher_;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr table_pose_publisher_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr scene_stale_publisher_;
    rclcpp::Publisher<triago_perception_msgs::msg::PerceivedScene>::SharedPtr tracked_scene_publisher_;
    rclcpp::Publisher<triago_perception_msgs::msg::PerceivedScene>::SharedPtr world_snapshot_publisher_;
    rclcpp::Service<triago_perception_msgs::srv::RequestSnapshot>::SharedPtr request_snapshot_service_;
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
