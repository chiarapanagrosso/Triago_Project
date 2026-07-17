#pragma once

#include <cstdint>
#include <limits>

#include <Eigen/Geometry>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

namespace triago_perception
{

// Internal primitive convention used by the RGB-D perception pipeline.
// The numeric values intentionally match triago_perception_msgs/PerceivedObject.
enum class PrimitiveShape : std::uint8_t
{
  BOX = 0,
  CYLINDER = 1,
  SPHERE = 2,
  UNKNOWN = 3
};

// Pose and finite footprint of a detected support surface.
// pose.linear().col(0) is the surface U axis, col(1) is V, and col(2) is the
// upward normal. pose.translation() is the surface-frame origin.
struct SupportSurfaceFrame
{
  Eigen::Isometry3f pose = Eigen::Isometry3f::Identity();
  float half_extent_u = 0.0F;
  float half_extent_v = 0.0F;
  double confidence = 0.0;
  bool valid = false;
};

// A shape-specific fit for one point-cloud cluster.
// full_dimensions always uses full lengths:
//   BOX/UNKNOWN: [length_x, length_y, length_z]
//   CYLINDER:    [diameter, diameter, height]
//   SPHERE:      [diameter, diameter, diameter]
struct ShapeHypothesis
{
  PrimitiveShape shape = PrimitiveShape::UNKNOWN;
  Eigen::Isometry3f pose = Eigen::Isometry3f::Identity();
  Eigen::Vector3f full_dimensions = Eigen::Vector3f::Zero();

  double fit_rms = std::numeric_limits<double>::infinity();
  double inlier_ratio = 0.0;
  double visible_coverage = 0.0;
  double support_error = std::numeric_limits<double>::infinity();
  double confidence = 0.0;
  bool valid = false;
};

// Frame-level observation. Estimators populate their own hypotheses and the
// selector stores the chosen result in selected.
struct ClusterObservation
{
  pcl::PointCloud<pcl::PointXYZ>::ConstPtr cloud;
  Eigen::Vector3f centroid = Eigen::Vector3f::Zero();
  ShapeHypothesis cylinder;
  ShapeHypothesis box;
  ShapeHypothesis unknown;
  ShapeHypothesis selected;
};

}  // namespace triago_perception
