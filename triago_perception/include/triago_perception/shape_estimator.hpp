#pragma once

#include <string>

#include "triago_perception/perception_types.hpp"

namespace triago_perception
{

// Common interface for cylinder, box, and conservative fallback estimators.
// Implementations must not mutate the input cloud and must return valid=false
// when their geometric model cannot explain the observation.
class ShapeEstimator
{
public:
  virtual ~ShapeEstimator() = default;

  virtual std::string name() const = 0;

  virtual ShapeHypothesis estimate(
    const pcl::PointCloud<pcl::PointXYZ>::ConstPtr & cluster,
    const SupportSurfaceFrame & support_surface) const = 0;
};

}  // namespace triago_perception
