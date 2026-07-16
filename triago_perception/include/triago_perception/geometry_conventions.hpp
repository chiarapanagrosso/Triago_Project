#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "triago_perception/perception_types.hpp"

namespace triago_perception
{

// Numeric convention used by triago_cbf_msgs/GraspStateUpdate.
enum class GraspShapeType : std::uint8_t
{
  CYLINDER = 0,
  BOX = 1,
  SPHERE = 2
};

inline std::string makeStableObjectId(const std::uint32_t track_id)
{
  return "object_" + std::to_string(track_id);
}

inline bool hasValidFullDimensions(
  const PrimitiveShape shape, const Eigen::Vector3f & dimensions)
{
  if (!dimensions.allFinite()) {
    return false;
  }

  switch (shape) {
    case PrimitiveShape::BOX:
    case PrimitiveShape::UNKNOWN:
      return dimensions.x() > 0.0F && dimensions.y() > 0.0F && dimensions.z() > 0.0F;
    case PrimitiveShape::CYLINDER:
      return dimensions.x() > 0.0F && dimensions.y() > 0.0F && dimensions.z() > 0.0F;
    case PrimitiveShape::SPHERE:
      return dimensions.x() > 0.0F;
  }
  return false;
}

inline void requireValidFullDimensions(
  const PrimitiveShape shape, const Eigen::Vector3f & dimensions)
{
  if (!hasValidFullDimensions(shape, dimensions)) {
    throw std::invalid_argument("Primitive dimensions must be finite and strictly positive");
  }
}

// Convert the internal full-dimension convention to PerceivedObject.dimensions.
inline std::vector<double> toPerceivedObjectDimensions(const ShapeHypothesis & hypothesis)
{
  requireValidFullDimensions(hypothesis.shape, hypothesis.full_dimensions);

  switch (hypothesis.shape) {
    case PrimitiveShape::CYLINDER:
      return {
        static_cast<double>(hypothesis.full_dimensions.x()),
        static_cast<double>(hypothesis.full_dimensions.z())};
    case PrimitiveShape::SPHERE:
      return {static_cast<double>(hypothesis.full_dimensions.x())};
    case PrimitiveShape::BOX:
    case PrimitiveShape::UNKNOWN:
      return {
        static_cast<double>(hypothesis.full_dimensions.x()),
        static_cast<double>(hypothesis.full_dimensions.y()),
        static_cast<double>(hypothesis.full_dimensions.z())};
  }
  throw std::invalid_argument("Unsupported primitive shape");
}

// visualization_msgs/Marker uses full lengths for boxes, diameter/diameter/
// height for cylinders, and diameter on every axis for spheres.
inline Eigen::Vector3f toMarkerScale(const ShapeHypothesis & hypothesis)
{
  requireValidFullDimensions(hypothesis.shape, hypothesis.full_dimensions);
  return hypothesis.full_dimensions;
}

inline GraspShapeType toGraspShapeType(const PrimitiveShape shape)
{
  switch (shape) {
    case PrimitiveShape::CYLINDER:
      return GraspShapeType::CYLINDER;
    case PrimitiveShape::BOX:
      return GraspShapeType::BOX;
    case PrimitiveShape::SPHERE:
      return GraspShapeType::SPHERE;
    case PrimitiveShape::UNKNOWN:
      throw std::invalid_argument("UNKNOWN primitives cannot be converted to a grasp shape");
  }
  throw std::invalid_argument("Unsupported primitive shape");
}

// Convert full dimensions to GraspStateUpdate.shape_dimensions:
//   CYLINDER: [radius, half_length, 0]
//   BOX:      [half_x, half_y, half_z]
//   SPHERE:   [radius, 0, 0]
inline std::array<double, 3> toGraspStateDimensions(const ShapeHypothesis & hypothesis)
{
  requireValidFullDimensions(hypothesis.shape, hypothesis.full_dimensions);

  switch (hypothesis.shape) {
    case PrimitiveShape::CYLINDER:
      return {
        0.5 * static_cast<double>(hypothesis.full_dimensions.x()),
        0.5 * static_cast<double>(hypothesis.full_dimensions.z()),
        0.0};
    case PrimitiveShape::BOX:
      return {
        0.5 * static_cast<double>(hypothesis.full_dimensions.x()),
        0.5 * static_cast<double>(hypothesis.full_dimensions.y()),
        0.5 * static_cast<double>(hypothesis.full_dimensions.z())};
    case PrimitiveShape::SPHERE:
      return {
        0.5 * static_cast<double>(hypothesis.full_dimensions.x()),
        0.0,
        0.0};
    case PrimitiveShape::UNKNOWN:
      throw std::invalid_argument("UNKNOWN primitives are collision-only and not graspable");
  }
  throw std::invalid_argument("Unsupported primitive shape");
}

}  // namespace triago_perception
