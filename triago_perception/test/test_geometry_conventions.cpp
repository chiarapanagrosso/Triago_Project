#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

#include "triago_perception/geometry_conventions.hpp"

namespace triago_perception
{
namespace
{

TEST(GeometryConventions, StableObjectIdDoesNotEncodeRole)
{
  EXPECT_EQ(makeStableObjectId(17U), "object_17");
  EXPECT_EQ(makeStableObjectId(0U), "object_0");
}

TEST(GeometryConventions, CylinderUsesDiameterAndHeightExternally)
{
  ShapeHypothesis cylinder;
  cylinder.shape = PrimitiveShape::CYLINDER;
  cylinder.full_dimensions = Eigen::Vector3f(0.08F, 0.08F, 0.24F);

  const auto perceived = toPerceivedObjectDimensions(cylinder);
  ASSERT_EQ(perceived.size(), 2U);
  EXPECT_NEAR(perceived[0], 0.08, 1e-6);
  EXPECT_NEAR(perceived[1], 0.24, 1e-6);

  const Eigen::Vector3f marker = toMarkerScale(cylinder);
  EXPECT_NEAR(marker.x(), 0.08F, 1e-6F);
  EXPECT_NEAR(marker.y(), 0.08F, 1e-6F);
  EXPECT_NEAR(marker.z(), 0.24F, 1e-6F);

  EXPECT_EQ(toGraspShapeType(cylinder.shape), GraspShapeType::CYLINDER);
  const auto grasp = toGraspStateDimensions(cylinder);
  EXPECT_NEAR(grasp[0], 0.04, 1e-6);
  EXPECT_NEAR(grasp[1], 0.12, 1e-6);
  EXPECT_DOUBLE_EQ(grasp[2], 0.0);
}

TEST(GeometryConventions, BoxUsesFullExtentsUntilGraspConversion)
{
  ShapeHypothesis box;
  box.shape = PrimitiveShape::BOX;
  box.full_dimensions = Eigen::Vector3f(0.30F, 0.20F, 0.10F);

  const auto perceived = toPerceivedObjectDimensions(box);
  ASSERT_EQ(perceived.size(), 3U);
  EXPECT_NEAR(perceived[0], 0.30, 1e-6);
  EXPECT_NEAR(perceived[1], 0.20, 1e-6);
  EXPECT_NEAR(perceived[2], 0.10, 1e-6);

  EXPECT_EQ(toGraspShapeType(box.shape), GraspShapeType::BOX);
  const auto grasp = toGraspStateDimensions(box);
  EXPECT_NEAR(grasp[0], 0.15, 1e-6);
  EXPECT_NEAR(grasp[1], 0.10, 1e-6);
  EXPECT_NEAR(grasp[2], 0.05, 1e-6);
}

TEST(GeometryConventions, UnknownShapeRemainsCollisionOnly)
{
  ShapeHypothesis unknown;
  unknown.shape = PrimitiveShape::UNKNOWN;
  unknown.full_dimensions = Eigen::Vector3f(0.20F, 0.15F, 0.10F);

  const auto perceived = toPerceivedObjectDimensions(unknown);
  ASSERT_EQ(perceived.size(), 3U);
  EXPECT_THROW(toGraspShapeType(unknown.shape), std::invalid_argument);
  EXPECT_THROW(toGraspStateDimensions(unknown), std::invalid_argument);
}

TEST(GeometryConventions, InvalidDimensionsAreRejected)
{
  ShapeHypothesis invalid;
  invalid.shape = PrimitiveShape::BOX;
  invalid.full_dimensions = Eigen::Vector3f(
    std::numeric_limits<float>::quiet_NaN(), 0.10F, 0.10F);

  EXPECT_FALSE(hasValidFullDimensions(invalid.shape, invalid.full_dimensions));
  EXPECT_THROW(toPerceivedObjectDimensions(invalid), std::invalid_argument);
}

}  // namespace
}  // namespace triago_perception
