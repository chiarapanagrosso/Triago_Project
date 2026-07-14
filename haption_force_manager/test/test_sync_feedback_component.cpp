// test_sync_feedback_component.cpp
//
// gtest test that compiles and instantiates the REAL production headers
// (model/haptic_types.hpp, components/sync_feedback_component.hpp), not a
// mirror. Complements test/test_sync_feedback_component_pbt.cpp (the
// pre-existing standalone mirror test), per the "Completion, Upstream
// Contract, and Vector-Field Guidance Handoff" document, Section 4.1.
//
// Built via ament_cmake_gtest (see CMakeLists.txt). Eigen-only.
//
// SANDBOX NOTE: see test_first_order_filter.cpp's header comment -- this
// file was sanity-compiled/run in this session against a local,
// non-committed Eigen3 + gtest shim (see CONTEXT.md).

#include "haption_force_manager/components/sync_feedback_component.hpp"
#include "haption_force_manager/model/haptic_types.hpp"

#include <gtest/gtest.h>

#include <Eigen/Geometry>

namespace haption_force_manager {
namespace {

TEST(SyncFeedbackComponent, ZeroErrorProducesZeroWrench) {
    SyncFeedbackConfig config;
    config.linear_damping = 2.0;   // even with damping enabled...
    config.angular_damping = 0.5;  // ...zero velocity error must still be zero.
    SyncFeedbackComponent component(config);

    CartesianState reference;  // default: zero position, identity orientation
    CartesianState actual;     // identical to reference

    const Wrench6d result = component.compute(reference, actual);
    EXPECT_NEAR(result.force.x(), 0.0, 1e-12);
    EXPECT_NEAR(result.force.y(), 0.0, 1e-12);
    EXPECT_NEAR(result.force.z(), 0.0, 1e-12);
    EXPECT_NEAR(result.torque.x(), 0.0, 1e-12);
    EXPECT_NEAR(result.torque.y(), 0.0, 1e-12);
    EXPECT_NEAR(result.torque.z(), 0.0, 1e-12);
}

TEST(SyncFeedbackComponent, PositionSignConventionIsActualMinusReference) {
    SyncFeedbackConfig config;
    config.linear_stiffness = 10.0;
    config.enable_torque = false;
    SyncFeedbackComponent component(config);

    CartesianState reference;  // position = (0,0,0)
    CartesianState actual;
    actual.position = Eigen::Vector3d(1.0, 0.0, 0.0);  // 1m ahead of reference on X

    const Wrench6d result = component.compute(reference, actual);
    // force = Kp * (actual - reference) = 10 * (1,0,0) = (10,0,0)
    EXPECT_NEAR(result.force.x(), 10.0, 1e-9);
    EXPECT_NEAR(result.force.y(), 0.0, 1e-9);
    EXPECT_NEAR(result.force.z(), 0.0, 1e-9);
}

TEST(SyncFeedbackComponent, VelocityDampingContributionIsCorrectWhenEnabled) {
    SyncFeedbackConfig config;
    config.linear_stiffness = 0.0;  // isolate the damping term
    config.linear_damping = 4.0;
    config.enable_torque = false;
    SyncFeedbackComponent component(config);

    CartesianState reference;
    reference.linear_velocity = Eigen::Vector3d(1.0, 0.0, 0.0);
    CartesianState actual;
    actual.linear_velocity = Eigen::Vector3d(3.0, 0.0, 0.0);

    const Wrench6d result = component.compute(reference, actual);
    // force = Kd * (v_actual - v_ref) = 4 * (2,0,0) = (8,0,0)
    EXPECT_NEAR(result.force.x(), 8.0, 1e-9);
    EXPECT_NEAR(result.force.y(), 0.0, 1e-9);
    EXPECT_NEAR(result.force.z(), 0.0, 1e-9);
}

TEST(SyncFeedbackComponent, QAndNegatedQProduceEquivalentOrientationError) {
    SyncFeedbackConfig config;
    config.angular_stiffness = 2.0;
    config.enable_torque = true;
    SyncFeedbackComponent component(config);

    CartesianState reference;
    reference.orientation = Eigen::Quaterniond(0.9238795, 0.3826834, 0.0, 0.0);  // ~45deg about X

    CartesianState actual;
    actual.orientation = Eigen::Quaterniond(0.7071068, 0.0, 0.7071068, 0.0);  // 90deg about Y

    const Wrench6d result_pos = component.compute(reference, actual);

    // Same physical orientation, negated quaternion representation.
    CartesianState actual_negated = actual;
    actual_negated.orientation = Eigen::Quaterniond(
        -actual.orientation.w(), -actual.orientation.x(),
        -actual.orientation.y(), -actual.orientation.z());
    const Wrench6d result_neg = component.compute(reference, actual_negated);

    EXPECT_NEAR(result_pos.torque.x(), result_neg.torque.x(), 1e-9);
    EXPECT_NEAR(result_pos.torque.y(), result_neg.torque.y(), 1e-9);
    EXPECT_NEAR(result_pos.torque.z(), result_neg.torque.z(), 1e-9);
}

TEST(SyncFeedbackComponent, TorqueIsExactlyZeroWhenDisabled) {
    SyncFeedbackConfig config;
    config.enable_torque = false;
    config.angular_stiffness = 999.0;  // even with a huge gain...
    config.angular_damping = 999.0;
    SyncFeedbackComponent component(config);

    CartesianState reference;
    CartesianState actual;
    actual.orientation = Eigen::Quaterniond(0.0, 1.0, 0.0, 0.0);  // 180deg about X
    actual.angular_velocity = Eigen::Vector3d(5.0, 5.0, 5.0);

    const Wrench6d result = component.compute(reference, actual);
    EXPECT_EQ(result.torque.x(), 0.0);
    EXPECT_EQ(result.torque.y(), 0.0);
    EXPECT_EQ(result.torque.z(), 0.0);
}

}  // namespace
}  // namespace haption_force_manager
