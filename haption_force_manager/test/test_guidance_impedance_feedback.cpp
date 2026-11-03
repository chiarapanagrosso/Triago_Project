// test_guidance_impedance_feedback.cpp
//
// gtest test that compiles and instantiates the REAL production headers
// (model/haptic_types.hpp, components/guidance_impedance_feedback.hpp,
// components/first_order_filter.hpp), not a mirror. Complements
// test/test_guidance_impedance_feedback_pbt.cpp (the pre-existing standalone
// mirror test), per the "Completion, Upstream Contract, and Vector-Field
// Guidance Handoff" document, Section 4.1.
//
// Built via ament_cmake_gtest (see CMakeLists.txt). Eigen-only.
//
// SANDBOX NOTE: see test_first_order_filter.cpp's header comment -- this
// file was sanity-compiled/run in this session against a local,
// non-committed Eigen3 + gtest shim (see CONTEXT.md).

#include "haption_force_manager/components/guidance_impedance_feedback.hpp"
#include "haption_force_manager/model/haptic_types.hpp"

#include <gtest/gtest.h>

#include <Eigen/Geometry>

namespace haption_force_manager {
namespace {

GuidanceFeedbackConfig PlainConfig() {
    // Limits large enough not to bind and lpf_alpha=1.0 (identity filter):
    // isolates the spring + scaling law under test.
    GuidanceFeedbackConfig config;
    config.linear_stiffness = 10.0;
    config.angular_stiffness = 2.0;
    config.max_force = 1000.0;
    config.max_torque = 1000.0;
    config.lpf_alpha = 1.0;
    config.use_covariance_scaling = false;
    return config;
}

Eigen::Quaterniond about_z(double angle) {
    return Eigen::Quaterniond(Eigen::AngleAxisd(angle, Eigen::Vector3d::UnitZ()));
}

TEST(GuidanceImpedanceFeedback, ZeroErrorProducesZeroForceAndTorque) {
    GuidanceImpedanceFeedback component(PlainConfig());
    GuidanceInput input;  // target == operator_state (both at the origin, identity)
    const Wrench6d result = component.compute(input);
    EXPECT_NEAR(result.force.norm(), 0.0, 1e-9);
    EXPECT_NEAR(result.torque.norm(), 0.0, 1e-9);
}

TEST(GuidanceImpedanceFeedback, ForcePointsTowardTheTargetAndIsStiffnessTimesError) {
    GuidanceImpedanceFeedback component(PlainConfig());
    GuidanceInput input;
    input.target.position = Eigen::Vector3d(1.0, 0.0, 0.0);
    const Wrench6d result = component.compute(input);
    EXPECT_NEAR(result.force.x(), 10.0, 1e-9);  // K * (target - operator) = 10 * 1
    EXPECT_NEAR(result.force.y(), 0.0, 1e-9);
}

TEST(GuidanceImpedanceFeedback, ForceGrowsLinearlyWithErrorWithNoErrorSaturation) {
    GuidanceImpedanceFeedback component(PlainConfig());
    GuidanceInput input;
    input.target.position = Eigen::Vector3d(0.0, 25.0, 0.0);  // far away
    EXPECT_NEAR(component.compute(input).force.y(), 250.0, 1e-9);
}

TEST(GuidanceImpedanceFeedback, VelocitiesDoNotAffectTheForce) {
    GuidanceImpedanceFeedback component(PlainConfig());
    GuidanceInput input;
    input.target.position = Eigen::Vector3d(1.0, 0.0, 0.0);
    input.target.linear_velocity = Eigen::Vector3d(5.0, 5.0, 5.0);
    input.operator_state.linear_velocity = Eigen::Vector3d(-3.0, 2.0, 1.0);
    input.target.angular_velocity = Eigen::Vector3d(1.0, 1.0, 1.0);
    const Wrench6d result = component.compute(input);
    EXPECT_NEAR(result.force.x(), 10.0, 1e-9);
    EXPECT_NEAR(result.force.y(), 0.0, 1e-9);
    EXPECT_NEAR(result.torque.norm(), 0.0, 1e-9);
}

TEST(GuidanceImpedanceFeedback, CovarianceScalesActElementWise) {
    GuidanceFeedbackConfig config = PlainConfig();
    config.linear_stiffness = 20.0;
    config.use_covariance_scaling = true;
    GuidanceImpedanceFeedback component(config);

    GuidanceInput input;
    input.target.position = Eigen::Vector3d(1.0, 1.0, 1.0);
    input.stiffness_scale_linear = Eigen::Vector3d(0.0, 1.0, 0.5);
    const Wrench6d result = component.compute(input);
    EXPECT_NEAR(result.force.x(), 0.0, 1e-9);    // scale 0 => suppressed
    EXPECT_NEAR(result.force.y(), 20.0, 1e-9);   // scale 1 => unaffected
    EXPECT_NEAR(result.force.z(), 10.0, 1e-9);   // scale 0.5 => halved
}

TEST(GuidanceImpedanceFeedback, ScaleFloorKeepsAFractionOfTheStiffness) {
    GuidanceFeedbackConfig config = PlainConfig();
    config.linear_stiffness = 20.0;
    config.angular_stiffness = 4.0;
    config.use_covariance_scaling = true;
    config.covariance_scale_floor = 0.5;   // s_applied = 0.5 + 0.5 * s
    GuidanceImpedanceFeedback component(config);

    GuidanceInput input;
    input.target.position = Eigen::Vector3d(1.0, 1.0, 1.0);
    input.stiffness_scale_linear = Eigen::Vector3d(0.0, 1.0, 0.5);
    input.target.orientation = about_z(0.5);
    input.stiffness_scale_angular = Eigen::Vector3d(1.0, 1.0, 0.0);
    const Wrench6d result = component.compute(input);
    EXPECT_NEAR(result.force.x(), 10.0, 1e-9);   // s = 0   -> 0.5
    EXPECT_NEAR(result.force.y(), 20.0, 1e-9);   // s = 1   -> 1.0
    EXPECT_NEAR(result.force.z(), 15.0, 1e-9);   // s = 0.5 -> 0.75
    EXPECT_NEAR(result.torque.z(), 4.0 * 0.5 * 0.5, 1e-9);   // s = 0 -> 0.5
}

TEST(GuidanceImpedanceFeedback, ScaleFloorZeroIsTheRawScaleAndOneDisablesScaling) {
    GuidanceFeedbackConfig config = PlainConfig();
    config.use_covariance_scaling = true;
    GuidanceInput input;
    input.target.position = Eigen::Vector3d(1.0, 0.0, 0.0);
    input.stiffness_scale_linear = Eigen::Vector3d(0.25, 0.0, 0.0);

    config.covariance_scale_floor = 0.0;
    EXPECT_NEAR(GuidanceImpedanceFeedback(config).compute(input).force.x(), 2.5, 1e-9);
    config.covariance_scale_floor = 1.0;
    EXPECT_NEAR(GuidanceImpedanceFeedback(config).compute(input).force.x(), 10.0, 1e-9);
}

TEST(GuidanceImpedanceFeedback, CovarianceScalingOffIgnoresTheScales) {
    GuidanceImpedanceFeedback component(PlainConfig());  // scaling off
    GuidanceInput input;
    input.target.position = Eigen::Vector3d(1.0, 0.0, 0.0);
    input.stiffness_scale_linear = Eigen::Vector3d(0.0, 0.0, 0.0);
    EXPECT_NEAR(component.compute(input).force.x(), 10.0, 1e-9);
}

TEST(GuidanceImpedanceFeedback, ForceNormIsLimitedAndDirectionPreserved) {
    GuidanceFeedbackConfig config = PlainConfig();
    config.linear_stiffness = 1000.0;
    config.max_force = 4.0;
    GuidanceImpedanceFeedback component(config);

    GuidanceInput input;
    input.target.position = Eigen::Vector3d(3.0, 4.0, 0.0);  // direction (0.6, 0.8, 0)
    const Wrench6d result = component.compute(input);
    EXPECT_NEAR(result.force.norm(), 4.0, 1e-9);
    EXPECT_NEAR(result.force.x(), 2.4, 1e-9);
    EXPECT_NEAR(result.force.y(), 3.2, 1e-9);
}

TEST(GuidanceImpedanceFeedback, TorqueIsStiffnessTimesShortestRotationError) {
    GuidanceImpedanceFeedback component(PlainConfig());
    GuidanceInput input;
    input.target.orientation = about_z(0.3);   // operator at identity
    const Wrench6d result = component.compute(input);
    EXPECT_NEAR(result.torque.x(), 0.0, 1e-9);
    EXPECT_NEAR(result.torque.y(), 0.0, 1e-9);
    EXPECT_NEAR(result.torque.z(), 2.0 * 0.3, 1e-9);   // K_ang * angle about +z
}

TEST(GuidanceImpedanceFeedback, TorqueUsesTheShortestPathWhenQuaternionSignsDiffer) {
    GuidanceImpedanceFeedback component(PlainConfig());
    GuidanceInput input;
    input.target.orientation = about_z(0.3);
    input.operator_state.orientation = Eigen::Quaterniond(-1.0, 0.0, 0.0, 0.0);  // -identity
    EXPECT_NEAR(component.compute(input).torque.z(), 2.0 * 0.3, 1e-9);
}

TEST(GuidanceImpedanceFeedback, TorqueScalesAndNormLimit) {
    GuidanceFeedbackConfig config = PlainConfig();
    config.use_covariance_scaling = true;
    config.max_torque = 0.1;
    GuidanceImpedanceFeedback component(config);

    GuidanceInput input;
    input.target.orientation = about_z(1.0);
    input.stiffness_scale_angular = Eigen::Vector3d(1.0, 1.0, 0.0);
    EXPECT_NEAR(component.compute(input).torque.norm(), 0.0, 1e-9);   // z axis scaled to 0

    input.stiffness_scale_angular = Eigen::Vector3d::Ones();
    EXPECT_NEAR(component.compute(input).torque.norm(), 0.1, 1e-9);   // 2.0 * 1.0 -> limited
}

TEST(GuidanceImpedanceFeedback, OutputFilterStartsFromZeroAndResetClearsIt) {
    GuidanceFeedbackConfig config = PlainConfig();
    config.lpf_alpha = 0.25;
    GuidanceImpedanceFeedback component(config);

    GuidanceInput input;
    input.target.position = Eigen::Vector3d(1.0, 0.0, 0.0);
    EXPECT_NEAR(component.compute(input).force.x(), 0.25 * 10.0, 1e-9);   // alpha * step
    EXPECT_GT(component.compute(input).force.x(), 2.5);                    // still climbing
    component.reset();
    EXPECT_NEAR(component.compute(input).force.x(), 0.25 * 10.0, 1e-9);   // restarted
}

}  // namespace
}  // namespace haption_force_manager
