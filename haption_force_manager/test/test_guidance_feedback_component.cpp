// test_guidance_feedback_component.cpp
//
// gtest test that compiles and instantiates the REAL production headers
// (model/haptic_types.hpp, components/guidance_feedback_component.hpp,
// components/first_order_filter.hpp), not a mirror. Complements
// test/test_guidance_feedback_component_pbt.cpp (the pre-existing standalone
// mirror test), per the "Completion, Upstream Contract, and Vector-Field
// Guidance Handoff" document, Section 4.1.
//
// Built via ament_cmake_gtest (see CMakeLists.txt). Eigen-only.
//
// SANDBOX NOTE: see test_first_order_filter.cpp's header comment -- this
// file was sanity-compiled/run in this session against a local,
// non-committed Eigen3 + gtest shim (see CONTEXT.md).

#include "haption_force_manager/components/guidance_feedback_component.hpp"
#include "haption_force_manager/model/haptic_types.hpp"

#include <gtest/gtest.h>

#include <Eigen/Geometry>

namespace haption_force_manager {
namespace {

GuidanceFeedbackConfig NoSaturationNoCapConfig() {
    // A config with saturation/cap limits large enough to not bind, and
    // lpf_alpha=1.0 so the filter is an identity pass-through -- isolates
    // the raw spring-damper + scaling law under test.
    GuidanceFeedbackConfig config;
    config.linear_stiffness = 10.0;
    config.linear_damping = 0.0;
    config.max_position_error = 1000.0;
    config.max_force = 1000.0;
    config.lpf_alpha = 1.0;
    config.use_covariance_scaling = false;
    config.use_authority_scaling = false;
    config.enable_torque = false;
    return config;
}

TEST(GuidanceFeedbackComponent, ZeroErrorProducesZeroForce) {
    GuidanceFeedbackConfig config = NoSaturationNoCapConfig();
    config.linear_damping = 3.0;  // even with damping, zero velocity error too
    GuidanceFeedbackComponent component(config);

    GuidanceInput input;  // all zero by default (target == operator_state)
    const Wrench6d result = component.compute(input);
    EXPECT_NEAR(result.force.x(), 0.0, 1e-9);
    EXPECT_NEAR(result.force.y(), 0.0, 1e-9);
    EXPECT_NEAR(result.force.z(), 0.0, 1e-9);
}

TEST(GuidanceFeedbackComponent, ForcePointsTowardTheTarget) {
    GuidanceFeedbackConfig config = NoSaturationNoCapConfig();
    GuidanceFeedbackComponent component(config);

    GuidanceInput input;
    input.target.position = Eigen::Vector3d(1.0, 0.0, 0.0);
    input.operator_state.position = Eigen::Vector3d(0.0, 0.0, 0.0);

    const Wrench6d result = component.compute(input);
    // Attractive: force must be positive along +X (toward the target).
    EXPECT_GT(result.force.x(), 0.0);
    EXPECT_NEAR(result.force.x(), 10.0, 1e-9);  // K * (target - operator) = 10*1
}

TEST(GuidanceFeedbackComponent, PositionErrorSaturatedBeforeStiffnessMultiplication) {
    GuidanceFeedbackConfig config;
    config.linear_stiffness = 100.0;
    config.linear_damping = 0.0;
    config.max_position_error = 0.05;  // small saturation limit
    config.max_force = 1000.0;         // cap large enough not to bind here
    config.lpf_alpha = 1.0;
    config.use_covariance_scaling = false;
    config.enable_torque = false;

    GuidanceFeedbackComponent component_small(config);
    GuidanceFeedbackComponent component_large(config);

    GuidanceInput input_small;
    input_small.target.position = Eigen::Vector3d(0.05, 0.0, 0.0);  // exactly at the limit
    GuidanceInput input_large;
    input_large.target.position = Eigen::Vector3d(5.0, 0.0, 0.0);  // 100x larger raw error

    const Wrench6d small_result = component_small.compute(input_small);
    const Wrench6d large_result = component_large.compute(input_large);

    // Both saturate to stiffness * max_position_error = 100 * 0.05 = 5.0.
    EXPECT_NEAR(small_result.force.x(), 5.0, 1e-9);
    EXPECT_NEAR(large_result.force.x(), 5.0, 1e-9);
}

TEST(GuidanceFeedbackComponent, CovarianceScalesActElementWise) {
    GuidanceFeedbackConfig config = NoSaturationNoCapConfig();
    config.linear_stiffness = 20.0;
    config.use_covariance_scaling = true;
    GuidanceFeedbackComponent component(config);

    GuidanceInput input;
    input.target.position = Eigen::Vector3d(1.0, 1.0, 1.0);
    input.stiffness_scale_linear = Eigen::Vector3d(0.0, 1.0, 0.5);

    const Wrench6d result = component.compute(input);
    EXPECT_NEAR(result.force.x(), 0.0, 1e-9);    // scale 0 => suppressed
    EXPECT_NEAR(result.force.y(), 20.0, 1e-9);   // scale 1 => unaffected
    EXPECT_NEAR(result.force.z(), 10.0, 1e-9);   // scale 0.5 => halved
}

TEST(GuidanceFeedbackComponent, AuthorityScalingMultipliesTheFinalRawGuidance) {
    GuidanceFeedbackConfig config = NoSaturationNoCapConfig();
    config.linear_stiffness = 10.0;
    config.use_authority_scaling = true;
    GuidanceFeedbackComponent component(config);

    GuidanceInput input;
    input.target.position = Eigen::Vector3d(1.0, 0.0, 0.0);
    input.authority_linear = 0.25;

    const Wrench6d result = component.compute(input);
    // raw = 10 * 1 = 10; scaled by authority 0.25 => 2.5
    EXPECT_NEAR(result.force.x(), 2.5, 1e-9);
}

TEST(GuidanceFeedbackComponent, GuidanceOnlyForceCapRespectedBeforeComposition) {
    // "Before composition" means the cap is applied inside the guidance
    // component itself, independent of any sync-component summation --
    // exercised here purely on GuidanceFeedbackComponent::compute().
    GuidanceFeedbackConfig config;
    config.linear_stiffness = 1000.0;  // would hugely exceed the cap uncapped
    config.linear_damping = 0.0;
    config.max_position_error = 1000.0;
    config.max_force = 4.0;
    config.lpf_alpha = 1.0;
    config.use_covariance_scaling = false;
    config.enable_torque = false;
    GuidanceFeedbackComponent component(config);

    GuidanceInput input;
    input.target.position = Eigen::Vector3d(10.0, 0.0, 0.0);

    const Wrench6d result = component.compute(input);
    EXPECT_LE(result.force.norm(), config.max_force + 1e-9);
    EXPECT_NEAR(result.force.norm(), config.max_force, 1e-9);  // saturates exactly at the cap
}

}  // namespace
}  // namespace haption_force_manager
