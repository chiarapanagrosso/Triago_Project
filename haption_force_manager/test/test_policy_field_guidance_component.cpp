// test_policy_field_guidance_component.cpp
//
// gtest test that compiles and instantiates the REAL production header
// (components/policy_field_guidance_component.hpp), the "vector_field"
// guidance renderer added for Objective C of the completion handoff
// (Section 8.1: "Production component tests").
//
// SANDBOX NOTE: see test_first_order_filter.cpp's header comment -- this
// file was sanity-compiled/run in this session against a local,
// non-committed Eigen3 + gtest shim (see CONTEXT.md).

#include "haption_force_manager/components/policy_field_guidance_component.hpp"

#include <gtest/gtest.h>

#include <cmath>

namespace haption_force_manager {
namespace {

TEST(PolicyFieldGuidanceComponent, ZeroFieldProducesZeroWrench) {
    PolicyFieldGuidanceConfig config;
    config.enable_torque = true;  // exercise both paths
    PolicyFieldGuidanceComponent component(config);

    PolicyFieldGuidanceInput input;  // linear_field/angular_field default zero
    const Wrench6d result = component.compute(input);
    EXPECT_NEAR(result.force.x(), 0.0, 1e-12);
    EXPECT_NEAR(result.force.y(), 0.0, 1e-12);
    EXPECT_NEAR(result.force.z(), 0.0, 1e-12);
    EXPECT_NEAR(result.torque.x(), 0.0, 1e-12);
    EXPECT_NEAR(result.torque.y(), 0.0, 1e-12);
    EXPECT_NEAR(result.torque.z(), 0.0, 1e-12);
}

TEST(PolicyFieldGuidanceComponent, ForceSignMatchesFieldSignOnEachAxis) {
    PolicyFieldGuidanceConfig config;
    config.lpf_alpha = 1.0;  // isolate the raw law from filter history
    PolicyFieldGuidanceComponent component(config);

    PolicyFieldGuidanceInput input;
    input.linear_field = Eigen::Vector3d(1.0, -1.0, 0.5);
    const Wrench6d result = component.compute(input);
    EXPECT_GT(result.force.x(), 0.0);
    EXPECT_LT(result.force.y(), 0.0);
    EXPECT_GT(result.force.z(), 0.0);
}

TEST(PolicyFieldGuidanceComponent, SmallFieldBehavesApproximatelyLinearly) {
    // tanh(z) ~= z for small z, so for a small field the rendered force
    // should be close to gain * field (the linear regime).
    PolicyFieldGuidanceConfig config;
    config.linear_field_gain = 10.0;
    config.max_force = 100.0;  // large limit => small-signal regime is tiny z
    config.lpf_alpha = 1.0;
    PolicyFieldGuidanceComponent component(config);

    PolicyFieldGuidanceInput input;
    input.linear_field = Eigen::Vector3d(0.001, 0.0, 0.0);  // tiny field
    const Wrench6d result = component.compute(input);
    const double linear_prediction = config.linear_field_gain * input.linear_field.x();
    EXPECT_NEAR(result.force.x(), linear_prediction, 1e-6);
}

TEST(PolicyFieldGuidanceComponent, LargeFieldSaturatesTowardConfiguredMax) {
    PolicyFieldGuidanceConfig config;
    config.linear_field_gain = 50.0;
    config.max_force = 4.0;
    config.lpf_alpha = 1.0;
    PolicyFieldGuidanceComponent component(config);

    PolicyFieldGuidanceInput input;
    input.linear_field = Eigen::Vector3d(1000.0, 0.0, 0.0);  // huge field
    const Wrench6d result = component.compute(input);
    // tanh(huge) -> 1, so force -> max_force (asymptotically, never exceeding it).
    EXPECT_NEAR(result.force.x(), config.max_force, 1e-6);
    EXPECT_LE(result.force.norm(), config.max_force + 1e-9);
}

TEST(PolicyFieldGuidanceComponent, LpfResetClearsResidualGuidance) {
    PolicyFieldGuidanceConfig config;
    config.lpf_alpha = 0.2;
    PolicyFieldGuidanceComponent component(config);

    PolicyFieldGuidanceInput input;
    input.linear_field = Eigen::Vector3d(2.0, 2.0, 2.0);
    for (int i = 0; i < 50; ++i) {
        component.compute(input);  // build up filter state
    }
    component.reset();

    PolicyFieldGuidanceInput zero_input;  // zero field
    const Wrench6d result = component.compute(zero_input);
    // After reset, one tick with a zero field must produce exactly zero
    // (state was zeroed, not merely decayed).
    EXPECT_EQ(result.force.x(), 0.0);
    EXPECT_EQ(result.force.y(), 0.0);
    EXPECT_EQ(result.force.z(), 0.0);
}

TEST(PolicyFieldGuidanceComponent, TorqueRemainsExactlyZeroWhenDisabled) {
    PolicyFieldGuidanceConfig config;
    config.enable_torque = false;
    config.angular_field_gain = 999.0;
    PolicyFieldGuidanceComponent component(config);

    PolicyFieldGuidanceInput input;
    input.angular_field = Eigen::Vector3d(5.0, 5.0, 5.0);
    const Wrench6d result = component.compute(input);
    EXPECT_EQ(result.torque.x(), 0.0);
    EXPECT_EQ(result.torque.y(), 0.0);
    EXPECT_EQ(result.torque.z(), 0.0);
}

TEST(PolicyFieldGuidanceComponent, CovarianceScalingActsElementWise) {
    PolicyFieldGuidanceConfig config;
    config.linear_field_gain = 10.0;
    config.max_force = 1000.0;  // no cap binding
    config.lpf_alpha = 1.0;
    config.use_covariance_scaling = true;
    PolicyFieldGuidanceComponent component(config);

    PolicyFieldGuidanceInput input;
    input.linear_field = Eigen::Vector3d(1.0, 1.0, 1.0);
    input.stiffness_scale_linear = Eigen::Vector3d(0.0, 1.0, 0.5);
    const Wrench6d result = component.compute(input);
    // Unscaled per-axis raw force (before covariance scaling) is
    // max_force * tanh(gain * field / max_force) for each axis -- all three
    // fields are equal here, so this is the same value on every axis before
    // scaling. Compare the actual observed y-axis value (scale=1, i.e.
    // unscaled) against x (scale=0) and z (scale=0.5) to check the SCALING
    // relationship exactly, rather than assuming a specific tanh value.
    const double unscaled = result.force.y();  // scale 1.0 => unscaled reference
    EXPECT_GT(unscaled, 0.0);
    EXPECT_NEAR(result.force.x(), 0.0, 1e-9);           // scale 0 => suppressed
    EXPECT_NEAR(result.force.z(), 0.5 * unscaled, 1e-9);  // scale 0.5 => halved
}

TEST(PolicyFieldGuidanceComponent, AuthorityScalingIsBoundedToUnitInterval) {
    PolicyFieldGuidanceConfig config;
    config.linear_field_gain = 10.0;
    config.max_force = 1000.0;
    config.lpf_alpha = 1.0;
    config.use_authority_scaling = false;  // compute the UNSCALED reference first
    PolicyFieldGuidanceComponent reference_component(config);
    PolicyFieldGuidanceInput reference_input;
    reference_input.linear_field = Eigen::Vector3d(1.0, 0.0, 0.0);
    const double unscaled = reference_component.compute(reference_input).force.x();
    ASSERT_GT(unscaled, 0.0);

    config.use_authority_scaling = true;
    PolicyFieldGuidanceInput input = reference_input;

    PolicyFieldGuidanceComponent component_over(config);
    input.authority_linear = 1.5;  // out-of-range, should clamp to 1.0
    const Wrench6d result_over = component_over.compute(input);
    EXPECT_NEAR(result_over.force.x(), unscaled, 1e-9);  // clamp(1.5,0,1)=1 => unchanged

    PolicyFieldGuidanceComponent component_under(config);
    input.authority_linear = -0.5;  // out-of-range, should clamp to 0.0
    const Wrench6d result_under = component_under.compute(input);
    EXPECT_NEAR(result_under.force.x(), 0.0, 1e-9);  // clamp(-0.5,0,1)=0 => suppressed
}

}  // namespace
}  // namespace haption_force_manager
