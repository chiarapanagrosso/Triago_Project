// test_policy_field_guidance_component.cpp
//
// gtest test that compiles and instantiates the REAL production header
// (components/policy_field_guidance_component.hpp), the "vector_field"
// guidance renderer -- see the "TRIAGo Trajectory-Flow Policy-Field
// Guidance" handoff, Section 10.2 ("C++ renderer tests").
//
// Rewritten for the component's NEW contract: it now renders an
// already-computed trajectory-flow policy field (linear_field/angular_field
// only -- no stiffness/authority scaling inputs) via a direction-preserving
// smooth norm limit and an immediate-release magnitude envelope.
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

TEST(PolicyFieldGuidanceComponent, SmallFieldIsApproximatelyGainTimesField) {
    // For a small field, gain * field's norm stays well under max_force, so
    // the smooth norm limit (limit * tanh(x/limit)) is in its near-linear
    // regime and the rendered force should be close to gain * field.
    PolicyFieldGuidanceConfig config;
    config.linear_field_gain = 10.0;
    config.max_force = 100.0;  // large limit => small-signal regime is tiny
    config.lpf_alpha = 1.0;    // isolate the raw law from envelope history
    PolicyFieldGuidanceComponent component(config);

    PolicyFieldGuidanceInput input;
    input.linear_field = Eigen::Vector3d(0.001, 0.0, 0.0);  // tiny field
    const Wrench6d result = component.compute(input);
    const double linear_prediction = config.linear_field_gain * input.linear_field.x();
    EXPECT_NEAR(result.force.x(), linear_prediction, 1e-6);
}

TEST(PolicyFieldGuidanceComponent, ForceNormNeverExceedsMaxForce) {
    PolicyFieldGuidanceConfig config;
    config.linear_field_gain = 50.0;
    config.max_force = 4.0;
    config.lpf_alpha = 1.0;
    PolicyFieldGuidanceComponent component(config);

    PolicyFieldGuidanceInput input;
    input.linear_field = Eigen::Vector3d(1000.0, -500.0, 250.0);  // huge field
    const Wrench6d result = component.compute(input);
    EXPECT_LE(result.force.norm(), config.max_force + 1e-9);
}

TEST(PolicyFieldGuidanceComponent, SaturatedForcePreservesFieldDirection) {
    // The rendered force direction must match the direction of
    // (gain * field) exactly, even when the norm is saturated -- this is
    // the whole point of the direction-preserving smooth_norm_bounded law
    // (vs. the OLD per-axis tanh, which could rotate a multi-axis vector).
    PolicyFieldGuidanceConfig config;
    config.linear_field_gain = 50.0;
    config.max_force = 4.0;
    config.lpf_alpha = 1.0;
    PolicyFieldGuidanceComponent component(config);

    PolicyFieldGuidanceInput input;
    input.linear_field = Eigen::Vector3d(3.0, -7.0, 1.5);  // saturating field
    const Wrench6d result = component.compute(input);

    const Eigen::Vector3d scaled_field = config.linear_field_gain * input.linear_field;
    const double scaled_norm = scaled_field.norm();
    const double result_norm = result.force.norm();
    ASSERT_GT(scaled_norm, 1e-9);
    ASSERT_GT(result_norm, 1e-9);
    // Normalized directions must match on every axis.
    EXPECT_NEAR(result.force.x() / result_norm, scaled_field.x() / scaled_norm, 1e-9);
    EXPECT_NEAR(result.force.y() / result_norm, scaled_field.y() / scaled_norm, 1e-9);
    EXPECT_NEAR(result.force.z() / result_norm, scaled_field.z() / scaled_norm, 1e-9);
    EXPECT_LE(result_norm, config.max_force + 1e-9);
}

TEST(PolicyFieldGuidanceComponent, ResetClearsMagnitudeEnvelope) {
    PolicyFieldGuidanceConfig config;
    config.lpf_alpha = 0.2;
    PolicyFieldGuidanceComponent component(config);

    PolicyFieldGuidanceInput input;
    input.linear_field = Eigen::Vector3d(2.0, 2.0, 2.0);
    for (int i = 0; i < 50; ++i) {
        component.compute(input);  // build up envelope state
    }
    component.reset();

    PolicyFieldGuidanceInput zero_input;  // zero field
    const Wrench6d result = component.compute(zero_input);
    EXPECT_EQ(result.force.x(), 0.0);
    EXPECT_EQ(result.force.y(), 0.0);
    EXPECT_EQ(result.force.z(), 0.0);
}

TEST(PolicyFieldGuidanceComponent, ZeroFieldReleasesImmediatelyWithoutResidualForce) {
    PolicyFieldGuidanceConfig config;
    config.linear_field_gain = 1.0;
    config.max_force = 100.0;
    config.lpf_alpha = 0.1;  // deliberately slow attack
    PolicyFieldGuidanceComponent component(config);

    PolicyFieldGuidanceInput active;
    active.linear_field = Eigen::Vector3d(1.0, 0.0, 0.0);
    const Wrench6d engaged = component.compute(active);
    ASSERT_GT(engaged.force.norm(), 0.0);

    PolicyFieldGuidanceInput released;
    const Wrench6d result = component.compute(released);
    EXPECT_EQ(result.force.x(), 0.0);
    EXPECT_EQ(result.force.y(), 0.0);
    EXPECT_EQ(result.force.z(), 0.0);
}

TEST(PolicyFieldGuidanceComponent, DirectionChangeNeverMixesWithOldDirection) {
    PolicyFieldGuidanceConfig config;
    config.linear_field_gain = 1.0;
    config.max_force = 100.0;
    config.lpf_alpha = 0.1;
    PolicyFieldGuidanceComponent component(config);

    PolicyFieldGuidanceInput first;
    first.linear_field = Eigen::Vector3d(1.0, 0.0, 0.0);
    ASSERT_GT(component.compute(first).force.x(), 0.0);

    PolicyFieldGuidanceInput second;
    second.linear_field = Eigen::Vector3d(0.0, 1.0, 0.0);
    const Wrench6d result = component.compute(second);

    // A vector LPF would retain an x component here. The magnitude envelope
    // always applies its scalar state to the CURRENT field direction.
    EXPECT_NEAR(result.force.x(), 0.0, 1e-12);
    EXPECT_GT(result.force.y(), 0.0);
    EXPECT_NEAR(result.force.z(), 0.0, 1e-12);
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

TEST(PolicyFieldGuidanceComponent, AngularNormLimitingWorksWhenEnabled) {
    PolicyFieldGuidanceConfig config;
    config.enable_torque = true;
    config.angular_field_gain = 100.0;
    config.max_torque = 0.10;
    config.lpf_alpha = 1.0;
    PolicyFieldGuidanceComponent component(config);

    PolicyFieldGuidanceInput input;
    input.angular_field = Eigen::Vector3d(10.0, -10.0, 5.0);  // saturating
    const Wrench6d result = component.compute(input);
    EXPECT_LE(result.torque.norm(), config.max_torque + 1e-9);

    const Eigen::Vector3d scaled = config.angular_field_gain * input.angular_field;
    const double scaled_norm = scaled.norm();
    const double result_norm = result.torque.norm();
    ASSERT_GT(scaled_norm, 1e-9);
    ASSERT_GT(result_norm, 1e-9);
    EXPECT_NEAR(result.torque.x() / result_norm, scaled.x() / scaled_norm, 1e-9);
}

}  // namespace
}  // namespace haption_force_manager
