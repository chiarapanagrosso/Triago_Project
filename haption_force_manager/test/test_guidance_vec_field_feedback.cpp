// test_guidance_vec_field_feedback.cpp
//
// gtest test that compiles and instantiates the REAL production header
// (components/guidance_vec_field_feedback.hpp), not a mirror -- matching
// test_guidance_impedance_feedback.cpp's convention.
//
// The component IS the tube strategy (see its header): a force back toward
// the path whose magnitude is a bounded profile of the distance in tube
// widths, nothing along the path, no velocity anywhere.

#include "haption_force_manager/components/guidance_vec_field_feedback.hpp"

#include <gtest/gtest.h>

#include <Eigen/Geometry>
#include <cmath>
#include <limits>

namespace haption_force_manager {
namespace {

using Vec = Eigen::Vector3d;

// F_max = 3 N / 0.3 Nm, n = 2, m0 = 1.5, tiny minimum width (so the profile
// follows the covariance), no output filtering: isolates the law.
GuidanceVecFieldConfig LawConfig() {
    GuidanceVecFieldConfig config;
    config.linear = {3.0, 1e-4};
    config.angular = {0.3, 1e-4};
    config.tube_m0 = 1.5;
    config.profile_exponent = 2.0;
    config.lpf_alpha = 1.0;
    return config;
}

// Path sample at the origin, tangent +x, sigma_y = 1 cm, sigma_z = 2 cm
// (tube half-width 1.5 cm along y, 3 cm along z).
GuidanceGeometry TubeGeometry() {
    GuidanceGeometry g;
    g.tangent = Vec(1.0, 0.0, 0.0);
    g.covariance_linear = Eigen::Vector3d(1e-2, 1e-4, 4e-4).asDiagonal();
    return g;
}

GuidanceVecFieldInput InputAt(
    const Vec & position, const GuidanceGeometry & geometry = TubeGeometry()) {
    GuidanceVecFieldInput input;
    input.operator_state.position = position;
    input.geometry = geometry;
    return input;
}

Wrench6d Render(const GuidanceVecFieldConfig & config, const GuidanceVecFieldInput & input) {
    GuidanceVecFieldFeedback component(config);
    return component.compute(input);
}

double Profile(double u, double n = 2.0) { return std::pow(u, n) / (1.0 + std::pow(u, n)); }

// ----------------------------------------------------------------- profile

TEST(GuidanceVecFieldFeedback, ZeroOnThePath) {
    EXPECT_NEAR(Render(LawConfig(), InputAt(Vec(0.5, 0.0, 0.0))).force.norm(), 0.0, 1e-12);
}

TEST(GuidanceVecFieldFeedback, MagnitudeFollowsTheProfileInTubeWidths) {
    // Along y the half-width is 1.5 cm: u = d / 1.5 cm.
    for (const double d : {0.0075, 0.015, 0.03, 0.06}) {
        const Wrench6d w = Render(LawConfig(), InputAt(Vec(0.0, d, 0.0)));
        EXPECT_NEAR(w.force.y(), -3.0 * Profile(d / 0.015), 1e-9) << "d = " << d;
        EXPECT_NEAR(w.force.x(), 0.0, 1e-12);
        EXPECT_NEAR(w.force.z(), 0.0, 1e-12);
    }
}

TEST(GuidanceVecFieldFeedback, HalfOfMaxAtTheEdgeAndNeverAboveMax) {
    EXPECT_NEAR(Render(LawConfig(), InputAt(Vec(0.0, 0.015, 0.0))).force.norm(), 1.5, 1e-9);
    EXPECT_LT(Render(LawConfig(), InputAt(Vec(0.0, 50.0, 0.0))).force.norm(), 3.0 + 1e-9);
}

TEST(GuidanceVecFieldFeedback, MagnitudeGrowsMonotonicallyWithDistance) {
    double previous = -1.0;
    for (double d = 0.001; d < 0.2; d += 0.001) {
        const double f = Render(LawConfig(), InputAt(Vec(0.0, d, 0.0))).force.norm();
        EXPECT_GT(f, previous);
        previous = f;
    }
}

TEST(GuidanceVecFieldFeedback, SlopeIsZeroAtTheCentre) {
    // u^2 profile: 1 mm off the path (u = 0.067) is already ~200x weaker than
    // at the edge, so there is nothing to chatter on near the centreline.
    EXPECT_LT(Render(LawConfig(), InputAt(Vec(0.0, 0.001, 0.0))).force.norm(), 0.02);
}

TEST(GuidanceVecFieldFeedback, ExponentSetsTheSharpness) {
    GuidanceVecFieldConfig soft = LawConfig();
    soft.profile_exponent = 1.0;
    const Vec p(0.0, 0.0075, 0.0);                       // u = 0.5
    EXPECT_NEAR(Render(soft, InputAt(p)).force.norm(), 3.0 * Profile(0.5, 1.0), 1e-9);
    EXPECT_GT(Render(soft, InputAt(p)).force.norm(), Render(LawConfig(), InputAt(p)).force.norm());
}

// ------------------------------------------------- width from the covariance

TEST(GuidanceVecFieldFeedback, TubeWidthFollowsTheCovariancePerAxis) {
    // 2 cm off the path: along y the tube is 1.5 cm wide (u = 1.33), along z
    // 3 cm (u = 0.67), so the force along y is stronger.
    const double fy = Render(LawConfig(), InputAt(Vec(0.0, 0.02, 0.0))).force.norm();
    const double fz = Render(LawConfig(), InputAt(Vec(0.0, 0.0, 0.02))).force.norm();
    EXPECT_NEAR(fy, 3.0 * Profile(0.02 / 0.015), 1e-9);
    EXPECT_NEAR(fz, 3.0 * Profile(0.02 / 0.03), 1e-9);
    EXPECT_GT(fy, fz);
}

TEST(GuidanceVecFieldFeedback, ProfileIsScaleInvariantInTubeWidths) {
    // Doubling both the covariance std and the displacement gives the same force.
    GuidanceGeometry wide = TubeGeometry();
    wide.covariance_linear = Eigen::Vector3d(1e-2, 4e-4, 4e-4).asDiagonal();
    EXPECT_NEAR(
        Render(LawConfig(), InputAt(Vec(0.0, 0.02, 0.0))).force.norm(),
        Render(LawConfig(), InputAt(Vec(0.0, 0.04, 0.0), wide)).force.norm(), 1e-9);
}

TEST(GuidanceVecFieldFeedback, MinimumWidthBoundsTheSlopeOfNarrowTubes) {
    // A (nearly) zero covariance would saturate within a millimetre; the
    // minimum width of 13 mm sets the scale instead: u = d / 13 mm.
    GuidanceGeometry narrow = TubeGeometry();
    narrow.covariance_linear.setZero();
    GuidanceVecFieldConfig config = LawConfig();
    config.linear.min_width = 0.013;
    EXPECT_NEAR(Render(config, InputAt(Vec(0.0, 0.005, 0.0), narrow)).force.norm(),
                3.0 * Profile(0.005 / 0.013), 1e-9);
    // A tube wider than the minimum is unaffected by it.
    EXPECT_NEAR(Render(config, InputAt(Vec(0.0, 0.03, 0.0))).force.norm(),
                3.0 * Profile(0.03 / 0.015), 1e-9);
}

TEST(GuidanceVecFieldFeedback, NothingActsAlongTheTangent) {
    // Displacement along the path is projected out, and so is the covariance
    // along it.
    GuidanceGeometry g = TubeGeometry();
    g.covariance_linear = Eigen::Vector3d(100.0, 1e-4, 4e-4).asDiagonal();
    EXPECT_NEAR(Render(LawConfig(), InputAt(Vec(0.5, 0.0, 0.0), g)).force.norm(), 0.0, 1e-12);
    const Wrench6d w = Render(LawConfig(), InputAt(Vec(-0.5, 0.03, 0.0), g));
    EXPECT_NEAR(w.force.y(), -3.0 * Profile(2.0), 1e-9);
    EXPECT_NEAR(w.force.x(), 0.0, 1e-12);
}

TEST(GuidanceVecFieldFeedback, ForceAlwaysPointsBackToThePath) {
    const Vec position(0.4, 0.03, -0.02);
    const Wrench6d w = Render(LawConfig(), InputAt(position));
    const Vec normal_toward_path = Vec(0.0, -position.y(), -position.z()).normalized();
    EXPECT_TRUE(w.force.normalized().isApprox(normal_toward_path, 1e-9));
}

TEST(GuidanceVecFieldFeedback, DegenerateInputsAreFree) {
    GuidanceGeometry unknown_tangent = TubeGeometry();
    unknown_tangent.tangent.setZero();
    EXPECT_NEAR(Render(LawConfig(), InputAt(Vec(0.0, 0.3, 0.0), unknown_tangent)).force.norm(), 0.0, 1e-12);

    GuidanceGeometry nan_cov = TubeGeometry();
    nan_cov.covariance_linear(1, 1) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_NEAR(Render(LawConfig(), InputAt(Vec(0.0, 0.3, 0.0), nan_cov)).force.norm(), 0.0, 1e-12);
}

TEST(GuidanceVecFieldFeedback, LinearChannelCanBeSwitchedOff) {
    GuidanceVecFieldConfig config = LawConfig();
    config.linear.max_magnitude = 0.0;
    EXPECT_NEAR(Render(config, InputAt(Vec(0.0, 0.3, 0.0))).force.norm(), 0.0, 1e-12);
}

TEST(GuidanceVecFieldFeedback, OperatorVelocityDoesNotEnterTheLaw) {
    GuidanceVecFieldInput still = InputAt(Vec(0.0, 0.02, 0.0));
    GuidanceVecFieldInput moving = still;
    moving.operator_state.linear_velocity = Vec(0.0, 5.0, 0.0);
    moving.operator_state.angular_velocity = Vec(3.0, 0.0, 0.0);
    EXPECT_TRUE(Render(LawConfig(), still).force.isApprox(Render(LawConfig(), moving).force, 1e-15));
}

// ----------------------------------------------------------------- filter

TEST(GuidanceVecFieldFeedback, OutputIsFilteredAndResetClearsIt) {
    GuidanceVecFieldConfig config = LawConfig();
    config.lpf_alpha = 0.1;
    GuidanceVecFieldFeedback component(config);
    const GuidanceVecFieldInput input = InputAt(Vec(0.0, 0.03, 0.0));
    const double target = 3.0 * Profile(2.0);
    EXPECT_NEAR(component.compute(input).force.y(), -0.1 * target, 1e-9);   // first tick
    component.reset();
    // On the path: nothing must resume from the stale state.
    EXPECT_NEAR(component.compute(InputAt(Vec(0.0, 0.0, 0.0))).force.norm(), 0.0, 1e-12);
}

// --------------------------------------------------------- angular channel

GuidanceGeometry AngularGeometry() {
    GuidanceGeometry g = TubeGeometry();
    g.has_orientation = true;
    g.tangent_angular = Vec(0.0, 0.0, 1.0);
    g.covariance_angular = 4e-4 * Eigen::Matrix3d::Identity();   // sigma 0.02 rad
    return g;
}

GuidanceVecFieldInput RotatedBy(double angle, const Vec & axis, const GuidanceGeometry & g) {
    GuidanceVecFieldInput input = InputAt(Vec::Zero(), g);
    input.operator_state.orientation = Eigen::Quaterniond(Eigen::AngleAxisd(angle, axis));
    return input;
}

TEST(GuidanceVecFieldFeedback, AngularProfileUsesTheOrientationTubeWidth) {
    // Half-width = 1.5 * 0.02 = 0.03 rad. Operator rotated +0.06 about x:
    // the way back is about -x, u = 2.
    const Wrench6d w = Render(LawConfig(), RotatedBy(0.06, Vec::UnitX(), AngularGeometry()));
    EXPECT_NEAR(w.torque.x(), -0.3 * Profile(2.0), 1e-9);
    EXPECT_NEAR(w.torque.y(), 0.0, 1e-9);
    EXPECT_NEAR(w.force.norm(), 0.0, 1e-12);
}

TEST(GuidanceVecFieldFeedback, RotationAboutTheAngularTangentIsFree) {
    EXPECT_NEAR(Render(LawConfig(), RotatedBy(0.8, Vec::UnitZ(), AngularGeometry())).torque.norm(), 0.0, 1e-9);
}

TEST(GuidanceVecFieldFeedback, AngularLawIsRotationEquivariant) {
    // Conjugating both orientations by a frame rotation F and rotating the
    // tangent with it must rotate the torque by F: the law has no privileged
    // axes.
    const Eigen::Quaterniond query(Eigen::AngleAxisd(0.4, Vec(0.2, -0.1, 0.05).normalized()));
    const Eigen::Quaterniond nearest(Eigen::AngleAxisd(0.3, Vec(-0.1, 0.3, 0.2).normalized()));
    const Eigen::Quaterniond frame(Eigen::AngleAxisd(0.5, Vec(0.4, -0.2, 0.1).normalized()));

    GuidanceGeometry g = AngularGeometry();
    g.tangent_angular = Vec(0.3, -0.5, 0.8).normalized();
    g.orientation = nearest;
    GuidanceVecFieldInput input = InputAt(Vec::Zero(), g);
    input.operator_state.orientation = query;
    const Vec torque = Render(LawConfig(), input).torque;
    ASSERT_GT(torque.norm(), 0.01);

    GuidanceGeometry g_rotated = g;
    g_rotated.tangent_angular = frame * g.tangent_angular;
    g_rotated.orientation = frame * nearest * frame.conjugate();
    GuidanceVecFieldInput input_rotated = InputAt(Vec::Zero(), g_rotated);
    input_rotated.operator_state.orientation = frame * query * frame.conjugate();
    const Vec torque_rotated = Render(LawConfig(), input_rotated).torque;
    EXPECT_TRUE(torque_rotated.isApprox(frame * torque, 1e-9));
}

TEST(GuidanceVecFieldFeedback, AngularChannelIsZeroWithoutAnOrientationModel) {
    GuidanceGeometry g = AngularGeometry();
    g.has_orientation = false;
    EXPECT_NEAR(Render(LawConfig(), RotatedBy(0.3, Vec::UnitX(), g)).torque.norm(), 0.0, 1e-12);
}

TEST(GuidanceVecFieldFeedback, AngularChannelCanBeSwitchedOff) {
    GuidanceVecFieldConfig config = LawConfig();
    config.angular.max_magnitude = 0.0;
    EXPECT_NEAR(Render(config, RotatedBy(0.3, Vec::UnitX(), AngularGeometry())).torque.norm(), 0.0, 1e-12);
}

}  // namespace
}  // namespace haption_force_manager
