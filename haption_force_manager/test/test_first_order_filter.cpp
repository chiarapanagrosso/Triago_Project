// test_first_order_filter.cpp
//
// gtest test that compiles and instantiates the REAL production header
// (components/first_order_filter.hpp), not a mirror. This complements
// test/test_first_order_filter_pbt.cpp (the pre-existing standalone
// property-based mirror test), which remains as a supplementary regression
// check per the "Completion, Upstream Contract, and Vector-Field Guidance
// Handoff" document (Section 4.1: "Keep the mirror tests as supplementary
// tests, but add tests that include and instantiate the real components").
//
// Built via ament_cmake_gtest (see CMakeLists.txt). Eigen-only, no ROS
// dependency, matching the production header's own dependency contract.
//
// SANDBOX NOTE: this file was authored and sanity-compiled/run in this
// session against a minimal local Eigen3 + gtest shim (NOT part of the
// repository, NOT committed -- see CONTEXT.md "Sandbox / verification
// constraints") because no real Eigen3/gtest/ROS2/colcon toolchain is
// available here. It uses only the small, standard subset of the Eigen and
// gtest APIs (Vector3d, Quaterniond, TEST/EXPECT_*) that ament_cmake_gtest
// and a real Eigen3 install both provide, so it is expected to compile
// unchanged against the real libraries once run via `colcon test` on a ROS 2
// workstation. Running the real `colcon build && colcon test` there remains
// required before merging to a robot-facing branch.

#include "haption_force_manager/components/first_order_filter.hpp"

#include <gtest/gtest.h>

#include <Eigen/Dense>

namespace haption_force_manager {
namespace {

TEST(FirstOrderVectorFilter, AlphaClampedToUnitInterval) {
    // Values outside [0, 1] must be clamped, not merely accepted.
    FirstOrderVectorFilter high_alpha(5.0);
    FirstOrderVectorFilter low_alpha(-3.0);

    // alpha=1 behaves as identity: y[0] == x[0] exactly.
    const Eigen::Vector3d input(1.0, -2.0, 3.0);
    const Eigen::Vector3d y_high = high_alpha.update(input);
    EXPECT_NEAR(y_high.x(), input.x(), 1e-12);
    EXPECT_NEAR(y_high.y(), input.y(), 1e-12);
    EXPECT_NEAR(y_high.z(), input.z(), 1e-12);

    // alpha=0 behaves as "never move from zero": y[0] == 0 exactly.
    const Eigen::Vector3d y_low = low_alpha.update(input);
    EXPECT_NEAR(y_low.x(), 0.0, 1e-12);
    EXPECT_NEAR(y_low.y(), 0.0, 1e-12);
    EXPECT_NEAR(y_low.z(), 0.0, 1e-12);
}

TEST(FirstOrderVectorFilter, ResetClearsStateExactlyToZero) {
    FirstOrderVectorFilter filter(0.3);
    for (int i = 0; i < 20; ++i) {
        filter.update(Eigen::Vector3d(10.0, -5.0, 2.0));
    }
    filter.reset();
    // One tick with zero input after reset must stay exactly zero (state was
    // exactly zeroed, not merely decayed).
    const Eigen::Vector3d after_reset = filter.update(Eigen::Vector3d::Zero());
    EXPECT_EQ(after_reset.x(), 0.0);
    EXPECT_EQ(after_reset.y(), 0.0);
    EXPECT_EQ(after_reset.z(), 0.0);
}

TEST(FirstOrderVectorFilter, FirstSampleEqualsAlphaTimesInput) {
    // Required acceptance criterion from the handoff: "LPF first sample
    // equals alpha * input from zero state."
    const double alpha = 0.15;
    FirstOrderVectorFilter filter(alpha);
    const Eigen::Vector3d input(2.0, -4.0, 6.0);
    const Eigen::Vector3d y0 = filter.update(input);
    EXPECT_NEAR(y0.x(), alpha * input.x(), 1e-12);
    EXPECT_NEAR(y0.y(), alpha * input.y(), 1e-12);
    EXPECT_NEAR(y0.z(), alpha * input.z(), 1e-12);
}

TEST(FirstOrderVectorFilter, GeneralRecursionHolds) {
    const double alpha = 0.4;
    FirstOrderVectorFilter filter(alpha);
    Eigen::Vector3d y_prev = Eigen::Vector3d::Zero();
    const Eigen::Vector3d inputs[3] = {
        Eigen::Vector3d(1.0, 2.0, 3.0),
        Eigen::Vector3d(-1.0, 0.5, -2.0),
        Eigen::Vector3d(4.0, -4.0, 0.0),
    };
    for (const auto & x : inputs) {
        const Eigen::Vector3d y = filter.update(x);
        const Eigen::Vector3d expected = alpha * x + (1.0 - alpha) * y_prev;
        EXPECT_NEAR(y.x(), expected.x(), 1e-9);
        EXPECT_NEAR(y.y(), expected.y(), 1e-9);
        EXPECT_NEAR(y.z(), expected.z(), 1e-9);
        y_prev = y;
    }
}

}  // namespace
}  // namespace haption_force_manager
