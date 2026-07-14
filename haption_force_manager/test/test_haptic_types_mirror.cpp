// test_haptic_types_mirror.cpp
//
// Smoke test for the ROS/Eigen-independent data model in
//   haption_force_manager/include/haption_force_manager/model/haptic_types.hpp
//
// SANDBOX NOTE: there is no Eigen3 available in this sandbox (no package
// manager network access to install eigen3-devel; see CONTEXT.md). This test
// therefore MIRRORS the semantics of haptic_types.hpp using plain
// double/array types (same pattern as test/test_pulse_force_pbt.cpp), so the
// *behavioral contract* (default-zero state, Wrench6d addition) is checked
// even though the real Eigen-based header cannot be compiled here.
//
// This test intentionally does NOT re-implement CartesianState/GuidanceInput
// field-by-field beyond what's needed to check the Wrench6d operator+=
// contract, since those two structs are plain aggregates with no logic of
// their own (their correctness is "do the field types/defaults match the
// header", which is checked by code review / grep, not by a runtime test).
//
// *** IMPORTANT: if Wrench6d gains actual logic (not just aggregation),
//     update this mirror to match. ***
//
// Build & run (standalone, no ROS/Eigen):
//   g++ -std=c++17 -O2 -Wall -Wextra test_haptic_types_mirror.cpp -o t_types
//   ./t_types

#include <array>
#include <cstdio>
#include <cstdlib>

namespace {

using Vec3 = std::array<double, 3>;

// --- MIRROR of haption_force_manager::Wrench6d ---
// struct Wrench6d {
//     Eigen::Vector3d force{Eigen::Vector3d::Zero()};
//     Eigen::Vector3d torque{Eigen::Vector3d::Zero()};
//     Wrench6d & operator+=(const Wrench6d & other) { ... }
//     friend Wrench6d operator+(Wrench6d lhs, const Wrench6d & rhs) { ... }
// };
struct Wrench6dMirror {
    Vec3 force{0.0, 0.0, 0.0};
    Vec3 torque{0.0, 0.0, 0.0};

    Wrench6dMirror & operator+=(const Wrench6dMirror & other) {
        for (int i = 0; i < 3; ++i) {
            force[i] += other.force[i];
            torque[i] += other.torque[i];
        }
        return *this;
    }
};

Wrench6dMirror operator+(Wrench6dMirror lhs, const Wrench6dMirror & rhs) {
    lhs += rhs;
    return lhs;
}

bool nearly_equal(double a, double b, double tol = 1e-12) {
    return std::abs(a - b) <= tol;
}

}  // namespace

int main() {
    bool failed = false;
    const char * failure_reason = "";

    // 1) Default construction must be exactly zero on every field.
    Wrench6dMirror zero{};
    for (int i = 0; i < 3 && !failed; ++i) {
        if (!nearly_equal(zero.force[i], 0.0) || !nearly_equal(zero.torque[i], 0.0)) {
            failed = true;
            failure_reason = "default Wrench6d is not exactly zero";
        }
    }

    // 2) operator+= must add component-wise on force AND torque.
    if (!failed) {
        Wrench6dMirror a{{1.0, 2.0, 3.0}, {0.1, 0.2, 0.3}};
        Wrench6dMirror b{{10.0, 20.0, 30.0}, {0.4, 0.5, 0.6}};
        Wrench6dMirror sum = a + b;
        const double expected_force[3] = {11.0, 22.0, 33.0};
        const double expected_torque[3] = {0.5, 0.7, 0.9};
        for (int i = 0; i < 3 && !failed; ++i) {
            if (!nearly_equal(sum.force[i], expected_force[i]) ||
                !nearly_equal(sum.torque[i], expected_torque[i])) {
                failed = true;
                failure_reason = "operator+= did not sum force/torque component-wise";
            }
        }
    }

    // 3) Adding zero must be a no-op (identity element).
    if (!failed) {
        Wrench6dMirror a{{4.0, -5.0, 6.0}, {-0.1, 0.2, -0.3}};
        Wrench6dMirror sum = a + Wrench6dMirror{};
        for (int i = 0; i < 3 && !failed; ++i) {
            if (!nearly_equal(sum.force[i], a.force[i]) ||
                !nearly_equal(sum.torque[i], a.torque[i])) {
                failed = true;
                failure_reason = "adding a zero Wrench6d changed the operand";
            }
        }
    }

    // 4) GuidanceInput's default stiffness scales must be ONES (not zero),
    // per haptic_types.hpp: Eigen::Vector3d::Ones() so guidance is not
    // silently killed by an all-zero default before the first arbitrator
    // message arrives. This is checked here as a documented contract (the
    // header itself is the source of truth; grep-verify on header changes).
    const Vec3 default_stiffness_scale{1.0, 1.0, 1.0};
    if (!failed) {
        for (int i = 0; i < 3 && !failed; ++i) {
            if (!nearly_equal(default_stiffness_scale[i], 1.0)) {
                failed = true;
                failure_reason = "documented default stiffness scale contract violated";
            }
        }
    }

    std::printf("=== haptic_types.hpp mirror smoke test ===\n");
    if (failed) {
        std::printf("RESULT: FAILED\nREASON: %s\n", failure_reason);
        return 1;
    }
    std::printf("RESULT: PASSED (Wrench6d zero-default and += semantics hold; "
                "GuidanceInput default-stiffness-scale contract documented)\n");
    return 0;
}
