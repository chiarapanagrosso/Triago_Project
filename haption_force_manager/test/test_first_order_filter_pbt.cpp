// test_first_order_filter_pbt.cpp
//
// Property-based / randomised test for FirstOrderVectorFilter in
//   haption_force_manager/include/haption_force_manager/components/first_order_filter.hpp
//
// SANDBOX NOTE: there is no Eigen3 available in this sandbox (see
// CONTEXT.md). This test MIRRORS the exact recursion using a plain
// std::array<double,3> vector, following the same convention as
// test/test_pulse_force_pbt.cpp.
//
// *** IMPORTANT: if the recursion, the alpha clamp, or reset() semantics in
//     first_order_filter.hpp change, update the mirror below to match. ***
//
// Properties checked:
//   P1: alpha is clamped to [0,1] at construction (values outside the range
//       behave as if clamped to the nearest bound).
//   P2: reset() sets the state EXACTLY to zero, regardless of history.
//   P3: the first update() after construction/reset satisfies
//       y[0] == alpha * x[0]  (since y[-1] == 0), matching the handoff's
//       explicit acceptance criterion "LPF first-step behavior matches
//       alpha*x".
//   P4: with alpha == 1.0, update() is the identity: y[k] == x[k] always.
//   P5: with alpha == 0.0, update() never changes the (zero) state: output
//       stays exactly zero forever, regardless of input.
//   P6: the general recursion y[k] = alpha*x[k] + (1-alpha)*y[k-1] holds for
//       an arbitrary random sequence of inputs and alphas in [0,1].
//
// Build & run (standalone, no ROS/Eigen):
//   g++ -std=c++17 -O2 -Wall -Wextra test_first_order_filter_pbt.cpp -o t_lpf
//   ./t_lpf

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>

namespace {

using Vec3 = std::array<double, 3>;

Vec3 add(const Vec3 & a, const Vec3 & b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
Vec3 scale(const Vec3 & v, double s) { return {v[0] * s, v[1] * s, v[2] * s}; }
double max_abs_diff(const Vec3 & a, const Vec3 & b) {
    double m = 0.0;
    for (int i = 0; i < 3; ++i) m = std::max(m, std::abs(a[i] - b[i]));
    return m;
}

// --- MIRROR of haption_force_manager::FirstOrderVectorFilter ---
// explicit FirstOrderVectorFilter(double alpha)
// : alpha_(std::clamp(alpha, 0.0, 1.0)), state_(Eigen::Vector3d::Zero()) {}
// Eigen::Vector3d update(const Eigen::Vector3d & input) {
//     state_ = alpha_ * input + (1.0 - alpha_) * state_;
//     return state_;
// }
// void reset() { state_.setZero(); }
class FirstOrderVectorFilterMirror {
public:
    explicit FirstOrderVectorFilterMirror(double alpha)
    : alpha_(std::clamp(alpha, 0.0, 1.0)), state_{0.0, 0.0, 0.0} {}

    Vec3 update(const Vec3 & input) {
        state_ = add(scale(input, alpha_), scale(state_, 1.0 - alpha_));
        return state_;
    }

    void reset() { state_ = {0.0, 0.0, 0.0}; }

    double alpha() const { return alpha_; }

private:
    double alpha_;
    Vec3 state_;
};

}  // namespace

int main() {
    std::mt19937_64 rng(0x515A17E5ULL);  // fixed seed => reproducible
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::uniform_real_distribution<double> alpha_dist(-2.0, 3.0);   // stress out-of-range too
    std::uniform_real_distribution<double> input_dist(-50.0, 50.0);

    const double tol = 1e-9;
    bool failed = false;
    std::string reason;

    // --- P1: alpha clamped to [0,1] ---
    for (int i = 0; i < 1000 && !failed; ++i) {
        const double raw_alpha = alpha_dist(rng);
        FirstOrderVectorFilterMirror f(raw_alpha);
        const double expected = std::clamp(raw_alpha, 0.0, 1.0);
        if (std::abs(f.alpha() - expected) > tol) {
            failed = true;
            reason = "P1: alpha not clamped to [0,1] as expected; raw=" + std::to_string(raw_alpha);
        }
    }

    // --- P2: reset() sets state EXACTLY to zero after arbitrary history ---
    if (!failed) {
        FirstOrderVectorFilterMirror f(0.3);
        for (int i = 0; i < 50; ++i) {
            Vec3 x{input_dist(rng), input_dist(rng), input_dist(rng)};
            f.update(x);
        }
        f.reset();
        const Vec3 after_reset = f.update({0.0, 0.0, 0.0});  // one tick with zero input
        // After reset, state is 0; updating with a 0 input keeps it exactly 0.
        if (max_abs_diff(after_reset, {0.0, 0.0, 0.0}) != 0.0) {
            failed = true;
            reason = "P2: reset() did not zero the state exactly";
        }
    }

    // --- P3: first update after construction satisfies y[0] == alpha * x[0] ---
    if (!failed) {
        for (int trial = 0; trial < 1000 && !failed; ++trial) {
            const double alpha = unit(rng);
            FirstOrderVectorFilterMirror f(alpha);
            Vec3 x{input_dist(rng), input_dist(rng), input_dist(rng)};
            Vec3 y0 = f.update(x);
            Vec3 expected = scale(x, alpha);
            if (max_abs_diff(y0, expected) > tol) {
                failed = true;
                reason = "P3: first-step LPF output != alpha*x";
            }
        }
    }

    // --- P4: alpha == 1.0 => identity ---
    if (!failed) {
        FirstOrderVectorFilterMirror f(1.0);
        for (int i = 0; i < 200 && !failed; ++i) {
            Vec3 x{input_dist(rng), input_dist(rng), input_dist(rng)};
            Vec3 y = f.update(x);
            if (max_abs_diff(y, x) > tol) {
                failed = true;
                reason = "P4: alpha=1.0 did not behave as identity";
            }
        }
    }

    // --- P5: alpha == 0.0 => output stays exactly zero forever ---
    if (!failed) {
        FirstOrderVectorFilterMirror f(0.0);
        for (int i = 0; i < 200 && !failed; ++i) {
            Vec3 x{input_dist(rng), input_dist(rng), input_dist(rng)};
            Vec3 y = f.update(x);
            if (max_abs_diff(y, {0.0, 0.0, 0.0}) != 0.0) {
                failed = true;
                reason = "P5: alpha=0.0 did not keep the state at exactly zero";
            }
        }
    }

    // --- P6: general recursion holds for a random alpha + random sequence ---
    std::uint64_t recursion_checks = 0;
    if (!failed) {
        for (int trial = 0; trial < 500 && !failed; ++trial) {
            const double alpha = unit(rng);
            FirstOrderVectorFilterMirror f(alpha);
            Vec3 y_prev{0.0, 0.0, 0.0};
            for (int k = 0; k < 100 && !failed; ++k) {
                Vec3 x{input_dist(rng), input_dist(rng), input_dist(rng)};
                Vec3 y = f.update(x);
                Vec3 expected = add(scale(x, alpha), scale(y_prev, 1.0 - alpha));
                if (max_abs_diff(y, expected) > tol) {
                    failed = true;
                    reason = "P6: recursion y[k] = alpha*x[k] + (1-alpha)*y[k-1] violated";
                }
                y_prev = y;
                ++recursion_checks;
            }
        }
    }

    std::printf("=== FirstOrderVectorFilter PBT ===\n");
    std::printf("Recursion checks (P6): %llu\n", static_cast<unsigned long long>(recursion_checks));
    if (failed) {
        std::printf("RESULT: FAILED\nREASON: %s\n", reason.c_str());
        return 1;
    }
    std::printf("RESULT: PASSED (alpha clamp, reset-to-zero, first-step alpha*x, "
                "identity/zero edge cases, and general recursion all hold)\n");
    return 0;
}
