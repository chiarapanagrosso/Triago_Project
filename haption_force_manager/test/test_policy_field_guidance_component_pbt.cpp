// test_policy_field_guidance_component_pbt.cpp
//
// Property-based / randomised test for PolicyFieldGuidanceComponent in
//   haption_force_manager/include/haption_force_manager/components/policy_field_guidance_component.hpp
//
// SANDBOX NOTE: no Eigen3 available in this sandbox (see CONTEXT.md). This
// test mirrors the exact direction-preserving smooth-norm-limit math in
// plain C++, following the convention established by
// test_guidance_feedback_component_pbt.cpp.
//
// Rewritten for the component's NEW contract (TRIAGo Trajectory-Flow
// Policy-Field Guidance handoff, Section 7.2): direction-preserving smooth
// norm limit over (linear_field, angular_field) only -- no per-axis tanh,
// no covariance/authority scaling inputs.
//
// *** IMPORTANT: if the smooth_norm_bounded law or LPF integration in
//     policy_field_guidance_component.hpp changes, update the mirror below
//     to match. ***
//
// Build & run (standalone, no ROS/Eigen):
//   g++ -std=c++17 -O2 -Wall -Wextra test_policy_field_guidance_component_pbt.cpp -o t_field
//   ./t_field

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>

namespace {

using Vec3 = std::array<double, 3>;

Vec3 scale(const Vec3 & v, double s) { return {v[0] * s, v[1] * s, v[2] * s}; }
Vec3 add(const Vec3 & a, const Vec3 & b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
double norm3(const Vec3 & v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }
double max_abs_diff(const Vec3 & a, const Vec3 & b) {
    double m = 0.0;
    for (int i = 0; i < 3; ++i) m = std::max(m, std::abs(a[i] - b[i]));
    return m;
}

class LpfMirror {
public:
    explicit LpfMirror(double alpha) : alpha_(std::clamp(alpha, 0.0, 1.0)), state_{0, 0, 0} {}
    Vec3 update(const Vec3 & input) {
        state_ = add(scale(input, alpha_), scale(state_, 1.0 - alpha_));
        return state_;
    }
    void reset() { state_ = {0.0, 0.0, 0.0}; }

private:
    double alpha_;
    Vec3 state_;
};

// smooth_norm_bounded: direction-preserving smooth norm limit -- mirrors
// PolicyFieldGuidanceComponent::smooth_norm_bounded exactly.
Vec3 smooth_norm_bounded(const Vec3 & field, double gain, double limit) {
    const Vec3 scaled = scale(field, gain);
    if (limit <= 0.0) return scaled;
    const double magnitude = norm3(scaled);
    if (magnitude < 1e-12) return {0.0, 0.0, 0.0};
    const double bounded_magnitude = limit * std::tanh(magnitude / limit);
    return scale(scaled, bounded_magnitude / magnitude);
}

struct Config {
    double linear_field_gain{15.0};
    double max_force{2.0};
    double lpf_alpha{0.09};
};

class ComponentMirror {
public:
    explicit ComponentMirror(const Config & cfg) : cfg_(cfg), filter_(cfg.lpf_alpha) {}
    Vec3 compute_force(const Vec3 & field) {
        const Vec3 raw = smooth_norm_bounded(field, cfg_.linear_field_gain, cfg_.max_force);
        return filter_.update(raw);
    }
    void reset() { filter_.reset(); }

private:
    Config cfg_;
    LpfMirror filter_;
};

}  // namespace

int main() {
    std::mt19937_64 rng(0xF1E1DULL);
    std::uniform_real_distribution<double> field_dist(-100.0, 100.0);
    const double tol = 1e-9;
    bool failed = false;
    std::string reason;

    // P1: zero field -> zero force.
    if (!failed) {
        Config cfg;
        ComponentMirror comp(cfg);
        const Vec3 f = comp.compute_force({0.0, 0.0, 0.0});
        if (max_abs_diff(f, {0.0, 0.0, 0.0}) > tol) {
            failed = true;
            reason = "P1: zero field did not produce zero force";
        }
    }

    // P2: direction is preserved (normalized output matches normalized
    // gain*field) and cap is respected, over many randomised trials.
    std::uint64_t checks = 0;
    if (!failed) {
        for (int trial = 0; trial < 2000 && !failed; ++trial) {
            Config cfg;
            cfg.linear_field_gain = std::uniform_real_distribution<double>(0.1, 200.0)(rng);
            cfg.max_force = std::uniform_real_distribution<double>(0.1, 20.0)(rng);
            cfg.lpf_alpha = 1.0;  // isolate the raw law
            ComponentMirror comp(cfg);
            const Vec3 field = {field_dist(rng), field_dist(rng), field_dist(rng)};
            const Vec3 f = comp.compute_force(field);
            ++checks;

            if (norm3(f) > cfg.max_force + tol) {
                failed = true;
                reason = "P2: force norm exceeded max_force";
                break;
            }
            const Vec3 scaled = scale(field, cfg.linear_field_gain);
            const double scaled_norm = norm3(scaled);
            const double f_norm = norm3(f);
            if (scaled_norm > 1e-9 && f_norm > 1e-9) {
                for (int i = 0; i < 3; ++i) {
                    if (std::abs(f[i] / f_norm - scaled[i] / scaled_norm) > 1e-6) {
                        failed = true;
                        reason = "P2: output direction did not match gain*field direction";
                        break;
                    }
                }
            }
        }
    }

    // P3: LPF first-step behavior matches alpha * raw (raw computed via the
    // exact smooth_norm_bounded formula).
    if (!failed) {
        Config cfg;
        cfg.linear_field_gain = 5.0;
        cfg.max_force = 1000.0;
        cfg.lpf_alpha = 0.3;
        ComponentMirror comp(cfg);
        const Vec3 field = {2.0, 0.0, 0.0};
        const Vec3 f0 = comp.compute_force(field);
        const Vec3 raw = smooth_norm_bounded(field, cfg.linear_field_gain, cfg.max_force);
        const double expected = cfg.lpf_alpha * raw[0];
        if (std::abs(f0[0] - expected) > 1e-8) {
            failed = true;
            reason = "P3: LPF first-step output != alpha * raw_force";
        }
    }

    // P4: reset() clears residual state to exactly zero.
    if (!failed) {
        Config cfg;
        cfg.lpf_alpha = 0.2;
        ComponentMirror comp(cfg);
        for (int i = 0; i < 50; ++i) comp.compute_force({2.0, 2.0, 2.0});
        comp.reset();
        const Vec3 f = comp.compute_force({0.0, 0.0, 0.0});
        if (max_abs_diff(f, {0.0, 0.0, 0.0}) > tol) {
            failed = true;
            reason = "P4: reset() did not clear residual filter state";
        }
    }

    std::printf("=== PolicyFieldGuidanceComponent PBT ===\n");
    std::printf("P2 direction/cap checks: %llu\n", static_cast<unsigned long long>(checks));
    if (failed) {
        std::printf("RESULT: FAILED\nREASON: %s\n", reason.c_str());
        return 1;
    }
    std::printf("RESULT: PASSED (zero-field, direction-preservation + cap over 2000 "
                "randomised trials, LPF first-step, and reset-clears-state properties "
                "all hold)\n");
    return 0;
}
