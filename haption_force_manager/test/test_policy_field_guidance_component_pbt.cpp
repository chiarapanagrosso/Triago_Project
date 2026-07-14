// test_policy_field_guidance_component_pbt.cpp
//
// Property-based / randomised test for PolicyFieldGuidanceComponent in
//   haption_force_manager/include/haption_force_manager/components/policy_field_guidance_component.hpp
//
// SANDBOX NOTE: no Eigen3 available in this sandbox (see CONTEXT.md). This
// test mirrors the exact tanh-bounded feed-forward math in plain C++,
// following the convention established by test_guidance_feedback_component_pbt.cpp.
//
// *** IMPORTANT: if the tanh law, scaling, or LPF integration in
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
Vec3 cwise_mul(const Vec3 & a, const Vec3 & b) { return {a[0] * b[0], a[1] * b[1], a[2] * b[2]}; }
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

Vec3 tanh_bounded(const Vec3 & field, double gain, double limit) {
    if (limit <= 0.0) return scale(field, gain);
    return {
        limit * std::tanh(gain * field[0] / limit),
        limit * std::tanh(gain * field[1] / limit),
        limit * std::tanh(gain * field[2] / limit),
    };
}

struct Config {
    double linear_field_gain{33.6};
    double max_force{4.2};
    double lpf_alpha{0.09};
    bool use_covariance_scaling{false};
};

class ComponentMirror {
public:
    explicit ComponentMirror(const Config & cfg) : cfg_(cfg), filter_(cfg.lpf_alpha) {}
    Vec3 compute_force(const Vec3 & field, const Vec3 & kscale = {1.0, 1.0, 1.0}) {
        Vec3 raw = tanh_bounded(field, cfg_.linear_field_gain, cfg_.max_force);
        if (cfg_.use_covariance_scaling) raw = cwise_mul(raw, kscale);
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

    // P2: force sign matches field sign per axis.
    if (!failed) {
        Config cfg;
        cfg.lpf_alpha = 1.0;
        ComponentMirror comp(cfg);
        const Vec3 f = comp.compute_force({1.0, -1.0, 0.5});
        if (!(f[0] > 0.0 && f[1] < 0.0 && f[2] > 0.0)) {
            failed = true;
            reason = "P2: force sign did not match field sign";
        }
    }

    // P3: cap respected for arbitrarily large fields (randomised).
    std::uint64_t cap_checks = 0;
    if (!failed) {
        for (int trial = 0; trial < 2000 && !failed; ++trial) {
            Config cfg;
            cfg.linear_field_gain = std::uniform_real_distribution<double>(0.1, 200.0)(rng);
            cfg.max_force = std::uniform_real_distribution<double>(0.1, 20.0)(rng);
            cfg.lpf_alpha = 1.0;
            ComponentMirror comp(cfg);
            const Vec3 field = {field_dist(rng), field_dist(rng), field_dist(rng)};
            const Vec3 f = comp.compute_force(field);
            ++cap_checks;
            for (int i = 0; i < 3; ++i) {
                if (std::abs(f[i]) > cfg.max_force + tol) {
                    failed = true;
                    reason = "P3: per-axis cap violated";
                }
            }
        }
    }

    // P4: LPF first-step behavior matches alpha * raw (raw computed via the
    // exact per-axis tanh formula, since the field here is not necessarily
    // in the small-signal linear regime).
    if (!failed) {
        Config cfg;
        cfg.linear_field_gain = 5.0;
        cfg.max_force = 1000.0;
        cfg.lpf_alpha = 0.3;
        ComponentMirror comp(cfg);
        const Vec3 field = {2.0, 0.0, 0.0};
        const Vec3 f0 = comp.compute_force(field);
        const double raw = cfg.max_force * std::tanh(cfg.linear_field_gain * 2.0 / cfg.max_force);
        const double expected = cfg.lpf_alpha * raw;
        if (std::abs(f0[0] - expected) > 1e-8) {
            failed = true;
            reason = "P4: LPF first-step output != alpha * raw_force";
        }
    }

    std::printf("=== PolicyFieldGuidanceComponent PBT ===\n");
    std::printf("P3 cap checks: %llu\n", static_cast<unsigned long long>(cap_checks));
    if (failed) {
        std::printf("RESULT: FAILED\nREASON: %s\n", reason.c_str());
        return 1;
    }
    std::printf("RESULT: PASSED (zero-field, sign, per-axis cap over 2000 randomised trials, "
                "and LPF first-step properties all hold)\n");
    return 0;
}
