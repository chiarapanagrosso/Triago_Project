// test_guidance_feedback_component_pbt.cpp
//
// Property-based / randomised test for GuidanceFeedbackComponent in
//   haption_force_manager/include/haption_force_manager/components/guidance_feedback_component.hpp
//
// SANDBOX NOTE: there is no Eigen3 available in this sandbox (see
// CONTEXT.md). This test MIRRORS the exact math using plain std::array<double,3>
// vectors and a {w,x,y,z} quaternion struct, following the convention
// established by test/test_pulse_force_pbt.cpp and
// test/test_sync_feedback_component_pbt.cpp.
//
// *** IMPORTANT: if the guidance law, saturation order, scaling, cap, or LPF
//     integration in guidance_feedback_component.hpp changes, update the
//     mirror below to match. ***
//
// Properties checked (these are the EXACT acceptance criteria listed in the
// handoff document, Section 6 Point 24.2 "Guidance component tests"):
//   P1: zero guidance error produces zero force.
//   P2: the force points ATTRACTIVELY toward the guidance target (i.e. for a
//       pure position error with zero velocity error/scaling/cap effects,
//       force is a positive multiple of (target - operator) after the
//       stiffness gain).
//   P3: per-axis covariance scaling suppresses/scales the correct axes
//       (setting one axis's scale to 0 zeroes exactly that axis' force
//       contribution, others unaffected).
//   P4: position error is SATURATED (by norm) before stiffness
//       multiplication -- i.e. once ||position_error|| exceeds
//       max_position_error, the stiffness-term magnitude no longer grows
//       with a larger raw error; it saturates at
//       linear_stiffness * max_position_error (plus the untouched damping
//       term).
//   P5: the guidance-only force cap (max_force) is respected even when the
//       stiffness/damping terms would otherwise exceed it.
//   P6: LPF first-step behavior matches alpha*x (same contract as
//       FirstOrderVectorFilter's P3, checked end-to-end through the
//       component here).
//   P7 (structural, code-review-backed): use_covariance_scaling=false skips
//       scaling entirely (raw force unaffected by stiffness_scale_linear).
//   P8: enable_torque=false returns exactly zero torque.
//
// Build & run (standalone, no ROS/Eigen):
//   g++ -std=c++17 -O2 -Wall -Wextra test_guidance_feedback_component_pbt.cpp -o t_guide
//   ./t_guide

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>

namespace {

using Vec3 = std::array<double, 3>;
struct Quat { double w, x, y, z; };

Vec3 sub(const Vec3 & a, const Vec3 & b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vec3 add(const Vec3 & a, const Vec3 & b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
Vec3 scale(const Vec3 & v, double s) { return {v[0] * s, v[1] * s, v[2] * s}; }
Vec3 cwise_mul(const Vec3 & a, const Vec3 & b) { return {a[0] * b[0], a[1] * b[1], a[2] * b[2]}; }
double norm3(const Vec3 & v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }
double max_abs_diff(const Vec3 & a, const Vec3 & b) {
    double m = 0.0;
    for (int i = 0; i < 3; ++i) m = std::max(m, std::abs(a[i] - b[i]));
    return m;
}

Vec3 saturate_norm(const Vec3 & v, double limit) {
    if (limit <= 0.0) return v;
    const double magnitude = norm3(v);
    return magnitude > limit ? scale(v, limit / magnitude) : v;
}

Vec3 norm_limit(const Vec3 & v, double limit) { return saturate_norm(v, limit); }

// --- Quaternion helpers (same conventions as test_sync_feedback_component_pbt.cpp) ---
Quat conjugate(const Quat & q) { return {q.w, -q.x, -q.y, -q.z}; }
Quat negate(const Quat & q) { return {-q.w, -q.x, -q.y, -q.z}; }
double qdot(const Quat & a, const Quat & b) { return a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z; }
Quat multiply(const Quat & a, const Quat & b) {
    return {
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    };
}
struct AngleAxis { double angle; Vec3 axis; };
AngleAxis to_angle_axis(const Quat & q_in) {
    Quat q = q_in;
    if (q.w < 0.0) q = negate(q);
    const double vec_norm = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z);
    const double angle = 2.0 * std::atan2(vec_norm, q.w);
    Vec3 axis = vec_norm < 1e-12 ? Vec3{1.0, 0.0, 0.0}
                                 : Vec3{q.x / vec_norm, q.y / vec_norm, q.z / vec_norm};
    return {angle, axis};
}
Quat random_unit_quat(std::mt19937_64 & rng) {
    std::normal_distribution<double> n(0.0, 1.0);
    Quat q{n(rng), n(rng), n(rng), n(rng)};
    const double mag = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    return {q.w / mag, q.x / mag, q.y / mag, q.z / mag};
}

// --- MIRROR of GuidanceFeedbackComponent's torque path ---
struct GuidanceTorqueConfigMirror {
    double angular_stiffness{0.3};
    double angular_damping{0.1};
    double max_orientation_error{0.20};
    double max_torque{0.15};
    bool enable_torque{false};
};

Vec3 guidance_torque(
    const GuidanceTorqueConfigMirror & cfg, Quat target_orientation, Quat operator_orientation) {
    if (!cfg.enable_torque) return {0.0, 0.0, 0.0};
    if (qdot(target_orientation, operator_orientation) < 0.0) {
        operator_orientation = negate(operator_orientation);
    }
    AngleAxis rotation_error = to_angle_axis(multiply(target_orientation, conjugate(operator_orientation)));
    double angle = rotation_error.angle;
    if (angle > M_PI) angle -= 2.0 * M_PI;
    if (cfg.max_orientation_error > 0.0) {
        angle = std::clamp(angle, -cfg.max_orientation_error, cfg.max_orientation_error);
    }
    Vec3 raw_torque = scale(rotation_error.axis, cfg.angular_stiffness * angle);
    return norm_limit(raw_torque, cfg.max_torque);
}

// --- MIRROR of FirstOrderVectorFilter (see test_first_order_filter_pbt.cpp) ---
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

// --- MIRROR of GuidanceFeedbackConfig / GuidanceInput (position/velocity
// terms only -- torque path mirrored separately where needed) ---
struct GuidanceConfigMirror {
    double linear_stiffness{30.0};
    double linear_damping{3.0};
    double max_position_error{0.05};
    double max_force{4.0};
    double lpf_alpha{0.15};
    bool use_covariance_scaling{true};
    bool use_authority_scaling{false};
};

struct GuidanceInputMirror {
    Vec3 target_position{0.0, 0.0, 0.0};
    Vec3 target_velocity{0.0, 0.0, 0.0};
    Vec3 operator_position{0.0, 0.0, 0.0};
    Vec3 operator_velocity{0.0, 0.0, 0.0};
    Vec3 stiffness_scale_linear{1.0, 1.0, 1.0};
    double authority_linear{1.0};
};

// --- MIRROR of GuidanceFeedbackComponent::compute() linear/force path ---
class GuidanceComponentMirror {
public:
    explicit GuidanceComponentMirror(const GuidanceConfigMirror & cfg)
    : cfg_(cfg), filter_(cfg.lpf_alpha) {}

    Vec3 compute_force(const GuidanceInputMirror & in) {
        Vec3 position_error = sub(in.target_position, in.operator_position);
        position_error = saturate_norm(position_error, cfg_.max_position_error);
        const Vec3 velocity_error = sub(in.target_velocity, in.operator_velocity);

        Vec3 raw_force = add(
            scale(position_error, cfg_.linear_stiffness),
            scale(velocity_error, cfg_.linear_damping));

        if (cfg_.use_covariance_scaling) {
            raw_force = cwise_mul(raw_force, in.stiffness_scale_linear);
        }
        if (cfg_.use_authority_scaling) {
            raw_force = scale(raw_force, std::clamp(in.authority_linear, 0.0, 1.0));
        }
        raw_force = norm_limit(raw_force, cfg_.max_force);
        return filter_.update(raw_force);
    }

    void reset() { filter_.reset(); }

private:
    GuidanceConfigMirror cfg_;
    LpfMirror filter_;
};

}  // namespace

int main() {
    std::mt19937_64 rng(0x6F1DA4CEULL);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::uniform_real_distribution<double> pos_dist(-1.0, 1.0);

    const double tol = 1e-9;
    bool failed = false;
    std::string reason;

    // --- P1: zero guidance error => zero force ---
    if (!failed) {
        GuidanceConfigMirror cfg;
        cfg.linear_damping = 5.0;  // even with damping enabled, zero vel error too
        GuidanceComponentMirror comp(cfg);
        GuidanceInputMirror in;  // all zero by default
        const Vec3 f = comp.compute_force(in);
        if (max_abs_diff(f, {0.0, 0.0, 0.0}) > tol) {
            failed = true;
            reason = "P1: zero guidance error did not produce zero force";
        }
    }

    // --- P2: force points attractively toward the target ---
    if (!failed) {
        GuidanceConfigMirror cfg;
        cfg.linear_stiffness = 10.0;
        cfg.linear_damping = 0.0;
        cfg.max_position_error = 10.0;  // large enough to not saturate this small error
        cfg.max_force = 1000.0;         // large enough to not cap
        cfg.lpf_alpha = 1.0;            // no filtering delay, isolate the raw law
        GuidanceComponentMirror comp(cfg);
        GuidanceInputMirror in;
        in.target_position = {1.0, 0.0, 0.0};
        in.operator_position = {0.0, 0.0, 0.0};
        const Vec3 f = comp.compute_force(in);
        // Attractive: force should be POSITIVE along +X (toward the target).
        if (f[0] <= 0.0 || std::abs(f[0] - 10.0) > tol) {
            failed = true;
            reason = "P2: guidance force is not attractive toward the target";
        }
    }

    // --- P3: per-axis covariance scaling zeroes exactly the scaled axis ---
    if (!failed) {
        GuidanceConfigMirror cfg;
        cfg.linear_stiffness = 20.0;
        cfg.linear_damping = 0.0;
        cfg.max_position_error = 10.0;
        cfg.max_force = 1000.0;
        cfg.lpf_alpha = 1.0;
        cfg.use_covariance_scaling = true;
        GuidanceComponentMirror comp(cfg);
        GuidanceInputMirror in;
        in.target_position = {1.0, 1.0, 1.0};
        in.stiffness_scale_linear = {0.0, 1.0, 0.5};  // X suppressed, Y full, Z half
        const Vec3 f = comp.compute_force(in);
        if (std::abs(f[0]) > tol) {
            failed = true;
            reason = "P3: X-axis scale=0 did not suppress the X force component";
        } else if (std::abs(f[1] - 20.0) > tol) {
            failed = true;
            reason = "P3: Y-axis scale=1 changed the Y force component unexpectedly";
        } else if (std::abs(f[2] - 10.0) > tol) {
            failed = true;
            reason = "P3: Z-axis scale=0.5 did not halve the Z force component";
        }
    }

    // --- P4: position error saturated (by norm) BEFORE stiffness multiplication ---
    if (!failed) {
        GuidanceConfigMirror cfg;
        cfg.linear_stiffness = 100.0;
        cfg.linear_damping = 0.0;
        cfg.max_position_error = 0.05;  // small saturation limit
        cfg.max_force = 1000.0;         // large enough that THIS is the binding constraint
        cfg.lpf_alpha = 1.0;
        cfg.use_covariance_scaling = false;
        GuidanceComponentMirror comp1(cfg);
        GuidanceComponentMirror comp2(cfg);

        GuidanceInputMirror in_small;
        in_small.target_position = {0.05, 0.0, 0.0};  // exactly at the saturation limit
        GuidanceInputMirror in_large;
        in_large.target_position = {5.0, 0.0, 0.0};  // 100x larger raw error

        const Vec3 f_small = comp1.compute_force(in_small);
        const Vec3 f_large = comp2.compute_force(in_large);
        // Both should produce the SAME saturated force magnitude:
        // stiffness * max_position_error = 100 * 0.05 = 5.0
        if (std::abs(f_small[0] - 5.0) > tol || std::abs(f_large[0] - 5.0) > tol) {
            failed = true;
            reason = "P4: position error was not saturated before stiffness multiplication";
        }
    }

    // --- P5: guidance-only force cap (max_force) respected ---
    std::uint64_t p5_checks = 0;
    if (!failed) {
        for (int trial = 0; trial < 2000 && !failed; ++trial) {
            GuidanceConfigMirror cfg;
            cfg.linear_stiffness = std::uniform_real_distribution<double>(1.0, 500.0)(rng);
            cfg.linear_damping = std::uniform_real_distribution<double>(0.0, 50.0)(rng);
            cfg.max_position_error = std::uniform_real_distribution<double>(0.01, 1.0)(rng);
            cfg.max_force = std::uniform_real_distribution<double>(0.1, 10.0)(rng);
            cfg.lpf_alpha = 1.0;  // isolate cap from filtering
            cfg.use_covariance_scaling = false;
            GuidanceComponentMirror comp(cfg);
            GuidanceInputMirror in;
            in.target_position = {pos_dist(rng) * 10.0, pos_dist(rng) * 10.0, pos_dist(rng) * 10.0};
            in.operator_velocity = {pos_dist(rng) * 10.0, pos_dist(rng) * 10.0, pos_dist(rng) * 10.0};
            const Vec3 f = comp.compute_force(in);
            ++p5_checks;
            if (norm3(f) > cfg.max_force + tol) {
                failed = true;
                reason = "P5: guidance-only force cap violated";
            }
        }
    }

    // --- P6: LPF first-step behavior matches alpha*x ---
    if (!failed) {
        for (int trial = 0; trial < 500 && !failed; ++trial) {
            GuidanceConfigMirror cfg;
            cfg.linear_stiffness = 50.0;
            cfg.linear_damping = 0.0;
            cfg.max_position_error = 1000.0;  // no saturation
            cfg.max_force = 1000.0;           // no cap
            cfg.lpf_alpha = unit(rng);
            cfg.use_covariance_scaling = false;
            GuidanceComponentMirror comp(cfg);
            GuidanceInputMirror in;
            in.target_position = {pos_dist(rng), pos_dist(rng), pos_dist(rng)};
            const Vec3 raw = scale(in.target_position, cfg.linear_stiffness);  // K*(target-0)
            const Vec3 f0 = comp.compute_force(in);
            const Vec3 expected = scale(raw, cfg.lpf_alpha);
            if (max_abs_diff(f0, expected) > 1e-8) {
                failed = true;
                reason = "P6: LPF first-step output != alpha * raw_force";
            }
        }
    }

    // --- P7: use_covariance_scaling=false ignores stiffness_scale_linear ---
    if (!failed) {
        GuidanceConfigMirror cfg;
        cfg.linear_stiffness = 10.0;
        cfg.linear_damping = 0.0;
        cfg.max_position_error = 1000.0;
        cfg.max_force = 1000.0;
        cfg.lpf_alpha = 1.0;
        cfg.use_covariance_scaling = false;
        GuidanceComponentMirror comp(cfg);
        GuidanceInputMirror in;
        in.target_position = {1.0, 0.0, 0.0};
        in.stiffness_scale_linear = {0.0, 0.0, 0.0};  // would zero everything if applied
        const Vec3 f = comp.compute_force(in);
        if (std::abs(f[0] - 10.0) > tol) {
            failed = true;
            reason = "P7: use_covariance_scaling=false did not ignore stiffness_scale_linear";
        }
    }

    // --- P8: enable_torque=false returns exactly zero torque ---
    if (!failed) {
        for (int trial = 0; trial < 300 && !failed; ++trial) {
            GuidanceTorqueConfigMirror cfg;
            cfg.enable_torque = false;
            cfg.angular_stiffness = 999.0;
            const Quat target_q = random_unit_quat(rng);
            const Quat operator_q = random_unit_quat(rng);
            const Vec3 torque = guidance_torque(cfg, target_q, operator_q);
            if (torque[0] != 0.0 || torque[1] != 0.0 || torque[2] != 0.0) {
                failed = true;
                reason = "P8: enable_torque=false did not return exactly zero torque";
            }
        }
    }

    // --- P8b: with enable_torque=true, the guidance torque cap is respected
    // and q/-q shortest-path handling holds (same shape of check as the sync
    // component's P4, applied to the guidance torque law). ---
    if (!failed) {
        for (int trial = 0; trial < 500 && !failed; ++trial) {
            GuidanceTorqueConfigMirror cfg;
            cfg.enable_torque = true;
            cfg.angular_stiffness = std::uniform_real_distribution<double>(0.1, 50.0)(rng);
            cfg.max_orientation_error = std::uniform_real_distribution<double>(0.05, 1.0)(rng);
            cfg.max_torque = std::uniform_real_distribution<double>(0.01, 1.0)(rng);
            const Quat target_q = random_unit_quat(rng);
            const Quat operator_q = random_unit_quat(rng);
            const Vec3 torque = guidance_torque(cfg, target_q, operator_q);
            if (norm3(torque) > cfg.max_torque + tol) {
                failed = true;
                reason = "P8b: guidance torque cap violated";
                break;
            }
            const Vec3 torque_negated = guidance_torque(cfg, target_q, negate(operator_q));
            if (max_abs_diff(torque, torque_negated) > tol) {
                failed = true;
                reason = "P8b: q/-q shortest-path handling broken in guidance torque law";
            }
        }
    }

    std::printf("=== GuidanceFeedbackComponent PBT ===\n");
    std::printf("P5 force-cap checks: %llu\n", static_cast<unsigned long long>(p5_checks));
    if (failed) {
        std::printf("RESULT: FAILED\nREASON: %s\n", reason.c_str());
        return 1;
    }
    std::printf("RESULT: PASSED (zero-error, attraction direction, covariance scaling, "
                "saturation-before-stiffness, force cap, LPF first-step, scaling-toggle, "
                "torque-disable, torque-cap, and q/-q shortest-path properties all hold)\n");
    return 0;
}
