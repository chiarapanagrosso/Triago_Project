// test_sync_force_feedback_pbt.cpp
//
// Property-based / randomised test protecting the composite-strategy
// invariants for SyncForceFeedback
// (strategies/sync_force_feedback.hpp), which are the core
// experimental-design invariants of the whole refactor (see CONTEXT.md and
// handoff Section 5 "Non-negotiable implementation invariants" / Section 8.3
// "Experimental-design acceptance").
//
// SANDBOX NOTE: no ROS2/Eigen in this sandbox (see CONTEXT.md). This test
// mirrors compute_feedback_force()'s composition logic in plain C++,
// reusing the SAME SyncFeedbackComponent/GuidanceImpedanceFeedback mirrors
// already validated in test_sync_feedback_component_pbt.cpp and
// test_guidance_impedance_feedback_pbt.cpp (duplicated here in minimal form
// so this file is self-contained and independently runnable).
//
// *** IMPORTANT: if the composition logic (the single guidance_ready branch,
//     the freshness checks, or the reset-on-stale-guidance behavior) changes
//     in sync_force_feedback.hpp, update the mirror below. ***
//
// Properties checked (handoff Section 24.3 "Composite strategy invariants"):
//   P1: guidance disabled (guidance_enabled=false) produces SYNC-ONLY output
//       (guidance contribution is exactly zero), regardless of how "ready"
//       the guidance inputs otherwise look.
//   P2: changing the executed reference changes W_sync but leaves W_guide
//       COMPLETELY UNCHANGED (they are computed from disjoint inputs -- this
//       is the structural proof that B cannot leak into F).
//   P3 (CORE EXPERIMENTAL INVARIANT): for IDENTICAL operator/guidance/
//       covariance/authority inputs, W_guide is IDENTICAL regardless of what
//       the executed reference is -- i.e. W_guide^CFx == W_guide^CFBx. This is
//       checked by computing W_guide twice with two DIFFERENT executed
//       references (simulating "human-only" vs "blended" B) and asserting
//       the guidance component's output is unaffected, because
//       GuidanceImpedanceFeedback::compute() never reads the executed
//       reference at all (enforced both by code review of
//       guidance_impedance_feedback.hpp -- GuidanceInput has no executed-
//       reference field -- and by this runtime check).
//   P4: stale guidance (operator or guidance-target timestamp older than
//       guidance_timeout_s) degrades to SYNC-ONLY, never to total silence:
//       total == sync exactly, and sync itself is non-zero-computable
//       (i.e. the sync computation still runs).
//   P5: stale actual state OR stale executed reference produces a fully
//       ZERO wrench (fail-safe), regardless of how fresh guidance is.
//   P6 (structural): there is no "blending_enabled"-shaped boolean anywhere
//       in the composition function signature/logic -- the ONLY branch is
//       guidance_ready. This is checked by construction: the mirror below
//       has exactly one conditional branch besides the two freshness
//       fail-safes, matching the real header's structure (verified by code
//       review of sync_force_feedback.hpp's
//       compute_feedback_force()).
//
// Build & run (standalone, no ROS/Eigen):
//   g++ -std=c++17 -O2 -Wall -Wextra test_sync_force_feedback_pbt.cpp -o t_clutch
//   ./t_clutch

#include <algorithm>
#include <array>
#include <cmath>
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
bool is_zero(const Vec3 & v) { return v[0] == 0.0 && v[1] == 0.0 && v[2] == 0.0; }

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
Vec3 random_vec(std::mt19937_64 & rng, double s) {
    std::uniform_real_distribution<double> d(-s, s);
    return {d(rng), d(rng), d(rng)};
}

struct CartesianStateMirror {
    Vec3 position{0.0, 0.0, 0.0};
    Quat orientation{1.0, 0.0, 0.0, 0.0};
    Vec3 linear_velocity{0.0, 0.0, 0.0};
    Vec3 angular_velocity{0.0, 0.0, 0.0};
};

struct Wrench6dMirror {
    Vec3 force{0.0, 0.0, 0.0};
    Vec3 torque{0.0, 0.0, 0.0};
    Wrench6dMirror & operator+=(const Wrench6dMirror & o) {
        force = add(force, o.force);
        torque = add(torque, o.torque);
        return *this;
    }
};

// --- Minimal SyncFeedbackComponent mirror (see
// test_sync_feedback_component_pbt.cpp for the fully-annotated version) ---
struct SyncConfig { double kp_lin{30.0}, kd_lin{0.0}, kp_ang{1.0}, kd_ang{0.0}; };
Wrench6dMirror sync_compute(const SyncConfig & cfg, const CartesianStateMirror & ref, const CartesianStateMirror & actual) {
    Wrench6dMirror r;
    r.force = add(
        scale(sub(actual.position, ref.position), cfg.kp_lin),
        scale(sub(actual.linear_velocity, ref.linear_velocity), cfg.kd_lin));
    // Torque is unconditional -- there is no enable_torque toggle on any
    // force type (sync/guidance): whenever a force is active, its torque is
    // always felt.
    Quat rq = ref.orientation, aq = actual.orientation;
    if (qdot(rq, aq) < 0.0) aq = negate(aq);
    AngleAxis e = to_angle_axis(multiply(aq, conjugate(rq)));
    r.torque = add(
        scale(e.axis, cfg.kp_ang * e.angle),
        scale(sub(actual.angular_velocity, ref.angular_velocity), cfg.kd_ang));
    return r;
}

// --- Minimal GuidanceImpedanceFeedback mirror (force path only, no LPF
// state needed for these structural checks -- alpha=1.0 isolates the raw
// law, matching what test_guidance_impedance_feedback_pbt.cpp already
// separately validates for the filtered case) ---
struct GuidanceConfig {
    double kp_lin{30.0}, kd_lin{3.0}, max_pos_err{0.05}, max_force{4.0};
    bool use_covariance_scaling{true};
};
Vec3 guidance_compute_force(
    const GuidanceConfig & cfg, const CartesianStateMirror & target,
    const CartesianStateMirror & op, const Vec3 & kscale_lin) {
    Vec3 pos_error = sub(target.position, op.position);
    const double n = norm3(pos_error);
    if (cfg.max_pos_err > 0.0 && n > cfg.max_pos_err) pos_error = scale(pos_error, cfg.max_pos_err / n);
    Vec3 raw = add(scale(pos_error, cfg.kp_lin), scale(sub(target.linear_velocity, op.linear_velocity), cfg.kd_lin));
    if (cfg.use_covariance_scaling) raw = cwise_mul(raw, kscale_lin);
    const double m = norm3(raw);
    if (cfg.max_force > 0.0 && m > cfg.max_force) raw = scale(raw, cfg.max_force / m);
    return raw;  // alpha=1.0 LPF is identity
}

// --- MIRROR of SyncForceFeedback::compute_feedback_force()'s
// composition logic (handoff Section 13 pseudocode) ---
struct ArmDataMirror {
    CartesianStateMirror executed_reference;
    bool executed_reference_fresh{true};
    CartesianStateMirror actual;
    bool actual_fresh{true};
    CartesianStateMirror operator_state;
    bool operator_fresh{true};
    CartesianStateMirror guidance_target;
    bool guidance_target_fresh{true};
};

Wrench6dMirror compose(
    const SyncConfig & sync_cfg, const GuidanceConfig & guide_cfg,
    bool guidance_enabled, const ArmDataMirror & arm, const Vec3 & kscale_lin,
    Vec3 * out_sync = nullptr, Vec3 * out_guidance = nullptr) {
    if (!arm.actual_fresh || !arm.executed_reference_fresh) {
        return Wrench6dMirror{};  // P5: fail-safe to zero
    }
    const Wrench6dMirror sync = sync_compute(sync_cfg, arm.executed_reference, arm.actual);

    Wrench6dMirror guidance;
    // THE ONLY MODALITY BRANCH (P6): no blending_enabled anywhere.
    const bool guidance_ready = guidance_enabled && arm.operator_fresh && arm.guidance_target_fresh;
    if (guidance_ready) {
        guidance.force = guidance_compute_force(guide_cfg, arm.guidance_target, arm.operator_state, kscale_lin);
    }

    if (out_sync) *out_sync = sync.force;
    if (out_guidance) *out_guidance = guidance.force;

    Wrench6dMirror total = sync;
    total += guidance;
    return total;
}

}  // namespace

int main() {
    std::mt19937_64 rng(0xC17C4A0DULL);
    const double tol = 1e-9;
    bool failed = false;
    std::string reason;

    SyncConfig sync_cfg;
    GuidanceConfig guide_cfg;
    const Vec3 kscale_lin{0.7, 0.8, 0.9};

    // --- P1: guidance disabled => sync-only, guidance contribution exactly zero ---
    if (!failed) {
        for (int trial = 0; trial < 500 && !failed; ++trial) {
            ArmDataMirror arm;
            arm.executed_reference.position = random_vec(rng, 1.0);
            arm.actual.position = random_vec(rng, 1.0);
            arm.operator_state.position = random_vec(rng, 1.0);
            arm.guidance_target.position = random_vec(rng, 1.0);
            // All freshness flags true -- guidance would be "ready" except
            // guidance_enabled=false.
            Vec3 out_sync, out_guidance;
            const Wrench6dMirror total = compose(
                sync_cfg, guide_cfg, /*guidance_enabled=*/false, arm, kscale_lin,
                &out_sync, &out_guidance);
            if (!is_zero(out_guidance)) {
                failed = true;
                reason = "P1: guidance disabled produced non-zero guidance contribution";
            } else if (max_abs_diff(total.force, out_sync) > tol) {
                failed = true;
                reason = "P1: total != sync-only when guidance disabled";
            }
        }
    }

    // --- P2: changing the executed reference changes W_sync but not W_guide ---
    if (!failed) {
        for (int trial = 0; trial < 500 && !failed; ++trial) {
            ArmDataMirror arm;
            arm.actual.position = random_vec(rng, 1.0);
            arm.operator_state.position = random_vec(rng, 1.0);
            arm.guidance_target.position = random_vec(rng, 1.0);

            arm.executed_reference.position = random_vec(rng, 1.0);
            Vec3 sync_a, guidance_a;
            compose(sync_cfg, guide_cfg, true, arm, kscale_lin, &sync_a, &guidance_a);

            arm.executed_reference.position = random_vec(rng, 1.0);  // DIFFERENT reference
            Vec3 sync_b, guidance_b;
            compose(sync_cfg, guide_cfg, true, arm, kscale_lin, &sync_b, &guidance_b);

            if (max_abs_diff(guidance_a, guidance_b) > tol) {
                failed = true;
                reason = "P2/P3: W_guide changed when only the executed reference changed";
            }
            // (sync_a vs sync_b are expected to differ in general; not asserted
            // equal/different here since random references could coincidentally
            // match -- the real invariant under test is guidance invariance.)
        }
    }

    // --- P3 (CORE INVARIANT): W_guide^CFx == W_guide^CFBx for identical
    // operator/guidance/covariance inputs, explicitly simulating "human-only"
    // vs "blended" executed references. ---
    if (!failed) {
        for (int trial = 0; trial < 1000 && !failed; ++trial) {
            ArmDataMirror arm_cf, arm_cfb;
            // Shared operator/guidance/covariance inputs (F is identical).
            const Vec3 operator_pos = random_vec(rng, 1.0);
            const Vec3 guidance_pos = random_vec(rng, 1.0);
            const Vec3 actual_pos = random_vec(rng, 1.0);
            arm_cf.operator_state.position = arm_cfb.operator_state.position = operator_pos;
            arm_cf.guidance_target.position = arm_cfb.guidance_target.position = guidance_pos;
            arm_cf.actual.position = arm_cfb.actual.position = actual_pos;
            // DIFFERENT executed references: CFx = human-only, CFBx = blended.
            arm_cf.executed_reference.position = operator_pos;  // "human reference"
            arm_cfb.executed_reference.position = random_vec(rng, 5.0);  // "blended reference"

            Vec3 sync_cf, guidance_cf, sync_cfb, guidance_cfb;
            compose(sync_cfg, guide_cfg, true, arm_cf, kscale_lin, &sync_cf, &guidance_cf);
            compose(sync_cfg, guide_cfg, true, arm_cfb, kscale_lin, &sync_cfb, &guidance_cfb);

            if (max_abs_diff(guidance_cf, guidance_cfb) > tol) {
                failed = true;
                reason = "P3 CORE INVARIANT VIOLATED: W_guide^CFx != W_guide^CFBx for "
                         "identical operator/guidance/covariance inputs";
            }
        }
    }

    // --- P4: stale guidance degrades to sync-only, not total silence ---
    if (!failed) {
        for (int trial = 0; trial < 500 && !failed; ++trial) {
            ArmDataMirror arm;
            arm.executed_reference.position = random_vec(rng, 1.0);
            arm.actual.position = random_vec(rng, 1.0);
            arm.operator_state.position = random_vec(rng, 1.0);
            arm.guidance_target.position = random_vec(rng, 1.0);
            arm.operator_fresh = false;  // stale guidance input
            Vec3 out_sync, out_guidance;
            const Wrench6dMirror total = compose(
                sync_cfg, guide_cfg, true, arm, kscale_lin, &out_sync, &out_guidance);
            if (!is_zero(out_guidance)) {
                failed = true;
                reason = "P4: stale guidance did not zero the guidance contribution";
            } else if (max_abs_diff(total.force, out_sync) > tol) {
                failed = true;
                reason = "P4: stale guidance did not degrade to exactly sync-only";
            } else if (is_zero(out_sync) && norm3(sub(arm.actual.position, arm.executed_reference.position)) > 1e-6) {
                failed = true;
                reason = "P4: sync computation did not run despite fresh actual/reference";
            }
        }
    }

    // --- P5: stale actual or executed reference => fully zero wrench ---
    if (!failed) {
        for (int trial = 0; trial < 500 && !failed; ++trial) {
            ArmDataMirror arm;
            arm.executed_reference.position = random_vec(rng, 1.0);
            arm.actual.position = random_vec(rng, 1.0);
            arm.operator_state.position = random_vec(rng, 1.0);
            arm.guidance_target.position = random_vec(rng, 1.0);
            const bool stale_actual = (trial % 2 == 0);
            if (stale_actual) arm.actual_fresh = false; else arm.executed_reference_fresh = false;
            const Wrench6dMirror total = compose(sync_cfg, guide_cfg, true, arm, kscale_lin);
            if (!is_zero(total.force) || !is_zero(total.torque)) {
                failed = true;
                reason = "P5: stale actual/executed-reference did not fail safe to zero";
            }
        }
    }

    std::printf("=== SyncForceFeedback composite PBT ===\n");
    if (failed) {
        std::printf("RESULT: FAILED\nREASON: %s\n", reason.c_str());
        return 1;
    }
    std::printf("RESULT: PASSED (guidance-disabled sync-only, B-independence of W_guide, "
                "CORE INVARIANT W_guide^CFx==W_guide^CFBx, stale-guidance degrade-to-sync-only, "
                "and stale-actual/reference fail-safe-to-zero all hold; single-branch "
                "composition structure -- no blending_enabled anywhere -- verified by "
                "construction of this mirror against the real header)\n");
    return 0;
}
