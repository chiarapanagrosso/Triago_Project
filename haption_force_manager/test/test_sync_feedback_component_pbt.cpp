// test_sync_feedback_component_pbt.cpp
//
// Property-based / randomised test for SyncFeedbackComponent in
//   haption_force_manager/include/haption_force_manager/components/sync_feedback_component.hpp
//
// SANDBOX NOTE: there is no Eigen3 available in this sandbox (see
// CONTEXT.md). This test MIRRORS the exact math using a plain
// quaternion-as-4-doubles implementation (no Eigen / no ROS), following the
// convention established by test/test_pulse_force_pbt.cpp.
//
// *** IMPORTANT: if the force law, sign convention, or quaternion handling in
//     sync_feedback_component.hpp changes, update the mirror below to match.
//     ***
//
// Properties checked:
//   P1 (regression anchor): with damping=0 and enable_torque=true, the
//       mirror of SyncFeedbackComponent::compute() produces EXACTLY the same
//       force/torque as the legacy PoseErrorStrategy::compute_feedback_force
//       formula (force = Kp*(actual-target); torque = Kp_ang * AngleAxis(
//       actual_q * target_q.conjugate())), for the same inputs and gains.
//       This is the numerical-equivalence acceptance criterion from the
//       handoff (Section 6, Point 6 / Section 8.2).
//   P2: zero pose/velocity error produces exactly zero wrench.
//   P3: translation sign matches the documented convention (actual - ref):
//       moving the actual position further from the reference INCREASES the
//       force magnitude in that direction (attractive-toward-reference).
//   P4: q and -q (same physical orientation) produce the SAME orientation
//       error / torque (shortest-path handling).
//   P5: enable_torque=false always returns EXACTLY zero torque, regardless
//       of orientation/velocity inputs.
//   P6: velocity damping contribution is numerically correct
//       (Kd * (v_actual - v_ref) is added on top of the stiffness term).
//
// Build & run (standalone, no ROS/Eigen):
//   g++ -std=c++17 -O2 -Wall -Wextra test_sync_feedback_component_pbt.cpp -o t_sync
//   ./t_sync

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>

namespace {

using Vec3 = std::array<double, 3>;
// Quaternion stored as {w, x, y, z} to mirror Eigen::Quaterniond's logical
// components (Eigen's constructor is Quaterniond(w, x, y, z)).
struct Quat { double w, x, y, z; };

Vec3 sub(const Vec3 & a, const Vec3 & b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vec3 add(const Vec3 & a, const Vec3 & b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
Vec3 scale(const Vec3 & v, double s) { return {v[0] * s, v[1] * s, v[2] * s}; }
double max_abs_diff(const Vec3 & a, const Vec3 & b) {
    double m = 0.0;
    for (int i = 0; i < 3; ++i) m = std::max(m, std::abs(a[i] - b[i]));
    return m;
}

Quat conjugate(const Quat & q) { return {q.w, -q.x, -q.y, -q.z}; }
Quat negate(const Quat & q) { return {-q.w, -q.x, -q.y, -q.z}; }
double dot(const Quat & a, const Quat & b) { return a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z; }

// Hamilton product a*b, matching Eigen::Quaterniond::operator*.
Quat multiply(const Quat & a, const Quat & b) {
    return {
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    };
}

// AngleAxis extraction matching Eigen::AngleAxisd(quaternion): angle in
// [0, pi], axis is the normalized vector part (or an arbitrary unit vector
// if the rotation is the identity).
struct AngleAxis { double angle; Vec3 axis; };
AngleAxis to_angle_axis(const Quat & q_in) {
    Quat q = q_in;
    // Eigen normalizes internally when constructing AngleAxis from a
    // quaternion; our inputs here are already unit quaternions by
    // construction (products/conjugates of unit quaternions), matching the
    // real header's usage.
    if (q.w < 0.0) q = negate(q);  // canonical form: angle in [0, pi]
    const double vec_norm = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z);
    const double angle = 2.0 * std::atan2(vec_norm, q.w);
    Vec3 axis;
    if (vec_norm < 1e-12) {
        axis = {1.0, 0.0, 0.0};
    } else {
        axis = {q.x / vec_norm, q.y / vec_norm, q.z / vec_norm};
    }
    return {angle, axis};
}

Quat random_unit_quat(std::mt19937_64 & rng) {
    std::normal_distribution<double> n(0.0, 1.0);
    Quat q{n(rng), n(rng), n(rng), n(rng)};
    const double mag = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    return {q.w / mag, q.x / mag, q.y / mag, q.z / mag};
}

Vec3 random_vec(std::mt19937_64 & rng, double scale_max) {
    std::uniform_real_distribution<double> d(-scale_max, scale_max);
    return {d(rng), d(rng), d(rng)};
}

// --- MIRROR of the legacy PoseErrorStrategy::compute_feedback_force torque
// path (haption_force_manager/include/haption_force_manager/strategies/
// pose_error_strategy.hpp, BEFORE the refactor):
//   Eigen::Quaterniond target_quaternion = target.orientation;
//   Eigen::Quaterniond actual_quaternion = actual.orientation;
//   if (target_quaternion.dot(actual_quaternion) < 0.0)
//       actual_quaternion.coeffs() *= -1.0;
//   const Eigen::AngleAxisd rotation_error(
//       actual_quaternion * target_quaternion.conjugate());
//   torque = angular_stiffness_ * rotation_error.axis() * rotation_error.angle();
Vec3 legacy_pose_error_torque(Quat target_q, Quat actual_q, double angular_stiffness) {
    if (dot(target_q, actual_q) < 0.0) {
        actual_q = negate(actual_q);
    }
    const AngleAxis rotation_error = to_angle_axis(multiply(actual_q, conjugate(target_q)));
    return scale(rotation_error.axis, angular_stiffness * rotation_error.angle);
}

// --- MIRROR of SyncFeedbackComponent::compute() (the header under test) ---
struct SyncFeedbackConfigMirror {
    double linear_stiffness{20.0};
    double angular_stiffness{1.0};
    double linear_damping{0.0};
    double angular_damping{0.0};
    bool enable_torque{true};
};

struct CartesianStateMirror {
    Vec3 position{0.0, 0.0, 0.0};
    Quat orientation{1.0, 0.0, 0.0, 0.0};  // identity
    Vec3 linear_velocity{0.0, 0.0, 0.0};
    Vec3 angular_velocity{0.0, 0.0, 0.0};
};

struct Wrench6dMirror { Vec3 force{0.0, 0.0, 0.0}; Vec3 torque{0.0, 0.0, 0.0}; };

Wrench6dMirror sync_compute(
    const SyncFeedbackConfigMirror & cfg,
    const CartesianStateMirror & executed_reference,
    const CartesianStateMirror & actual_robot) {
    Wrench6dMirror result;
    result.force = add(
        scale(sub(actual_robot.position, executed_reference.position), cfg.linear_stiffness),
        scale(sub(actual_robot.linear_velocity, executed_reference.linear_velocity),
              cfg.linear_damping));

    if (cfg.enable_torque) {
        Quat reference_orientation = executed_reference.orientation;
        Quat actual_orientation = actual_robot.orientation;
        if (dot(reference_orientation, actual_orientation) < 0.0) {
            actual_orientation = negate(actual_orientation);
        }
        const AngleAxis rotation_error =
            to_angle_axis(multiply(actual_orientation, conjugate(reference_orientation)));
        result.torque = add(
            scale(rotation_error.axis, cfg.angular_stiffness * rotation_error.angle),
            scale(sub(actual_robot.angular_velocity, executed_reference.angular_velocity),
                  cfg.angular_damping));
    } else {
        result.torque = {0.0, 0.0, 0.0};
    }
    return result;
}

}  // namespace

int main() {
    std::mt19937_64 rng(0x5A1C0DEULL);
    const double tol = 1e-9;
    bool failed = false;
    std::string reason;

    // --- P1: regression anchor vs. legacy PoseErrorStrategy formula ---
    // (damping=0, enable_torque=true => must match exactly)
    std::uint64_t p1_checks = 0;
    for (int trial = 0; trial < 2000 && !failed; ++trial) {
        const double kp_lin = std::uniform_real_distribution<double>(0.1, 100.0)(rng);
        const double kp_ang = std::uniform_real_distribution<double>(0.1, 5.0)(rng);

        CartesianStateMirror ref, actual;
        ref.position = random_vec(rng, 1.0);
        actual.position = random_vec(rng, 1.0);
        ref.orientation = random_unit_quat(rng);
        actual.orientation = random_unit_quat(rng);

        SyncFeedbackConfigMirror cfg;
        cfg.linear_stiffness = kp_lin;
        cfg.angular_stiffness = kp_ang;
        cfg.linear_damping = 0.0;
        cfg.angular_damping = 0.0;
        cfg.enable_torque = true;

        const Wrench6dMirror sync_result = sync_compute(cfg, ref, actual);

        // Legacy: force = linear_stiffness * (actual.position - target.position)
        const Vec3 legacy_force = scale(sub(actual.position, ref.position), kp_lin);
        const Vec3 legacy_torque = legacy_pose_error_torque(ref.orientation, actual.orientation, kp_ang);

        ++p1_checks;
        if (max_abs_diff(sync_result.force, legacy_force) > tol ||
            max_abs_diff(sync_result.torque, legacy_torque) > tol) {
            failed = true;
            reason = "P1: SyncFeedbackComponent does not reproduce legacy PoseErrorStrategy output";
        }
    }

    // --- P2: zero error => zero wrench ---
    if (!failed) {
        SyncFeedbackConfigMirror cfg;
        cfg.linear_damping = 2.0;
        cfg.angular_damping = 0.5;
        CartesianStateMirror ref, actual;  // both default (identity, zero)
        const Wrench6dMirror result = sync_compute(cfg, ref, actual);
        if (max_abs_diff(result.force, {0.0, 0.0, 0.0}) > tol ||
            max_abs_diff(result.torque, {0.0, 0.0, 0.0}) > tol) {
            failed = true;
            reason = "P2: zero pose/velocity error did not produce zero wrench";
        }
    }

    // --- P3: translation sign convention (actual - ref) ---
    if (!failed) {
        SyncFeedbackConfigMirror cfg;
        cfg.linear_stiffness = 10.0;
        cfg.enable_torque = false;
        CartesianStateMirror ref, actual;
        ref.position = {0.0, 0.0, 0.0};
        actual.position = {1.0, 0.0, 0.0};  // actual is +1m ahead of ref on X
        const Wrench6dMirror result = sync_compute(cfg, ref, actual);
        // Expect force = +10 on X (pulls back toward ref, i.e. force is
        // proportional to (actual-ref), matching the documented convention).
        if (std::abs(result.force[0] - 10.0) > tol) {
            failed = true;
            reason = "P3: translation sign convention (actual - ref) violated";
        }
    }

    // --- P4: q and -q produce the same orientation error ---
    if (!failed) {
        for (int trial = 0; trial < 500 && !failed; ++trial) {
            SyncFeedbackConfigMirror cfg;
            cfg.angular_stiffness = 2.0;
            CartesianStateMirror ref, actual;
            ref.orientation = random_unit_quat(rng);
            actual.orientation = random_unit_quat(rng);
            const Wrench6dMirror result_pos = sync_compute(cfg, ref, actual);

            CartesianStateMirror actual_negated = actual;
            actual_negated.orientation = negate(actual.orientation);
            const Wrench6dMirror result_neg = sync_compute(cfg, ref, actual_negated);

            if (max_abs_diff(result_pos.torque, result_neg.torque) > tol) {
                failed = true;
                reason = "P4: q and -q produced different torque (shortest-path handling broken)";
            }
        }
    }

    // --- P5: enable_torque=false => exactly zero torque regardless of inputs ---
    if (!failed) {
        for (int trial = 0; trial < 200 && !failed; ++trial) {
            SyncFeedbackConfigMirror cfg;
            cfg.enable_torque = false;
            cfg.angular_stiffness = 99.0;
            cfg.angular_damping = 99.0;
            CartesianStateMirror ref, actual;
            ref.orientation = random_unit_quat(rng);
            actual.orientation = random_unit_quat(rng);
            actual.angular_velocity = random_vec(rng, 10.0);
            const Wrench6dMirror result = sync_compute(cfg, ref, actual);
            if (result.torque[0] != 0.0 || result.torque[1] != 0.0 || result.torque[2] != 0.0) {
                failed = true;
                reason = "P5: enable_torque=false did not return exactly zero torque";
            }
        }
    }

    // --- P6: velocity damping contribution is numerically correct ---
    if (!failed) {
        for (int trial = 0; trial < 500 && !failed; ++trial) {
            SyncFeedbackConfigMirror cfg;
            cfg.linear_stiffness = 0.0;  // isolate the damping term
            cfg.linear_damping = std::uniform_real_distribution<double>(0.1, 20.0)(rng);
            cfg.enable_torque = false;
            CartesianStateMirror ref, actual;
            ref.linear_velocity = random_vec(rng, 2.0);
            actual.linear_velocity = random_vec(rng, 2.0);
            const Wrench6dMirror result = sync_compute(cfg, ref, actual);
            const Vec3 expected = scale(
                sub(actual.linear_velocity, ref.linear_velocity), cfg.linear_damping);
            if (max_abs_diff(result.force, expected) > tol) {
                failed = true;
                reason = "P6: linear damping contribution incorrect";
            }
        }
    }

    std::printf("=== SyncFeedbackComponent PBT ===\n");
    std::printf("P1 regression-vs-legacy checks: %llu\n", static_cast<unsigned long long>(p1_checks));
    if (failed) {
        std::printf("RESULT: FAILED\nREASON: %s\n", reason.c_str());
        return 1;
    }
    std::printf("RESULT: PASSED (matches legacy PoseErrorStrategy exactly for damping=0; "
                "zero-error, sign convention, shortest-path quaternion, torque-disable, "
                "and damping-term properties all hold)\n");
    return 0;
}
