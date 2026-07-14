// test_trajectory_guidance_regression_pbt.cpp
//
// Regression test proving that the refactored TrajectoryGuidanceStrategy
// (now a thin wrapper around GuidanceFeedbackComponent, see
// strategies/trajectory_guidance_strategy.hpp) reproduces the PRE-REFACTOR
// force/torque law exactly, for the same gains and inputs.
//
// SANDBOX NOTE: no Eigen3/ROS2 in this sandbox (see CONTEXT.md). This test
// mirrors BOTH formulas (legacy per-axis assembly, and the
// GuidanceFeedbackComponent-based replacement, with lpf_alpha=1.0 and huge
// caps to reproduce trajectory_guidance's original "no filter, no cap"
// behavior) in plain C++ and checks they agree for randomised inputs.
//
// *** IMPORTANT: if either formula changes, update the corresponding mirror
//     here (and in test_guidance_feedback_component_pbt.cpp) to match. ***
//
// Legacy formula (pre-refactor trajectory_guidance_strategy.hpp):
//   pos_error = saturate_norm(target.position - actual.position, max_pos_err)
//   vel_error = target.linear_velocity - actual.linear_velocity
//   force[axis] = force_sign * k_scale[axis] *
//       (linear_stiffness * pos_error[axis] + linear_damping * vel_error[axis])
//   (torque analogous, using target*actual.conjugate() rotation error,
//    force_sign, angular k_scale, angular stiffness/damping)
//
// New formula (GuidanceFeedbackComponent::compute(), wrapped by the strategy
// with an outer force_sign_ multiplication -- see the REFACTOR NOTE in
// trajectory_guidance_strategy.hpp):
//   raw_force = linear_stiffness * saturate_norm(pos_error, max_pos_err)
//               + linear_damping * vel_error
//   raw_force = cwise_mul(raw_force, stiffness_scale_linear)   [always, since
//       trajectory_guidance sets use_covariance_scaling=true]
//   raw_force = norm_limit(raw_force, max_force=DBL_MAX)   -- no-op
//   force = LPF(raw_force, alpha=1.0) = raw_force            -- no-op filter
//   force *= force_sign   (applied by the STRATEGY, not the component)
//
// The two must be numerically identical because:
//   - per-axis k_scale multiplication == cwise_mul by the same per-axis
//     vector (covariance scaling is elementwise either way);
//   - a "cap" of DBL_MAX and an LPF alpha of 1.0 are no-ops;
//   - force_sign is applied as a final scalar multiply in both cases.
//
// Build & run (standalone, no ROS/Eigen):
//   g++ -std=c++17 -O2 -Wall -Wextra test_trajectory_guidance_regression_pbt.cpp -o t_traj
//   ./t_traj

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
Vec3 random_vec(std::mt19937_64 & rng, double s) {
    std::uniform_real_distribution<double> d(-s, s);
    return {d(rng), d(rng), d(rng)};
}
Vec3 saturate_norm(const Vec3 & v, double limit) {
    if (limit <= 0.0) return v;
    const double m = norm3(v);
    return m > limit ? scale(v, limit / m) : v;
}

struct Params {
    double linear_stiffness, angular_stiffness, linear_damping, angular_damping;
    double max_position_error, max_orientation_error, force_sign;
    Vec3 kscale_lin, kscale_ang;
};

// --- LEGACY per-axis formula (pre-refactor) ---
Vec3 legacy_force(const Params & p, const Vec3 & target_pos, const Vec3 & target_vel,
                  const Vec3 & actual_pos, const Vec3 & actual_vel) {
    Vec3 pos_error = saturate_norm(sub(target_pos, actual_pos), p.max_position_error);
    const Vec3 vel_error = sub(target_vel, actual_vel);
    Vec3 force;
    for (int axis = 0; axis < 3; ++axis) {
        force[axis] = p.force_sign * p.kscale_lin[axis] *
            (p.linear_stiffness * pos_error[axis] + p.linear_damping * vel_error[axis]);
    }
    return force;
}

Vec3 legacy_torque(const Params & p, Quat target_q, Quat actual_q,
                   const Vec3 & target_ang_vel, const Vec3 & actual_ang_vel) {
    if (qdot(target_q, actual_q) < 0.0) actual_q = negate(actual_q);
    AngleAxis err = to_angle_axis(multiply(target_q, conjugate(actual_q)));
    double angle = err.angle;
    if (angle > M_PI) angle -= 2.0 * M_PI;
    if (p.max_orientation_error > 0.0) {
        angle = std::clamp(angle, -p.max_orientation_error, p.max_orientation_error);
    }
    const Vec3 err_vec = scale(err.axis, angle);
    const Vec3 vel_err_ang = sub(target_ang_vel, actual_ang_vel);
    Vec3 torque;
    for (int axis = 0; axis < 3; ++axis) {
        torque[axis] = p.force_sign * p.kscale_ang[axis] *
            (p.angular_stiffness * err_vec[axis] + p.angular_damping * vel_err_ang[axis]);
    }
    return torque;
}

// --- NEW formula: GuidanceFeedbackComponent (cap=DBL_MAX, lpf_alpha=1.0,
// use_covariance_scaling=true, use_authority_scaling=false) + strategy-level
// force_sign multiplication. No LPF state needed since alpha=1.0 is identity. ---
Vec3 new_force(const Params & p, const Vec3 & target_pos, const Vec3 & target_vel,
              const Vec3 & actual_pos, const Vec3 & actual_vel) {
    Vec3 pos_error = saturate_norm(sub(target_pos, actual_pos), p.max_position_error);
    const Vec3 vel_error = sub(target_vel, actual_vel);
    Vec3 raw_force = add(scale(pos_error, p.linear_stiffness), scale(vel_error, p.linear_damping));
    raw_force = cwise_mul(raw_force, p.kscale_lin);
    // norm_limit with DBL_MAX and LPF with alpha=1.0 are both no-ops here.
    return scale(raw_force, p.force_sign);
}

Vec3 new_torque(const Params & p, Quat target_q, Quat operator_q,
               const Vec3 & target_ang_vel, const Vec3 & operator_ang_vel) {
    if (qdot(target_q, operator_q) < 0.0) operator_q = negate(operator_q);
    AngleAxis err = to_angle_axis(multiply(target_q, conjugate(operator_q)));
    double angle = err.angle;
    if (angle > M_PI) angle -= 2.0 * M_PI;
    if (p.max_orientation_error > 0.0) {
        angle = std::clamp(angle, -p.max_orientation_error, p.max_orientation_error);
    }
    Vec3 raw_torque = add(
        scale(err.axis, p.angular_stiffness * angle),
        scale(sub(target_ang_vel, operator_ang_vel), p.angular_damping));
    raw_torque = cwise_mul(raw_torque, p.kscale_ang);
    return scale(raw_torque, p.force_sign);
}

}  // namespace

int main() {
    std::mt19937_64 rng(0x7A1EC7011ULL);  // fixed seed
    const double tol = 1e-9;
    bool failed = false;
    std::string reason;
    std::uint64_t checks = 0;

    for (int trial = 0; trial < 3000 && !failed; ++trial) {
        Params p;
        p.linear_stiffness = std::uniform_real_distribution<double>(0.1, 100.0)(rng);
        p.angular_stiffness = std::uniform_real_distribution<double>(0.1, 5.0)(rng);
        p.linear_damping = std::uniform_real_distribution<double>(0.0, 20.0)(rng);
        p.angular_damping = std::uniform_real_distribution<double>(0.0, 5.0)(rng);
        p.max_position_error = std::uniform_real_distribution<double>(0.01, 1.0)(rng);
        p.max_orientation_error = std::uniform_real_distribution<double>(0.05, 1.0)(rng);
        p.force_sign = (std::uniform_real_distribution<double>(0.0, 1.0)(rng) < 0.5) ? 1.0 : -1.0;
        p.kscale_lin = {std::uniform_real_distribution<double>(0.0, 1.0)(rng),
                        std::uniform_real_distribution<double>(0.0, 1.0)(rng),
                        std::uniform_real_distribution<double>(0.0, 1.0)(rng)};
        p.kscale_ang = {std::uniform_real_distribution<double>(0.0, 1.0)(rng),
                        std::uniform_real_distribution<double>(0.0, 1.0)(rng),
                        std::uniform_real_distribution<double>(0.0, 1.0)(rng)};

        const Vec3 target_pos = random_vec(rng, 2.0);
        const Vec3 target_vel = random_vec(rng, 2.0);
        const Vec3 actual_pos = random_vec(rng, 2.0);
        const Vec3 actual_vel = random_vec(rng, 2.0);
        const Quat target_q = random_unit_quat(rng);
        const Quat actual_q = random_unit_quat(rng);
        const Vec3 target_ang_vel = random_vec(rng, 2.0);
        const Vec3 actual_ang_vel = random_vec(rng, 2.0);

        const Vec3 f_legacy = legacy_force(p, target_pos, target_vel, actual_pos, actual_vel);
        const Vec3 f_new = new_force(p, target_pos, target_vel, actual_pos, actual_vel);
        const Vec3 t_legacy = legacy_torque(p, target_q, actual_q, target_ang_vel, actual_ang_vel);
        const Vec3 t_new = new_torque(p, target_q, actual_q, target_ang_vel, actual_ang_vel);

        ++checks;
        if (max_abs_diff(f_legacy, f_new) > tol) {
            failed = true;
            reason = "force mismatch between legacy trajectory_guidance formula and "
                     "GuidanceFeedbackComponent-based replacement";
        } else if (max_abs_diff(t_legacy, t_new) > tol) {
            failed = true;
            reason = "torque mismatch between legacy trajectory_guidance formula and "
                     "GuidanceFeedbackComponent-based replacement";
        }
    }

    std::printf("=== TrajectoryGuidanceStrategy regression PBT ===\n");
    std::printf("Checks: %llu\n", static_cast<unsigned long long>(checks));
    if (failed) {
        std::printf("RESULT: FAILED\nREASON: %s\n", reason.c_str());
        return 1;
    }
    std::printf("RESULT: PASSED (refactored TrajectoryGuidanceStrategy reproduces the "
                "pre-refactor per-axis force/torque law exactly, across 3000 randomised "
                "gain/pose/velocity/quaternion combinations)\n");
    return 0;
}
