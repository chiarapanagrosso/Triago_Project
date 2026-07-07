// test_pulse_feedback_integration.cpp
//
// Integration-style test for the END-TO-END teleop haptic signal path with the
// boundary-vibration pulse enabled (Task 11.2). It models the two production
// stages that together produce virtuose/force_cmd and asserts the safety and
// suppression invariants across a randomised sweep of a full pulse:
//
//   Requirements 6.1 / 6.3 : the FINAL router output published on
//       virtuose/force_cmd always satisfies
//           ||force||  <= router.max_force_n   (+ tol)
//           ||torque|| <= router.max_torque_nm (+ tol)
//       for every time t across a full pulse [0, duration] and beyond, with
//       randomised continuous-feedback and joystick inputs (INCLUDING while the
//       pulse is at its peak).
//   Requirement 7.1 : an event whose arm != the active arm (with
//       require_active_arm_match == true) does NOT start a pulse, so the pulse
//       contribution stays exactly zero.
//   Requirement 7.2 : while feedback is disabled (clutch held / deadman
//       released -> feedback_enabled == false), the STRATEGY stage publishes zero
//       (and never starts a pulse), so the external contribution is exactly zero.
//
// SANDBOX NOTE: there is no ROS 2 toolchain here, so the real nodes cannot be
// spun. This test therefore MIRRORS the exact math of the two production stages
// using a plain 3-double / 6-double implementation (no Eigen / no ROS):
//
//   STRATEGY STAGE  --- mirror of
//     haption_force_manager/include/haption_force_manager/haption_strategy_base.hpp
//       - HapticStrategyBase::limit_vector(vector, limit)
//       - HapticStrategyBase::compute_pulse_force_haption(t)   (self-clamped to
//         feedback.pulse.max_force_n, zero outside [0, duration])
//       - HapticStrategyBase::on_boundary_event(...) gating (enabled, active-arm
//         match, feedback enabled, retrigger interval; intensity-scaled amplitude)
//       - HapticStrategyBase::timer_callback(...) which, when feedback is
//         enabled, publishes  external = limit_vector(f_fb + f_pulse, max_force_)
//         on virtuose/external_force_cmd, and publishes ZERO when
//         require_enable_signal_ && !feedback_enabled_.
//
//   ROUTER STAGE    --- mirror of
//     haption_force_manager/src/force_router_node.cpp
//       - HaptionForceRouter::publish_command():
//           command[i] = external_[i] + joystick_[i]
//           (optional deadman-hold spring/damper on the force axes, limited to
//            router.deadman_hold.max_force_n)
//           limit(command, 0, router.max_force_n)
//           limit(command, 3, router.max_torque_nm)   -> virtuose/force_cmd
//
// *** IMPORTANT: keep this test in sync. If limit_vector, the pulse formula, the
//     strategy summation/clamp, or the router combine/cap logic changes in
//     haption_strategy_base.hpp or force_router_node.cpp, the mirrored code below
//     MUST be updated to match, or this test no longer verifies the real
//     implementation. ***
//
// This is NOT a property-based test. Any genuine cap violation reported here is a
// real defect in the mirrored production math and must be surfaced, not hidden.
//
// Build & run (standalone, no ROS/Eigen):
//   g++     -std=c++17 -O2 -Wall -Wextra test_pulse_feedback_integration.cpp -o t_int
//   clang++ -std=c++17 -O2 -Wall -Wextra test_pulse_feedback_integration.cpp -o t_int
//   ./t_int

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>

namespace {

using Vec3 = std::array<double, 3>;
using Wrench = std::array<double, 6>;  // fx fy fz tx ty tz

double norm3(const Vec3 & v) {
    return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}
Vec3 add3(const Vec3 & a, const Vec3 & b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
Vec3 scale3(const Vec3 & v, double s) { return {v[0] * s, v[1] * s, v[2] * s}; }

double force_mag(const Wrench & w) { return std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]); }
double torque_mag(const Wrench & w) { return std::sqrt(w[3] * w[3] + w[4] * w[4] + w[5] * w[5]); }

// =====================================================================
// STRATEGY STAGE  (mirror of haption_strategy_base.hpp)
// =====================================================================

// --- MIRROR of HapticStrategyBase::limit_vector ---
// static Eigen::Vector3d limit_vector(const Eigen::Vector3d & vector, double limit) {
//     const auto magnitude = vector.norm();
//     return limit > 0.0 && magnitude > limit ? vector * (limit / magnitude) : vector;
// }
Vec3 limit_vector(const Vec3 & vector, double limit) {
    const double magnitude = norm3(vector);
    if (limit > 0.0 && magnitude > limit) {
        return scale3(vector, limit / magnitude);
    }
    return vector;
}

// --- MIRROR of the force_router_node limit() helper (in-place, per 3-axis block) ---
// Applied to a Wrench at offset 0 (force) and 3 (torque).
void router_limit(Wrench & w, std::size_t offset, double maximum) {
    const double magnitude = std::sqrt(w[offset] * w[offset] +
        w[offset + 1] * w[offset + 1] + w[offset + 2] * w[offset + 2]);
    if (maximum > 0.0 && magnitude > maximum) {
        const double s = maximum / magnitude;
        for (std::size_t i = offset; i < offset + 3; ++i) w[i] *= s;
    }
}

// Parsed feedback.pulse.* state (mirrors the header members).
struct PulseParams {
    double frequency_hz{60.0};   // pulse_frequency_hz_
    double duration_s{0.15};     // pulse_duration_s_
    double decay_tau_s{0.05};    // pulse_decay_tau_s_
    double max_force_n{6.0};     // pulse_max_force_n_ (already clamped <= feedback.max_force_n)
    Vec3 dir{1.0, 0.0, 0.0};     // pulse_dir_haption_ (unit vector)
};

// --- MIRROR of HapticStrategyBase::compute_pulse_force_haption(double t) ---
// Zero outside [0, duration] or when the pulse is inactive; self-clamped to
// pulse_max_force_n_ (Requirements 5.1, 5.2, 6.3).
Vec3 compute_pulse_force_haption(const PulseParams & p, double amplitude,
                                 bool pulse_active, double t) {
    if (!pulse_active || t < 0.0 || t > p.duration_s) {
        return {0.0, 0.0, 0.0};
    }
    const double env = std::exp(-t / p.decay_tau_s);
    const double osc = std::sin(2.0 * M_PI * p.frequency_hz * t);
    Vec3 f = scale3(p.dir, amplitude * env * osc);
    const double magnitude = norm3(f);
    if (magnitude > p.max_force_n) {
        f = scale3(f, p.max_force_n / magnitude);
    }
    return f;
}

// --- MIRROR of the amplitude rule inside HapticStrategyBase::on_boundary_event ---
// pulse_amplitude_ = min(base_amplitude_ + intensity_gain_ * outward_speed,
//                        pulse_max_force_n_);
double gated_amplitude(double base_amplitude, double intensity_gain,
                       double outward_speed, double pulse_max_force_n) {
    return std::min(base_amplitude + intensity_gain * outward_speed, pulse_max_force_n);
}

// --- MIRROR of HapticStrategyBase::on_boundary_event gating (start-a-pulse test) ---
// Returns true iff the event would (re)start a pulse. This is the exact boolean
// combination from the header:
//   pulse_enabled_ && arm_ok && feedback_enabled_ && rate_ok
// where arm_ok is:
//   !require_active_arm_match_ ||
//   (e.arm=="left"  && active==LEFT) ||
//   (e.arm=="right" && active==RIGHT)
enum class ActiveArm { NONE, LEFT, RIGHT };
bool event_starts_pulse(bool pulse_enabled, bool require_active_arm_match,
                        const std::string & event_arm, ActiveArm active,
                        bool feedback_enabled, bool rate_ok) {
    const bool arm_ok = !require_active_arm_match ||
        (event_arm == "left" && active == ActiveArm::LEFT) ||
        (event_arm == "right" && active == ActiveArm::RIGHT);
    return pulse_enabled && arm_ok && feedback_enabled && rate_ok;
}

// --- MIRROR of HapticStrategyBase::timer_callback (strategy-stage output) ---
// Produces the wrench published on virtuose/external_force_cmd. Torque uses the
// same limit_vector clamp to feedback.max_torque_nm; the pulse contributes zero
// torque by design (Requirement 5.4).
//
// robot_to_haption_rotation_ is a pure rotation (orthonormal), so it preserves
// vector norm; we model it as identity here because none of the caps below depend
// on orientation, only on magnitude. (The real code rotates f_fb and torque; a
// rotation cannot change ||f_fb|| so the caps are unaffected.)
Wrench strategy_stage(bool require_enable_signal, bool feedback_enabled,
                      const Vec3 & fb_force_robot, const Vec3 & fb_torque_robot,
                      double feedback_max_force, double feedback_max_torque,
                      const PulseParams & p, double amplitude,
                      bool pulse_active, double t) {
    // Req 7.2: when feedback is disabled the timer publishes zero force/torque.
    if (require_enable_signal && !feedback_enabled) {
        return {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    }
    const Vec3 f_fb = limit_vector(fb_force_robot, feedback_max_force);
    const Vec3 f_pulse = compute_pulse_force_haption(p, amplitude, pulse_active, t);
    const Vec3 force = limit_vector(add3(f_fb, f_pulse), feedback_max_force);
    const Vec3 torque = limit_vector(fb_torque_robot, feedback_max_torque);
    return {force[0], force[1], force[2], torque[0], torque[1], torque[2]};
}

// =====================================================================
// ROUTER STAGE  (mirror of force_router_node.cpp publish_command)
// =====================================================================
struct RouterParams {
    double max_force_n{20.0};        // router.max_force_n
    double max_torque_nm{2.0};       // router.max_torque_nm
    bool hold_enabled{true};         // router.deadman_hold.enabled
    double hold_stiffness{35.0};     // router.deadman_hold.linear_stiffness_n_per_m
    double hold_damping{4.0};        // router.deadman_hold.linear_damping_ns_per_m
    double hold_max_force{12.0};     // router.deadman_hold.max_force_n
};

// --- MIRROR of HaptionForceRouter::publish_command() ---
// external + joystick, optional deadman-hold spring/damper on the force axes
// (clamped to hold_max_force), then final caps at router.max_force_n /
// router.max_torque_nm -> virtuose/force_cmd.
Wrench router_stage(const RouterParams & rp, const Wrench & external, const Wrench & joystick,
                    bool deadman_pressed, bool joystick_mode, bool pose_received,
                    const Vec3 & position, const Vec3 & velocity, const Vec3 & hold_position) {
    Wrench command;
    for (std::size_t i = 0; i < command.size(); ++i) command[i] = external[i] + joystick[i];

    if (rp.hold_enabled && !deadman_pressed && !joystick_mode && pose_received) {
        for (std::size_t axis = 0; axis < 3; ++axis) {
            command[axis] += -rp.hold_stiffness * (position[axis] - hold_position[axis])
                             - rp.hold_damping * velocity[axis];
        }
        router_limit(command, 0, rp.hold_max_force);
    }
    router_limit(command, 0, rp.max_force_n);
    router_limit(command, 3, rp.max_torque_nm);
    return command;
}

struct Stats {
    std::uint64_t total{0};
    std::uint64_t force_checks{0};
    std::uint64_t torque_checks{0};
    std::uint64_t inside_pulse_window{0};
    std::uint64_t peak_pulse_samples{0};   // t near 0 where the pulse is strongest
    std::uint64_t r71_checks{0};
    std::uint64_t r72_checks{0};
};

Vec3 random_unit(std::mt19937_64 & rng) {
    std::uniform_real_distribution<double> d(-1.0, 1.0);
    Vec3 v{d(rng), d(rng), d(rng)};
    double n = norm3(v);
    if (n < 1e-9) return {1.0, 0.0, 0.0};
    return scale3(v, 1.0 / n);
}

}  // namespace

int main() {
    std::mt19937_64 rng(0x1117A11ULL);  // fixed seed => reproducible

    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::uniform_real_distribution<double> fb_max_dist(1.0, 15.0);   // feedback.max_force_n
    std::uniform_real_distribution<double> fb_tmax_dist(0.2, 3.0);   // feedback.max_torque_nm
    std::uniform_real_distribution<double> base_amp_dist(0.0, 12.0); // pulse.amplitude_n
    std::uniform_real_distribution<double> gain_dist(0.0, 30.0);     // intensity_gain
    std::uniform_real_distribution<double> outward_dist(0.0, 3.0);   // outward_speed (m/s)
    std::uniform_real_distribution<double> freq_dist(1.0, 200.0);
    std::uniform_real_distribution<double> dur_dist(0.02, 0.5);
    std::uniform_real_distribution<double> tau_dist(0.005, 0.3);

    const double tol = 1e-6;

    Stats stats;
    bool failed = false;
    std::string first_counterexample;

    const int kSamples = 400000;
    for (int i = 0; i < kSamples && !failed; ++i) {
        // ---- router caps: model the realistic router.* >= feedback.* relationship
        //      but also stress cases where the router cap is TIGHTER than feedback. ----
        RouterParams rp;
        const double fb_max_force = fb_max_dist(rng);
        const double fb_max_torque = fb_tmax_dist(rng);
        // router.max_force_n sampled around/below/above the feedback cap.
        rp.max_force_n = fb_max_force * std::uniform_real_distribution<double>(0.5, 2.5)(rng);
        rp.max_torque_nm = fb_max_torque * std::uniform_real_distribution<double>(0.5, 2.5)(rng);
        rp.hold_enabled = (unit(rng) < 0.7);
        rp.hold_stiffness = std::uniform_real_distribution<double>(0.0, 60.0)(rng);
        rp.hold_damping = std::uniform_real_distribution<double>(0.0, 10.0)(rng);
        rp.hold_max_force = std::uniform_real_distribution<double>(1.0, 20.0)(rng);

        // ---- pulse params; enforce ctor invariant pulse.max_force_n <= feedback.max_force_n
        PulseParams p;
        p.frequency_hz = freq_dist(rng);
        p.duration_s = dur_dist(rng);
        p.decay_tau_s = tau_dist(rng);
        p.max_force_n = fb_max_force * unit(rng);   // in [0, feedback.max_force_n]
        p.dir = random_unit(rng);

        const double base_amp = base_amp_dist(rng);
        const double gain = gain_dist(rng);
        const double outward_speed = outward_dist(rng);
        const double amplitude = gated_amplitude(base_amp, gain, outward_speed, p.max_force_n);

        // ---- continuous feedback (robot frame), covering within- and over-cap magnitudes
        const Vec3 fb_force = scale3(random_unit(rng), unit(rng) * 3.0 * fb_max_force);
        const Vec3 fb_torque = scale3(random_unit(rng), unit(rng) * 3.0 * fb_max_torque);

        // ---- joystick wrench at the router input (unbounded operator command)
        Wrench joystick{};
        {
            const Vec3 jf = scale3(random_unit(rng), unit(rng) * 3.0 * rp.max_force_n);
            const Vec3 jt = scale3(random_unit(rng), unit(rng) * 3.0 * rp.max_torque_nm);
            joystick = {jf[0], jf[1], jf[2], jt[0], jt[1], jt[2]};
        }

        // ---- deadman-hold geometry
        const bool deadman_pressed = (unit(rng) < 0.5);
        const bool joystick_mode = (unit(rng) < 0.3);
        const bool pose_received = (unit(rng) < 0.9);
        const Vec3 position = scale3(random_unit(rng), unit(rng) * 0.5);
        const Vec3 velocity = scale3(random_unit(rng), unit(rng) * 1.0);
        const Vec3 hold_position = scale3(random_unit(rng), unit(rng) * 0.5);

        // ---- feedback is ENABLED for the 6.1/6.3 sweep (pulse can actually fire)
        const bool require_enable_signal = true;
        const bool feedback_enabled = true;

        // ---- time sweep across a full pulse and beyond, biased to include the peak
        double t;
        const double which = unit(rng);
        if (which < 0.15) {
            t = -unit(rng) * p.duration_s;                     // t < 0
        } else if (which < 0.35) {
            t = unit(rng) * 0.01 * p.duration_s;               // near-peak (t ~ 0+)
        } else if (which < 0.80) {
            t = unit(rng) * p.duration_s;                      // t in [0, duration]
        } else {
            t = p.duration_s + unit(rng) * p.duration_s;       // t > duration
        }

        const bool pulse_active = true;  // event already gated this pulse open

        // ===== STAGE 1: strategy -> virtuose/external_force_cmd =====
        const Wrench external = strategy_stage(
            require_enable_signal, feedback_enabled, fb_force, fb_torque,
            fb_max_force, fb_max_torque, p, amplitude, pulse_active, t);

        // Sanity: strategy-stage force never exceeds feedback.max_force_n.
        if (force_mag(external) > fb_max_force + tol) {
            failed = true;
            char buf[512];
            std::snprintf(buf, sizeof(buf),
                "STRATEGY-cap violated: ||external||=%.9f > feedback.max_force_n=%.9f (t=%.6f)",
                force_mag(external), fb_max_force, t);
            first_counterexample = buf;
            break;
        }

        // ===== STAGE 2: router -> virtuose/force_cmd =====
        const Wrench final_cmd = router_stage(
            rp, external, joystick, deadman_pressed, joystick_mode, pose_received,
            position, velocity, hold_position);

        // ---- Requirement 6.1 / 6.3: FINAL force bounded by router.max_force_n ----
        ++stats.force_checks;
        if (force_mag(final_cmd) > rp.max_force_n + tol) {
            failed = true;
            char buf[640];
            std::snprintf(buf, sizeof(buf),
                "REQ 6.1/6.3 force-cap violated: ||force_cmd||=%.9f > router.max_force_n=%.9f "
                "(||external||=%.6f t=%.6f amp=%.4f pulse_max=%.4f hold=%d)",
                force_mag(final_cmd), rp.max_force_n, force_mag(external), t,
                amplitude, p.max_force_n, static_cast<int>(rp.hold_enabled));
            first_counterexample = buf;
            break;
        }

        // ---- Requirement 6.1 / 6.3: FINAL torque bounded by router.max_torque_nm ----
        ++stats.torque_checks;
        if (torque_mag(final_cmd) > rp.max_torque_nm + tol) {
            failed = true;
            char buf[512];
            std::snprintf(buf, sizeof(buf),
                "REQ 6.1/6.3 torque-cap violated: ||torque_cmd||=%.9f > router.max_torque_nm=%.9f (t=%.6f)",
                torque_mag(final_cmd), rp.max_torque_nm, t);
            first_counterexample = buf;
            break;
        }

        if (t >= 0.0 && t <= p.duration_s) ++stats.inside_pulse_window;
        if (t >= 0.0 && t <= 0.01 * p.duration_s) ++stats.peak_pulse_samples;
        ++stats.total;
    }

    // =====================================================================
    // Requirement 7.1: arm mismatch (require_active_arm_match == true) does not
    // start a pulse -> pulse contribution stays zero.
    // =====================================================================
    if (!failed) {
        struct Case { std::string arm; ActiveArm active; bool require_match; bool expect_start; };
        const Case cases[] = {
            {"left",  ActiveArm::RIGHT, true,  false},  // mismatch -> no pulse
            {"right", ActiveArm::LEFT,  true,  false},  // mismatch -> no pulse
            {"left",  ActiveArm::NONE,  true,  false},  // no active arm -> no pulse
            {"left",  ActiveArm::LEFT,  true,  true},   // match -> pulse starts
            {"right", ActiveArm::RIGHT, true,  true},   // match -> pulse starts
            {"left",  ActiveArm::RIGHT, false, true},   // matching disabled -> pulse starts
        };
        PulseParams p;  // defaults
        for (const auto & c : cases) {
            ++stats.r71_checks;
            const bool starts = event_starts_pulse(
                /*pulse_enabled=*/true, c.require_match, c.arm, c.active,
                /*feedback_enabled=*/true, /*rate_ok=*/true);
            if (starts != c.expect_start) {
                failed = true;
                first_counterexample = "REQ 7.1 gating mismatch for arm='" + c.arm +
                    "' (starts=" + std::to_string(starts) + ")";
                break;
            }
            // If the pulse does NOT start, its contribution must be exactly zero at
            // every sampled time (pulse_active == false path).
            if (!starts) {
                for (double t = 0.0; t <= p.duration_s; t += p.duration_s / 20.0) {
                    const Vec3 f = compute_pulse_force_haption(p, /*amplitude=*/6.0,
                                                               /*pulse_active=*/false, t);
                    if (norm3(f) != 0.0) {
                        failed = true;
                        first_counterexample = "REQ 7.1: non-zero pulse contribution despite no start";
                        break;
                    }
                }
            }
            if (failed) break;
        }
    }

    // =====================================================================
    // Requirement 7.2: while feedback is disabled (clutch held / deadman
    // released -> feedback_enabled == false), the strategy stage output is zero,
    // so the external contribution to the router is exactly zero, EVEN if a pulse
    // would otherwise be at its peak. Also: on_boundary_event must not start a
    // pulse while feedback is disabled.
    // =====================================================================
    if (!failed) {
        PulseParams p;
        p.max_force_n = 6.0;
        const double amplitude = 6.0;  // capped peak amplitude
        for (double t = 0.0; t <= p.duration_s && !failed; t += p.duration_s / 50.0) {
            ++stats.r72_checks;
            // Non-trivial continuous feedback + pulse would be active, but feedback
            // is disabled, so the strategy must publish zero.
            const Wrench external = strategy_stage(
                /*require_enable_signal=*/true, /*feedback_enabled=*/false,
                /*fb_force=*/{5.0, -4.0, 3.0}, /*fb_torque=*/{1.0, 1.0, 1.0},
                /*feedback_max_force=*/10.0, /*feedback_max_torque=*/2.0,
                p, amplitude, /*pulse_active=*/true, t);
            if (force_mag(external) != 0.0 || torque_mag(external) != 0.0) {
                failed = true;
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                    "REQ 7.2 violated: strategy output non-zero while feedback disabled "
                    "(||f||=%.9e ||t||=%.9e at t=%.6f)",
                    force_mag(external), torque_mag(external), t);
                first_counterexample = buf;
                break;
            }
        }
        // A boundary event must NOT start a pulse while feedback is disabled.
        if (!failed) {
            ++stats.r72_checks;
            const bool starts = event_starts_pulse(
                /*pulse_enabled=*/true, /*require_active_arm_match=*/true,
                /*event_arm=*/"left", /*active=*/ActiveArm::LEFT,
                /*feedback_enabled=*/false, /*rate_ok=*/true);
            if (starts) {
                failed = true;
                first_counterexample = "REQ 7.2 violated: pulse started while feedback disabled";
            }
        }
    }

    std::printf("=== Pulse+feedback integration test (Task 11.2) ===\n");
    std::printf("Random samples run    : %d\n", kSamples);
    std::printf("Total accepted        : %llu\n", static_cast<unsigned long long>(stats.total));
    std::printf("REQ 6.1/6.3 force chk : %llu\n", static_cast<unsigned long long>(stats.force_checks));
    std::printf("REQ 6.1/6.3 torque chk: %llu\n", static_cast<unsigned long long>(stats.torque_checks));
    std::printf("Samples in [0,dur]    : %llu\n", static_cast<unsigned long long>(stats.inside_pulse_window));
    std::printf("Near-peak samples     : %llu\n", static_cast<unsigned long long>(stats.peak_pulse_samples));
    std::printf("REQ 7.1 gating checks : %llu\n", static_cast<unsigned long long>(stats.r71_checks));
    std::printf("REQ 7.2 suppress chk  : %llu\n", static_cast<unsigned long long>(stats.r72_checks));

    if (failed) {
        std::printf("RESULT: FAILED\nCOUNTEREXAMPLE: %s\n", first_counterexample.c_str());
        return 1;
    }
    std::printf("RESULT: PASSED (router output stays within router.max_force_n / "
                "router.max_torque_nm through the whole pulse; pulse suppressed on "
                "arm mismatch and while feedback disabled)\n");
    return 0;
}
