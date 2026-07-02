// test_pulse_force_pbt.cpp
//
// Property-based / randomised test for the boundary-vibration pulse overlay in
// HapticStrategyBase (Task 8.3). It validates design Correctness Properties:
//
//   P7 (primary haptic invariant): the combined command
//       force = limit_vector(f_fb + f_pulse, feedback.max_force_n)
//       always satisfies  ||force|| <= feedback.max_force_n,  and the raw pulse
//       satisfies  ||f_pulse|| <= pulse.max_force_n <= feedback.max_force_n.
//       Validates: Requirements 5.2, 6.2, 6.3
//
//   P8 (transient pulse): compute_pulse_force_haption(t) == 0 for t < 0 and for
//       t > pulse.duration_s (and, by construction, when the pulse is inactive).
//       Validates: Requirements 5.2, 6.2, 6.3
//
// SANDBOX NOTE: there is no ROS 2 toolchain here, so the full node cannot run.
// This test therefore MIRRORS the exact math from
//   haption_force_manager/include/haption_force_manager/haption_strategy_base.hpp
//   - HapticStrategyBase::limit_vector(vector, limit)
//   - HapticStrategyBase::compute_pulse_force_haption(t)
//   - the amplitude gating rule in HapticStrategyBase::on_boundary_event
//   - the timer_callback combination:  limit_vector(f_fb + f_pulse, max_force_)
// using a plain 3-double vector implementation (no Eigen / no ROS).
//
// *** IMPORTANT: If the pulse formula or limit_vector clamp in
//     haption_strategy_base.hpp changes, the mirrored code below MUST be updated
//     to match, or this test no longer verifies the real implementation. ***
//
// Build & run (standalone, no ROS/Eigen):
//   g++ -std=c++17 -O2 -Wall -Wextra test_pulse_force_pbt.cpp -o test_pulse_force_pbt
//   ./test_pulse_force_pbt

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>

namespace {

using Vec3 = std::array<double, 3>;

double norm(const Vec3 & v) {
    return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

Vec3 add(const Vec3 & a, const Vec3 & b) {
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}

Vec3 scale(const Vec3 & v, double s) {
    return {v[0] * s, v[1] * s, v[2] * s};
}

// --- MIRROR of HapticStrategyBase::limit_vector (haption_strategy_base.hpp) ---
// static Eigen::Vector3d limit_vector(const Eigen::Vector3d & vector, double limit) {
//     const auto magnitude = vector.norm();
//     return limit > 0.0 && magnitude > limit ? vector * (limit / magnitude) : vector;
// }
Vec3 limit_vector(const Vec3 & vector, double limit) {
    const double magnitude = norm(vector);
    if (limit > 0.0 && magnitude > limit) {
        return scale(vector, limit / magnitude);
    }
    return vector;
}

// Parameters mirroring the parsed feedback.pulse.* state in the header.
struct PulseParams {
    bool pulse_active{true};
    double amplitude{0.0};        // pulse_amplitude_ (already intensity-scaled + capped)
    double frequency_hz{60.0};    // pulse_frequency_hz_
    double duration_s{0.15};      // pulse_duration_s_
    double decay_tau_s{0.05};     // pulse_decay_tau_s_
    double max_force_n{6.0};      // pulse_max_force_n_
    Vec3 dir{1.0, 0.0, 0.0};      // pulse_dir_haption_ (unit vector)
};

// --- MIRROR of HapticStrategyBase::compute_pulse_force_haption(double t) -------
// Returns zero outside the active window [0, duration]; self-clamped to
// pulse_max_force_n_.  (haption_strategy_base.hpp)
Vec3 compute_pulse_force_haption(const PulseParams & p, double t) {
    if (!p.pulse_active || t < 0.0 || t > p.duration_s) {
        return {0.0, 0.0, 0.0};
    }
    const double env = std::exp(-t / p.decay_tau_s);
    const double osc = std::sin(2.0 * M_PI * p.frequency_hz * t);
    Vec3 f = scale(p.dir, p.amplitude * env * osc);
    const double magnitude = norm(f);
    if (magnitude > p.max_force_n) {
        f = scale(f, p.max_force_n / magnitude);
    }
    return f;
}

// --- MIRROR of the amplitude rule inside HapticStrategyBase::on_boundary_event -
// pulse_amplitude_ = min(base_amplitude_ + intensity_gain_ * outward_speed,
//                        pulse_max_force_n_);
double gated_amplitude(double base_amplitude, double intensity_gain,
                       double outward_speed, double pulse_max_force_n) {
    return std::min(base_amplitude + intensity_gain * outward_speed, pulse_max_force_n);
}

struct Stats {
    std::uint64_t total{0};
    std::uint64_t p7_combined_checks{0};
    std::uint64_t p7_pulse_checks{0};
    std::uint64_t p8_checks{0};
    std::uint64_t inside_window{0};
};

}  // namespace

int main() {
    std::mt19937_64 rng(0xC0FFEEULL);  // fixed seed => reproducible counterexamples

    // Distributions for the randomly sampled inputs.
    std::uniform_real_distribution<double> max_force_dist(1.0, 25.0);     // feedback.max_force_n
    std::uniform_real_distribution<double> base_amp_dist(0.0, 20.0);      // pulse.amplitude_n
    std::uniform_real_distribution<double> gain_dist(0.0, 30.0);          // intensity_gain
    std::uniform_real_distribution<double> outward_dist(0.0, 3.0);        // outward_speed (m/s)
    std::uniform_real_distribution<double> freq_dist(1.0, 200.0);         // frequency_hz
    std::uniform_real_distribution<double> dur_dist(0.01, 0.5);           // duration_s
    std::uniform_real_distribution<double> tau_dist(0.005, 0.3);          // decay_tau_s
    std::uniform_real_distribution<double> dir_dist(-1.0, 1.0);           // direction components
    std::uniform_real_distribution<double> unit(0.0, 1.0);

    const double tol = 1e-6;

    Stats stats;
    bool failed = false;
    std::string first_counterexample;

    const int kSamples = 500000;
    for (int i = 0; i < kSamples && !failed; ++i) {
        // --- sample feedback cap ---
        const double max_force = max_force_dist(rng);

        // --- sample pulse cap, enforcing the design constraint
        //     pulse.max_force_n <= feedback.max_force_n (mirrors the ctor clamp) ---
        double pulse_max = max_force * unit(rng);   // in [0, max_force]
        if (pulse_max > max_force) {
            pulse_max = max_force;  // defensive; the ctor also clamps this
        }

        // --- amplitude via the gating rule (base + gain*outward_speed, capped) ---
        const double base_amp = base_amp_dist(rng);
        const double gain = gain_dist(rng);
        const double outward_speed = outward_dist(rng);
        const double amplitude = gated_amplitude(base_amp, gain, outward_speed, pulse_max);

        // --- unit direction (non-zero), matching the normalised pulse_dir_haption_ ---
        Vec3 dir{dir_dist(rng), dir_dist(rng), dir_dist(rng)};
        double dn = norm(dir);
        if (dn < 1e-9) {
            dir = {1.0, 0.0, 0.0};
            dn = 1.0;
        }
        dir = scale(dir, 1.0 / dn);

        PulseParams p;
        p.pulse_active = (unit(rng) < 0.9);  // occasionally inactive
        p.amplitude = amplitude;
        p.frequency_hz = freq_dist(rng);
        p.duration_s = dur_dist(rng);
        p.decay_tau_s = tau_dist(rng);
        p.max_force_n = pulse_max;
        p.dir = dir;

        // --- sample continuous feedback f_fb: bounded, up to a few x max_force,
        //     covering both within-cap and over-cap magnitudes (it is limited to
        //     max_force before summation in the real timer_callback) ---
        Vec3 fb_dir{dir_dist(rng), dir_dist(rng), dir_dist(rng)};
        double fbn = norm(fb_dir);
        if (fbn < 1e-9) {
            fb_dir = {1.0, 0.0, 0.0};
            fbn = 1.0;
        }
        fb_dir = scale(fb_dir, 1.0 / fbn);
        const double fb_mag = unit(rng) * 3.0 * max_force;   // 0 .. 3x cap
        const Vec3 f_fb_raw = scale(fb_dir, fb_mag);
        // In timer_callback the continuous feedback is limited to max_force first.
        const Vec3 f_fb = limit_vector(f_fb_raw, max_force);

        // --- sample time over [<0, 0..duration, >duration] ---
        double t;
        const double which = unit(rng);
        if (which < 0.2) {
            t = -unit(rng) * p.duration_s;                 // t < 0
        } else if (which < 0.8) {
            t = unit(rng) * p.duration_s;                  // t in [0, duration]
        } else {
            t = p.duration_s + unit(rng) * p.duration_s;   // t > duration
        }

        const Vec3 f_pulse = compute_pulse_force_haption(p, t);
        const double pulse_mag = norm(f_pulse);

        // --- P7: raw pulse bounded by pulse.max_force_n ---
        ++stats.p7_pulse_checks;
        if (pulse_mag > p.max_force_n + tol) {
            failed = true;
            char buf[512];
            std::snprintf(buf, sizeof(buf),
                "P7 pulse-cap violated: ||f_pulse||=%.9f > pulse_max=%.9f "
                "(amp=%.6f freq=%.4f tau=%.6f dur=%.6f t=%.6f active=%d)",
                pulse_mag, p.max_force_n, p.amplitude, p.frequency_hz,
                p.decay_tau_s, p.duration_s, t, static_cast<int>(p.pulse_active));
            first_counterexample = buf;
            break;
        }

        // --- P7: combined command bounded by feedback.max_force_n ---
        const Vec3 combined = limit_vector(add(f_fb, f_pulse), max_force);
        const double combined_mag = norm(combined);
        ++stats.p7_combined_checks;
        if (combined_mag > max_force + tol) {
            failed = true;
            char buf[512];
            std::snprintf(buf, sizeof(buf),
                "P7 combined-cap violated: ||limit(f_fb+f_pulse)||=%.9f > max_force=%.9f "
                "(||f_fb||=%.6f ||f_pulse||=%.6f pulse_max=%.6f t=%.6f)",
                combined_mag, max_force, norm(f_fb), pulse_mag, p.max_force_n, t);
            first_counterexample = buf;
            break;
        }

        // --- P8: pulse is exactly zero for t<0 and t>duration ---
        if (t < 0.0 || t > p.duration_s) {
            ++stats.p8_checks;
            if (pulse_mag != 0.0) {
                failed = true;
                char buf[512];
                std::snprintf(buf, sizeof(buf),
                    "P8 transient violated: ||f_pulse||=%.9e != 0 at t=%.6f "
                    "(duration=%.6f active=%d)",
                    pulse_mag, t, p.duration_s, static_cast<int>(p.pulse_active));
                first_counterexample = buf;
                break;
            }
        } else if (p.pulse_active) {
            ++stats.inside_window;
        }

        ++stats.total;
    }

    // --- Deterministic edge cases (boundaries of the transient window) ---
    if (!failed) {
        PulseParams p;
        p.pulse_active = true;
        p.amplitude = 5.0;
        p.frequency_hz = 60.0;
        p.duration_s = 0.15;
        p.decay_tau_s = 0.05;
        p.max_force_n = 6.0;
        p.dir = {1.0, 0.0, 0.0};

        // exactly at duration boundary => still allowed (t == duration), then just past.
        const Vec3 at_end = compute_pulse_force_haption(p, p.duration_s);
        const Vec3 past_end = compute_pulse_force_haption(p, std::nextafter(p.duration_s, 1e9));
        const Vec3 neg = compute_pulse_force_haption(p, -1e-9);
        const Vec3 inactive = compute_pulse_force_haption(PulseParams{false, 5.0, 60.0, 0.15, 0.05, 6.0, {1, 0, 0}}, 0.05);
        ++stats.p8_checks;
        if (norm(past_end) != 0.0 || norm(neg) != 0.0 || norm(inactive) != 0.0) {
            failed = true;
            first_counterexample = "P8 edge: pulse non-zero just past duration / t<0 / inactive";
        }
        (void)at_end;  // at_end may legitimately be non-zero (t == duration is inside)
    }

    std::printf("=== Pulse-force PBT (Task 8.3) ===\n");
    std::printf("Random samples run : %d\n", kSamples);
    std::printf("Total accepted     : %llu\n", static_cast<unsigned long long>(stats.total));
    std::printf("P7 pulse-cap checks: %llu\n", static_cast<unsigned long long>(stats.p7_pulse_checks));
    std::printf("P7 combined checks : %llu\n", static_cast<unsigned long long>(stats.p7_combined_checks));
    std::printf("P8 zero-outside chk: %llu\n", static_cast<unsigned long long>(stats.p8_checks));
    std::printf("Samples in [0,dur] : %llu\n", static_cast<unsigned long long>(stats.inside_window));

    if (failed) {
        std::printf("RESULT: FAILED\nCOUNTEREXAMPLE: %s\n", first_counterexample.c_str());
        return 1;
    }
    std::printf("RESULT: PASSED (P7 and P8 hold across all samples)\n");
    return 0;
}
