// Standalone C++17 integration/property test for the Desktop two-budget
// router: persistent sources are limited to the continuous rating before a
// separately admitted transient is overlaid under operating-peak and absolute
// hardware limits.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>

namespace {

using Vec3 = std::array<double, 3>;

double norm(const Vec3 & v) {
    return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

Vec3 add(const Vec3 & a, const Vec3 & b) {
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}

Vec3 scale(const Vec3 & v, double value) {
    return {value * v[0], value * v[1], value * v[2]};
}

Vec3 limit(const Vec3 & v, double maximum) {
    const double magnitude = norm(v);
    return maximum > 0.0 && magnitude > maximum ?
        scale(v, maximum / magnitude) : v;
}

Vec3 random_vector(std::mt19937_64 & rng, double max_magnitude) {
    std::uniform_real_distribution<double> signed_unit(-1.0, 1.0);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    Vec3 direction{signed_unit(rng), signed_unit(rng), signed_unit(rng)};
    const double magnitude = norm(direction);
    if (magnitude < 1e-12) direction = {1.0, 0.0, 0.0};
    else direction = scale(direction, 1.0 / magnitude);
    return scale(direction, max_magnitude * unit(rng));
}

struct Result {
    Vec3 hold{};
    Vec3 continuous{};
    Vec3 final_force{};
};

Result route(
    const Vec3 & external, const Vec3 & joystick, const Vec3 & hold_raw,
    const Vec3 & pulse_raw, bool pulse_fresh, bool pulse_admitted,
    double pulse_age_s, double hold_max, double continuous_max,
    double pulse_max, double pulse_max_duration,
    double operating_peak, double hardware_max) {
    Result result;
    result.hold = limit(hold_raw, hold_max);
    result.continuous = limit(
        add(add(external, joystick), result.hold), continuous_max);
    result.final_force = result.continuous;
    if (pulse_fresh && pulse_admitted && pulse_age_s <= pulse_max_duration) {
        result.final_force = limit(
            add(result.continuous, limit(pulse_raw, pulse_max)), operating_peak);
    }
    result.final_force = limit(result.final_force, hardware_max);
    return result;
}

}  // namespace

int main() {
    std::mt19937_64 rng(0x1117A11ULL);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    constexpr double kTol = 1e-9;

    for (int sample = 0; sample < 500000; ++sample) {
        const double continuous_max = 0.5 + 4.5 * unit(rng);
        const double operating_peak = continuous_max + 5.0 * unit(rng);
        const double hardware_max = operating_peak + 5.0 * unit(rng);
        const double pulse_max = 0.1 + 8.0 * unit(rng);
        const double hold_max = 0.1 + 8.0 * unit(rng);
        const double max_duration = 0.01 + 0.09 * unit(rng);
        const double pulse_age = 0.2 * unit(rng);
        const bool pulse_fresh = unit(rng) < 0.8;
        const bool pulse_admitted = unit(rng) < 0.8;

        const Result result = route(
            random_vector(rng, 20.0), random_vector(rng, 20.0),
            random_vector(rng, 20.0), random_vector(rng, 20.0),
            pulse_fresh, pulse_admitted, pulse_age,
            hold_max, continuous_max, pulse_max, max_duration,
            operating_peak, hardware_max);

        if (norm(result.hold) > hold_max + kTol) {
            std::printf("FAILED: F_hold was not independently bounded\n");
            return 1;
        }
        if (norm(result.continuous) > continuous_max + kTol) {
            std::printf("FAILED: persistent sources escaped continuous budget\n");
            return 1;
        }
        if (norm(result.final_force) > hardware_max + kTol) {
            std::printf("FAILED: final force escaped hardware backstop\n");
            return 1;
        }

        const bool pulse_used = pulse_fresh && pulse_admitted &&
            pulse_age <= max_duration;
        const double applicable_cap = pulse_used ? operating_peak : continuous_max;
        if (norm(result.final_force) > applicable_cap + kTol) {
            std::printf("FAILED: final force escaped its active budget\n");
            return 1;
        }
    }

    // Desktop worst case: a 2.8 N persistent force aligned with a 4 N,
    // 40 ms half-sine, resulting force capped to 6 N and repeated no faster
    // than once per second. Its Cartesian-force RMS proxy remains below the
    // documented 3 N continuous rating. This is a regression guard for the
    // chosen commissioning profile, not a substitute for Haption's thermal
    // limits or hardware testing.
    constexpr double kDt = 1.0 / 250.0;
    double sum_squared = 0.0;
    int samples = 0;
    for (double t = 0.0; t < 1.0; t += kDt) {
        const double pulse = t <= 0.04 ? 4.0 * std::sin(M_PI * t / 0.04) : 0.0;
        const double final_force = std::min(2.8 + pulse, 6.0);
        sum_squared += final_force * final_force;
        ++samples;
    }
    const double rms = std::sqrt(sum_squared / samples);
    if (rms > 3.0 + kTol) {
        std::printf("FAILED: Desktop one-second force RMS proxy %.6f N > 3 N\n", rms);
        return 1;
    }

    // A stale or over-duration pulse must not lift the 2.8 N base command.
    const Vec3 axis{1.0, 0.0, 0.0};
    const Result stale = route(
        scale(axis, 2.8), {}, {}, scale(axis, 4.0),
        false, true, 0.02, 2.8, 2.8, 4.0, 0.04, 6.0, 10.0);
    const Result expired = route(
        scale(axis, 2.8), {}, {}, scale(axis, 4.0),
        true, true, 0.041, 2.8, 2.8, 4.0, 0.04, 6.0, 10.0);
    if (std::abs(norm(stale.final_force) - 2.8) > kTol ||
        std::abs(norm(expired.final_force) - 2.8) > kTol) {
        std::printf("FAILED: stale/expired pulse changed continuous command\n");
        return 1;
    }

    std::printf("=== Desktop pulse integration PBT ===\n");
    std::printf("Desktop worst-case 1 s RMS proxy: %.3f N\n", rms);
    std::printf("RESULT: PASSED (continuous, peak, hardware, freshness, duration, hold)\n");
    return 0;
}
