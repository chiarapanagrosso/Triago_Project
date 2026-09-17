// Standalone C++17 property test for HapticStrategyBase's separate pulse
// channel. No ROS/Eigen dependency is required.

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

double dot(const Vec3 & a, const Vec3 & b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

Vec3 scale(const Vec3 & v, double value) {
    return {value * v[0], value * v[1], value * v[2]};
}

Vec3 normalize(const Vec3 & v) {
    const double magnitude = norm(v);
    return magnitude > 1e-12 ? scale(v, 1.0 / magnitude) : Vec3{};
}

Vec3 limit(const Vec3 & v, double maximum) {
    const double magnitude = norm(v);
    return maximum > 0.0 && magnitude > maximum ?
        scale(v, maximum / magnitude) : v;
}

double gated_amplitude(
    double base, double gain, double outward_speed, double maximum) {
    return std::min(base + gain * std::max(0.0, outward_speed), maximum);
}

Vec3 pulse(
    const Vec3 & direction, double amplitude, double maximum,
    double duration, double frequency, double decay_tau,
    bool half_sine, bool active, double t) {
    if (!active || t < 0.0 || t > duration) return {};
    const double waveform = half_sine ?
        std::sin(M_PI * t / duration) :
        std::exp(-t / decay_tau) * std::sin(2.0 * M_PI * frequency * t);
    return limit(scale(direction, amplitude * waveform), maximum);
}

// Mirrors robot_to_haption_rotation = diag(-1,-1,+1) and the production
// inward direction: R * (-outward_robot).
Vec3 inward_haption(const Vec3 & outward_robot) {
    const Vec3 outward = normalize(outward_robot);
    return normalize({outward[0], outward[1], -outward[2]});
}

Vec3 outward_haption(const Vec3 & outward_robot) {
    const Vec3 outward = normalize(outward_robot);
    return {-outward[0], -outward[1], outward[2]};
}

}  // namespace

int main() {
    std::mt19937_64 rng(0xC0FFEEULL);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::uniform_real_distribution<double> signed_unit(-1.0, 1.0);
    constexpr double kTol = 1e-9;

    for (int sample = 0; sample < 500000; ++sample) {
        Vec3 outward{signed_unit(rng), signed_unit(rng), signed_unit(rng)};
        if (norm(outward) < 1e-9) outward = {1.0, 0.0, 0.0};
        const Vec3 direction = inward_haption(outward);
        const Vec3 transformed_outward = outward_haption(outward);
        if (std::abs(norm(direction) - 1.0) > kTol ||
            std::abs(dot(direction, transformed_outward) + 1.0) > kTol) {
            std::printf("FAILED: inward boundary direction is not opposite outward\n");
            return 1;
        }

        const double maximum = 0.1 + 9.9 * unit(rng);
        const double amplitude = gated_amplitude(
            5.0 * unit(rng), 20.0 * unit(rng), signed_unit(rng), maximum);
        const double duration = 0.005 + 0.195 * unit(rng);
        const double t = (-0.25 + 1.5 * unit(rng)) * duration;
        const Vec3 half = pulse(
            direction, amplitude, maximum, duration, 45.0, 0.04,
            true, true, t);

        if (norm(half) > maximum + kTol) {
            std::printf("FAILED: half-sine exceeded its component cap\n");
            return 1;
        }
        if ((t < 0.0 || t > duration) && norm(half) != 0.0) {
            std::printf("FAILED: half-sine non-zero outside its duration\n");
            return 1;
        }
        if (t >= 0.0 && t <= duration && dot(half, direction) < -kTol) {
            std::printf("FAILED: half-sine reversed the informative direction\n");
            return 1;
        }

        const Vec3 damped = pulse(
            direction, amplitude, maximum, duration,
            1.0 + 199.0 * unit(rng), 0.005 + 0.295 * unit(rng),
            false, true, t);
        if (norm(damped) > maximum + kTol) {
            std::printf("FAILED: legacy damped sine exceeded its component cap\n");
            return 1;
        }
    }

    const Vec3 direction{0.0, 1.0, 0.0};
    const Vec3 midpoint = pulse(
        direction, 4.0, 4.0, 0.04, 45.0, 0.015, true, true, 0.02);
    if (std::abs(norm(midpoint) - 4.0) > kTol || dot(midpoint, direction) < 0.0) {
        std::printf("FAILED: Desktop half-sine does not reach its positive peak\n");
        return 1;
    }
    if (norm(pulse(direction, 4.0, 4.0, 0.04, 45.0, 0.015,
                   true, false, 0.02)) != 0.0) {
        std::printf("FAILED: inactive pulse was non-zero\n");
        return 1;
    }

    std::printf("=== Separate pulse-channel PBT ===\n");
    std::printf("RESULT: PASSED (cap, duration, inward direction, non-reversal, legacy waveform)\n");
    return 0;
}
