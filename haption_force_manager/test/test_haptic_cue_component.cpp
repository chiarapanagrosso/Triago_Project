// test_haptic_cue_component.cpp
//
// gtest test of the real production header components/haptic_cue_component.hpp
// (Eigen-only, no ROS): ownership vibration, READY/LOST pulses and their guards.

#include "haption_force_manager/components/haptic_cue_component.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace haption_force_manager {
namespace {

constexpr double kDt = 0.004;

std::vector<double> run(HapticCueComponent & cue, double seconds) {
    std::vector<double> samples;
    for (double t = 0.0; t < seconds; t += kDt) {
        samples.push_back(cue.compute(kDt).z());
    }
    return samples;
}

double peak(const std::vector<double> & samples) {
    double best = 0.0;
    for (double s : samples) best = std::max(best, std::abs(s));
    return best;
}

// Number of separate bursts: runs of non-zero samples separated by >= 5 ms of silence.
int count_bursts(const std::vector<double> & samples) {
    int bursts = 0;
    int silent = 1000;
    for (double s : samples) {
        if (std::abs(s) > 1e-9) {
            if (silent * kDt >= 0.005) ++bursts;
            silent = 0;
        } else {
            ++silent;
        }
    }
    return bursts;
}

double net_impulse(const std::vector<double> & samples) {
    double sum = 0.0;
    for (double s : samples) sum += s * kDt;
    return sum;
}

TEST(HapticCue, SilentByDefault) {
    HapticCueComponent cue;
    EXPECT_EQ(peak(run(cue, 0.5)), 0.0);
    EXPECT_EQ(cue.ownership_level(), 0.0);
}

TEST(HapticCue, OwnershipVibrationIsLightAndBoundedByAmplitude) {
    HapticCueConfig config;
    config.ownership_amplitude_n = 0.3;
    HapticCueComponent cue(config);
    cue.set_owned(true);
    const auto samples = run(cue, 1.0);
    EXPECT_GT(peak(samples), 0.25);
    EXPECT_LE(peak(samples), 0.3 + 1e-9);
    EXPECT_DOUBLE_EQ(cue.ownership_level(), 1.0);
}

TEST(HapticCue, OwnershipFadesInAndStopsWhenReleased) {
    HapticCueConfig config;
    config.ownership_ramp_s = 0.2;
    config.ownership_amplitude_n = 0.3;
    HapticCueComponent cue(config);
    cue.set_owned(true);
    const auto fade_in = run(cue, 0.05);
    EXPECT_LT(peak(fade_in), 0.3 * 0.3);  // still ramping in
    run(cue, 1.0);
    cue.set_owned(false);
    run(cue, 0.25);  // longer than the ramp
    EXPECT_EQ(cue.ownership_level(), 0.0);
    EXPECT_EQ(peak(run(cue, 0.5)), 0.0);
}

TEST(HapticCue, ReadyIsOneBurstBoundedByThePeakAndOfConfiguredLength) {
    HapticCueConfig config;
    config.ready_peak_n = 3.0;
    config.ready_duration_s = 0.10;
    HapticCueComponent cue(config);
    ASSERT_TRUE(cue.trigger(HapticCue::Ready));
    const auto samples = run(cue, 0.4);
    EXPECT_EQ(count_bursts(samples), 1);
    EXPECT_LE(peak(samples), 3.0 + 1e-9);
    EXPECT_GT(peak(samples), 0.85 * 3.0);
    EXPECT_FALSE(cue.pulse_active());
    // Nothing after the burst (0.10 s = 25 samples of 4 ms).
    for (std::size_t i = 27; i < samples.size(); ++i) EXPECT_EQ(samples[i], 0.0);
}

TEST(HapticCue, PulsesHaveZeroNetImpulseSoTheHandIsNotPushed) {
    HapticCueComponent cue;
    ASSERT_TRUE(cue.trigger(HapticCue::Ready));
    const auto ready = run(cue, 0.4);
    EXPECT_NEAR(net_impulse(ready), 0.0, 0.002);  // N*s
    run(cue, 0.5);  // clear the retrigger window
    ASSERT_TRUE(cue.trigger(HapticCue::Lost));
    EXPECT_NEAR(net_impulse(run(cue, 0.5)), 0.0, 0.002);
}

// Net displacement of a unit free mass driven by the samples: the pose "bump"
// left in the device (and so in the reference) once the burst has ended.
double net_displacement(const std::vector<double> & samples) {
    double velocity = 0.0;
    double position = 0.0;
    for (double s : samples) {
        velocity += s * kDt;
        position += velocity * kDt;
    }
    return position;
}

TEST(HapticCue, PulsesLeaveNoResidualDisplacement) {
    HapticCueComponent cue;
    ASSERT_TRUE(cue.trigger(HapticCue::Ready));
    // A whole-cycle sine burst would leave ~5e-6 m/kg here; the centred cosine
    // burst has zero first moment.
    EXPECT_NEAR(net_displacement(run(cue, 0.4)), 0.0, 1e-7);
    run(cue, 0.5);
    ASSERT_TRUE(cue.trigger(HapticCue::Lost));
    EXPECT_NEAR(net_displacement(run(cue, 0.6)), 0.0, 1e-7);
}

TEST(HapticCue, ReadyIsLongerThanBefore) {
    HapticCueComponent cue;
    ASSERT_TRUE(cue.trigger(HapticCue::Ready));
    const auto samples = run(cue, 0.5);
    std::size_t last = 0;
    for (std::size_t i = 0; i < samples.size(); ++i) {
        if (std::abs(samples[i]) > 1e-9) last = i;
    }
    EXPECT_GT((last + 1) * kDt, 0.2);
}

TEST(HapticCue, LostIsADoubleBurstOfTheSamePeakAsReady) {
    HapticCueComponent cue;
    ASSERT_TRUE(cue.trigger(HapticCue::Lost));
    const auto samples = run(cue, 0.5);
    EXPECT_EQ(count_bursts(samples), 2);
    EXPECT_LE(peak(samples), cue.config().lost_peak_n + 1e-9);
}

TEST(HapticCue, RetriggerGuardRateLimitsPulses) {
    HapticCueConfig config;
    config.retrigger_s = 0.4;
    HapticCueComponent cue(config);
    ASSERT_TRUE(cue.trigger(HapticCue::Ready));
    run(cue, 0.2);
    EXPECT_FALSE(cue.trigger(HapticCue::Lost));  // within retrigger window
    run(cue, 0.25);
    EXPECT_TRUE(cue.trigger(HapticCue::Lost));   // window elapsed
}

TEST(HapticCue, NoPulsesWhileTheArmIsOwnedAndOwnershipAbortsAPulse) {
    HapticCueComponent cue;
    cue.set_owned(true);
    EXPECT_FALSE(cue.trigger(HapticCue::Ready));

    HapticCueComponent other;
    ASSERT_TRUE(other.trigger(HapticCue::Lost));
    run(other, 0.02);
    other.set_owned(true);
    EXPECT_FALSE(other.pulse_active());
    // Only the light ownership buzz remains.
    EXPECT_LE(peak(run(other, 0.5)), other.config().ownership_amplitude_n + 1e-9);
}

TEST(HapticCue, ForceIsAlongTheNormalisedAxis) {
    HapticCueConfig config;
    config.axis = Eigen::Vector3d(0.0, 3.0, 0.0);
    HapticCueComponent cue(config);
    ASSERT_TRUE(cue.trigger(HapticCue::Ready));
    double largest_y = 0.0;
    for (int i = 0; i < 25; ++i) {
        const Eigen::Vector3d force = cue.compute(kDt);
        EXPECT_NEAR(force.x(), 0.0, 1e-12);
        EXPECT_NEAR(force.z(), 0.0, 1e-12);
        largest_y = std::max(largest_y, std::abs(force.y()));
    }
    EXPECT_GT(largest_y, 1.0);
}

TEST(HapticCue, InvalidConfigThrows) {
    HapticCueConfig bad;
    bad.ownership_frequency_hz = 0.0;
    EXPECT_THROW(HapticCueComponent{bad}, std::invalid_argument);
    HapticCueConfig zero_axis;
    zero_axis.axis = Eigen::Vector3d::Zero();
    EXPECT_THROW(HapticCueComponent{zero_axis}, std::invalid_argument);
}

}  // namespace
}  // namespace haption_force_manager
