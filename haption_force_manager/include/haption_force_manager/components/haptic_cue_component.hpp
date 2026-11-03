#ifndef HAPTION_FORCE_MANAGER_COMPONENTS_HAPTIC_CUE_COMPONENT_HPP_
#define HAPTION_FORCE_MANAGER_COMPONENTS_HAPTIC_CUE_COMPONENT_HPP_

// haptic_cue_component.hpp
//
// Vibration and pulse cues used to tell the operator what the grasp module is
// doing (this replaces the old obstacle-proximity vibration):
//
//   * OWNERSHIP vibration: a light, constant buzz that is felt for as long as
//     an autonomous component (the grasp module) owns the operator's arm, so
//     the operator knows the device is NOT in control. It fades in/out over
//     `ownership_ramp_s` and stops when ownership ends.
//   * READY pulse: one short vibration burst when the grasp-ready condition
//     is reached.
//   * LOST pulse: two short bursts when the grasp-ready condition is
//     left again before the grasp button has been pressed. A different rhythm
//     (single vs. double) so the two cues cannot be confused.
//
// A pulse is a Hann-windowed burst of a whole number (>= 2) of COSINE cycles
// centred in the window. Being even about its centre and zero-mean, it has
// zero net impulse AND zero first moment, so a hand/handle modelled as a mass
// ends the burst with neither residual velocity nor residual displacement: it
// is felt as a click/buzz but leaves no bump in the device pose (and thus in
// the teleoperation reference and the robot). A unipolar tap moves the arm out
// of the ready pose; a sine burst (odd about its centre) has zero impulse but a
// non-zero first moment, i.e. it still leaves a small net offset.
//
// Pulses are transient and are never played while ownership vibration is
// active (the operator has no control then; a grasp cannot be re-armed).
// Consecutive pulses are rate-limited by `retrigger_s` so a value chattering
// around the ready threshold cannot buzz the handle.
//
// INVARIANT: Eigen/std only, no ROS headers, matching the other components.
// The returned force is in the DEVICE frame and is not limited here: the
// force router applies the hardware backstop.

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace haption_force_manager {

enum class HapticCue { Ready, Lost };

struct HapticCueConfig {
    // Direction of every cue force in the device frame (need not be unit).
    Eigen::Vector3d axis{0.0, 0.0, 1.0};

    double ownership_amplitude_n{0.5};
    double ownership_frequency_hz{40.0};
    double ownership_ramp_s{0.15};

    // Burst carrier: each burst contains round(duration * pulse_frequency_hz)
    // whole cycles (at least two), so its net impulse and first moment are zero.
    double pulse_frequency_hz{50.0};

    double ready_peak_n{2.0};
    double ready_duration_s{0.24};

    double lost_peak_n{2.0};
    double lost_duration_s{0.16};
    double lost_gap_s{0.08};
    int lost_count{2};

    double retrigger_s{0.4};
};

class HapticCueComponent {
public:
    explicit HapticCueComponent(const HapticCueConfig & config = HapticCueConfig{})
    : config_(config) {
        const bool finite =
            config_.axis.allFinite() && std::isfinite(config_.ownership_amplitude_n) &&
            std::isfinite(config_.ownership_frequency_hz) && std::isfinite(config_.ownership_ramp_s) &&
            std::isfinite(config_.ready_peak_n) && std::isfinite(config_.ready_duration_s) &&
            std::isfinite(config_.lost_peak_n) && std::isfinite(config_.lost_duration_s) &&
            std::isfinite(config_.lost_gap_s) && std::isfinite(config_.retrigger_s) &&
            std::isfinite(config_.pulse_frequency_hz);
        if (!finite || config_.axis.norm() < 1e-9 || config_.ownership_amplitude_n < 0.0 ||
            config_.ownership_frequency_hz <= 0.0 || config_.ownership_ramp_s <= 0.0 ||
            config_.ready_peak_n < 0.0 || config_.ready_duration_s <= 0.0 ||
            config_.lost_peak_n < 0.0 || config_.lost_duration_s <= 0.0 ||
            config_.lost_gap_s < 0.0 || config_.lost_count < 1 || config_.retrigger_s < 0.0 ||
            config_.pulse_frequency_hz <= 0.0) {
            throw std::invalid_argument(
                "HapticCueConfig: axis must be non-zero; amplitudes, gaps and retrigger >= 0; "
                "frequencies, ramp, durations > 0; lost_count >= 1.");
        }
        config_.axis.normalize();
    }

    // set_owned(): the device is (true) / is not (false) in control of the
    // arm. Ownership starting aborts any pulse in progress.
    void set_owned(bool owned) {
        if (owned && !owned_) {
            pulse_active_ = false;
        }
        owned_ = owned;
    }

    // trigger(): start a pulse. Returns false (and does nothing) while
    // ownership vibration is active or within retrigger_s of the last pulse.
    bool trigger(HapticCue cue) {
        if (owned_ || level_ > 0.0 || pulse_active_ ||
            (last_trigger_ >= 0.0 && time_ - last_trigger_ < config_.retrigger_s)) {
            return false;
        }
        pulse_active_ = true;
        pulse_start_ = time_;
        pulse_cue_ = cue;
        last_trigger_ = time_;
        return true;
    }

    // compute(): advance by dt [s] and return the cue force (device frame).
    Eigen::Vector3d compute(double dt) {
        if (!(dt > 0.0) || !std::isfinite(dt)) {
            return Eigen::Vector3d::Zero();
        }
        time_ += dt;
        const double step = dt / config_.ownership_ramp_s;
        level_ = std::clamp(level_ + (owned_ ? step : -step), 0.0, 1.0);

        double magnitude = 0.0;
        if (level_ > 0.0) {
            phase_ = std::fmod(phase_ + 2.0 * M_PI * config_.ownership_frequency_hz * dt, 2.0 * M_PI);
            magnitude += level_ * config_.ownership_amplitude_n * std::sin(phase_);
        } else {
            phase_ = 0.0;
        }
        if (pulse_active_) {
            magnitude += pulse_magnitude(time_ - pulse_start_);
        }
        return magnitude * config_.axis;
    }

    // Instantaneous ownership fade level in [0, 1] (0 = silent).
    double ownership_level() const { return level_; }
    bool pulse_active() const { return pulse_active_; }

    // reset(): silence everything (e.g. after stale inputs).
    void reset() {
        owned_ = false;
        level_ = 0.0;
        phase_ = 0.0;
        pulse_active_ = false;
    }

    const HapticCueConfig & config() const { return config_; }

private:
    // Windowed bursts: k-th burst of the pattern starts at k*(duration + gap).
    double pulse_magnitude(double elapsed) {
        const bool ready = pulse_cue_ == HapticCue::Ready;
        const double duration = ready ? config_.ready_duration_s : config_.lost_duration_s;
        const double peak = ready ? config_.ready_peak_n : config_.lost_peak_n;
        const int count = ready ? 1 : config_.lost_count;
        const double period = duration + (ready ? 0.0 : config_.lost_gap_s);
        if (elapsed >= period * (count - 1) + duration) {
            pulse_active_ = false;
            return 0.0;
        }
        const double within = std::fmod(elapsed, period);
        if (within >= duration) {
            return 0.0;
        }
        // >= 2 whole cycles: with a single cycle the Hann-windowed cosine has a
        // non-zero mean.
        const double cycles = std::max(2.0, std::round(duration * config_.pulse_frequency_hz));
        const double x = within / duration;
        const double window = 0.5 * (1.0 - std::cos(2.0 * M_PI * x));
        return peak * window * std::cos(2.0 * M_PI * cycles * (x - 0.5));
    }

    HapticCueConfig config_;
    bool owned_{false};
    double level_{0.0};
    double phase_{0.0};
    double time_{0.0};
    bool pulse_active_{false};
    double pulse_start_{0.0};
    HapticCue pulse_cue_{HapticCue::Ready};
    double last_trigger_{-1.0};
};

}  // namespace haption_force_manager

#endif  // HAPTION_FORCE_MANAGER_COMPONENTS_HAPTIC_CUE_COMPONENT_HPP_
