#ifndef HAPTION_FORCE_MANAGER_COMPONENTS_FIRST_ORDER_FILTER_HPP_
#define HAPTION_FORCE_MANAGER_COMPONENTS_FIRST_ORDER_FILTER_HPP_

// first_order_filter.hpp
//
// Reusable first-order (exponential) low-pass filter over an Eigen::Vector3d.
// Used by GuidanceFeedbackComponent to smooth the raw guidance force before
// it is summed with W_sync (see guidance_feedback_component.hpp).
//
// INVARIANT: Eigen only, no ROS headers (see CONTEXT.md / haptic_types.hpp).

#include <Eigen/Dense>
#include <algorithm>

namespace haption_force_manager {

// FirstOrderVectorFilter implements y[k] = alpha*x[k] + (1-alpha)*y[k-1].
// alpha in (0, 1]: 1.0 means no filtering (y[k] == x[k] every tick); smaller
// values filter more aggressively. alpha is clamped to [0, 1] at
// construction time so a misconfigured gain cannot destabilize the filter
// (alpha < 0 or > 1 would make the recursion diverge).
class FirstOrderVectorFilter {
public:
    explicit FirstOrderVectorFilter(double alpha)
    : alpha_(std::clamp(alpha, 0.0, 1.0)), state_(Eigen::Vector3d::Zero()) {}

    // update() advances the filter by one tick and returns the new state.
    Eigen::Vector3d update(const Eigen::Vector3d & input) {
        state_ = alpha_ * input + (1.0 - alpha_) * state_;
        return state_;
    }

    // reset() sets the internal state exactly to zero (e.g. when the
    // upstream signal becomes stale/disabled, so the next update() does not
    // resume from a stale non-zero value).
    void reset() { state_.setZero(); }

private:
    double alpha_{1.0};
    Eigen::Vector3d state_;
};

}  // namespace haption_force_manager

#endif  // HAPTION_FORCE_MANAGER_COMPONENTS_FIRST_ORDER_FILTER_HPP_
