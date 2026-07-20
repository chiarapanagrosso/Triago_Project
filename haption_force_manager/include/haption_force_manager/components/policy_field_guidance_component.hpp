#ifndef HAPTION_FORCE_MANAGER_COMPONENTS_POLICY_FIELD_GUIDANCE_COMPONENT_HPP_
#define HAPTION_FORCE_MANAGER_COMPONENTS_POLICY_FIELD_GUIDANCE_COMPONENT_HPP_

// policy_field_guidance_component.hpp
//
// PolicyFieldGuidanceComponent RENDERS a dedicated trajectory-flow haptic
// velocity field as a bounded, direction-preserving force. It does NOT
// construct that field: the field itself (tangential progression along the
// generalized ProDMP trajectory plus normal recovery toward the trajectory
// corridor) is computed entirely upstream, in shared_autonomy_arbitrator,
// and published as the twist of a dedicated
// geometry_msgs/msg/TwistStamped message on /arbitrator/policy_field/<arm>
// -- see the "TRIAGo Trajectory-Flow Policy-Field Guidance" handoff,
// Sections 4 and 7. This component's ONLY job is
//     policy velocity field  ->  smoothly bounded haptic wrench
//
// This is a REPLACEMENT of the component's previous role: it used to
// directly re-render the SAME spring-like assistive velocity the arbitrator
// used for autonomous blending (assist_lin/assist_ang, carried on
// /arbitrator/guidance_target/<arm>'s twist) -- which made this renderer feel
// almost identical to the "impedance" renderer (both were ultimately driven
// by "trajectory error -> assistive spring velocity"). It now renders a
// genuinely distinct field (tangent-plus-normal, from the DEDICATED
// /arbitrator/policy_field/<arm> topic) instead.
//
// INVARIANT (unchanged): like GuidanceFeedbackComponent, this component
// must NOT read the executed QP reference and must NOT know whether B is
// enabled -- PolicyFieldGuidanceInput carries only the field vectors. It
// must also stay in the ROBOT frame: no manual Haption axis mapping here --
// HapticStrategyBase performs that rotation once for the composed wrench.
//
// INVARIANT: Eigen only, no ROS headers.
//
// INVARIANT: this component does not reconstruct any trajectory geometry.
// Do not add ProDMP/trajectory access here -- see the handoff's Section 3.1
// architectural decision ("Do not reconstruct trajectory geometry inside
// PolicyFieldGuidanceComponent").

#include "haption_force_manager/model/haptic_types.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>

namespace haption_force_manager {

// PolicyFieldGuidanceInput: the already-computed trajectory-flow policy
// velocity field (tangent-plus-normal, from shared_autonomy_arbitrator),
// nothing else. Deliberately contains ONLY the field vectors (handoff
// Section 7.1: "Update PolicyFieldGuidanceInput to contain only:
// linear_field, angular_field") -- the previous covariance/authority
// scaling inputs are removed from this renderer, since the confidence
// weighting is already encoded semantically in the field's normal
// component upstream (robot_confidence scales the normal-recovery term in
// shared_autonomy_arbitrator's policy_field.py); applying a second,
// Cartesian elementwise covariance/authority scale here again could distort
// the field's direction and would double-gate the same confidence signal.
struct PolicyFieldGuidanceInput {
    Eigen::Vector3d linear_field{Eigen::Vector3d::Zero()};   // robot frame
    Eigen::Vector3d angular_field{Eigen::Vector3d::Zero()};  // robot frame
};

struct PolicyFieldGuidanceConfig {
    // Gain applied to the incoming policy velocity field before bounding
    // (see smooth_norm_bounded below). Conservative defaults are used here
    // because, unlike the OLD spring-like assist_lin signal (which decayed
    // to zero once the operator reached the target), the NEW policy field
    // contains a PERSISTENT tangential term while the operator is anywhere
    // near the trajectory (handoff Section 7.3: "Use conservative initial
    // force values because the new policy contains a persistent tangential
    // term").
    double linear_field_gain{15.0};
    double angular_field_gain{0.5};
    double max_force{2.0};
    double max_torque{0.10};
    // Backward-compatible parameter name: this now controls only the ATTACK
    // smoothing of the rendered magnitude. Magnitude decreases and zero-field
    // release are immediate, and the current field direction is never mixed
    // with an old direction.
    double lpf_alpha{0.09};
    bool enable_torque{false};
};

// Smooth only the scalar magnitude while preserving the current desired
// direction exactly. Rising magnitudes use a first-order attack; falling
// magnitudes (including zero) release immediately. Therefore the renderer
// cannot keep pushing in a stale direction after the unilateral tunnel wall
// switches off or reverses.
class ImmediateReleaseMagnitudeFilter {
public:
    explicit ImmediateReleaseMagnitudeFilter(double attack_alpha)
    : attack_alpha_(std::clamp(attack_alpha, 0.0, 1.0)) {}

    Eigen::Vector3d update(const Eigen::Vector3d & desired) {
        const double desired_magnitude = desired.norm();
        if (desired_magnitude < 1e-12) {
            magnitude_ = 0.0;
            return Eigen::Vector3d::Zero();
        }

        if (desired_magnitude > magnitude_) {
            magnitude_ = attack_alpha_ * desired_magnitude
                       + (1.0 - attack_alpha_) * magnitude_;
        } else {
            magnitude_ = desired_magnitude;
        }

        return desired * (magnitude_ / desired_magnitude);
    }

    void reset() { magnitude_ = 0.0; }

private:
    double attack_alpha_;
    double magnitude_{0.0};
};

class PolicyFieldGuidanceComponent {
public:
    explicit PolicyFieldGuidanceComponent(
        const PolicyFieldGuidanceConfig & config = PolicyFieldGuidanceConfig{})
    : config_(config), linear_filter_(config.lpf_alpha), angular_filter_(config.lpf_alpha) {}

    // compute(): direction-preserving, norm-bounded rendering of the
    // supplied policy velocity field (handoff Section 7.2):
    //   scaled       = gain * field
    //   bounded_norm = limit * tanh(||scaled|| / limit)
    //   bounded      = scaled * (bounded_norm / ||scaled||)
    //   result       = attack-smoothed magnitude * CURRENT bounded direction
    // Unlike the OLD per-axis tanh saturation (which could rotate a
    // multi-axis vector's direction whenever different axes saturated by
    // different amounts), this bounds the VECTOR NORM while preserving
    // direction exactly -- important here because the tangent-plus-normal
    // field's DIRECTION is itself meaningful. The magnitude envelope then
    // smooths engagement without delaying wall release or direction changes.
    Wrench6d compute(const PolicyFieldGuidanceInput & input) {
        Wrench6d result;
        result.force = linear_filter_.update(smooth_norm_bounded(
            input.linear_field, config_.linear_field_gain, config_.max_force));

        if (config_.enable_torque) {
            result.torque = angular_filter_.update(smooth_norm_bounded(
                input.angular_field, config_.angular_field_gain, config_.max_torque));
        } else {
            angular_filter_.reset();
            result.torque.setZero();
        }
        return result;
    }

    // reset(): clears both magnitude states to exactly zero, mirroring
    // GuidanceFeedbackComponent::reset() -- called by the composite strategy
    // whenever guidance becomes stale/disabled.
    void reset() {
        linear_filter_.reset();
        angular_filter_.reset();
    }

    const PolicyFieldGuidanceConfig & config() const { return config_; }

private:
    // smooth_norm_bounded: direction-preserving smooth norm limit (handoff
    // Section 7.2). Guarantees:
    //     direction(output) == direction(gain * field)   (when nonzero)
    //     norm(output) <= limit
    // A no-op scale-only (returns gain * field, unbounded) if limit <= 0,
    // matching the other components' "limit <= 0 disables the cap"
    // convention.
    static Eigen::Vector3d smooth_norm_bounded(
        const Eigen::Vector3d & field, double gain, double limit) {
        const Eigen::Vector3d scaled = gain * field;
        if (limit <= 0.0) {
            return scaled;
        }
        const double magnitude = scaled.norm();
        if (magnitude < 1e-12) {
            return Eigen::Vector3d::Zero();
        }
        const double bounded_magnitude = limit * std::tanh(magnitude / limit);
        return scaled * (bounded_magnitude / magnitude);
    }

    PolicyFieldGuidanceConfig config_;
    ImmediateReleaseMagnitudeFilter linear_filter_;
    ImmediateReleaseMagnitudeFilter angular_filter_;
};

}  // namespace haption_force_manager

#endif  // HAPTION_FORCE_MANAGER_COMPONENTS_POLICY_FIELD_GUIDANCE_COMPONENT_HPP_
