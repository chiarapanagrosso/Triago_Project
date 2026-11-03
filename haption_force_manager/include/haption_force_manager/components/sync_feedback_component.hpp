#ifndef HAPTION_FORCE_MANAGER_COMPONENTS_SYNC_FEEDBACK_COMPONENT_HPP_
#define HAPTION_FORCE_MANAGER_COMPONENTS_SYNC_FEEDBACK_COMPONENT_HPP_

// sync_feedback_component.hpp
//
// Canonical implementation of W_sync: the clutch synchronization
// spring-damper felt by the operator in EVERY experimental condition
// (C, CFI, CFV, CB, CFBI, CFBV). See CONTEXT.md for the full architecture rationale.
//
// This is the single reusable implementation of the force law that
// PoseErrorStrategy already computes; PoseErrorStrategy is refactored (in a
// follow-up commit) into a thin wrapper delegating to this component, and
// the new SyncForceFeedback uses it directly with
// executed_reference = /qp/target_state/<arm> (whatever is currently
// published there -- human-only or blended; this component does not know or
// care which).
//
// INVARIANT: Eigen only, no ROS headers. This component must not apply the
// robot->Haption frame conversion or any global force/torque limiting --
// both remain the exclusive responsibility of HapticStrategyBase.

#include "haption_force_manager/components/first_order_filter.hpp"
#include "haption_force_manager/model/haptic_types.hpp"
#include <Eigen/Geometry>

namespace haption_force_manager {

struct SyncFeedbackConfig {
    double linear_stiffness{20.0};
    double angular_stiffness{1.0};
    // Velocity damping terms are a configurable EXTENSION over the legacy
    // PoseErrorStrategy behavior. Defaulted to 0 so that, with legacy-default
    // gains, SyncFeedbackComponent reproduces PoseErrorStrategy's output
    // numerically exactly (see test/test_sync_feedback_component_pbt.cpp).
    double linear_damping{0.0};
    double angular_damping{0.0};
    // Low-pass filter applied to actual_robot's velocity BEFORE it enters the
    // damping term below (NOT to the reference velocity, which is already
    // smooth -- it comes from target_manager's analytic trajectory -- and
    // NOT to the final rendered force, unlike GuidanceImpedanceFeedback's
    // output-side lpf_alpha). actual_robot.linear/angular_velocity is
    // measured (ultimately from /joint_states), and unfiltered sensor noise
    // multiplied by *_damping shows up directly as high-frequency force on
    // the handle -- see README.md "Desktop commissioning": "for
    // high-frequency buzz correlated with velocity noise, try less damping".
    // Defaulted to 1.0 (no filtering) so, combined with linear_damping/
    // angular_damping defaulting to 0, legacy-default gains still reproduce
    // PoseErrorStrategy's output numerically exactly.
    double velocity_lpf_alpha{1.0};
};

class SyncFeedbackComponent {
public:
    explicit SyncFeedbackComponent(const SyncFeedbackConfig & config = SyncFeedbackConfig{})
    : config_(config),
      linear_velocity_filter_(config.velocity_lpf_alpha),
      angular_velocity_filter_(config.velocity_lpf_alpha) {}

    // compute(): F_sync = Kp_lin*(p_actual - p_ref) + Kd_lin*(v_actual_filtered - v_ref)
    //            tau_sync = Kp_ang*orientation_error(actual, ref)
    //                       + Kd_ang*(omega_actual_filtered - omega_ref)
    // Position sign convention is preserved EXACTLY from the legacy
    // PoseErrorStrategy: actual minus reference (not reference minus
    // actual). Orientation error uses shortest-path quaternion handling (q
    // and -q must produce the same error), matching PoseErrorStrategy's
    // existing dot-product sign flip.
    //
    // v_actual_filtered/omega_actual_filtered are the outputs of a
    // first-order low-pass filter (velocity_lpf_alpha) that this call
    // advances by one tick, so compute() is no longer stateless/const --
    // see reset().
    Wrench6d compute(
        const CartesianState & executed_reference,
        const CartesianState & actual_robot) {
        const Eigen::Vector3d filtered_linear_velocity =
            linear_velocity_filter_.update(actual_robot.linear_velocity);
        Wrench6d result;
        result.force =
            config_.linear_stiffness * (actual_robot.position - executed_reference.position)
            + config_.linear_damping *
                (filtered_linear_velocity - executed_reference.linear_velocity);

        const Eigen::Vector3d filtered_angular_velocity =
            angular_velocity_filter_.update(actual_robot.angular_velocity);
        Eigen::Quaterniond reference_orientation = executed_reference.orientation;
        Eigen::Quaterniond actual_orientation = actual_robot.orientation;
        if (reference_orientation.dot(actual_orientation) < 0.0) {
            actual_orientation.coeffs() *= -1.0;
        }
        const Eigen::AngleAxisd rotation_error(
            actual_orientation * reference_orientation.conjugate());
        result.torque =
            config_.angular_stiffness * rotation_error.axis() * rotation_error.angle()
            + config_.angular_damping *
                (filtered_angular_velocity - executed_reference.angular_velocity);
        return result;
    }

    // reset(): clears both velocity LPF states to exactly zero. Call this
    // whenever the upstream actual/reference signal is stale or the active
    // arm changes, so the filter does not resume from another arm's (or a
    // stale connection's) velocity -- mirrors GuidanceImpedanceFeedback's
    // reset() and SyncForceFeedback's existing reset-on-stale
    // handling for the guidance components.
    void reset() {
        linear_velocity_filter_.reset();
        angular_velocity_filter_.reset();
    }

    const SyncFeedbackConfig & config() const { return config_; }

private:
    SyncFeedbackConfig config_;
    FirstOrderVectorFilter linear_velocity_filter_;
    FirstOrderVectorFilter angular_velocity_filter_;
};

}  // namespace haption_force_manager

#endif  // HAPTION_FORCE_MANAGER_COMPONENTS_SYNC_FEEDBACK_COMPONENT_HPP_
