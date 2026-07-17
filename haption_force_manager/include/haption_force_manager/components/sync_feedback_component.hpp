#ifndef HAPTION_FORCE_MANAGER_COMPONENTS_SYNC_FEEDBACK_COMPONENT_HPP_
#define HAPTION_FORCE_MANAGER_COMPONENTS_SYNC_FEEDBACK_COMPONENT_HPP_

// sync_feedback_component.hpp
//
// Canonical implementation of W_sync: the clutch synchronization
// spring-damper felt by the operator in EVERY experimental condition
// (C, CF, CB, CFB). See CONTEXT.md for the full architecture rationale.
//
// This is the single reusable implementation of the force law that
// PoseErrorStrategy already computes; PoseErrorStrategy is refactored (in a
// follow-up commit) into a thin wrapper delegating to this component, and
// the new ClutchSharedAutonomyStrategy uses it directly with
// executed_reference = /qp/target_state/<arm> (whatever is currently
// published there -- human-only or blended; this component does not know or
// care which).
//
// INVARIANT: Eigen only, no ROS headers. This component must not apply the
// robot->Haption frame conversion or any global force/torque limiting --
// both remain the exclusive responsibility of HapticStrategyBase.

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
    bool enable_torque{true};
};

class SyncFeedbackComponent {
public:
    explicit SyncFeedbackComponent(const SyncFeedbackConfig & config = SyncFeedbackConfig{})
    : config_(config) {}

    // compute(): F_sync = Kp_lin*(p_actual - p_ref) + Kd_lin*(v_actual - v_ref)
    //            tau_sync = Kp_ang*orientation_error(actual, ref)
    //                       + Kd_ang*(omega_actual - omega_ref)
    // Position sign convention is preserved EXACTLY from the legacy
    // PoseErrorStrategy: actual minus reference (not reference minus
    // actual). Orientation error uses shortest-path quaternion handling (q
    // and -q must produce the same error), matching PoseErrorStrategy's
    // existing dot-product sign flip.
    Wrench6d compute(
        const CartesianState & executed_reference,
        const CartesianState & actual_robot) const {
        Wrench6d result;
        result.force =
            config_.linear_stiffness * (actual_robot.position - executed_reference.position)
            + config_.linear_damping *
                (actual_robot.linear_velocity - executed_reference.linear_velocity);

        if (config_.enable_torque) {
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
                    (actual_robot.angular_velocity - executed_reference.angular_velocity);
        } else {
            result.torque.setZero();
        }
        return result;
    }

    const SyncFeedbackConfig & config() const { return config_; }

private:
    SyncFeedbackConfig config_;
};

}  // namespace haption_force_manager

#endif  // HAPTION_FORCE_MANAGER_COMPONENTS_SYNC_FEEDBACK_COMPONENT_HPP_
