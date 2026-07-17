#ifndef HAPTION_FORCE_MANAGER_COMPONENTS_GUIDANCE_FEEDBACK_COMPONENT_HPP_
#define HAPTION_FORCE_MANAGER_COMPONENTS_GUIDANCE_FEEDBACK_COMPONENT_HPP_

// guidance_feedback_component.hpp
//
// Canonical implementation of W_guide: the single explicit ProDMP guidance
// force law shared by BOTH the CF and CFB experimental conditions (see
// CONTEXT.md, "Core experimental invariant": W_guide^CF == W_guide^CFB for
// identical operator/guidance inputs). This is the same math currently
// embedded in TrajectoryGuidanceStrategy; TrajectoryGuidanceStrategy is
// refactored (follow-up commit) into a thin wrapper delegating to this
// component.
//
// INVARIANT: this component must NOT read the executed QP reference
// (/qp/target_state/<arm>) and must NOT know whether B (upstream reference
// blending) is enabled -- see CONTEXT.md invariants 2 and 4. Its operator
// anchor is always the RAW teleop target (GuidanceInput::operator_state),
// supplied by the caller.
//
// INVARIANT: Eigen only, no ROS headers. No frame conversion or global
// limiting here -- that remains the exclusive responsibility of
// HapticStrategyBase. Guidance-only limiting (max_force/max_torque below)
// happens BEFORE summation with W_sync, as required by the handoff (Point 4:
// "Guidance-only limiting happens before summing with W_sync").

#include "haption_force_manager/components/first_order_filter.hpp"
#include "haption_force_manager/model/haptic_types.hpp"
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>

namespace haption_force_manager {

struct GuidanceFeedbackConfig {
    double linear_stiffness{30.0};
    double linear_damping{3.0};
    double angular_stiffness{0.3};
    double angular_damping{0.1};
    double max_position_error{0.05};
    double max_orientation_error{0.20};
    double max_force{4.0};
    double max_torque{0.15};
    double lpf_alpha{0.15};
    bool enable_torque{false};
    bool use_covariance_scaling{true};
    bool use_authority_scaling{false};
};

class GuidanceFeedbackComponent {
public:
    explicit GuidanceFeedbackComponent(
        const GuidanceFeedbackConfig & config = GuidanceFeedbackConfig{})
    : config_(config), linear_filter_(config.lpf_alpha), angular_filter_(config.lpf_alpha) {}

    // compute(): attractive spring-damper from the operator's raw commanded
    // state toward the ProDMP guidance target, with position/orientation
    // error saturation, optional per-axis covariance and/or authority
    // scaling, a force/torque cap, and a first-order low-pass filter on the
    // final result.
    //
    // position_error  = guidance_target.position - operator_state.position
    // velocity_error  = guidance_target.linear_velocity - operator_state.linear_velocity
    // raw_force = K_lin * saturate(position_error, max_position_error)
    //             + D_lin * velocity_error
    // [optional] raw_force *= stiffness_scale_linear   (elementwise)
    // [optional] raw_force *= clamp(authority_linear, 0, 1)
    // raw_force = norm_limit(raw_force, max_force)
    // filtered_force = LPF(raw_force)
    Wrench6d compute(const GuidanceInput & input) {
        Eigen::Vector3d position_error =
            input.target.position - input.operator_state.position;
        position_error = saturate_norm(position_error, config_.max_position_error);
        const Eigen::Vector3d velocity_error =
            input.target.linear_velocity - input.operator_state.linear_velocity;

        Eigen::Vector3d raw_force =
            config_.linear_stiffness * position_error + config_.linear_damping * velocity_error;

        if (config_.use_covariance_scaling) {
            raw_force = raw_force.cwiseProduct(input.stiffness_scale_linear);
        }
        if (config_.use_authority_scaling) {
            raw_force *= std::clamp(input.authority_linear, 0.0, 1.0);
        }
        raw_force = norm_limit(raw_force, config_.max_force);

        Wrench6d result;
        result.force = linear_filter_.update(raw_force);

        if (config_.enable_torque) {
            Eigen::Quaterniond target_orientation = input.target.orientation;
            Eigen::Quaterniond operator_orientation = input.operator_state.orientation;
            if (target_orientation.dot(operator_orientation) < 0.0) {
                operator_orientation.coeffs() *= -1.0;
            }
            // Attractive orientation error: toward the guidance target,
            // matching the legacy TrajectoryGuidanceStrategy convention
            // (target * actual.conjugate(), NOT actual * target.conjugate()
            // as in SyncFeedbackComponent -- see that strategy's existing
            // rotation_error(target_quaternion * actual_quaternion.conjugate())).
            Eigen::AngleAxisd rotation_error(
                target_orientation * operator_orientation.conjugate());
            double angle = rotation_error.angle();
            if (angle > M_PI) angle -= 2.0 * M_PI;
            if (config_.max_orientation_error > 0.0) {
                angle = std::clamp(
                    angle, -config_.max_orientation_error, config_.max_orientation_error);
            }
            Eigen::Vector3d raw_torque =
                config_.angular_stiffness * rotation_error.axis() * angle
                + config_.angular_damping *
                    (input.target.angular_velocity - input.operator_state.angular_velocity);
            if (config_.use_covariance_scaling) {
                raw_torque = raw_torque.cwiseProduct(input.stiffness_scale_angular);
            }
            if (config_.use_authority_scaling) {
                raw_torque *= std::clamp(input.authority_angular, 0.0, 1.0);
            }
            raw_torque = norm_limit(raw_torque, config_.max_torque);
            result.torque = angular_filter_.update(raw_torque);
        } else {
            angular_filter_.reset();
            result.torque.setZero();
        }
        return result;
    }

    // reset(): clears both internal LPF states to exactly zero. Called by
    // the composite strategy whenever guidance input becomes stale/disabled,
    // so the NEXT time guidance re-engages it does not resume from a stale
    // filtered value.
    void reset() {
        linear_filter_.reset();
        angular_filter_.reset();
    }

    const GuidanceFeedbackConfig & config() const { return config_; }

private:
    static Eigen::Vector3d saturate_norm(const Eigen::Vector3d & vector, double limit) {
        if (limit <= 0.0) return vector;
        const double magnitude = vector.norm();
        return magnitude > limit ? vector * (limit / magnitude) : vector;
    }

    static Eigen::Vector3d norm_limit(const Eigen::Vector3d & vector, double limit) {
        if (limit <= 0.0) return vector;
        const double magnitude = vector.norm();
        return magnitude > limit ? vector * (limit / magnitude) : vector;
    }

    GuidanceFeedbackConfig config_;
    FirstOrderVectorFilter linear_filter_;
    FirstOrderVectorFilter angular_filter_;
};

}  // namespace haption_force_manager

#endif  // HAPTION_FORCE_MANAGER_COMPONENTS_GUIDANCE_FEEDBACK_COMPONENT_HPP_
