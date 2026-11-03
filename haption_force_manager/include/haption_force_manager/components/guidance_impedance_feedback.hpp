#ifndef HAPTION_FORCE_MANAGER_COMPONENTS_GUIDANCE_IMPEDANCE_FEEDBACK_HPP_
#define HAPTION_FORCE_MANAGER_COMPONENTS_GUIDANCE_IMPEDANCE_FEEDBACK_HPP_

// guidance_impedance_feedback.hpp
//
// Canonical implementation of W_guide: the single explicit ProDMP guidance
// force law shared by BOTH the CFx and CFBx experimental conditions (see
// CONTEXT.md, "Core experimental invariant": W_guide^CFx == W_guide^CFBx for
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
#include "haption_force_manager/utils/vector_limit.hpp"
#include <Eigen/Geometry>
#include <algorithm>

namespace haption_force_manager {

// 2026-10-02: simplified to a pure spring toward the guidance target. The
// damping term (and the target velocity it needed), the position/orientation
// error saturation, the authority scaling and the velocity filter are gone;
// only the final force/torque norm is limited. See CONTEXT.md.
struct GuidanceFeedbackConfig {
    double linear_stiffness{30.0};    // N/m
    double angular_stiffness{0.3};    // Nm/rad
    double max_force{4.0};            // N, norm limit on the guidance force
    double max_torque{0.15};          // Nm, norm limit on the guidance torque
    double lpf_alpha{0.15};           // first-order filter on the final force/torque
    bool use_covariance_scaling{true};
    // Lower bound of the covariance scale, in [0,1]: the applied scale is
    //   s_applied = floor + (1 - floor) * s
    // so a very uncertain region (s ~ 0) keeps `floor` of the stiffness
    // instead of losing the guidance entirely. 0 = the raw scale.
    double covariance_scale_floor{0.0};
};

class GuidanceImpedanceFeedback {
public:
    explicit GuidanceImpedanceFeedback(
        const GuidanceFeedbackConfig & config = GuidanceFeedbackConfig{})
    : config_(config), linear_filter_(config.lpf_alpha), angular_filter_(config.lpf_alpha) {}

    // compute(): attractive spring from the operator's raw commanded pose
    // toward the ProDMP guidance target pose.
    //
    // force  = LPF( norm_limit( s_lin .* K_lin * (x_target - x_operator), max_force ) )
    // torque = LPF( norm_limit( s_ang .* K_ang * axis*angle(q_target * q_operator^-1),
    //                           max_torque ) )
    //
    // s_lin/s_ang are the per-axis covariance scales, floored by
    // covariance_scale_floor (only if use_covariance_scaling). The quaternion error is the shortest rotation
    // (q_operator is sign-flipped if q_target . q_operator < 0), so the angle
    // is in [0, pi].
    Wrench6d compute(const GuidanceInput & input) {
        Eigen::Vector3d force = config_.linear_stiffness *
            (input.target.position - input.operator_state.position);
        if (config_.use_covariance_scaling) {
            force = force.cwiseProduct(applied_scale(input.stiffness_scale_linear));
        }

        Eigen::Quaterniond target_orientation = input.target.orientation;
        Eigen::Quaterniond operator_orientation = input.operator_state.orientation;
        if (target_orientation.dot(operator_orientation) < 0.0) {
            operator_orientation.coeffs() *= -1.0;
        }
        const Eigen::AngleAxisd rotation_error(
            target_orientation * operator_orientation.conjugate());
        Eigen::Vector3d torque =
            config_.angular_stiffness * rotation_error.angle() * rotation_error.axis();
        if (config_.use_covariance_scaling) {
            torque = torque.cwiseProduct(applied_scale(input.stiffness_scale_angular));
        }

        Wrench6d result;
        result.force = linear_filter_.update(limit_vector(force, config_.max_force));
        result.torque = angular_filter_.update(limit_vector(torque, config_.max_torque));
        return result;
    }

    // reset(): clears both filter states to exactly zero. Called by the
    // composite strategy whenever guidance input becomes stale/disabled, so
    // the next time guidance re-engages it does not resume from a stale value.
    void reset() {
        linear_filter_.reset();
        angular_filter_.reset();
    }

    const GuidanceFeedbackConfig & config() const { return config_; }

private:
    Eigen::Vector3d applied_scale(const Eigen::Vector3d & scale) const {
        const double floor = std::clamp(config_.covariance_scale_floor, 0.0, 1.0);
        return Eigen::Vector3d::Constant(floor) + (1.0 - floor) * scale;
    }

    GuidanceFeedbackConfig config_;
    FirstOrderVectorFilter linear_filter_;
    FirstOrderVectorFilter angular_filter_;
};

}  // namespace haption_force_manager

#endif  // HAPTION_FORCE_MANAGER_COMPONENTS_GUIDANCE_IMPEDANCE_FEEDBACK_HPP_
