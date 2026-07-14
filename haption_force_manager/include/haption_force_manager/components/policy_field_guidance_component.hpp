#ifndef HAPTION_FORCE_MANAGER_COMPONENTS_POLICY_FIELD_GUIDANCE_COMPONENT_HPP_
#define HAPTION_FORCE_MANAGER_COMPONENTS_POLICY_FIELD_GUIDANCE_COMPONENT_HPP_

// policy_field_guidance_component.hpp
//
// PolicyFieldGuidanceComponent is the "vector_field" alternative rendering
// of the SAME explicit ProDMP guidance signal that GuidanceFeedbackComponent
// ("impedance") renders as a spring-damper. See the completion handoff
// document, Section 6, and CONTEXT.md.
//
// Where GuidanceFeedbackComponent asks "where should the operator be
// relative to the trajectory?" (a position/orientation error spring),
// PolicyFieldGuidanceComponent asks "in which direction and with what
// bounded intensity should the operator be pushed right now?" -- it renders
// the arbitrator's already-computed assistive velocity field
// (assist_lin/assist_ang, published as the twist of
// /arbitrator/guidance_target/<arm>) directly as a bounded feed-forward
// force, via a per-axis tanh saturation. This is the closest analogue in
// this project of the original Robertorocco repository's belief-weighted
// policy velocity pi_blend -- see the handoff's "Conceptual relation to the
// original repository" section. This component does NOT recompute any
// policy: it only renders a field that the arbitrator already produced.
//
// INVARIANT: like GuidanceFeedbackComponent, this component must NOT read
// the executed QP reference and must NOT know whether B is enabled --
// PolicyFieldGuidanceInput carries only the field vectors and optional
// scaling inputs, mirroring GuidanceInput's shape for the same reason (see
// CONTEXT.md invariants 2 and 4). It must also stay in the ROBOT frame: no
// manual Haption axis mapping here -- HapticStrategyBase performs that
// rotation once for the composed wrench (see handoff Section 6.8).
//
// INVARIANT: Eigen only, no ROS headers.

#include "haption_force_manager/components/first_order_filter.hpp"
#include "haption_force_manager/model/haptic_types.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>

namespace haption_force_manager {

// PolicyFieldGuidanceInput: the operator-independent assistive velocity
// field (already computed by the arbitrator), plus the same optional
// covariance/authority scaling inputs GuidanceInput carries. Deliberately a
// separate type from GuidanceInput (rather than reusing it and ignoring
// some fields) so it is impossible to accidentally feed a position/target
// error into this renderer -- the renderer's math has no such concept.
struct PolicyFieldGuidanceInput {
    Eigen::Vector3d linear_field{Eigen::Vector3d::Zero()};   // assist_lin, robot frame
    Eigen::Vector3d angular_field{Eigen::Vector3d::Zero()};  // assist_ang, robot frame
    Eigen::Vector3d stiffness_scale_linear{Eigen::Vector3d::Ones()};
    Eigen::Vector3d stiffness_scale_angular{Eigen::Vector3d::Ones()};
    double authority_linear{1.0};
    double authority_angular{1.0};
};

struct PolicyFieldGuidanceConfig {
    // NOTE: these numeric defaults are the original repository's gains,
    // provided only as a STARTING POINT (see handoff Section 6.3): "Device
    // rate, frame conventions, final router limits, and passivity behavior
    // differ. Begin with lower gains on hardware and tune upward." Do not
    // treat these as validated for this project's hardware loop.
    double linear_field_gain{33.6};
    double angular_field_gain{0.54};
    double max_force{4.2};
    double max_torque{0.10};
    // Original: alpha=0.15 at ~150 Hz. This force manager runs at 250 Hz, so
    // alpha~0.09 is a closer starting point for the same continuous-time
    // smoothing constant (handoff Section 6.7). Still just a parameter.
    double lpf_alpha{0.09};
    bool enable_torque{false};
    // Recommended first implementation: both scalings OFF, so the renderer
    // can be characterized in isolation (handoff Section 6.6). Enable one
    // at a time after the raw field rendering is validated.
    bool use_covariance_scaling{false};
    bool use_authority_scaling{false};
};

class PolicyFieldGuidanceComponent {
public:
    explicit PolicyFieldGuidanceComponent(
        const PolicyFieldGuidanceConfig & config = PolicyFieldGuidanceConfig{})
    : config_(config), linear_filter_(config.lpf_alpha), angular_filter_(config.lpf_alpha) {}

    // compute(): per-axis bounded feed-forward rendering of the assistive
    // velocity field:
    //   raw_force_i  = max_force  * tanh(linear_field_gain  * linear_field_i  / max_force)
    //   raw_torque_i = max_torque * tanh(angular_field_gain * angular_field_i / max_torque)
    // This is intentionally NOT a spring (no position/velocity error, no
    // damping term against handle velocity) -- the direction and intensity
    // come entirely from the policy field; tanh smoothly bounds the
    // magnitude per axis rather than clipping abruptly (handoff Section
    // 6.5). Optional covariance/authority scaling and a first-order LPF are
    // applied afterward, matching GuidanceFeedbackComponent's structure so
    // the two renderers are interchangeable from the composite strategy's
    // point of view.
    Wrench6d compute(const PolicyFieldGuidanceInput & input) {
        Eigen::Vector3d raw_force = tanh_bounded(
            input.linear_field, config_.linear_field_gain, config_.max_force);
        if (config_.use_covariance_scaling) {
            raw_force = raw_force.cwiseProduct(input.stiffness_scale_linear);
        }
        if (config_.use_authority_scaling) {
            raw_force *= std::clamp(input.authority_linear, 0.0, 1.0);
        }

        Wrench6d result;
        result.force = linear_filter_.update(raw_force);

        if (config_.enable_torque) {
            Eigen::Vector3d raw_torque = tanh_bounded(
                input.angular_field, config_.angular_field_gain, config_.max_torque);
            if (config_.use_covariance_scaling) {
                raw_torque = raw_torque.cwiseProduct(input.stiffness_scale_angular);
            }
            if (config_.use_authority_scaling) {
                raw_torque *= std::clamp(input.authority_angular, 0.0, 1.0);
            }
            result.torque = angular_filter_.update(raw_torque);
        } else {
            angular_filter_.reset();
            result.torque.setZero();
        }
        return result;
    }

    // reset(): clears both internal LPF states to exactly zero, mirroring
    // GuidanceFeedbackComponent::reset() -- called by the composite strategy
    // whenever guidance becomes stale/disabled.
    void reset() {
        linear_filter_.reset();
        angular_filter_.reset();
    }

    const PolicyFieldGuidanceConfig & config() const { return config_; }

private:
    // tanh_bounded: per-axis y_i = limit * tanh(gain * x_i / limit). A no-op
    // (returns gain * x, unbounded) if limit <= 0, matching the other
    // components' "limit <= 0 disables the cap" convention.
    static Eigen::Vector3d tanh_bounded(
        const Eigen::Vector3d & field, double gain, double limit) {
        if (limit <= 0.0) {
            return gain * field;
        }
        return Eigen::Vector3d(
            limit * std::tanh(gain * field.x() / limit),
            limit * std::tanh(gain * field.y() / limit),
            limit * std::tanh(gain * field.z() / limit));
    }

    PolicyFieldGuidanceConfig config_;
    FirstOrderVectorFilter linear_filter_;
    FirstOrderVectorFilter angular_filter_;
};

}  // namespace haption_force_manager

#endif  // HAPTION_FORCE_MANAGER_COMPONENTS_POLICY_FIELD_GUIDANCE_COMPONENT_HPP_
