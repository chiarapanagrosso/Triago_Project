#ifndef HAPTION_FORCE_MANAGER_COMPONENTS_GUIDANCE_VEC_FIELD_FEEDBACK_HPP_
#define HAPTION_FORCE_MANAGER_COMPONENTS_GUIDANCE_VEC_FIELD_FEEDBACK_HPP_

// guidance_vec_field_feedback.hpp
//
// GuidanceVecFieldFeedback is the "vector_field" W_guide strategy: it lets the
// operator FEEL a tube around the learned path. The width of the tube is the
// learned trajectory covariance. The force always points back toward the path,
// has no component along it (the operator owns speed and progress), and its
// MAGNITUDE is a bounded, smooth function of the distance measured in tube
// widths -- not a spring: it is not proportional to metres, it saturates, and
// it depends on no velocity.
//
//   e      = mu - x_op                       (toward the path sample)
//   d      = e - t (t . e)                   (normal displacement)
//   Sigma_perp = P Sigma P, P = I - t t^T
//   m      = sqrt(d^T Sigma_perp^-1 d)       (distance in local sigmas)
//   u      = min(m / m0, |d| / w_min)        (distance in tube half-widths;
//                                             w_min = haptic minimum width)
//   F      = F_max * u^n / (1 + u^n)         (0 at the centre with zero slope,
//                                             F_max / 2 at the edge, -> F_max)
//   W      = LPF( F * d_hat )
// The tube is wide where the demonstrations varied (gentle gradient) and
// narrow where they agreed. w_min stops very narrow tubes (start/goal, where
// sigma is tiny) from becoming a stiff, unstable wall: the steepest slope of
// the profile is ~0.65 * F_max / width. A zero tangent (direction unknown)
// gives zero field.
//
// The same law is applied to translation (R^3) and, with the orientation
// geometry, to rotation (SO(3)).
//
// The arbitrator only supplies the local geometry of the path at the phase
// j* of the QP reference (GuidanceGeometry: point, tangent, covariance);
// the law itself lives HERE, evaluated at the force-loop rate against the
// operator's own pose.
//
// INVARIANT: like GuidanceImpedanceFeedback, this component must NOT read the
// executed QP reference and must NOT know whether B is enabled --
// GuidanceVecFieldInput carries only the RAW operator pose and the path
// geometry. It stays in the ROBOT frame: no manual Haption axis mapping here,
// HapticStrategyBase performs that rotation once for the composed wrench.
//
// INVARIANT: Eigen only, no ROS headers. No trajectory tables here: only the
// one path sample published by the arbitrator.
//
// INVARIANT: no velocity enters the law. (A velocity-gated "leaving cue" was
// removed 2026-10-02: it destabilised the control loop.)

#include "haption_force_manager/components/first_order_filter.hpp"
#include "haption_force_manager/model/haptic_types.hpp"
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>

namespace haption_force_manager {

struct GuidanceVecFieldInput {
    CartesianState operator_state;   // RAW operator target, robot frame (pose only)
    GuidanceGeometry geometry;       // path sample, robot frame
};

// Per-channel (linear: N, m | angular: Nm, rad) tube strengths.
struct TubeChannelConfig {
    double max_magnitude{0.0};   // N | Nm the profile saturates at. 0 = channel off
    double min_width{0.013};     // m | rad: smallest tube half-width the profile uses
};

struct GuidanceVecFieldConfig {
    TubeChannelConfig linear{2.0, 0.013};
    TubeChannelConfig angular{0.0, 0.05};
    double tube_m0{1.5};           // tube half-width, in sigmas
    double profile_exponent{2.0};  // n: sharpness of the profile (n=2: F_max/2 at the edge)
    double lpf_alpha{0.09};        // filter on the final force/torque
};

class GuidanceVecFieldFeedback {
public:
    explicit GuidanceVecFieldFeedback(
        const GuidanceVecFieldConfig & config = GuidanceVecFieldConfig{})
    : config_(config), linear_filter_(config.lpf_alpha), angular_filter_(config.lpf_alpha) {}

    Wrench6d compute(const GuidanceVecFieldInput & input) {
        const GuidanceGeometry & g = input.geometry;
        const CartesianState & op = input.operator_state;

        Eigen::Vector3d force = Eigen::Vector3d::Zero();
        if (config_.linear.max_magnitude > 0.0) {
            force = tube_force(
                g.tangent, g.position - op.position, g.covariance_linear, config_.linear);
        }

        Eigen::Vector3d torque = Eigen::Vector3d::Zero();
        if (g.has_orientation && config_.angular.max_magnitude > 0.0) {
            // Isotropic, trace-normalised: the orientation covariance is in
            // rotation-vector coordinates relative to q0, not guaranteed to
            // share the frame of the error.
            const double sigma_sq = g.covariance_angular.trace() / 3.0;
            torque = tube_force(
                g.tangent_angular, spatial_orientation_error(op.orientation, g.orientation),
                sigma_sq * Eigen::Matrix3d::Identity(), config_.angular);
        }

        Wrench6d result;
        result.force = linear_filter_.update(force);
        result.torque = angular_filter_.update(torque);
        return result;
    }

    // reset(): clears the filter states, called by the composite strategy
    // whenever guidance becomes stale/disabled so it never resumes from an
    // old force.
    void reset() {
        linear_filter_.reset();
        angular_filter_.reset();
    }

    const GuidanceVecFieldConfig & config() const { return config_; }

private:
    // Shortest rotation taking `query` to `nearest`, as a rotation vector in
    // the fixed frame (spatial convention, matching the operator twist).
    static Eigen::Vector3d spatial_orientation_error(
        const Eigen::Quaterniond & query, const Eigen::Quaterniond & nearest) {
        const Eigen::AngleAxisd rotation(nearest.normalized() * query.normalized().conjugate());
        return rotation.angle() * rotation.axis();
    }

    // The tube profile for one channel (see the file header). `error` is the
    // raw displacement toward the path sample, `covariance` the learned one.
    Eigen::Vector3d tube_force(
        const Eigen::Vector3d & tangent_in, const Eigen::Vector3d & error,
        const Eigen::Matrix3d & covariance, const TubeChannelConfig & channel) const {
        if (tangent_in.norm() < 0.5 || !covariance.allFinite()) {
            return Eigen::Vector3d::Zero();
        }
        const Eigen::Vector3d tangent = tangent_in.normalized();
        const Eigen::Vector3d displacement = error - tangent * tangent.dot(error);
        const double distance = displacement.norm();
        if (distance < 1e-12) {
            return Eigen::Vector3d::Zero();
        }

        const Eigen::Matrix3d projector =
            Eigen::Matrix3d::Identity() - tangent * tangent.transpose();
        const Eigen::Matrix3d symmetric = 0.5 * (covariance + covariance.transpose());
        const Eigen::Matrix3d sigma_perp = projector * symmetric * projector;
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(sigma_perp);
        const Eigen::Vector3d coords = solver.eigenvectors().transpose() * displacement;
        double m_sq = 0.0;
        for (int i = 0; i < 3; ++i) {
            // Tiny floor only against division by zero: the tube's minimum
            // width is handled by min_width below.
            m_sq += coords[i] * coords[i] / std::max(solver.eigenvalues()[i], 1e-12);
        }

        const double u = std::min(
            std::sqrt(m_sq) / std::max(config_.tube_m0, 1e-9),
            distance / std::max(channel.min_width, 1e-9));
        const double un = std::pow(u, config_.profile_exponent);
        return channel.max_magnitude * (un / (1.0 + un)) * (displacement / distance);
    }

    GuidanceVecFieldConfig config_;
    FirstOrderVectorFilter linear_filter_;
    FirstOrderVectorFilter angular_filter_;
};

}  // namespace haption_force_manager

#endif  // HAPTION_FORCE_MANAGER_COMPONENTS_GUIDANCE_VEC_FIELD_FEEDBACK_HPP_
