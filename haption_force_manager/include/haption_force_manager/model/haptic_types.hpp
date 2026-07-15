#ifndef HAPTION_FORCE_MANAGER_MODEL_HAPTIC_TYPES_HPP_
#define HAPTION_FORCE_MANAGER_MODEL_HAPTIC_TYPES_HPP_

// haptic_types.hpp
//
// ROS-independent data model shared by the force components
// (SyncFeedbackComponent, GuidanceFeedbackComponent). Decoupling the force
// mathematics from ROS messages lets the components be unit-tested without
// constructing any rclcpp/geometry_msgs objects, and lets the same math be
// reused unchanged across strategies (see CONTEXT.md for the rationale).
//
// INVARIANT: this header must depend on Eigen only. Do not include any
// rclcpp/*_msgs headers here -- that dependency belongs in the strategy
// wrappers (haption_force_manager/strategies/*.hpp), which convert ROS
// messages into these types before calling into the components.

#include <Eigen/Dense>
#include <Eigen/Geometry>

namespace haption_force_manager {

// CartesianState: a single arm's pose + twist, in whatever frame the caller
// is using (the components themselves are frame-agnostic; frame conversion
// to the Haption frame happens exclusively in HapticStrategyBase).
struct CartesianState {
    Eigen::Vector3d position{Eigen::Vector3d::Zero()};
    Eigen::Quaterniond orientation{Eigen::Quaterniond::Identity()};
    Eigen::Vector3d linear_velocity{Eigen::Vector3d::Zero()};
    Eigen::Vector3d angular_velocity{Eigen::Vector3d::Zero()};
};

// Wrench6d: a force + torque pair. Components return this; strategies convert
// it to/from geometry_msgs::msg::Wrench (see the strategy headers).
struct Wrench6d {
    Eigen::Vector3d force{Eigen::Vector3d::Zero()};
    Eigen::Vector3d torque{Eigen::Vector3d::Zero()};

    Wrench6d & operator+=(const Wrench6d & other) {
        force += other.force;
        torque += other.torque;
        return *this;
    }

    friend Wrench6d operator+(Wrench6d lhs, const Wrench6d & rhs) {
        lhs += rhs;
        return lhs;
    }
};

// GuidanceInput: everything GuidanceFeedbackComponent::compute() needs for
// one tick. Deliberately does NOT contain the executed QP reference -- the
// guidance component must not know whether B (upstream reference blending)
// is enabled (see CONTEXT.md, invariant 4).
struct GuidanceInput {
    // ProDMP look-ahead attractor (mu(s)) and its associated guidance twist
    // (mu_dot(s)), as published on /arbitrator/guidance_target/<arm>.
    CartesianState target;
    // The operator's RAW commanded state, i.e. /teleop/target_state/<arm>.
    // Never the (possibly blended) executed QP reference.
    CartesianState operator_state;
    // Per-axis covariance-derived stiffness scale in [0,1], from the CURRENT
    // ACTIVE arm's /arbitrator/<arm>/guidance_stiffness_scale_lin / _ang
    // (namespaced per arm so two simultaneous arbitrator instances -- left
    // and right -- cannot clobber each other's value; see
    // ClutchSharedAutonomyStrategy::ArmData).
    Eigen::Vector3d stiffness_scale_linear{Eigen::Vector3d::Ones()};
    Eigen::Vector3d stiffness_scale_angular{Eigen::Vector3d::Ones()};
    // Optional authority scaling in [0,1], from the current active arm's
    // /arbitrator/<arm>/alpha_lin / _ang. Off by default (see
    // GuidanceFeedbackConfig::use_authority_scaling); when the config
    // disables it, these values are simply ignored.
    double authority_linear{1.0};
    double authority_angular{1.0};
};

}  // namespace haption_force_manager

#endif  // HAPTION_FORCE_MANAGER_MODEL_HAPTIC_TYPES_HPP_
