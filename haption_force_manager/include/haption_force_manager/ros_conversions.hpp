#ifndef HAPTION_FORCE_MANAGER_ROS_CONVERSIONS_HPP_
#define HAPTION_FORCE_MANAGER_ROS_CONVERSIONS_HPP_

// ros_conversions.hpp
//
// Small, free-function conversions between ROS messages and the
// ROS-independent haptic_types.hpp model. These exist ONLY to remove the
// repetitive pose/twist/wrench parsing that was duplicated, byte-for-byte
// identically, across PoseErrorStrategy, TrajectoryGuidanceStrategy, and
// BlendedGuidanceStrategy (each had its own private `pose_from_target`,
// `pose_from_state`, and `wrench` helpers). This header does NOT introduce a
// new abstraction layer beyond that -- every conversion here is a direct,
// field-for-field copy of what those strategies already did, so refactoring
// them to use this header is behavior-preserving by construction.
//
// This header DOES include ROS message headers (unlike model/haptic_types.hpp
// and components/*.hpp, which must stay ROS-free). It is meant to be included
// only from strategy headers.
//
// SANDBOX NOTE: there is no ROS 2 toolchain in this session, so this header
// cannot be compiled here (see CONTEXT.md). Every conversion is a literal
// transcription of the pre-existing per-strategy helper it replaces, which
// was itself already exercised in the pre-refactor code; correctness here is
// verified by side-by-side code review against the originals, not by a
// standalone test (there is nothing ROS-independent to mirror -- the value of
// this header IS the ROS message field access).

#include "haption_force_manager/model/haptic_types.hpp"
#include <Eigen/Geometry>
#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <geometry_msgs/msg/wrench.hpp>
#include <triago_qp_msgs/msg/qp_target.hpp>

namespace haption_force_manager {

// to_ros_wrench / from_ros_wrench: Wrench6d <-> geometry_msgs::msg::Wrench.
inline geometry_msgs::msg::Wrench to_ros_wrench(const Wrench6d & wrench) {
    geometry_msgs::msg::Wrench result;
    result.force.x = wrench.force.x();
    result.force.y = wrench.force.y();
    result.force.z = wrench.force.z();
    result.torque.x = wrench.torque.x();
    result.torque.y = wrench.torque.y();
    result.torque.z = wrench.torque.z();
    return result;
}

inline Wrench6d from_ros_wrench(const geometry_msgs::msg::Wrench & message) {
    Wrench6d result;
    result.force = {message.force.x, message.force.y, message.force.z};
    result.torque = {message.torque.x, message.torque.y, message.torque.z};
    return result;
}

// from_qp_target: triago_qp_msgs::msg::QpTarget -> CartesianState. Matches
// the pose_from_target() helper duplicated in pose_error_strategy.hpp,
// trajectory_guidance_strategy.hpp, and blended_guidance_strategy.hpp
// (pose + twist -> position/orientation/linear_velocity/angular_velocity).
inline CartesianState from_qp_target(const triago_qp_msgs::msg::QpTarget & message) {
    CartesianState result;
    result.position = {
        message.pose.position.x, message.pose.position.y, message.pose.position.z};
    result.orientation = Eigen::Quaterniond(
        message.pose.orientation.w, message.pose.orientation.x,
        message.pose.orientation.y, message.pose.orientation.z);
    result.linear_velocity = {
        message.twist.linear.x, message.twist.linear.y, message.twist.linear.z};
    result.angular_velocity = {
        message.twist.angular.x, message.twist.angular.y, message.twist.angular.z};
    return result;
}

// from_qp_pose_twist: geometry_msgs Pose + Twist -> CartesianState. Matches
// the pose_from_state()/pose_from_message() helpers used to read
// triago_qp_msgs::msg::QpState's per-arm ee_pose_*/ee_twist_* fields (e.g.
// from_qp_pose_twist(state.ee_pose_left, state.ee_twist_left)). QpState has
// no single per-arm submessage, so callers pass the two fields directly
// rather than the whole QpState -- this mirrors exactly how
// TrajectoryGuidanceStrategy::pose_from_state() and
// PoseErrorStrategy::pose_from_message() already read these fields.
inline CartesianState from_qp_pose_twist(
    const geometry_msgs::msg::Pose & pose, const geometry_msgs::msg::Twist & twist) {
    CartesianState result;
    result.position = {pose.position.x, pose.position.y, pose.position.z};
    result.orientation = Eigen::Quaterniond(
        pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z);
    result.linear_velocity = {twist.linear.x, twist.linear.y, twist.linear.z};
    result.angular_velocity = {twist.angular.x, twist.angular.y, twist.angular.z};
    return result;
}

// from_qp_pose: geometry_msgs Pose only (no twist available) -> CartesianState
// with zero velocities. Matches PoseErrorStrategy's original
// pose_from_message(), which only ever read a Pose (QpState carries Pose only
// for the fields PoseErrorStrategy used, no Twist parsing there).
inline CartesianState from_qp_pose(const geometry_msgs::msg::Pose & pose) {
    CartesianState result;
    result.position = {pose.position.x, pose.position.y, pose.position.z};
    result.orientation = Eigen::Quaterniond(
        pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z);
    return result;
}

}  // namespace haption_force_manager

#endif  // HAPTION_FORCE_MANAGER_ROS_CONVERSIONS_HPP_
