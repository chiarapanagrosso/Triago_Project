#ifndef HAPTION_FORCE_MANAGER_ROS_CONVERSIONS_HPP_
#define HAPTION_FORCE_MANAGER_ROS_CONVERSIONS_HPP_

// ros_conversions.hpp
//
// Small, free-function conversions between ROS messages and the
// ROS-independent haptic_types.hpp model. These exist to remove the
// repetitive pose/twist/wrench parsing that would otherwise be duplicated
// across strategy headers. Every conversion here is a direct, field-for-field
// copy.
//
// This header DOES include ROS message headers (unlike model/haptic_types.hpp
// and components/*.hpp, which must stay ROS-free). It is meant to be included
// only from strategy headers.
//
// SANDBOX NOTE: there is no ROS 2 toolchain in this session, so this header
// cannot be compiled here (see CONTEXT.md).

#include "haption_force_manager/model/haptic_types.hpp"
#include <Eigen/Geometry>
#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <geometry_msgs/msg/wrench.hpp>
#include <triago_qp_msgs/msg/guidance_geometry.hpp>
#include <triago_qp_msgs/msg/qp_target.hpp>

namespace haption_force_manager {

// to_ros_wrench: Wrench6d -> geometry_msgs::msg::Wrench.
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

// from_qp_target: triago_qp_msgs::msg::QpTarget -> CartesianState. Extracts
// pose + twist -> position/orientation/linear_velocity/angular_velocity.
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

// from_qp_pose_twist: geometry_msgs Pose + Twist -> CartesianState. Used to
// read triago_qp_msgs::msg::QpState's per-arm ee_pose_*/ee_twist_* fields
// (e.g. from_qp_pose_twist(state.ee_pose_left, state.ee_twist_left)).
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

// from_guidance_geometry: GuidanceGeometry.msg -> GuidanceGeometry.
inline GuidanceGeometry from_guidance_geometry(
    const triago_qp_msgs::msg::GuidanceGeometry & message) {
    GuidanceGeometry result;
    result.position = {
        message.point.position.x, message.point.position.y, message.point.position.z};
    result.orientation = Eigen::Quaterniond(
        message.point.orientation.w, message.point.orientation.x,
        message.point.orientation.y, message.point.orientation.z);
    result.tangent = {message.tangent.x, message.tangent.y, message.tangent.z};
    result.tangent_angular = {
        message.tangent_ang.x, message.tangent_ang.y, message.tangent_ang.z};
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            result.covariance_linear(row, col) = message.cov_lin[3 * row + col];
            result.covariance_angular(row, col) = message.cov_ang[3 * row + col];
        }
    }
    result.has_orientation = message.has_orientation;
    return result;
}

}  // namespace haption_force_manager

#endif  // HAPTION_FORCE_MANAGER_ROS_CONVERSIONS_HPP_
