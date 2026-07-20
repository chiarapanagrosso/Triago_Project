"""Shared-autonomy arbitrator with translational and angular tunnel guidance.

The base arbitrator already owns phase tracking, trajectory tables, confidence,
the shared terminal target lock, and ROS publication. This subclass changes only
policy-field generation: the translational and SO(3) tunnels keep their own raw-
operator phase away from the goal, but consume the base arbitrator's terminal
lock so both haptic renderers use one terminal-state decision.
"""
from __future__ import annotations

import numpy as np
import rclpy
from scipy.spatial.transform import Rotation

from prodmp_processing.prodmp_extractor import (
    _quat_conjugate,
    _quat_multiply,
    rotvec_to_quaternion,
)
from shared_autonomy_arbitrator.arbitrator_node import (
    SharedAutonomyArbitrator as BaseSharedAutonomyArbitrator,
)
from shared_autonomy_arbitrator.policy_field import (
    compute_tunnel_field,
    normal_error,
    orientation_normal_error,
    trajectory_angular_tangent_and_speed,
    trajectory_tangent_and_speed,
)


class SharedAutonomyArbitrator(BaseSharedAutonomyArbitrator):
    """Base arbitrator extended with a purely dissipative angular tunnel."""

    def _declare_and_read_parameters(self):
        super()._declare_and_read_parameters()

        # Angular equivalents of the linear wall gains. The generic tunnel
        # law outputs a torque-shaped vector; the Haption renderer still owns
        # the final smooth norm limit (max_torque_nm).
        self.declare_parameter(
            'policy_field.angular_lateral_damping_gain', 0.4)
        self.declare_parameter(
            'policy_field.angular_backward_damping_gain', 0.4)
        self.declare_parameter(
            'policy_field.max_angular_field_magnitude', 0.5)

        gp = self.get_parameter
        self.policy_angular_lateral_damping_gain = max(0.0, float(
            gp('policy_field.angular_lateral_damping_gain')
            .get_parameter_value().double_value))
        self.policy_angular_backward_damping_gain = max(0.0, float(
            gp('policy_field.angular_backward_damping_gain')
            .get_parameter_value().double_value))
        self.policy_max_angular_field_magnitude = max(0.0, float(
            gp('policy_field.max_angular_field_magnitude')
            .get_parameter_value().double_value))

    def _select_policy_geometry_indices(
        self,
        ctx,
        query_position: np.ndarray,
        trajectory: np.ndarray,
    ) -> tuple[int, int, int]:
        """Select stable anchor/tangent/confidence indices for the tunnel.

        Outside the terminal basin the haptic field keeps its independent
        raw-operator projection, preserving the invariant that explicit haptic
        guidance does not depend on whether reference blending is enabled.

        Once the base arbitrator's *shared* terminal target lock engages, the
        policy projection is no longer updated. The corridor anchor becomes
        the exact final rollout sample (the same pose used by impedance
        guidance), while tangent and confidence use the final ACTIVE sample so
        the converged settle tail cannot collapse the local twist to zero.

        On terminal unlock the saved policy phase is discarded before the next
        projection. That makes the first post-retreat projection global,
        rather than resuming from a stale pre-lock neighborhood.
        """
        terminal_locked = bool(
            getattr(ctx, 'terminal_target_locked', False))
        was_terminal_locked = bool(
            getattr(ctx, '_policy_terminal_locked_last_tick', False))

        if was_terminal_locked and not terminal_locked:
            ctx.policy_j_prev = None

        ctx._policy_terminal_locked_last_tick = terminal_locked

        if terminal_locked:
            terminal_anchor = len(trajectory) - 1
            terminal_active = ctx.n_active - 1
            return terminal_anchor, terminal_active, terminal_active

        j_policy = self._find_policy_nearest_point(
            ctx, query_position, trajectory)
        return j_policy, j_policy, j_policy

    def _compute_angular_tunnel(
        self,
        ctx,
        operator_quaternion: np.ndarray,
        operator_angular_velocity: np.ndarray,
        orientation_trajectory: np.ndarray,
        orientation_covariance: np.ndarray,
        q0: np.ndarray,
        anchor_index: int,
        tangent_index: int,
        confidence_index: int,
    ) -> np.ndarray:
        """Angular tunnel using the selected anchor and stable local twist."""
        if (
            not self.policy_angular_enabled
            or not ctx.has_orientation
            or orientation_trajectory is None
            or orientation_covariance is None
            or q0 is None
        ):
            return np.zeros(3)

        angular_tangent, _angular_speed = trajectory_angular_tangent_and_speed(
            orientation_trajectory,
            q0,
            tangent_index,
            self.dt,
            self.policy_tangent_half_window,
            ctx.n_active,
        )
        nearest_quaternion = rotvec_to_quaternion(
            orientation_trajectory[anchor_index], q0)
        normal_angular_displacement = orientation_normal_error(
            operator_quaternion, nearest_quaternion, angular_tangent)

        omega = np.asarray(operator_angular_velocity, dtype=float)
        # Existing placeholder parameter is retained as an optional input-spike
        # guard. A non-positive value disables this pre-limit; the generated
        # torque-shaped field still has its own magnitude cap below.
        if self.policy_max_angular_speed_radps > 1e-12:
            omega_norm = float(np.linalg.norm(omega))
            if omega_norm > self.policy_max_angular_speed_radps:
                omega = omega * (
                    self.policy_max_angular_speed_radps / omega_norm)

        robot_confidence = self._robot_confidence_scalar(
            orientation_covariance[confidence_index],
            ctx.c_r_ang_min,
            ctx.c_r_ang_max,
        )
        return compute_tunnel_field(
            tangent=angular_tangent,
            operator_velocity=omega,
            normal_displacement=normal_angular_displacement,
            lateral_damping_gain=self.policy_angular_lateral_damping_gain,
            backward_damping_gain=self.policy_angular_backward_damping_gain,
            robot_confidence=robot_confidence,
            confidence_floor=self.policy_confidence_floor,
            max_field_magnitude=self.policy_max_angular_field_magnitude,
        )

    def _compute_and_publish_base_frame_policy_field(self, ctx) -> None:
        if ctx.human_target is None:
            return

        operator_position = np.array([
            ctx.human_target.pose.position.x,
            ctx.human_target.pose.position.y,
            ctx.human_target.pose.position.z,
        ])
        operator_linear_velocity = np.array([
            ctx.human_target.twist.linear.x,
            ctx.human_target.twist.linear.y,
            ctx.human_target.twist.linear.z,
        ])
        operator_quaternion = np.array([
            ctx.human_target.pose.orientation.x,
            ctx.human_target.pose.orientation.y,
            ctx.human_target.pose.orientation.z,
            ctx.human_target.pose.orientation.w,
        ])
        operator_angular_velocity = np.array([
            ctx.human_target.twist.angular.x,
            ctx.human_target.twist.angular.y,
            ctx.human_target.twist.angular.z,
        ])

        anchor_index, tangent_index, confidence_index = (
            self._select_policy_geometry_indices(
                ctx, operator_position, ctx.mu_t))
        tangent, _progress_speed = trajectory_tangent_and_speed(
            ctx.mu_t,
            tangent_index,
            self.dt,
            self.policy_tangent_half_window,
            ctx.n_active,
        )
        normal_displacement = normal_error(
            operator_position, ctx.mu_t[anchor_index], tangent)
        linear_confidence = self._robot_confidence_scalar(
            ctx.sigma_t[confidence_index],
            ctx.c_r_lin_min,
            ctx.c_r_lin_max,
        )
        policy_linear = compute_tunnel_field(
            tangent=tangent,
            operator_velocity=operator_linear_velocity,
            normal_displacement=normal_displacement,
            lateral_damping_gain=self.policy_lateral_damping_gain,
            backward_damping_gain=self.policy_backward_damping_gain,
            robot_confidence=linear_confidence,
            confidence_floor=self.policy_confidence_floor,
            max_field_magnitude=self.policy_max_field_magnitude,
        )

        policy_angular = self._compute_angular_tunnel(
            ctx=ctx,
            operator_quaternion=operator_quaternion,
            operator_angular_velocity=operator_angular_velocity,
            orientation_trajectory=ctx.mu_t_ori,
            orientation_covariance=ctx.sigma_t_ori,
            q0=ctx.q0_nom,
            anchor_index=anchor_index,
            tangent_index=tangent_index,
            confidence_index=confidence_index,
        )

        ctx.policy_field_linear_base = policy_linear
        ctx.policy_field_angular_base = policy_angular
        self._publish_policy_field(ctx, policy_linear, policy_angular)

    def _compute_and_publish_object_frame_policy_field(
        self, ctx, R_BO: Rotation, p_BO: np.ndarray
    ) -> None:
        if ctx.human_target is None:
            return

        operator_position_base = np.array([
            ctx.human_target.pose.position.x,
            ctx.human_target.pose.position.y,
            ctx.human_target.pose.position.z,
        ])
        operator_linear_velocity_base = np.array([
            ctx.human_target.twist.linear.x,
            ctx.human_target.twist.linear.y,
            ctx.human_target.twist.linear.z,
        ])
        operator_quaternion_base = np.array([
            ctx.human_target.pose.orientation.x,
            ctx.human_target.pose.orientation.y,
            ctx.human_target.pose.orientation.z,
            ctx.human_target.pose.orientation.w,
        ])
        operator_angular_velocity_base = np.array([
            ctx.human_target.twist.angular.x,
            ctx.human_target.twist.angular.y,
            ctx.human_target.twist.angular.z,
        ])

        if self.policy_include_anchor_feedforward:
            operator_linear_velocity_base = (
                operator_linear_velocity_base - ctx.object_linear_velocity)
            operator_angular_velocity_base = (
                operator_angular_velocity_base - ctx.object_angular_velocity)

        operator_position_object = R_BO.inv().apply(
            operator_position_base - p_BO)
        operator_linear_velocity_object = R_BO.inv().apply(
            operator_linear_velocity_base)
        operator_quaternion_object = _quat_multiply(
            _quat_conjugate(ctx.object_orientation),
            operator_quaternion_base,
        )
        operator_angular_velocity_object = R_BO.inv().apply(
            operator_angular_velocity_base)

        anchor_index, tangent_index, confidence_index = (
            self._select_policy_geometry_indices(
                ctx, operator_position_object, ctx.mu_t_object))
        tangent, _progress_speed = trajectory_tangent_and_speed(
            ctx.mu_t_object,
            tangent_index,
            self.dt,
            self.policy_tangent_half_window,
            ctx.n_active,
        )
        normal_displacement = normal_error(
            operator_position_object,
            ctx.mu_t_object[anchor_index],
            tangent,
        )
        linear_confidence = self._robot_confidence_scalar(
            ctx.sigma_t_object[confidence_index],
            ctx.c_r_lin_min,
            ctx.c_r_lin_max,
        )
        policy_linear_object = compute_tunnel_field(
            tangent=tangent,
            operator_velocity=operator_linear_velocity_object,
            normal_displacement=normal_displacement,
            lateral_damping_gain=self.policy_lateral_damping_gain,
            backward_damping_gain=self.policy_backward_damping_gain,
            robot_confidence=linear_confidence,
            confidence_floor=self.policy_confidence_floor,
            max_field_magnitude=self.policy_max_field_magnitude,
        )
        policy_angular_object = self._compute_angular_tunnel(
            ctx=ctx,
            operator_quaternion=operator_quaternion_object,
            operator_angular_velocity=operator_angular_velocity_object,
            orientation_trajectory=ctx.mu_t_ori_object,
            orientation_covariance=ctx.sigma_t_ori_object,
            q0=ctx.q0_object,
            anchor_index=anchor_index,
            tangent_index=tangent_index,
            confidence_index=confidence_index,
        )

        policy_linear_base = R_BO.apply(policy_linear_object)
        policy_angular_base = R_BO.apply(policy_angular_object)
        ctx.policy_field_linear_base = policy_linear_base
        ctx.policy_field_angular_base = policy_angular_base
        self._publish_policy_field(
            ctx, policy_linear_base, policy_angular_base)


def main(args=None):
    rclpy.init(args=args)
    node = SharedAutonomyArbitrator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
