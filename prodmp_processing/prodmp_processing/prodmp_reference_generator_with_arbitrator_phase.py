#!/usr/bin/env python3
"""RViz phase-marker extension for the existing ProDMP reference generator.

The executable name remains ``prodmp_reference_generator``.  This module reuses
``ProDMPReferenceGenerator`` for rollout, target publication and the existing RViz
look, and only overrides the RViz marker construction so the displayed learned
trajectory is the startup-generalized rollout while the current arbitrator phase
is shown with a cube-based gripper marker at the arbitrator guidance pose.
"""

from __future__ import annotations

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from std_msgs.msg import Float64
from triago_qp_msgs.msg import QpTarget
from visualization_msgs.msg import Marker, MarkerArray

from prodmp_processing.prodmp_reference_generator import ProDMPReferenceGenerator
from prodmp_processing.prodmp_extractor import rotvec_to_quaternion


class ProDMPReferenceGeneratorWithArbitratorPhase(ProDMPReferenceGenerator):
    """Existing reference generator plus arbitrator-phase RViz gripper marker."""

    DEFAULT_GRIPPER_PARTS = [
        -0.05, 0.0, 0.0, 0.04, 0.09, 0.04,
        -0.003, 0.04, 0.0, 0.06, 0.01, 0.02,
        -0.003, -0.04, 0.0, 0.06, 0.01, 0.02,
    ]

    def __init__(self):
        self._arbitrator_j_star = None
        self._arbitrator_guidance_target = None
        self._rviz_pos_plan = None
        self._rviz_quat_plan = None

        # Super() builds the normal reference generator: it loads the model,
        # captures EE state later, and publishes the standard ProDMP targets.
        super().__init__()

        # Extra RViz-only parameters. They are intentionally local to the
        # reference generator, because this is the node that already owns the
        # startup-generalized rollout shown in RViz.
        self.declare_parameter('rviz_show_orientation_arrows', False)
        self.declare_parameter('rviz_show_arbitrator_phase_gripper', True)
        self.declare_parameter('arbitrator_phase_topic', '/arbitrator/j_star')
        self.declare_parameter('arbitrator_guidance_target_topic',
                               f'/arbitrator/guidance_target/{self.arm}')
        self.declare_parameter('rviz_phase_gripper_color_rgba', [0.0, 0.75, 1.0, 0.85])
        self.declare_parameter('rviz_gripper_parts', self.DEFAULT_GRIPPER_PARTS)

        self.rviz_show_orientation_arrows = bool(
            self.get_parameter('rviz_show_orientation_arrows').value)
        self.rviz_show_arbitrator_phase_gripper = bool(
            self.get_parameter('rviz_show_arbitrator_phase_gripper').value)
        self.arbitrator_phase_topic = str(
            self.get_parameter('arbitrator_phase_topic').value)
        self.arbitrator_guidance_target_topic = str(
            self.get_parameter('arbitrator_guidance_target_topic').value)
        self.rviz_phase_gripper_color_rgba = self._as_rgba(
            self.get_parameter('rviz_phase_gripper_color_rgba').value,
            [0.0, 0.75, 1.0, 0.85])
        self.rviz_gripper_parts = self._parse_gripper_parts(
            self.get_parameter('rviz_gripper_parts').value)

        if self.rviz_show_arbitrator_phase_gripper:
            self.sub_arbitrator_guidance = self.create_subscription(
                QpTarget, self.arbitrator_guidance_target_topic,
                self._arbitrator_guidance_callback, 10)
            # Keep j_star as a fallback and for consistency with the arbitrator's
            # phase diagnostics.  The marker pose itself prefers the guidance
            # target, because that is the exact expected gripper pose published
            # by arbitrator_node.py for the current phase.
            self.sub_arbitrator_j_star = self.create_subscription(
                Float64, self.arbitrator_phase_topic,
                self._arbitrator_phase_callback, 10)
            self.get_logger().info(
                "RViz expected gripper enabled; listening to "
                f"{self.arbitrator_guidance_target_topic} "
                f"and {self.arbitrator_phase_topic}")

    @staticmethod
    def _as_rgba(value, fallback):
        try:
            rgba = [float(v) for v in value]
            if len(rgba) == 4:
                return rgba
        except Exception:
            pass
        return fallback

    def _parse_gripper_parts(self, value):
        try:
            parts = np.asarray(value, dtype=float).reshape(-1, 6)
            if parts.shape[0] > 0:
                return parts
        except Exception:
            pass
        self.get_logger().warn('Invalid rviz_gripper_parts; using default gripper marker shape.')
        return np.asarray(self.DEFAULT_GRIPPER_PARTS, dtype=float).reshape(-1, 6)

    def _arbitrator_phase_callback(self, msg: Float64):
        self._arbitrator_j_star = float(msg.data)

    def _arbitrator_guidance_callback(self, msg: QpTarget):
        self._arbitrator_guidance_target = msg

    def _build_static_markers(self):
        """Build the reference-generator RViz view from the generalized rollout.

        This mirrors ``prodmp_reference_generator.py`` but stores the generalized
        plan so the arbitrator phase marker can fall back to that plan if the
        guidance target has not arrived yet.  It does not use the nominal training
        rollout. Orientation arrows are disabled by default per the RViz
        requirement.
        """
        self._static_markers = []
        r, g, b = self._rgb
        n_steps = int((self.tau + self.settle_time) / self.dt_val) + 1

        # Same generalized mean trajectory as the current reference generator:
        # anchored at the measured startup pose and spatially scaled/rotated.
        _, pos_plan, _ = self.core.rollout(
            self.mu_w, self.tau, self.start_pos, self.current_goal,
            y0_d=self.y0_nom, g_d=self.g_nom, n_steps=n_steps)
        self._rviz_pos_plan = pos_plan
        self._rviz_quat_plan = self._rollout_orientation_plan(len(pos_plan))

        # Same look as the reference_generator path.
        line = self._marker(0, Marker.LINE_STRIP, (0.006, 0.0, 0.0), (r, g, b, 0.9))
        step = max(1, len(pos_plan) // 200)
        line.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
                       for p in pos_plan[::step]]
        self._static_markers.append(line)

        start = self._marker(1, Marker.SPHERE, 0.04, (1.0, 1.0, 1.0, 0.9))
        start.pose.position = Point(
            x=float(self.start_pos[0]),
            y=float(self.start_pos[1]),
            z=float(self.start_pos[2]))
        goal = self._marker(2, Marker.SPHERE, 0.06, (0.1, 0.9, 0.2, 0.95))
        goal.pose.position = Point(
            x=float(self.current_goal[0]),
            y=float(self.current_goal[1]),
            z=float(self.current_goal[2]))
        self._static_markers += [start, goal]

        if self.rviz_show_orientation_arrows and self.has_orientation:
            n_arrows = min(15, max(5, len(pos_plan) // 20))
            arrow_idxs = np.linspace(0, len(pos_plan) - 1, n_arrows).astype(int)
            for j, idx in enumerate(arrow_idxs):
                q = self._rviz_quat_plan[idx]
                arrow = self._marker(100 + j, Marker.ARROW, (0.008, 0.016, 0.0),
                                     (0.9, 0.2, 0.2, 0.9))
                arrow.pose.position = Point(
                    x=float(pos_plan[idx][0]),
                    y=float(pos_plan[idx][1]),
                    z=float(pos_plan[idx][2]))
                arrow.pose.orientation.x = float(q[0])
                arrow.pose.orientation.y = float(q[1])
                arrow.pose.orientation.z = float(q[2])
                arrow.pose.orientation.w = float(q[3])
                arrow.scale.x = 0.08
                self._static_markers.append(arrow)

        # Same uncertainty tube look as reference_generator.
        if self.sigma_w is not None:
            try:
                _, _, sigma_t = self.core.trajectory_distribution(
                    self.mu_w, self.sigma_w, self.y0_nom, self.g_nom,
                    self.tau, n_steps=n_steps)
                rms = np.sqrt(np.clip(np.einsum('nii->n', sigma_t) / 3.0, 0.0, None))
                radius = self.rviz_sigma_scale * self.gamma * rms
                k = max(2, int(self.rviz_tube_samples))
                idxs = np.linspace(0, len(pos_plan) - 1, k).astype(int)
                for j, i in enumerate(idxs):
                    d = float(max(2.0 * radius[i], 0.01))
                    sph = self._marker(10 + j, Marker.SPHERE, d, (r, g, b, 0.15))
                    sph.pose.position = Point(
                        x=float(pos_plan[i][0]),
                        y=float(pos_plan[i][1]),
                        z=float(pos_plan[i][2]))
                    self._static_markers.append(sph)
            except Exception as exc:  # pragma: no cover
                self.get_logger().warn(f"Could not build uncertainty tube: {exc}")

    def _rollout_orientation_plan(self, n_steps: int) -> np.ndarray:
        if not self.has_orientation:
            q = self.start_quat.copy()
            q = q / max(float(np.linalg.norm(q)), 1e-12)
            return np.tile(q[None, :], (n_steps, 1))

        rv = np.zeros(3)
        rv_dot = np.zeros(3)
        K_g = self.alpha_z * self.beta_z
        D_g = self.alpha_z
        quats = np.zeros((n_steps, 4))
        for k in range(n_steps):
            quats[k] = rotvec_to_quaternion(rv, self.q0_nom)
            t_k = k * self.dt_val
            s_k = float(np.exp(-(self.alpha_s / self.tau) * t_k))
            f_o = self.core.basis(np.array([s_k]))[0] @ self.mu_w_ori.T
            rv_dd = (K_g * (self.current_g_ori - rv)
                     - D_g * self.tau * rv_dot + f_o) / (self.tau ** 2)
            rv_dot = rv_dot + rv_dd * self.dt_val
            rv = rv + rv_dot * self.dt_val
        return quats

    def publish_reference_markers(self):
        """Publish static plan, live target, trail, and expected gripper pose."""
        arr = MarkerArray()
        now = self.get_clock().now().to_msg()
        for m in self._static_markers:
            m.header.stamp = now
            arr.markers.append(m)

        # Same live target and travelled-path markers as the base generator.
        r, g, b = self._rgb
        live = self._marker(3, Marker.SPHERE, 0.05, (r, g, b, 1.0))
        live.pose.position = Point(x=float(self.current_pos[0]),
                                   y=float(self.current_pos[1]),
                                   z=float(self.current_pos[2]))
        arr.markers.append(live)

        if len(self._travelled) >= 2:
            trail = self._marker(4, Marker.LINE_STRIP, (0.012, 0.0, 0.0),
                                 (1.0, 0.1, 0.6, 1.0))
            trail.points = list(self._travelled)
            arr.markers.append(trail)

        if self.rviz_show_arbitrator_phase_gripper:
            arr.markers.extend(self._expected_gripper_markers(now))

        self.rviz_pub.publish(arr)

    def _expected_gripper_markers(self, stamp):
        """Draw the expected gripper pose as cube markers with distinct colour.

        The preferred pose source is /arbitrator/guidance_target/<arm>, because
        that message is the arbitrator node's own expected pose at the current
        phase.  If the guidance target has not arrived yet, fall back to j_star on
        the reference generator's startup-generalized plan.
        """
        pose = self._arbitrator_guidance_target.pose if self._arbitrator_guidance_target else None
        if pose is not None:
            position = np.array([
                pose.position.x,
                pose.position.y,
                pose.position.z,
            ], dtype=float)
            orientation = np.array([
                pose.orientation.x,
                pose.orientation.y,
                pose.orientation.z,
                pose.orientation.w,
            ], dtype=float)
            return self._make_gripper_markers(stamp, position, orientation)

        if self._arbitrator_j_star is None:
            return []
        if self._rviz_pos_plan is None or self._rviz_quat_plan is None:
            return []

        idx = int(round(self._arbitrator_j_star))
        idx = max(0, min(len(self._rviz_pos_plan) - 1, idx))
        return self._make_gripper_markers(
            stamp, self._rviz_pos_plan[idx], self._rviz_quat_plan[idx])

    def _make_gripper_markers(self, stamp, position: np.ndarray, orientation: np.ndarray):
        orientation = np.asarray(orientation, dtype=float)
        orientation = orientation / max(float(np.linalg.norm(orientation)), 1e-12)
        position = np.asarray(position, dtype=float)

        q_vec = orientation[:3]
        q_w = orientation[3]
        markers = []
        for part_id, part in enumerate(self.rviz_gripper_parts):
            offset, size = part[:3], part[3:]
            rotated = offset + 2.0 * q_w * np.cross(q_vec, offset) + 2.0 * np.cross(
                q_vec, np.cross(q_vec, offset))

            marker = self._marker(
                200 + part_id, Marker.CUBE, size, self.rviz_phase_gripper_color_rgba)
            marker.header.stamp = stamp
            marker.ns = f"prodmp_{self.arm}_expected_gripper_at_phase"
            marker.pose.position.x = float(position[0] + rotated[0])
            marker.pose.position.y = float(position[1] + rotated[1])
            marker.pose.position.z = float(position[2] + rotated[2])
            marker.pose.orientation.x = float(orientation[0])
            marker.pose.orientation.y = float(orientation[1])
            marker.pose.orientation.z = float(orientation[2])
            marker.pose.orientation.w = float(orientation[3])
            markers.append(marker)
        return markers


def main(args=None):
    rclpy.init(args=args)
    node = ProDMPReferenceGeneratorWithArbitratorPhase()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
