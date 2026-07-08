#!/usr/bin/env python3
"""RViz markers for the shared-autonomy learned path and current phase target.

This node intentionally does not compute its own phase.  It subscribes to the
phase-locked guidance target published by ``arbitrator_node.py`` and renders that
pose as a gripper-shaped marker.  Therefore the current gripper marker always
corresponds to the same phase/index ``j_star`` selected by the arbitrator.
"""

from __future__ import annotations

import os
from typing import Dict, List

import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile
from triago_qp_msgs.msg import QpTarget
from visualization_msgs.msg import Marker, MarkerArray

from prodmp_processing.prodmp_core import ProDMP, ProDMPConfig, required_settle_time


class ArbitratorRvizVisualizer(Node):
    """Publish RViz markers for the learned trajectory and the active phase target."""

    DEFAULT_GRIPPER_PARTS = [
        -0.05, 0.0, 0.0, 0.04, 0.09, 0.04,
        -0.003, 0.04, 0.0, 0.06, 0.01, 0.02,
        -0.003, -0.04, 0.0, 0.06, 0.01, 0.02,
    ]

    def __init__(self):
        super().__init__('arbitrator_rviz_visualizer')

        # Optional manual config load.  The launch file passes the same params_file
        # used by arbitrator_node.py so this node can reuse the model path, arm and
        # ProDMP rollout parameters even though it has a different ROS node name.
        self.declare_parameter('params_file', '')
        params_file = str(self.get_parameter('params_file').value or '')
        defaults = self._load_yaml_defaults(params_file)
        self._declare_and_read_parameters(defaults)

        self.guidance_target = None
        self.path_points = None
        self._load_learned_trajectory()

        latched = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.marker_pub = self.create_publisher(MarkerArray, self.marker_topic, latched)
        self.guidance_sub = self.create_subscription(
            QpTarget, self.guidance_target_topic, self._guidance_callback, 10)
        self.timer = self.create_timer(1.0 / max(self.publish_rate_hz, 1e-6), self._publish_markers)

        self.get_logger().info(
            f"RViz arbitrator visualizer ready for arm '{self.arm}'. "
            f"Subscribing to {self.guidance_target_topic}, publishing markers on {self.marker_topic}.")

    # ------------------------------------------------------------------
    # Parameters and model loading
    # ------------------------------------------------------------------
    def _load_yaml_defaults(self, params_file: str) -> Dict:
        defaults: Dict = {}
        if not params_file:
            try:
                package_share = get_package_share_directory('shared_autonomy_arbitrator')
                params_file = os.path.join(package_share, 'config', 'arbitrator_params.yaml')
            except Exception as exc:  # pragma: no cover - package index unavailable in unit tests
                self.get_logger().warn(f"Could not resolve default arbitrator params file: {exc}")
                return defaults

        params_file = os.path.expanduser(params_file)
        if not os.path.exists(params_file):
            self.get_logger().warn(f"RViz visualizer params_file does not exist: {params_file}")
            return defaults

        try:
            with open(params_file, 'r', encoding='utf-8') as stream:
                yaml_content = yaml.safe_load(stream) or {}
        except Exception as exc:
            self.get_logger().warn(f"Could not read RViz visualizer params_file '{params_file}': {exc}")
            return defaults

        # Reuse the arbitrator section first, then allow an optional visualizer-
        # specific section to override colours/topics without duplicating all model
        # parameters.
        for section in ('shared_autonomy_arbitrator', 'arbitrator_rviz_visualizer'):
            params = yaml_content.get(section, {}).get('ros__parameters', {})
            if isinstance(params, dict):
                defaults.update(params)
        return defaults

    def _declare_and_read_parameters(self, defaults: Dict):
        self.declare_parameter('data_dir', defaults.get('data_dir', '/tmp/prodmp_data'))
        self.declare_parameter('output_filename', defaults.get('output_filename', 'prodmp_extracted_data'))
        self.declare_parameter('alpha_z', float(defaults.get('alpha_z', 30.0)))
        self.declare_parameter('alpha_s', float(defaults.get('alpha_s', 4.0)))
        self.declare_parameter('num_basis', int(defaults.get('num_basis', 700)))
        self.declare_parameter('basis_width', float(defaults.get('basis_width', 1.0)))
        self.declare_parameter('dt', float(defaults.get('dt', 0.1)))
        self.declare_parameter('arm', defaults.get('arm', 'right'))
        self.declare_parameter('guidance_target_topic', defaults.get('guidance_target_topic', ''))

        # RViz-specific controls.  Marker shapes match target_manager's gripper
        # marker by default, but are local parameters so this node remains
        # independent from triago_teleop_arms.
        self.declare_parameter('visualization.enabled', True)
        self.declare_parameter('visualization.frame_id', defaults.get('visualization.frame_id', 'base_footprint'))
        self.declare_parameter('visualization.marker_topic', '')
        self.declare_parameter('visualization.publish_rate_hz', 20.0)
        self.declare_parameter('visualization.path_line_width', 0.012)
        self.declare_parameter('visualization.path_decimation', 1)
        self.declare_parameter('visualization.path_color_rgba', [1.0, 0.55, 0.0, 0.9])
        self.declare_parameter('visualization.expected_gripper_color_rgba', [0.0, 0.75, 1.0, 0.85])
        self.declare_parameter('visualization.gripper_parts', self.DEFAULT_GRIPPER_PARTS)

        gp = self.get_parameter
        self.data_dir = os.path.expanduser(str(gp('data_dir').value))
        self.output_filename = str(gp('output_filename').value)
        self.alpha_z = float(gp('alpha_z').value)
        self.alpha_s = float(gp('alpha_s').value)
        self.num_basis = int(gp('num_basis').value)
        self.basis_width = float(gp('basis_width').value)
        self.dt = float(gp('dt').value)
        self.arm = str(gp('arm').value)
        guidance_topic = str(gp('guidance_target_topic').value or '')
        self.guidance_target_topic = guidance_topic or f'/arbitrator/guidance_target/{self.arm}'

        self.visualization_enabled = bool(gp('visualization.enabled').value)
        self.frame_id = str(gp('visualization.frame_id').value)
        marker_topic = str(gp('visualization.marker_topic').value or '')
        self.marker_topic = marker_topic or f'/arbitrator/rviz/{self.arm}/markers'
        self.publish_rate_hz = float(gp('visualization.publish_rate_hz').value)
        self.path_line_width = float(gp('visualization.path_line_width').value)
        self.path_decimation = max(1, int(gp('visualization.path_decimation').value))
        self.path_rgba = self._as_rgba(gp('visualization.path_color_rgba').value,
                                       [1.0, 0.55, 0.0, 0.9])
        self.expected_gripper_rgba = self._as_rgba(
            gp('visualization.expected_gripper_color_rgba').value,
            [0.0, 0.75, 1.0, 0.85])
        self.gripper_parts = self._parse_gripper_parts(gp('visualization.gripper_parts').value)

    @staticmethod
    def _as_rgba(value, fallback: List[float]) -> List[float]:
        try:
            rgba = [float(v) for v in value]
            if len(rgba) == 4:
                return rgba
        except TypeError:
            pass
        return fallback

    def _parse_gripper_parts(self, value) -> np.ndarray:
        try:
            parts = np.asarray(value, dtype=float).reshape(-1, 6)
            if parts.shape[0] > 0:
                return parts
        except Exception:
            pass
        self.get_logger().warn('Invalid visualization.gripper_parts; using default gripper marker shape.')
        return np.asarray(self.DEFAULT_GRIPPER_PARTS, dtype=float).reshape(-1, 6)

    def _load_learned_trajectory(self):
        npz_path = os.path.join(self.data_dir, self.arm, f'{self.output_filename}_{self.arm}.npz')
        if not os.path.exists(npz_path):
            self.get_logger().error(
                f"Cannot visualize learned trajectory: ProDMP model not found at {npz_path}")
            return

        data = np.load(npz_path)
        mu_w = data['mu_w']
        if 'sigma_w' in data.files:
            sigma_w = data['sigma_w']
        else:
            sigma_w = np.zeros((mu_w.shape[0], mu_w.shape[1], mu_w.shape[1]))
        tau_avg = float(data['tau_avg'])
        y0_nom = data['y0_nom']
        g_nom = data['g_nom']

        core = ProDMP(ProDMPConfig(
            alpha_z=self.alpha_z,
            alpha_s=self.alpha_s,
            num_basis=self.num_basis,
            basis_width=self.basis_width,
            dt=self.dt))
        settle = required_settle_time(self.alpha_s, tau_avg, 1e-4)
        n_steps = int((tau_avg + settle) / self.dt) + 1
        _, mu_t, _ = core.trajectory_distribution(mu_w, sigma_w, y0_nom, g_nom, tau_avg,
                                                  n_steps=n_steps)
        self.path_points = mu_t
        self.get_logger().info(
            f"Loaded learned trajectory for RViz: {mu_t.shape[0]} points from {npz_path}")

    # ------------------------------------------------------------------
    # ROS callbacks and marker construction
    # ------------------------------------------------------------------
    def _guidance_callback(self, msg: QpTarget):
        self.guidance_target = msg

    def _publish_markers(self):
        if not self.visualization_enabled:
            return

        now = self.get_clock().now().to_msg()
        markers = MarkerArray()

        if self.path_points is not None:
            markers.markers.append(self._learned_trajectory_marker(now))

        if self.guidance_target is not None:
            markers.markers.extend(self._expected_gripper_markers(now))

        if markers.markers:
            self.marker_pub.publish(markers)

    def _learned_trajectory_marker(self, stamp):
        marker = Marker()
        marker.header.frame_id = self.frame_id
        marker.header.stamp = stamp
        marker.ns = f'{self.arm}_learned_trajectory'
        marker.id = 0
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.scale.x = float(self.path_line_width)
        marker.color.r = float(self.path_rgba[0])
        marker.color.g = float(self.path_rgba[1])
        marker.color.b = float(self.path_rgba[2])
        marker.color.a = float(self.path_rgba[3])
        for point in self.path_points[::self.path_decimation]:
            marker.points.append(Point(x=float(point[0]), y=float(point[1]), z=float(point[2])))
        return marker

    def _expected_gripper_markers(self, stamp):
        msg = self.guidance_target
        position = np.array([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z], dtype=float)
        orientation = np.array([
            msg.pose.orientation.x,
            msg.pose.orientation.y,
            msg.pose.orientation.z,
            msg.pose.orientation.w,
        ], dtype=float)
        norm = float(np.linalg.norm(orientation))
        if norm < 1e-9:
            orientation = np.array([0.0, 0.0, 0.0, 1.0])
        else:
            orientation = orientation / norm

        q_vec = orientation[:3]
        q_w = orientation[3]
        markers = []
        for marker_id, part in enumerate(self.gripper_parts):
            offset, size = part[:3], part[3:]
            rotated = offset + 2.0 * q_w * np.cross(q_vec, offset) + 2.0 * np.cross(
                q_vec, np.cross(q_vec, offset))

            marker = Marker()
            marker.header.frame_id = self.frame_id
            marker.header.stamp = stamp
            marker.ns = f'{self.arm}_expected_gripper_at_phase'
            marker.id = marker_id
            marker.type = Marker.CUBE
            marker.action = Marker.ADD
            marker.pose.position.x = float(position[0] + rotated[0])
            marker.pose.position.y = float(position[1] + rotated[1])
            marker.pose.position.z = float(position[2] + rotated[2])
            marker.pose.orientation.x = float(orientation[0])
            marker.pose.orientation.y = float(orientation[1])
            marker.pose.orientation.z = float(orientation[2])
            marker.pose.orientation.w = float(orientation[3])
            marker.scale.x = float(size[0])
            marker.scale.y = float(size[1])
            marker.scale.z = float(size[2])
            marker.color.r = float(self.expected_gripper_rgba[0])
            marker.color.g = float(self.expected_gripper_rgba[1])
            marker.color.b = float(self.expected_gripper_rgba[2])
            marker.color.a = float(self.expected_gripper_rgba[3])
            markers.append(marker)
        return markers


def main(args=None):
    rclpy.init(args=args)
    node = ArbitratorRvizVisualizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
