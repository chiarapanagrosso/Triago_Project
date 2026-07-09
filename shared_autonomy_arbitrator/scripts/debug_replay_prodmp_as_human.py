#!/usr/bin/env python3
"""
debug_replay_prodmp_as_human.py

Diagnostic tool that publishes the ProDMP learned trajectory as the "human
input" on /teleop/target_state/<arm> (the same topic target_manager normally
writes to). This lets you validate the arbitrator's confidence evaluation in
isolation:

  * If the human input is EXACTLY the ProDMP mean trajectory, then:
      - M_D (Mahalanobis distance) should converge to 0
      - C_H (human confidence) should converge to 1.0
      - C_Hs (scaled) = 0.5
      - alpha = 0.5*sigmoid(C_Rs) + 0.5
    At high C_R (end of trajectory, low variance): alpha -> 1.0 (full robot).
    At low C_R (middle, high variance): alpha ~ 0.5-0.7.

  * If C_H does NOT converge to 1.0 in this test, the bug is in the
    confidence evaluation itself (Mahalanobis / covariance / scaling).
  * If C_H IS 1.0 here but stays low with real teleop, the bug is in the
    phase estimation (j* mismatch) or spatial alignment between the
    teleop target and the learned coordinate frame.

The node rolls out the ProDMP mean trajectory at the same dt as the
arbitrator and publishes each point in sequence as a QpTarget (pose + twist),
mimicking what target_manager would normally produce. It also publishes on
/qp_debug/ee_real (QpState) so the arbitrator has an EE pose to work with.

Usage:
  # 1. Start the arbitrator (with mode:=shared, any guidance_mode):
  ros2 launch shared_autonomy_arbitrator arbitrator.launch.py

  # 2. Start this debug replay (replaces target_manager + the real robot):
  python3 debug_replay_prodmp_as_human.py --arm right --data-dir ~/prodmp_data

  # 3. Watch /arbitrator/C_H_lin, /arbitrator/alpha_lin — they should show
  #    C_H -> 1.0, alpha -> high.

  # Optional: --speed-factor to slow down the replay (e.g. 0.5 = half speed).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose, Twist, Vector3, Point, Quaternion
from std_msgs.msg import Header, String
from triago_qp_msgs.msg import QpState, QpTarget

from prodmp_processing.prodmp_core import ProDMP, ProDMPConfig, required_settle_time
from prodmp_processing.prodmp_extractor import rotvec_to_quaternion


class DebugReplayProdmpAsHuman(Node):
    """Replay the ProDMP mean trajectory as human teleop input."""

    def __init__(self, arm: str, data_dir: str, output_filename: str,
                 speed_factor: float, loop: bool):
        super().__init__('debug_replay_prodmp_as_human')
        self.arm = arm
        self.speed_factor = max(0.01, speed_factor)
        self.loop = loop

        # Load the model
        npz_path = os.path.join(data_dir, arm, f"{output_filename}_{arm}.npz")
        if not os.path.exists(npz_path):
            self.get_logger().error(f"Model not found: {npz_path}")
            raise FileNotFoundError(npz_path)
        data = np.load(npz_path)
        mu_w = data['mu_w']
        sigma_w = data['sigma_w']
        tau_avg = float(data['tau_avg'])
        y0_nom = data['y0_nom']
        g_nom = data['g_nom']

        # Orientation (optional)
        self.has_orientation = ('mu_w_ori' in data.files and 'q0_nom' in data.files)
        if self.has_orientation:
            mu_w_ori = data['mu_w_ori']
            q0_nom = data['q0_nom']
            g_ori_nom = data['g_ori_nom']
        else:
            mu_w_ori = None
            q0_nom = None
            g_ori_nom = None

        # Precompute the trajectory (same as the arbitrator does)
        config = ProDMPConfig(alpha_z=30.0, alpha_s=4.0,
                              num_basis=int(mu_w.shape[1]),
                              basis_width=1.0, dt=0.1)
        core = ProDMP(config)
        settle = required_settle_time(config.alpha_s, tau_avg, 1e-4)
        n_steps = int((tau_avg + settle) / config.dt) + 1

        _, self.mu_t, _ = core.trajectory_distribution(
            mu_w, sigma_w, y0_nom, g_nom, tau_avg, n_steps=n_steps)
        _, self.mu_dot_t, _ = core.velocity_distribution(
            mu_w, sigma_w, y0_nom, g_nom, tau_avg, n_steps=n_steps)

        if self.has_orientation:
            _, self.mu_t_ori, _ = core.trajectory_distribution(
                mu_w_ori, data['sigma_w_ori'], np.zeros(3), g_ori_nom,
                tau_avg, n_steps=n_steps)
            _, self.mu_dot_t_ori, _ = core.velocity_distribution(
                mu_w_ori, data['sigma_w_ori'], np.zeros(3), g_ori_nom,
                tau_avg, n_steps=n_steps)
            self.q0_nom = q0_nom
        else:
            self.mu_t_ori = None
            self.mu_dot_t_ori = None
            self.q0_nom = None

        self.n_steps = self.mu_t.shape[0]
        self.dt = config.dt
        self.tau_avg = tau_avg

        self.get_logger().info(
            f"Loaded model: {self.n_steps} steps, dt={self.dt}s, "
            f"tau={tau_avg:.2f}s, speed_factor={self.speed_factor}, "
            f"has_orientation={self.has_orientation}")

        # Publishers
        self.pub_teleop = self.create_publisher(
            QpTarget, f'/teleop/target_state/{arm}', 10)
        self.pub_ee_state = self.create_publisher(
            QpState, '/qp_debug/ee_real', 10)
        self.pub_active_arm = self.create_publisher(
            String, 'virtuose/active_arm', 10)

        # State
        self.idx = 0
        self.started = False

        # Timer at the effective rate
        period = self.dt * self.speed_factor
        self.timer = self.create_timer(period, self._tick)
        self.get_logger().info(
            f"Publishing at {1.0/period:.1f} Hz (dt={self.dt}s x "
            f"speed_factor={self.speed_factor}). Waiting 2s for arbitrator...")

    def _tick(self):
        # Publish active arm so arbitrator doesn't bypass us
        arm_msg = String()
        arm_msg.data = self.arm
        self.pub_active_arm.publish(arm_msg)

        if not self.started:
            # Wait a couple seconds for the arbitrator to start
            self.started = True
            return

        if self.idx >= self.n_steps:
            if self.loop:
                self.idx = 0
                self.get_logger().info("Looping replay from start.")
            else:
                self.get_logger().info("Replay complete. Holding at goal.")
                self.idx = self.n_steps - 1

        i = self.idx
        pos = self.mu_t[i]
        vel = self.mu_dot_t[i]

        # Orientation
        if self.has_orientation and self.mu_t_ori is not None:
            quat = rotvec_to_quaternion(self.mu_t_ori[i], self.q0_nom)
        else:
            quat = np.array([0.0, 0.0, 0.0, 1.0])

        now = self.get_clock().now().to_msg()

        # Publish as human teleop target
        target = QpTarget()
        target.header = Header(stamp=now, frame_id='base_footprint')
        target.pose.position = Point(x=float(pos[0]), y=float(pos[1]), z=float(pos[2]))
        target.pose.orientation = Quaternion(
            x=float(quat[0]), y=float(quat[1]),
            z=float(quat[2]), w=float(quat[3]))
        target.twist.linear = Vector3(x=float(vel[0]), y=float(vel[1]), z=float(vel[2]))
        target.twist.angular = Vector3(x=0.0, y=0.0, z=0.0)
        target.duration = self.tau_avg
        self.pub_teleop.publish(target)

        # Also publish as the "real EE" state so the arbitrator has something
        # (in this debug mode we pretend the robot tracks perfectly).
        ee_state = QpState()
        ee_state.header = Header(stamp=now, frame_id='base_footprint')
        ee_pose = Pose()
        ee_pose.position = target.pose.position
        ee_pose.orientation = target.pose.orientation
        ee_twist = Twist()
        ee_twist.linear = target.twist.linear
        ee_twist.angular = target.twist.angular
        setattr(ee_state, f'ee_pose_{self.arm}', ee_pose)
        setattr(ee_state, f'ee_twist_{self.arm}', ee_twist)
        self.pub_ee_state.publish(ee_state)

        self.idx += 1


def main():
    parser = argparse.ArgumentParser(
        description='Replay ProDMP mean trajectory as human input for confidence debugging.')
    parser.add_argument('--arm', default='right', help='Arm (default: right)')
    parser.add_argument('--data-dir', default='~/prodmp_data',
                        help='Root data directory for ProDMP models')
    parser.add_argument('--output-filename', default='prodmp_extracted_data',
                        help='Base name of the .npz model file')
    parser.add_argument('--speed-factor', type=float, default=1.0,
                        help='Replay speed multiplier (0.5 = half speed, 2.0 = double)')
    parser.add_argument('--loop', action='store_true',
                        help='Loop the replay indefinitely')
    args = parser.parse_args()

    rclpy.init()
    node = DebugReplayProdmpAsHuman(
        arm=args.arm,
        data_dir=os.path.expanduser(args.data_dir),
        output_filename=args.output_filename,
        speed_factor=args.speed_factor,
        loop=args.loop)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
