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
      - C_Hs = 0.5*(1 - C_H) -> 0        (NOT 0.5 -- C_Hs is the operator's
        DEVIATION term, so it is zero exactly when the operator is on-path
        and rises to its 0.5 ceiling only as they stray)
      - alpha = 0.5*sigmoid(C_Rs) + 0    i.e. the ROBOT term alone
    So a perfect on-path replay drives alpha to at most 0.5, never higher:
    at high C_R (start/goal, tight tube) alpha -> 0.5; at low C_R (mid-path,
    wide tube) alpha -> 0. Values above 0.5 require the operator to be OFF
    the path, and alpha is capped at alpha_max (1.0 by default, i.e. no cap) regardless.
    Use --lateral-offset-m to exercise the C_Hs half of the law.

  * If C_H does NOT converge to 1.0 in this test, the bug is in the
    confidence evaluation itself (Mahalanobis / covariance / scaling).
  * If C_H IS 1.0 here but stays low with real teleop, the bug is in the
    phase estimation (j* mismatch) or spatial alignment between the
    teleop target and the learned coordinate frame.

--lateral-offset-m adds a CONSTANT, controlled cross-track violation of that
many meters, along a fixed direction perpendicular to the trajectory's
overall start->goal axis. This isolates whether the human-confidence law
actually responds to a known, reproducible deviation, without needing a real
operator to hold a precise offset by hand. How the offset is delivered
matters -- see the next paragraph.

The offset is injected as a VELOCITY RAMP, not as a position jump. This is
not cosmetic: the arbitrator reads ONLY the twist from the QpTarget messages
published here (arbitrator_node.py's _run_base_frame_arbitration takes
t.twist.linear and ignores t.pose), and it advances its internal reference
x_ref -- the point the Mahalanobis distance is actually measured from -- by
integrating that twist. A position-only shift is therefore completely
invisible to the confidence law, which is why earlier --lateral-offset-m
runs recorded a sub-millimetre euclidean_err instead of the requested
offset. Ramping the offset in over --offset-ramp-s and publishing the ramp's
true derivative makes x_ref accumulate the displacement through the normal
input path; once the ramp finishes the cross-track velocity returns to zero
and the reference holds the full offset while continuing along the path.

Note this means the deviation reaches the confidence law the same way a real
operator's would -- by commanding a sideways velocity -- so the test
exercises the production signal path rather than bypassing it:
  - M_D should settle near offset_m / (local std along the offset direction)
    -- i.e. NOT simply offset_m itself, because it is Mahalanobis-normalized.
  - Watch how large --lateral-offset-m has to get before C_H_lin/C_Hs_lin
    move meaningfully off their on-path values -- that threshold is exactly
    what calibrates whether q_lin (arbitrator_params.yaml) is sane for this
    model, and whether the nearest-point search (Filter 1: it may find a
    DIFFERENT, still-close point on a curving path instead of registering
    the offset) is masking the violation.

The node rolls out the ProDMP mean trajectory at the same dt as the
arbitrator and publishes each point in sequence as a QpTarget (pose + twist),
mimicking what target_manager would normally produce. It also publishes on
/qp_debug/ee_real (QpState) so the arbitrator has an EE pose to work with,
AND publishes the one ProDMPGeneralization(TRAJECTORY_FRAME_BASE) message the
arbitrator needs to set ctx.tables_ready=True (requesting the SAME nominal
start/goal/tau this script already replayed) -- WITHOUT this, the arbitrator
never leaves pass-through and NEVER publishes /arbitrator/confidence_debug_*,
which is why earlier runs of this tool showed nothing on that topic.
prodmp_reference_generator is NOT needed for this test. Only tested against
a BASE-frame arm (default: right); a left/object-frame arm would reject this
generalization as a frame mismatch (see the startup warning).

Usage:
  # 1. Start the arbitrator (with mode:=shared, any guidance_mode):
  ros2 launch shared_autonomy_arbitrator arbitrator.launch.py

  # 2. Start this debug replay (replaces target_manager, the real robot, AND
  #    prodmp_reference_generator):
  #    --data-dir MUST be the same path as the arbitrator's data_dir
  #    parameter in arbitrator_params.yaml, or the two compare against
  #    different models:
  python3 debug_replay_prodmp_as_human.py --arm right \
      --data-dir <arbitrator_params.yaml: data_dir>

  # 3. Watch /arbitrator/C_H_lin, /arbitrator/alpha_lin, or the full
  #    /arbitrator/confidence_debug_lin array -- they should show
  #    C_H -> 1.0, alpha -> high.

  # Optional: --speed-factor to slow down the replay (e.g. 0.5 = half speed).
  # Optional: --lateral-offset-m 0.15 to replay 15 cm off the demonstrated
  #           path and watch whether C_H/M_D actually notice.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy)
from geometry_msgs.msg import Pose, Twist, Vector3, Point, Quaternion
from std_msgs.msg import Float64, Header, String
from triago_qp_msgs.msg import QpState, QpTarget
from triago_shared_autonomy_msgs.msg import ProDMPGeneralization

from prodmp_processing.prodmp_core import ProDMP, ProDMPConfig, required_settle_time
from prodmp_processing.prodmp_extractor import rotvec_to_quaternion


class DebugReplayProdmpAsHuman(Node):
    """Replay the ProDMP mean trajectory as human teleop input."""

    def __init__(self, arm: str, data_dir: str, output_filename: str,
                 speed_factor: float, loop: bool, lateral_offset_m: float = 0.0,
                 ee_topic: str = '/qp_debug/ee_real',
                 teleop_topic: str = None, offset_ramp_s: float = 1.0):
        super().__init__('debug_replay_prodmp_as_human')
        self.arm = arm
        self.speed_factor = max(0.01, speed_factor)
        self.loop = loop
        self.lateral_offset_m = lateral_offset_m
        # Wall-clock duration over which the cross-track offset is ramped in.
        # Must be long enough that the implied cross-track speed stays in the
        # range a real operator could command (offset / ramp), and short
        # enough to leave most of the trajectory at the full offset.
        self.offset_ramp_s = max(1e-3, offset_ramp_s)
        # Publishing the synthetic EE state on the SAME topic the real QP
        # controller uses (/qp_debug/ee_real) makes the arbitrator receive
        # interleaved real and synthetic poses whenever the Gazebo stack is
        # also running. Override both of these to debug-only topics (and
        # point the arbitrator's ee_state_topic parameter at the same one)
        # to run this replay alongside a live simulation without either
        # publisher fighting the other.
        self.ee_topic = ee_topic
        self.teleop_topic = teleop_topic or f'/teleop/target_state/{arm}'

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
                              basis_width=1.0, dt=0.01)
        # dt MUST match the arbitrator's dt parameter
        # (arbitrator_params.yaml): both sides roll the same weights out
        # independently, and j* indexes the arbitrator's table, so a
        # mismatch makes /debug_replay/idx_<arm> and j* incomparable.
        core = ProDMP(config)
        # Canonical default from prodmp_core; must match the arbitrator's
        # rollout length so replayed indices line up with live j*.
        settle = required_settle_time(config.alpha_s, tau_avg)
        n_steps = int((tau_avg + settle) / config.dt) + 1

        # This script replays the MEAN only -- it never uses the covariance.
        # trajectory_distribution/velocity_distribution compute the full
        # per-step covariance (an (n_steps, num_basis) x (num_basis,
        # num_basis) projection) and we then discarded it with `_`. That is
        # free at dt=0.1 but costs ~13 s PER CALL at dt=0.01, i.e. ~53 s of
        # silent startup before the first message is published, which looks
        # exactly like the script failing to start.
        #
        # rollout() returns the same mean -- verified equal to 7e-15 m, and
        # generalized_trajectory_distribution's own docstring states the
        # equality -- and returns position AND velocity from a single call.
        # Two calls instead of four, ~0.3 s instead of ~53 s.
        _, self.mu_t, self.mu_dot_t = core.rollout(
            mu_w, tau_avg, y0_nom, g_nom, n_steps=n_steps, settle=0.0)

        if self.has_orientation:
            _, self.mu_t_ori, self.mu_dot_t_ori = core.rollout(
                mu_w_ori, tau_avg, np.zeros(3), g_ori_nom,
                n_steps=n_steps, settle=0.0)
            self.q0_nom = q0_nom
        else:
            self.mu_t_ori = None
            self.mu_dot_t_ori = None
            self.q0_nom = None

        self.n_steps = self.mu_t.shape[0]
        self.dt = config.dt
        self.tau_avg = tau_avg
        # Kept for _publish_generalization: the SAME nominal start/goal this
        # script already rolled self.mu_t out from, so the arbitrator's own
        # reconstruction matches what's being replayed here.
        self.y0_nom = y0_nom
        self.g_nom = g_nom
        self.g_ori_nom = g_ori_nom

        # Fixed lateral direction for the whole replay: perpendicular to the
        # trajectory's overall start->goal axis, so a constant
        # --lateral-offset-m produces a genuine (roughly) cross-track
        # violation rather than an along-path shift. Picked once from the
        # model geometry so the test is reproducible without a CLI axis
        # argument.
        self.lateral_dir = self._compute_lateral_direction(self.mu_t)

        self.get_logger().info(
            f"Loaded model: {self.n_steps} steps, dt={self.dt}s, "
            f"tau={tau_avg:.2f}s, speed_factor={self.speed_factor}, "
            f"has_orientation={self.has_orientation}")
        if self.lateral_offset_m != 0.0:
            self.get_logger().info(
                f"Applying lateral offset of {self.lateral_offset_m:.4f} m "
                f"along direction {np.round(self.lateral_dir, 3).tolist()} "
                f"(perpendicular to the start->goal axis), ramped in over "
                f"{self.offset_ramp_s:.2f} s as a cross-track VELOCITY so it "
                f"reaches the arbitrator's x_ref through the twist (a "
                f"position-only shift would be ignored). Watch "
                f"/arbitrator/confidence_debug_lin (index 0=euclidean_err, "
                f"1=M_D, 2=M_Da, 3=C_H): euclidean_err should climb to about "
                f"{self.lateral_offset_m:.4f} m and then hold.")

        # Publishers
        self.pub_teleop = self.create_publisher(
            QpTarget, self.teleop_topic, 10)
        self.pub_ee_state = self.create_publisher(
            QpState, self.ee_topic, 10)
        self.get_logger().info(
            f"Publishing synthetic human target on '{self.teleop_topic}' and "
            f"synthetic EE state on '{self.ee_topic}'.")
        active_arm_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.pub_active_arm = self.create_publisher(
            String, '/teleop/active_arm', active_arm_qos)
        # Preserve the legacy Haption topic for any device-specific observers.
        self.pub_legacy_active_arm = self.create_publisher(
            String, 'virtuose/active_arm', 10)

        # Generalization publisher: WITHOUT this, the arbitrator never sets
        # ctx.tables_ready and silently pass-throughs forever (never
        # publishing /arbitrator/confidence_debug_lin), because it only
        # builds mu_t/sigma_t from a ProDMPGeneralization message normally
        # sent by prodmp_reference_generator -- which this debug tool
        # deliberately bypasses. Publish ONE generalization to the SAME
        # nominal start/goal/tau this script already replays, so the
        # arbitrator reconstructs the identical trajectory. QoS mirrors
        # arbitrator_node.py's gen_qos exactly (TRANSIENT_LOCAL, depth=1) so
        # a late-starting arbitrator still receives the latched message.
        gen_qos = QoSProfile(
            depth=1, history=HistoryPolicy.KEEP_LAST,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_generalization = self.create_publisher(
            ProDMPGeneralization, f'/prodmp/generalization/{arm}', gen_qos)
        # Diagnostic only: this script's own rollout index i, published so it
        # can be overlaid against /arbitrator/j_star_per_arm/<arm> (rqt_plot
        # or PlotJuggler) to check whether the arbitrator's nearest-point
        # search is tracking the SAME index this script is currently
        # publishing, or lagging/leading it -- distinguishes a phase/index
        # misalignment from a genuine mu_t mismatch between this script's own
        # rollout and the arbitrator's reconstructed tables.
        self.pub_idx = self.create_publisher(
            Float64, f'/debug_replay/idx_{arm}', 10)

        # State
        self.idx = 0
        self.started = False

        if arm == 'left':
            self.get_logger().warn(
                "arm='left' defaults to trajectory_frame='object' in "
                "arbitrator_params.yaml, but this tool only publishes a "
                "TRAJECTORY_FRAME_BASE generalization -- the arbitrator will "
                "REJECT it as a frame mismatch and stay in pass-through. Use "
                "--arm right, or set left_trajectory_frame: \"base\" for "
                "this test.")
        self._publish_generalization()

        # Timer at the effective rate
        period = self.dt * self.speed_factor
        # Kept so _offset_profile can express the ramp rate in real seconds:
        # one rollout step advances by `period` of wall time, not by self.dt.
        self.period = period
        self.timer = self.create_timer(period, self._tick)
        self.get_logger().info(
            f"Publishing at {1.0/period:.1f} Hz (dt={self.dt}s x "
            f"speed_factor={self.speed_factor}). Waiting 2s for arbitrator...")

    def _publish_generalization(self):
        """Publish the ONE generalization message the arbitrator needs to
        set ctx.tables_ready=True and start actually arbitrating (rather
        than passing through) -- see the comment at pub_generalization's
        creation. Requests the SAME y0_nom/g_nom/tau_avg this script already
        replayed into self.mu_t, so the arbitrator's reconstructed mu_t/
        sigma_t matches what's being published on /teleop/target_state."""
        msg = ProDMPGeneralization()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_footprint'
        msg.arm = self.arm
        msg.skill_name = 'debug_replay_prodmp_as_human'
        msg.generation_id = 1
        msg.trajectory_frame = ProDMPGeneralization.TRAJECTORY_FRAME_BASE
        msg.start_position = [float(v) for v in self.y0_nom]
        msg.goal_position = [float(v) for v in self.g_nom]
        msg.goal_orientation_rotvec = (
            [float(v) for v in self.g_ori_nom] if self.has_orientation
            else [0.0, 0.0, 0.0])
        msg.tau = self.tau_avg
        msg.has_orientation = self.has_orientation
        msg.preserve_arbitration_state = False
        msg.anchor_id = ''
        msg.candidate_id = 0
        msg.anchor_pose = Pose()
        self.pub_generalization.publish(msg)
        self.get_logger().info(
            f"[{self.arm}] Published ProDMPGeneralization(BASE) with "
            f"start={np.round(self.y0_nom, 3).tolist()}, "
            f"goal={np.round(self.g_nom, 3).tolist()}, tau={self.tau_avg:.2f}s "
            f"so the arbitrator builds tables and stops pass-through.")

    @staticmethod
    def _compute_lateral_direction(mu_t: np.ndarray) -> np.ndarray:
        """A single unit vector, perpendicular to the trajectory's overall
        start->goal axis, used to apply a constant cross-track offset for
        the whole replay. Falls back to the world X axis as the reference
        for the cross product when start->goal is (near-)parallel to world
        Z, so the result is never degenerate for a mostly-vertical path."""
        primary = mu_t[-1] - mu_t[0]
        norm = float(np.linalg.norm(primary))
        primary = primary / norm if norm > 1e-9 else np.array([1.0, 0.0, 0.0])
        reference = np.array([0.0, 0.0, 1.0])
        if abs(float(np.dot(primary, reference))) > 0.99:
            reference = np.array([1.0, 0.0, 0.0])
        lateral = np.cross(primary, reference)
        lateral_norm = float(np.linalg.norm(lateral))
        return lateral / lateral_norm if lateral_norm > 1e-9 else np.array([0.0, 1.0, 0.0])

    def _offset_profile(self, i: int):
        """Cross-track (offset_m, offset_rate_m_s) for rollout step i.

        Linear ramp from 0 to lateral_offset_m over offset_ramp_s of wall
        time, then held. The rate is the exact derivative of the position
        profile, so integrating the published twist reproduces the published
        position offset -- which is what makes the deviation visible to the
        arbitrator, since it integrates the twist and never reads the pose.
        """
        if self.lateral_offset_m == 0.0:
            return 0.0, 0.0
        ramp_steps = max(1, int(round(self.offset_ramp_s / self.period)))
        if i >= ramp_steps:
            return self.lateral_offset_m, 0.0
        # ramp_steps * self.period is the ramp's true wall-clock duration.
        return (self.lateral_offset_m * (float(i) / float(ramp_steps)),
                self.lateral_offset_m / (ramp_steps * self.period))

    def _tick(self):
        # Publish active arm so arbitrator doesn't bypass us
        arm_msg = String()
        arm_msg.data = self.arm
        self.pub_active_arm.publish(arm_msg)
        self.pub_legacy_active_arm.publish(arm_msg)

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
        # Cross-track offset injected as a velocity ramp, then held. The
        # arbitrator ignores pose and integrates twist into x_ref, so the
        # rate term below is the ONLY part of the offset it can observe;
        # pos is kept consistent with it for any consumer that does read the
        # pose (and for the synthetic EE state published further down).
        offset_now, offset_rate = self._offset_profile(i)
        pos = self.mu_t[i] + offset_now * self.lateral_dir
        vel = self.mu_dot_t[i] + offset_rate * self.lateral_dir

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

        self.pub_idx.publish(Float64(data=float(i)))

        self.idx += 1


def main():
    parser = argparse.ArgumentParser(
        description='Replay ProDMP mean trajectory as human input for confidence debugging.')
    parser.add_argument('--arm', default='right', help='Arm (default: right)')
    parser.add_argument('--data-dir', default='/tmp/prodmp_data',
                        help='Root data directory for ProDMP models. MUST match the '
                             'arbitrator\'s data_dir parameter -- this script replays '
                             'the learned mean as the human input, so loading a '
                             'different model than the arbitrator is comparing '
                             'against makes every confidence reading meaningless. '
                             'Default matches arbitrator_node.py\'s declared default; '
                             'pass the value from arbitrator_params.yaml explicitly.')
    parser.add_argument('--output-filename', default='prodmp_extracted_data',
                        help='Base name of the .npz model file')
    parser.add_argument('--speed-factor', type=float, default=1.0,
                        help='Replay speed multiplier (0.5 = half speed, 2.0 = double)')
    parser.add_argument('--loop', action='store_true',
                        help='Loop the replay indefinitely')
    parser.add_argument('--lateral-offset-m', type=float, default=0.0,
                        help='Constant offset [m] applied perpendicular to the '
                             'trajectory\'s start->goal axis, to test whether '
                             'the arbitrator\'s confidence law (C_H/M_D) '
                             'actually responds to a known, controlled '
                             'cross-track violation (default: 0.0, i.e. exact '
                             'mean-trajectory replay). Sign flips direction.')
    parser.add_argument('--ee-topic', default='/qp_debug/ee_real',
                        help='Topic to publish the SYNTHETIC EE state on. When '
                             'running alongside a live Gazebo/QP stack, set this '
                             'to a debug-only topic (e.g. /debug_replay/ee_real) '
                             'and point the arbitrator\'s ee_state_topic '
                             'parameter at the same value, so the real QP '
                             'controller and this script do not both publish on '
                             '/qp_debug/ee_real.')
    parser.add_argument('--offset-ramp-s', type=float, default=1.0,
                        help='Wall-clock seconds over which --lateral-offset-m '
                             'is ramped in as a cross-track velocity (default: '
                             '1.0). The arbitrator integrates the published '
                             'twist into x_ref and ignores the pose, so the '
                             'offset MUST arrive as a velocity to be visible '
                             'to the confidence law. Shorter ramps imply a '
                             'faster commanded sideways motion (offset / ramp).')
    parser.add_argument('--teleop-topic', default=None,
                        help='Topic to publish the SYNTHETIC human target on '
                             '(default: /teleop/target_state/<arm>). Only needs '
                             'overriding if target_manager is also running.')
    args = parser.parse_args()

    rclpy.init()
    node = DebugReplayProdmpAsHuman(
        arm=args.arm,
        data_dir=os.path.expanduser(args.data_dir),
        output_filename=args.output_filename,
        speed_factor=args.speed_factor,
        loop=args.loop,
        lateral_offset_m=args.lateral_offset_m,
        ee_topic=args.ee_topic,
        teleop_topic=args.teleop_topic,
        offset_ramp_s=args.offset_ramp_s)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
