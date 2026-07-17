#!/usr/bin/env python3

"""
live_plotter_torque_diagnostic.py

Diagnostic plotter for the ANGULAR (torque) channel of the trajectory-guidance
haptic feedback, built to answer one question: WHY does the torque delivered to
the Haption oscillate unpredictably when the operator twists the handle near the
end of the trajectory?

It does this by RECONSTRUCTING, tick by tick, the exact orientation
spring-damper that haption_force_manager's TrajectoryGuidanceStrategy computes,
from signals that are ALREADY PUBLISHED on the bus:

    torque_axis = force_sign * k_scale_ang_axis
                  * ( K * err_vec_axis  +  B * vel_err_ang_axis )

    err_vec       = axis * saturate(angle(q_target * q_actual^-1), max_ori_err)
    vel_err_ang   = omega_target - omega_actual

where:
  * q_target / omega_target come from the arbitrator's guidance target
    (/arbitrator/guidance_target/<arm>, QpTarget.pose.orientation / twist.angular).
    NOTE omega_target is the ProDMP mean angular velocity AFTER the rotvec-rate
    -> angular-velocity (SO(3) right-Jacobian) conversion added in the arbitrator.
  * q_actual / omega_actual come from the spring anchor. With the default
    error_source='teleop_target' this is the operator's imposed handle target
    (/teleop/target_state/<arm>), i.e. the signal that carries the operator's
    twist. (error_source='robot_ee' reconstruction is NOT wired here - see the
    'Limitations' note at the bottom.)
  * k_scale_ang is the per-axis covariance stiffness scale
    (/arbitrator/guidance_stiffness_scale_ang, Vector3).
  * K, B, max_ori_err, force_sign are ROS parameters that MUST be set to match
    haption_feedback.yaml (feedback.trajectory_guidance.*). Defaults below match
    the current YAML.

Because it only RECONSTRUCTS, it works with feedback.trajectory_guidance.
enable_torque STILL FALSE - you can see exactly what torque WOULD be commanded
without ever letting the unstable loop drive the real device. When you DO enable
torque, the actually-delivered strategy wrench (/virtuose/external_force_cmd,
Wrench.torque) is overlaid (dashed) for cross-check.

The five rows are chosen to separate the competing failure hypotheses:

  Row 1  omega error (vel_err_ang), per axis   -> the DAMPING input.
         Also plots |omega_target| and |omega_actual|. If this row is ragged /
         chattery and tracks the device (actual) signal 1:1, the instability is
         raw angular-rate NOISE amplified by B (fix: filter the velocity error /
         the actual angular velocity at the source).
  Row 2  err_vec, per axis                     -> the STIFFNESS input.
  Row 3  torque decomposition (magnitudes):
         |stiffness term|, |damping term|, |total| reconstructed, plus |delivered|
         (dashed) from /virtuose/external_force_cmd. Tells you which term
         dominates the swing.
  Row 4  j* (/arbitrator/j_star)               -> if this JUMPS in discrete
         steps and the jumps line up with torque spikes, it is phase-index
         chatter, not a continuous instability.
  Row 5  Power spectral density of |total torque| over the window. A single
         SHARP peak => a limit cycle (passivity / gain-margin problem: increase
         damping or cap stiffness). BROADBAND power => noise. This is the plot
         that distinguishes "unstable spring-damper" from "noisy input".

Usage (matches the confidence/stiffness plotter conventions - declared ROS
parameters, launchable, overridable via --ros-args):

  ros2 run shared_autonomy_arbitrator live_plotter_torque_diagnostic
  ros2 run shared_autonomy_arbitrator live_plotter_torque_diagnostic \\
      --ros-args -p arm:=right -p angular_stiffness:=0.3 -p angular_damping:=0.3
  ros2 launch shared_autonomy_arbitrator live_plotter_torque_diagnostic.launch.py arm:=right
"""
from __future__ import annotations

import threading
from collections import deque

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Vector3, Wrench
from std_msgs.msg import Float64
from triago_qp_msgs.msg import QpTarget

_AXIS_NAMES = ('x', 'y', 'z')
_AXIS_COLORS = ('tab:red', 'tab:green', 'tab:blue')


# ----------------------------------------------------------------------------
# Minimal quaternion helpers (x, y, z, w convention), kept local so this
# diagnostic runs standalone without importing prodmp_processing. These mirror
# the Eigen quaternion math in TrajectoryGuidanceStrategy::compute_feedback_force.
# ----------------------------------------------------------------------------
def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ])


def _quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]])


def _orientation_error_vector(q_target: np.ndarray, q_actual: np.ndarray,
                              max_angle: float) -> np.ndarray:
    """Saturated axis-angle error of (q_target * q_actual^-1), mirroring the C++.

    Returns a 3-vector err_vec = axis * angle, with the hemisphere fix and the
    same shortest-rotation + angle saturation the strategy applies before the
    stiffness term.
    """
    qt = q_target.astype(float)
    qa = q_actual.astype(float)
    if float(np.dot(qt, qa)) < 0.0:      # hemisphere fix (C++: flip actual)
        qa = -qa
    q_err = _quat_mul(qt, _quat_conj(qa))
    vec = q_err[:3]
    n = float(np.linalg.norm(vec))
    if n < 1e-9:
        return np.zeros(3)
    angle = 2.0 * float(np.arctan2(n, q_err[3]))
    if angle > np.pi:
        angle -= 2.0 * np.pi
    if max_angle > 0.0:
        angle = max(-max_angle, min(max_angle, angle))
    return (vec / n) * angle


class TorqueDiagnosticCollector(Node):
    """Reconstructs the angular guidance spring-damper from published topics."""

    def __init__(self):
        super().__init__('torque_diagnostic_plotter_node')
        self._declare_and_read_parameters()

        # Latest cached inputs (updated in callbacks, read on guidance tick).
        self._q_actual = None       # (4,) teleop target orientation xyzw
        self._w_actual = np.zeros(3)
        self._kscale_ang = np.ones(3)
        self._j_star = 0.0
        self._t0 = self.get_clock().now().nanoseconds / 1e9

        # Time-stamped history buffers: each entry (t, a, b, c).
        self.buf_vel_err = deque(maxlen=self.max_points)   # vel_err_ang xyz
        self.buf_err_vec = deque(maxlen=self.max_points)   # err_vec xyz
        self.buf_torque = deque(maxlen=self.max_points)    # |stiff|, |damp|, |total|
        self.buf_omega_mag = deque(maxlen=self.max_points)  # |w_target|, |w_actual|, 0
        self.buf_jstar = deque(maxlen=self.max_points)     # j*, 0, 0
        self.buf_delivered = deque(maxlen=self.max_points)  # |delivered torque|

        gt = self.guidance_target_topic
        tt = self.teleop_target_topic
        self.create_subscription(QpTarget, gt, self._guidance_cb, 10)
        self.create_subscription(QpTarget, tt, self._teleop_cb, 10)
        # Per-arm topics (single-arbitrator-dual-arm refactor): this
        # collector already has self.arm, so it reads THAT arm's stiffness
        # scale / phase rather than the legacy unqualified topics.
        self.create_subscription(
            Vector3, f'/arbitrator/{self.arm}/guidance_stiffness_scale_ang',
            self._kscale_cb, 10)
        self.create_subscription(
            Float64, f'/arbitrator/{self.arm}/j_star', self._jstar_cb, 10)
        self.create_subscription(
            Wrench, self.delivered_wrench_topic, self._delivered_cb, 10)

        self.get_logger().info(
            f"Torque diagnostic collector up. arm={self.arm}, K={self.K}, B={self.B}, "
            f"max_ori_err={self.max_ori_err}, force_sign={self.force_sign}\n"
            f"  guidance target: {gt}\n  actual (teleop) target: {tt}\n"
            f"  delivered wrench: {self.delivered_wrench_topic}\n"
            "  NOTE: set angular_stiffness/angular_damping/max_orientation_error_rad "
            "to match haption_feedback.yaml for a faithful reconstruction.")

    # ------------------------------------------------------------------
    def _declare_and_read_parameters(self):
        self.declare_parameter('arm', 'right')
        # These MUST match feedback.trajectory_guidance.* in haption_feedback.yaml.
        self.declare_parameter('angular_stiffness', 0.3)       # Nm/rad (K)
        self.declare_parameter('angular_damping', 0.3)         # Nms/rad (B)
        self.declare_parameter('max_orientation_error_rad', 0.2)
        self.declare_parameter('force_sign', 1.0)
        # '' -> derived from arm (matches the arbitrator / haption topic defaults).
        self.declare_parameter('guidance_target_topic', '')
        self.declare_parameter('teleop_target_topic', '')
        self.declare_parameter('delivered_wrench_topic', '/virtuose/external_force_cmd')
        self.declare_parameter('max_points', 1500)

        gp = self.get_parameter
        self.arm = gp('arm').get_parameter_value().string_value
        self.K = gp('angular_stiffness').get_parameter_value().double_value
        self.B = gp('angular_damping').get_parameter_value().double_value
        self.max_ori_err = gp('max_orientation_error_rad').get_parameter_value().double_value
        self.force_sign = gp('force_sign').get_parameter_value().double_value
        gt = gp('guidance_target_topic').get_parameter_value().string_value
        tt = gp('teleop_target_topic').get_parameter_value().string_value
        self.guidance_target_topic = gt or f'/arbitrator/guidance_target/{self.arm}'
        self.teleop_target_topic = tt or f'/teleop/target_state/{self.arm}'
        self.delivered_wrench_topic = \
            gp('delivered_wrench_topic').get_parameter_value().string_value
        self.max_points = int(gp('max_points').get_parameter_value().integer_value)

    def _now(self) -> float:
        return (self.get_clock().now().nanoseconds / 1e9) - self._t0

    # ------------------------------------------------------------------
    def _teleop_cb(self, msg: QpTarget):
        o = msg.pose.orientation
        self._q_actual = np.array([o.x, o.y, o.z, o.w])
        a = msg.twist.angular
        self._w_actual = np.array([a.x, a.y, a.z])

    def _kscale_cb(self, msg: Vector3):
        self._kscale_ang = np.array([msg.x, msg.y, msg.z])

    def _jstar_cb(self, msg: Float64):
        self._j_star = msg.data

    def _delivered_cb(self, msg: Wrench):
        t = self._now()
        tq = np.array([msg.torque.x, msg.torque.y, msg.torque.z])
        self.buf_delivered.append((t, float(np.linalg.norm(tq)), 0.0, 0.0))

    def _guidance_cb(self, msg: QpTarget):
        """Reconstruct the torque decomposition on each guidance tick, using the
        latest cached teleop (actual) and stiffness-scale values - mirroring the
        strategy, which computes on its own timer from the latest cached msgs."""
        t = self._now()
        o = msg.pose.orientation
        q_target = np.array([o.x, o.y, o.z, o.w])
        a = msg.twist.angular
        w_target = np.array([a.x, a.y, a.z])

        self.buf_jstar.append((t, float(self._j_star), 0.0, 0.0))
        self.buf_omega_mag.append(
            (t, float(np.linalg.norm(w_target)), float(np.linalg.norm(self._w_actual)), 0.0))

        if self._q_actual is None:
            return  # no operator target yet -> cannot reconstruct the spring

        err_vec = _orientation_error_vector(q_target, self._q_actual, self.max_ori_err)
        vel_err_ang = w_target - self._w_actual
        ks = self._kscale_ang
        stiff = self.force_sign * ks * (self.K * err_vec)
        damp = self.force_sign * ks * (self.B * vel_err_ang)
        total = stiff + damp

        self.buf_err_vec.append((t, err_vec[0], err_vec[1], err_vec[2]))
        self.buf_vel_err.append((t, vel_err_ang[0], vel_err_ang[1], vel_err_ang[2]))
        self.buf_torque.append(
            (t, float(np.linalg.norm(stiff)), float(np.linalg.norm(damp)),
             float(np.linalg.norm(total))))


def _as_array(buf):
    return np.array(buf, dtype=float) if buf else None


def _psd(t: np.ndarray, x: np.ndarray):
    """Hann-windowed PSD of x(t), resampled onto a uniform grid over the window.

    Returns (freqs, power) with the DC bin dropped, or (None, None) if there is
    not enough data / span for a meaningful spectrum.
    """
    if t is None or len(t) < 64:
        return None, None
    span = float(t[-1] - t[0])
    if span < 0.5:
        return None, None
    n = len(t)
    tu = np.linspace(t[0], t[-1], n)
    xu = np.interp(tu, t, x)
    xu = xu - xu.mean()
    xu = xu * np.hanning(n)
    dt = float(tu[1] - tu[0])
    if dt <= 0.0:
        return None, None
    freqs = np.fft.rfftfreq(n, d=dt)
    power = np.abs(np.fft.rfft(xu)) ** 2
    return freqs[1:], power[1:]   # drop DC


def main(args=None):
    rclpy.init(args=args)
    node = TorqueDiagnosticCollector()

    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    fig, axes = plt.subplots(5, 1, figsize=(12, 12), constrained_layout=True)
    fig.canvas.manager.set_window_title(
        f'Trajectory-Guidance Torque Diagnostic (arm={node.arm})')
    ax_vel, ax_err, ax_tq, ax_j, ax_psd = axes

    # Row 1: angular velocity error (damping input) + source magnitudes.
    ax_vel.set_title('Angular velocity error  vel_err_ang = omega_target - omega_actual '
                     '(the DAMPING input)', fontsize=9)
    ax_vel.set_ylabel('rad/s')
    lines_vel = [ax_vel.plot([], [], color=c, lw=1.2, label=f'err {n}')[0]
                 for n, c in zip(_AXIS_NAMES, _AXIS_COLORS)]
    line_wt, = ax_vel.plot([], [], color='k', lw=1.0, ls=':', alpha=0.7, label='|omega_target|')
    line_wa, = ax_vel.plot([], [], color='gray', lw=1.0, ls='--', alpha=0.7, label='|omega_actual|')
    ax_vel.legend(loc='upper right', fontsize=7, ncol=5)

    # Row 2: orientation error (stiffness input).
    ax_err.set_title('Orientation error  err_vec  (the STIFFNESS input, angle-saturated)',
                     fontsize=9)
    ax_err.set_ylabel('rad')
    lines_err = [ax_err.plot([], [], color=c, lw=1.2, label=f'{n}')[0]
                 for n, c in zip(_AXIS_NAMES, _AXIS_COLORS)]
    ax_err.legend(loc='upper right', fontsize=7, ncol=3)

    # Row 3: torque decomposition magnitudes + delivered.
    ax_tq.set_title('Reconstructed torque magnitude: stiffness vs damping vs total '
                    '(+ delivered)', fontsize=9)
    ax_tq.set_ylabel('Nm')
    line_stiff, = ax_tq.plot([], [], color='tab:orange', lw=1.3, label='|stiffness term|')
    line_damp, = ax_tq.plot([], [], color='tab:purple', lw=1.3, label='|damping term|')
    line_total, = ax_tq.plot([], [], color='k', lw=1.6, label='|total (reconstructed)|')
    line_deliv, = ax_tq.plot([], [], color='tab:cyan', lw=1.2, ls='--',
                             label='|delivered| (/virtuose/external_force_cmd)')
    ax_tq.legend(loc='upper right', fontsize=7, ncol=2)

    # Row 4: phase index j*.
    ax_j.set_title('Phase index  j*  (/arbitrator/j_star) - discrete jumps here that '
                   'align with torque spikes => index chatter', fontsize=9)
    ax_j.set_ylabel('j*')
    line_j, = ax_j.plot([], [], color='tab:brown', lw=1.3, marker='.', ms=3)

    # Row 5: PSD of |total torque|.
    ax_psd.set_title('PSD of |total torque| over window - sharp PEAK => limit cycle '
                     '(gain/damping margin); BROADBAND => noise', fontsize=9)
    ax_psd.set_xlabel('Frequency [Hz]')
    ax_psd.set_ylabel('power')
    line_psd, = ax_psd.plot([], [], color='tab:red', lw=1.3)
    line_psd_deliv, = ax_psd.plot([], [], color='tab:cyan', lw=1.0, ls='--',
                                  label='delivered')
    ax_psd.legend(loc='upper right', fontsize=7)

    time_axes = (ax_vel, ax_err, ax_tq, ax_j)

    def _rescale_time(t_all):
        if t_all is None or len(t_all) < 2:
            return
        x_min, x_max = float(t_all[0]), float(t_all[-1])
        pad = (x_max - x_min) * 0.05 if x_max > x_min else 1.0
        for ax in time_axes:
            ax.set_xlim(x_min, x_max + pad)
            ax.relim()
            ax.autoscale_view(scalex=False, scaley=True)

    def update(_frame):
        ve = _as_array(node.buf_vel_err)
        ev = _as_array(node.buf_err_vec)
        tq = _as_array(node.buf_torque)
        om = _as_array(node.buf_omega_mag)
        js = _as_array(node.buf_jstar)
        dv = _as_array(node.buf_delivered)

        if ve is not None:
            for i in range(3):
                lines_vel[i].set_data(ve[:, 0], ve[:, i + 1])
        if om is not None:
            line_wt.set_data(om[:, 0], om[:, 1])
            line_wa.set_data(om[:, 0], om[:, 2])
        if ev is not None:
            for i in range(3):
                lines_err[i].set_data(ev[:, 0], ev[:, i + 1])
        if tq is not None:
            line_stiff.set_data(tq[:, 0], tq[:, 1])
            line_damp.set_data(tq[:, 0], tq[:, 2])
            line_total.set_data(tq[:, 0], tq[:, 3])
        if dv is not None:
            line_deliv.set_data(dv[:, 0], dv[:, 1])
        if js is not None:
            line_j.set_data(js[:, 0], js[:, 1])

        # Use the widest time base available for a shared x-window.
        t_ref = None
        for arr in (tq, ve, ev, js):
            if arr is not None and (t_ref is None or arr[-1, 0] > t_ref[-1]):
                t_ref = arr[:, 0]
        _rescale_time(t_ref)

        # PSD (reconstructed total + delivered).
        if tq is not None:
            f, p = _psd(tq[:, 0], tq[:, 3])
            if f is not None:
                line_psd.set_data(f, p)
        if dv is not None:
            fd, pd = _psd(dv[:, 0], dv[:, 1])
            if fd is not None:
                line_psd_deliv.set_data(fd, pd)
        ax_psd.relim()
        ax_psd.autoscale_view()

    ani = FuncAnimation(  # noqa: F841 - keep reference alive
        fig, update, interval=80, blit=False, cache_frame_data=False)

    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info('Shutting down torque diagnostic plotter...')
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
