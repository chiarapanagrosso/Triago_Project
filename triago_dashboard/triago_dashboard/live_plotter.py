#!/usr/bin/env python3

from collections import deque
import threading

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, Float64
from triago_qp_msgs.msg import QpState, QpTarget


# --- INRIA Research Standard: Bimanual State Monitor ---
# Live data extraction is aligned with static_plotter.py:
#   - QpTarget on /qp/target_state/{left,right} is used as the latest reference.
#   - QpState on /qp_debug/ee_real is used as the real EE state.
#   - /qp_debug/slack_scalar is used for left/right pos/rot slack values.
#   - CBF Lagrange multipliers are plotted as the norm of the full multiplier vector.


class TriagoDashboard(Node):
    def __init__(self):
        super().__init__(
            'triago_dashboard',
            parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)],
        )

        self.history_len = 500
        self.window = 10.0

        self.left_joints = [f'arm_left_{i}_joint' for i in range(1, 8)]
        self.right_joints = [f'arm_right_{i}_joint' for i in range(1, 8)]
        self.all_joints = self.left_joints + self.right_joints

        # Joint state buffers. Each joint has its own time buffer to avoid size mismatch.
        self.time_joint = {name: deque(maxlen=self.history_len) for name in self.all_joints}
        self.q_buffers = {name: deque(maxlen=self.history_len) for name in self.all_joints}
        self.dq_buffers = {name: deque(maxlen=self.history_len) for name in self.all_joints}
        self.u_cmd_buffers = {name: deque(maxlen=self.history_len) for name in self.all_joints}

        self.prev_q = {name: None for name in self.all_joints}
        self.prev_vel = {name: None for name in self.all_joints}
        self.prev_t = {name: None for name in self.all_joints}

        # QP safety buffers.
        self.slack_scalar_time = deque(maxlen=self.history_len)
        self.slack_scalar_l_pos = deque(maxlen=self.history_len)
        self.slack_scalar_l_rot = deque(maxlen=self.history_len)
        self.slack_scalar_r_pos = deque(maxlen=self.history_len)
        self.slack_scalar_r_rot = deque(maxlen=self.history_len)

        self.cbf_time = deque(maxlen=self.history_len)
        self.cbf_val = deque(maxlen=self.history_len)

        self.lagrange_cbf_time = deque(maxlen=self.history_len)
        self.lagrange_joints_time = deque(maxlen=self.history_len)
        self.lagrange_cbf = deque(maxlen=self.history_len)
        self.lagrange_left = {name: deque(maxlen=self.history_len) for name in self.left_joints}
        self.lagrange_right = {name: deque(maxlen=self.history_len) for name in self.right_joints}

        # Task-space buffers.
        self.traj_time = deque(maxlen=self.history_len)
        self.pos_ref_r = {'x': deque(maxlen=self.history_len), 'y': deque(maxlen=self.history_len), 'z': deque(maxlen=self.history_len)}
        self.pos_real_r = {'x': deque(maxlen=self.history_len), 'y': deque(maxlen=self.history_len), 'z': deque(maxlen=self.history_len)}
        self.pos_ref_l = {'x': deque(maxlen=self.history_len), 'y': deque(maxlen=self.history_len), 'z': deque(maxlen=self.history_len)}
        self.pos_real_l = {'x': deque(maxlen=self.history_len), 'y': deque(maxlen=self.history_len), 'z': deque(maxlen=self.history_len)}

        self.err_time = deque(maxlen=self.history_len)
        self.err_pos_r = deque(maxlen=self.history_len)
        self.err_pos_l = deque(maxlen=self.history_len)
        self.err_vel_r = deque(maxlen=self.history_len)
        self.err_vel_l = deque(maxlen=self.history_len)

        # Frequency buffers are intentionally kept commented out. Re-enable when needed.
        # self.freq_qp = deque(maxlen=self.history_len)
        # self.freq_cbf = deque(maxlen=self.history_len)
        # self.freq_qp_time = deque(maxlen=self.history_len)
        # self.freq_cbf_time = deque(maxlen=self.history_len)

        self.latest_ref_r = None
        self.latest_ref_l = None
        self.first_msg_time = None

        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # Reference targets, matching static_plotter.py.
        self.create_subscription(QpTarget, '/qp/target_state/right', self.target_right_callback, 10)
        self.create_subscription(QpTarget, '/qp/target_state/left', self.target_left_callback, 10)

        # Safety and Lagrange data, matching static_plotter.py.
        self.create_subscription(Float64MultiArray, '/qp_debug/slack_scalar', self.slack_scalar_callback, qos_profile)
        self.create_subscription(Float64MultiArray, '/qp_debug/lagrange_cbf_multipliers', self.lagrange_cbf_callback, qos_profile)
        self.create_subscription(Float64MultiArray, '/qp_debug/lagrange_joints_multipliers', self.lagrange_joints_callback, qos_profile)
        self.create_subscription(Float64, '/triago/cbf_val', self.cbf_callback, qos_profile)

        # Real EE state, matching static_plotter.py.
        self.create_subscription(QpState, '/qp_debug/ee_real', self.cb_real, qos_profile)

        # Joint states and QP commands.
        self.create_subscription(Float64MultiArray, '/arm_left_joint_space_controller_vel/joint_velocity_cmd', self.cmd_left_callback, qos_profile)
        self.create_subscription(Float64MultiArray, '/arm_right_joint_space_controller_vel/joint_velocity_cmd', self.cmd_right_callback, qos_profile)
        self.create_subscription(JointState, '/joint_states', self.listener_callback, qos_profile)

        # Frequency window/subscribers are intentionally commented out.
        # self.create_subscription(Float64, '/qp_debug/freq_qp', self.freq_qp_callback, qos_profile)
        # self.create_subscription(Float64, '/triago/freq_cbf', self.freq_cbf_callback, qos_profile)

        self.get_logger().info('Dashboard Initialized. Waiting for live QP safety and EE streams...')

    def get_time(self):
        now = self.get_clock().now().nanoseconds / 1e9
        if self.first_msg_time is None:
            self.first_msg_time = now
        return now - self.first_msg_time

    def target_right_callback(self, msg: QpTarget):
        self.latest_ref_r = msg

    def target_left_callback(self, msg: QpTarget):
        self.latest_ref_l = msg

    def cb_real(self, msg: QpState):
        t = self.get_time()
        real = msg
        self.traj_time.append(t)
        self.err_time.append(t)

        def append_xyz(buffers, vec):
            buffers['x'].append(vec[0])
            buffers['y'].append(vec[1])
            buffers['z'].append(vec[2])

        real_pos_r = np.array([
            real.ee_pose_right.position.x,
            real.ee_pose_right.position.y,
            real.ee_pose_right.position.z,
        ])
        real_vel_r = np.array([
            real.ee_twist_right.linear.x,
            real.ee_twist_right.linear.y,
            real.ee_twist_right.linear.z,
        ])
        append_xyz(self.pos_real_r, real_pos_r)

        if self.latest_ref_r is not None:
            ref = self.latest_ref_r
            ref_pos_r = np.array([ref.pose.position.x, ref.pose.position.y, ref.pose.position.z])
            ref_vel_r = np.array([ref.twist.linear.x, ref.twist.linear.y, ref.twist.linear.z])
            append_xyz(self.pos_ref_r, ref_pos_r)
            self.err_pos_r.append(np.linalg.norm(real_pos_r - ref_pos_r))
            self.err_vel_r.append(np.linalg.norm(real_vel_r - ref_vel_r))
        else:
            append_xyz(self.pos_ref_r, real_pos_r)
            self.err_pos_r.append(0.0)
            self.err_vel_r.append(0.0)

        real_pos_l = np.array([
            real.ee_pose_left.position.x,
            real.ee_pose_left.position.y,
            real.ee_pose_left.position.z,
        ])
        real_vel_l = np.array([
            real.ee_twist_left.linear.x,
            real.ee_twist_left.linear.y,
            real.ee_twist_left.linear.z,
        ])
        append_xyz(self.pos_real_l, real_pos_l)

        if self.latest_ref_l is not None:
            ref = self.latest_ref_l
            ref_pos_l = np.array([ref.pose.position.x, ref.pose.position.y, ref.pose.position.z])
            ref_vel_l = np.array([ref.twist.linear.x, ref.twist.linear.y, ref.twist.linear.z])
            append_xyz(self.pos_ref_l, ref_pos_l)
            self.err_pos_l.append(np.linalg.norm(real_pos_l - ref_pos_l))
            self.err_vel_l.append(np.linalg.norm(real_vel_l - ref_vel_l))
        else:
            append_xyz(self.pos_ref_l, real_pos_l)
            self.err_pos_l.append(0.0)
            self.err_vel_l.append(0.0)

    def slack_scalar_callback(self, msg: Float64MultiArray):
        if len(msg.data) < 4:
            self.get_logger().warning_once('/qp_debug/slack_scalar expected 4 values: L pos, L rot, R pos, R rot')
            return
        self.slack_scalar_time.append(self.get_time())
        self.slack_scalar_l_pos.append(msg.data[0])
        self.slack_scalar_l_rot.append(msg.data[1])
        self.slack_scalar_r_pos.append(msg.data[2])
        self.slack_scalar_r_rot.append(msg.data[3])

    def cbf_callback(self, msg: Float64):
        self.cbf_time.append(self.get_time())
        self.cbf_val.append(msg.data)

    def lagrange_cbf_callback(self, msg: Float64MultiArray):
        self.lagrange_cbf_time.append(self.get_time())
        self.lagrange_cbf.append(float(np.linalg.norm(msg.data)))

    def lagrange_joints_callback(self, msg: Float64MultiArray):
        self.lagrange_joints_time.append(self.get_time())
        if len(msg.data) >= 21:
            for i, j in enumerate(self.left_joints):
                self.lagrange_left[j].append(msg.data[7 + i])
            for i, j in enumerate(self.right_joints):
                self.lagrange_right[j].append(msg.data[14 + i])

    def listener_callback(self, msg: JointState):
        t = self.get_time()
        name_to_idx = {name: i for i, name in enumerate(msg.name)}

        for j in self.all_joints:
            if j not in name_to_idx:
                continue
            idx = name_to_idx[j]
            pos = msg.position[idx] if idx < len(msg.position) else 0.0

            vel = 0.0
            if self.prev_q[j] is not None and self.prev_t[j] is not None:
                dt = t - self.prev_t[j]
                if dt > 1e-6:
                    vel_raw = (pos - self.prev_q[j]) / dt
                    if self.prev_vel[j] is not None:
                        alpha = 0.4
                        vel = alpha * vel_raw + (1.0 - alpha) * self.prev_vel[j]
                    else:
                        vel = vel_raw

            self.prev_q[j] = pos
            self.prev_vel[j] = vel
            self.prev_t[j] = t

            self.time_joint[j].append(t)
            self.q_buffers[j].append(pos)
            self.dq_buffers[j].append(vel)

    def cmd_left_callback(self, msg: Float64MultiArray):
        t = self.get_time()
        for i, j in enumerate(self.left_joints):
            if i < len(msg.data):
                self.u_cmd_buffers[j].append((t, msg.data[i]))

    def cmd_right_callback(self, msg: Float64MultiArray):
        t = self.get_time()
        for i, j in enumerate(self.right_joints):
            if i < len(msg.data):
                self.u_cmd_buffers[j].append((t, msg.data[i]))

    # Frequency callbacks are intentionally commented out with the frequency window.
    # def freq_qp_callback(self, msg: Float64):
    #     self.freq_qp_time.append(self.get_time())
    #     self.freq_qp.append(msg.data)
    #
    # def freq_cbf_callback(self, msg: Float64):
    #     self.freq_cbf_time.append(self.get_time())
    #     self.freq_cbf.append(msg.data)


def ros_thread_entry(node):
    try:
        rclpy.spin(node)
    except Exception as exc:
        node.get_logger().error(f'ROS spin stopped: {exc}')


def _set_sliding_axis(ax, latest_t, window):
    ax.set_xlim(max(0.0, latest_t - window), latest_t + 0.1)
    ax.relim()
    ax.autoscale_view(scalex=False, scaley=True)


def _set_line_from_deques(line, t_deque, y_deque, artists):
    t = list(t_deque)
    y = list(y_deque)
    m = min(len(t), len(y))
    if m > 0:
        line.set_data(t[:m], y[:m])
        artists.append(line)
    return t[:m], y[:m]


def update_plot(frame, node, lines_map, ax_joints, ax_safe, ax_error, fig2, fig3, fig5):
    artists = []
    window = node.window

    # --- WINDOW 1: JOINTS ---
    for j in node.all_joints:
        t = list(node.time_joint[j])
        if not t:
            continue

        _set_line_from_deques(lines_map[j + '_pos'], node.time_joint[j], node.q_buffers[j], artists)
        _set_line_from_deques(lines_map[j + '_vel'], node.time_joint[j], node.dq_buffers[j], artists)

        cmd = list(node.u_cmd_buffers[j])
        if cmd:
            t_cmd, y_cmd = zip(*cmd)
            lines_map[j + '_cmd'].set_data(t_cmd, y_cmd)
            artists.append(lines_map[j + '_cmd'])

    latest_joint_t = max((node.time_joint[j][-1] for j in node.all_joints if node.time_joint[j]), default=None)
    if latest_joint_t is not None:
        for ax in ax_joints.flatten():
            _set_sliding_axis(ax, latest_joint_t, window)

    # --- WINDOW 2: QP SAFETY, CBF, LAGRANGE ---
    if node.slack_scalar_time:
        t_s = list(node.slack_scalar_time)
        for key, buf in [
            ('slack_l_pos', node.slack_scalar_l_pos),
            ('slack_l_rot', node.slack_scalar_l_rot),
            ('slack_r_pos', node.slack_scalar_r_pos),
            ('slack_r_rot', node.slack_scalar_r_rot),
        ]:
            _set_line_from_deques(lines_map[key], node.slack_scalar_time, buf, artists)
        _set_sliding_axis(ax_safe[0], t_s[-1], window)

    if node.cbf_time:
        t_c, y_c = _set_line_from_deques(lines_map['cbf'], node.cbf_time, node.cbf_val, artists)
        if t_c:
            _set_sliding_axis(ax_safe[1], t_c[-1], window)
            # fill_between has no set_data(); redraw the violation region each frame.
            old_fill = lines_map.get('cbf_violation_fill')
            if old_fill is not None:
                old_fill.remove()
            t_arr = np.array(t_c)
            y_arr = np.array(y_c)
            lines_map['cbf_violation_fill'] = ax_safe[1].fill_between(
                t_arr, y_arr, 0, where=(y_arr < 0),
                color='red', alpha=0.3, interpolate=True,
            )

    if node.lagrange_cbf_time:
        t_l, _ = _set_line_from_deques(lines_map['lag_cbf'], node.lagrange_cbf_time, node.lagrange_cbf, artists)
        if t_l:
            _set_sliding_axis(ax_safe[2], t_l[-1], window)

    if node.lagrange_joints_time:
        latest_lag_t = node.lagrange_joints_time[-1]
        for arm_joints, arm_buf, ax_idx in [
            (node.left_joints, node.lagrange_left, 3),
            (node.right_joints, node.lagrange_right, 4),
        ]:
            for j in arm_joints:
                _set_line_from_deques(lines_map[j + '_lag'], node.lagrange_joints_time, arm_buf[j], artists)
            _set_sliding_axis(ax_safe[ax_idx], latest_lag_t, window)

    fig2.canvas.draw_idle()

    # --- WINDOW 3: CARTESIAN ERROR NORMS ---
    if node.err_time:
        for key, buf in [
            ('err_pos_r', node.err_pos_r),
            ('err_pos_l', node.err_pos_l),
            ('err_vel_r', node.err_vel_r),
            ('err_vel_l', node.err_vel_l),
        ]:
            _set_line_from_deques(lines_map[key], node.err_time, buf, artists)

        latest_err_t = node.err_time[-1]
        for ax in ax_error:
            _set_sliding_axis(ax, latest_err_t, window)
        fig3.canvas.draw_idle()

    ## --- WINDOW 4: COMPUTATION FREQUENCIES ---
    # Frequency window intentionally commented out.
    # if node.freq_qp_time:
    #     _set_line_from_deques(lines_map['freq_qp'], node.freq_qp_time, node.freq_qp, artists)
    # if node.freq_cbf_time:
    #     _set_line_from_deques(lines_map['freq_cbf'], node.freq_cbf_time, node.freq_cbf, artists)

    # --- WINDOW 5: 3D TRAJECTORY ---
    if node.traj_time:
        def update_3d_line(key, buffer_set):
            x = list(buffer_set['x'])
            y = list(buffer_set['y'])
            z = list(buffer_set['z'])
            lines_map[key].set_data(x, y)
            lines_map[key].set_3d_properties(z)
            artists.append(lines_map[key])

        update_3d_line('traj_ref_r', node.pos_ref_r)
        update_3d_line('traj_real_r', node.pos_real_r)
        update_3d_line('traj_ref_l', node.pos_ref_l)
        update_3d_line('traj_real_l', node.pos_real_l)
        fig5.canvas.draw_idle()

    return artists


def main(args=None):
    rclpy.init(args=args)
    node = TriagoDashboard()
    node.set_parameters([rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)])

    spinner = threading.Thread(target=ros_thread_entry, args=(node,), daemon=True)
    spinner.start()

    lines_map = {}
    colors = plt.cm.jet(np.linspace(0, 1, 7))

    # --- WINDOW 1: JOINTS ---
    fig1, axs1 = plt.subplots(2, 2, figsize=(12, 8))
    fig1.suptitle('Bimanual State: $q$, $\\dot{q}$ and $u_{cmd}$', fontsize=14)
    axs1[0, 0].set_title('Left Joint Position')
    axs1[0, 1].set_title('Right Joint Position')
    axs1[1, 0].set_title('Left Joint Velocity')
    axs1[1, 1].set_title('Right Joint Velocity')

    def setup_ax(ax, joints, suffix, is_vel):
        ax.grid(True)
        if is_vel:
            ax.set_xlabel('Time [s]')
        for i, j in enumerate(joints):
            line, = ax.plot([], [], color=colors[i])
            lines_map[j + suffix] = line
            if is_vel:
                cmd_line, = ax.plot([], [], color=colors[i], linestyle='--', alpha=0.5, linewidth=2)
                lines_map[j + '_cmd'] = cmd_line

    setup_ax(axs1[0, 0], node.left_joints, '_pos', False)
    setup_ax(axs1[1, 0], node.left_joints, '_vel', True)
    setup_ax(axs1[0, 1], node.right_joints, '_pos', False)
    setup_ax(axs1[1, 1], node.right_joints, '_vel', True)

    joint_legend_lines = [Line2D([0], [0], color=colors[i], lw=2) for i in range(7)]
    joint_legend_labels = [f'Joint {i + 1}' for i in range(7)]
    style_legend_lines = [
        Line2D([0], [0], color='black', linestyle='-', lw=1.5),
        Line2D([0], [0], color='black', linestyle='--', alpha=0.6, lw=2),
    ]
    fig1.subplots_adjust(right=0.85, hspace=0.3)
    fig1.legend(joint_legend_lines, joint_legend_labels, loc='upper left', title='Joints', borderaxespad=0.5)
    fig1.legend(style_legend_lines, ['Actual State', r'QP Cmd ($u_{cmd}$)'], loc='center left', title='Line Styles', borderaxespad=0.5)

    # --- WINDOW 2: QP SAFETY & LAGRANGE ---
    fig2, axs2 = plt.subplots(5, 1, figsize=(8, 12), sharex=True)
    fig2.suptitle('QP Safety, Relaxation & Lagrange Multipliers')
    for ax in axs2:
        ax.grid(True)

    l_sl_lp, = axs2[0].plot([], [], 'b-', label=r'$\delta_{Left,Pos}$')
    l_sl_lr, = axs2[0].plot([], [], 'b--', label=r'$\delta_{Left,Rot}$')
    l_sl_rp, = axs2[0].plot([], [], 'r-', label=r'$\delta_{Right,Pos}$')
    l_sl_rr, = axs2[0].plot([], [], 'r--', label=r'$\delta_{Right,Rot}$')
    axs2[0].set_ylabel('Slack')
    axs2[0].legend(loc='upper right')
    lines_map.update({
        'slack_l_pos': l_sl_lp,
        'slack_l_rot': l_sl_lr,
        'slack_r_pos': l_sl_rp,
        'slack_r_rot': l_sl_rr,
    })

    l_cbf, = axs2[1].plot([], [], 'g-', label='CBF Value')
    axs2[1].axhline(y=0, color='r', linestyle=':')
    axs2[1].set_ylabel('CBF Bounds')
    lines_map['cbf'] = l_cbf
    lines_map['cbf_violation_fill'] = None
    cbf_violation_patch = Patch(color='red', alpha=0.3, label='Violation ($h<0$)')
    axs2[1].legend(handles=[l_cbf, cbf_violation_patch], loc='upper right')

    l_lag_cbf, = axs2[2].plot([], [], 'm-', label=r'$\|\lambda_{CBF}\|$')
    axs2[2].axhline(y=0, color='r', linestyle=':')
    axs2[2].set_title('Lagrangian Constraints', fontsize=9, pad=3)
    axs2[2].set_ylabel(r'$\lambda_{CBF}$')
    axs2[2].legend(loc='upper right')
    lines_map['lag_cbf'] = l_lag_cbf

    axs2[3].set_ylabel(r'$\lambda_{LEFT}$')
    axs2[3].set_title('Left Arm Box Constraints', fontsize=9, pad=3)
    axs2[4].set_ylabel(r'$\lambda_{RIGHT}$')
    axs2[4].set_title('Right Arm Box Constraints', fontsize=9, pad=3)
    axs2[4].set_xlabel('Time [s]')

    for i, j in enumerate(node.left_joints):
        line, = axs2[3].plot([], [], color=colors[i])
        lines_map[j + '_lag'] = line
    for i, j in enumerate(node.right_joints):
        line, = axs2[4].plot([], [], color=colors[i])
        lines_map[j + '_lag'] = line
    axs2[3].legend(joint_legend_lines, joint_legend_labels, loc='center left', bbox_to_anchor=(1, -0.2), fontsize='x-small')

    # --- WINDOW 3: CARTESIAN ERROR NORMS ---
    fig3, axs3 = plt.subplots(2, 1, figsize=(6, 6), sharex=True)
    fig3.suptitle('Task Space Cartesian Error Norm')
    l_epr, = axs3[0].plot([], [], 'r-', label=r'$e_{Right}$')
    l_epl, = axs3[0].plot([], [], 'b-', label=r'$e_{Left}$')
    axs3[0].set_ylabel('Error [m]')
    axs3[0].grid(True)
    axs3[0].legend()
    lines_map['err_pos_r'] = l_epr
    lines_map['err_pos_l'] = l_epl

    l_evr, = axs3[1].plot([], [], 'r--', label=r'$\dot{e}_{Right}$')
    l_evl, = axs3[1].plot([], [], 'b--', label=r'$\dot{e}_{Left}$')
    axs3[1].set_ylabel('Error [m/s]')
    axs3[1].set_xlabel('Time [s]')
    axs3[1].grid(True)
    axs3[1].legend()
    lines_map['err_vel_r'] = l_evr
    lines_map['err_vel_l'] = l_evl

    # --- WINDOW 4: COMPUTATION FREQUENCIES ---
    # Frequency window intentionally commented out, not removed.
    # fig4, ax4 = plt.subplots(2, 1, figsize=(6, 6))
    # fig4.suptitle('Real-Time Performance')
    # l_freq_qp, = ax4[0].plot([], [], 'b-', label='QP Controller (Hz)')
    # l_freq_cbf, = ax4[1].plot([], [], 'g-', label='CBF Constructor (Hz)')
    # ax4[0].set_ylabel('Frequency [Hz]'); ax4[0].grid(True); ax4[0].legend()
    # ax4[1].set_ylabel('Frequency [Hz]'); ax4[1].set_xlabel('Time [s]'); ax4[1].grid(True); ax4[1].legend()
    # lines_map.update({'freq_qp': l_freq_qp, 'freq_cbf': l_freq_cbf})

    # --- WINDOW 5: 3D TRAJECTORY ---
    fig5 = plt.figure(figsize=(8, 8))
    ax5 = fig5.add_subplot(111, projection='3d')
    fig5.suptitle('Bimanual 3D Task Space Trajectories')
    l_ref_r, = ax5.plot([], [], [], 'r--', label='Ref Right', alpha=0.6)
    l_real_r, = ax5.plot([], [], [], 'r-', label='Real Right', linewidth=2)
    l_ref_l, = ax5.plot([], [], [], 'b--', label='Ref Left', alpha=0.6)
    l_real_l, = ax5.plot([], [], [], 'b-', label='Real Left', linewidth=2)
    lines_map.update({
        'traj_ref_r': l_ref_r,
        'traj_real_r': l_real_r,
        'traj_ref_l': l_ref_l,
        'traj_real_l': l_real_l,
    })
    ax5.set_xlim(-1.0, 1.0)
    ax5.set_ylim(-1.0, 1.0)
    ax5.set_zlim(0.0, 1.0)
    ax5.set_xlabel('X [m]')
    ax5.set_ylabel('Y [m]')
    ax5.set_zlabel('Z [m]')
    ax5.legend()

    ani = FuncAnimation(fig1, update_plot, fargs=(node, lines_map, axs1, axs2, axs3, fig2, fig3, fig5), interval=100)
    # Keep a reference so matplotlib does not garbage-collect the animation.
    fig1._triago_animation = ani

    plt.show()

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
