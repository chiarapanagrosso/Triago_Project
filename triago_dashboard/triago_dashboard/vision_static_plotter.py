#!/usr/bin/env python3

import os
from datetime import datetime
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from std_msgs.msg import Float64MultiArray
from geometry_msgs.msg import PoseStamped
from triago_qp_msgs.msg import QpState, QpTarget
from sensor_msgs.msg import JointState
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

# Error/slack use one accent color per quantity (position vs orientation),
# consistent across both panels. Position/orientation axes reuse the x=red,
# y=green, z=blue, quaternion w=black convention from static_plotter.py.
POS_COLOR = 'tab:blue'
ORI_COLOR = 'tab:purple'
AXIS_COLORS = {'x': 'r', 'y': 'g', 'z': 'b'}
QUAT_COLORS = {'w': 'k', 'x': 'r', 'y': 'g', 'z': 'b'}

class HeadExperimentLogger(Node):
    def __init__(self):
        super().__init__('head_experiment_logger',parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)])

        # 1. Experiment Configuration
        self.total_duration = 15.0  # [s] Total recording time
        self.declare_parameter('is_simulation', True)
        self.is_simulation = self.get_parameter('is_simulation').get_parameter_value().bool_value

        # Focus strictly on the Head
        self.head_joints = [f'arm_head_{i}_joint' for i in range(1, 8)]
        self._latest_head_target = None

        self.reset_buffers()
        
        # 2. State Machine Variables
        self.is_recording = False
        self.start_time = None
        self.stop_timer = None
        
        qos_profile = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10)
        
        # 3. Trigger Subscriber (Starts recording when the arms get a target)
        self.create_subscription(QpTarget, '/qp/target_state/right', self.trigger_callback, 10)
        self.create_subscription(QpTarget, '/qp/target_state/left', self.trigger_callback, 10)

        # 4. Head-Specific Data Subscribers
        self.create_subscription(Float64MultiArray, '/qp/cbf_vision_constraint', self.vision_cbf_callback, qos_profile) 
        self.create_subscription(Float64MultiArray, '/qp_debug/slack_vision', self.slack_vision_callback, qos_profile)
        self.create_subscription(Float64MultiArray, '/qp_debug/lagrange_joints_multipliers', self.lagrange_joints_callback, qos_profile)
        self.create_subscription(Float64MultiArray, '/qp_debug/lagrange_vision_multipliers', self.lagrange_vision_callback, qos_profile)
        self.create_subscription(Float64MultiArray, '/arm_head_joint_space_controller_vel/joint_velocity_cmd', self.cmd_head_callback, qos_profile)
        self.create_subscription(Float64MultiArray, '/qp_debug/head_tracking', self.head_tracking_callback, qos_profile)
        self.create_subscription(JointState, '/joint_states', self.listener_callback, qos_profile)
        # Actual head pose: same /qp_debug/ee_real topic and QpState.msg the arms use
        # (ee_pose_head/ee_twist_head), now populated by qp_controller.cpp.
        self.create_subscription(QpState, '/qp_debug/ee_real', self.cb_real, qos_profile)
        # Desired head pose: autonomous hand-gaze target (head looking at the
        # actively teleoperated hand), published by qp_controller.cpp. Only
        # populated while explorer-driven tracking is NOT active.
        self.create_subscription(PoseStamped, '/qp/head_tracking_hand/target', self._head_target_callback, 10)

        self.get_logger().info(f'Head Plotter Ready. Waiting for Target to record {self.total_duration}s...')

    def reset_buffers(self):
        self.data = {
            'time_joint': {j: [] for j in self.head_joints},
            'q': {j: [] for j in self.head_joints},
            'dq': {j: [] for j in self.head_joints}, 
            'u_cmd': {j: [] for j in self.head_joints},
            'time_slack': [], 'slack': {'left': [], 'right': []},
            'time_vis_cbf': [], 'vis_cbf': {'left': [], 'right': []},
            'time_lag_vision': [], 'lag_vision': {'left': [], 'right': []},
            'time_lag_joints': [], 'lag_head': {j: [] for j in self.head_joints},
            'time_head_track': [],
            'ht_pos_err': [], 'ht_ori_err': [],
            'ht_pos_slack': [], 'ht_ori_slack': [],
            'ht_active': [], 'ht_owns_head': [], 'ht_vision_cbf_active': [],
            'time_head_pose': [],
            'head_pos_actual': {'x': [], 'y': [], 'z': []},
            'head_pos_desired': {'x': [], 'y': [], 'z': []},
            'head_ori_actual': {'w': [], 'x': [], 'y': [], 'z': []},
            'head_ori_desired': {'w': [], 'x': [], 'y': [], 'z': []},
        }
        self.prev_q = {j: None for j in self.head_joints}
        self.prev_vel = {j: None for j in self.head_joints}
        self.prev_t = {j: None for j in self.head_joints}

    def get_time(self):
        if not self.is_recording: return 0.0
        return (self.get_clock().now().nanoseconds / 1e9) - self.start_time

    def trigger_callback(self, msg):
        if not self.is_recording:
            self.get_logger().info(f'Target Received! Starting recording for {self.total_duration} seconds...')
            self.reset_buffers()
            self.is_recording = True
            self.start_time = self.get_clock().now().nanoseconds / 1e9
            self.stop_timer = self.create_timer(self.total_duration, self.stop_recording)

    def stop_recording(self):
        self.get_logger().info('Recording Finished! Generating Plots...')
        self.is_recording = False
        if self.stop_timer: self.stop_timer.cancel()
        self.generate_and_save_plots()
        rclpy.shutdown()

    # --- CALLBACKS ---

    def vision_cbf_callback(self, msg):
        if self.is_recording:
            self.data['time_vis_cbf'].append(self.get_time())
            self.data['vis_cbf']['left'].append(msg.data[0]) 
            self.data['vis_cbf']['right'].append(msg.data[1])

    def lagrange_joints_callback(self, msg): 
        if not self.is_recording: return
        self.data['time_lag_joints'].append(self.get_time())
        if len(msg.data) > 7:
            for i, j in enumerate(self.head_joints): 
                self.data['lag_head'][j].append(msg.data[i])

    def slack_vision_callback(self, msg):
        if not self.is_recording: return
        self.data['time_slack'].append(self.get_time())
        if len(msg.data) > 1:
            self.data['slack']['left'].append(msg.data[0])
            self.data['slack']['right'].append(msg.data[1])

    def head_tracking_callback(self, msg):
        # Layout published by qp_controller.cpp / consumed by head_motion_manager.py:
        # [active, position_error_m, orientation_error_rad, position_slack,
        #  orientation_slack, explorer_owns_head, vision_cbf_active]
        if not self.is_recording: return
        if len(msg.data) < 7: return
        self.data['time_head_track'].append(self.get_time())
        self.data['ht_active'].append(msg.data[0])
        self.data['ht_pos_err'].append(msg.data[1])
        self.data['ht_ori_err'].append(msg.data[2])
        self.data['ht_pos_slack'].append(msg.data[3])
        self.data['ht_ori_slack'].append(msg.data[4])
        self.data['ht_owns_head'].append(msg.data[5])
        self.data['ht_vision_cbf_active'].append(msg.data[6])

    def _head_target_callback(self, msg):
        self._latest_head_target = msg

    def cb_real(self, msg: QpState):
        # Mirrors static_plotter.py's cb_real: real pose is always logged, desired
        # falls back to the real pose until the first target arrives.
        if not self.is_recording: return
        real = msg.ee_pose_head
        self.data['time_head_pose'].append(self.get_time())
        self.data['head_pos_actual']['x'].append(real.position.x)
        self.data['head_pos_actual']['y'].append(real.position.y)
        self.data['head_pos_actual']['z'].append(real.position.z)
        self.data['head_ori_actual']['w'].append(real.orientation.w)
        self.data['head_ori_actual']['x'].append(real.orientation.x)
        self.data['head_ori_actual']['y'].append(real.orientation.y)
        self.data['head_ori_actual']['z'].append(real.orientation.z)

        if self._latest_head_target is not None:
            desired = self._latest_head_target.pose
            self.data['head_pos_desired']['x'].append(desired.position.x)
            self.data['head_pos_desired']['y'].append(desired.position.y)
            self.data['head_pos_desired']['z'].append(desired.position.z)
            self.data['head_ori_desired']['w'].append(desired.orientation.w)
            self.data['head_ori_desired']['x'].append(desired.orientation.x)
            self.data['head_ori_desired']['y'].append(desired.orientation.y)
            self.data['head_ori_desired']['z'].append(desired.orientation.z)
        else:
            self.data['head_pos_desired']['x'].append(real.position.x)
            self.data['head_pos_desired']['y'].append(real.position.y)
            self.data['head_pos_desired']['z'].append(real.position.z)
            self.data['head_ori_desired']['w'].append(real.orientation.w)
            self.data['head_ori_desired']['x'].append(real.orientation.x)
            self.data['head_ori_desired']['y'].append(real.orientation.y)
            self.data['head_ori_desired']['z'].append(real.orientation.z)

    def lagrange_vision_callback(self, msg):
        if not self.is_recording: return
        self.data['time_lag_vision'].append(self.get_time())
        if len(msg.data) > 1:
            self.data['lag_vision']['left'].append(msg.data[0])
            self.data['lag_vision']['right'].append(msg.data[1])

    def cmd_head_callback(self, msg):
        if not self.is_recording: return
        for i, j in enumerate(self.head_joints): 
            self.data['u_cmd'][j].append((self.get_time(), msg.data[i]))

    def listener_callback(self, msg):
        # Mirrors static_plotter.py's listener_callback: in simulation /joint_states
        # velocity is unreliable for these joints, so it's finite-differenced from
        # position with the same low-pass smoothing (alpha=0.4) instead of trusted
        # directly. On the real robot msg.velocity is used as-is.
        if not self.is_recording: return
        name_to_idx = {name: i for i, name in enumerate(msg.name)}
        t_curr = self.get_time()

        for j in self.head_joints:
            if j not in name_to_idx:
                continue
            idx = name_to_idx[j]
            pos = msg.position[idx] if idx < len(msg.position) else 0.0

            if self.is_simulation:
                vel = 0.0
                if self.prev_q[j] is not None and self.prev_t[j] is not None:
                    dt = t_curr - self.prev_t[j]
                    if dt > 1e-6:
                        vel_raw = (pos - self.prev_q[j]) / dt
                        if self.prev_vel[j] is not None:
                            alpha = 0.4
                            vel = alpha * vel_raw + (1.0 - alpha) * self.prev_vel[j]
                        else:
                            vel = vel_raw
                    else:
                        vel = self.prev_vel[j] if self.prev_vel[j] is not None else 0.0
            else:
                vel = msg.velocity[idx] if idx < len(msg.velocity) else 0.0

            self.prev_q[j] = pos
            self.prev_vel[j] = vel
            self.prev_t[j] = t_curr

            self.data['time_joint'][j].append(t_curr)
            self.data['q'][j].append(pos)
            self.data['dq'][j].append(vel)

    # --- PLOTTING ---
    def generate_and_save_plots(self):
        colors = plt.cm.jet(np.linspace(0, 1, 7))
        
        def get_cmd_xy(joint_name):
            if not self.data['u_cmd'][joint_name]: return [], []
            t, y = zip(*self.data['u_cmd'][joint_name])
            return list(t), list(y)

        # 1. HEAD JOINTS KINEMATICS
        fig1, axs1 = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
        fig1.suptitle('Head State: Position ($q$) & Velocity ($\dot{q}$ vs $u_{cmd}$)', fontsize=14)
        axs1[0].set_ylabel('Position [rad]')
        axs1[1].set_ylabel('Velocity [rad/s]'); axs1[1].set_xlabel('Time [s]')

        for i, j in enumerate(self.head_joints):
            t_j = self.data['time_joint'][j]
            axs1[0].plot(t_j, self.data['q'][j], color=colors[i], label=f'J{i+1}')
            axs1[1].plot(t_j, self.data['dq'][j], color=colors[i])
            t_c, y_c = get_cmd_xy(j)
            axs1[1].plot(t_c, y_c, color=colors[i], linestyle='--', alpha=0.6, linewidth=2)

        axs1[0].grid(True); axs1[1].grid(True)
        axs1[0].legend(loc='center left', bbox_to_anchor=(1, 0.5))
        style_lines = [
            Line2D([0], [0], color='black', linestyle='-', lw=1.5),
            Line2D([0], [0], color='black', linestyle='--', alpha=0.6, lw=2),
        ]
        axs1[1].legend(style_lines, ['Measured $\\dot{q}$', 'QP Cmd ($u_{cmd}$)'], loc='center left', bbox_to_anchor=(1, 0.5))

        # 2. OPTIMIZATION METRICS
        fig2, axs2 = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
        fig2.suptitle('QP Internal State: Vision CBF Evaluation', fontsize=14)

        labels = ['left', 'right']
        arm_colors = {'left': 'b', 'right': 'r'}

        # Top: Vision Slack Variables (FIXED Buffer extraction)
        for label in labels:
            if self.data['slack'][label]:
                axs2[0].plot(self.data['time_slack'], self.data['slack'][label], color=arm_colors[label], lw=2, label=label)
        slack_t = np.asarray(self.data['time_slack'])
        for label in labels:
            slack_v = np.asarray(self.data['slack'][label])
            if slack_v.size == slack_t.size and slack_v.size:
                axs2[0].fill_between(
                    slack_t, slack_v, 0, where=(slack_v > 0),
                    color=arm_colors[label], alpha=0.2, interpolate=True,
                )
        axs2[0].axhline(y=0, color='gray', linestyle=':', linewidth=1)
        axs2[0].set_ylabel('Slack Value ($\delta$)')
        axs2[0].set_title('Slack Vision Constraint')
        fov_patch = Patch(color='gray', alpha=0.2, label='Out of FOV ($\delta>0$)')
        handles_0, labels_0 = axs2[0].get_legend_handles_labels()
        axs2[0].legend(handles_0 + [fov_patch], labels_0 + [fov_patch.get_label()], loc='center left', bbox_to_anchor=(1, 0.5))

        # Middle: Vision CBF Bounds
        for label in labels:
            if self.data['time_vis_cbf']:
                axs2[1].plot(self.data['time_vis_cbf'], self.data['vis_cbf'][label], color=arm_colors[label], lw=2, label=label)
        axs2[1].axhline(y=0, color='gray', linestyle=':', linewidth=1.5)
        vis_cbf_t = np.asarray(self.data['time_vis_cbf'])
        for label in labels:
            vis_cbf_v = np.asarray(self.data['vis_cbf'][label])
            if vis_cbf_v.size == vis_cbf_t.size and vis_cbf_v.size:
                axs2[1].fill_between(
                    vis_cbf_t, vis_cbf_v, 0, where=(vis_cbf_v < 0),
                    color=arm_colors[label], alpha=0.3, interpolate=True,
                )
        axs2[1].set_ylabel('Vision Boundary ($h_{vision}$)')
        axs2[1].set_title('Vision Constraint Bound')
        unsafe_patch = Patch(color='gray', alpha=0.3, label='Hand Unsafe ($h_{vision}<0$)')
        handles_1, labels_1 = axs2[1].get_legend_handles_labels()
        axs2[1].legend(handles_1 + [unsafe_patch], labels_1 + [unsafe_patch.get_label()], loc='center left', bbox_to_anchor=(1, 0.5))

        # Bottom: Head Joint Box Constraints
        axs2[2].set_title('Head Joint Box Constraints')
        axs2[2].set_ylabel('Joint Multiplier ($\lambda_{box}$)')
        axs2[2].set_xlabel('Time [s]')

        for i, j in enumerate(self.head_joints):
            if self.data['lag_head'][j]:
                axs2[2].plot(self.data['time_lag_joints'], self.data['lag_head'][j], color=colors[i], label=f'J{i+1}')

        axs2[2].legend(loc='center left', bbox_to_anchor=(1, 0.5))
        for ax in axs2: ax.grid(True)

        # 3. HEAD TRACKING PERFORMANCE (does the head converge on its target -- the hand?)
        fig3, axs3 = plt.subplots(4, 1, figsize=(10, 13), sharex=True,
                                   gridspec_kw={'height_ratios': [1.2, 1.0, 1.2, 1.2]})
        fig3.suptitle('Head Tracking Performance (QP soft head-tracking objective)', fontsize=14)

        t_ht = self.data['time_head_track']
        t_pose = self.data['time_head_pose']

        # Row 0: Cartesian + angular error to the head-tracking target (twin y-axis, different units)
        axs3[0].plot(t_ht, self.data['ht_pos_err'], color=POS_COLOR, linestyle='-', label='Position Error [m]')
        axs3[0].set_ylabel('Position Error [m]', color=POS_COLOR)
        axs3[0].tick_params(axis='y', colors=POS_COLOR)
        ax0_twin = axs3[0].twinx()
        ax0_twin.plot(t_ht, self.data['ht_ori_err'], color=ORI_COLOR, linestyle='--', label='Orientation Error [rad]')
        ax0_twin.set_ylabel('Orientation Error [rad]', color=ORI_COLOR)
        ax0_twin.tick_params(axis='y', colors=ORI_COLOR)
        axs3[0].set_title('Convergence to Head Target')
        lines_0, labels_0 = axs3[0].get_legend_handles_labels()
        lines_0t, labels_0t = ax0_twin.get_legend_handles_labels()
        axs3[0].legend(lines_0 + lines_0t, labels_0 + labels_0t, loc='upper right', fontsize='small')

        # Row 1: QP relaxation of the head-tracking CLF (same delta convention as arm slack plots),
        # same Position/Orientation color pair as the error panel above.
        axs3[1].plot(t_ht, self.data['ht_pos_slack'], color=POS_COLOR, linestyle='-', label=r'$\delta_{Pos}$')
        axs3[1].plot(t_ht, self.data['ht_ori_slack'], color=ORI_COLOR, linestyle='--', label=r'$\delta_{Rot}$')
        axs3[1].axhline(y=0, color='gray', linestyle=':', linewidth=1)
        axs3[1].set_ylabel('Slack ($\delta$)')
        axs3[1].set_title('Head-Tracking Relaxation')
        axs3[1].legend(loc='upper right', fontsize='small')

        # Row 2: Desired vs Actual head position, from /qp_debug/ee_real (ee_pose_head)
        # and /qp/head_tracking_hand/target (autonomous hand-gaze target) -- same
        # topic/message pattern used for the hands (solid = actual, dashed =
        # desired), same x=red/y=green/z=blue convention.
        for axis in ('x', 'y', 'z'):
            axs3[2].plot(t_pose, self.data['head_pos_actual'][axis], color=AXIS_COLORS[axis], linestyle='-',
                         label=f'{axis} (actual)')
            axs3[2].plot(t_pose, self.data['head_pos_desired'][axis], color=AXIS_COLORS[axis], linestyle='--',
                         alpha=0.7, label=f'{axis} (desired)')
        axs3[2].set_ylabel('Position [m]')
        axs3[2].set_title('Head Position: Actual vs Desired')
        axs3[2].legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize='small')

        # Row 3: Desired vs Actual head orientation (quaternion components)
        for comp in ('w', 'x', 'y', 'z'):
            axs3[3].plot(t_pose, self.data['head_ori_actual'][comp], color=QUAT_COLORS[comp], linestyle='-',
                         label=f'{comp} (actual)')
            axs3[3].plot(t_pose, self.data['head_ori_desired'][comp], color=QUAT_COLORS[comp], linestyle='--',
                         alpha=0.7, label=f'{comp} (desired)')
        axs3[3].set_ylabel('Quaternion [-]')
        axs3[3].set_title('Head Orientation: Actual vs Desired')
        axs3[3].set_xlabel('Time [s]')
        axs3[3].legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize='small')

        for ax in axs3: ax.grid(True)
        fig3.subplots_adjust(hspace=0.4, right=0.82)

        # SAVE TO DISK
        save_dir = os.path.expanduser('~/exchange/plot_results')
        os.makedirs(save_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_dir = os.path.join(save_dir, f"Vision_Head_exp_{timestamp}")
        os.makedirs(exp_dir, exist_ok=True)

        fig1.savefig(os.path.join(exp_dir, 'fig1_head_kinematics.pdf'), format='pdf', bbox_inches='tight')
        fig2.savefig(os.path.join(exp_dir, 'fig2_head_optimization.pdf'), format='pdf', bbox_inches='tight')
        fig3.savefig(os.path.join(exp_dir, 'fig3_head_tracking_performance.pdf'), format='pdf', bbox_inches='tight')

        self.get_logger().info(f'Plots saved to {exp_dir}')
        plt.show()

def main(args=None):
    rclpy.init(args=args)
    node = HeadExperimentLogger()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok(): rclpy.shutdown()

if __name__ == '__main__':
    main()