#!/usr/bin/env python3

import os
from datetime import datetime
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from std_msgs.msg import Float64MultiArray
from sensor_msgs.msg import JointState
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

class HeadExperimentLogger(Node):
    def __init__(self):
        super().__init__('head_experiment_logger',parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        
        # 1. Experiment Configuration
        self.total_duration = 10.0  # [s] Total recording time
        
        # Focus strictly on the Head
        self.head_joints = [f'arm_head_{i}_joint' for i in range(1, 8)]
        
        self.reset_buffers()
        
        # 2. State Machine Variables
        self.is_recording = False
        self.start_time = None
        self.stop_timer = None
        
        qos_profile = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10)
        
        # 3. Trigger Subscriber (Starts recording when the arms get a target)
        self.create_subscription(Float64MultiArray, '/qp/target_state/left', self.trigger_callback, 10)
        self.create_subscription(Float64MultiArray, '/qp/target_state/right', self.trigger_callback, 10)

        # 4. Head-Specific Data Subscribers
        self.create_subscription(Float64MultiArray, '/qp/cbf_vision_constraint', self.vision_cbf_callback, qos_profile) 
        self.create_subscription(Float64MultiArray, '/qp_debug/slack_vision', self.slack_vision_callback, qos_profile)
        self.create_subscription(Float64MultiArray, '/qp_debug/lagrange_joints_multipliers', self.lagrange_joints_callback, qos_profile)
        self.create_subscription(Float64MultiArray, '/qp_debug/lagrange_vision_multipliers', self.lagrange_vision_callback, qos_profile)
        self.create_subscription(Float64MultiArray, '/arm_head_joint_space_controller_vel/joint_velocity_cmd', self.cmd_head_callback, qos_profile)
        self.create_subscription(JointState, '/joint_states', self.listener_callback, qos_profile)

        self.get_logger().info(f'Head Plotter Ready. Waiting for Target to record {self.total_duration}s...')

    def reset_buffers(self):
        self.data = {
            'time_joint': [], 
            'q': {j: [] for j in self.head_joints}, 
            'dq': {j: [] for j in self.head_joints}, 
            'u_cmd': {j: [] for j in self.head_joints},
            'time_slack': [], 'slack': {'left': [], 'right': []},
            'time_vis_cbf': [], 'vis_cbf': {'left': [], 'right': []}, # <-- New Buffers
            'time_lag_vision': [], 'lag_vision': {'left': [], 'right': []},
            'time_lag_joints': [], 'lag_head': {j: [] for j in self.head_joints}
        }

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
        # <-- New callback to track the bounds
        if self.is_recording:
            self.data['time_vis_cbf'].append(self.get_time())
            self.data['vis_cbf']['left'].append(msg.data[0])  # <-- Using the CBF value directly for better interpretability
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
        if not self.is_recording: return
        name_to_idx = {name: i for i, name in enumerate(msg.name)}
        if not all(j in name_to_idx for j in self.head_joints): return
        
        self.data['time_joint'].append(self.get_time())
        has_vel = len(msg.velocity) == len(msg.position)
        for j in self.head_joints:
            idx = name_to_idx[j]
            self.data['q'][j].append(msg.position[idx])
            self.data['dq'][j].append(msg.velocity[idx] if has_vel else 0.0)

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

        t_j = self.data['time_joint']
        for i, j in enumerate(self.head_joints):
            axs1[0].plot(t_j, self.data['q'][j], color=colors[i], label=f'J{i+1}')
            axs1[1].plot(t_j, self.data['dq'][j], color=colors[i])
            t_c, y_c = get_cmd_xy(j)
            axs1[1].plot(t_c, y_c, color=colors[i], linestyle='--', alpha=0.6, linewidth=2)

        axs1[0].grid(True); axs1[1].grid(True)
        axs1[0].legend(loc='center left', bbox_to_anchor=(1, 0.5))

        # 2. OPTIMIZATION METRICS
        fig2, axs2 = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
        fig2.suptitle('QP Internal State: Vision CBF Evaluation', fontsize=14)

        labels = ['left', 'right']
        
        # Top: Vision Lagrangian Multipliers
        # for i, label in enumerate(labels):
        #     if self.data['lag_vision'][label]:
        #         axs2[0].plot(self.data['time_lag_vision'], self.data['lag_vision'][label], color=colors[i*4], lw=2, label=label)
        # axs2[0].set_ylabel('Lagrangian Value ($\lambda$)')
        # axs2[0].set_title('Lagrangian Vision Constraint (If > 0, solver is at the boundary of the FOV)')
        # axs2[0].legend(loc='center left', bbox_to_anchor=(1, 0.5))
        
        for i, label in enumerate(labels):
            if self.data['lag_vision'][label]:
                axs2[0].plot(self.data['time_lag_vision'], self.data['lag_vision'][label], color=colors[i*4], lw=2, label=label)
        axs2[0].set_ylabel('Slack Value ($\delta$)')
        axs2[0].set_title('Slack Vision Constraint (If > 0, gripper point is out of FOV)')
        axs2[0].legend(loc='center left', bbox_to_anchor=(1, 0.5))
        
        # Middle: Vision CBF Bounds (NEW)
        for i, label in enumerate(labels):
            if self.data['time_vis_cbf']:
                axs2[1].plot(self.data['time_vis_cbf'], self.data['vis_cbf'][label], color=colors[i*4], lw=2, label=label)
        axs2[1].axhline(y=0, color='r', linestyle='--', linewidth=1.5)
        axs2[1].set_ylabel('Vision Boundary ($h_{vision}$)')
        axs2[1].set_title('Vision Constraint Bound (If h_{vision} < 0, hand is out of safe zone)')
        axs2[1].legend(loc='center left', bbox_to_anchor=(1, 0.5))
        

        # Bottom: Head Joint Box Constraints
        axs2[2].set_title('Head Joint Limits (If > 0, a joint is hitting physical speed/position limits)')
        axs2[2].set_ylabel('Joint Multiplier ($\lambda_{box}$)')
        axs2[2].set_xlabel('Time [s]')
        
        for i, j in enumerate(self.head_joints): 
            if self.data['lag_head'][j]:
                axs2[2].plot(self.data['time_lag_joints'], self.data['lag_head'][j], color=colors[i], label=f'J{i+1}')
        
        axs2[2].legend(loc='center left', bbox_to_anchor=(1, 0.5))
        for ax in axs2: ax.grid(True)

        # SAVE TO DISK
        save_dir = os.path.expanduser('~//exchange/ros2_ws/src/triago_dashboard/plot_results_vision')
        os.makedirs(save_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_dir = os.path.join(save_dir, f"head_debug_{timestamp}")
        os.makedirs(exp_dir, exist_ok=True)
        
        fig1.savefig(os.path.join(exp_dir, 'fig1_head_kinematics.pdf'), format='pdf', bbox_inches='tight')
        fig2.savefig(os.path.join(exp_dir, 'fig2_head_optimization.pdf'), format='pdf', bbox_inches='tight')
        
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