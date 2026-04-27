#!/usr/bin/env python3

import os
from datetime import datetime
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from triago_qp_msgs.msg import QpState, QpTarget
from std_msgs.msg import Float64MultiArray, Float64
from sensor_msgs.msg import JointState
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

# --- INRIA Research Standard: Offline Experiment Analyzer ---

class TriagoExperimentLogger(Node):
    def __init__(self):
        super().__init__('triago_experiment_logger')
        
        # 1. Experiment Configuration
        self.trajectory_duration = 0.0 # [s] Expected minimum jerk duration
        self.settling_duration = 10.0   # [s] Extra time for residual dynamics analysis
        self.total_duration = 0.0
        
        self.left_joints = [f'arm_left_{i}_joint' for i in range(1, 8)]
        self.right_joints = [f'arm_right_{i}_joint' for i in range(1, 8)]
        self.all_joints = self.left_joints + self.right_joints
        
        # 2. Data Structures (Lists for unlimited logging during the time window)
        self.reset_buffers()
        self.latest_ref_r = None
        self.latest_ref_l = None
        
        # 3. State Machine Variables
        self.is_recording = False
        self.start_time = None
        self.stop_timer = None
        
        # 4. QoS Profile
        qos_profile = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10)
        
        # 5. Trigger Subscribers
        self.create_subscription(QpTarget, '/qp/target_state/right', self.target_right_callback, 10)
        self.create_subscription(QpTarget, '/qp/target_state/left', self.target_left_callback, 10)

        # 6. Data Subscribers
        self.create_subscription(Float64, '/qp_debug/slack', self.slack_callback, qos_profile)
        self.create_subscription(Float64MultiArray, '/qp_debug/lagrange_cbf_multipliers', self.lagrange_cbf_callback, qos_profile)
        self.create_subscription(Float64MultiArray, '/qp_debug/lagrange_joints_multipliers', self.lagrange_joints_callback, qos_profile)
        #self.create_subscription(QpState, '/trajectory/reference_state', self.cb_ref, qos_profile)
        self.create_subscription(QpState, '/qp_debug/ee_real', self.cb_real, qos_profile)
        self.create_subscription(Float64, '/triago/cbf_val', self.cbf_callback, qos_profile)
        self.create_subscription(Float64MultiArray, '/arm_left_joint_space_controller_vel/joint_velocity_cmd', self.cmd_left_callback, qos_profile)
        self.create_subscription(Float64MultiArray, '/arm_right_joint_space_controller_vel/joint_velocity_cmd', self.cmd_right_callback, qos_profile)
        self.create_subscription(JointState, '/joint_states', self.listener_callback, qos_profile)
        self.create_subscription(Float64, '/qp_debug/freq_qp', self.freq_qp_callback, qos_profile)
        self.create_subscription(Float64, '/triago/freq_cbf', self.freq_cbf_callback, qos_profile)

        self.get_logger().info(f'Static Plotter Ready. Waiting for Target to record {self.total_duration}s...')

    def reset_buffers(self):
        """Clears all data lists to start a fresh recording."""
        self.data = {
            # FIX: Independent time arrays for each joint to prevent mismatch crashes
            'time_joint': {j: [] for j in self.all_joints}, 
            
            'q': {j: [] for j in self.all_joints}, 
            'dq': {j: [] for j in self.all_joints}, 
            'u_cmd': {j: [] for j in self.all_joints},
            'time_slack': [], 'slack': [],
            'time_cbf': [], 'cbf': [],
            'time_lag_cbf': [], 'lag_cbf': [], 
            'time_lag_joints': [], 
            'lag_l': {j: [] for j in self.left_joints}, 
            'lag_r': {j: [] for j in self.right_joints},
            'time_traj': [], 
            'err_pos_r': [], 'err_vel_r': [], 'err_pos_l': [], 'err_vel_l': [],
            'ref_pos_r_x': [], 'ref_pos_r_y': [], 'ref_pos_r_z': [], 
            'real_pos_r_x': [], 'real_pos_r_y': [], 'real_pos_r_z': [],
            'ref_pos_l_x': [], 'ref_pos_l_y': [], 'ref_pos_l_z': [], 
            'real_pos_l_x': [], 'real_pos_l_y': [], 'real_pos_l_z': [],
            'time_freq_qp': [], 'freq_qp': [],
            'time_freq_cbf': [], 'freq_cbf': []
        }
        self.prev_q = {j: None for j in self.all_joints}
        self.prev_vel = {j: None for j in self.all_joints}
        self.prev_t = {j: None for j in self.all_joints}
        

    def get_time(self):
        """Returns relative time since the start of the recording."""
        if not self.is_recording: return 0.0
        return (self.get_clock().now().nanoseconds / 1e9) - self.start_time
    
    def handle_recording_trigger(self, duration):
        """Handles dynamic timer starts and extensions based on the received duration."""
        if not self.is_recording:
            self.trajectory_duration = duration
            self.total_duration = self.trajectory_duration + self.settling_duration
            self.get_logger().info(f'Target Received! Starting recording for {self.total_duration:.2f}s (Traj: {duration:.2f}s + Settling: {self.settling_duration}s)...')
            self.reset_buffers()
            self.is_recording = True
            self.start_time = self.get_clock().now().nanoseconds / 1e9
            self.stop_timer = self.create_timer(self.total_duration, self.stop_recording)
        else:
            # Check if we need to extend the timer because the other arm has a longer duration
            if duration > self.trajectory_duration:
                self.trajectory_duration = duration
                new_total = self.trajectory_duration + self.settling_duration
                if new_total > self.total_duration:
                    self.total_duration = new_total
                    self.get_logger().info(f'Extended recording time to {self.total_duration:.2f}s due to longer trajectory.')
                    if self.stop_timer:
                        self.stop_timer.cancel()
                    remaining = self.total_duration - self.get_time()
                    if remaining > 0:
                        self.stop_timer = self.create_timer(remaining, self.stop_recording)

    # def trigger_callback(self, msg):
    #     """Starts the recording state machine."""
    #     if not self.is_recording:
    #         self.get_logger().info(f'Target Received! Starting recording for {self.total_duration} seconds...')
    #         self.reset_buffers()
    #         self.is_recording = True
    #         self.start_time = self.get_clock().now().nanoseconds / 1e9
    #         self.stop_timer = self.create_timer(self.total_duration, self.stop_recording)

    def target_right_callback(self, msg: QpTarget):
        self.latest_ref_r = msg
        self.handle_recording_trigger(msg.duration)

    def target_left_callback(self, msg: QpTarget):
        self.latest_ref_l = msg
        self.handle_recording_trigger(msg.duration)

    def stop_recording(self):
        """Stops the recording state machine and triggers plotting."""
        self.get_logger().info('Recording Finished! Generating Static Plots and saving to disk...')
        self.is_recording = False
        if self.stop_timer:
            self.stop_timer.cancel()
        
        self.generate_and_save_plots()
        rclpy.shutdown()

    # --- ROS 2 CALLBACKS ---
    # def cb_ref(self, msg: QpState):
    #     self.f = msg

    # def cb_real(self, msg: QpState):
    #     if not self.is_recording or self.latest_ref is None: return
    #     t = self.get_time()
    #     real = msg
    #     self.data['time_traj'].append(t)
        
    #     ref = self.latest_ref
        
    # # Extract Right Arm Poses and Velocities to Numpy arrays for math ops
    #     ref_pos_r = np.array([ref.ee_pose_right.position.x, ref.ee_pose_right.position.y, ref.ee_pose_right.position.z])
    #     real_pos_r = np.array([real.ee_pose_right.position.x, real.ee_pose_right.position.y, real.ee_pose_right.position.z])
        
    #     ref_vel_r = np.array([ref.ee_twist_right.linear.x, ref.ee_twist_right.linear.y, ref.ee_twist_right.linear.z])
    #     real_vel_r = np.array([real.ee_twist_right.linear.x, real.ee_twist_right.linear.y, real.ee_twist_right.linear.z])
        
    #     # Extract Left Arm Poses and Velocities
    #     ref_pos_l = np.array([ref.ee_pose_left.position.x, ref.ee_pose_left.position.y, ref.ee_pose_left.position.z])
    #     real_pos_l = np.array([real.ee_pose_left.position.x, real.ee_pose_left.position.y, real.ee_pose_left.position.z])
        
    #     ref_vel_l = np.array([ref.ee_twist_left.linear.x, ref.ee_twist_left.linear.y, ref.ee_twist_left.linear.z])
    #     real_vel_l = np.array([real.ee_twist_left.linear.x, real.ee_twist_left.linear.y, real.ee_twist_left.linear.z])

        
        
    #     self.data['ref_pos_r_x'].append(ref_pos_r[0]); self.data['ref_pos_r_y'].append(ref_pos_r[1]); self.data['ref_pos_r_z'].append(ref_pos_r[2])
    #     self.data['real_pos_r_x'].append(real_pos_r[0]); self.data['real_pos_r_y'].append(real_pos_r[1]); self.data['real_pos_r_z'].append(real_pos_r[2])
        
    #     self.data['ref_pos_l_x'].append(ref_pos_l[0]); self.data['ref_pos_l_y'].append(ref_pos_l[1]); self.data['ref_pos_l_z'].append(ref_pos_l[2])
    #     self.data['real_pos_l_x'].append(real_pos_l[0]); self.data['real_pos_l_y'].append(real_pos_l[1]); self.data['real_pos_l_z'].append(real_pos_l[2])
        
    #     self.data['err_pos_r'].append(np.linalg.norm(ref_pos_r - real_pos_r))
    #     self.data['err_vel_r'].append(np.linalg.norm(ref_vel_r - real_vel_r))
    #     self.data['err_pos_l'].append(np.linalg.norm(ref_pos_l - real_pos_l))
    #     self.data['err_vel_l'].append(np.linalg.norm(ref_vel_l - real_vel_l))

    def cb_real(self, msg: QpState):
        if not self.is_recording: return
        t = self.get_time()
        real = msg
        
        self.data['time_traj'].append(t)
        # --- Process Right Arm ---
        real_pos_r = np.array([real.ee_pose_right.position.x, real.ee_pose_right.position.y, real.ee_pose_right.position.z])
        real_vel_r = np.array([real.ee_twist_right.linear.x, real.ee_twist_right.linear.y, real.ee_twist_right.linear.z])
        self.data['real_pos_r_x'].append(real_pos_r[0]); self.data['real_pos_r_y'].append(real_pos_r[1]); self.data['real_pos_r_z'].append(real_pos_r[2])
        
        if self.latest_ref_r is not None:
            ref = self.latest_ref_r
            ref_pos_r = np.array([ref.pose.position.x, ref.pose.position.y, ref.pose.position.z])
            ref_vel_r = np.array([ref.twist.linear.x, ref.twist.linear.y, ref.twist.linear.z])
            
            self.data['ref_pos_r_x'].append(ref_pos_r[0]); self.data['ref_pos_r_y'].append(ref_pos_r[1]); self.data['ref_pos_r_z'].append(ref_pos_r[2])
            self.data['err_pos_r'].append(np.linalg.norm(ref_pos_r - real_pos_r))
            self.data['err_vel_r'].append(np.linalg.norm(ref_vel_r - real_vel_r))
        else:
            # If no target provided for right arm, align ref with real to avoid array size mismatches
            self.data['ref_pos_r_x'].append(real_pos_r[0]); self.data['ref_pos_r_y'].append(real_pos_r[1]); self.data['ref_pos_r_z'].append(real_pos_r[2])
            self.data['err_pos_r'].append(0.0)
            self.data['err_vel_r'].append(0.0)

        # --- Process Left Arm ---
        real_pos_l = np.array([real.ee_pose_left.position.x, real.ee_pose_left.position.y, real.ee_pose_left.position.z])
        real_vel_l = np.array([real.ee_twist_left.linear.x, real.ee_twist_left.linear.y, real.ee_twist_left.linear.z])
        self.data['real_pos_l_x'].append(real_pos_l[0]); self.data['real_pos_l_y'].append(real_pos_l[1]); self.data['real_pos_l_z'].append(real_pos_l[2])
        
        if self.latest_ref_l is not None:
            ref = self.latest_ref_l
            ref_pos_l = np.array([ref.pose.position.x, ref.pose.position.y, ref.pose.position.z])
            ref_vel_l = np.array([ref.twist.linear.x, ref.twist.linear.y, ref.twist.linear.z])
            
            self.data['ref_pos_l_x'].append(ref_pos_l[0]); self.data['ref_pos_l_y'].append(ref_pos_l[1]); self.data['ref_pos_l_z'].append(ref_pos_l[2])
            self.data['err_pos_l'].append(np.linalg.norm(ref_pos_l - real_pos_l))
            self.data['err_vel_l'].append(np.linalg.norm(ref_vel_l - real_vel_l))
        else:
            self.data['ref_pos_l_x'].append(real_pos_l[0]); self.data['ref_pos_l_y'].append(real_pos_l[1]); self.data['ref_pos_l_z'].append(real_pos_l[2])
            self.data['err_pos_l'].append(0.0)
            self.data['err_vel_l'].append(0.0)
    

    def slack_callback(self, msg):
        if self.is_recording: self.data['time_slack'].append(self.get_time()); self.data['slack'].append(msg.data)

    def cbf_callback(self, msg):
        if self.is_recording: self.data['time_cbf'].append(self.get_time()); self.data['cbf'].append(msg.data)

    def lagrange_cbf_callback(self, msg):
        if not self.is_recording: return
        self.data['time_lag_cbf'].append(self.get_time())
        # self.data['lag_cbf'].append(msg.data[0])
        # Append all received CBF, then plot the norm
        lag_cbgf_values = msg.data
        self.data['lag_cbf'].append(np.linalg.norm(lag_cbgf_values))

  

    def lagrange_joints_callback(self, msg):
        if not self.is_recording: return
        self.data['time_lag_joints'].append(self.get_time())
        if len(msg.data) >= 21: 
            for i, j in enumerate(self.left_joints): 
                self.data['lag_l'][j].append(msg.data[7+i])
            for i, j in enumerate(self.right_joints): 
                self.data['lag_r'][j].append(msg.data[14+i])

    def freq_qp_callback(self, msg):
        if self.is_recording: self.data['time_freq_qp'].append(self.get_time()); self.data['freq_qp'].append(msg.data)

    def freq_cbf_callback(self, msg):
        if self.is_recording: self.data['time_freq_cbf'].append(self.get_time()); self.data['freq_cbf'].append(msg.data)

    def cmd_left_callback(self, msg):
        if not self.is_recording: return
        for i, j in enumerate(self.left_joints): self.data['u_cmd'][j].append((self.get_time(), msg.data[i]))
    
    def cmd_right_callback(self, msg):
        if not self.is_recording: return
        for i, j in enumerate(self.right_joints): self.data['u_cmd'][j].append((self.get_time(), msg.data[i]))

    def listener_callback(self, msg):
        if not self.is_recording: return
        name_to_idx = {name: i for i, name in enumerate(msg.name)}
        t_curr = self.get_time()
        
        # Aggiorna solo i giunti effettivamente presenti nel messaggio ricevuto
        for j in self.all_joints:
            if j in name_to_idx:
                idx = name_to_idx[j]
                
                # Lettura diretta
                pos = msg.position[idx] if idx < len(msg.position) else 0.0
                # vel = msg.velocity[idx] if idx < len(msg.velocity) else 0.0
                
                # Compute Numerical Differentiation for velocity (dq/dt)
                vel = 0.0
                if self.prev_q[j] is not None and self.prev_t[j] is not None:
                    dt = t_curr - self.prev_t[j]
                    # Prevent division by zero if messages arrive with identical timestamps
                    if dt > 1e-6: 
                        vel_raw = (pos - self.prev_q[j]) / dt
                    if self.prev_vel[j] is not None:
                        # Simple low-pass filter to reduce noise in numerical differentiation
                        alpha = 0.4
                        vel = alpha * vel_raw + (1 - alpha) * self.prev_vel[j]
                    else:
                        vel = vel_raw
                
                # Update previous state memory for the next callback iteration
                self.prev_q[j] = pos
                self.prev_vel[j] = vel
                self.prev_t[j] = t_curr
                
                self.data['time_joint'][j].append(t_curr)
                self.data['q'][j].append(pos)
                self.data['dq'][j].append(vel)

    # --- PLOTTING AND SAVING LOGIC ---
    def generate_and_save_plots(self):
        colors = plt.cm.jet(np.linspace(0, 1, 7))
        
        def get_cmd_xy(joint_name):
            if not self.data['u_cmd'][joint_name]: return [], []
            t, y = zip(*self.data['u_cmd'][joint_name])
            return list(t), list(y)

        # =======================================================
        # WINDOW 1: JOINTS
        # =======================================================
        fig1, axs1 = plt.subplots(2, 2, figsize=(12, 8))
        fig1.suptitle('Bimanual State: $q$, $\dot{q}$ and $u_{cmd}$', fontsize=14)
        
        axs1[0, 0].set_title('Left Joint Position'); axs1[0, 1].set_title('Right Joint Position')
        axs1[1, 0].set_title('Left Joint Velocity'); axs1[1, 1].set_title('Right Joint Velocity')
        axs1[1, 0].set_xlabel('Time [s]'); axs1[1, 1].set_xlabel('Time [s]')

        for ax in axs1.flatten(): 
            ax.grid(True)
            ax.set_xlim(0, self.total_duration)
            ax.axvline(x=self.trajectory_duration, color='gray', linestyle='--', linewidth=1.5, alpha=0.8)
        
        # Plot left arm joints using independent time buffers
        for i, j in enumerate(self.left_joints):
            # Guard clause to avoid plotting empty arrays
            if len(self.data['time_joint'][j]) > 0:
                axs1[0, 0].plot(self.data['time_joint'][j], self.data['q'][j], color=colors[i])
                axs1[1, 0].plot(self.data['time_joint'][j], self.data['dq'][j], color=colors[i])
            t_c, y_c = get_cmd_xy(j)
            axs1[1, 0].plot(t_c, y_c, color=colors[i], linestyle='--', alpha=0.5, linewidth=2)
            
        # Plot right arm joints using independent time buffers
        for i, j in enumerate(self.right_joints):
            if len(self.data['time_joint'][j]) > 0:
                axs1[0, 1].plot(self.data['time_joint'][j], self.data['q'][j], color=colors[i])
                axs1[1, 1].plot(self.data['time_joint'][j], self.data['dq'][j], color=colors[i])
            t_c, y_c = get_cmd_xy(j)
            axs1[1, 1].plot(t_c, y_c, color=colors[i], linestyle='--', alpha=0.5, linewidth=2)

        fig1.subplots_adjust(right=0.85, hspace=0.3)
        joint_lines = [Line2D([0], [0], color=colors[i], lw=2) for i in range(7)]
        fig1.legend(joint_lines, [f'Joint {i+1}' for i in range(7)], loc='center right', title='Joints')
        style_lines = [Line2D([0], [0], color='k', ls='-', lw=1.5), Line2D([0], [0], color='k', ls='--', alpha=0.6, lw=2)]
        fig1.legend(style_lines, ['Actual State', r'QP Cmd ($u_{cmd}$)'], loc='lower right', title='Styles')

        # =======================================================
        # WINDOW 2: SAFETY & QP CONSTRAINTS
        # =======================================================
        fig2, axs2 = plt.subplots(5, 1, figsize=(8, 12), sharex=True)
        fig2.suptitle('QP Safety, Relaxation & Lagrange Multipliers', fontsize=14)
        for ax in axs2: 
            ax.grid(True)
            ax.set_xlim(0, self.total_duration)
            ax.axvline(x=self.trajectory_duration, color='gray', linestyle='--', linewidth=1.5, alpha=0.8)

        axs2[0].plot(self.data['time_slack'], self.data['slack'], 'r-', label=r'$\delta$')
        axs2[0].set_ylabel('Slack'); axs2[0].legend(loc='upper right')
        
        axs2[1].plot(self.data['time_cbf'], self.data['cbf'], 'g-', label=r'CBF Value')
        axs2[1].axhline(y=0, color='r', linestyle=':')
        axs2[1].set_ylabel('CBF Bounds'); axs2[1].legend(loc='upper right')
        
        axs2[2].plot(self.data['time_lag_cbf'], self.data['lag_cbf'], 'm-', label=r'$\lambda_{CBF}$')
        axs2[2].axhline(y=0, color='r', linestyle=':')  
        axs2[2].set_title('Lagrangian Constraints', fontsize=9, pad=3)
        axs2[2].set_ylabel(r'$\lambda_{CBF}$'); axs2[2].legend(loc='upper right') 

        axs2[3].set_ylabel(r'$\lambda_{LEFT}$'); axs2[3].set_ylabel(r'$\lambda_{RIGHT}$'); 
        axs2[3].set_title('Left Arm Box Constraints', fontsize=9, pad=3)
        axs2[4].set_title('Right Arm Box Constraints', fontsize=9, pad=3)
        axs2[4].set_xlabel('Time [s]')
        
        for i, j in enumerate(self.left_joints): axs2[3].plot(self.data['time_lag_joints'], self.data['lag_l'][j], color=colors[i])
        for i, j in enumerate(self.right_joints): axs2[4].plot(self.data['time_lag_joints'], self.data['lag_r'][j], color=colors[i])
        
        axs2[3].legend(joint_lines, [f'Joint {i+1}' for i in range(7)], loc='center left', bbox_to_anchor=(1, -0.2), fontsize='x-small')

        # =======================================================
        # WINDOW 3: TASK SPACE ERRORS
        # =======================================================
        fig3, axs3 = plt.subplots(2, 1, figsize=(6, 6), sharex=True)
        fig3.suptitle('Task Space Error Norm', fontsize=14)
        for ax in axs3: 
            ax.grid(True)
            ax.set_xlim(0, self.total_duration)
            ax.axvline(x=self.trajectory_duration, color='gray', linestyle='--', linewidth=1.5, alpha=0.8)
        t_err = self.data['time_traj']
        axs3[0].plot(t_err, self.data['err_pos_r'], 'r-',label=r'$e_{Right}$')
        axs3[0].plot(t_err, self.data['err_pos_l'], 'b-', label=r'$e_{Left}$')
        axs3[0].set_ylabel('Error [m]'); axs3[0].legend()
        
        axs3[1].plot(t_err, self.data['err_vel_r'], 'r--', label=r'$\dot{e}_{Right}$')
        axs3[1].plot(t_err, self.data['err_vel_l'], 'b--', label=r'$\dot{e}_{Left}$')
        axs3[1].set_ylabel('Error [m/s]'); axs3[1].set_xlabel('Time [s]'); axs3[1].legend()

        # =======================================================
        # WINDOW 4: COMPUTATION FREQUENCIES
        # =======================================================
        fig4, ax4 = plt.subplots(2, 1, figsize=(6, 6), sharex=True)
        fig4.suptitle('Real-Time Performance', fontsize=14)
        for ax in ax4: 
            ax.grid(True)
            ax.set_xlim(0, self.total_duration)
        
        ax4[0].plot(self.data['time_freq_qp'], self.data['freq_qp'], 'b-', label='QP Controller')
        ax4[0].axhline(y=100, color='r', linestyle=':', label='Target (100Hz)')
        ax4[0].set_ylabel('Freq QP [Hz]'); ax4[0].legend()
        
        ax4[1].plot(self.data['time_freq_cbf'], self.data['freq_cbf'], 'g-', label='CBF Constructor')
        ax4[1].set_ylabel('Freq CBF [Hz]'); ax4[1].set_xlabel('Time [s]'); ax4[1].legend()

        # =======================================================
        # WINDOW 5: 3D TRAJECTORY
        # =======================================================
        fig5 = plt.figure(figsize=(8, 8))
        ax5 = fig5.add_subplot(111, projection='3d')
        fig5.suptitle('Bimanual 3D Task Space Trajectories', fontsize=14)
        
        ax5.plot(self.data['ref_pos_r_x'], self.data['ref_pos_r_y'], self.data['ref_pos_r_z'], 'r--', label='Ref Right', alpha=0.6)
        ax5.plot(self.data['real_pos_r_x'], self.data['real_pos_r_y'], self.data['real_pos_r_z'], 'r-', label='Real Right', linewidth=2)
        ax5.plot(self.data['ref_pos_l_x'], self.data['ref_pos_l_y'], self.data['ref_pos_l_z'], 'b--', label='Ref Left', alpha=0.6)
        ax5.plot(self.data['real_pos_l_x'], self.data['real_pos_l_y'], self.data['real_pos_l_z'], 'b-', label='Real Left', linewidth=2)
        
        ax5.set_xlim(-1.0, 1.0)
        ax5.set_ylim(-1.0, 1.0)
        ax5.set_zlim(0.0, 1.0)
        ax5.set_xlabel('X [m]'); ax5.set_ylabel('Y [m]'); ax5.set_zlabel('Z [m]')
        ax5.legend()

        # =======================================================
        # AUTO-SAVING LOGIC (Export to PDF)
        # =======================================================
        save_dir = os.path.expanduser('~//exchange/ros2_ws/src/triago_dashboard/plot_results')
        os.makedirs(save_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_dir = os.path.join(save_dir, f"exp_{timestamp}")
        os.makedirs(exp_dir, exist_ok=True)
        
        self.get_logger().info(f'Saving plots to: {exp_dir}')
        
        fig1.savefig(os.path.join(exp_dir, 'fig1_joints.pdf'), format='pdf', bbox_inches='tight')
        fig2.savefig(os.path.join(exp_dir, 'fig2_safety_lagrange.pdf'), format='pdf', bbox_inches='tight')
        fig3.savefig(os.path.join(exp_dir, 'fig3_task_error.pdf'), format='pdf', bbox_inches='tight')
        fig4.savefig(os.path.join(exp_dir, 'fig4_computation_freq.pdf'), format='pdf', bbox_inches='tight')
        fig5.savefig(os.path.join(exp_dir, 'fig5_trajectory_3d.pdf'), format='pdf', bbox_inches='tight')
        
        self.get_logger().info('All plots saved successfully!')
        plt.show()

def main(args=None):
    rclpy.init(args=args)
    node = TriagoExperimentLogger()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()










    