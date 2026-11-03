#!/usr/bin/env python3

import os
import json
import time
from datetime import datetime
import rclpy
from rclpy.clock import Clock, ClockType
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

try:
    import plotly.graph_objects as go
except ImportError:
    go = None

# --- INRIA Research Standard: Offline Experiment Analyzer ---

class TriagoExperimentLogger(Node):
    def __init__(self, start_immediately=False):
        super().__init__('triago_experiment_logger')

        self.declare_parameter('is_simulation', True)
        self.declare_parameter('settling_time', 30.0)  # [s] Extra time for residual dynamics analysis
        self.declare_parameter('recording_inactivity_timeout', 5.0)  # [s] Finalize early when rosbag playback ends
        self.declare_parameter('recording_duration', 30.0)

        self.start_immediately = start_immediately

        self.is_simulation = self.get_parameter(
            'is_simulation'
        ).get_parameter_value().bool_value

        self.settling_time = self.get_parameter(
            'settling_time'
        ).get_parameter_value().double_value
        self.recording_inactivity_timeout = self.get_parameter(
            'recording_inactivity_timeout'
        ).get_parameter_value().double_value

        self.get_logger().info(
            f"Data source: {'SIMULATION' if self.is_simulation else 'REAL ROBOT'}"
        )
        
        # 1. Experiment Configuration
        self.trajectory_duration = 0.0 # [s] Expected minimum jerk duration
        self.settling_duration = self.settling_time   # [s] Extra time for residual dynamics analysis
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
        self.last_record_activity_wall_time = None
        self.inactivity_timer = self.create_timer(
            1.0,
            self.check_recording_inactivity,
            clock=Clock(clock_type=ClockType.STEADY_TIME)
        )
        
        # 4. QoS Profile
        qos_profile = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10)
        
        # 5. Trigger Subscribers
        self.create_subscription(QpTarget, '/qp/target_state/right', self.target_right_callback, 10)
        self.create_subscription(QpTarget, '/qp/target_state/left', self.target_left_callback, 10)

        # 6. Data Subscribers
        self.create_subscription(Float64MultiArray, '/qp_debug/slack_scalar', self.slack_scalar_callback, qos_profile)
        self.create_subscription(Float64MultiArray, '/qp_debug/lagrange_cbf_multipliers', self.lagrange_cbf_callback, qos_profile)
        self.create_subscription(Float64MultiArray, '/qp_debug/lagrange_joints_multipliers', self.lagrange_joints_callback, qos_profile)
        self.create_subscription(QpState, '/qp_debug/ee_real', self.cb_real, qos_profile)
        self.create_subscription(Float64, '/triago/cbf_val', self.cbf_callback, qos_profile)
        self.create_subscription(Float64MultiArray, '/arm_left_joint_space_controller_vel/joint_velocity_cmd', self.cmd_left_callback, qos_profile)
        self.create_subscription(Float64MultiArray, '/arm_right_joint_space_controller_vel/joint_velocity_cmd', self.cmd_right_callback, qos_profile)
        self.create_subscription(JointState, '/joint_states', self.listener_callback, qos_profile)
        self.create_subscription(Float64, '/qp_debug/freq_qp', self.freq_qp_callback, qos_profile)
        self.create_subscription(Float64, '/triago/freq_cbf', self.freq_cbf_callback, qos_profile)
        self.create_subscription(Float64MultiArray, '/qp_debug/clf_lambdas', self.clf_lambdas_callback, qos_profile)
        self.create_subscription(Float64MultiArray, '/qp_debug/clf_gamma', self.clf_gamma_callback, qos_profile)
        self.create_subscription(Float64MultiArray, '/qp_debug/manip_info', self.manip_callback, qos_profile)

        if self.start_immediately:
            recording_duration = self.get_parameter(
                'recording_duration'
            ).get_parameter_value().double_value
            if recording_duration <= 0.0:
                raise ValueError('recording_duration must be greater than zero')
            self.start_recording(recording_duration)
        else:
            self.get_logger().info('Static Plotter Ready. Waiting for Target to record...')

    def reset_buffers(self):
        """Clears all data lists to start a fresh recording."""
        self.data = {
            'time_joint': {j: [] for j in self.all_joints}, 
            
            'q': {j: [] for j in self.all_joints}, 
            'dq': {j: [] for j in self.all_joints}, 
            'u_cmd': {j: [] for j in self.all_joints},
            'time_slack_scalar': [], 'slack_scalar_l_pos': [], 'slack_scalar_l_rot': [],'slack_scalar_r_pos': [], 'slack_scalar_r_rot': [],
            'time_cbf': [], 'cbf': [],
            'time_lag_cbf': [], 'lag_cbf': [], 
            'time_lag_joints': [], 
            'lag_l': {j: [] for j in self.left_joints}, 
            'lag_r': {j: [] for j in self.right_joints},
            'time_traj': [], 
            
            # Position Errors
            'err_pos_l': {'x': [], 'y': [], 'z': []},
            'err_quat_l': {'w': [], 'x': [], 'y': [], 'z': []},
            'err_pos_r': {'x': [], 'y': [], 'z': []},
            'err_quat_r': {'w': [], 'x': [], 'y': [], 'z': []},

            # Velocity Errors
            'err_vel_l': {'x': [], 'y': [], 'z': [], 'w_x': [], 'w_y': [], 'w_z': []},
            'err_vel_r': {'x': [], 'y': [], 'z': [], 'w_x': [], 'w_y': [], 'w_z': []},

            # Absolute Reference/Real Positions
            'ref_pos_l': {'x': [], 'y': [], 'z': []},
            'ref_ori_l': {'w': [], 'x': [], 'y': [], 'z': []},
            'ref_pos_r': {'x': [], 'y': [], 'z': []},
            'ref_ori_r': {'w': [], 'x': [], 'y': [], 'z': []},

            'real_pos_l': {'x': [], 'y': [], 'z': []},
            'real_ori_l': {'w': [], 'x': [], 'y': [], 'z': []},
            'real_pos_r': {'x': [], 'y': [], 'z': []},
            'real_ori_r': {'w': [], 'x': [], 'y': [], 'z': []},

            # Absolute Reference/Real Velocities
            'ref_linvel_l': {'x': [], 'y': [], 'z': []},
            'ref_angvel_l': {'x': [], 'y': [], 'z': []},
            'ref_linvel_r': {'x': [], 'y': [], 'z': []},
            'ref_angvel_r': {'x': [], 'y': [], 'z': []},

            'real_linvel_l': {'x': [], 'y': [], 'z': []},
            'real_angvel_l': {'x': [], 'y': [], 'z': []},
            'real_linvel_r': {'x': [], 'y': [], 'z': []},
            'real_angvel_r': {'x': [], 'y': [], 'z': []},

            'time_freq_qp': [], 'freq_qp': [],
            'time_freq_cbf': [], 'freq_cbf': [],
            'time_clf_lambdas': [], 'lambda_l_pos': [], 'lambda_l_rot': [], 'lambda_r_pos': [], 'lambda_r_rot': [],
            'time_clf_gamma': [],
            'gamma_l_pos': [], 'gamma_l_rot': [], 'gamma_r_pos': [], 'gamma_r_rot': [],
            'rate_l_pos': [], 'rate_l_rot': [], 'rate_r_pos': [], 'rate_r_rot': [],
            'time_manip': [],'w_l': [],'w_r': []
        }
        self.prev_q = {j: None for j in self.all_joints}
        self.prev_vel = {j: None for j in self.all_joints}
        self.prev_t = {j: None for j in self.all_joints}
        
    def get_time(self):
        if not self.is_recording: return 0.0
        return (self.get_clock().now().nanoseconds / 1e9) - self.start_time

    def get_recorded_duration(self):
        max_time = 0.0

        for key, values in self.data.items():
            if key.startswith('time_') and isinstance(values, list) and values:
                max_time = max(max_time, max(values))

        for joint_times in self.data['time_joint'].values():
            if joint_times:
                max_time = max(max_time, max(joint_times))

        for joint_commands in self.data['u_cmd'].values():
            if joint_commands:
                max_time = max(max_time, max(t for t, _ in joint_commands))

        return max_time

    def mark_record_activity(self):
        self.last_record_activity_wall_time = time.monotonic()

    def check_recording_inactivity(self):
        if not self.is_recording or self.last_record_activity_wall_time is None:
            return

        inactive_for = time.monotonic() - self.last_record_activity_wall_time
        if inactive_for >= self.recording_inactivity_timeout:
            self.get_logger().info(
                f'No rosbag data for {inactive_for:.1f}s. Finalizing plots early...'
            )
            self.stop_recording()

    def start_recording(self, duration):
        """Start a fixed-duration recording without requiring a target message."""
        self.reset_buffers()
        self.trajectory_duration = 0.0
        self.total_duration = duration
        self.is_recording = True
        self.start_time = self.get_clock().now().nanoseconds / 1e9
        self.stop_timer = self.create_timer(self.total_duration, self.stop_recording)
        self.get_logger().info(
            f'Starting recording immediately for {self.total_duration:.2f}s...'
        )
    
    def handle_recording_trigger(self, duration):
        self.mark_record_activity()
        if not self.is_recording:
            self.trajectory_duration = duration
            self.total_duration = self.trajectory_duration + self.settling_duration
            self.get_logger().info(f'Target Received! Starting recording for {self.total_duration:.2f}s...')
            self.reset_buffers()
            self.is_recording = True
            self.start_time = self.get_clock().now().nanoseconds / 1e9
            self.stop_timer = self.create_timer(self.total_duration, self.stop_recording)
        else:
            if duration > self.trajectory_duration:
                self.trajectory_duration = duration
                new_total = self.trajectory_duration + self.settling_duration
                if new_total > self.total_duration:
                    self.total_duration = new_total
                    if self.stop_timer:
                        self.stop_timer.cancel()
                    remaining = self.total_duration - self.get_time()
                    if remaining > 0:
                        self.stop_timer = self.create_timer(remaining, self.stop_recording)

    def target_right_callback(self, msg: QpTarget):
        self.latest_ref_r = msg
        if self.start_immediately:
            self.mark_record_activity()
        else:
            self.handle_recording_trigger(msg.duration)

    def target_left_callback(self, msg: QpTarget):
        self.latest_ref_l = msg
        if self.start_immediately:
            self.mark_record_activity()
        else:
            self.handle_recording_trigger(msg.duration)

    def stop_recording(self):
        if not self.is_recording:
            return

        self.get_logger().info('Recording Finished! Generating Static Plots and saving to disk...')
        self.is_recording = False
        self.last_record_activity_wall_time = None
        if self.stop_timer:
            self.stop_timer.cancel()
            self.stop_timer = None
        
        self.generate_and_save_plots()
        rclpy.shutdown()

    def cb_real(self, msg: QpState):
        if not self.is_recording: return
        self.mark_record_activity()
        t = self.get_time()
        real = msg
        
        self.data['time_traj'].append(t)

        def get_quat_error(q_ref, q_real):
            w1, x1, y1, z1 = q_ref.w, q_ref.x, q_ref.y, q_ref.z
            w2, x2, y2, z2 = q_real.w, -q_real.x, -q_real.y, -q_real.z
            we = w1*w2 - x1*x2 - y1*y2 - z1*z2
            xe = w1*x2 + x1*w2 + y1*z2 - z1*y2
            ye = w1*y2 - x1*z2 + y1*w2 + z1*x2
            ze = w1*z2 + x1*y2 - y1*x2 + z1*w2
            return [we, xe, ye, ze]
        
        # --- Process Right Arm ---
        real_pos_r    = np.array([real.ee_pose_right.position.x,    real.ee_pose_right.position.y,    real.ee_pose_right.position.z])
        real_ori_r    = np.array([real.ee_pose_right.orientation.w,  real.ee_pose_right.orientation.x, real.ee_pose_right.orientation.y, real.ee_pose_right.orientation.z])
        real_linvel_r = np.array([real.ee_twist_right.linear.x,      real.ee_twist_right.linear.y,     real.ee_twist_right.linear.z])
        real_angvel_r = np.array([real.ee_twist_right.angular.x,     real.ee_twist_right.angular.y,    real.ee_twist_right.angular.z])
        
        self.data['real_pos_r']['x'].append(real_pos_r[0]); self.data['real_pos_r']['y'].append(real_pos_r[1]); self.data['real_pos_r']['z'].append(real_pos_r[2])
        self.data['real_ori_r']['w'].append(real_ori_r[0]); self.data['real_ori_r']['x'].append(real_ori_r[1]); self.data['real_ori_r']['y'].append(real_ori_r[2]); self.data['real_ori_r']['z'].append(real_ori_r[3])
        
        self.data['real_linvel_r']['x'].append(real_linvel_r[0]); self.data['real_linvel_r']['y'].append(real_linvel_r[1]); self.data['real_linvel_r']['z'].append(real_linvel_r[2])
        self.data['real_angvel_r']['x'].append(real_angvel_r[0]); self.data['real_angvel_r']['y'].append(real_angvel_r[1]); self.data['real_angvel_r']['z'].append(real_angvel_r[2])

        if self.latest_ref_r is not None:
            ref = self.latest_ref_r
            ref_pos_r    = np.array([ref.pose.position.x,    ref.pose.position.y,    ref.pose.position.z])
            ref_ori_r    = np.array([ref.pose.orientation.w,  ref.pose.orientation.x, ref.pose.orientation.y, ref.pose.orientation.z])
            ref_linvel_r = np.array([ref.twist.linear.x,      ref.twist.linear.y,     ref.twist.linear.z])
            ref_angvel_r = np.array([ref.twist.angular.x,     ref.twist.angular.y,    ref.twist.angular.z])

            self.data['ref_pos_r']['x'].append(ref_pos_r[0]); self.data['ref_pos_r']['y'].append(ref_pos_r[1]); self.data['ref_pos_r']['z'].append(ref_pos_r[2])
            self.data['ref_ori_r']['w'].append(ref_ori_r[0]); self.data['ref_ori_r']['x'].append(ref_ori_r[1]); self.data['ref_ori_r']['y'].append(ref_ori_r[2]); self.data['ref_ori_r']['z'].append(ref_ori_r[3])
            
            self.data['ref_linvel_r']['x'].append(ref_linvel_r[0]); self.data['ref_linvel_r']['y'].append(ref_linvel_r[1]); self.data['ref_linvel_r']['z'].append(ref_linvel_r[2])
            self.data['ref_angvel_r']['x'].append(ref_angvel_r[0]); self.data['ref_angvel_r']['y'].append(ref_angvel_r[1]); self.data['ref_angvel_r']['z'].append(ref_angvel_r[2])

            err_p_r      = real_pos_r    - ref_pos_r
            err_q_r      = get_quat_error(self.latest_ref_r.pose.orientation, msg.ee_pose_right.orientation)
            err_linvel_r = real_linvel_r - ref_linvel_r
            err_angvel_r = real_angvel_r - ref_angvel_r

            self.data['err_pos_r']['x'].append(err_p_r[0]);      self.data['err_pos_r']['y'].append(err_p_r[1]);      self.data['err_pos_r']['z'].append(err_p_r[2])
            self.data['err_vel_r']['x'].append(err_linvel_r[0]); self.data['err_vel_r']['y'].append(err_linvel_r[1]); self.data['err_vel_r']['z'].append(err_linvel_r[2])
            self.data['err_vel_r']['w_x'].append(err_angvel_r[0]); self.data['err_vel_r']['w_y'].append(err_angvel_r[1]); self.data['err_vel_r']['w_z'].append(err_angvel_r[2])
            self.data['err_quat_r']['w'].append(err_q_r[0]); self.data['err_quat_r']['x'].append(err_q_r[1]); self.data['err_quat_r']['y'].append(err_q_r[2]); self.data['err_quat_r']['z'].append(err_q_r[3])
        else:
            self.data['ref_pos_r']['x'].append(real_pos_r[0]); self.data['ref_pos_r']['y'].append(real_pos_r[1]); self.data['ref_pos_r']['z'].append(real_pos_r[2])
            self.data['ref_ori_r']['w'].append(real_ori_r[0]); self.data['ref_ori_r']['x'].append(real_ori_r[1]); self.data['ref_ori_r']['y'].append(real_ori_r[2]); self.data['ref_ori_r']['z'].append(real_ori_r[3])
            
            self.data['ref_linvel_r']['x'].append(0.0); self.data['ref_linvel_r']['y'].append(0.0); self.data['ref_linvel_r']['z'].append(0.0)
            self.data['ref_angvel_r']['x'].append(0.0); self.data['ref_angvel_r']['y'].append(0.0); self.data['ref_angvel_r']['z'].append(0.0)

            self.data['err_pos_r']['x'].append(0.0); self.data['err_pos_r']['y'].append(0.0); self.data['err_pos_r']['z'].append(0.0)
            self.data['err_vel_r']['x'].append(0.0);   self.data['err_vel_r']['y'].append(0.0);   self.data['err_vel_r']['z'].append(0.0)
            self.data['err_vel_r']['w_x'].append(0.0); self.data['err_vel_r']['w_y'].append(0.0); self.data['err_vel_r']['w_z'].append(0.0)
            self.data['err_quat_r']['w'].append(0.0); self.data['err_quat_r']['x'].append(0.0); self.data['err_quat_r']['y'].append(0.0); self.data['err_quat_r']['z'].append(0.0)
        
        # --- Process Left Arm ---
        real_pos_l    = np.array([real.ee_pose_left.position.x,    real.ee_pose_left.position.y,    real.ee_pose_left.position.z])
        real_ori_l    = np.array([real.ee_pose_left.orientation.w,  real.ee_pose_left.orientation.x, real.ee_pose_left.orientation.y, real.ee_pose_left.orientation.z])
        real_velpos_l = np.array([real.ee_twist_left.linear.x,      real.ee_twist_left.linear.y,     real.ee_twist_left.linear.z])
        real_velori_l = np.array([real.ee_twist_left.angular.x,     real.ee_twist_left.angular.y,    real.ee_twist_left.angular.z])
        
        self.data['real_pos_l']['x'].append(real_pos_l[0]); self.data['real_pos_l']['y'].append(real_pos_l[1]); self.data['real_pos_l']['z'].append(real_pos_l[2])
        self.data['real_ori_l']['w'].append(real_ori_l[0]); self.data['real_ori_l']['x'].append(real_ori_l[1]); self.data['real_ori_l']['y'].append(real_ori_l[2]); self.data['real_ori_l']['z'].append(real_ori_l[3])
        
        self.data['real_linvel_l']['x'].append(real_velpos_l[0]); self.data['real_linvel_l']['y'].append(real_velpos_l[1]); self.data['real_linvel_l']['z'].append(real_velpos_l[2])
        self.data['real_angvel_l']['x'].append(real_velori_l[0]); self.data['real_angvel_l']['y'].append(real_velori_l[1]); self.data['real_angvel_l']['z'].append(real_velori_l[2])

        if self.latest_ref_l is not None:
            ref = self.latest_ref_l
            ref_pos_l    = np.array([ref.pose.position.x,    ref.pose.position.y,    ref.pose.position.z])
            ref_ori_l    = np.array([ref.pose.orientation.w,  ref.pose.orientation.x, ref.pose.orientation.y, ref.pose.orientation.z])
            ref_velpos_l = np.array([ref.twist.linear.x,      ref.twist.linear.y,     ref.twist.linear.z])
            ref_velori_l = np.array([ref.twist.angular.x,     ref.twist.angular.y,    ref.twist.angular.z])
            
            self.data['ref_pos_l']['x'].append(ref_pos_l[0]); self.data['ref_pos_l']['y'].append(ref_pos_l[1]); self.data['ref_pos_l']['z'].append(ref_pos_l[2])
            self.data['ref_ori_l']['w'].append(ref_ori_l[0]); self.data['ref_ori_l']['x'].append(ref_ori_l[1]); self.data['ref_ori_l']['y'].append(ref_ori_l[2]); self.data['ref_ori_l']['z'].append(ref_ori_l[3])

            self.data['ref_linvel_l']['x'].append(ref_velpos_l[0]); self.data['ref_linvel_l']['y'].append(ref_velpos_l[1]); self.data['ref_linvel_l']['z'].append(ref_velpos_l[2])
            self.data['ref_angvel_l']['x'].append(ref_velori_l[0]); self.data['ref_angvel_l']['y'].append(ref_velori_l[1]); self.data['ref_angvel_l']['z'].append(ref_velori_l[2])

            err_p_l      = real_pos_l    - ref_pos_l
            err_q_l      = get_quat_error(self.latest_ref_l.pose.orientation, msg.ee_pose_left.orientation)
            err_vpos_l   = real_velpos_l - ref_velpos_l
            err_vori_l   = real_velori_l - ref_velori_l

            self.data['err_pos_l']['x'].append(err_p_l[0]);    self.data['err_pos_l']['y'].append(err_p_l[1]);    self.data['err_pos_l']['z'].append(err_p_l[2])
            self.data['err_vel_l']['x'].append(err_vpos_l[0]); self.data['err_vel_l']['y'].append(err_vpos_l[1]); self.data['err_vel_l']['z'].append(err_vpos_l[2])
            self.data['err_vel_l']['w_x'].append(err_vori_l[0]); self.data['err_vel_l']['w_y'].append(err_vori_l[1]); self.data['err_vel_l']['w_z'].append(err_vori_l[2])
            self.data['err_quat_l']['w'].append(err_q_l[0]); self.data['err_quat_l']['x'].append(err_q_l[1])
            self.data['err_quat_l']['y'].append(err_q_l[2]); self.data['err_quat_l']['z'].append(err_q_l[3])
        else:
            self.data['ref_pos_l']['x'].append(real_pos_l[0]); self.data['ref_pos_l']['y'].append(real_pos_l[1]); self.data['ref_pos_l']['z'].append(real_pos_l[2])
            self.data['ref_ori_l']['w'].append(real_ori_l[0]); self.data['ref_ori_l']['x'].append(real_ori_l[1]); self.data['ref_ori_l']['y'].append(real_ori_l[2]); self.data['ref_ori_l']['z'].append(real_ori_l[3])
            
            self.data['ref_linvel_l']['x'].append(0.0); self.data['ref_linvel_l']['y'].append(0.0); self.data['ref_linvel_l']['z'].append(0.0)
            self.data['ref_angvel_l']['x'].append(0.0); self.data['ref_angvel_l']['y'].append(0.0); self.data['ref_angvel_l']['z'].append(0.0)

            self.data['err_pos_l']['x'].append(0.0); self.data['err_pos_l']['y'].append(0.0); self.data['err_pos_l']['z'].append(0.0)
            self.data['err_vel_l']['x'].append(0.0);   self.data['err_vel_l']['y'].append(0.0);   self.data['err_vel_l']['z'].append(0.0)
            self.data['err_vel_l']['w_x'].append(0.0); self.data['err_vel_l']['w_y'].append(0.0); self.data['err_vel_l']['w_z'].append(0.0)
            self.data['err_quat_l']['w'].append(0.0); self.data['err_quat_l']['x'].append(0.0); self.data['err_quat_l']['y'].append(0.0); self.data['err_quat_l']['z'].append(0.0)

    def slack_scalar_callback(self, msg):
        if self.is_recording: 
            self.mark_record_activity()
            self.data['time_slack_scalar'].append(self.get_time()); 
            self.data['slack_scalar_l_pos'].append(msg.data[0]); self.data['slack_scalar_l_rot'].append(msg.data[1])
            self.data['slack_scalar_r_pos'].append(msg.data[2]); self.data['slack_scalar_r_rot'].append(msg.data[3])

    def cbf_callback(self, msg):
        if self.is_recording: self.mark_record_activity(); self.data['time_cbf'].append(self.get_time()); self.data['cbf'].append(msg.data)

    def lagrange_cbf_callback(self, msg):
        if not self.is_recording: return
        self.mark_record_activity()
        self.data['time_lag_cbf'].append(self.get_time())
        lag_cbgf_values = msg.data
        self.data['lag_cbf'].append(np.linalg.norm(lag_cbgf_values))

    def lagrange_joints_callback(self, msg):
        if not self.is_recording: return
        self.mark_record_activity()
        self.data['time_lag_joints'].append(self.get_time())
        if len(msg.data) >= 21: 
            for i, j in enumerate(self.left_joints): 
                self.data['lag_l'][j].append(msg.data[7+i])
            for i, j in enumerate(self.right_joints): 
                self.data['lag_r'][j].append(msg.data[14+i])

    def freq_qp_callback(self, msg):
        if self.is_recording: self.mark_record_activity(); self.data['time_freq_qp'].append(self.get_time()); self.data['freq_qp'].append(msg.data)

    def freq_cbf_callback(self, msg):
        if self.is_recording: self.mark_record_activity(); self.data['time_freq_cbf'].append(self.get_time()); self.data['freq_cbf'].append(msg.data)

    def cmd_left_callback(self, msg):
        if not self.is_recording: return
        self.mark_record_activity()
        for i, j in enumerate(self.left_joints): self.data['u_cmd'][j].append((self.get_time(), msg.data[i]))
    
    def cmd_right_callback(self, msg):
        if not self.is_recording: return
        self.mark_record_activity()
        for i, j in enumerate(self.right_joints): self.data['u_cmd'][j].append((self.get_time(), msg.data[i]))

    def listener_callback(self, msg):
        if not self.is_recording: return
        self.mark_record_activity()
        name_to_idx = {name: i for i, name in enumerate(msg.name)}
        t_curr = self.get_time()
        
        for j in self.all_joints:
            if j in name_to_idx:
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
                                vel = alpha * vel_raw + (1 - alpha) * self.prev_vel[j]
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

    def clf_lambdas_callback(self, msg):
        # Layout published by qp_controller.cpp: [lambda_pos_left, lambda_rot_left,
        # lambda_pos_right, lambda_rot_right].
        if not self.is_recording: return
        if len(msg.data) < 4: return
        self.mark_record_activity()
        self.data['time_clf_lambdas'].append(self.get_time())
        self.data['lambda_l_pos'].append(msg.data[0])
        self.data['lambda_l_rot'].append(msg.data[1])
        self.data['lambda_r_pos'].append(msg.data[2])
        self.data['lambda_r_rot'].append(msg.data[3])

    def clf_gamma_callback(self, msg):
        # Layout: [gamma_pos_l, gamma_rot_l, gamma_pos_r, gamma_rot_r,
        #          rate_pos_l,  rate_rot_l,  rate_pos_r,  rate_rot_r]
        if not self.is_recording: return
        if len(msg.data) < 8: return
        self.mark_record_activity()
        self.data['time_clf_gamma'].append(self.get_time())
        self.data['gamma_l_pos'].append(msg.data[0])
        self.data['gamma_l_rot'].append(msg.data[1])
        self.data['gamma_r_pos'].append(msg.data[2])
        self.data['gamma_r_rot'].append(msg.data[3])
        self.data['rate_l_pos'].append(msg.data[4])
        self.data['rate_l_rot'].append(msg.data[5])
        self.data['rate_r_pos'].append(msg.data[6])
        self.data['rate_r_rot'].append(msg.data[7])

    def manip_callback(self, msg):
        if not self.is_recording: return
        self.mark_record_activity()
        self.data['time_manip'].append(self.get_time())
        self.data['w_l'].append(msg.data[0])
        self.data['w_r'].append(msg.data[1])

    # --- PLOTTING AND SAVING LOGIC ---
    def save_interactive_trajectory_plot(self, output_path):
        traces = [
            {
                'x': self.data['ref_pos_r']['x'],
                'y': self.data['ref_pos_r']['y'],
                'z': self.data['ref_pos_r']['z'],
                'mode': 'lines',
                'type': 'scatter3d',
                'name': 'Ref Right',
                'line': {'color': 'red', 'dash': 'dash', 'width': 4},
            },
            {
                'x': self.data['real_pos_r']['x'],
                'y': self.data['real_pos_r']['y'],
                'z': self.data['real_pos_r']['z'],
                'mode': 'lines',
                'type': 'scatter3d',
                'name': 'Real Right',
                'line': {'color': 'red', 'width': 6},
            },
            {
                'x': self.data['ref_pos_l']['x'],
                'y': self.data['ref_pos_l']['y'],
                'z': self.data['ref_pos_l']['z'],
                'mode': 'lines',
                'type': 'scatter3d',
                'name': 'Ref Left',
                'line': {'color': 'blue', 'dash': 'dash', 'width': 4},
            },
            {
                'x': self.data['real_pos_l']['x'],
                'y': self.data['real_pos_l']['y'],
                'z': self.data['real_pos_l']['z'],
                'mode': 'lines',
                'type': 'scatter3d',
                'name': 'Real Left',
                'line': {'color': 'blue', 'width': 6},
            },
        ]

        layout = {
            'title': 'Bimanual 3D Task Space Trajectories',
            'scene': {
                'xaxis_title': 'X [m]',
                'yaxis_title': 'Y [m]',
                'zaxis_title': 'Z [m]',
                'xaxis': {'range': [-1.0, 1.0]},
                'yaxis': {'range': [-1.0, 1.0]},
                'zaxis': {'range': [0.0, 1.0]},
                'aspectmode': 'cube',
                'camera': {'eye': {'x': 2.5, 'y': 0.25, 'z': 0.35}},
            },
            'legend': {'x': 0.02, 'y': 0.98},
            'margin': {'l': 0, 'r': 0, 'b': 0, 't': 45},
        }

        if go is not None:
            fig = go.Figure(data=traces, layout=layout)
            fig.write_html(output_path, include_plotlyjs=True)
            return

        self.get_logger().warn(
            'Python Plotly is not installed; writing CDN-based interactive 3D HTML instead.'
        )
        html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Bimanual 3D Task Space Trajectories</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    html, body, #plot {{
      width: 100%;
      height: 100%;
      margin: 0;
    }}
  </style>
</head>
<body>
  <div id="plot"></div>
  <script>
    const traces = {json.dumps(traces)};
    const layout = {json.dumps(layout)};
    Plotly.newPlot('plot', traces, layout, {{responsive: true}});
  </script>
</body>
</html>
"""
        with open(output_path, 'w', encoding='utf-8') as html_file:
            html_file.write(html)

    def generate_and_save_plots(self):
        colors = plt.cm.jet(np.linspace(0, 1, 7))
        plot_duration = self.get_recorded_duration()
        if plot_duration <= 0.0:
            plot_duration = self.total_duration

        self.get_logger().info(f'Plot time window: 0.00s to {plot_duration:.2f}s from recorded data.')
        
        def get_cmd_xy(joint_name):
            if not self.data['u_cmd'][joint_name]: return [], []
            t, y = zip(*self.data['u_cmd'][joint_name])
            return list(t), list(y)

        # =======================================================
        # WINDOW 1: JOINTS
        # =======================================================
        fig1, axs1 = plt.subplots(
            3,
            3,
            figsize=(16, 11),
            sharex='col',
            gridspec_kw={'width_ratios': [1.0, 1.0, 0.32]},
        )
        fig1.suptitle(
            'Bimanual Joint State and QP Velocity Solution',
            fontsize=14,
        )

        axs1[0, 0].set_title('Left Joint Position')
        axs1[0, 1].set_title('Right Joint Position')
        axs1[1, 0].set_title('Left Measured Joint Velocity')
        axs1[1, 1].set_title('Right Measured Joint Velocity')
        axs1[2, 0].set_title('Left QP Velocity Solution')
        axs1[2, 1].set_title('Right QP Velocity Solution')

        axs1[0, 0].set_ylabel('Position [rad]')
        axs1[1, 0].set_ylabel('Measured velocity [rad/s]')
        axs1[2, 0].set_ylabel('QP command [rad/s]')
        axs1[2, 0].set_xlabel('Time [s]')
        axs1[2, 1].set_xlabel('Time [s]')

        for row in range(3):
            for col in range(2):
                ax = axs1[row, col]
                ax.grid(True)
                ax.set_xlim(0, plot_duration)
                ax.axvline(
                    x=self.trajectory_duration,
                    color='gray',
                    linestyle='--',
                    linewidth=1.5,
                    alpha=0.8,
                )

        for ax in axs1[:, 2]:
            ax.axis('off')

        for i, joint_name in enumerate(self.left_joints):
            joint_time = self.data['time_joint'][joint_name]
            if joint_time:
                axs1[0, 0].plot(
                    joint_time,
                    self.data['q'][joint_name],
                    color=colors[i],
                )
                axs1[1, 0].plot(
                    joint_time,
                    self.data['dq'][joint_name],
                    color=colors[i],
                )

            command_time, command_value = get_cmd_xy(joint_name)
            axs1[2, 0].plot(
                command_time,
                command_value,
                color=colors[i],
            )

        for i, joint_name in enumerate(self.right_joints):
            joint_time = self.data['time_joint'][joint_name]
            if joint_time:
                axs1[0, 1].plot(
                    joint_time,
                    self.data['q'][joint_name],
                    color=colors[i],
                )
                axs1[1, 1].plot(
                    joint_time,
                    self.data['dq'][joint_name],
                    color=colors[i],
                )

            command_time, command_value = get_cmd_xy(joint_name)
            axs1[2, 1].plot(
                command_time,
                command_value,
                color=colors[i],
            )

        joint_lines = [
            Line2D([0], [0], color=colors[i], lw=2)
            for i in range(7)
        ]
        joint_labels = [f'Joint {i + 1}' for i in range(7)]
        axs1[0, 2].legend(
            joint_lines,
            joint_labels,
            loc='center',
            title='Joints',
        )
        axs1[1, 2].text(
            0.5,
            0.5,
            'Measured velocity\nfrom /joint_states',
            ha='center',
            va='center',
            fontsize=10,
        )
        axs1[2, 2].text(
            0.5,
            0.5,
            'QP solution\nfrom joint_velocity_cmd',
            ha='center',
            va='center',
            fontsize=10,
        )

        fig1.subplots_adjust(hspace=0.35, wspace=0.25)

        # =======================================================
        # WINDOW 2: SAFETY & QP CONSTRAINTS
        # =======================================================
        fig2, axs2 = plt.subplots(5, 1, figsize=(8, 16), sharex=True)
        fig2.suptitle('QP Safety, Relaxation & Lagrange Multipliers', fontsize=14)
        for ax in axs2: 
            ax.grid(True)
            ax.set_xlim(0, plot_duration)
            ax.axvline(x=self.trajectory_duration, color='gray', linestyle='--', linewidth=1.5, alpha=0.8)

        axs2[0].plot(self.data['time_slack_scalar'], self.data['slack_scalar_l_pos'], 'b', label=r'$\delta_{Left,Pos}$')
        axs2[0].plot(self.data['time_slack_scalar'], self.data['slack_scalar_l_rot'], 'b--', label=r'$\delta_{Left,Rot}$')
        axs2[0].plot(self.data['time_slack_scalar'], self.data['slack_scalar_r_pos'], 'r', label=r'$\delta_{Right,Pos}$')
        axs2[0].plot(self.data['time_slack_scalar'], self.data['slack_scalar_r_rot'], 'r--', label=r'$\delta_{Right,Rot}$')
        axs2[0].set_ylabel('Slack'); axs2[0].legend(loc='upper right')
        
        axs2[1].plot(self.data['time_cbf'], self.data['cbf'], 'g-', label=r'CBF Value')
        axs2[1].axhline(y=0, color='r', linestyle=':')
        cbf_t = np.asarray(self.data['time_cbf'])
        cbf_v = np.asarray(self.data['cbf'])
        if cbf_v.size:
            axs2[1].fill_between(
                cbf_t, cbf_v, 0, where=(cbf_v < 0),
                color='red', alpha=0.3, interpolate=True, label='Violation ($h<0$)',
            )
        axs2[1].set_ylabel('CBF Bounds'); axs2[1].legend(loc='upper right')
        
        axs2[2].plot(self.data['time_lag_cbf'], self.data['lag_cbf'], 'm-', label=r'$\lambda_{CBF}$')
        axs2[2].axhline(y=0, color='r', linestyle=':')  
        axs2[2].set_title('Lagrangian Constraints', fontsize=9, pad=3)
        axs2[2].set_ylabel(r'$\lambda_{CBF}$'); axs2[2].legend(loc='upper right') 

        axs2[3].set_ylabel(r'$\lambda_{LEFT}$'); axs2[4].set_ylabel(r'$\lambda_{RIGHT}$')
        axs2[3].set_title('Left Arm Box Constraints', fontsize=9, pad=3)
        axs2[4].set_title('Right Arm Box Constraints', fontsize=9, pad=3)
        axs2[4].set_xlabel('Time [s]')
        
        for i, j in enumerate(self.left_joints): axs2[3].plot(self.data['time_lag_joints'], self.data['lag_l'][j], color=colors[i])
        for i, j in enumerate(self.right_joints): axs2[4].plot(self.data['time_lag_joints'], self.data['lag_r'][j], color=colors[i])
        
        axs2[3].legend(joint_lines, [f'Joint {i+1}' for i in range(7)], loc='center left', bbox_to_anchor=(1, -0.2), fontsize='x-small')

        # =======================================================
        # WINDOW 3: TASK SPACE ERRORS
        # =======================================================
        fig3, axs3 = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
        fig3.suptitle('Task Space Error Norm', fontsize=14)
        for ax in axs3.flatten(): 
            ax.grid(True, which='both', linestyle='--', alpha=0.5)
            ax.set_xlim(0, plot_duration)
            ax.axvline(x=self.trajectory_duration, color='gray', linestyle='--', linewidth=1.5, alpha=0.8)
        t_err = self.data['time_traj']
        axs3[0,0].plot(t_err, self.data['real_pos_r']['x'], 'r-',label=r'$p_{Right,x}$')
        axs3[0,0].plot(t_err, self.data['real_pos_r']['y'], 'g-',label=r'$p_{Right,y}$')
        axs3[0,0].plot(t_err, self.data['real_pos_r']['z'], 'b-',label=r'$p_{Right,z}$')
        axs3[0,0].plot(t_err, self.data['ref_pos_r']['x'], 'r--',label=r'$refP_{Right,x}$')
        axs3[0,0].plot(t_err, self.data['ref_pos_r']['y'], 'g--',label=r'$refP_{Right,y}$')
        axs3[0,0].plot(t_err, self.data['ref_pos_r']['z'], 'b--',label=r'$refP_{Right,z}$')

        axs3[0,1].plot(t_err, self.data['real_pos_l']['x'], 'r-', label=r'$P_{Left,x}$')
        axs3[0,1].plot(t_err, self.data['real_pos_l']['y'], 'g-', label=r'$P_{Left,y}$')
        axs3[0,1].plot(t_err, self.data['real_pos_l']['z'], 'b-', label=r'$P_{Left,z}$')
        axs3[0,1].plot(t_err, self.data['ref_pos_l']['x'], 'r--', label=r'$refP_{Left,x}$')
        axs3[0,1].plot(t_err, self.data['ref_pos_l']['y'], 'g--', label=r'$refP_{Left,y}$')
        axs3[0,1].plot(t_err, self.data['ref_pos_l']['z'], 'b--', label=r'$refP_{Left,z}$')

        axs3[1,0].plot(t_err, self.data['real_ori_r']['w'], 'k-', label=r'$q_{Right,w}$')
        axs3[1,0].plot(t_err, self.data['real_ori_r']['x'], 'r-', label=r'$q_{Right,x}$')
        axs3[1,0].plot(t_err, self.data['real_ori_r']['y'], 'g-', label=r'$q_{Right,y}$')
        axs3[1,0].plot(t_err, self.data['real_ori_r']['z'], 'b-', label=r'$q_{Right,z}$')
        axs3[1,0].plot(t_err, self.data['ref_ori_r']['w'], 'k--', label=r'$refQ_{Right,w}$')
        axs3[1,0].plot(t_err, self.data['ref_ori_r']['x'], 'r--', label=r'$refQ_{Right,x}$')
        axs3[1,0].plot(t_err, self.data['ref_ori_r']['y'], 'g--', label=r'$refQ_{Right,y}$')
        axs3[1,0].plot(t_err, self.data['ref_ori_r']['z'], 'b--', label=r'$refQ_{Right,z}$')
        axs3[1,0].set_title('Right Arm: Quaternion Error'); axs3[1,0].legend()

        axs3[1,1].plot(t_err, self.data['real_ori_l']['w'], 'k-', label=r'$q_{Left,w}$')
        axs3[1,1].plot(t_err, self.data['real_ori_l']['x'], 'r-', label=r'$q_{Left,x}$')
        axs3[1,1].plot(t_err, self.data['real_ori_l']['y'], 'g-', label=r'$q_{Left,y}$')
        axs3[1,1].plot(t_err, self.data['real_ori_l']['z'], 'b-', label=r'$q_{Left,z}$')
        axs3[1,1].plot(t_err, self.data['ref_ori_l']['w'], 'k--', label=r'$refQ_{Left,w}$')
        axs3[1,1].plot(t_err, self.data['ref_ori_l']['x'], 'r--', label=r'$refQ_{Left,x}$')
        axs3[1,1].plot(t_err, self.data['ref_ori_l']['y'], 'g--', label=r'$refQ_{Left,y}$')
        axs3[1,1].plot(t_err, self.data['ref_ori_l']['z'], 'b--', label=r'$refQ_{Left,z}$')
        axs3[1,1].set_title('Left Arm: Quaternion Error'); axs3[1,1].legend()
        axs3[0,0].set_ylabel('Error [m]'); axs3[0,0].legend(); axs3[0,1].legend()
        axs3[1,0].set_xlabel('Time [s]'); axs3[1,1].set_xlabel('Time [s]')

        # =======================================================
        # WINDOW 4: COMPUTATION FREQUENCIES
        # =======================================================
        fig4, ax4 = plt.subplots(2, 1, figsize=(6, 6), sharex=True)
        fig4.suptitle('Real-Time Performance', fontsize=14)
        for ax in ax4: 
            ax.grid(True)
            ax.set_xlim(0, plot_duration)
        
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
        
        ax5.plot(self.data['ref_pos_r']['x'], self.data['ref_pos_r']['y'], self.data['ref_pos_r']['z'], 'r--', label='Ref Right', alpha=0.6)
        ax5.plot(self.data['real_pos_r']['x'], self.data['real_pos_r']['y'], self.data['real_pos_r']['z'], 'r-', label='Real Right', linewidth=2)
        ax5.plot(self.data['ref_pos_l']['x'], self.data['ref_pos_l']['y'], self.data['ref_pos_l']['z'], 'b--', label='Ref Left', alpha=0.6)
        ax5.plot(self.data['real_pos_l']['x'], self.data['real_pos_l']['y'], self.data['real_pos_l']['z'], 'b-', label='Real Left', linewidth=2)
        
        ax5.set_xlim(-1.0, 1.0)
        ax5.set_ylim(-1.0, 1.0)
        ax5.set_zlim(0.0, 1.0)
        ax5.view_init(elev=12, azim=8)
        ax5.set_xlabel('X [m]'); ax5.set_ylabel('Y [m]'); ax5.set_zlabel('Z [m]')
        ax5.legend()

        # =======================================================
        # WINDOW 6: SHARED AUTONOMY (MANIPULABILITY & CLF GAINS)
        # =======================================================
        fig6, axs6 = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
        fig6.suptitle(' Manipulability analisys', fontsize=14)

        for ax in axs6:
            ax.grid(True)
            ax.set_xlim(0, plot_duration)
            if self.trajectory_duration > 0:
                ax.axvline(x=self.trajectory_duration, color='gray', linestyle='--', linewidth=1.5, alpha=0.8)

        axs6[0].plot(self.data['time_manip'], self.data['w_l'], 'b-', label=r'$w_{Left}$')
        axs6[0].plot(self.data['time_manip'], self.data['w_r'], 'r-', label=r'$w_{Right}$')
        axs6[0].axhline(y=0.03, color='k', linestyle=':', label='Critical Threshold ($w_0$)')
        axs6[0].set_ylabel('Yoshikawa Index')
        axs6[0].set_title('Kinematic Manipulability', fontsize=10)
        axs6[0].legend(loc='upper right')

        axs6[1].plot(self.data['time_clf_lambdas'], self.data['lambda_l_pos'], 'b-',  label=r'$\lambda_{Left,Pos}$')
        axs6[1].plot(self.data['time_clf_lambdas'], self.data['lambda_l_rot'], 'b--', label=r'$\lambda_{Left,Rot}$')
        axs6[1].plot(self.data['time_clf_lambdas'], self.data['lambda_r_pos'], 'r-',  label=r'$\lambda_{Right,Pos}$')
        axs6[1].plot(self.data['time_clf_lambdas'], self.data['lambda_r_rot'], 'r--', label=r'$\lambda_{Right,Rot}$')
        axs6[1].set_ylabel('Adaptive Gain')
        axs6[1].set_xlabel('Time [s]')
        axs6[1].set_title('CLF Decay Rates (Autonomy Arbitration)', fontsize=10)
        axs6[1].legend(loc='upper right')

        fig6.subplots_adjust(hspace=0.3)

        # =======================================================
        # WINDOW 7: TASK SPACE ERRORS
        # =======================================================
        fig7, axs7 = plt.subplots(4, 2, figsize=(14, 16), sharex=True)
        fig7.suptitle('Task Space Tracking Errors – Bimanual', fontsize=14)

        for ax in axs7.flatten():
            ax.grid(True, which='both', linestyle='--', alpha=0.5)
            ax.set_xlim(0, plot_duration)
            if self.trajectory_duration > 0:
                ax.axvline(x=self.trajectory_duration, color='gray', linestyle='--', linewidth=1.5, alpha=0.8)

        t_err = self.data['time_traj']

        # Row 0: Position error
        axs7[0, 0].plot(t_err, self.data['err_pos_r']['x'], 'r-', label=r'$e_{x}$')
        axs7[0, 0].plot(t_err, self.data['err_pos_r']['y'], 'g-', label=r'$e_{y}$')
        axs7[0, 0].plot(t_err, self.data['err_pos_r']['z'], 'b-', label=r'$e_{z}$')
        axs7[0, 0].set_title('Right Arm – Position Error'); axs7[0, 0].set_ylabel('Error [m]'); axs7[0, 0].legend()

        axs7[0, 1].plot(t_err, self.data['err_pos_l']['x'], 'r-', label=r'$e_{x}$')
        axs7[0, 1].plot(t_err, self.data['err_pos_l']['y'], 'g-', label=r'$e_{y}$')
        axs7[0, 1].plot(t_err, self.data['err_pos_l']['z'], 'b-', label=r'$e_{z}$')
        axs7[0, 1].set_title('Left Arm – Position Error'); axs7[0, 1].legend()

        # Row 1: Orientation error 
        axs7[1, 0].plot(t_err, self.data['err_quat_r']['w'], 'k-', label=r'$e_{q,w}$')
        axs7[1, 0].plot(t_err, self.data['err_quat_r']['x'], 'r-', label=r'$e_{q,x}$')
        axs7[1, 0].plot(t_err, self.data['err_quat_r']['y'], 'g-', label=r'$e_{q,y}$')
        axs7[1, 0].plot(t_err, self.data['err_quat_r']['z'], 'b-', label=r'$e_{q,z}$')
        # e_q = q_ref * conj(q_real): perfect tracking -> identity quaternion (w=1, x=y=z=0), not all-zero.
        axs7[1, 0].axhline(y=1, color='k', linestyle=':', linewidth=1, alpha=0.5)
        axs7[1, 0].axhline(y=0, color='gray', linestyle=':', linewidth=1)
        axs7[1, 0].set_title('Right Arm – Orientation Error'); axs7[1, 0].set_ylabel('Quat error [-]'); axs7[1, 0].legend()

        axs7[1, 1].plot(t_err, self.data['err_quat_l']['w'], 'k-', label=r'$e_{q,w}$')
        axs7[1, 1].plot(t_err, self.data['err_quat_l']['x'], 'r-', label=r'$e_{q,x}$')
        axs7[1, 1].plot(t_err, self.data['err_quat_l']['y'], 'g-', label=r'$e_{q,y}$')
        axs7[1, 1].plot(t_err, self.data['err_quat_l']['z'], 'b-', label=r'$e_{q,z}$')
        axs7[1, 1].axhline(y=1, color='k', linestyle=':', linewidth=1, alpha=0.5)
        axs7[1, 1].axhline(y=0, color='gray', linestyle=':', linewidth=1)
        axs7[1, 1].set_title('Left Arm – Orientation Error'); axs7[1, 1].legend()

        # Row 2: Linear velocity error
        axs7[2, 0].plot(t_err, self.data['err_vel_r']['x'], 'r-', label=r'$\dot{e}_{x}$')
        axs7[2, 0].plot(t_err, self.data['err_vel_r']['y'], 'g-', label=r'$\dot{e}_{y}$')
        axs7[2, 0].plot(t_err, self.data['err_vel_r']['z'], 'b-', label=r'$\dot{e}_{z}$')
        axs7[2, 0].set_title('Right Arm – Linear Velocity Error'); axs7[2, 0].set_ylabel('Lin vel error [m/s]'); axs7[2, 0].legend()

        axs7[2, 1].plot(t_err, self.data['err_vel_l']['x'], 'r-', label=r'$\dot{e}_{x}$')
        axs7[2, 1].plot(t_err, self.data['err_vel_l']['y'], 'g-', label=r'$\dot{e}_{y}$')
        axs7[2, 1].plot(t_err, self.data['err_vel_l']['z'], 'b-', label=r'$\dot{e}_{z}$')
        axs7[2, 1].set_title('Left Arm – Linear Velocity Error'); axs7[2, 1].legend()

        # Row 3: Angular velocity error
        axs7[3, 0].plot(t_err, self.data['err_vel_r']['w_x'], 'r-', label=r'$\dot{e}_{\omega_x}$')
        axs7[3, 0].plot(t_err, self.data['err_vel_r']['w_y'], 'g-', label=r'$\dot{e}_{\omega_y}$')
        axs7[3, 0].plot(t_err, self.data['err_vel_r']['w_z'], 'b-', label=r'$\dot{e}_{\omega_z}$')
        axs7[3, 0].set_title('Right Arm – Angular Velocity Error'); axs7[3, 0].set_ylabel('Ang vel error [rad/s]')
        axs7[3, 0].set_xlabel('Time [s]'); axs7[3, 0].legend()

        axs7[3, 1].plot(t_err, self.data['err_vel_l']['w_x'], 'r-', label=r'$\dot{e}_{\omega_x}$')
        axs7[3, 1].plot(t_err, self.data['err_vel_l']['w_y'], 'g-', label=r'$\dot{e}_{\omega_y}$')
        axs7[3, 1].plot(t_err, self.data['err_vel_l']['w_z'], 'b-', label=r'$\dot{e}_{\omega_z}$')
        axs7[3, 1].set_title('Left Arm – Angular Velocity Error')
        axs7[3, 1].set_xlabel('Time [s]'); axs7[3, 1].legend()

        fig7.subplots_adjust(hspace=0.4, wspace=0.3)

        # =======================================================
        # WINDOW 8: TASK SPACE VELOCITIES (REAL VS REF)
        # =======================================================
        fig8, axs8 = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
        fig8.suptitle('Bimanual Task Space Velocities (Real vs Reference)', fontsize=14)

        for ax in axs8.flatten():
            ax.grid(True, which='both', linestyle='--', alpha=0.5)
            ax.set_xlim(0, plot_duration)
            if self.trajectory_duration > 0:
                ax.axvline(x=self.trajectory_duration, color='gray', linestyle='--', linewidth=1.5, alpha=0.8)

        # Row 0: Linear Velocities
        axs8[0, 0].plot(t_err, self.data['real_linvel_r']['x'], 'r-', label=r'$v_{Real, x}$')
        axs8[0, 0].plot(t_err, self.data['real_linvel_r']['y'], 'g-', label=r'$v_{Real, y}$')
        axs8[0, 0].plot(t_err, self.data['real_linvel_r']['z'], 'b-', label=r'$v_{Real, z}$')
        axs8[0, 0].plot(t_err, self.data['ref_linvel_r']['x'], 'r--', label=r'$v_{Ref, x}$', alpha=0.7)
        axs8[0, 0].plot(t_err, self.data['ref_linvel_r']['y'], 'g--', label=r'$v_{Ref, y}$', alpha=0.7)
        axs8[0, 0].plot(t_err, self.data['ref_linvel_r']['z'], 'b--', label=r'$v_{Ref, z}$', alpha=0.7)
        axs8[0, 0].set_title('Right Arm - Linear Velocity')
        axs8[0, 0].set_ylabel('Velocity [m/s]')
        axs8[0, 0].legend(loc='upper right', fontsize='small')

        axs8[0, 1].plot(t_err, self.data['real_linvel_l']['x'], 'r-', label=r'$v_{Real, x}$')
        axs8[0, 1].plot(t_err, self.data['real_linvel_l']['y'], 'g-', label=r'$v_{Real, y}$')
        axs8[0, 1].plot(t_err, self.data['real_linvel_l']['z'], 'b-', label=r'$v_{Real, z}$')
        axs8[0, 1].plot(t_err, self.data['ref_linvel_l']['x'], 'r--', label=r'$v_{Ref, x}$', alpha=0.7)
        axs8[0, 1].plot(t_err, self.data['ref_linvel_l']['y'], 'g--', label=r'$v_{Ref, y}$', alpha=0.7)
        axs8[0, 1].plot(t_err, self.data['ref_linvel_l']['z'], 'b--', label=r'$v_{Ref, z}$', alpha=0.7)
        axs8[0, 1].set_title('Left Arm - Linear Velocity')
        axs8[0, 1].legend(loc='upper right', fontsize='small')

        # Row 1: Angular Velocities
        axs8[1, 0].plot(t_err, self.data['real_angvel_r']['x'], 'r-', label=r'$\omega_{Real, x}$')
        axs8[1, 0].plot(t_err, self.data['real_angvel_r']['y'], 'g-', label=r'$\omega_{Real, y}$')
        axs8[1, 0].plot(t_err, self.data['real_angvel_r']['z'], 'b-', label=r'$\omega_{Real, z}$')
        axs8[1, 0].plot(t_err, self.data['ref_angvel_r']['x'], 'r--', label=r'$\omega_{Ref, x}$', alpha=0.7)
        axs8[1, 0].plot(t_err, self.data['ref_angvel_r']['y'], 'g--', label=r'$\omega_{Ref, y}$', alpha=0.7)
        axs8[1, 0].plot(t_err, self.data['ref_angvel_r']['z'], 'b--', label=r'$\omega_{Ref, z}$', alpha=0.7)
        axs8[1, 0].set_title('Right Arm - Angular Velocity')
        axs8[1, 0].set_xlabel('Time [s]')
        axs8[1, 0].set_ylabel('Angular Vel [rad/s]')
        axs8[1, 0].legend(loc='upper right', fontsize='small')

        axs8[1, 1].plot(t_err, self.data['real_angvel_l']['x'], 'r-', label=r'$\omega_{Real, x}$')
        axs8[1, 1].plot(t_err, self.data['real_angvel_l']['y'], 'g-', label=r'$\omega_{Real, y}$')
        axs8[1, 1].plot(t_err, self.data['real_angvel_l']['z'], 'b-', label=r'$\omega_{Real, z}$')
        axs8[1, 1].plot(t_err, self.data['ref_angvel_l']['x'], 'r--', label=r'$\omega_{Ref, x}$', alpha=0.7)
        axs8[1, 1].plot(t_err, self.data['ref_angvel_l']['y'], 'g--', label=r'$\omega_{Ref, y}$', alpha=0.7)
        axs8[1, 1].plot(t_err, self.data['ref_angvel_l']['z'], 'b--', label=r'$\omega_{Ref, z}$', alpha=0.7)
        axs8[1, 1].set_title('Left Arm - Angular Velocity')
        axs8[1, 1].set_xlabel('Time [s]')
        axs8[1, 1].legend(loc='upper right', fontsize='small')

        fig8.subplots_adjust(hspace=0.3, wspace=0.2)

        # =======================================================
        # WINDOW 9: CLF GAMMA FUNCTION (TUNING MONITOR)
        # =======================================================
        fig9, axs9 = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
        fig9.suptitle('CLF Gamma Function $\\gamma(V)$ - Tuning Monitor', fontsize=14)

        for ax in axs9:
            ax.grid(True, which='both', linestyle='--', alpha=0.5)
            ax.set_xlim(0, plot_duration)
            if self.trajectory_duration > 0:
                ax.axvline(x=self.trajectory_duration, color='gray', linestyle='--', linewidth=1.5, alpha=0.8)

        t_g = self.data['time_clf_gamma']

        # Top: gamma(V) value used by the CLF rate term
        axs9[0].plot(t_g, self.data['gamma_l_pos'], 'b-',  label=r'$\gamma_{Left,Pos}$')
        axs9[0].plot(t_g, self.data['gamma_l_rot'], 'b--', label=r'$\gamma_{Left,Rot}$')
        axs9[0].plot(t_g, self.data['gamma_r_pos'], 'r-',  label=r'$\gamma_{Right,Pos}$')
        axs9[0].plot(t_g, self.data['gamma_r_rot'], 'r--', label=r'$\gamma_{Right,Rot}$')
        axs9[0].set_ylabel(r'$\gamma(V)$')
        axs9[0].set_title('CLF rate term (demanded Lyapunov decrease)', fontsize=10)
        axs9[0].legend(loc='upper right', fontsize='small')

        # Bottom: effective rate gamma/V ("lambda-equivalent")
        axs9[1].plot(t_g, self.data['rate_l_pos'], 'b-',  label=r'$\gamma/V_{Left,Pos}$')
        axs9[1].plot(t_g, self.data['rate_l_rot'], 'b--', label=r'$\gamma/V_{Left,Rot}$')
        axs9[1].plot(t_g, self.data['rate_r_pos'], 'r-',  label=r'$\gamma/V_{Right,Pos}$')
        axs9[1].plot(t_g, self.data['rate_r_rot'], 'r--', label=r'$\gamma/V_{Right,Rot}$')
        axs9[1].set_ylabel(r'Effective rate $\gamma/V$ [1/s]')
        axs9[1].set_xlabel('Time [s]')
        axs9[1].set_title('Effective decay rate ($\\lambda$-equivalent): flat top = atan saturating', fontsize=10)
        axs9[1].legend(loc='upper right', fontsize='small')

        fig9.subplots_adjust(hspace=0.3)

        # =======================================================
        # AUTO-SAVING LOGIC
        # =======================================================
        save_dir = os.path.expanduser('~/exchange/plot_results')
        os.makedirs(save_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_prefix = "Gazebo_Results" if self.is_simulation else "Triago_Results"
        exp_dir = os.path.join(save_dir, f"{results_prefix}_exp_{timestamp}")
        os.makedirs(exp_dir, exist_ok=True)
        
        self.get_logger().info(f'Saving plots to: {exp_dir}')
        
        fig1.savefig(os.path.join(exp_dir, 'fig1_joints.pdf'), format='pdf', bbox_inches='tight')
        fig2.savefig(os.path.join(exp_dir, 'fig2_safety_lagrange.pdf'), format='pdf', bbox_inches='tight')
        fig3.savefig(os.path.join(exp_dir, 'fig3_task_error.pdf'), format='pdf', bbox_inches='tight')
        fig4.savefig(os.path.join(exp_dir, 'fig4_computation_freq.pdf'), format='pdf', bbox_inches='tight')
        fig5.savefig(os.path.join(exp_dir, 'fig5_trajectory_3d.pdf'), format='pdf', bbox_inches='tight')
        self.save_interactive_trajectory_plot(os.path.join(exp_dir, 'fig5_trajectory_3d_interactive.html'))
        fig6.savefig(os.path.join(exp_dir, 'fig6_manip_clf.pdf'), format='pdf', bbox_inches='tight')
        fig7.savefig(os.path.join(exp_dir, 'fig7_tracking_errors.pdf'), format='pdf', bbox_inches='tight')
        fig8.savefig(os.path.join(exp_dir, 'fig8_task_velocities.pdf'), format='pdf', bbox_inches='tight')
        fig9.savefig(os.path.join(exp_dir, 'fig9_clf_gamma.pdf'), format='pdf', bbox_inches='tight')
        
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
