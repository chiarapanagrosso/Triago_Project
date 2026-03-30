#!/usr/bin/env python3
import os
from datetime import datetime
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from std_msgs.msg import Float64MultiArray
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

class WlsMetricsPlotter(Node):
    def __init__(self):
        super().__init__('wls_metrics_plotter',parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        qos_profile = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10) 
        
        # Data Subscribers
        self.subscription = self.create_subscription(Float64MultiArray, '/triago/wls_metrics', self.metrics_callback, qos_profile)
        
        # Trigger Subscribers (Starts recording when the arms get a target)
        self.create_subscription(Float64MultiArray, '/qp/target_state/left', self.trigger_callback, 10)
        self.create_subscription(Float64MultiArray, '/qp/target_state/right', self.trigger_callback, 10)
        
        # 1. Experiment Configuration
        self.trajectory_duration = 25.0 # [s] Expected minimum jerk duration
        self.settling_duration = 0.0   # [s] Extra time for residual dynamics analysis
        self.total_duration = self.trajectory_duration + self.settling_duration
        
        # State Machine Variables
        self.is_recording = False
        self.start_time = None
        self.stop_timer = None
        
        # Data Buffer
        self.data_buffer = []
        self.get_logger().info('WLS Plotter started. Waiting for Target... ')

    def get_time(self):
        """Returns relative time since the start of the recording."""
        if not self.is_recording: return 0.0
        return (self.get_clock().now().nanoseconds / 1e9) - self.start_time
    
    def metrics_callback(self, msg):
        # Layout Atteso dal C++ (11 elementi): 
        # [H_True, WRMSE, R2_w, Worst_Violation, ESS_Kish, ESS_Rel, Cond_Number, Trace_Var_Ctrl, H_Expected, H_Dot_WLS, H_Dot_True]
        if len(msg.data) == 11:
            current_entry = [self.get_time()] + list(msg.data)
            self.data_buffer.append(current_entry)

    def trigger_callback(self, msg):
        """Starts the recording state machine."""
        if not self.is_recording:
            self.get_logger().info(f'Target Received! Starting recording for {self.total_duration} seconds...')
            self.is_recording = True
            self.start_time = self.get_clock().now().nanoseconds / 1e9
            self.stop_timer = self.create_timer(self.total_duration, self.stop_recording)

    def stop_recording(self):
        """Stops the recording state machine and triggers plotting."""
        self.get_logger().info('Recording Finished! Generating Static Plots and saving to disk...')
        self.is_recording = False
        if self.stop_timer:
            self.stop_timer.cancel()
            
        # Generate, save and show plots. Then shutdown ROS smoothly.
        self.generate_plots_and_save()
        rclpy.shutdown()

    def generate_plots_and_save(self):
        if not self.data_buffer:
            self.get_logger().warn('No data received. No plot will be generated.')
            return

        # Creazione del DataFrame con le colonne aggiornate
        columns = ['Time', 'H_True', 'WRMSE', 'R2_w', 'Worst_Violation', 'ESS', 'ESS_Rel', 'Condition_Number', 'Trace_Var_Ctrl', 'H_Expected', 'H_Dot_WLS', 'H_Dot_True']
        df = pd.DataFrame(self.data_buffer, columns=columns)
        
        # Configurazione directory di salvataggio
        save_dir = os.path.expanduser('~/exchange/ros2_ws/src/triago_dashboard/plot_metrics')
        os.makedirs(save_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_dir = os.path.join(save_dir, f"exp_{timestamp}")
        os.makedirs(exp_dir, exist_ok=True)
        self.get_logger().info(f'Saving plots to: {exp_dir}')

        # =====================================================================
        # WLS Metrics
        # =====================================================================
        fig1, axs1 = plt.subplots(2, 2, figsize=(16, 10))
        fig1.suptitle('WLS CBF Linearization Validation Metrics', fontsize=16, fontweight='bold')

        # Subplot 1: WRMSE & R2_w (Double Y axis)
        axs1_left = axs1[0,0]
        axs1_right = axs1_left.twinx()
        lns1 = axs1_left.scatter(df['H_True'], df['WRMSE'], alpha=0.6, c='blue', edgecolors='none',label='WRMSE')
        lns2 = axs1_right.scatter(df['H_True'], df['R2_w'], alpha=0.6, c='red', edgecolors='none',label='Weighted R-Squared')
        axs1_left.set_ylabel('WRMSE (m)', color='b')
        axs1[0,0].set_xlabel('Distance from Nearest Obstacle (m) [Approaching ->]')
        axs1_right.set_ylabel('Weighted R-Squared', color='r')
        lns_a = [lns1, lns2] 
        labs_a = [l.get_label() for l in lns_a]
        axs1_left.legend(lns_a, labs_a, loc='best')
        axs1[0,0].grid(True, alpha=0.3)

        # Subplot 2: ESS_Kish & ESS_Relativo
        axs2_left = axs1[0,1]
        axs2_right = axs2_left.twinx()
        lns4 = axs2_left.plot(df['Time'], df['ESS'], color='green', linewidth=2, label='Effective Sample Size')
        lns5 = axs2_left.axhline(y=800, color='green', linestyle='--', label='Total Samples')
        lns6 = axs2_right.plot(df['Time'], df['ESS_Rel'], color='purple', linewidth=2, label='ESS Relativo')
        axs2_left.set_ylabel('ESS', color='green') 
        axs2_right.set_ylabel('ESS Relativo', color='purple')
        axs2_left.set_xlabel('Time (s)')
        lns_b = lns4 + [lns5] + lns6
        labs_b = [l.get_label() for l in lns_b]
        axs2_left.legend(lns_b, labs_b, loc='best')
        axs2_left.grid(True, alpha=0.3)

        # Subplot 3: Variance & Condition Number
        axs3_left = axs1[1,0]
        axs3_right = axs3_left.twinx()
        lns7 = axs3_left.plot(df['Time'], df['Condition_Number'], color='cyan', linewidth=2, label='Condition Number')
        lns8 = axs3_left.axhline(y=1, color='cyan', linestyle='--', label='Optimal Condition Number')
        lns9 = axs3_right.plot(df['Time'], df['Trace_Var_Ctrl'], color='darkorange', linewidth=2, label='Trace Variance')
        axs3_left.set_ylabel('Condition Number',color='cyan')
        axs3_right.set_ylabel('Trace Variance',color='darkorange')
        axs3_left.set_xlabel('Time (s)')
        lns_c = lns7 + [lns8] + lns9
        labs_c = [l.get_label() for l in lns_c]
        axs3_left.legend(lns_c, labs_c, loc='best')
        axs1[1,0].grid(True, alpha=0.3)

        #Subplot 4: Worst Violation Istogram
        axs4 = axs1[1,1]
        n, bins, patches = axs4.hist(df['Worst_Violation'], bins=50, color='royalblue', alpha=0.7, edgecolor='black')
        axs4.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Safety Boundary (0m)')
        axs4.set_title('Worst-Case Violation')
        axs4.set_xlabel('Worst Residual Violation (m)')
        axs4.set_ylabel('Frequency (Control Cycles)')
        
        # Colora di rosso scuro (crimson) le barre che cadono nei residui negativi (penetrazione)
        for c, p in zip(bins, patches):
            if c < 0:
                plt.setp(p, 'facecolor', 'crimson')
                
        axs4.legend()
        axs4.grid(True, alpha=0.3)
        

        # # =====================================================================
        # # Geometric Validation (True vs Linearized)
        # # =====================================================================
        # fig2, axs2 = plt.subplots(figsize=(8, 8))
        # fig2.suptitle('WLS CBF Geometric Validation ', fontsize=16, fontweight='bold')
        # axs2.plot(df['Time'], df['H_Expected'], color='blue',  linewidth=2, label='Linearized (WLS)')
        # axs2.plot(df['Time'], df['H_True'], color='red', linestyle='--', linewidth=2, label='True (SDF)')
        # axs2.set_title('SDF value True vs Linearized')
        # axs2.set_xlabel('Time (s)')
        # axs2.set_ylabel('Signed Distance Function (m)')
        # axs2.legend()
        # axs2.grid(True, alpha=0.3) 

        # =====================================================================
        # 2. Geometric Validation (True vs Linearized - Kinematics & Dynamics)
        # =====================================================================
        fig2, axs_geom = plt.subplots(2, 1, figsize=(12, 10))
        fig2.suptitle('WLS CBF Geometric Validation: Spatial and Dynamic', fontsize=16, fontweight='bold')
        
        # Spatial Subplot (H)
        axs_geom[0].plot(df['Time'], df['H_Expected'], color='blue',  linewidth=2, label='Linearized Extrapolation (WLS)')
        axs_geom[0].plot(df['Time'], df['H_True'], color='red', linestyle='--', linewidth=2, label='True Measurement (SDF)')
        axs_geom[0].set_title('Spatial Metric: Distance (h) Evolution')
        axs_geom[0].set_ylabel('Signed Distance (m)')
        axs_geom[0].legend()
        axs_geom[0].grid(True, alpha=0.3) 
        
        # Dynamic Subplot (H_Dot)
        axs_geom[1].plot(df['Time'], df['H_Dot_WLS'], color='darkblue', linewidth=2, label='Linearized h_dot (WLS Gradient)')
        axs_geom[1].plot(df['Time'], df['H_Dot_True'], color='darkred', linestyle='--', linewidth=2, label='True h_dot (Finite Differences)')
        axs_geom[1].axhline(y=0, color='black', linestyle='-', linewidth=1, alpha=0.5)
        axs_geom[1].set_title('Dynamic Metric: Approach Velocity (h_dot)')
        axs_geom[1].set_xlabel('Time (s)')
        axs_geom[1].set_ylabel('Velocity (m/s)')
        axs_geom[1].legend()
        axs_geom[1].grid(True, alpha=0.3)


        # =====================================================================
        # Diagnostic Compass (IEG vs IER Matrix)
        # =====================================================================
 
        fig3, ax_diag = plt.subplots(figsize=(8, 8))
        
        # 1. Calculate Percentage Indices (Assuming N = 800)
        N_samples = 800.0
        df['IEG'] = (df['ESS'] / N_samples) * 100.0
        df['IER'] = (df['ESS_Rel'] / N_samples) * 100.0
        
        # 2. Scatter plot: robot's evolution over time (point trail)
        # Using colormap to represent the time evolution
        scatter = ax_diag.scatter(df['IEG'], df['IER'], c=df['Time'], cmap='turbo_r', 
                                  edgecolor='k', s=40, zorder=3)
        cbar = plt.colorbar(scatter, ax=ax_diag)
        cbar.set_label('Time (s)')
        
        # 3. Axis Configuration (Fixed from 0 to 105%)
        ax_diag.set_xlim(0, 105)
        ax_diag.set_ylim(-5, 105)
        ax_diag.set_xlabel('Geometric Efficiency Index (IEG) [%]')
        ax_diag.set_ylabel('Risk Efficiency Index (IER) [%]')
        ax_diag.set_title('Diagnostic Compass: Trajectory in IEG-IER Plane')
        
        # 4. 4-Quadrant Division (Threshold Lines)
        ieg_thresh = 50.0 # Spatial stability threshold
        ier_thresh = 15.0 # Control stability threshold
        
        ax_diag.axvline(x=ieg_thresh, color='red', linestyle='--', linewidth=2, zorder=4)
        ax_diag.axhline(y=ier_thresh, color='red', linestyle='--', linewidth=2, zorder=4)
        
        # 5. Background Coloring and Zone Labels
        # ZONE 1: Free Navigation (Bottom Right - Green)
        ax_diag.fill_between([ieg_thresh, 105], -5, ier_thresh, color='lightgreen', alpha=0.3, zorder=1)
        ax_diag.text(ieg_thresh + 2, ier_thresh / 2, 'Free Navigation\n(Zero Risk)', 
                     fontsize=9, color='darkgreen', va='center')
        
        # ZONE 2: Point Degeneracy (Bottom Left - Red)
        ax_diag.fill_between([0, ieg_thresh], -5, ier_thresh, color='lightcoral', alpha=0.4, zorder=1)
        ax_diag.text(2, ier_thresh / 2, 'Point Degeneracy\n(Warning)', 
                     fontsize=9, color='darkred', va='center')
        
        # ZONE 3: Highly Non-Linear Surface (Top Left - Yellow)
        ax_diag.fill_between([0, ieg_thresh], ier_thresh, 105, color='khaki', alpha=0.4, zorder=1)
        ax_diag.text(2, 98, 'Highly Non-Linear\nSurface', 
                     fontsize=9, color='darkgoldenrod', va='top')
        
        # ZONE 4: Optimal Anchoring (Top Right - Blue)
        ax_diag.fill_between([ieg_thresh, 105], ier_thresh, 105, color='lightblue', alpha=0.4, zorder=1)
        ax_diag.text(ieg_thresh + 2, 98, 'Optimal Anchoring\n(Robust Control)', 
                     fontsize=10, fontweight='bold', color='darkblue', va='top')
        
        ax_diag.grid(True, alpha=0.4, zorder=2)

        fig1.tight_layout()
        fig1.savefig(os.path.join(exp_dir, 'Validation_Metrics.pdf'), format='pdf')
        fig2.tight_layout()
        fig2.savefig(os.path.join(exp_dir, 'Geometric_Validation.pdf'), format='pdf')
        fig3.tight_layout()
        fig3.savefig(os.path.join(exp_dir, 'Diagnostic Compass.pdf'), format='pdf')

        self.get_logger().info('All plots saved successfully!')
        plt.show()

def main(args=None):
    rclpy.init(args=args)
    node = WlsMetricsPlotter()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()