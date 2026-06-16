#!/usr/bin/env python3

"""
prodmp_visualizer.py

This module combines the ProDMP Phase 1 Validation, Analyzer, and Simulator.
It loads the extracted ProDMP data once and generates all necessary visual 
verifications:
1. 3D Spatial Geometry (Raw vs Barycenter)
2. Covariance Heatmaps
3. Phase 1 Validation (Forcing term reconstruction & 2-Sigma bounds)
4. Temporal and Spatial Generalization Simulator
5. Monte Carlo Safe Tube Variance checks
"""

import rclpy
from rclpy.node import Node
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker as ticker
from mpl_toolkits.mplot3d import Axes3D
import os
import yaml 
from ament_index_python.packages import get_package_share_directory



# ==========================================
# MATHEMATICAL & SIMULATION FUNCTIONS
# ==========================================

def compute_rotation_matrix(n_d: np.ndarray, n: np.ndarray) -> np.ndarray:
    dot_prod = np.clip(np.dot(n_d, n), -1.0, 1.0)
    theta = np.arccos(dot_prod)
    if np.isclose(theta, 0.0): return np.eye(3)
    if np.isclose(theta, np.pi): return -np.eye(3)
    k = np.cross(n_d, n)
    k_norm = np.linalg.norm(k)
    if k_norm < 1e-6: return np.eye(3)
    k = k / k_norm
    S_k = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta) * S_k + (1 - np.cos(theta)) * np.dot(S_k, S_k)

def compute_rbf_vector(solver: str, s_val: float, num_basis: int, alpha_s: float, overlap_factor: float = 1.0) -> np.ndarray:
    t_norm = np.linspace(0, 1, num_basis)
    c = np.exp(-alpha_s * t_norm)
    diffs = np.abs(np.diff(c))
    sigma = np.append(diffs, diffs[-1]) * overlap_factor
    psi = np.exp(-0.5 * ((s_val - c) / (sigma + 1e-8))**2) 
    phi = (psi / np.sum(psi)) 

    if solver == 'ridge':
        return phi
    elif solver == 'lwr':       
        return psi

def compute_rbf_matrix_validation(solver: str, s_phase: np.ndarray, num_basis: int, alpha_s: float = 5.0, overlap_factor: float = 1.0):
    t_norm = np.linspace(0, 1, num_basis)
    c = np.exp(-alpha_s * t_norm)
    
    diffs = np.abs(np.diff(c))
    sigma = np.append(diffs, diffs[-1]) * overlap_factor
    
    s_col = s_phase.reshape(-1, 1)
    c = c.reshape(1, -1)
    sigma = sigma.reshape(1, -1)
    
    psi = np.exp(-0.5 * ((s_col - c) / (sigma + 1e-8))**2)
    phi = (psi / np.sum(psi, axis=1, keepdims=True))
  
    if solver == 'ridge':
        return phi
    elif solver == 'lwr':       
        return psi

def run_simulation(solver, y0_nom, g_nom, weights, tau_new, y0_new, g_new, alpha_z, beta_z, alpha_s, dt=0.01):

    settling_time = 2.0  # Allow 1 extra second for the spring to pull to the exact goal
    total_time = tau_new + settling_time
    
    num_steps = int(total_time / dt) + 1

    num_basis = weights.shape[1]
    # num_steps = int(tau_new / dt) + 1
    
    gamma_nom = np.linalg.norm(g_nom - y0_nom) + 1e-5
    n_nom = (g_nom - y0_nom) / gamma_nom
    gamma_new = np.linalg.norm(g_new - y0_new) + 1e-5
    n_new = (g_new - y0_new) / gamma_new
    R_new = compute_rotation_matrix(n_nom, n_new)
    
    y = y0_new.copy()
    ydot = np.zeros(3)
    y_sim = np.zeros((num_steps, 3))
    time_array = np.zeros(num_steps)
    
    for i in range(num_steps):
        y_sim[i, :] = y
        t = i * dt
        time_array[i] = t
        
        s = np.exp(-(alpha_s / tau_new) * t)
        
        phi_s = compute_rbf_vector(solver, s, num_basis, alpha_s)
        f_canonical = np.dot(weights, phi_s) 
        f_real = gamma_new * np.dot(R_new, f_canonical)
        
        yddot = (alpha_z * (beta_z * (g_new - y) - tau_new * ydot) + f_real) / (tau_new**2)
        
        ydot = ydot + yddot * dt
        y = y + ydot * dt
        
    return time_array, y_sim

# ==========================================
# PLOTTING FUNCTIONS: ANALYZER & VALIDATOR
# ==========================================

def plot_analyzer_spatial(barycenter, raw_y):
    fig = plt.figure(figsize=(10, 8))
    ax3d = fig.add_subplot(111, projection='3d')
    ax3d.set_title("3D Spatial Geometry: Raw Demos vs DBA Barycenter")

    if raw_y is not None:
        for k in range(raw_y.shape[0]):
            y = raw_y[k]
            ax3d.plot(y[:, 0], y[:, 1], y[:, 2], color='gray', alpha=0.5, 
                      label='Raw Demonstrations' if k == 0 else "")

    ax3d.plot(barycenter[:, 0], barycenter[:, 1], barycenter[:, 2], 
              color='red', linewidth=3, label='DBA Barycenter')

    ax3d.scatter(barycenter[0, 0], barycenter[0, 1], barycenter[0, 2], color='green', s=100, label='Start ($y_0$)')
    ax3d.scatter(barycenter[-1, 0], barycenter[-1, 1], barycenter[-1, 2], color='purple', s=100, label='Goal ($g$)')

    ax3d.set_xlabel('X [m]')
    ax3d.set_ylabel('Y [m]')
    ax3d.set_zlabel('Z [m]')
    ax3d.legend()

def plot_analyzer_covariance(sigma_w, s_phase):
    fig, axs_cov = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Weight Covariance Matrices $\Sigma_w$", fontsize=16)

    axes_labels = ['X Axis', 'Y Axis', 'Z Axis']
    num_basis = sigma_w.shape[1]

    num_ticks = 8
    tick_positions = np.linspace(0, num_basis - 1, num_ticks, dtype=int)
    tick_labels_s = [f"{s_phase[int(pos * len(s_phase) / num_basis)]:.2f}" for pos in tick_positions]
    
    # 1. GLOBAL MAGNITUDE: Find the absolute maximum across ALL three dimensions
    # This ensures that colors represent the exact same value across X, Y, and Z.
    vmax_abs = np.max(np.abs(sigma_w))
    
    # Generate clean, explicit ticks (powers of 10) to prevent text overlapping
    max_power = int(np.ceil(np.log10(vmax_abs)))
    cbar_ticks = [0.0]
    for p in range(0, max_power + 1):
        cbar_ticks.extend([10**p, -(10**p)])
    cbar_ticks = sorted([t for t in cbar_ticks if abs(t) <= vmax_abs * 1.5])

    # Formatter to keep the colorbar text short and readable
    def clean_log_format(x, pos):
        if x == 0: return "0"
        return f"{int(x)}" if abs(x) <= 100 else f"{x:.0e}"

    for dim in range(3):
        cov_matrix = sigma_w[dim]
        
        # 2. COMPARABILITY: We apply the exact same Global Norm to every matrix
        norm = mcolors.SymLogNorm(linthresh=1.0, vmin=-vmax_abs, vmax=vmax_abs, base=10)
        
        im = axs_cov[dim].imshow(cov_matrix, cmap='coolwarm', origin='upper', aspect='auto', norm=norm)
                                 
        axs_cov[dim].set_title(f"$\Sigma_w$ for {axes_labels[dim]}", pad=20)

        # --- TOP AXIS: Basis Function Index j ---
        axs_cov[dim].xaxis.tick_top()
        axs_cov[dim].set_xticks(tick_positions)
        axs_cov[dim].set_xlabel('Basis Function Index $j$', color='dimgray')
        axs_cov[dim].xaxis.set_label_position('top')
        axs_cov[dim].tick_params(axis='x', colors='dimgray')
        
        # --- BOTTOM AXIS: Phase s ---
        ax_bottom = axs_cov[dim].secondary_xaxis('bottom')
        ax_bottom.set_xticks(tick_positions)
        ax_bottom.set_xticklabels(tick_labels_s)
        ax_bottom.set_xlabel('Phase $s$ (1.00 $\\rightarrow$ 0.00)', color='darkred', fontweight='bold')
        ax_bottom.tick_params(axis='x', colors='darkred')

        # --- Y AXIS: Basis Function Index i ---
        axs_cov[dim].set_yticks(tick_positions)
        if dim == 0:
            axs_cov[dim].set_ylabel('Basis Function Index $i$', color='dimgray')
            axs_cov[dim].tick_params(axis='y', colors='dimgray')
        
    plt.tight_layout()
    plt.subplots_adjust(top=0.82, right=0.88, wspace=0.35)
    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.6])
    cbar = fig.colorbar(im, cax=cbar_ax, fraction=0.046, pad=0.04, ticks=cbar_ticks)
    cbar.ax.yaxis.set_major_formatter(ticker.FuncFormatter(clean_log_format))
    cbar.set_label('Covariance Magnitude', rotation=270, labelpad=15)


# ==========================================
# PLOTTING FUNCTIONS: SIMULATOR
# ==========================================

def plot_validator_forcing_bounds(solver: str, s_phase: np.ndarray, mu_w: np.ndarray, sigma_w: np.ndarray, raw_weights: np.ndarray):
    num_basis = mu_w.shape[1]
    M = raw_weights.shape[0]
    N = len(s_phase)
    
    phi = compute_rbf_matrix_validation(solver, s_phase, num_basis, alpha_s=5.0, overlap_factor=1.0)
    mu_f_reconstructed = np.dot(phi, mu_w.T)
    
    f_m_reconstructed = np.zeros((M, N, 3))
    for m in range(M):
        f_m_reconstructed[m] = np.dot(phi, raw_weights[m].T)
        
    sigma_f_reconstructed = np.zeros((N, 3))
    for dim in range(3):
        for i in range(N):
            phi_i = phi[i, :].reshape(1, -1)
            var_i = np.dot(phi_i, np.dot(sigma_w[dim], phi_i.T))
            sigma_f_reconstructed[i, dim] = np.sqrt(np.clip(var_i[0, 0], 0, None))

    fig, axs = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    fig.suptitle("Phase 1 Validation: 95% Confidence Bounds ($2\sigma$) of Forcing Terms", fontsize=14)
    axes_labels = ['X Axis', 'Y Axis', 'Z Axis']
    
    for dim in range(3):
        for k in range(M):
            axs[dim].plot(s_phase, f_m_reconstructed[k, :, dim], color='gray', alpha=0.4, 
                          label='Learned Individual Demos' if k == 0 else "")
            
        axs[dim].plot(s_phase, mu_f_reconstructed[:, dim], color='red', linewidth=2, label='Mean ($\mu_f$)')
        
        upper_bound = mu_f_reconstructed[:, dim] + 2 * sigma_f_reconstructed[:, dim]
        lower_bound = mu_f_reconstructed[:, dim] - 2 * sigma_f_reconstructed[:, dim]
        
        axs[dim].fill_between(s_phase, lower_bound, upper_bound, color='blue', alpha=0.2, label='$\pm 2\sigma$ Bound')
        
        axs[dim].set_ylabel(f"Force {axes_labels[dim]}")
        axs[dim].grid(True, alpha=0.3)
        axs[dim].invert_xaxis()  
        if dim == 0:
            axs[dim].legend(loc="upper right")
            
    axs[2].set_xlabel("Phase variable $s$ (1 = Start, 0 = Goal)")
    plt.tight_layout()
    plt.subplots_adjust(top=0.92)

def plot_3d_spatial(barycenter, y_base, y_spatial, y_fast, y_slow, g_nom, g_shifted):
    fig = plt.figure(figsize=(10, 8))
    ax3d = fig.add_subplot(111, projection='3d')
    ax3d.set_title("Test 1: 3D Spatial Generalization & Invariance", fontweight='bold')
    
    ax3d.plot(barycenter[:, 0], barycenter[:, 1], barycenter[:, 2], color='black', linewidth=4, label='DBA Barycenter')
    ax3d.plot(y_fast[:, 0], y_fast[:, 1], y_fast[:, 2], color='blue', linestyle='--', linewidth=2, label='Fast Gen')
    ax3d.plot(y_slow[:, 0], y_slow[:, 1], y_slow[:, 2], color='green', linestyle=':', linewidth=2, label='Slow Gen')
    ax3d.plot(y_spatial[:, 0], y_spatial[:, 1], y_spatial[:, 2], color='red', linewidth=2, label='Spatial Shift (New Goal)')
    
    ax3d.scatter(barycenter[0, 0], barycenter[0, 1], barycenter[0, 2], color='green', s=80, label='Start')
    ax3d.scatter(g_nom[0], g_nom[1], g_nom[2], color='purple', s=80, label='Nominal Goal')
    ax3d.scatter(g_shifted[0], g_shifted[1], g_shifted[2], color='red', s=80, marker='*', label='Shifted Goal')
    
    ax3d.set_xlabel('X [m]'); ax3d.set_ylabel('Y [m]'); ax3d.set_zlabel('Z [m]')
    ax3d.legend()
    plt.tight_layout()

def plot_1d_temporal(t_base, y_base, t_fast, y_fast, t_slow, y_slow):
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Test 2: Temporal Generalization (Chronological Time 't')", fontweight='bold')
    axes_labels = ['X Axis', 'Y Axis', 'Z Axis']
    
    for dim in range(3):
        axs[dim].plot(t_base, y_base[:, dim], color='black', linewidth=2, label='Baseline')
        axs[dim].plot(t_fast, y_fast[:, dim], color='blue', linestyle='--', label='Fast Gen')
        axs[dim].plot(t_slow, y_slow[:, dim], color='green', linestyle=':', label='Slow Gen')
        
        axs[dim].set_title(f"{axes_labels[dim]}")
        axs[dim].set_xlabel("Time [s]")
        axs[dim].set_ylabel("Position [m]")
        axs[dim].grid(True, alpha=0.3)
        if dim == 0: axs[dim].legend()
    plt.tight_layout()

def plot_1d_phase_variance(s_base, ALPHA_S, y_base, mc_trajectories, raw_t, raw_y):
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Test 3: Variance Safe Tube & Human Intent (Canonical Phase 's')", fontweight='bold', fontsize=14)
    axes_labels = ['X Axis', 'Y Axis', 'Z Axis']
    
    for dim in range(3):
        mc_mean = np.mean(mc_trajectories[:, :, dim], axis=0)
        mc_std = np.std(mc_trajectories[:, :, dim], axis=0)
        
        axs[dim].fill_between(s_base, mc_mean - 2*mc_std, mc_mean + 2*mc_std, 
                              color='orange', alpha=0.4, label='±2σ Safe Region (Simulated)')
        axs[dim].plot(s_base, y_base[:, dim], color='black', linewidth=2, label='Nominal ProDMP Intent')
        
        if raw_t is not None and raw_y is not None:
            for i in range(len(raw_y)):
                label = 'Raw Human Demos' if i == 0 else ""
                t_arr = np.array(raw_t[i])
                y_arr = np.array(raw_y[i])
                tau_raw = t_arr[-1]  
                
                s_raw = np.exp(-(ALPHA_S / tau_raw) * t_arr)
                axs[dim].plot(s_raw, y_arr[:, dim], color='purple', alpha=0.5, linewidth=1.5, label=label)

        axs[dim].set_title(f"{axes_labels[dim]}")
        axs[dim].set_xlabel("Phase Variable 's' (1 = Start, 0 = Goal)")
        axs[dim].set_ylabel("Position [m]")
        axs[dim].grid(True, alpha=0.3)
        axs[dim].set_xlim(1.0, 0.0) 
        
        if dim == 0: axs[dim].legend()
    plt.tight_layout()

def plot_3d_variance(barycenter, mc_trajectories, raw_y):
    fig = plt.figure(figsize=(10, 8))
    ax3d = fig.add_subplot(111, projection='3d')
    ax3d.set_title("Test 4: 3D Monte Carlo Variance (Safe Tube) & Human Intent", fontweight='bold')
    
    for i in range(mc_trajectories.shape[0]):
        label = 'Monte Carlo Tube (Simulated)' if i == 0 else ""
        ax3d.plot(mc_trajectories[i, :, 0], mc_trajectories[i, :, 1], mc_trajectories[i, :, 2], 
                  color='orange', alpha=0.1, linewidth=1, label=label)
                  
    if raw_y is not None:
        for i in range(len(raw_y)):
            label = 'Raw Human Demos' if i == 0 else ""
            y_arr = np.array(raw_y[i])
            ax3d.plot(y_arr[:, 0], y_arr[:, 1], y_arr[:, 2], 
                      color='purple', linestyle='-', alpha=0.5, linewidth=1.5, label=label)
                      
    ax3d.plot(barycenter[:, 0], barycenter[:, 1], barycenter[:, 2], color='black', linewidth=4, label='DBA Barycenter')
    
    ax3d.scatter(barycenter[0, 0], barycenter[0, 1], barycenter[0, 2], color='green', s=80, label='Start')
    ax3d.scatter(barycenter[-1, 0], barycenter[-1, 1], barycenter[-1, 2], color='purple', s=80, label='Goal')
    
    ax3d.set_xlabel('X [m]'); ax3d.set_ylabel('Y [m]'); ax3d.set_zlabel('Z [m]')
    ax3d.legend()
    plt.tight_layout()

# ==========================================
# UNIFIED ROS2 NODE IMPLEMENTATION
# ==========================================

class ProDMPUnifiedVisualizerNode(Node):
    def __init__(self):
        super().__init__('prodmp_visualizer_node')

        package_share_dir = get_package_share_directory('prodmp_processing')
        default_yaml_path = os.path.join(package_share_dir, 'config', 'prodmp_params.yaml')
        
        default_params = {}
        if os.path.exists(default_yaml_path):
            with open(default_yaml_path, 'r') as file:
                yaml_content = yaml.safe_load(file)
                try:
                    default_params = yaml_content['prodmp_offline_extractor']['ros__parameters']
                    self.get_logger().info(f"Loaded defaults from {default_yaml_path}")
                except KeyError:
                    self.get_logger().warn("YAML found, but missing standard ros__parameters. Using hardcoded defaults.")
        else:
            self.get_logger().warn(f"Config file not found at {default_yaml_path}. Using hardcoded defaults.")

        self.declare_parameter('alpha_z', default_params.get('alpha_z', 25.0))
        self.declare_parameter('alpha_s', default_params.get('alpha_s', 5.0))
        self.declare_parameter('solver', default_params.get('solver', 'ridge'))
        self.declare_parameter('data_dir', default_params.get('data_dir', '/home/user/exchange/ros2_ws/src/prodmp_processing/data'))
        self.declare_parameter('filename_val', default_params.get('filename_val', 'prodmp_extracted_data'))
        self.declare_parameter('num_mc_samples', default_params.get('num_mc_samples', 100))

        self.alpha_z = self.get_parameter('alpha_z').value
        self.beta_z = self.alpha_z / 4.0 
        self.alpha_s = self.get_parameter('alpha_s').value
        self.solver = self.get_parameter('solver').value
        self.data_dir = self.get_parameter('data_dir').value
        self.filename_val = self.get_parameter('filename_val').value
        self.num_samples = self.get_parameter('num_mc_samples').value
        
        self.get_logger().info("Initialized Unified ProDMP Visualizer Node.")
        self.execute_validation()

    def execute_validation(self):
        # Fix for the IsADirectoryError: Properly join path and explicitly add .npz extension
        file_path = os.path.join(self.data_dir, f"{self.filename_val}.npz")
        
        if not os.path.exists(file_path):
            self.get_logger().error(f"Data file not found at: {file_path}")
            return

        self.get_logger().info(f"Loading data from {file_path}...")
        data = np.load(file_path, allow_pickle=True)
        
        # Extract variables needed across all plots
        barycenter = data['barycenter']
        s_phase = data['s_phase_nominal']
        tau_avg = float(data['tau_avg'])
        y0_nom = data['y0_nom']
        g_nom = data['g_nom']
        mu_w = data['mu_w']  
        sigma_w = data['sigma_w']
        raw_weights = data['raw_weights']
        
        raw_t = data['raw_t'] if 'raw_t' in data else None
        raw_y = data['raw_y'] if 'raw_y' in data else None
        
        # 1. ANALYZER PLOTS
        self.get_logger().info("Generating Analyzer Plots...")
        plot_analyzer_spatial(barycenter, raw_y)
        plot_analyzer_covariance(sigma_w, s_phase)
        
        # 2. VALIDATOR PLOTS
        self.get_logger().info("Generating Phase 1 Validation Plots...")
        plot_validator_forcing_bounds(self.solver,s_phase, mu_w, sigma_w, raw_weights)
        
        # 3. SIMULATOR PLOTS
        self.get_logger().info("Running Deterministic & Monte Carlo Simulations...")
        dt_baseline = tau_avg / (len(barycenter) - 1)
        
        t_base, y_base = run_simulation(self.solver, y0_nom, g_nom, mu_w, tau_avg, y0_nom, g_nom, 
                                        self.alpha_z, self.beta_z, self.alpha_s, dt=dt_baseline)
        
        g_shifted = g_nom + np.array([0.2, -0.1, 0.15])
        t_spatial, y_spatial = run_simulation(self.solver, y0_nom, g_nom, mu_w, tau_avg, y0_nom, g_shifted, 
                                              self.alpha_z, self.beta_z, self.alpha_s, dt=dt_baseline)
        
        t_fast, y_fast = run_simulation(self.solver, y0_nom, g_nom, mu_w, tau_avg * 0.5, y0_nom, g_nom, 
                                        self.alpha_z, self.beta_z, self.alpha_s, dt=dt_baseline)
        t_slow, y_slow = run_simulation(self.solver, y0_nom, g_nom, mu_w, tau_avg * 2.0, y0_nom, g_nom, 
                                        self.alpha_z, self.beta_z, self.alpha_s, dt=dt_baseline)
        
        mc_trajectories = []
        for _ in range(self.num_samples):
            w_sample = np.zeros_like(mu_w)
            for dim in range(3):
                sig = (sigma_w[dim] + sigma_w[dim].T) / 2.0 
                sig += np.eye(sig.shape[0]) * 1e-6 
                w_sample[dim] = np.random.multivariate_normal(mu_w[dim], sig)
                
            _, y_mc = run_simulation(self.solver, y0_nom, g_nom, w_sample, tau_avg, y0_nom, g_nom, 
                                     self.alpha_z, self.beta_z, self.alpha_s, dt=dt_baseline)
            mc_trajectories.append(y_mc)
            
        mc_trajectories = np.array(mc_trajectories)
        s_base = np.exp(-(self.alpha_s / tau_avg) * t_base)

        plot_3d_spatial(barycenter, y_base, y_spatial, y_fast, y_slow, g_nom, g_shifted)
        plot_1d_temporal(t_base, y_base, t_fast, y_fast, t_slow, y_slow)
        plot_1d_phase_variance(s_base, self.alpha_s, y_base, mc_trajectories, raw_t, raw_y)
        plot_3d_variance(barycenter, mc_trajectories, raw_y)
        
        self.get_logger().info("All computations complete. Rendering visualizations. Close plot windows to exit.")
        plt.show()

def main(args=None):
    rclpy.init(args=args)
    node = ProDMPUnifiedVisualizerNode()
    
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()