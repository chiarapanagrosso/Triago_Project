"""
prodmp_analyzer.py

Loads and visualizes the ProDMP extracted data.
Provides 3D spatial plots, forcing term temporal profiles, 
and covariance heatmaps to validate the Shared Autonomy representation.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def load_and_analyze_prodmp(file_path: str):
    # 1. Load the compressed dataset
    try:
        data = np.load(file_path)
        print(f"Data successfully loaded from {file_path}")
    except FileNotFoundError:
        print(f"Error: Could not find {file_path}")
        return

    # Extract variables
    barycenter = data['barycenter']
    aligned_y = data['aligned_y']
    aligned_f = data['aligned_f']
    s_phase = data['s_phase']
    mu_w = data['mu_w']
    sigma_w = data['sigma_w']
    y0_nom = data['y0_nom']
    g_nom = data['g_nom']
    tau_avg = data['tau_avg']

    print(f"\n--- DATASET OVERVIEW ---")
    print(f"Number of Demonstrations: {aligned_y.shape[0]}")
    print(f"Trajectory Length (N): {aligned_y.shape[1]}")
    print(f"Mean Weights (mu_w) Shape: {mu_w.shape} -> (3 axes, {mu_w.shape[1]} basis functions)")
    print(f"Covariance (sigma_w) Shape: {sigma_w.shape}")
    print(f"Average Execution Time (tau): {tau_avg:.2f}s")

    # ==========================================
    # PLOT 1: Spatial Geometry (3D)
    # ==========================================
    fig1 = plt.figure(figsize=(10, 8))
    ax1 = fig1.add_subplot(111, projection='3d')
    ax1.set_title("Aligned Spatial Trajectories vs Nominal Barycenter")
    
    # Plot all individual warped trajectories
    for i in range(aligned_y.shape[0]):
        ax1.plot(aligned_y[i, :, 0], aligned_y[i, :, 1], aligned_y[i, :, 2], 
                 color='gray', alpha=0.4, linewidth=1.5, label='Demonstrations' if i == 0 else "")
    
    # Plot the DBA Barycenter
    ax1.plot(barycenter[:, 0], barycenter[:, 1], barycenter[:, 2], 
             color='red', linewidth=3, label='Barycenter (Nominal Path)')
    
    # Mark Start and Goal
    ax1.scatter(*y0_nom, color='green', s=100, label='Start ($y_0$)')
    ax1.scatter(*g_nom, color='blue', s=100, label='Goal ($g$)')
    
    ax1.set_xlabel('X [m]')
    ax1.set_ylabel('Y [m]')
    ax1.set_zlabel('Z [m]')
    ax1.legend()

    # ==========================================
    # PLOT 2: Raw vs Mean Forcing Terms
    # ==========================================
    fig2, axs = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    fig2.suptitle("Canonical Forcing Terms $f_{canonical}(s)$ Extraction")
    
    axes_labels = ['X Axis', 'Y Axis', 'Z Axis']
    for dim in range(3):
        # Plot all individual forcing terms
        for i in range(aligned_f.shape[0]):
            axs[dim].plot(s_phase, aligned_f[i, :, dim], color='gray', alpha=0.3)
        
        # Plot the mean of the raw forcing terms
        mean_f = np.mean(aligned_f[:, :, dim], axis=0)
        axs[dim].plot(s_phase, mean_f, color='red', linewidth=2, label='Mean Forcing Term')
        
        axs[dim].set_ylabel(axes_labels[dim])
        axs[dim].grid(True, alpha=0.3)
        axs[dim].invert_xaxis() # Phase goes from 1 to 0
        if dim == 0:
            axs[dim].legend()

    axs[2].set_xlabel('Phase $s$ (1 -> 0)')

    # ==========================================
    # PLOT 3: Covariance Heatmaps (Uncertainty)
    # ==========================================
    # fig3, axs_cov = plt.subplots(1, 3, figsize=(15, 5))
    # fig3.suptitle("Weight Covariance Matrices $\Sigma_w$ (Spatial Uncertainty)")
    
    # for dim in range(3):
    #     cax = axs_cov[dim].matshow(sigma_w[dim, :, :], cmap='viridis')
    #     axs_cov[dim].set_title(f'{axes_labels[dim]}')
    #     fig3.colorbar(cax, ax=axs_cov[dim], shrink=0.8)
    #     axs_cov[dim].set_xlabel('Basis Function $j$')
    #     axs_cov[dim].set_ylabel('Basis Function $i$')

    # plt.tight_layout()
    # plt.show()

    # ==========================================
    # PLOT 3: Covariance Heatmaps (Uncertainty & Phase Mapping)
    # ==========================================
    fig3, axs_cov = plt.subplots(1, 3, figsize=(16, 6))
    fig3.suptitle("Weight Covariance Matrices $\\Sigma_w$ (Spatial Uncertainty vs Phase $s$)", fontsize=14)
    
    vmin_global = np.min(sigma_w)
    vmax_global = np.max(sigma_w)
    
    # --- Phase 's' Mapping Calculation ---
    num_basis = sigma_w.shape[1]
    alpha_s = 5.0  # The parameter you set in the extraction phase
    
    # Calculate the theoretical centers of the RBFs in the phase domain
    t_norm = np.linspace(0, 1, num_basis)
    centers_s = np.exp(-alpha_s * t_norm)
    
    # Select which ticks to display (e.g., every 5 indices + the last one)
    tick_positions = np.arange(0, num_basis, 5)
    if tick_positions[-1] != num_basis - 1:
        tick_positions = np.append(tick_positions, num_basis - 1)
        
    # Generate formatted string labels for the Phase 's'
    tick_labels_s = [f"{centers_s[idx]:.2f}" for idx in tick_positions]

    for dim in range(3):
        cax = axs_cov[dim].matshow(
            sigma_w[dim, :, :], 
            cmap='viridis', 
            vmin=vmin_global, 
            vmax=vmax_global
        )
        
        # Add padding to the title to make room for the top X-axis
        axs_cov[dim].set_title(f'{axes_labels[dim]}', pad=45, fontweight='bold')
        
        # -----------------------------------------------------
        # PRIMARY X-AXIS (Top): Mapped to Phase 's'
        # -----------------------------------------------------

        axs_cov[dim].set_xticks(tick_positions)
        axs_cov[dim].set_xlabel('Basis Function Index $j$', color='dimgray')
        axs_cov[dim].xaxis.set_label_position('top')
        axs_cov[dim].tick_params(axis='x', colors='dimgray')
        
        # -----------------------------------------------------
        # SECONDARY X-AXIS (Bottom): RBF Index 'j'
        # -----------------------------------------------------
        ax_bottom = axs_cov[dim].secondary_xaxis('bottom')

        ax_bottom.set_xticks(tick_positions)
        ax_bottom.set_xticklabels(tick_labels_s)
        ax_bottom.set_xlabel('Phase $s$ (1.00 = Start $\\rightarrow$ 0.01 = Goal)', color='darkred', fontweight='bold')
        ax_bottom.xaxis.set_label_position('bottom')
        ax_bottom.tick_params(axis='x', colors='darkred')

        # Y-AXIS
        axs_cov[dim].set_yticks(tick_positions)
        if dim == 0:
            axs_cov[dim].set_ylabel('Basis Function $i$', color='dimgray')
        


    plt.tight_layout()
    # Adjust top margin to fit the dual axis titles
    plt.subplots_adjust(top=0.82, right=0.88, wspace=0.3)
    cbar_ax = fig3.add_axes([0.93, 0.15, 0.015, 0.67])
    fig3.colorbar(cax, cax=cbar_ax, label='Covariance Value')
    plt.show()

if __name__ == "__main__":
    # Ensure this points to the correct location of your generated file
    file_name = "/home/user/exchange/ros2_ws/src/prodmp_processing/data/prodmp_cbf_model.npz" 
    load_and_analyze_prodmp(file_name)