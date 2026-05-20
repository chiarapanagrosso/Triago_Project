"""
prodmp_analyzer.py

Loads and visualizes the ProDMP extracted data.
Provides 3D spatial plots (Raw vs Barycenter) and covariance heatmaps.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def load_and_analyze_prodmp(file_path: str):
    # 1. Load the compressed dataset (allow_pickle for object arrays)
    try:
        data = np.load(file_path, allow_pickle=True)
        print(f"Data successfully loaded from {file_path}")
    except FileNotFoundError:
        print(f"Error: Could not find {file_path}")
        return

    # Extract variables
    barycenter = data['barycenter']
    s_phase = data['s_phase_nominal']
    mu_w = data['mu_w']
    sigma_w = data['sigma_w']
    raw_y = data['raw_y'] # List/Array of variable-length raw trajectories
    
    M = raw_y.shape[0]

    print(f"\n--- DATASET OVERVIEW ---")
    print(f"Number of Demonstrations: {M}")
    print(f"Barycenter Length (N): {barycenter.shape[0]}")
    print(f"Mean Weights (mu_w) Shape: {mu_w.shape}")
    print(f"Covariance (sigma_w) Shape: {sigma_w.shape}")

    # ==========================================
    # PLOT 1: 3D Spatial Trajectories (Raw vs DBA Mean)
    # ==========================================
    fig1 = plt.figure(figsize=(10, 8))
    ax3d = fig1.add_subplot(111, projection='3d')
    ax3d.set_title("3D Spatial Geometry: Raw Demos vs DBA Barycenter")

    for k in range(M):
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

    # ==========================================
    # PLOT 2: Covariance Matrix Heatmap (sigma_w)
    # ==========================================
    fig2, axs_cov = plt.subplots(1, 3, figsize=(16, 6))
    fig2.suptitle("Weight Covariance Matrices $\Sigma_w$ (Variance over RBFs)", fontsize=16)

    axes_labels = ['X Axis', 'Y Axis', 'Z Axis']
    num_basis = sigma_w.shape[1]

    # Pre-compute ticks for phase representation
    num_ticks = 5
    tick_positions = np.linspace(0, num_basis - 1, num_ticks, dtype=int)
    tick_labels_s = [f"{s_phase[int(pos * len(s_phase) / num_basis)]:.2f}" for pos in tick_positions]
    vmin_global = np.min(sigma_w)
    vmax_global = np.max(sigma_w)
    for dim in range(3):
        cov_matrix = sigma_w[dim]
        im = axs_cov[dim].imshow(cov_matrix, cmap='viridis', origin='upper', 
                                 aspect='auto', vmin=vmin_global, vmax=vmax_global)
        # Using a diverging colormap or a sequential one for variance
        # im = axs_cov[dim].imshow(cov_matrix, cmap='viridis', origin='upper', aspect='auto')
        axs_cov[dim].set_title(f"$\Sigma_w$ for {axes_labels[dim]}")

        axs_cov[dim].set_xticks(tick_positions)
        axs_cov[dim].set_xlabel('Basis Function Index $j$', color='dimgray')
        axs_cov[dim].xaxis.set_label_position('top')
        axs_cov[dim].tick_params(axis='x', colors='dimgray')
        
        ax_bottom = axs_cov[dim].secondary_xaxis('bottom')
        ax_bottom.set_xticks(tick_positions)
        ax_bottom.set_xticklabels(tick_labels_s)
        ax_bottom.set_xlabel('Phase $s$ (1.00 $\\rightarrow$ 0.00)', color='darkred', fontweight='bold')
        ax_bottom.xaxis.set_label_position('bottom')
        ax_bottom.tick_params(axis='x', colors='darkred')


        axs_cov[dim].set_yticks(tick_positions)
        if dim == 0:
            axs_cov[dim].set_ylabel('Basis Function $i$', color='dimgray')
            
    plt.tight_layout()
    plt.subplots_adjust(top=0.82, right=0.88, wspace=0.3)
    cbar_ax = fig2.add_axes([0.93, 0.15, 0.015, 0.6])
    fig2.colorbar(im, cax=cbar_ax, label='Variance')

    plt.show()

if __name__ == "__main__":
    load_and_analyze_prodmp("prodmp_extracted_data.npz")