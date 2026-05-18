"""
prodmp_validator.py

Phase 1 Validation: Offline Statistical Reconstruction.
Verifies the ProDMP weights by reconstructing the forcing terms, 
calculating the 2-Sigma confidence bounds, and evaluating the RMSE.
"""

import numpy as np
import matplotlib.pyplot as plt

def compute_rbf_matrix_validation(s_phase, num_basis, alpha_s=5.0, overlap_factor=1.0):
    """Rebuilds the exact time-based RBF matrix used during extraction."""
    t_norm = np.linspace(0, 1, num_basis)
    c = np.exp(-alpha_s * t_norm)
    
    diffs = np.abs(np.diff(c))
    sigma = np.append(diffs, diffs[-1]) * overlap_factor
    
    s_col = s_phase.reshape(-1, 1)
    c = c.reshape(1, -1)
    sigma = sigma.reshape(1, -1)
    
    psi = np.exp(-0.5 * ((s_col - c) / (sigma + 1e-8))**2)
    psi_normalized = psi / np.sum(psi, axis=1, keepdims=True)
    # phi = psi_normalized * s_col
    phi = psi_normalized
    
    return phi

def validate_prodmp(file_path: str):
    # 1. Load Data
    data = np.load(file_path)
    aligned_f = data['aligned_f']  # Shape: (K, N, 3)
    s_phase = data['s_phase']      # Shape: (N,)
    mu_w = data['mu_w']            # Shape: (3, num_basis)
    sigma_w = data['sigma_w']      # Shape: (3, num_basis, num_basis)
    
    N = len(s_phase)
    num_basis = mu_w.shape[1]
    
    # 2. Rebuild the Design Matrix Phi(s)
    # NOTE: Ensure alpha_s matches the value you used in extraction (e.g., 5.0)
    Phi = compute_rbf_matrix_validation(s_phase, num_basis, alpha_s=5.0)
    
    # 3. Reconstruct Mean and Variance for the Forcing Terms
    mu_f_reconstructed = np.zeros((N, 3))
    sigma_f_reconstructed = np.zeros((N, 3))
    
    for dim in range(3):
        # Mean Forcing Term: \mu_f = \Phi * \mu_w
        mu_f_reconstructed[:, dim] = Phi @ mu_w[dim, :]
        
        # Variance of Forcing Term: \Sigma_f = \Phi * \Sigma_w * \Phi^T
        # We only need the diagonal (the variance at each specific time step)
        variance_matrix = Phi @ sigma_w[dim, :, :] @ Phi.T
        sigma_f_reconstructed[:, dim] = np.sqrt(np.diag(variance_matrix))

    # 4. Calculate Root Mean Square Error (RMSE) against the true mean
    true_mean_f = np.mean(aligned_f, axis=0)
    rmse = np.sqrt(np.mean((true_mean_f - mu_f_reconstructed)**2, axis=0))
    
    print("\n=== PHASE 1: RECONSTRUCTION METRICS ===")
    print(f"RMSE (X-axis): {rmse[0]:.4f}")
    print(f"RMSE (Y-axis): {rmse[1]:.4f}")
    print(f"RMSE (Z-axis): {rmse[2]:.4f}")
    if np.mean(rmse) < 0.1:
        print("-> SUCCESS: RMSE is exceptionally low. The weights accurately represent the mean.")
    else:
        print("-> WARNING: High RMSE. Check Ridge Regression regularization (lambda).")

    # 5. Plotting the 2-Sigma Validation Tube
    fig, axs = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    fig.suptitle("Phase 1 Validation: 95% Confidence Bounds ($2\sigma$) of Forcing Terms", fontsize=14)
    axes_labels = ['X Axis', 'Y Axis', 'Z Axis']
    
    for dim in range(3):
        # Plot original demonstrations
        for k in range(aligned_f.shape[0]):
            axs[dim].plot(s_phase, aligned_f[k, :, dim], color='gray', alpha=0.4, 
                          label='Original Demos' if k == 0 else "")
            
        # Plot Reconstructed Mean
        axs[dim].plot(s_phase, mu_f_reconstructed[:, dim], color='red', linewidth=2, label='Reconstructed Mean ($\mu_f$)')
        
        # Plot 2-Sigma Bounds (95% Confidence Interval)
        upper_bound = mu_f_reconstructed[:, dim] + 2 * sigma_f_reconstructed[:, dim]
        lower_bound = mu_f_reconstructed[:, dim] - 2 * sigma_f_reconstructed[:, dim]
        
        axs[dim].fill_between(s_phase, lower_bound, upper_bound, color='blue', alpha=0.2, label='$\pm 2\sigma$ Bound')
        
        axs[dim].set_ylabel(f"Force {axes_labels[dim]}")
        axs[dim].invert_xaxis()
        axs[dim].grid(True, alpha=0.3)
        if dim == 0:
            axs[dim].legend(loc="upper right")

    axs[2].set_xlabel('Phase $s$ (1.0 $\\rightarrow$ 0.0)')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Point this to your extracted data file
    validate_prodmp("prodmp_cbf_model.npz")