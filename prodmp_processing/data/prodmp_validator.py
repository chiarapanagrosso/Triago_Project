"""
prodmp_validator.py

Phase 1 Validation: Offline Statistical Reconstruction.
Verifies the ProDMP weights by reconstructing the forcing terms, 
calculating the 2-Sigma confidence bounds, and evaluating the variance.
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
    
    # CRITICAL: Re-apply the phase multiplier for stability
    phi = psi_normalized * s_col 
    return phi

def validate_prodmp(file_path: str):
    print(f"Loading data from {file_path}...")
    data = np.load(file_path, allow_pickle=True)
    
    s_phase = data['s_phase_nominal']
    mu_w = data['mu_w']
    sigma_w = data['sigma_w']
    raw_weights = data['raw_weights']  # Shape: (M, 3, num_basis)
    
    num_basis = mu_w.shape[1]
    M = raw_weights.shape[0]
    N = len(s_phase)
    
    # 1. Rebuild RBF Matrix
    phi = compute_rbf_matrix_validation(s_phase, num_basis, alpha_s=5.0, overlap_factor=1.0)
    
    # 2. Reconstruct the Mean Forcing Term (mu_f)
    mu_f_reconstructed = np.dot(phi, mu_w.T)
    
    # 3. Reconstruct Individual Forcing Terms from raw weights
    f_m_reconstructed = np.zeros((M, N, 3))
    for m in range(M):
        f_m_reconstructed[m] = np.dot(phi, raw_weights[m].T)
        
    # 4. Calculate Phase-Dependent Variance (Sigma_f(s))
    sigma_f_reconstructed = np.zeros((N, 3))
    for dim in range(3):
        for i in range(N):
            phi_i = phi[i, :].reshape(1, -1)
            var_i = np.dot(phi_i, np.dot(sigma_w[dim], phi_i.T))
            sigma_f_reconstructed[i, dim] = np.sqrt(np.clip(var_i[0, 0], 0, None))

    # 5. Plotting the 2-Sigma Validation Tube
    fig, axs = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    fig.suptitle("Phase 1 Validation: 95% Confidence Bounds ($2\sigma$) of Forcing Terms", fontsize=14)
    axes_labels = ['X Axis', 'Y Axis', 'Z Axis']
    
    for dim in range(3):
        # Plot individual reconstructed forcing terms (showing dynamic variance!)
        for k in range(M):
            axs[dim].plot(s_phase, f_m_reconstructed[k, :, dim], color='gray', alpha=0.4, 
                          label='Learned Individual Demos' if k == 0 else "")
            
        # Plot Reconstructed Mean
        axs[dim].plot(s_phase, mu_f_reconstructed[:, dim], color='red', linewidth=2, label='Mean ($\mu_f$)')
        
        # Plot 2-Sigma Bounds
        upper_bound = mu_f_reconstructed[:, dim] + 3 * sigma_f_reconstructed[:, dim]
        lower_bound = mu_f_reconstructed[:, dim] - 3 * sigma_f_reconstructed[:, dim]
        
        axs[dim].fill_between(s_phase, lower_bound, upper_bound, color='blue', alpha=0.2, label='$\pm 3\sigma$ Bound')
        
        axs[dim].set_ylabel(f"Force {axes_labels[dim]}")
        axs[dim].invert_xaxis()  # Phase goes from 1 to 0
        if dim == 0:
            axs[dim].legend(loc="upper right")
            
    axs[2].set_xlabel("Phase variable $s$ (1 = Start, 0 = Goal)")
    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    plt.show()

if __name__ == "__main__":
    validate_prodmp("prodmp_extracted_data.npz")