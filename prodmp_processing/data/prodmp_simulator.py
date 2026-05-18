"""
prodmp_simulator.py

Forward Dynamics Simulator for ProDMP.
Executes Baseline, Spatial Generalization, and Temporal Generalization tests
to verify the mathematical robustness of the extracted ProDMP weights.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# --- DMP DYNAMIC PARAMETERS ---
ALPHA_Z = 25.0
BETA_Z = ALPHA_Z / 4.0  # Critically damped
ALPHA_S = 5.0  # Must match the alpha_s used in prodmp_extractor.py

def compute_rotation_matrix(n_d: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Computes minimal angle rotation matrix R between two direction vectors."""
    dot_prod = np.clip(np.dot(n_d, n), -1.0, 1.0)
    theta = np.arccos(dot_prod)
    
    if np.isclose(theta, 0.0): return np.eye(3)
    if np.isclose(theta, np.pi): return -np.eye(3)
    
    k = np.cross(n_d, n)
    k_norm = np.linalg.norm(k)
    if k_norm < 1e-6: return np.eye(3)
        
    k = k / k_norm
    S_k = np.array([
        [0, -k[2], k[1]],
        [k[2], 0, -k[0]],
        [-k[1], k[0], 0]
    ])
    
    R = np.eye(3) + np.sin(theta) * S_k + (1 - np.cos(theta)) * np.dot(S_k, S_k)
    return R

def compute_rbf_vector(s_val: float, num_basis: int, alpha_s: float = 1.0, overlap_factor: float = 1.0) -> np.ndarray:
    """Computes the Normalized RBF vector for a specific phase value 's'."""
    t_norm = np.linspace(0, 1, num_basis)
    c = np.exp(-alpha_s * t_norm)
    
    diffs = np.abs(np.diff(c))
    sigma = np.append(diffs, diffs[-1]) * overlap_factor
    
    psi = np.exp(-0.5 * ((s_val - c) / (sigma + 1e-8))**2)
    phi = psi / np.sum(psi) # No phase gating here to match extracted weights!
    return phi

def run_simulation(y0_nom, g_nom, mu_w, tau_new, y0_new, g_new, dt=0.01):
    """
    Generic Forward Euler Simulator for the DMP.
    Handles spatial scaling/rotation and temporal adjustments automatically.
    """
    num_basis = mu_w.shape[1]
    num_steps = int(tau_new / dt) + 1
    
    # 1. Nominal frame info (from training)
    gamma_nom = np.linalg.norm(g_nom - y0_nom) + 1e-5
    n_nom = (g_nom - y0_nom) / gamma_nom
    
    # 2. New target frame info (for execution)
    gamma_new = np.linalg.norm(g_new - y0_new) + 1e-5
    n_new = (g_new - y0_new) / gamma_new
    R_new = compute_rotation_matrix(n_nom, n_new)
    
    # 3. Initialization
    y = y0_new.copy()
    ydot = np.zeros(3)
    
    y_sim = np.zeros((num_steps, 3))
    time_array = np.zeros(num_steps)
    
    # 4. Integration Loop
    for i in range(num_steps):
        y_sim[i, :] = y
        
        t = i * dt
        time_array[i] = t
        
        # Exact Canonical Phase
        s = np.exp(-(ALPHA_S / tau_new) * t)
        
        # Extract Canonical Force
        phi_s = compute_rbf_vector(s, num_basis, ALPHA_S)
        f_canonical = np.dot(mu_w, phi_s) 
        
        # Scale and Rotate Force to Real Workspace
        f_real = gamma_new * np.dot(R_new, f_canonical)
        
        # System Dynamics
        yddot = (ALPHA_Z * (BETA_Z * (g_new - y) - tau_new * ydot) + f_real) / (tau_new**2)
        
        # Step Integration
        ydot = ydot + yddot * dt
        y = y + ydot * dt
        
    return time_array, y_sim

def test_prodmp_generalization(file_path: str):
    print(f"Loading ProDMP model from {file_path}...")
    data = np.load(file_path)
    barycenter = data['barycenter']
    tau_avg = float(data['tau_avg'])
    y0_nom = data['y0_nom']
    g_nom = data['g_nom']
    mu_w = data['mu_w']  
    
    dt_baseline = tau_avg / (len(barycenter) - 1)
    
    print("Running simulations...")
    # TEST 1: Baseline Reconstruction
    t_base, y_base = run_simulation(y0_nom, g_nom, mu_w, tau_avg, y0_nom, g_nom, dt=dt_baseline)
    
    # TEST 2: Spatial Generalization (Move target by +20cm in X, -10cm in Y, +15cm in Z)
    g_shifted = g_nom + np.array([1.0, -0.5, 0.7]) 
    t_spatial, y_spatial = run_simulation(y0_nom, g_nom, mu_w, tau_avg, y0_nom, g_shifted, dt=dt_baseline)
    
    # TEST 3: Temporal Generalization (Fast: half the time. Slow: double the time)
    t_fast, y_fast = run_simulation(y0_nom, g_nom, mu_w, tau_avg * 0.5, y0_nom, g_nom, dt=dt_baseline)
    t_slow, y_slow = run_simulation(y0_nom, g_nom, mu_w, tau_avg * 2.0, y0_nom, g_nom, dt=dt_baseline)
    
    # Plotting
    plot_generalization_results(barycenter, t_base, y_base, t_spatial, y_spatial, t_fast, y_fast, t_slow, y_slow, g_shifted)

def plot_generalization_results(barycenter, t_base, y_base, t_spatial, y_spatial, t_fast, y_fast, t_slow, y_slow, g_shifted):
    fig = plt.figure(figsize=(16, 9))
    fig.suptitle("ProDMP Generalization Tests: Spatial and Temporal Adaptation", fontsize=16, fontweight='bold')
    
    # --- 1. 3D Spatial Plot ---
    ax3d = fig.add_subplot(221, projection='3d')
    ax3d.set_title("3D Space: Proving Trajectory Invariance")
    
    # Original DBA
    ax3d.plot(barycenter[:, 0], barycenter[:, 1], barycenter[:, 2], color='gray', linewidth=5, alpha=0.4, label='Original DBA Barycenter')
    
    # Temporal Tests (These should perfectly overlap the gray line!)
    ax3d.plot(y_fast[:, 0], y_fast[:, 1], y_fast[:, 2], color='blue', linestyle='--', linewidth=2, label='Temporal Gen (Fast)')
    ax3d.plot(y_slow[:, 0], y_slow[:, 1], y_slow[:, 2], color='green', linestyle=':', linewidth=2, label='Temporal Gen (Slow)')
    
    # Spatial Test
    ax3d.plot(y_spatial[:, 0], y_spatial[:, 1], y_spatial[:, 2], color='red', linewidth=2, label='Spatial Gen (New Goal)')
    
    ax3d.scatter(barycenter[0, 0], barycenter[0, 1], barycenter[0, 2], color='black', s=80, label='Start')
    ax3d.scatter(barycenter[-1, 0], barycenter[-1, 1], barycenter[-1, 2], color='gray', s=80, label='Nominal Goal')
    ax3d.scatter(g_shifted[0], g_shifted[1], g_shifted[2], color='red', s=80, marker='*', label='Shifted Goal')
    
    ax3d.set_xlabel('X [m]')
    ax3d.set_ylabel('Y [m]')
    ax3d.set_zlabel('Z [m]')
    ax3d.legend(fontsize=8)
    
    # --- 2. Temporal 1D Plots ---
    axs = [fig.add_subplot(222), fig.add_subplot(223), fig.add_subplot(224)]
    axes_labels = ['X Axis', 'Y Axis', 'Z Axis']
    
    for dim in range(3):
        axs[dim].plot(t_base, y_base[:, dim], color='black', linewidth=2, label='Baseline')
        axs[dim].plot(t_spatial, y_spatial[:, dim], color='red', linewidth=2, label='Spatial Gen')
        axs[dim].plot(t_fast, y_fast[:, dim], color='blue', linestyle='--', label='Fast Gen (0.5x Time)')
        axs[dim].plot(t_slow, y_slow[:, dim], color='green', linestyle=':', label='Slow Gen (2.0x Time)')
        
        axs[dim].set_title(f"{axes_labels[dim]} Evolution over Time")
        axs[dim].set_ylabel("Position [m]")
        axs[dim].set_xlabel("Time [s]")
        axs[dim].grid(True, alpha=0.3)
        if dim == 0:
            axs[dim].legend(fontsize=8)
            
    plt.tight_layout()
    plt.subplots_adjust(top=0.9)
    plt.show()

if __name__ == "__main__":
    test_prodmp_generalization("prodmp_extracted_data.npz")