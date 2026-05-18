"""
prodmp_extractor.py

This module processes raw human demonstrations (generated), aligns their spatial geometry 
using DTW/DBA, safely extracts the DMP forcing terms in the real-time domain, 
and warps them into the normalized phase domain (s). 

The output is saved as a compressed .npz archive, ready to be loaded by a 
ROS2 real-time controller (C++ via cnpy, or Python via numpy) or used for 
ProDMP weight extraction.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator, UnivariateSpline, CubicSpline
from scipy.signal import savgol_filter
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

class ProDMPExtractor:
    def __init__(self, alpha_z=25.0, alpha_s: float = 1.0, dt=0.01):
        """
        Initializes the Extractor with DMP dynamic parameters.
        """
        self.alpha_z = alpha_z
        self.beta_z = alpha_z / 4.0
        self.alpha_s = alpha_s
        self.dt = dt

    @staticmethod
    def compute_rotation_matrix(n_d: np.ndarray, n: np.ndarray) -> np.ndarray:
        """
        Computes the minimal angle rotation matrix R between two direction vectors
        using the Rodrigues formula. Essential for spatial invariance.
        """
        dot_prod = np.clip(np.dot(n_d, n), -1.0, 1.0)
        theta = np.arccos(dot_prod)
        
        if np.isclose(theta, 0.0):
            return np.eye(3)
        elif np.isclose(theta, np.pi):
            # [Unverified] Fallback for exact 180-degree rotation.
            orthogonal_vector = np.array([1.0, 0.0, 0.0]) if not np.allclose(n_d, [1.0, 0.0, 0.0]) else np.array([0.0, 1.0, 0.0])
            k = np.cross(n_d, orthogonal_vector)
            k = k / np.linalg.norm(k)
            S_k = np.array([
                [0, -k[2], k[1]],
                [k[2], 0, -k[0]],
                [-k[1], k[0], 0]
            ])
            return -np.eye(3)
        
        k = np.cross(n_d, n)
        k_norm = np.linalg.norm(k)
        
        if k_norm < 1e-6:
            return np.eye(3)
            
        k = k / k_norm
        S_k = np.array([
            [0, -k[2], k[1]],
            [k[2], 0, -k[0]],
            [-k[1], k[0], 0]
        ])
        
        R = np.eye(3) + np.sin(theta) * S_k + (1 - np.cos(theta)) * np.dot(S_k, S_k)
        return R

    def preprocess_dataset(self, dataset, window_length=21, polyorder=3):
        """
        Applies a low-pass filter (Savitzky-Golay) to all raw spatial trajectories
        to remove high-frequency sensor noise BEFORE any DTW alignment.
        """
        cleaned_dataset = []
        for t, p in dataset:
        # Dynamic window size to prevent errors on short trajectories
            w = min(window_length, len(p) - 1 if len(p) % 2 == 0 else len(p))
            if w % 2 == 0:
                w -= 1
            if w <= polyorder:
                w = polyorder + 2 if (polyorder + 2) % 2 != 0 else polyorder + 3
                
            p_smooth = np.zeros_like(p)
            for i in range(3):
                p_smooth[:, i] = savgol_filter(p[:, i], window_length=w, polyorder=polyorder)
            cleaned_dataset.append((t, p_smooth))
        return cleaned_dataset


    def _compute_dtw(self, traj_a, traj_b):
        """Computes the Dynamic Time Warping path using Euclidean Distance."""
        n, m = len(traj_a), len(traj_b)
        D = np.full((n + 1, m + 1), np.inf)
        D[0, 0] = 0
        tb = np.zeros((n + 1, m + 1), dtype=int)
        
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                dist = np.linalg.norm(traj_a[i-1] - traj_b[j-1])
                costs = [D[i-1, j-1], D[i-1, j], D[i, j-1]]
                best = np.argmin(costs)
                D[i, j] = dist + costs[best]
                tb[i, j] = best
                
        path = []
        i, j = n, m
        while i > 0 and j > 0:
            path.append((i - 1, j - 1))
            step = tb[i, j]
            if step == 0:
                i, j = i-1, j-1
            elif step == 1:
                i -= 1
            else:
                j -= 1
        return D[n, m], path[::-1]

    def _update_barycenter(self, current_avg, dataset, paths):
        """Arithmetic mean update step for DBA (DTW Barycenter Averaging)."""
        new_avg = np.zeros_like(current_avg)
        counts = np.zeros(len(current_avg))
        for k, path in enumerate(paths):
            traj_k = dataset[k][1] 
            for idx_k, idx_avg in path:
                new_avg[idx_avg] += traj_k[idx_k]
                counts[idx_avg] += 1
        for j in range(len(current_avg)):
            if counts[j] > 0: 
                new_avg[j] /= counts[j]
        return new_avg

    def run_dba(self, dataset, max_iter=20, epsilon=1e-5):
        """
        Executes DBA optimization to find the mean spatial shape (Barycenter).
        Applies a gentle smoothing filter to prevent jagged artifacts.
        """
        barycenter = dataset[0][1].copy()
        best_paths = []
        
        window_length = min(21, len(barycenter) - 1 if len(barycenter) % 2 == 0 else len(barycenter))
        if window_length % 2 == 0: 
            window_length -= 1
        
        for i in range(max_iter):
            old_barycenter = barycenter.copy()
            paths = []
            for traj in dataset:
                _, path = self._compute_dtw(traj[1], barycenter)
                paths.append(path)
                
            barycenter = self._update_barycenter(old_barycenter, dataset, paths)
            
            if window_length > 3:
                barycenter = savgol_filter(barycenter, window_length=window_length, polyorder=3, axis=0)
                
            spatial_shift = np.mean(np.linalg.norm(barycenter - old_barycenter, axis=1))
            print(f"[DBA] Iteration {i}: Average Spatial Shift = {spatial_shift:.6f} m")
            best_paths = paths
            
            if spatial_shift < epsilon:
                print(f"[DBA] Convergence reached at iteration {i}.")
                break            
                
        return barycenter, best_paths

    # def compute_and_warp_dynamics(self, dataset, barycenter, paths):
    #     """
    #     1. Computes Forces and Derivatives in the original time domain (zero numerical artifacts).
    #     2. Smooths the extracted forces to simulate robot inertia (Control Space Filtering).
    #     3. Uses DTW mapping to warp Space and Forces onto the Barycenter Phase.
    #     """
    #     N = len(barycenter)
    #     s_phase = np.linspace(0, 1, N)
        
    #     aligned_y = []
    #     aligned_f = []
    #     orig_f_list = [] 
    #     orig_t_list = [] 
        
    #     for k, path in enumerate(paths):
    #         t_orig, y_orig = dataset[k]
            
    #         # --- PHASE 1: DYNAMIC INVERSION IN ORIGINAL TIME ---
    #         tau_k = t_orig[-1] 
    #         dt = t_orig[1] - t_orig[0] 
            
    #         ydot_orig = np.gradient(y_orig, dt, axis=0)
    #         yddot_orig = np.gradient(ydot_orig, dt, axis=0)
            
    #         g = y_orig[-1, :] 
            
    #         # Original noisy force f(t) from kinematics
    #         f_orig_noisy = (tau_k**2) * yddot_orig - (self.alpha_z * self.beta_z) * (g - y_orig) + (self.alpha_z * tau_k) * ydot_orig
            
    #         # Control Space Filtering: Smooth the force command
    #         window_f = min(51, len(f_orig_noisy) - 1 if len(f_orig_noisy) % 2 == 0 else len(f_orig_noisy))
    #         if window_f % 2 == 0: 
    #             window_f -= 1
            
    #         f_orig = savgol_filter(f_orig_noisy, window_length=window_f, polyorder=3, axis=0)

    #         # Save pre-warping data for potential validation/plotting
    #         orig_f_list.append(f_orig)
    #         orig_t_list.append(t_orig)
            
    #         # --- PHASE 2: WARPING TOWARDS PHASE S ---
    #         path_array = np.array(path)
    #         orig_idx, bary_idx = path_array[:, 0], path_array[:, 1]
            
    #         unique_bary = np.unique(bary_idx)
    #         mean_orig = [np.mean(orig_idx[bary_idx == b]) for b in unique_bary]
            
    #         map_bary_to_orig = interp1d(unique_bary, mean_orig, kind='linear', fill_value="extrapolate")
    #         continuous_orig_indices = map_bary_to_orig(np.arange(N))
            
    #         x_orig_idx = np.arange(len(y_orig))
            
    #         interp_y = interp1d(x_orig_idx, y_orig, axis=0, kind='linear', fill_value="extrapolate")
    #         interp_f = interp1d(x_orig_idx, f_orig, axis=0, kind='linear', fill_value="extrapolate")
            
    #         y_aligned = interp_y(continuous_orig_indices)
    #         f_aligned = interp_f(continuous_orig_indices)
            
    #         aligned_y.append(y_aligned)
    #         aligned_f.append(f_aligned)

    #     return np.array(aligned_y), np.array(aligned_f), s_phase, orig_f_list, orig_t_list
    
    def compute_and_warp_dynamics(self, cleaned_dataset: list, barycenter: np.ndarray, paths: list, taus: list):
        """
        Executes the formal pipeline:
        1. Temporal Equivalency (tau_avg)
        2. Resampling to barycenter length (N)
        3. Kinematic derivation
        4. Pure dynamic inversion
        5. Frame projection (Rotation & Scaling)
        """
        tau_avg = np.mean(taus)
        N = len(barycenter)
        t_avg = np.linspace(0, tau_avg, N)
        
        # 1. Canonical System Phase
        s_phase = np.exp(-(self.alpha_s / tau_avg) * t_avg)
        
        aligned_y = []
        aligned_ydot = []
        aligned_yddot = []
        
        # 2 & 3. Resampling and Analytical Derivation
        for i, (t_orig, p) in enumerate(cleaned_dataset):
            path = paths[i]
            n_orig = len(t_orig) # Lunghezza massima dell'array originale
            
            # Sicurezza: Clampa (limita) gli indici per non superare mai n_orig - 1
            clamped_path_indices = [min(idx_orig, n_orig - 1) for _, idx_orig in path]
            
            # Mappa i tempi originali agli indici clampati
            t_mapped = np.array([t_orig[idx] for idx in clamped_path_indices])
            _, unique_indices = np.unique(t_mapped, return_index=True)
            
            # Ordina gli unique_indices per mantenere la sequenza temporale corretta
            unique_indices = np.sort(unique_indices) 
            
            t_mapped_unique = t_mapped[unique_indices]
            
            # Estrai le posizioni usando gli indici clampati e resi unici
            p_mapped_unique = np.array([p[clamped_path_indices[idx]] for idx in unique_indices])
            
            # Evita errori se unique_indices riduce troppo l'array
            if len(t_mapped_unique) < 2:
                raise ValueError(f"Dimostrazione {i} collassata dal DTW a meno di 2 punti validi.")

            y_resampled = np.zeros((N, 3))
            y_vel = np.zeros((N, 3))
            y_acc = np.zeros((N, 3))
            
            for dim in range(3):
                # PCHIP to maintain monotonicity
                interpolator = PchipInterpolator(t_mapped_unique, p_mapped_unique[:, dim])
                y_resampled[:, dim] = interpolator(np.linspace(t_mapped_unique[0], t_mapped_unique[-1], N))
                
                # Analytical derivatives via Spline
                spline = UnivariateSpline(t_avg, y_resampled[:, dim], s=1e-4)
                y_vel[:, dim] = spline.derivative(n=1)(t_avg)
                y_acc[:, dim] = spline.derivative(n=2)(t_avg)
                
            aligned_y.append(y_resampled)
            aligned_ydot.append(y_vel)
            aligned_yddot.append(y_acc)

        # 4 & 5. Dynamic Inversion and Projection to Canonical Frame
        aligned_f = []
        
        # Define nominal frame from barycenter
        y0_nom = barycenter[0, :]
        g_nom = barycenter[-1, :]
        dir_nom = g_nom - y0_nom
        gamma_nom = np.linalg.norm(dir_nom) + 1e-5
        n_nom = dir_nom / gamma_nom

        for i in range(len(aligned_y)):
            y = aligned_y[i]
            ydot = aligned_ydot[i]
            yddot = aligned_yddot[i]
            
            y0_i = y[0, :]
            g_i = y[-1, :]
            
            dir_i = g_i - y0_i
            gamma_i = np.linalg.norm(dir_i) + 1e-5
            n_i = dir_i / gamma_i
            
            # Compute R_i to align nominal direction to current demonstration direction
            R_i = self.compute_rotation_matrix(n_nom, n_i)
            
            f_canonical = np.zeros_like(y)
            
            for step in range(N):
                # Raw Dynamic Inversion using tau_avg
                f_raw = (tau_avg**2) * yddot[step] - (self.alpha_z * self.beta_z) * (g_i - y[step]) + (self.alpha_z * tau_avg) * ydot[step]
                
                # Spatial Invariance: Apply inverse rotation (R^T) and magnitude scaling
                f_canonical[step] = (1.0 / gamma_i) * np.dot(R_i.T, f_raw)
                
            aligned_f.append(f_canonical)

        return np.array(aligned_y), np.array(aligned_f), s_phase, tau_avg, (y0_nom, g_nom)

    def compute_rbf_matrix(self, s_phase, num_basis, overlap_factor=1.0):
        """
        Generates the normalized Gaussian Radial Basis Function matrix (Phi).
        """

        t_norm = np.linspace(0, 1, num_basis)
        c = np.exp(-self.alpha_s * t_norm)
        # 3. Larghezze Dinamiche (sigma): proporzionali alla distanza tra i centri
        # Poiché i centri si comprimono verso s=0, anche le campane devono restringersi
        diffs = np.abs(np.diff(c))
        sigma = np.append(diffs, diffs[-1]) * overlap_factor
        c = c.reshape(1, -1)
        sigma = sigma.reshape(1, -1)

        # c = np.linspace(0, 1, num_basis)
        # delta_c = c[1] - c[0]
        # sigma = delta_c * overlap_factor
        
        # Reshape for broadcasting: s_phase (T, 1) and c (num_basis,)
        s_col = s_phase.reshape(-1, 1)
        psi = np.exp(-0.5 * ((s_col - c) / sigma)**2)
        
        # Normalize so the sum of basis functions at any phase equals 1
        psi_normalized = psi / np.sum(psi, axis=1, keepdims=True)

        # 6. Moltiplicatore di Fase per la stabilità asintotica al Goal
        # phi = psi_normalized * s_col
        phi = psi_normalized
        return phi

    def extract_prodmp_weights(self, aligned_f, phi, lambda_reg=1e-5):
        """
        Performs Ridge Regression to extract weights for each demonstration,
        then computes the statistical mean and covariance across demonstrations.
        """
        K, T, D = aligned_f.shape
        num_basis = phi.shape[1]
        
        all_weights = np.zeros((K, D, num_basis))
        
        # Precompute the pseudo-inverse for Ridge Regression
        # Formula: (Phi^T * Phi + lambda * I)^-1 * Phi^T
        phi_t_phi = np.dot(phi.T, phi)
        ridge_penalty = lambda_reg * np.eye(num_basis)
        pseudo_inv = np.dot(np.linalg.inv(phi_t_phi + ridge_penalty), phi.T)
        
        # 1. Ridge Regression per demonstration (K) and per axis (D)
        for k in range(K):
            for d in range(D):
                f_kd = aligned_f[k, :, d] 
                w_kd = np.dot(pseudo_inv, f_kd) 
                all_weights[k, d, :] = w_kd
                
        # 2. Statistical Aggregation
        mu_w = np.zeros((D, num_basis))
        sigma_w = np.zeros((D, num_basis, num_basis))
        
        for d in range(D):
            weights_d = all_weights[:, d, :] 
            
            # Mean of the weights
            mu_w[d] = np.mean(weights_d, axis=0)
            
            # Sample Covariance of the weights
            if K > 1:
                centered_w = weights_d - mu_w[d]
                sigma_w[d] = np.dot(centered_w.T, centered_w) / (K - 1)
            else:
                sigma_w[d] = np.eye(num_basis) * 1e-6 # Fallback if only 1 demo
                
        return mu_w, sigma_w
    
    def save_dataset(self, filename, barycenter, s_phase, aligned_y, aligned_f, taus, nominal_pts, mu_w, sigma_w):
        """
        Saves the core processed data and the ProDMP statistical weights 
        to a compressed .npz archive.
        """
        filepath = f"{filename}.npz"

        tau_avg = np.mean(taus)
        y0_nom, g_nom = nominal_pts

        np.savez_compressed(
            filepath,
            barycenter=barycenter,    
            s_phase=s_phase,          
            aligned_y=aligned_y,      
            aligned_f=aligned_f,      
            execution_times=taus,
            tau_avg=tau_avg,
            y0_nom=y0_nom,
            g_nom=g_nom,
            mu_w=mu_w,                # Shape: (3, num_basis)
            sigma_w=sigma_w           # Shape: (3, num_basis, num_basis)
        )
        print(f"[IO] Dataset successfully saved to {filepath}")
        print(f"     -> Barycenter shape: {barycenter.shape}")
        print(f"     -> Weight Mean shape: {mu_w.shape}")
        print(f"     -> Weight Cov shape: {sigma_w.shape}")


# ==========================================
# VALIDATION & PLOTTING UTILITIES
# ==========================================
class DMPVisualizer:
    @staticmethod
    def simulate_dmp_forward_phase(f_aligned, s_phase, start_pos, goal_pos, tau, alpha_z=25.0):
        """
        Validates dynamic consistency by simulating the DMP driven by phase s.
        Attempts to regenerate the aligned spatial geometry y(s).
        """
        beta_z = alpha_z / 4.0 
        N = len(s_phase)
        dt = tau / (N - 1) 
        
        y_sim = np.zeros((N, 3))
        ydot_sim = np.zeros((N, 3))
        y_sim[0] = start_pos
        ydot_sim[0] = np.zeros(3)
        
        for i in range(N - 1):
            f_current = f_aligned[i]
            yddot = (alpha_z * (beta_z * (goal_pos - y_sim[i]) - tau * ydot_sim[i]) + f_current) / (tau**2)
            
            ydot_sim[i+1] = ydot_sim[i] + yddot * dt
            y_sim[i+1] = y_sim[i] + ydot_sim[i] * dt
            
        return y_sim

    @staticmethod
    def plot_forward_phase_validation(s_phase, y_aligned, y_sim_phase):
        fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        fig.suptitle("Latent Space Validation: Phase-Driven Forward Integration", 
                     fontsize=14, fontweight='bold', color='darkblue')
        
        labels = ['X-Axis', 'Y-Axis', 'Z-Axis']
        
        for dim in range(3):
            axes[dim].plot(s_phase, y_aligned[:, dim], color='black', linewidth=2.5, 
                           label='Expected Geometry $y_{aligned}(s)$')
            axes[dim].plot(s_phase, y_sim_phase[:, dim], color='#1f77b4', linewidth=2, linestyle='--', 
                           label='Simulated via $f(s)$')
            axes[dim].set_ylabel(labels[dim], fontweight='bold')
            axes[dim].grid(True, linestyle='--', alpha=0.5)
            if dim == 0:
                axes[dim].legend(loc='lower right')
                
        axes[2].set_xlabel('Normalized Phase s [0 -> 1]', fontweight='bold')
        plt.tight_layout()
        plt.show()

# ==========================================
# SYNTHETIC DATA GENERATOR (MOCK)
# ==========================================
def generate_human_like_dataset(num_demos=6, start_pt=np.array([0., 0., 0.]), goal_pt=np.array([1., 1., 1.])):
    """Mock generator for standalone execution."""
    trajectories, tau_list = [], []
    dt=0.01

    # Modifica nel ciclo for di generate_human_like_dataset:
    noise_start = np.random.normal(0, 0.05, 3) # 5 cm di rumore
    noise_goal = np.random.normal(0, 0.05, 3) 
    noise_goal = np.array([0.0, 0.0, 0.0])

    noisy_start_pt = start_pt + noise_start
    noisy_goal_pt = goal_pt + noise_goal

    direction = noisy_goal_pt - noisy_start_pt
    length = np.linalg.norm(direction)
    dir_norm = direction / length
    
    ref_vec = np.array([0.0, 0.0, 1.0]) 
    if np.allclose(dir_norm, ref_vec) or np.allclose(dir_norm, -ref_vec):
        ref_vec = np.array([0.0, 1.0, 0.0])
        
    ortho_1 = np.cross(dir_norm, ref_vec)
    ortho_1 /= np.linalg.norm(ortho_1)
    ortho_2 = np.cross(dir_norm, ortho_1)
    
    for _ in range(num_demos):
        tau_k = max(1.0, np.random.normal(3.0, 0.5))
        tau_list.append(tau_k)
        num_steps = int(tau_k / dt)
        t = np.linspace(0, tau_k, num_steps)
        
        num_viapoints = np.random.randint(2, 5) 
        s_viapoints = np.sort(np.random.uniform(0.2, 0.8, num_viapoints))
        s_knots = np.concatenate(([0.0], s_viapoints, [1.0]))
        
        p_knots = np.zeros((len(s_knots), 3))
        p_knots[0] = start_pt
        p_knots[-1] = goal_pt
        
        for i, s in enumerate(s_viapoints):
            p_knots[i+1] = start_pt + s * direction + np.random.normal(0, 0.005) * ortho_1 + np.random.normal(0, 0.005) * ortho_2
            
        p_smooth = CubicSpline(s_knots, p_knots, bc_type='clamped')(t / tau_k)
        noise = np.random.normal(0.0, 0.001, size=(num_steps, 3))
        trajectories.append((t, p_smooth + noise))
        
    return trajectories, tau_list

# ==========================================
# MAIN EXECUTION (Usage Example)
# ==========================================
if __name__ == "__main__":
    print("1. Generating Synthetic Human Dataset...")
    dataset, taus = generate_human_like_dataset(num_demos=6)

    # Instantiate the ROS2-ready Extractor
    extractor = ProDMPExtractor()

    print("2. Pre-processing: Applying Spatial Filtering...")
    cleaned_dataset = extractor.preprocess_dataset(dataset)
    
    print("3. Running DBA Optimization...")
    barycenter, paths = extractor.run_dba(cleaned_dataset, max_iter=20, epsilon=1e-5)
    
    print("4. Computing Dynamics and Warping to Phase...")
    # [Fix] Added 'taus' to the function call and captured 'nominal_pts'
    aligned_y, aligned_f, s_phase, tau_avg, nominal_pts = extractor.compute_and_warp_dynamics(cleaned_dataset, barycenter, paths, taus)

    print("5. Extracting ProDMP Probabilistic Weights...")
    # Define number of basis functions (hyperparameter)
    NUM_BASIS = 30 
    phi = extractor.compute_rbf_matrix(s_phase, num_basis=NUM_BASIS)
    
    # Extract mean and covariance of weights
    mu_w, sigma_w = extractor.extract_prodmp_weights(aligned_f, phi, lambda_reg=1e-5)

    print("6. Saving extracted data for ROS2 real-time node...")
    # [Fix] Passed all required arguments according to the updated signature
    extractor.save_dataset("prodmp_extracted_data", barycenter, s_phase, aligned_y, aligned_f, taus, nominal_pts, mu_w, sigma_w)

    # --- Optional: Verification ---
    print("\n[Validation] Running Phase-Driven Forward Dynamics Validation...")
    start_point = dataset[0][1][0]
    goal_point = dataset[0][1][-1]
    
    # [Note] Forward simulation function currently expects f_aligned directly. 
    # For a full ProDMP validation later, you will reconstruct f(s) from mu_w.
    y_sim_phase = DMPVisualizer.simulate_dmp_forward_phase(aligned_f[0], s_phase, start_point, goal_point, taus[0])
    DMPVisualizer.plot_forward_phase_validation(s_phase, aligned_y[0], y_sim_phase)