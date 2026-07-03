"""
prodmp_extractor.py

This module implements the dual-path ProDMP extraction pipeline based on 
recent LfD literature (e.g., Cai & Liu, 2023). It processes raw human 
demonstrations (generated via kinesthetic teaching or haptic teleoperation) to:
1. Extract the geometric mean trajectory using DTW/DBA.
2. Train a baseline DMP on the DBA average to extract the mean weights (mu_w).
3. Train individual DMPs on the RAW time-domain data to preserve real physical 
   accelerations/forces, extracting individual weights.
4. Compute the covariance matrix (Sigma_w) representing the safe movement variance.

The output is saved as a compressed .npz archive, ready to be loaded by a 
ROS2 real-time CBF/CLF QP controller.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline, UnivariateSpline, PchipInterpolator
from scipy.signal import savgol_filter, butter, filtfilt
from typing import List, Tuple, Dict

# Single source of truth for the ProDMP math (basis, encoding, scaling, rollout).
# Works both as an installed package module and when run standalone.
try:
    from prodmp_processing.prodmp_core import ProDMP, ProDMPConfig, compute_rotation_matrix
except ImportError:  # pragma: no cover - standalone execution fallback
    from prodmp_core import ProDMP, ProDMPConfig, compute_rotation_matrix

# Optional accelerators for the (expensive) DBA/DTW step. Both degrade gracefully:
# if not installed, the code falls back to a pure-Python DTW and serial execution.
#   pip install dtaidistance joblib
try:
    from dtaidistance import dtw as _dtai_dtw, dtw_ndim as _dtai_dtw_ndim
    _HAVE_DTAIDISTANCE = True
except Exception:  # pragma: no cover
    _HAVE_DTAIDISTANCE = False

try:
    from joblib import Parallel, delayed
    _HAVE_JOBLIB = True
except Exception:  # pragma: no cover
    _HAVE_JOBLIB = False


def _dtw_warping_path_python(traj_a: np.ndarray, traj_b: np.ndarray, dtw_window: int = None):
    """Pure-Python multivariate DTW returning the warping path [(i_a, j_b), ...].

    Fallback used only when dtaidistance is not available. Supports an optional
    Sakoe-Chiba band (dtw_window) to bound the warping and reduce cost.
    """
    n, m = len(traj_a), len(traj_b)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    tb = np.zeros((n + 1, m + 1), dtype=np.int8)
    for i in range(1, n + 1):
        j_lo, j_hi = 1, m
        if dtw_window:
            j_lo = max(1, i - int(dtw_window))
            j_hi = min(m, i + int(dtw_window))
        for j in range(j_lo, j_hi + 1):
            dist = float(np.linalg.norm(traj_a[i - 1] - traj_b[j - 1]))
            c_diag, c_up, c_left = D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]
            if c_diag <= c_up and c_diag <= c_left:
                D[i, j] = dist + c_diag; tb[i, j] = 0
            elif c_up <= c_left:
                D[i, j] = dist + c_up; tb[i, j] = 1
            else:
                D[i, j] = dist + c_left; tb[i, j] = 2
    path = []
    i, j = n, m
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        step = tb[i, j]
        if step == 0:
            i, j = i - 1, j - 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    return path[::-1]


def compute_warping_path(traj_a: np.ndarray, traj_b: np.ndarray, dtw_window: int = None):
    """Return the DTW warping path [(i_a, j_b), ...] mapping traj_a onto traj_b.

    Uses dtaidistance's C-accelerated multivariate DTW when available (orders of
    magnitude faster than the Python DP), otherwise the pure-Python fallback.
    Module-level (not a bound method) so it is cheap to ship to joblib workers.
    """
    if _HAVE_DTAIDISTANCE:
        a = np.ascontiguousarray(traj_a, dtype=np.double)
        b = np.ascontiguousarray(traj_b, dtype=np.double)
        # inner_dist='euclidean' matches the pure-Python L2 fallback (dtaidistance
        # otherwise defaults to squared euclidean, which yields a different warp).
        kwargs = {"inner_dist": "euclidean"}
        if dtw_window:
            kwargs["window"] = int(dtw_window)
        try:
            _, paths = _dtai_dtw_ndim.warping_paths_fast(a, b, **kwargs)
            return _dtai_dtw.best_path(paths)
        except Exception:
            try:
                return _dtai_dtw_ndim.warping_path(a, b, **kwargs)
            except Exception:
                pass
    return _dtw_warping_path_python(traj_a, traj_b, dtw_window)


def apply_zero_padding(dataset: List[Tuple[np.ndarray, np.ndarray]], pad_time: float = 1.5):
    """
    Appends stationary data to the end of each demonstration.
    Simulates the human holding the robot perfectly still at the goal.
    """
    padded_dataset = []
    padded_taus = []
    
    for t, y in dataset:
        dt = t[1] - t[0]
        pad_steps = int(pad_time / dt)
        
        # Create extra time steps
        t_pad = t[-1] + np.linspace(dt, pad_time, pad_steps)
        t_new = np.concatenate([t, t_pad])
        
        # Duplicate the final position for the extra time steps
        y_pad = np.tile(y[-1, :], (pad_steps, 1))
        y_new = np.vstack([y, y_pad])
        
        padded_dataset.append((t_new, y_new))
        padded_taus.append(t_new[-1])
        
    return padded_dataset, padded_taus

class ProDMPExtractor:
    def __init__(self, alpha_z: float = 30.0, alpha_s: float = 1.5, dt: float = 0.01,
                 solver: str = 'ridge', cov_shrinkage: float = 0.1,
                 cov_floor: float = 1e-8):
        """
        Initializes the Extractor with DMP dynamic parameters.

        Args:
            alpha_z (float): Spring constant for the canonical dynamical system.
            alpha_s (float): Phase decay constant.
            dt (float): Nominal control timestep.
            solver (str): Regression solver for the forcing weights, 'lwr' or 'ridge'.
                Default 'lwr' (locally weighted regression, as in the reference ProDMP
                papers): each kernel weight is fit independently. Its only weakness is a
                poor fit at the very start of the motion IF the phase decays too fast
                (high alpha_s starves the early, high-phase kernels of samples); this is
                solved by using alpha_s ~= 2.0-2.5 (see alpha_s), after which LWR matches
                the joint 'ridge' fit. 'ridge' remains available as an alternative.
            cov_shrinkage (float): Ledoit-Wolf-style shrinkage rho in [0, 1] applied to
                the weight covariance Sigma_w. Because there are far fewer demonstrations
                (M) than weights per axis (K), the raw sample covariance has rank <= M-1
                and is singular/ill-conditioned. Shrinking it toward a scaled-identity
                target makes it full-rank and well-conditioned, and damps the inflated,
                noisy variance of the goal-side kernels (whose weights are ill-determined
                because the phase multiplier s -> 0 there). This is the covariance
                regularisation used in the reference ProDMP papers.
            cov_floor (float): Absolute diagonal loading added to Sigma_w (numerical PD).
        """
        self.alpha_z = alpha_z
        self.beta_z = alpha_z / 4.0  # Critical damping condition
        self.alpha_s = alpha_s
        self.dt = dt
        self.solver = solver
        self.cov_shrinkage = float(cov_shrinkage)  # lambda_w in paper Eq. 7; any positive value
        self.cov_floor = float(cov_floor)
        # Forcing-term shaping. With the phase-multiplier basis (paper Eq. 8) the
        # forcing naturally vanishes as s -> 0, so the previous cosine 'taper' hack
        # is no longer required. Set to 'taper' only for legacy behaviour.
        self.method = 'none'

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
            # Fallback for exact 180-degree rotation.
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

    def preprocess_dataset(self, dataset: List[Tuple[np.ndarray, np.ndarray]], window_length: int = 21, polyorder: int = 3) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Applies a low-pass filter (Savitzky-Golay) to all raw spatial trajectories
        to remove high-frequency sensor noise BEFORE any dynamic processing.
        """
        cleaned_dataset = []
        for t, p in dataset:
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

    # --- DBA SECTION ---
    def _compute_dtw(self, traj_a: np.ndarray, traj_b: np.ndarray) -> Tuple[float, List[Tuple[int, int]]]:
        """Backward-compatible wrapper. The distance is unused by DBA, so it
        returns 0.0 alongside the warping path from ``compute_warping_path``."""
        return 0.0, compute_warping_path(traj_a, traj_b)

    def _update_barycenter(self, current_avg: np.ndarray, dataset: List[Tuple[np.ndarray, np.ndarray]], paths: List[List[Tuple[int, int]]]) -> np.ndarray:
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

    def run_dba(self, dataset: List[Tuple[np.ndarray, np.ndarray]], taus: List[float],
                max_iter: int = 20, epsilon: float = 1e-5,
                dtw_window: int = None, n_jobs: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """DTW Barycenter Averaging.

        Args:
            dtw_window: optional Sakoe-Chiba band (in samples) bounding the warp.
                None = unconstrained. A band both speeds up DTW and rejects
                pathological warps.
            n_jobs: number of parallel workers for the per-demo DTW (requires
                joblib). 1 = serial; -1 = all cores. The DTW of each demo against
                the current barycenter is independent, so this scales near-linearly.
        """
        tau_avg = np.mean(taus)
        closest_idx = int(np.argmin(np.abs(np.array(taus) - tau_avg)))
        barycenter = dataset[closest_idx][1].copy()
        
        # FIX: Dynamic and stronger smoothing window to remove DTW staircases
        window_length = int(len(barycenter) * 0.1)
        if window_length % 2 == 0: 
            window_length += 1
        window_length = max(5, window_length)

        demos = [traj[1] for traj in dataset]
        use_parallel = _HAVE_JOBLIB and n_jobs != 1 and len(demos) > 1
        backend = "dtaidistance (C)" if _HAVE_DTAIDISTANCE else "pure-Python"
        extra = f", parallel n_jobs={n_jobs}" if use_parallel else ""
        print(f"[DBA] DTW backend: {backend}{extra}"
              + ("" if _HAVE_DTAIDISTANCE else "  (pip install dtaidistance for a large speedup)"))

        for i in range(max_iter):
            old_barycenter = barycenter.copy()
            if use_parallel:
                paths = Parallel(n_jobs=n_jobs, prefer="processes")(
                    delayed(compute_warping_path)(d, barycenter, dtw_window) for d in demos)
            else:
                paths = [compute_warping_path(d, barycenter, dtw_window) for d in demos]

            barycenter = self._update_barycenter(old_barycenter, dataset, paths)
            barycenter = savgol_filter(barycenter, window_length=window_length, polyorder=3, axis=0)
            
            spatial_shift = np.mean(np.linalg.norm(barycenter - old_barycenter, axis=1))
            print(f"[DBA] Iteration {i}: Average Spatial Shift = {spatial_shift:.6f} m")
            if spatial_shift < epsilon:
                break           
        return barycenter, tau_avg
    
    # --- DYNAMIC INVERSION UTILS ---
    # def _compute_derivatives(self, t: np.ndarray, y: np.ndarray, smoothing: float = 1e-4) -> Tuple[np.ndarray, np.ndarray]:
    #     """Calculates velocity and acceleration strictly on the provided time axis."""
    #     ydot = np.zeros_like(y)
    #     yddot = np.zeros_like(y)
    #     for dim in range(3):
    #         spline = UnivariateSpline(t, y[:, dim], s=smoothing)
    #         ydot[:, dim] = spline.derivative(n=1)(t)
    #         yddot[:, dim] = spline.derivative(n=2)(t)
    #     return ydot, yddot
    
    def _compute_derivatives(self, t: np.ndarray, y: np.ndarray, smoothing: float = 1e-4) -> Tuple[np.ndarray, np.ndarray]:
        """Calculates robust velocity and acceleration using Zero-Phase Butterworth filtering."""
        ydot = np.zeros_like(y)
        yddot = np.zeros_like(y)
        
        # 1. Design a low-pass Butterworth filter
        # (Cutoff frequency adjusted for human kinematic bandwidth, e.g., ~2-5 Hz)
        fs = 1.0 / np.mean(np.diff(t))  # Sample rate
        cutoff = min(5.0, fs / 3.0)     # Safely below Nyquist
        b, a = butter(N=2, Wn=cutoff, fs=fs, btype='low', analog=False)

        # filtfilt needs the signal longer than the filter's padding length.
        padlen = 3 * max(len(a), len(b))
        can_filter = len(t) > padlen

        for dim in range(3):
            # 2. Extract raw velocity via Spline derivative
            spline = UnivariateSpline(t, y[:, dim], s=smoothing)
            raw_vel = spline.derivative(n=1)(t)

            # 3. Zero-phase low-pass the velocity to reject differentiation noise.
            filtered_vel = filtfilt(b, a, raw_vel) if can_filter else raw_vel
            ydot[:, dim] = filtered_vel

            # 4. Compute acceleration from the clean velocity profile
            vel_spline = UnivariateSpline(t, filtered_vel, s=smoothing)
            raw_acc = vel_spline.derivative(n=1)(t)

            # 5. Zero-phase low-pass the acceleration; it enters the forcing term as
            #    tau^2 * yddot, so unfiltered noise here dominates the learned variance.
            yddot[:, dim] = filtfilt(b, a, raw_acc) if can_filter else raw_acc

        return ydot, yddot

    def _compute_inverse_dynamics(self, y: np.ndarray, ydot: np.ndarray, yddot: np.ndarray, tau: float, s_phase: np.ndarray, method: str = 'taper') -> np.ndarray:
        """Isolates the forcing term f(t) based on the linear spring-damper DMP model."""
        g = y[-1, :]
        f = np.zeros_like(y)
        for step in range(len(y)):
            f[step] = (tau**2) * yddot[step] - (self.alpha_z * self.beta_z) * (g - y[step]) + (self.alpha_z * tau) * ydot[step]

        if method == 'taper':
            # Cosine Taper on the last 15% of the trajectory
            num_steps = len(y)
            taper_steps = max(1, int(num_steps * 0.15)) 
            taper = 0.5 * (1.0 + np.cos(np.linspace(0, np.pi, taper_steps)))
            fade_mask = np.ones(num_steps)
            fade_mask[-taper_steps:] = taper
            f = f * fade_mask.reshape(-1, 1)

        # fade_out = np.tanh(s_phase * 20.0).reshape(-1, 1)
        # f = f * fade_out

        elif method == 'padding':
            # No mathematical mask applied. 
            # Because the data is padded with constant positions, the splines 
            # naturally output yddot = 0 and ydot = 0, so f naturally goes to 0!
            pass

        return f

    def compute_rbf_matrix(self, s_phase: np.ndarray, num_basis: int, overlap_factor: float = 1.0) -> np.ndarray:
        """Generates the normalized Gaussian RBF matrix Phi(s)."""
        print('Generating Radial Basis Functions (RBF) with phase multiplier...')
        t_norm = np.linspace(0, 1, num_basis)
        c = np.exp(-self.alpha_s * t_norm)
        
        diffs = np.abs(np.diff(c))
        sigma = np.append(diffs, diffs[-1]) * overlap_factor
        
        c = c.reshape(1, -1)
        sigma = sigma.reshape(1, -1)
        s_col = s_phase.reshape(-1, 1)
        
        psi = np.exp(-0.5 * ((s_col - c) / sigma)**2)
        # psi_normalized = (psi / np.sum(psi, axis=1, keepdims=True)) * s_col
        phi = (psi / np.sum(psi, axis=1, keepdims=True)) 
        return psi, phi 

    def _ridge_regression(self, f_target: np.ndarray, phi: np.ndarray, lambda_reg: float = 0.01) -> np.ndarray: #1e-5
        """Solves (Phi^T Phi + lambda I)^-1 Phi^T f to extract RBF weights."""
        num_basis = phi.shape[1]
        D = f_target.shape[1]
        weights = np.zeros((D, num_basis))
        
        phi_t_phi = np.dot(phi.T, phi)
        ridge_penalty = lambda_reg * np.eye(num_basis)
        pseudo_inv = np.dot(np.linalg.inv(phi_t_phi + ridge_penalty), phi.T)
        
        for d in range(D):
            weights[d] = np.dot(pseudo_inv, f_target[:, d])
            
        return weights
    
    def _lwr_regression(self, f_target: np.ndarray, psi: np.ndarray) -> np.ndarray:
        """
        Solves for DMP weights using Locally Weighted Regression (LWR).
        Formula: w_i = sum(psi_i * f_target) / sum(psi_i)
        
        Args:
            f_target: The target forcing term (N_steps, D_dims)
            psi: The UNNORMALIZED Gaussian basis function activations (N_steps, K_basis)
        Returns:
            weights: The extracted weights (D_dims, K_basis)
        """
        num_basis = psi.shape[1]
        D = f_target.shape[1]
        weights = np.zeros((D, num_basis))
        
        # Solve for each weight (w_i) completely independently
        for k in range(num_basis):
            psi_k = psi[:, k]
            sum_psi = np.sum(psi_k)
            
            # Prevent division by zero for basis functions that are totally inactive
            if sum_psi > 1e-8:
                for d in range(D):
                    # The pure, scalar LWR equation
                    weights[d, k] = np.sum(psi_k * f_target[:, d]) / sum_psi
                    
        return weights

    # --- DUAL-PATH PRODMP EXTRACTION PIPELINE ---
    def extract_mean_weight_dba(self, barycenter: np.ndarray, tau_avg: float, num_basis: int, overlap_factor: float ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """PATH 1: Trains Nominal DMP utilizing the true averaged time vector.

        The barycenter is padded with stationary samples at the goal before
        inverse dynamics, so the DMP learns a natural deceleration to zero
        velocity at the goal. Without this, the DBA's time-warping leaves the
        barycenter with non-zero terminal velocity (~60 mm/s), which the DMP
        faithfully reproduces — causing a large overshoot loop in 3D geometry.
        """
        # --- Pad barycenter with stationary goal samples ---
        # This ensures: y_end = g, ydot_end = 0, yddot_end = 0, so the inverse
        # dynamics gives f_target = 0 at the end, and the forcing term naturally
        # learns to decay to zero. The pad duration is ~10% of tau or 3s min.
        N_pad = max(int(0.1 * tau_avg / self.dt), int(3.0 / self.dt))
        goal = barycenter[-1].copy()
        pad = np.tile(goal, (N_pad, 1))
        barycenter_padded = np.vstack([barycenter, pad])
        tau_padded = tau_avg + N_pad * self.dt

        N = len(barycenter_padded)
        t_nom = np.linspace(0, tau_padded, N)
        s_phase = np.exp(-(self.alpha_s / tau_padded) * t_nom)
        
        # Use the SAME derivative smoothing as the per-demo covariance path so the
        # mean forcing term is directly comparable to the individual demo forcing
        # terms. (Previously 0.005 here vs 1e-4 in the covariance path, which damped
        # and misaligned the red mean relative to the gray demos.)
        ydot_avg, yddot_avg = self._compute_derivatives(t_nom, barycenter_padded, smoothing=1e-4)
        
        f_avg = self._compute_inverse_dynamics(barycenter_padded, ydot_avg, yddot_avg, tau_padded, s_phase, self.method)

        # PAPER CONVENTION (Cai & Liu 2023): the mean weights mu_w encode the NOMINAL
        # forcing term f_d DIRECTLY. Spatial generalisation (gamma, R) is applied only
        # at rollout time, never folded into the weights. The previous division by
        # gamma_nom double-normalised against the runtime scaling and is removed.
        core = ProDMP(ProDMPConfig(alpha_z=self.alpha_z, alpha_s=self.alpha_s,
                                   num_basis=num_basis, basis_width=overlap_factor,
                                   dt=self.dt))
        mu_w = core.fit_weights(f_avg, s_phase, solver=self.solver)

        return mu_w, s_phase, f_avg, t_nom, tau_padded

    def extract_covariance_raw_data(self, cleaned_dataset: List[Tuple[np.ndarray, np.ndarray]], taus: List[float], barycenter: np.ndarray, mu_w: np.ndarray, num_basis: int, overlap_factor: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        PATH 2: Trains M independent DMPs on the raw unwarped data to preserve 
        physical accelerations. Rotates forces to the nominal frame, extracts 
        individual weights, and computes covariance wrt mu_w.
        """
        M = len(cleaned_dataset)
        D = 3
        all_raw_weights = np.zeros((M, D, num_basis))

        # Single shared basis (identical to the mean path and to the runtime).
        core = ProDMP(ProDMPConfig(alpha_z=self.alpha_z, alpha_s=self.alpha_s,
                                   num_basis=num_basis, basis_width=overlap_factor,
                                   dt=self.dt))

        # Define Nominal Frame for spatial invariance mapping
        y0_nom = barycenter[0, :]
        g_nom = barycenter[-1, :]
        dir_nom = g_nom - y0_nom
        norm_nom = np.linalg.norm(dir_nom) + 1e-9
        n_nom = dir_nom / norm_nom

        for i, (t_raw, y_raw) in enumerate(cleaned_dataset):
            tau_m = taus[i]
            
            # Pad this demo with stationary goal samples (same as the mean path)
            # so the weight spaces are aligned and the deviations are meaningful.
            N_pad_i = max(int(0.1 * tau_m / self.dt), int(3.0 / self.dt))
            goal_i = y_raw[-1].copy()
            pad_i = np.tile(goal_i, (N_pad_i, 1))
            y_padded = np.vstack([y_raw, pad_i])
            tau_m_padded = tau_m + N_pad_i * self.dt
            t_padded = np.linspace(0, tau_m_padded, len(y_padded))
            
            # Independent Time-to-Phase mapping on padded demo
            s_m = np.exp(-(self.alpha_s / tau_m_padded) * t_padded)
            
            # Kinematics strictly on padded timestamps
            ydot_raw, yddot_raw = self._compute_derivatives(t_padded, y_padded, smoothing=1e-4)
            f_raw = self._compute_inverse_dynamics(y_padded, ydot_raw, yddot_raw, tau_m_padded, s_m, self.method)
            
            # Spatial Invariance Projection: express this demo's forcing term in the
            # NOMINAL frame by undoing its own scaling/rotation (paper Eq. 5/6):
            #   f_d_i = (1 / gamma_i) R_i^T f_i,   gamma_i = ||dir_i|| / ||dir_nom||
            #   R_i rotates n_nom ONTO n_i, so R_i^T maps the demo back to nominal.
            y0_i = y_padded[0, :]
            g_i = y_padded[-1, :]
            dir_i = g_i - y0_i
            norm_i = np.linalg.norm(dir_i) + 1e-9
            n_i = dir_i / norm_i
            gamma_i = norm_i / norm_nom                      # RATIO relative to nominal
            R_i = compute_rotation_matrix(n_nom, n_i)        # rotates n_nom -> n_i

            f_canonical = ((1.0 / gamma_i) * (R_i.T @ f_raw.T)).T   # (N, 3) in nominal frame

            # Extract weights using the SAME basis as the mean path.
            w_m = core.fit_weights(f_canonical, s_m, solver=self.solver)
            all_raw_weights[i] = w_m

        # Compute Covariance Sigma_w using the PAPER formula (ProMP, Eq. 7 in
        # Wu et al. / Paraschos et al.):
        #
        #   Sigma_w = (M * Sigma_hat + lambda_w * I) / (M + lambda_w)
        #
        # where Sigma_hat is the (possibly rank-deficient) sample covariance and
        # lambda_w is a regularisation hyperparameter. This is a Bayesian conjugate-
        # prior interpretation: lambda_w pseudo-observations from a spherical prior
        # combined with M real observations. It makes Sigma_w full-rank and well-
        # conditioned even when M << K (number of demos << number of basis functions),
        # which is critical for sampling and for the ProMP via-point conditioning.
        #
        # The previous Ledoit-Wolf shrinkage ((1-rho)*S + rho*target + floor*I) was
        # similar in spirit but NOT the paper formula.
        lambda_w = self.cov_shrinkage  # reuse the parameter; typical values 1e-2 to 10
        sigma_w = np.zeros((D, num_basis, num_basis))
        for d in range(D):
            deviation = all_raw_weights[:, d, :] - mu_w[d]   # (M, K)
            sigma_hat = np.dot(deviation.T, deviation) / max(M - 1, 1)
            sigma_hat = 0.5 * (sigma_hat + sigma_hat.T)       # symmetrise
            sigma_w[d] = (M * sigma_hat + lambda_w * np.eye(num_basis)) / (M + lambda_w)

        return sigma_w, all_raw_weights

# --- IO SECTION IN PRODMP_EXTRACTOR ---
    def save_dataset(self, filename: str, barycenter: np.ndarray, s_phase: np.ndarray, 
                     tau_avg: float, nominal_pts: Tuple[np.ndarray, np.ndarray], 
                     mu_w: np.ndarray, sigma_w: np.ndarray,
                     raw_weights: np.ndarray = None, taus: List[float] = None, raw_dataset: list = None):
        """Saves ProDMP parameters and raw data for plotting/validation."""
        filepath = f"{filename}.npz"
        y0_nom, g_nom = nominal_pts

        save_dict = {
            'barycenter': barycenter,    
            's_phase_nominal': s_phase,          
            'tau_avg': tau_avg,
            'y0_nom': y0_nom,
            'g_nom': g_nom,
            'mu_w': mu_w,                
            'sigma_w': sigma_w           
        }

        # Save raw data for the analyzer tools (using object arrays for variable lengths)
        if raw_weights is not None:
            save_dict['raw_weights'] = raw_weights
        if taus is not None:
            save_dict['taus'] = np.array(taus)
        if raw_dataset is not None:
            save_dict['raw_t'] = np.array([d[0] for d in raw_dataset], dtype=object)
            save_dict['raw_y'] = np.array([d[1] for d in raw_dataset], dtype=object)

        np.savez_compressed(filepath, **save_dict)
        print(f"[IO] Model successfully saved to {filepath}")


# ==========================================
# SYNTHETIC DATA GENERATOR (MOCK)
# ==========================================
def generate_human_like_dataset(num_demos=6, start_pt=np.array([0., 0., 0.]), goal_pt=np.array([0.2, 0.2, 0.2])):
    """Mock generator for standalone execution."""
    trajectories, tau_list = [], []
    dt = 0.01

    # noise_start = np.random.normal(0, 0.05, 3) 
    noise_start = np.array([0.0, 0.0, 0.0])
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
        # Emulate human timing variability
        tau_k = max(1.0, np.random.normal(6.0, 0.8))
        tau_list.append(tau_k)
        num_steps = int(tau_k / dt)
        t = np.linspace(0, tau_k, num_steps)

        # Emulate human spatial variability (hesitations/sub-goals). Enforce a
        # minimum gap between via-point phases: two nearly-coincident knots make
        # an interpolating spline oscillate/overshoot violently.
        num_viapoints = np.random.randint(2, 5)
        s_viapoints = None
        for _try in range(200):
            cand = np.sort(np.random.uniform(0.2, 0.8, num_viapoints))
            if num_viapoints < 2 or np.all(np.diff(cand) >= 0.1):
                s_viapoints = cand
                break
        if s_viapoints is None:
            s_viapoints = np.linspace(0.2, 0.8, num_viapoints)
        s_knots = np.concatenate(([0.0], s_viapoints, [1.0]))

        p_knots = np.zeros((len(s_knots), 3))
        p_knots[0] = noisy_start_pt
        p_knots[-1] = noisy_goal_pt

        for i, s in enumerate(s_viapoints):
            p_knots[i+1] = noisy_start_pt + s * direction + np.random.normal(0, 0.015) * ortho_1 + np.random.normal(0, 0.015) * ortho_2

        # Shape-preserving PCHIP interpolation (per axis): unlike a natural/clamped
        # cubic spline it NEVER overshoots the knot range, so a demonstration can
        # never explode into a huge self-intersecting loop when via-points cluster.
        u = t / tau_k
        p_smooth = np.zeros((num_steps, 3))
        for d in range(3):
            p_smooth[:, d] = PchipInterpolator(s_knots, p_knots[:, d])(u)
        noise = np.random.normal(0.0, 0.001, size=(num_steps, 3))
        trajectories.append((t, p_smooth + noise))
        
    return trajectories, tau_list


def load_demonstrations_from_csv(directory: str, arm: str = None) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[float]]:
    """Load recorded demonstrations (written by data_recorder_node) for training.

    Reads every ``*.csv`` file in ``directory`` (optionally filtered to those whose
    name contains ``demo_<arm>_``) and returns the dataset in the format expected by
    the extractor: a list of (time[N], position[N,3]) tuples plus the per-demo
    durations. The CSV columns are
        time, pos_x, pos_y, pos_z, quat_x, quat_y, quat_z, quat_w, vel_x, vel_y, vel_z
    but only time and position are needed for the (position-space) ProDMP.

    Args:
        directory: folder containing the recorded CSV files.
        arm: if given ('left'/'right'/'head'), only files named 'demo_<arm>_*.csv'
             are loaded, so the two arms are trained from their separate recordings.
    """
    import glob as _glob

    pattern = os.path.join(directory, f"demo_{arm}_*.csv" if arm else "*.csv")
    paths = sorted(_glob.glob(pattern))
    dataset: List[Tuple[np.ndarray, np.ndarray]] = []
    taus: List[float] = []
    for path in paths:
        rows = np.genfromtxt(path, delimiter=',', names=True)
        if rows.size == 0:
            continue
        t = np.atleast_1d(rows['time']).astype(float)
        y = np.column_stack([rows['pos_x'], rows['pos_y'], rows['pos_z']]).astype(float)
        if len(t) < 5:
            continue
        dataset.append((t, y))
        taus.append(float(t[-1]))
    return dataset, taus


# ==========================================
# MAIN EXECUTION 
# ==========================================
if __name__ == "__main__":
    print("1. Generating Synthetic Human Dataset...")
    dataset, taus = generate_human_like_dataset(num_demos=6)

    extractor = ProDMPExtractor()
    NUM_BASIS = 50 

    print("\n2. Pre-processing: Applying Spatial Filtering...")
    cleaned_dataset = extractor.preprocess_dataset(dataset)
    
    print("\n3. Running DBA Optimization (Spatial Alignment)...")
    barycenter, tau_avg = extractor.run_dba(cleaned_dataset, taus, max_iter=20, epsilon=1e-5)
    
    print("\n4. PATH 1: Training Nominal DMP on DBA Barycenter...")
    mu_w, s_phase_nom, f_avg, t_nom, tau_padded = extractor.extract_mean_weight_dba(barycenter, tau_avg, NUM_BASIS, 1.0)
    
    print("5. PATH 2: Extracting Variance from Raw Human Dynamics...")
    sigma_w, raw_weights = extractor.extract_covariance_raw_data(cleaned_dataset, taus, barycenter, mu_w, NUM_BASIS, 1.0)

    print("\n6. Saving final ProDMP Statistical Model for ROS2...")
    nominal_pts = (barycenter[0, :], barycenter[-1, :])
    extractor.save_dataset("prodmp_cbf_model", barycenter, s_phase_nom, tau_avg, 
                           nominal_pts, mu_w, sigma_w, raw_weights, taus, cleaned_dataset)