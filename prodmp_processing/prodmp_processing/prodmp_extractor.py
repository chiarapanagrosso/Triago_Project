"""
prodmp_extractor.py

Offline extraction pipeline for rotation-based Probabilistic Dynamic Movement
Primitives (ProDMP).  The module processes recorded demonstrations to:
1. compute a temporally aligned geometric mean trajectory with DTW/DBA;
2. pad the mean trajectory at the goal so the learned DMP reaches zero terminal
   velocity instead of overshooting after the forcing term vanishes;
3. fit the nominal forcing weights mu_w with the same ProDMP basis used at
   runtime;
4. fit per-demonstration weights in the same padded, aligned, nominal weight
   space and estimate a statistically meaningful covariance from those weights.

All basis, inverse-dynamics, scaling and rollout math is delegated to
prodmp_core.py to keep extraction, validation and runtime generation consistent.
"""

import os
from typing import List, Tuple

import numpy as np
from scipy.interpolate import PchipInterpolator, UnivariateSpline
from scipy.signal import butter, filtfilt, savgol_filter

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
    """Pure-Python multivariate DTW returning the warping path [(i_a, j_b), ...]."""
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
                D[i, j] = dist + c_diag
                tb[i, j] = 0
            elif c_up <= c_left:
                D[i, j] = dist + c_up
                tb[i, j] = 1
            else:
                D[i, j] = dist + c_left
                tb[i, j] = 2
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
    """Return the DTW warping path [(i_a, j_b), ...] mapping traj_a onto traj_b."""
    if _HAVE_DTAIDISTANCE:
        a = np.ascontiguousarray(traj_a, dtype=np.double)
        b = np.ascontiguousarray(traj_b, dtype=np.double)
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
    """Append stationary goal samples to each demonstration."""
    padded_dataset = []
    padded_taus = []
    for t, y in dataset:
        dt = t[1] - t[0]
        pad_steps = int(pad_time / dt)
        t_pad = t[-1] + np.linspace(dt, pad_time, pad_steps)
        t_new = np.concatenate([t, t_pad])
        y_pad = np.tile(y[-1, :], (pad_steps, 1))
        y_new = np.vstack([y, y_pad])
        padded_dataset.append((t_new, y_new))
        padded_taus.append(t_new[-1])
    return padded_dataset, padded_taus


class ProDMPExtractor:
    def __init__(self, alpha_z: float = 30.0, alpha_s: float = 1.5, dt: float = 0.01,
                 solver: str = 'ridge', cov_shrinkage: float = 0.05,
                 cov_floor: float = 1e-8):
        """
        Args:
            alpha_z: transformation-system gain; beta_z = alpha_z / 4.
            alpha_s: canonical phase decay constant.
            dt: nominal integration timestep.
            solver: weight solver used by prodmp_core.ProDMP.fit_weights.
            cov_shrinkage: data-scaled covariance shrinkage intensity in [0, 1].
                0 keeps the raw sample covariance; small values (0.01-0.10) improve
                conditioning while preserving demo-derived variance. This replaces
                the previous lambda=1000 identity prior, which dominated the data.
            cov_floor: numerical diagonal floor added after shrinkage.
        """
        self.alpha_z = alpha_z
        self.beta_z = alpha_z / 4.0
        self.alpha_s = alpha_s
        self.dt = dt
        self.solver = solver
        self.cov_shrinkage = float(cov_shrinkage)
        self.cov_floor = float(cov_floor)
        # With the phase-multiplied basis, forcing vanishes as s -> 0. Padding is
        # kept to make the demonstrated terminal velocity explicitly zero; no taper
        # or extra forcing mask is applied.
        self.method = 'none'

    @staticmethod
    def compute_rotation_matrix(n_d: np.ndarray, n: np.ndarray) -> np.ndarray:
        return compute_rotation_matrix(n_d, n)

    def preprocess_dataset(self, dataset: List[Tuple[np.ndarray, np.ndarray]],
                           window_length: int = 21, polyorder: int = 3) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Apply Savitzky-Golay spatial smoothing to each raw trajectory."""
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

    # ------------------------------------------------------------------ DBA ---
    def _compute_dtw(self, traj_a: np.ndarray, traj_b: np.ndarray) -> Tuple[float, List[Tuple[int, int]]]:
        """Backward-compatible wrapper returning a DTW path."""
        return 0.0, compute_warping_path(traj_a, traj_b)

    def _update_barycenter(self, current_avg: np.ndarray,
                           dataset: List[Tuple[np.ndarray, np.ndarray]],
                           paths: List[List[Tuple[int, int]]]) -> np.ndarray:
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
            else:
                new_avg[j] = current_avg[j]
        return new_avg

    def run_dba(self, dataset: List[Tuple[np.ndarray, np.ndarray]], taus: List[float],
                max_iter: int = 20, epsilon: float = 1e-5,
                dtw_window: int = None, n_jobs: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """DTW Barycenter Averaging over Cartesian demonstrations."""
        tau_avg = np.mean(taus)
        closest_idx = int(np.argmin(np.abs(np.array(taus) - tau_avg)))
        barycenter = dataset[closest_idx][1].copy()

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

    # ------------------------------------------------------- dynamic inversion ---
    def _compute_derivatives(self, t: np.ndarray, y: np.ndarray,
                             smoothing: float = 1e-4) -> Tuple[np.ndarray, np.ndarray]:
        """Robust velocity and acceleration using splines plus zero-phase filtering."""
        ydot = np.zeros_like(y)
        yddot = np.zeros_like(y)

        fs = 1.0 / np.mean(np.diff(t))
        cutoff = min(5.0, fs / 3.0)
        b, a = butter(N=2, Wn=cutoff, fs=fs, btype='low', analog=False)
        padlen = 3 * max(len(a), len(b))
        can_filter = len(t) > padlen

        for dim in range(3):
            spline = UnivariateSpline(t, y[:, dim], s=smoothing)
            raw_vel = spline.derivative(n=1)(t)
            filtered_vel = filtfilt(b, a, raw_vel) if can_filter else raw_vel
            ydot[:, dim] = filtered_vel

            vel_spline = UnivariateSpline(t, filtered_vel, s=smoothing)
            raw_acc = vel_spline.derivative(n=1)(t)
            yddot[:, dim] = filtfilt(b, a, raw_acc) if can_filter else raw_acc

        return ydot, yddot

    def _compute_inverse_dynamics(self, y: np.ndarray, ydot: np.ndarray, yddot: np.ndarray,
                                  tau: float, s_phase: np.ndarray, method: str = 'none') -> np.ndarray:
        """Isolate the forcing term from the spring-damper DMP dynamics."""
        g = y[-1, :]
        f = (tau ** 2) * yddot - (self.alpha_z * self.beta_z) * (g - y) + (self.alpha_z * tau) * ydot

        if method == 'taper':
            num_steps = len(y)
            taper_steps = max(1, int(num_steps * 0.15))
            taper = 0.5 * (1.0 + np.cos(np.linspace(0, np.pi, taper_steps)))
            fade_mask = np.ones(num_steps)
            fade_mask[-taper_steps:] = taper
            f = f * fade_mask.reshape(-1, 1)
        return f

    @staticmethod
    def _pad_trajectory(y: np.ndarray, tau: float, dt: float) -> Tuple[np.ndarray, float, int]:
        """Append stationary goal samples; returns padded trajectory, tau, pad count."""
        n_pad = max(int(0.1 * tau / dt), int(3.0 / dt))
        pad = np.tile(y[-1].copy(), (n_pad, 1))
        return np.vstack([y, pad]), tau + n_pad * dt, n_pad

    @staticmethod
    def _align_demo_to_reference(demo: np.ndarray, reference: np.ndarray,
                                 dtw_window: int = None) -> np.ndarray:
        """Warp one demo onto the reference sample grid and average many-to-one matches."""
        path = compute_warping_path(demo, reference, dtw_window)
        aligned = np.zeros_like(reference)
        counts = np.zeros(len(reference))
        for i_demo, i_ref in path:
            aligned[i_ref] += demo[i_demo]
            counts[i_ref] += 1.0

        missing = counts == 0
        counts_safe = np.where(missing, 1.0, counts)
        aligned = aligned / counts_safe[:, None]
        if np.any(missing):
            known = np.flatnonzero(~missing)
            if len(known) == 0:
                return reference.copy()
            for d in range(reference.shape[1]):
                aligned[missing, d] = np.interp(np.flatnonzero(missing), known, aligned[known, d])
        return aligned

    # ------------------------------------------------------------- extraction ---
    def extract_mean_weight_dba(self, barycenter: np.ndarray, tau_avg: float,
                                num_basis: int, overlap_factor: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Fit mu_w on the padded DBA barycenter using the shared ProDMP basis."""
        # Padding is intentionally kept: real teleoperation demos often stop logging
        # before the end-effector has zero velocity. Without stationary goal samples,
        # inverse dynamics learns a non-zero terminal velocity and the rollout can
        # overshoot once the phase-multiplied forcing term vanishes.
        barycenter_padded, tau_padded, _ = self._pad_trajectory(barycenter, tau_avg, self.dt)

        N = len(barycenter_padded)
        t_nom = np.linspace(0, tau_padded, N)
        core = ProDMP(ProDMPConfig(alpha_z=self.alpha_z, alpha_s=self.alpha_s,
                                   num_basis=num_basis, basis_width=overlap_factor,
                                   dt=self.dt))
        s_phase = core.phase(t_nom, tau_padded)

        ydot_avg, yddot_avg = self._compute_derivatives(t_nom, barycenter_padded, smoothing=1e-4)
        f_avg = self._compute_inverse_dynamics(barycenter_padded, ydot_avg, yddot_avg,
                                               tau_padded, s_phase, self.method)
        mu_w = core.fit_weights(f_avg, s_phase, solver=self.solver)
        return mu_w, s_phase, f_avg, t_nom, tau_padded

    def extract_covariance_raw_data(self, cleaned_dataset: List[Tuple[np.ndarray, np.ndarray]],
                                    taus: List[float], barycenter: np.ndarray,
                                    mu_w: np.ndarray, num_basis: int,
                                    overlap_factor: float) -> Tuple[np.ndarray, np.ndarray]:
        """Estimate Sigma_w from per-demo weights in the same space as mu_w.

        Each demonstration is first DTW-aligned to the DBA barycenter, then padded
        with the same stationary-goal convention and encoded on the same phase/time
        grid as the mean path. This keeps covariance and mean statistically
        comparable: Sigma_w is the empirical covariance of demonstration weights
        around the weights used by the runtime generator, not a mix of unwarped
        timing variability and shape variability.
        """
        M = len(cleaned_dataset)
        D = 3
        all_demo_weights = np.zeros((M, D, num_basis))

        tau_avg = float(np.mean(taus))
        barycenter_padded, tau_padded, _ = self._pad_trajectory(barycenter, tau_avg, self.dt)
        t_common = np.linspace(0, tau_padded, len(barycenter_padded))

        core = ProDMP(ProDMPConfig(alpha_z=self.alpha_z, alpha_s=self.alpha_s,
                                   num_basis=num_basis, basis_width=overlap_factor,
                                   dt=self.dt))
        s_common = core.phase(t_common, tau_padded)

        y0_nom = barycenter[0, :]
        g_nom = barycenter[-1, :]
        dir_nom = g_nom - y0_nom
        norm_nom = np.linalg.norm(dir_nom) + 1e-9
        n_nom = dir_nom / norm_nom

        for i, (_t_raw, y_raw) in enumerate(cleaned_dataset):
            y_aligned = self._align_demo_to_reference(y_raw, barycenter)
            y_padded, _, _ = self._pad_trajectory(y_aligned, tau_avg, self.dt)

            ydot, yddot = self._compute_derivatives(t_common, y_padded, smoothing=1e-4)
            f_demo = self._compute_inverse_dynamics(y_padded, ydot, yddot,
                                                    tau_padded, s_common, self.method)

            y0_i = y_padded[0, :]
            g_i = y_padded[-1, :]
            dir_i = g_i - y0_i
            norm_i = np.linalg.norm(dir_i) + 1e-9
            n_i = dir_i / norm_i
            gamma_i = norm_i / norm_nom
            R_i = compute_rotation_matrix(n_nom, n_i)
            f_canonical = ((1.0 / gamma_i) * (R_i.T @ f_demo.T)).T

            all_demo_weights[i] = core.fit_weights(f_canonical, s_common, solver=self.solver)

        rho = float(np.clip(self.cov_shrinkage, 0.0, 1.0))
        sigma_w = np.zeros((D, num_basis, num_basis))
        for d in range(D):
            deviation = all_demo_weights[:, d, :] - mu_w[d]
            sigma_hat = (deviation.T @ deviation) / max(M - 1, 1)
            sigma_hat = 0.5 * (sigma_hat + sigma_hat.T)

            # Statistically meaningful regularisation: shrink toward an identity
            # target whose scale is estimated from the sample covariance itself.
            # This preserves units and prevents the prior from dominating the data.
            target_scale = float(np.trace(sigma_hat) / max(num_basis, 1))
            target = target_scale * np.eye(num_basis)
            sigma_w[d] = (1.0 - rho) * sigma_hat + rho * target
            sigma_w[d] += self.cov_floor * np.eye(num_basis)
            sigma_w[d] = 0.5 * (sigma_w[d] + sigma_w[d].T)

        sample_mean = np.mean(all_demo_weights, axis=0)
        bias = float(np.linalg.norm(sample_mean - mu_w) / (np.linalg.norm(mu_w) + 1e-12))
        print(f"[COV] Estimated covariance from {M} DTW-aligned demo weight vectors; "
              f"shrinkage rho={rho:.3f}, relative sample-mean/mu_w bias={bias:.3e}")
        return sigma_w, all_demo_weights

    # -------------------------------------------------------------------- IO ---
    def save_dataset(self, filename: str, barycenter: np.ndarray, s_phase: np.ndarray,
                     tau_avg: float, nominal_pts: Tuple[np.ndarray, np.ndarray],
                     mu_w: np.ndarray, sigma_w: np.ndarray,
                     raw_weights: np.ndarray = None, taus: List[float] = None,
                     raw_dataset: list = None):
        """Save ProDMP parameters and raw data for plotting/validation."""
        filepath = f"{filename}.npz"
        y0_nom, g_nom = nominal_pts

        save_dict = {
            'barycenter': barycenter,
            's_phase_nominal': s_phase,
            'tau_avg': tau_avg,
            'y0_nom': y0_nom,
            'g_nom': g_nom,
            'mu_w': mu_w,
            'sigma_w': sigma_w,
        }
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
def generate_human_like_dataset(num_demos=6,
                                start_pt=np.array([0., 0., 0.]),
                                goal_pt=np.array([0.2, 0.2, 0.2])):
    """Mock generator for standalone execution."""
    trajectories, tau_list = [], []
    dt = 0.01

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
        tau_k = max(1.0, np.random.normal(6.0, 0.8))
        tau_list.append(tau_k)
        num_steps = int(tau_k / dt)
        t = np.linspace(0, tau_k, num_steps)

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
            p_knots[i + 1] = (noisy_start_pt + s * direction
                              + np.random.normal(0, 0.015) * ortho_1
                              + np.random.normal(0, 0.015) * ortho_2)

        u = t / tau_k
        p_smooth = np.zeros((num_steps, 3))
        for d in range(3):
            p_smooth[:, d] = PchipInterpolator(s_knots, p_knots[:, d])(u)
        noise = np.random.normal(0.0, 0.001, size=(num_steps, 3))
        trajectories.append((t, p_smooth + noise))

    return trajectories, tau_list


def load_demonstrations_from_csv(directory: str, arm: str = None) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[float]]:
    """Load recorded demonstrations written by data_recorder_node."""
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
    mu_w, s_phase_nom, f_avg, t_nom, tau_padded = extractor.extract_mean_weight_dba(
        barycenter, tau_avg, NUM_BASIS, 1.0)

    print("5. PATH 2: Extracting covariance from aligned demo weights...")
    sigma_w, raw_weights = extractor.extract_covariance_raw_data(
        cleaned_dataset, taus, barycenter, mu_w, NUM_BASIS, 1.0)

    print("\n6. Saving final ProDMP Statistical Model for ROS2...")
    nominal_pts = (barycenter[0, :], barycenter[-1, :])
    extractor.save_dataset("prodmp_cbf_model", barycenter, s_phase_nom, tau_padded,
                           nominal_pts, mu_w, sigma_w, raw_weights, taus, cleaned_dataset)
