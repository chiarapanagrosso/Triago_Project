"""
prodmp_extractor.py

Offline extraction pipeline for rotation-based Probabilistic Dynamic Movement
Primitives (ProDMP). The module processes recorded demonstrations to:
0. trim the variable-length leading static "dwell" segment from each demo,
   BEFORE any DTW/DBA/derivative computation (see trim_leading_dwell);
1. compute a temporally aligned geometric mean trajectory with DTW/DBA;
2. pad the mean trajectory at the goal so the learned DMP reaches zero terminal
   velocity instead of overshooting after the forcing term vanishes;
3. fit the nominal forcing weights mu_w with the same ProDMP basis used at runtime;
4. fit per-demonstration weights in the same padded, aligned, nominal weight
   space and estimate covariance from those weights.

Covariance can be estimated in two mathematically distinct ways:

  sample-centered shape covariance:
      Sigma_sample = cov({w_i}) around w_bar

  DBA-centered covariance:
      Sigma_dba = E[(w_i - mu_w_dba)(w_i - mu_w_dba)^T]

The extractor computes and saves both so validation scripts can compare them.
"""

import os
from typing import List, Tuple

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import savgol_filter

try:
    from prodmp_processing.prodmp_core import ProDMP, ProDMPConfig, compute_rotation_matrix
except ImportError:  # pragma: no cover
    from prodmp_core import ProDMP, ProDMPConfig, compute_rotation_matrix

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


def _float_from_env(name: str, default: float) -> float:
    raw = os.environ.get(name, "")
    if raw == "":
        return float(default)
    try:
        return float(raw)
    except ValueError:
        return float(default)


def _dtw_warping_path_python(traj_a: np.ndarray, traj_b: np.ndarray, dtw_window: int = None):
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
    padded_dataset, padded_taus = [], []
    for t, y in dataset:
        dt = t[1] - t[0]
        pad_steps = int(pad_time / dt)
        t_pad = t[-1] + np.linspace(dt, pad_time, pad_steps)
        y_pad = np.tile(y[-1, :], (pad_steps, 1))
        t_new = np.concatenate([t, t_pad])
        y_new = np.vstack([y, y_pad])
        padded_dataset.append((t_new, y_new))
        padded_taus.append(t_new[-1])
    return padded_dataset, padded_taus


def _detect_motion_onset_details(t: np.ndarray, y: np.ndarray,
                                 speed_threshold: float = 0.005,
                                 min_hold: float = 0.15,
                                 max_onset_fraction: float = 0.9,
                                 speed_window: float = 0.10,
                                 min_active_fraction: float = 0.80):
    """Detect sustained motion using a fixed physical-time displacement window.

    The previous detector differentiated adjacent raw samples. That made its
    behaviour depend strongly on recorder frequency: a 10 Hz trajectory needed
    only about two consecutive above-threshold differences for a 0.15 s hold,
    while a 100 Hz sample-and-hold trajectory needed about fifteen. Repeated
    identical high-rate position samples therefore reset the hold timer even
    while the arm was clearly moving.

    Here, speed at sample ``i`` is estimated over a trailing physical-time
    window instead of one adjacent sample::

        v_i = ||y_i - y_j|| / (t_i - t_j),  t_j ~= t_i - speed_window

    The onset candidate must then be active for ``min_hold`` seconds. A small
    amount of below-threshold time is allowed inside that hold interval through
    ``min_active_fraction`` so sample-and-hold updates and timestamp jitter do
    not break a real motion segment.

    Returns:
        ``(onset_index, details)``. ``onset_index`` remains 0 on detection
        failure for backward compatibility, while ``details['detected']``
        disambiguates failure from a genuine onset at the first sample.
    """
    t = np.asarray(t, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float)
    n = len(t)
    details = {
        "detected": False,
        "reason": "too_short",
        "median_dt": float("nan"),
        "sampling_hz": float("nan"),
        "speed_window": float(speed_window),
        "peak_window_speed": 0.0,
        "active_fraction": 0.0,
    }

    if n < 3 or y.ndim != 2 or y.shape[0] != n:
        return 0, details

    dt = np.diff(t)
    positive = dt[dt > 0.0]
    if positive.size == 0 or np.any(dt <= 0.0):
        details["reason"] = "non_increasing_time"
        return 0, details

    median_dt = float(np.median(positive))
    window_s = max(float(speed_window), median_dt)
    min_active_fraction = float(np.clip(min_active_fraction, 0.0, 1.0))
    details["median_dt"] = median_dt
    details["sampling_hz"] = 1.0 / median_dt
    details["speed_window"] = window_s

    # Windowed speed is evaluated on the original timestamps. This keeps the
    # original trajectory untouched while making the detector insensitive to
    # whether the recorder emitted at ~10 Hz, ~100 Hz, or an irregular rate.
    speed = np.zeros(n, dtype=float)
    window_start_idx = np.zeros(n, dtype=int)
    for i in range(1, n):
        target_time = t[i] - window_s
        j = int(np.searchsorted(t, target_time, side="left"))
        if j >= i:
            j = i - 1
        elapsed = float(t[i] - t[j])
        if elapsed > 0.0:
            speed[i] = float(np.linalg.norm(y[i] - y[j]) / elapsed)
            window_start_idx[i] = j

    details["peak_window_speed"] = float(np.max(speed))
    above = speed > float(speed_threshold)

    # Treat the boolean activity signal as time-weighted, not sample-counted.
    # This is what makes the hold criterion comparable across sampling rates.
    interval_dt = np.empty(n, dtype=float)
    interval_dt[:-1] = dt
    interval_dt[-1] = median_dt

    for i in np.flatnonzero(above):
        end_time = t[i] + float(min_hold)
        j = int(np.searchsorted(t, end_time, side="left"))
        if j >= n:
            break

        segment_dt = interval_dt[i:j]
        if segment_dt.size == 0:
            continue
        span = float(np.sum(segment_dt))
        active_time = float(np.sum(segment_dt * above[i:j]))
        active_fraction = active_time / max(span, 1e-12)
        if active_fraction < min_active_fraction:
            continue

        # The first above-threshold window ends after motion has already begun.
        # Returning that window's start is conservative: it preserves all real
        # motion and may leave at most speed_window seconds of residual dwell.
        onset_idx = int(window_start_idx[i])
        max_onset_time = float(t[0] + max_onset_fraction * (t[-1] - t[0]))
        if t[onset_idx] > max_onset_time:
            details["reason"] = "implausibly_late"
            return 0, details

        details.update({
            "detected": True,
            "reason": "detected",
            "active_fraction": active_fraction,
            "onset_signal_index": int(i),
        })
        return onset_idx, details

    details["reason"] = "no_sustained_motion"
    return 0, details


def detect_motion_onset(t: np.ndarray, y: np.ndarray,
                        speed_threshold: float = 0.005,
                        min_hold: float = 0.15,
                        max_onset_fraction: float = 0.9,
                        speed_window: float = 0.10,
                        min_active_fraction: float = 0.80) -> int:
    """Return the first sustained-motion sample using a time-windowed speed.

    Unlike adjacent-sample finite differences, this detector is designed to
    produce comparable onset decisions for low-rate recordings and high-rate
    sample-and-hold recordings of the same physical motion.

    Returns 0 when no reliable onset is found for backward compatibility.
    ``trim_leading_dwell`` uses the internal diagnostics to distinguish that
    failure from a genuine onset at sample 0.
    """
    onset_idx, _ = _detect_motion_onset_details(
        t, y,
        speed_threshold=speed_threshold,
        min_hold=min_hold,
        max_onset_fraction=max_onset_fraction,
        speed_window=speed_window,
        min_active_fraction=min_active_fraction,
    )
    return onset_idx


def trim_leading_dwell(dataset: List[Tuple[np.ndarray, np.ndarray]],
                       taus: List[float],
                       speed_threshold: float = 0.005,
                       min_hold: float = 0.15,
                       verbose: bool = True,
                       speed_window: float = 0.10,
                       min_active_fraction: float = 0.80) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[float], List[dict]]:
    """Remove the variable-length static dwell segment from each demo.

    Onset detection uses a fixed physical-time speed window and a time-weighted
    hold criterion, so the same motion can be trimmed consistently when one
    recorder emits at ~10 Hz and another emits at ~100 Hz with repeated
    sample-and-hold positions.

    Timestamps are re-based to start at 0 after trimming. If no reliable onset
    is found, the demo is deliberately left untrimmed and the diagnostic report
    records ``onset_detected=False``.
    """
    trimmed_dataset, trimmed_taus, report = [], [], []
    for k, (t, y) in enumerate(dataset):
        onset_idx, onset_details = _detect_motion_onset_details(
            t, y,
            speed_threshold=speed_threshold,
            min_hold=min_hold,
            speed_window=speed_window,
            min_active_fraction=min_active_fraction,
        )
        t_trim = t[onset_idx:] - t[onset_idx]
        y_trim = y[onset_idx:]
        original_tau = float(taus[k]) if k < len(taus) else float(t[-1])
        dwell_s = float(t[onset_idx] - t[0])
        trimmed_tau = float(t_trim[-1])
        trimmed_dataset.append((t_trim, y_trim))
        trimmed_taus.append(trimmed_tau)
        report.append({
            "onset_index": onset_idx,
            "onset_detected": bool(onset_details["detected"]),
            "onset_reason": onset_details["reason"],
            "dwell_s": dwell_s,
            "original_tau": original_tau,
            "trimmed_tau": trimmed_tau,
            "sampling_hz": onset_details["sampling_hz"],
            "speed_window": onset_details["speed_window"],
            "peak_window_speed": onset_details["peak_window_speed"],
            "active_fraction": onset_details["active_fraction"],
        })
        if verbose:
            sampling_hz = onset_details["sampling_hz"]
            hz_text = f"{sampling_hz:.1f} Hz" if np.isfinite(sampling_hz) else "unknown rate"
            if onset_details["detected"]:
                print(
                    f"[TRIM] demo {k}: dwell={dwell_s:.3f}s removed "
                    f"(onset_idx={onset_idx}), tau {original_tau:.3f}s -> {trimmed_tau:.3f}s "
                    f"[window={onset_details['speed_window']:.3f}s, input~{hz_text}]"
                )
            else:
                print(
                    f"[TRIM] demo {k}: WARNING no reliable motion onset "
                    f"({onset_details['reason']}); leaving untrimmed. "
                    f"tau={original_tau:.3f}s, peak_window_speed="
                    f"{onset_details['peak_window_speed']:.4f}m/s "
                    f"[window={onset_details['speed_window']:.3f}s, input~{hz_text}]"
                )
    if verbose and report:
        dwells = [r["dwell_s"] for r in report]
        taus_before = [r["original_tau"] for r in report]
        taus_after = [r["trimmed_tau"] for r in report]
        detected_count = sum(1 for r in report if r["onset_detected"])
        print(f"[TRIM] detected reliable onset in {detected_count}/{len(report)} demonstrations")
        print(f"[TRIM] dwell range: {min(dwells):.3f}s - {max(dwells):.3f}s "
              f"(spread {max(dwells) - min(dwells):.3f}s)")
        print(f"[TRIM] tau spread before: {max(taus_before) - min(taus_before):.3f}s "
              f"(mean {np.mean(taus_before):.3f}s) -> after: "
              f"{max(taus_after) - min(taus_after):.3f}s (mean {np.mean(taus_after):.3f}s)")
    return trimmed_dataset, trimmed_taus, report


class ProDMPExtractor:
    def __init__(self, alpha_z: float = 30.0, alpha_s: float = 1.5, dt: float = 0.01,
                 cov_shrinkage: float = 0.05,
                 cov_floor: float = 1e-8, covariance_center: str = "dba",
                 ridge_reg: float = None):
        """
        Args:
            covariance_center:
                "sample" -> return Sigma_w = Cov(w_i) around empirical mean w_bar.
                "dba"    -> return Sigma_w around DBA nominal weights mu_w.
                "both"   -> compute both and return the sample-centered covariance
                            as sigma_w, while saving both variants in diagnostics.
            ridge_reg:
                The ONLY weight-fitting regularisation: the tie-breaker of the
                position-space least squares (see
                ProDMP.fit_weights_position_deviation), relative to
                mean(diag(P^T P)) and therefore invariant to units and to tau.
                It is not optional -- the basis is over-complete, so without it
                each demonstration receives an arbitrary member of an infinite
                solution set and the weight covariance is meaningless. Can also
                be set through the environment variable PRODMP_RIDGE_REG.

        NOTE: 'lwr_reg' was REMOVED along with the whole inverse-dynamics route
        (differentiate twice, scale by tau^2, fit the forcing by locally weighted
        regression). Weights are now fitted directly against recorded position;
        there is no forcing to regularise and PRODMP_LWR_REG is no longer read.
        """
        if covariance_center not in ("sample", "dba", "both"):
            raise ValueError("covariance_center must be one of: 'sample', 'dba', 'both'")
        self.alpha_z = alpha_z
        self.beta_z = alpha_z / 4.0
        self.alpha_s = alpha_s
        self.dt = dt
        self.cov_shrinkage = float(cov_shrinkage)
        self.cov_floor = float(cov_floor)
        self.covariance_center = covariance_center
        self.ridge_reg = _float_from_env("PRODMP_RIDGE_REG",
                                         1e-2 if ridge_reg is None else ridge_reg)

    @staticmethod
    def compute_rotation_matrix(n_d: np.ndarray, n: np.ndarray) -> np.ndarray:
        return compute_rotation_matrix(n_d, n)

    def preprocess_dataset(self, dataset: List[Tuple[np.ndarray, np.ndarray]],
                           window_length: int = 21, polyorder: int = 3) -> List[Tuple[np.ndarray, np.ndarray]]:
        cleaned_dataset = []
        for t, p in dataset:
            w = min(window_length, len(p) - 1 if len(p) % 2 == 0 else len(p))
            if w % 2 == 0:
                w -= 1
            if w <= polyorder:
                w = polyorder + 2 if (polyorder + 2) % 2 != 0 else polyorder + 3
            p_smooth = np.zeros_like(p)
            for i in range(p.shape[1]):
                p_smooth[:, i] = savgol_filter(p[:, i], window_length=w, polyorder=polyorder)
            cleaned_dataset.append((t, p_smooth))
        return cleaned_dataset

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
            new_avg[j] = new_avg[j] / counts[j] if counts[j] > 0 else current_avg[j]
        return new_avg

    def run_dba(self, dataset: List[Tuple[np.ndarray, np.ndarray]], taus: List[float],
                max_iter: int = 20, epsilon: float = 1e-5,
                dtw_window: int = None, n_jobs: int = 1) -> Tuple[np.ndarray, float]:
        tau_avg = float(np.mean(taus))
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

    def _resample_to_dt_grid(self, y_padded: np.ndarray, tau_padded: float) -> np.ndarray:
        """Put a padded trajectory on the exact time grid position_basis/rollout use.

        The pipeline carries trajectories at len(y)/tau samples per second, which is
        NOT self.dt: DBA fixes the sample count while tau is the mean demonstration
        duration, and on the right arm those disagree by ~4% (302 samples over
        28.771 s is 0.0960 s, against a configured dt of 0.1). position_basis and
        rollout both step at exactly self.dt, so fitting against raw sample indices
        places the demonstration ~1.3 s later than the model believes. Measured: that
        alone turns a 2.8 mm reconstruction into 11.5 mm.

        The inverse-dynamics route this replaced was immune, because it fitted in the
        phase domain using the true sample times. Position-space fitting is not, so
        the resampling is mandatory rather than cosmetic.
        """
        n_steps = int(tau_padded / self.dt) + 1
        t_src = np.linspace(0.0, tau_padded, len(y_padded))
        t_dst = np.arange(n_steps) * self.dt
        return np.column_stack([np.interp(t_dst, t_src, y_padded[:, k])
                                for k in range(y_padded.shape[1])])

    @staticmethod
    def _pad_trajectory(y: np.ndarray, tau: float, dt: float) -> Tuple[np.ndarray, float, int]:
        n_pad = max(int(0.1 * tau / dt), int(3.0 / dt))
        pad = np.tile(y[-1].copy(), (n_pad, 1))
        return np.vstack([y, pad]), tau + n_pad * dt, n_pad

    @staticmethod
    def _align_demo_to_reference(demo: np.ndarray, reference: np.ndarray,
                                 dtw_window: int = None) -> np.ndarray:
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

    def extract_mean_weight_dba(self, barycenter: np.ndarray, tau_avg: float,
                                num_basis: int, overlap_factor: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        barycenter_padded, tau_padded, _ = self._pad_trajectory(barycenter, tau_avg, self.dt)
        N = len(barycenter_padded)
        t_nom = np.linspace(0, tau_padded, N)
        core = ProDMP(ProDMPConfig(alpha_z=self.alpha_z, alpha_s=self.alpha_s,
                                   num_basis=num_basis, basis_width=overlap_factor,
                                   dt=self.dt))
        s_phase = core.phase(t_nom, tau_padded)
        # barycenter[0]/[-1] are exactly what extractor_node saves as y0_nom/g_nom
        # (padding tiles the final point), so the fit and the runtime rollout use
        # the same endpoints.
        bary_on_grid = self._resample_to_dt_grid(barycenter_padded, tau_padded)
        mu_w = core.fit_weights_position(bary_on_grid, tau_padded,
                                         barycenter[0, :], barycenter[-1, :],
                                         n_steps=len(bary_on_grid), ridge=self.ridge_reg)
        # Reported for the diagnostic plots only, and recovered FORWARD from the
        # fitted weights rather than backward from a double-differentiated
        # recording: this is the forcing the model will actually apply.
        f_avg = core.forcing(s_phase, mu_w)
        return mu_w, s_phase, f_avg, t_nom, tau_padded

    def _shrink_covariance(self, sigma_hat: np.ndarray, num_basis: int) -> np.ndarray:
        rho = float(np.clip(self.cov_shrinkage, 0.0, 1.0))
        sigma_hat = 0.5 * (sigma_hat + sigma_hat.T)
        target_scale = float(np.trace(sigma_hat) / max(num_basis, 1))
        sigma = (1.0 - rho) * sigma_hat + rho * target_scale * np.eye(num_basis)
        sigma += self.cov_floor * np.eye(num_basis)
        return 0.5 * (sigma + sigma.T)

    def extract_covariance_raw_data(self, cleaned_dataset: List[Tuple[np.ndarray, np.ndarray]],
                                    taus: List[float], barycenter: np.ndarray,
                                    mu_w: np.ndarray, num_basis: int,
                                    overlap_factor: float) -> Tuple[np.ndarray, np.ndarray]:
        """Estimate Sigma_w from DTW-aligned, padded demonstration weights.

        Returns:
            ``(sigma_w, all_demo_weights, diagnostics)``. The diagnostics dict is
            RETURNED rather than stored on the instance. It used to be assigned to
            ``self.last_covariance_diagnostics`` and read back later by
            save_dataset() -- but extractor_node calls this method TWICE on the
            SAME extractor (once for position, once for orientation), so the
            orientation pass silently overwrote the position results. Every model
            saved that way carried the ORIENTATION covariance and orientation
            rotation-vector trajectories under the position field names
            (sigma_w_sample_centered / sigma_w_dba_centered /
            aligned_trajectories / s_phase_aligned), which made the whole
            validation report meaningless: the position tube was drawn by
            propagating an orientation covariance ~200x larger in trace.
            The active ``sigma_w`` was never affected -- it is passed to
            save_dataset directly -- so runtime blending was always correct.
            Returning the dict removes the shared mutable state that allowed the
            collision, rather than relying on call ordering.
        """
        M = len(cleaned_dataset)
        D = mu_w.shape[0]
        all_demo_weights = np.zeros((M, D, num_basis))
        all_aligned = []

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
            all_aligned.append(y_aligned.copy())
            y_padded, _, _ = self._pad_trajectory(y_aligned, tau_avg, self.dt)

            y0_i = y_padded[0, :]
            g_i = y_padded[-1, :]
            dir_i = g_i - y0_i
            norm_i = np.linalg.norm(dir_i) + 1e-9
            n_i = dir_i / norm_i
            gamma_i = norm_i / norm_nom
            R_i = compute_rotation_matrix(n_nom, n_i)

            # Position-space counterpart of the forcing canonicalisation this used
            # to do. rollout applies f_real = gamma R f_d, and position is linear in
            # the forcing, so the deviation from the zero-weight rollout obeys the
            # same map: dev_real = gamma R dev_d. Undoing it puts every demo in the
            # nominal frame, exactly as before, but without any derivative.
            y_on_grid = self._resample_to_dt_grid(y_padded, tau_padded)
            _, y_base_i, _ = core.rollout(np.zeros((D, num_basis)), tau_padded,
                                          y0_i, g_i, y0_d=y0_i, g_d=g_i,
                                          n_steps=len(y_on_grid))
            n_fit = min(len(y_base_i), len(y_on_grid))
            dev_i = y_on_grid[:n_fit] - y_base_i[:n_fit]
            dev_canonical = ((1.0 / gamma_i) * (R_i.T @ dev_i.T)).T

            all_demo_weights[i] = core.fit_weights_position_deviation(
                dev_canonical, tau_padded, n_steps=n_fit, ridge=self.ridge_reg)

        w_bar = np.mean(all_demo_weights, axis=0)
        sigma_sample = np.zeros((D, num_basis, num_basis))
        sigma_dba = np.zeros((D, num_basis, num_basis))
        for d in range(D):
            dev_sample = all_demo_weights[:, d, :] - w_bar[d]
            dev_dba = all_demo_weights[:, d, :] - mu_w[d]
            sigma_hat_sample = (dev_sample.T @ dev_sample) / max(M - 1, 1)
            sigma_hat_dba = (dev_dba.T @ dev_dba) / max(M - 1, 1)
            sigma_sample[d] = self._shrink_covariance(sigma_hat_sample, num_basis)
            sigma_dba[d] = self._shrink_covariance(sigma_hat_dba, num_basis)

        bias = float(np.linalg.norm(w_bar - mu_w) / (np.linalg.norm(mu_w) + 1e-12))
        sample_trace = float(np.mean([np.trace(sigma_sample[d]) for d in range(D)]))
        dba_trace = float(np.mean([np.trace(sigma_dba[d]) for d in range(D)]))
        selected = "sample" if self.covariance_center == "both" else self.covariance_center
        sigma_w = sigma_sample if selected == "sample" else sigma_dba

        diagnostics = {
            "covariance_center": selected,
            "ridge_reg": self.ridge_reg,
            "demo_weight_mean": w_bar,
            "sigma_w_sample_centered": sigma_sample,
            "sigma_w_dba_centered": sigma_dba,
            "aligned_trajectories": np.asarray(all_aligned, dtype=float),
            "s_phase_aligned": s_common[:len(barycenter)],
            "sample_mean_mu_w_relative_bias": bias,
            "sample_centered_mean_trace": sample_trace,
            "dba_centered_mean_trace": dba_trace,
        }

        rho = float(np.clip(self.cov_shrinkage, 0.0, 1.0))
        print(f"[COV] Estimated covariance from {M} DTW-aligned demo weight vectors; "
              f"center={selected}, shrinkage rho={rho:.3f}")
        print(f"[FIT] position-space least squares, ridge_reg={self.ridge_reg:.3e}")
        print(f"[COV] ||w_bar - mu_w_DBA|| / ||mu_w_DBA|| = {bias:.3e}; "
              f"mean trace(sample-centered)={sample_trace:.3e}, "
              f"mean trace(DBA-centered)={dba_trace:.3e}")
        return sigma_w, all_demo_weights, diagnostics

    def save_dataset(self, filename: str, barycenter: np.ndarray, s_phase: np.ndarray,
                     tau_avg: float, nominal_pts: Tuple[np.ndarray, np.ndarray],
                     mu_w: np.ndarray, sigma_w: np.ndarray,
                     raw_weights: np.ndarray = None, taus: List[float] = None,
                     raw_dataset: list = None,
                     orientation_data: dict = None,
                     covariance_diagnostics: dict = None,
                     orientation_diagnostics: dict = None):
        """Save extracted ProDMP model to a compressed .npz file.

        Args:
            orientation_data: optional dict with orientation DMP arrays:
                - 'mu_w_ori': (3, num_basis) mean orientation weights
                - 'sigma_w_ori': (3, num_basis, num_basis) orientation covariance
                - 'q0_nom': (4,) reference quaternion (x,y,z,w)
                - 'g_ori_nom': (3,) goal rotation vector relative to q0_nom
                - 'barycenter_ori': (N, 3) orientation barycenter in rotvec space
            covariance_diagnostics: the dict returned by
                extract_covariance_raw_data for the POSITION channel. Passed
                explicitly (not read off the instance) so an orientation pass on
                the same extractor cannot overwrite it -- see that method's
                docstring for the bug this prevents.
            orientation_diagnostics: the same dict for the ORIENTATION channel.
                Stored under '*_ori' names so both channels survive.
        """
        covariance_diagnostics = covariance_diagnostics or {}
        orientation_diagnostics = orientation_diagnostics or {}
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
            'ridge_reg': self.ridge_reg,
            'covariance_center': covariance_diagnostics.get("covariance_center", self.covariance_center),
        }
        if raw_weights is not None:
            save_dict['raw_weights'] = raw_weights
        _diag_keys = ("demo_weight_mean", "sigma_w_sample_centered", "sigma_w_dba_centered",
                      "aligned_trajectories", "s_phase_aligned",
                      "sample_mean_mu_w_relative_bias", "sample_centered_mean_trace",
                      "dba_centered_mean_trace")
        for key in _diag_keys:
            if key in covariance_diagnostics:
                save_dict[key] = covariance_diagnostics[key]
        # Orientation diagnostics keep their own '*_ori' names so BOTH channels
        # are preserved. Previously the orientation pass overwrote the position
        # entries above and its own results were never stored under any name.
        for key in _diag_keys:
            if key in orientation_diagnostics:
                save_dict[f"{key}_ori"] = orientation_diagnostics[key]
        if taus is not None:
            save_dict['taus'] = np.array(taus)
        if raw_dataset is not None:
            save_dict['raw_t'] = np.array([d[0] for d in raw_dataset], dtype=object)
            save_dict['raw_y'] = np.array([d[1] for d in raw_dataset], dtype=object)

        # Orientation DMP data
        if orientation_data is not None:
            for key, val in orientation_data.items():
                if val is not None:
                    save_dict[key] = val

        np.savez_compressed(filepath, **save_dict)
        print(f"[IO] Model successfully saved to {filepath}")


def generate_human_like_dataset(num_demos=6,
                                start_pt=np.array([0., 0., 0.]),
                                goal_pt=np.array([0.2, 0.2, 0.2])):
    trajectories, tau_list = [], []
    dt = 0.01
    direction = goal_pt - start_pt
    length = np.linalg.norm(direction) + 1e-12
    dir_norm = direction / length
    ref_vec = np.array([0.0, 0.0, 1.0])
    if np.allclose(dir_norm, ref_vec) or np.allclose(dir_norm, -ref_vec):
        ref_vec = np.array([0.0, 1.0, 0.0])
    ortho_1 = np.cross(dir_norm, ref_vec); ortho_1 /= np.linalg.norm(ortho_1)
    ortho_2 = np.cross(dir_norm, ortho_1)
    for _ in range(num_demos):
        tau_k = max(1.0, np.random.normal(6.0, 0.8))
        tau_list.append(tau_k)
        num_steps = int(tau_k / dt)
        t = np.linspace(0, tau_k, num_steps)
        u = t / tau_k
        num_viapoints = np.random.randint(2, 5)
        s_viapoints = np.sort(np.random.uniform(0.2, 0.8, num_viapoints))
        s_knots = np.concatenate(([0.0], s_viapoints, [1.0]))
        p_knots = np.zeros((len(s_knots), 3))
        p_knots[0] = start_pt
        p_knots[-1] = goal_pt
        for i, s in enumerate(s_viapoints):
            p_knots[i + 1] = (start_pt + s * direction
                              + np.random.normal(0, 0.015) * ortho_1
                              + np.random.normal(0, 0.015) * ortho_2)
        p_smooth = np.column_stack([PchipInterpolator(s_knots, p_knots[:, d])(u) for d in range(3)])
        trajectories.append((t, p_smooth + np.random.normal(0.0, 0.001, size=(num_steps, 3))))
    return trajectories, tau_list


def ensure_quaternion_continuity(quats: np.ndarray) -> np.ndarray:
    """Ensure temporal continuity of a quaternion sequence by flipping signs.

    Quaternions q and -q represent the same rotation. When recording data,
    sign flips between consecutive samples cause discontinuities that break
    downstream processing (rotation vector conversion, smoothing, DTW).
    This function detects sign flips (dot(q_prev, q_curr) < 0) and negates
    q_curr to keep the sequence in the same hemisphere.

    Args:
        quats: (N, 4) array of quaternions in (x, y, z, w) convention.

    Returns:
        (N, 4) array with consistent sign (same rotation, no flips).
    """
    quats = np.array(quats, dtype=float)
    for i in range(1, len(quats)):
        if np.dot(quats[i - 1], quats[i]) < 0.0:
            quats[i] = -quats[i]
    return quats


def _quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Multiply two quaternions in (x, y, z, w) convention."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ])


def _quat_conjugate(q: np.ndarray) -> np.ndarray:
    """Conjugate (inverse for unit quaternions) in (x, y, z, w) convention."""
    return np.array([-q[0], -q[1], -q[2], q[3]])


def _quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    """Convert a single unit quaternion (x, y, z, w) to a rotation vector (3,).

    The rotation vector rv has direction = rotation axis, magnitude = rotation
    angle (radians). Uses the logarithmic map: rv = 2 * atan2(||v||, w) * v/||v||
    where v = (x, y, z).
    """
    q = np.asarray(q, dtype=float)
    # Ensure w >= 0 for shorter-path convention
    if q[3] < 0.0:
        q = -q
    v = q[:3]
    w = q[3]
    sin_half = np.linalg.norm(v)
    if sin_half < 1e-10:
        # Small angle: rv ~ 2 * v (Taylor expansion of atan2)
        return 2.0 * v
    angle = 2.0 * np.arctan2(sin_half, w)
    return (angle / sin_half) * v


def _rotvec_to_quat(rv: np.ndarray) -> np.ndarray:
    """Convert a rotation vector (3,) to a unit quaternion (x, y, z, w).

    Inverse of _quat_to_rotvec: exponential map.
    """
    rv = np.asarray(rv, dtype=float)
    angle = np.linalg.norm(rv)
    if angle < 1e-10:
        # Small angle: q ~ (rv/2, 1) normalized
        return np.array([rv[0] / 2.0, rv[1] / 2.0, rv[2] / 2.0, 1.0])
    half = angle / 2.0
    axis = rv / angle
    s = np.sin(half)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, np.cos(half)])


def quaternions_to_relative_rotvec(quats: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert an Nx4 quaternion trajectory to Nx3 rotation vectors relative to quats[0].

    Each rotation vector rv(t) = log(q0_inv * q(t)), so rv(0) = [0,0,0] by
    construction. This representation is smooth when the total rotation is
    well below pi (180 degrees).

    Args:
        quats: (N, 4) quaternions in (x, y, z, w) convention. Should already
               have sign continuity enforced.

    Returns:
        (rotvecs, q0) where rotvecs is (N, 3) and q0 is the reference
        quaternion (4,).
    """
    quats = np.asarray(quats, dtype=float)
    q0 = quats[0].copy()
    q0_inv = _quat_conjugate(q0)
    N = len(quats)
    rotvecs = np.zeros((N, 3))
    for i in range(N):
        q_rel = _quat_multiply(q0_inv, quats[i])
        rotvecs[i] = _quat_to_rotvec(q_rel)
    return rotvecs, q0


def _skew_symmetric(v: np.ndarray) -> np.ndarray:
    """3x3 skew-symmetric cross-product matrix [v]x for a 3-vector v."""
    v = np.asarray(v, dtype=float)
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ])


def _right_jacobian_so3(phi: np.ndarray) -> np.ndarray:
    """Right Jacobian J_r(phi) of SO(3) at the rotation vector phi.

    Relates a rotation-vector RATE to the BODY angular velocity of the
    relative rotation Exp(phi(t)): omega_body = J_r(phi) @ phi_dot. See e.g.
    Sola, "A micro Lie theory for state estimation in robotics", Eq. 145.

    Falls back to the second-order Taylor expansion near phi=0 (theta -> 0),
    where the closed form below has a removable 0/0 singularity.
    """
    phi = np.asarray(phi, dtype=float)
    theta = float(np.linalg.norm(phi))
    skew_phi = _skew_symmetric(phi)
    if theta < 1e-6:
        return np.eye(3) - 0.5 * skew_phi + (1.0 / 6.0) * (skew_phi @ skew_phi)
    a = (1.0 - np.cos(theta)) / (theta ** 2)
    b = (theta - np.sin(theta)) / (theta ** 3)
    return np.eye(3) - a * skew_phi + b * (skew_phi @ skew_phi)


def _quat_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix for a unit quaternion (x, y, z, w)."""
    x, y, z, w = np.asarray(q, dtype=float)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ])


def rotvec_rate_to_angular_velocity(rv: np.ndarray, rv_dot: np.ndarray,
                                    q0: np.ndarray) -> np.ndarray:
    """World/spatial-frame angular velocity for q(t) = q0 * exp(rv(t)).

    A rotation-vector RATE (rv_dot) is not itself an angular velocity: the
    exponential map's derivative introduces the SO(3) right Jacobian. This
    computes the spatial angular velocity omega = R(t) @ J_r(rv) @ rv_dot,
    where R(t) is the rotation matrix of q(t) = q0 * exp(rv(t)); this is the
    angular velocity expressed in the SAME fixed/world frame as q0 (e.g.
    base_footprint), matching the convention used for linear velocity.

    Args:
        rv: (3,) current rotation vector relative to q0.
        rv_dot: (3,) current rotation-vector rate (d(rv)/dt), NOT an angular velocity.
        q0: (4,) reference quaternion (x, y, z, w) that rv is relative to.

    Returns:
        (3,) angular velocity in rad/s, expressed in the same frame as q0.
    """
    q_current = rotvec_to_quaternion(rv, q0)
    R_current = _quat_to_rotation_matrix(q_current)
    J_r = _right_jacobian_so3(rv)
    return R_current @ (J_r @ np.asarray(rv_dot, dtype=float))


def angular_velocity_to_rotvec_rate(rv: np.ndarray, omega: np.ndarray,
                                    q0: np.ndarray) -> np.ndarray:
    """Inverse of rotvec_rate_to_angular_velocity: spatial angular velocity ->
    rotation-vector-space RATE, for q(t) = q0 * exp(rv(t)).

    omega = R(t) @ J_r(rv) @ rv_dot   =>   rv_dot = J_r(rv)^-1 @ R(t)^T @ omega.

    Needed to feed a MEASURED spatial angular velocity (e.g. the operator's
    commanded angular velocity) into the DMP's rotation-vector-space transformation
    system (which evolves rv/rv_dot, not omega directly) -- the exact inverse
    of the map already used to convert the DMP's OWN rv_dot output back into a
    physical omega (see rotvec_rate_to_angular_velocity's docstring for why the
    two are not interchangeable without this Jacobian).

    Args:
        rv: (3,) current rotation vector relative to q0.
        omega: (3,) spatial angular velocity (same frame as q0), rad/s.
        q0: (4,) reference quaternion (x, y, z, w) that rv is relative to.

    Returns:
        (3,) rotation-vector-space rate d(rv)/dt.
    """
    q_current = rotvec_to_quaternion(rv, q0)
    R_current = _quat_to_rotation_matrix(q_current)
    J_r = _right_jacobian_so3(rv)
    # J_r is well-conditioned for rotation angles < pi (its eigenvalues stay
    # bounded away from 0 there); regularise defensively in case a numerically
    # extreme rv is ever encountered.
    J_r_reg = J_r + 1e-9 * np.eye(3)
    try:
        J_r_inv = np.linalg.inv(J_r_reg)
    except np.linalg.LinAlgError:
        J_r_inv = np.linalg.pinv(J_r_reg)
    return J_r_inv @ (R_current.T @ np.asarray(omega, dtype=float))


def rotvec_to_quaternion(rv: np.ndarray, q0: np.ndarray) -> np.ndarray:
    """Convert a rotation vector back to a quaternion given the reference q0.

    q_out = q0 * exp(rv)

    Args:
        rv: (3,) rotation vector in the relative frame.
        q0: (4,) reference quaternion (x, y, z, w).

    Returns:
        (4,) quaternion (x, y, z, w).
    """
    q_rel = _rotvec_to_quat(rv)
    return _quat_multiply(q0, q_rel)


def load_demonstrations_from_csv(directory: str, arm: str = None,
                                 load_orientation: bool = False):
    """Load demonstrations from CSV files.

    Args:
        directory: path to the directory containing CSV files.
        arm: if provided, only load files matching 'demo_{arm}_*.csv'.
        load_orientation: if True, also return quaternion data from the CSVs.

    Returns:
        If load_orientation is False (default):
            (dataset, taus) where dataset is List[(t, y_pos)] with y_pos shape (N,3).
        If load_orientation is True:
            (dataset, taus, ori_dataset) where ori_dataset is List[np.ndarray]
            with each entry shape (N, 4) in (x, y, z, w) convention, or None
            entries for demos that lack quaternion columns.
    """
    import glob as _glob
    # Defensive: glob.glob() does NOT expand a leading "~", unlike an interactive
    # shell. If demo_dir/data_dir was passed as e.g. "-p demo_dir:=~/foo/bar" (a
    # mid-word "~" that bash itself would not expand either, since tilde
    # expansion only applies at the start of a shell word), this silently
    # matched 0 files and triggered the synthetic-data fallback instead of an
    # error. Expanding here makes an unexpanded "~" work regardless of how the
    # path was supplied (CLI override, YAML, or launch argument).
    directory = os.path.expanduser(directory)
    pattern = os.path.join(directory, f"demo_{arm}_*.csv" if arm else "*.csv")
    paths = sorted(_glob.glob(pattern))
    dataset: List[Tuple[np.ndarray, np.ndarray]] = []
    taus: List[float] = []
    ori_dataset: List[np.ndarray] = []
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
        if load_orientation:
            names = set(rows.dtype.names or [])
            if {'quat_x', 'quat_y', 'quat_z', 'quat_w'}.issubset(names):
                q = np.column_stack([rows['quat_x'], rows['quat_y'],
                                     rows['quat_z'], rows['quat_w']]).astype(float)
                ori_dataset.append(q)
            else:
                ori_dataset.append(None)
    if load_orientation:
        return dataset, taus, ori_dataset
    return dataset, taus


if __name__ == "__main__":
    dataset, taus = generate_human_like_dataset(num_demos=6)
    extractor = ProDMPExtractor(covariance_center="both")
    cleaned_dataset = extractor.preprocess_dataset(dataset)
    barycenter, tau_avg = extractor.run_dba(cleaned_dataset, taus, max_iter=20, epsilon=1e-5)
    mu_w, s_phase_nom, _, _, tau_padded = extractor.extract_mean_weight_dba(barycenter, tau_avg, 50, 1.0)
    sigma_w, raw_weights, cov_diag = extractor.extract_covariance_raw_data(
        cleaned_dataset, taus, barycenter, mu_w, 50, 1.0)
    extractor.save_dataset("prodmp_cbf_model", barycenter, s_phase_nom, tau_padded,
                           (barycenter[0, :], barycenter[-1, :]),
                           mu_w, sigma_w, raw_weights, taus, cleaned_dataset,
                           covariance_diagnostics=cov_diag)
