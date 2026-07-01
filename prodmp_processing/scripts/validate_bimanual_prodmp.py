#!/usr/bin/env python3
"""
validate_bimanual_prodmp.py

ProDMP Validation Protocol for the Bimanual Coordinated Assembly task.
================================================================================

This standalone script validates the existing ``ProDMPExtractor`` package against
the requirements of the Shared Autonomy architecture BEFORE it is wired into the
real-time QP controller. It performs the three steps of the validation protocol:

1. LOAD   : Load a subset of demonstration trajectories (>= 5) of the bimanual
            task. Each demonstration records the Cartesian position of BOTH
            end-effectors (left = receptacle holder, right = inserter). If no
            CSV demonstrations are found on disk, a physically plausible synthetic
            dataset is generated and written to disk so the load path is always
            exercised and the script is fully reproducible.

2. TRAIN  : Train the ProDMP offline, INDEPENDENTLY for each arm, using the
            project's own ``ProDMPExtractor`` (DBA mean -> mu_w, raw demos ->
            Sigma_w in weight space).

3. EVALUATE: Verify that, for BOTH end-effectors, we can recover in Cartesian
            space:
              * the mean trajectory          mu_t            (N, 3)
              * the mean velocity            mu_dot_t        (N, 3)
              * the time-varying covariance  Sigma_t         (N, 3, 3)
              * the time-varying velocity covariance Sigma_dot_t (N, 3, 3)
            The position/velocity covariances are propagated from the learned
            weight covariance Sigma_w through the (nonlinear) DMP integrator using
            Monte-Carlo sampling. Sigma_dot_t and mu_dot_t are precisely the
            predicted velocity distribution N(mu_dot_t, Sigma_dot_t) consumed by
            the SharedAutonomyArbitrator agreement (Kalman) module.

The script asserts the mathematical validity of every produced quantity (correct
shapes, symmetry and positive semi-definiteness of every covariance slice) and
writes a per-arm ``.npz`` model plus optional diagnostic figures.

Usage
-----
    python3 validate_bimanual_prodmp.py                 # default run
    python3 validate_bimanual_prodmp.py --plot          # also render figures
    python3 validate_bimanual_prodmp.py --regenerate    # force new demo data
    python3 validate_bimanual_prodmp.py --data-dir /path/to/demos

Exit code is 0 only if all validation checks pass.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

# --------------------------------------------------------------------------- #
# Import the project's ProDMP extractor.
# We add ONLY the inner module directory to sys.path so that we import
# ``prodmp_extractor`` directly. This avoids importing ROS-dependent siblings
# (e.g. prodmp_visualizer imports rclpy at module scope).
# --------------------------------------------------------------------------- #
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PKG_MODULE_DIR = os.path.normpath(os.path.join(_THIS_DIR, "..", "prodmp_processing"))
if _PKG_MODULE_DIR not in sys.path:
    sys.path.insert(0, _PKG_MODULE_DIR)

try:
    from prodmp_extractor import ProDMPExtractor  # type: ignore
    from prodmp_core import ProDMP as _CoreProDMP, ProDMPConfig as _CoreConfig  # type: ignore
except Exception as exc:  # pragma: no cover - defensive import guard
    raise ImportError(
        f"Could not import ProDMP modules from {_PKG_MODULE_DIR}: {exc}"
    ) from exc


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
ARMS: Tuple[str, str] = ("left", "right")
CSV_HEADER: List[str] = ["time", "left_x", "left_y", "left_z", "right_x", "right_y", "right_z"]


@dataclass
class ProDMPConfig:
    """ProDMP hyper-parameters, kept consistent with config/prodmp_params.yaml."""

    alpha_z: float = 25.0          # spring constant of the canonical system
    alpha_s: float = 4.0           # phase decay: 4.0 balances shape fidelity vs goal convergence
    num_basis: int = 15            # RBF count. With alpha_s=4 the RBF centers are close
                                    # together, so the basis Gram matrix Psi^T Psi becomes
                                    # ill-conditioned once num_basis grows much past ~15-20
                                    # (adjacent kernels become near-collinear). An
                                    # ill-conditioned ridge fit produces large, alternating-
                                    # sign weights ("checkerboard" Sigma_w, ringing in mu_f)
                                    # that do NOT improve reproduction - they make it worse.
                                    # Prefer fewer, well-separated basis functions over more.
    overlap: float = 1.0           # basis_width
    dt: float = 0.01               # nominal control timestep
    settle: float = 2.0            # extra seconds integrated past tau so the goal converges
    solver: str = "ridge"          # regression solver used by the extractor
    mc_samples: int = 200          # Monte-Carlo samples for covariance propagation
    n_jobs: int = 1                # parallel workers for DBA/DTW (needs joblib; -1 = all cores)
    dtw_window: int = 0            # Sakoe-Chiba band in samples (0 = unconstrained)

    @property
    def beta_z(self) -> float:
        return self.alpha_z / 4.0  # critical damping


@dataclass
class ArmModel:
    """Container for a single arm's trained ProDMP and its evaluated statistics."""

    arm: str
    mu_w: np.ndarray                       # (3, num_basis)
    sigma_w: np.ndarray                    # (3, num_basis, num_basis)
    barycenter: np.ndarray                 # (N_bary, 3)
    tau_avg: float
    y0_nom: np.ndarray                     # (3,)
    g_nom: np.ndarray                      # (3,)
    # Evaluated Cartesian-space statistics (filled by evaluate_cartesian_statistics)
    time: np.ndarray = field(default=None)         # (N,)
    mu_t: np.ndarray = field(default=None)         # (N, 3)
    mu_dot_t: np.ndarray = field(default=None)     # (N, 3)
    sigma_t: np.ndarray = field(default=None)      # (N, 3, 3)
    sigma_dot_t: np.ndarray = field(default=None)  # (N, 3, 3)
    # Data retained for diagnostic plots
    raw_weights: np.ndarray = field(default=None)      # (M, 3, num_basis)
    s_phase: np.ndarray = field(default=None)          # (N_bary,) nominal phase
    raw_trajectories: List[np.ndarray] = field(default=None)  # list of (Ni, 3)


# --------------------------------------------------------------------------- #
# 1. DATA: synthetic generation + CSV IO
# --------------------------------------------------------------------------- #
def generate_bimanual_dataset(
    num_demos: int = 6,
    dt: float = 0.01,
    seed: int = 42,
) -> Tuple[List[Dict[str, np.ndarray]], List[float]]:
    """Generate physically plausible demonstrations of a bimanual assembly task.

    Scenario: a peg-in-hole / insertion task on a table.
      * LEFT arm  -> holds and stabilises the receptacle at a target pose. It
                     performs a short approach to the hold pose then stays put
                     (low spatial variance, the autonomous-policy arm).
      * RIGHT arm -> performs the insertion approach toward the receptacle with
                     human-like variability and intermediate via-points (higher
                     variance, the shared-autonomy arm).

    Both arms share the same per-demonstration duration ``tau`` because they are
    recorded simultaneously.

    Returns
    -------
    demos : list of dict
        Each dict has keys 'time' (N,), 'left' (N, 3), 'right' (N, 3).
    taus : list of float
        Per-demonstration duration.
    """
    rng = np.random.default_rng(seed)

    # Nominal task geometry (metres, base frame).
    left_start = np.array([0.45, 0.25, 0.95])
    left_hold = np.array([0.55, 0.10, 0.90])    # receptacle hold pose
    right_start = np.array([0.45, -0.30, 1.05])
    right_goal = np.array([0.56, 0.09, 0.91])   # insertion point just above hold

    demos: List[Dict[str, np.ndarray]] = []
    taus: List[float] = []

    for _ in range(num_demos):
        tau_k = float(max(3.5, rng.normal(5.0, 0.6)))
        taus.append(tau_k)
        n_steps = int(tau_k / dt)
        t = np.linspace(0.0, tau_k, n_steps)
        phase = t / tau_k  # normalised 0 -> 1

        # ---- LEFT arm: smooth approach (first 30%) then hold with small jitter.
        left_goal_k = left_hold + rng.normal(0.0, 0.004, 3)
        approach = np.clip(phase / 0.3, 0.0, 1.0)
        smooth = 0.5 * (1.0 - np.cos(np.pi * approach))  # minimum-jerk-like ramp
        left = left_start[None, :] + smooth[:, None] * (left_goal_k - left_start)[None, :]
        left += rng.normal(0.0, 0.0015, left.shape)  # sensor / hold jitter

        # ---- RIGHT arm: curved insertion reach with smooth, BOUNDED variability.
        # A straight start->goal base plus low-frequency lateral "bumps" that vanish
        # at both endpoints. (Cubic splines through randomly spaced via-points were
        # prone to overshoot into large self-intersecting loops, especially as the
        # number of demos grew, so we use smooth half-sine modes instead.)
        right_goal_k = right_goal + rng.normal(0.0, 0.006, 3)
        direction = right_goal_k - right_start
        n = direction / (np.linalg.norm(direction) + 1e-9)
        ref = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(n, ref)) > 0.95:
            ref = np.array([0.0, 1.0, 0.0])
        o1 = np.cross(n, ref); o1 /= np.linalg.norm(o1)
        o2 = np.cross(n, o1)

        base = right_start[None, :] + phase[:, None] * direction[None, :]
        mode1 = np.sin(np.pi * phase)          # single hump, zero at phase 0 and 1
        mode2 = np.sin(2.0 * np.pi * phase)    # S-shape, zero at phase 0 and 1
        lat1 = rng.normal(0.0, 0.03) * mode1 + rng.normal(0.0, 0.015) * mode2
        lat2 = rng.normal(0.0, 0.03) * mode1 + rng.normal(0.0, 0.015) * mode2
        right = base + lat1[:, None] * o1[None, :] + lat2[:, None] * o2[None, :]
        right += rng.normal(0.0, 0.0015, right.shape)

        demos.append({"time": t, "left": left, "right": right})

    return demos, taus


def write_demo_csvs(demos: List[Dict[str, np.ndarray]], demo_dir: str) -> List[str]:
    """Persist demonstrations as CSV files (one per demonstration)."""
    os.makedirs(demo_dir, exist_ok=True)
    paths: List[str] = []
    for idx, demo in enumerate(demos):
        path = os.path.join(demo_dir, f"bimanual_demo_{idx:02d}.csv")
        with open(path, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(CSV_HEADER)
            t, left, right = demo["time"], demo["left"], demo["right"]
            for k in range(len(t)):
                writer.writerow(
                    [f"{t[k]:.6f}"]
                    + [f"{v:.6f}" for v in left[k]]
                    + [f"{v:.6f}" for v in right[k]]
                )
        paths.append(path)
    return paths


def load_demo_csvs(demo_dir: str) -> Tuple[List[Dict[str, np.ndarray]], List[float]]:
    """Load all bimanual demonstration CSV files from a directory."""
    paths = sorted(glob.glob(os.path.join(demo_dir, "*.csv")))
    demos: List[Dict[str, np.ndarray]] = []
    taus: List[float] = []
    for path in paths:
        rows = np.genfromtxt(path, delimiter=",", names=True)
        if rows.size == 0:
            continue
        t = np.atleast_1d(rows["time"]).astype(float)
        left = np.column_stack([rows["left_x"], rows["left_y"], rows["left_z"]]).astype(float)
        right = np.column_stack([rows["right_x"], rows["right_y"], rows["right_z"]]).astype(float)
        demos.append({"time": t, "left": left, "right": right})
        taus.append(float(t[-1]))
    return demos, taus


# --------------------------------------------------------------------------- #
# 2. TRAIN: run the project's extractor for one arm
# --------------------------------------------------------------------------- #
def _warn_if_ill_conditioned(arm: str, s_phase: np.ndarray, cfg: ProDMPConfig,
                             cond_threshold: float = 1e5) -> None:
    """Warn when the RBF basis Gram matrix Psi^T Psi is ill-conditioned.

    With alpha_s fixed, growing num_basis packs the RBF centers closer together;
    past a point adjacent kernels become nearly collinear and the ridge fit (with
    a small, fixed regularizer) starts producing large, alternating-sign weights
    that fit noise in the near-null directions of the Gram matrix rather than the
    real forcing shape. This shows up as a "checkerboard" Sigma_w and visible
    ringing in the reconstructed mean forcing mu_f - and, counter-intuitively,
    WORSE reproduction of the DBA barycenter than fewer basis functions. This is
    a diagnostic warning only; the fit still proceeds.
    """
    core = _make_core(cfg)
    Psi = core.basis(s_phase)
    cond = np.linalg.cond(Psi.T @ Psi)
    if cond > cond_threshold:
        print(f"      WARNING [{arm}]: basis Gram matrix is ill-conditioned "
              f"(cond={cond:.2e} > {cond_threshold:.0e}) with num_basis={cfg.num_basis}, "
              f"alpha_s={cfg.alpha_s}. This can cause ringing in mu_f / a checkerboard "
              f"Sigma_w and DEGRADE reproduction. Try reducing --num-basis (e.g. 12-20) "
              f"and/or increasing --basis-width.")


def train_arm(
    arm: str,
    demos: List[Dict[str, np.ndarray]],
    taus: List[float],
    cfg: ProDMPConfig,
) -> ArmModel:
    """Train a ProDMP for a single arm using the project's ProDMPExtractor."""
    dataset: List[Tuple[np.ndarray, np.ndarray]] = [(d["time"], d[arm]) for d in demos]

    extractor = ProDMPExtractor(
        alpha_z=cfg.alpha_z, alpha_s=cfg.alpha_s, dt=cfg.dt, solver=cfg.solver
    )

    cleaned = extractor.preprocess_dataset(dataset)
    barycenter, tau_avg = extractor.run_dba(
        cleaned, taus, max_iter=20, epsilon=1e-5,
        dtw_window=(cfg.dtw_window or None), n_jobs=cfg.n_jobs,
    )
    mu_w, s_phase, _, _ = extractor.extract_mean_weight_dba(
        barycenter, tau_avg, cfg.num_basis, cfg.overlap
    )
    sigma_w, raw_weights = extractor.extract_covariance_raw_data(
        cleaned, taus, barycenter, mu_w, cfg.num_basis, cfg.overlap
    )

    if cfg.solver == "ridge":
        _warn_if_ill_conditioned(arm, s_phase, cfg)

    return ArmModel(
        arm=arm,
        mu_w=mu_w,
        sigma_w=sigma_w,
        barycenter=barycenter,
        tau_avg=float(tau_avg),
        y0_nom=barycenter[0, :].copy(),
        g_nom=barycenter[-1, :].copy(),
        raw_weights=raw_weights,
        s_phase=s_phase,
        raw_trajectories=[y.copy() for (_, y) in cleaned],
    )


# --------------------------------------------------------------------------- #
# 3. EVALUATE: propagate weight-space statistics to Cartesian space
# --------------------------------------------------------------------------- #
def _rbf_vector(s_val: float, cfg: ProDMPConfig) -> np.ndarray:
    """Deprecated: kept only for backward compatibility. The basis now lives in
    prodmp_core (single source of truth) and includes the phase multiplier."""
    core = _CoreProDMP(_CoreConfig(alpha_z=cfg.alpha_z, alpha_s=cfg.alpha_s,
                                   num_basis=cfg.num_basis, basis_width=cfg.overlap, dt=cfg.dt))
    return core.basis(np.array([s_val]))[0]


def _integrate_dmp(
    weights: np.ndarray,
    y0: np.ndarray,
    goal: np.ndarray,
    tau: float,
    cfg: ProDMPConfig,
    n_steps: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Roll out the DMP using the shared prodmp_core (the SAME math used by the
    extractor and the real-time reference generator). Evaluated at the nominal
    frame (gamma = 1, R = I), which is the correct context for validating the
    learned model itself.
    """
    core = _CoreProDMP(_CoreConfig(alpha_z=cfg.alpha_z, alpha_s=cfg.alpha_s,
                                   num_basis=cfg.num_basis, basis_width=cfg.overlap, dt=cfg.dt))
    return core.rollout(weights, tau, y0, goal, y0_d=y0, g_d=goal, n_steps=n_steps)


def _sample_weights(mu_w: np.ndarray, sigma_w: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw one weight sample per Cartesian dimension from N(mu_w, Sigma_w)."""
    sample = np.zeros_like(mu_w)
    for dim in range(mu_w.shape[0]):
        cov = 0.5 * (sigma_w[dim] + sigma_w[dim].T)               # symmetrise
        cov = cov + np.eye(cov.shape[0]) * 1e-9                   # regularise
        sample[dim] = rng.multivariate_normal(mu_w[dim], cov)
    return sample


def evaluate_cartesian_statistics(model: ArmModel, cfg: ProDMPConfig, seed: int = 7) -> ArmModel:
    """Compute mu_t, mu_dot_t and the time-varying covariances Sigma_t / Sigma_dot_t.

    The mean is obtained by integrating the nominal (mean) weights. The covariance
    is propagated through the nonlinear DMP integrator via Monte-Carlo sampling of
    the learned weight distribution N(mu_w, Sigma_w).
    """
    settling = cfg.settle
    n_steps = int((model.tau_avg + settling) / cfg.dt) + 1

    # Deterministic mean roll-out.
    time, mu_t, mu_dot_t = _integrate_dmp(
        model.mu_w, model.y0_nom, model.g_nom, model.tau_avg, cfg, n_steps
    )

    # Monte-Carlo roll-outs for covariance propagation.
    rng = np.random.default_rng(seed)
    pos_samples = np.zeros((cfg.mc_samples, n_steps, 3))
    vel_samples = np.zeros((cfg.mc_samples, n_steps, 3))
    for k in range(cfg.mc_samples):
        w_k = _sample_weights(model.mu_w, model.sigma_w, rng)
        _, pos_k, vel_k = _integrate_dmp(
            w_k, model.y0_nom, model.g_nom, model.tau_avg, cfg, n_steps
        )
        pos_samples[k] = pos_k
        vel_samples[k] = vel_k

    sigma_t = np.zeros((n_steps, 3, 3))
    sigma_dot_t = np.zeros((n_steps, 3, 3))
    for i in range(n_steps):
        # rowvar=False -> each row is an observation (sample), columns are x/y/z.
        sigma_t[i] = np.cov(pos_samples[:, i, :], rowvar=False)
        sigma_dot_t[i] = np.cov(vel_samples[:, i, :], rowvar=False)

    # After the movement ends (t > tau) the phase is ~0 and the forcing has
    # vanished, so the Monte-Carlo samples merely relax onto the shared goal at
    # slightly different rates. That relaxation makes the empirical variance
    # transiently grow again ("pinch then reopen") before decaying, which is a
    # numerical artifact of the covariance ESTIMATION, not task variability.
    # Freeze the covariance at its end-of-motion (t=tau) value through the settle
    # window so the tube stays flat/tight once the movement is actually over.
    tau_idx = min(int(model.tau_avg / cfg.dt), n_steps - 1)
    sigma_t[tau_idx + 1:] = sigma_t[tau_idx]
    sigma_dot_t[tau_idx + 1:] = sigma_dot_t[tau_idx]

    model.time = time
    model.mu_t = mu_t
    model.mu_dot_t = mu_dot_t
    model.sigma_t = sigma_t
    model.sigma_dot_t = sigma_dot_t
    return model


# --------------------------------------------------------------------------- #
# Validation checks
# --------------------------------------------------------------------------- #
def _is_symmetric_psd(matrix: np.ndarray, tol: float = 1e-6) -> bool:
    if not np.allclose(matrix, matrix.T, atol=1e-8):
        return False
    eigenvalues = np.linalg.eigvalsh(0.5 * (matrix + matrix.T))
    return bool(np.min(eigenvalues) >= -tol)


def validate_model(model: ArmModel, cfg: ProDMPConfig) -> List[str]:
    """Return a list of human-readable failure messages (empty == all good)."""
    failures: List[str] = []
    nb = cfg.num_basis
    N = len(model.time)

    def check(condition: bool, message: str) -> None:
        if not condition:
            failures.append(f"[{model.arm}] {message}")

    # Weight-space shapes.
    check(model.mu_w.shape == (3, nb), f"mu_w shape {model.mu_w.shape} != (3, {nb})")
    check(model.sigma_w.shape == (3, nb, nb),
          f"sigma_w shape {model.sigma_w.shape} != (3, {nb}, {nb})")

    # Weight covariance must be symmetric PSD per dimension.
    for dim in range(3):
        check(_is_symmetric_psd(model.sigma_w[dim]),
              f"sigma_w[{dim}] is not symmetric positive semi-definite")

    # Cartesian mean shapes.
    check(model.mu_t.shape == (N, 3), f"mu_t shape {model.mu_t.shape} != ({N}, 3)")
    check(model.mu_dot_t.shape == (N, 3), f"mu_dot_t shape {model.mu_dot_t.shape} != ({N}, 3)")
    check(np.all(np.isfinite(model.mu_t)), "mu_t contains non-finite values")
    check(np.all(np.isfinite(model.mu_dot_t)), "mu_dot_t contains non-finite values")

    # Time-varying covariance shapes + PSD for every slice.
    check(model.sigma_t.shape == (N, 3, 3), f"sigma_t shape {model.sigma_t.shape} != ({N}, 3, 3)")
    check(model.sigma_dot_t.shape == (N, 3, 3),
          f"sigma_dot_t shape {model.sigma_dot_t.shape} != ({N}, 3, 3)")
    psd_pos = all(_is_symmetric_psd(model.sigma_t[i]) for i in range(N))
    psd_vel = all(_is_symmetric_psd(model.sigma_dot_t[i]) for i in range(N))
    check(psd_pos, "at least one Sigma_t slice is not symmetric PSD")
    check(psd_vel, "at least one Sigma_dot_t slice is not symmetric PSD")

    # The mean trajectory must actually reach the demonstrated goal.
    goal_error = float(np.linalg.norm(model.mu_t[-1] - model.g_nom))
    check(goal_error < 0.05, f"mean trajectory end is {goal_error*1000:.1f} mm from goal (>50 mm)")

    return failures


# --------------------------------------------------------------------------- #
# Reporting + IO
# --------------------------------------------------------------------------- #
def summarise_model(model: ArmModel) -> None:
    """Print a concise numeric summary for one arm."""
    mean_pos_std = np.sqrt(np.maximum(np.trace(model.sigma_t, axis1=1, axis2=2), 0.0))
    mean_vel_std = np.sqrt(np.maximum(np.trace(model.sigma_dot_t, axis1=1, axis2=2), 0.0))
    print(f"  Arm '{model.arm}':")
    print(f"    tau_avg                 : {model.tau_avg:.3f} s")
    print(f"    start (y0)              : {np.round(model.y0_nom, 4).tolist()}")
    print(f"    goal  (g)               : {np.round(model.g_nom, 4).tolist()}")
    print(f"    mu_t                    : shape {model.mu_t.shape}")
    print(f"    Sigma_t                 : shape {model.sigma_t.shape}")
    print(f"    max position 1-sigma    : {np.max(mean_pos_std)*1000:.2f} mm")
    print(f"    max velocity 1-sigma    : {np.max(mean_vel_std)*1000:.2f} mm/s")
    print(f"    goal-reaching error     : {np.linalg.norm(model.mu_t[-1]-model.g_nom)*1000:.2f} mm")


def save_model(model: ArmModel, out_dir: str) -> str:
    """Persist the trained model and evaluated Cartesian statistics to .npz."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"prodmp_bimanual_{model.arm}.npz")
    np.savez_compressed(
        path,
        arm=model.arm,
        mu_w=model.mu_w,
        sigma_w=model.sigma_w,
        barycenter=model.barycenter,
        tau_avg=model.tau_avg,
        y0_nom=model.y0_nom,
        g_nom=model.g_nom,
        time=model.time,
        mu_t=model.mu_t,
        mu_dot_t=model.mu_dot_t,
        sigma_t=model.sigma_t,
        sigma_dot_t=model.sigma_dot_t,
    )
    return path


def _make_core(cfg: ProDMPConfig) -> "_CoreProDMP":
    return _CoreProDMP(_CoreConfig(alpha_z=cfg.alpha_z, alpha_s=cfg.alpha_s,
                                   num_basis=cfg.num_basis, basis_width=cfg.overlap, dt=cfg.dt))


def _reconstruct_forcing(model: ArmModel, cfg: ProDMPConfig):
    """Reconstruct the forcing term mean, per-demo terms and phase-dependent sigma.

    Uses the SAME phase-multiplied basis as the core (single source of truth).
    Returns (s_phase, mu_f[N,3], f_m[M,N,3], sigma_f[N,3]).
    """
    core = _make_core(cfg)
    Psi = core.basis(model.s_phase)                       # (N, K) with phase multiplier
    mu_f = Psi @ model.mu_w.T                             # (N, 3)
    M = model.raw_weights.shape[0]
    f_m = np.stack([Psi @ model.raw_weights[m].T for m in range(M)], axis=0)  # (M, N, 3)
    sigma_f = np.zeros((len(model.s_phase), 3))
    for dim in range(3):
        var = np.einsum("nk,kl,nl->n", Psi, model.sigma_w[dim], Psi)   # diag(Psi Sw Psi^T)
        sigma_f[:, dim] = np.sqrt(np.clip(var, 0.0, None))
    return model.s_phase, mu_f, f_m, sigma_f


def _plot_forcing_validation(plt, model: ArmModel, cfg: ProDMPConfig, out_dir: str) -> str:
    """Forcing-term reconstruction with the 2-sigma confidence tube vs phase.

    Equivalent to prodmp_validator.py but for the corrected (phase-multiplied) basis.
    """
    s_phase, mu_f, f_m, sigma_f = _reconstruct_forcing(model, cfg)
    fig, axs = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    fig.suptitle(f"Forcing-term validation - '{model.arm}' arm: mean, demos and 2-sigma tube")
    labels = ["X", "Y", "Z"]
    M = f_m.shape[0]
    for dim in range(3):
        for m in range(M):
            axs[dim].plot(s_phase, f_m[m, :, dim], color="gray", alpha=0.4,
                          label="individual demos" if m == 0 else "")
        axs[dim].plot(s_phase, mu_f[:, dim], color="red", lw=2, label=r"mean $\mu_f$")
        axs[dim].fill_between(s_phase, mu_f[:, dim] - 2 * sigma_f[:, dim],
                              mu_f[:, dim] + 2 * sigma_f[:, dim],
                              color="blue", alpha=0.2, label=r"$\pm 2\sigma$")
        axs[dim].set_ylabel(f"forcing {labels[dim]}")
        axs[dim].grid(True, alpha=0.3)
        axs[dim].invert_xaxis()  # phase decays 1 (start) -> 0 (goal)
        if dim == 0:
            axs[dim].legend(loc="best")
    axs[2].set_xlabel(r"phase $s$  (1 = start, 0 = goal)")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = os.path.join(out_dir, f"prodmp_bimanual_{model.arm}_forcing.png")
    fig.savefig(path, dpi=120)
    return path


def _plot_covariance_heatmaps(plt, model: ArmModel, out_dir: str) -> str:
    """Weight covariance Sigma_w heatmaps per axis (as in prodmp_analyzer.py)."""
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.5))
    fig.suptitle(rf"Weight covariance $\Sigma_w$ - '{model.arm}' arm", fontsize=14)
    labels = ["X", "Y", "Z"]
    vmin, vmax = float(np.min(model.sigma_w)), float(np.max(model.sigma_w))
    im = None
    for dim in range(3):
        im = axs[dim].imshow(model.sigma_w[dim], cmap="viridis", origin="upper",
                             aspect="auto", vmin=vmin, vmax=vmax)
        axs[dim].set_title(rf"$\Sigma_w$ [{labels[dim]}]")
        axs[dim].set_xlabel("basis index j")
        if dim == 0:
            axs[dim].set_ylabel("basis index i")
    fig.tight_layout(rect=(0, 0, 0.9, 0.95))
    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    fig.colorbar(im, cax=cbar_ax, label="variance")
    path = os.path.join(out_dir, f"prodmp_bimanual_{model.arm}_covariance.png")
    fig.savefig(path, dpi=120)
    return path


def _plot_time_tube(plt, model: ArmModel, kind: str, out_dir: str) -> str:
    """Time-domain mean +/- 2-sigma tube for position ('pos') or velocity ('vel')."""
    if kind == "pos":
        mean, cov, unit, title = model.mu_t, model.sigma_t, "m", "position"
    else:
        mean, cov, unit, title = model.mu_dot_t, model.sigma_dot_t, "m/s", "velocity"
    fig, axs = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    fig.suptitle(f"ProDMP {title} - '{model.arm}' arm: mean and 2-sigma tube")
    labels = ["X", "Y", "Z"]
    # For the position plot, overlay the DBA barycenter and the raw demos.
    if kind == "pos":
        bary_t = np.linspace(0.0, model.tau_avg, model.barycenter.shape[0])
    for dim in range(3):
        std = np.sqrt(np.maximum(cov[:, dim, dim], 0.0))
        if kind == "pos":
            for j, y in enumerate(model.raw_trajectories):
                axs[dim].plot(np.linspace(0.0, model.tau_avg, len(y)), y[:, dim],
                              color="gray", alpha=0.35, lw=0.8,
                              label="demos (time-normalised)" if j == 0 else "")
            axs[dim].plot(bary_t, model.barycenter[:, dim], color="green", lw=1.5,
                          ls="--", label="DBA barycenter")
        axs[dim].plot(model.time, mean[:, dim], color="red", lw=2, label=r"$\mu_t$")
        axs[dim].fill_between(model.time, mean[:, dim] - 2 * std, mean[:, dim] + 2 * std,
                              color="blue", alpha=0.2, label=r"$\pm 2\sigma$")
        axs[dim].set_ylabel(f"{labels[dim]} [{unit}]")
        axs[dim].grid(True, alpha=0.3)
        if dim == 0:
            axs[dim].legend(loc="best", fontsize=8)
    axs[2].set_xlabel("time [s]")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = os.path.join(out_dir, f"prodmp_bimanual_{model.arm}_tube_{kind}.png")
    fig.savefig(path, dpi=120)
    return path


def _plot_spatial_3d(plt, model: ArmModel, out_dir: str) -> str:
    """3D spatial view: raw demos, DBA barycenter and the rolled-out mean trajectory."""
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers 3d projection)
    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_title(f"3D spatial geometry - '{model.arm}' arm")
    for j, y in enumerate(model.raw_trajectories):
        ax.plot(y[:, 0], y[:, 1], y[:, 2], color="gray", alpha=0.5,
                label="raw demos" if j == 0 else "")
    ax.plot(model.barycenter[:, 0], model.barycenter[:, 1], model.barycenter[:, 2],
            color="green", lw=2.5, ls="--", label="DBA barycenter")
    ax.plot(model.mu_t[:, 0], model.mu_t[:, 1], model.mu_t[:, 2],
            color="red", lw=2, label=r"rolled-out $\mu_t$")
    ax.scatter(*model.y0_nom, color="blue", s=80, label=r"start $y_0$")
    ax.scatter(*model.g_nom, color="purple", s=80, label=r"goal $g$")
    ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]"); ax.set_zlabel("Z [m]")
    ax.legend(loc="best", fontsize=8)
    path = os.path.join(out_dir, f"prodmp_bimanual_{model.arm}_spatial3d.png")
    fig.savefig(path, dpi=120)
    return path


def _plot_bimanual_3d(plt, models: Dict[str, ArmModel], out_dir: str) -> str:
    """Combined 3D view of BOTH arms (the bimanual coordinated-assembly picture)."""
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    colors = {"left": ("tab:green", "darkgreen"), "right": ("tab:orange", "saddlebrown")}
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_title("Bimanual coordinated assembly - both arms")
    for arm, model in models.items():
        c_demo, c_mean = colors.get(arm, ("gray", "black"))
        for j, y in enumerate(model.raw_trajectories):
            ax.plot(y[:, 0], y[:, 1], y[:, 2], color=c_demo, alpha=0.25, lw=0.8,
                    label=f"{arm} demos" if j == 0 else "")
        ax.plot(model.mu_t[:, 0], model.mu_t[:, 1], model.mu_t[:, 2],
                color=c_mean, lw=2.5, label=fr"{arm} $\mu_t$")
        ax.scatter(*model.g_nom, color=c_mean, s=90, marker="*")
    ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]"); ax.set_zlabel("Z [m]")
    ax.legend(loc="best", fontsize=8)
    path = os.path.join(out_dir, "prodmp_bimanual_combined_3d.png")
    fig.savefig(path, dpi=120)
    return path


def plot_models(models: Dict[str, ArmModel], out_dir: str, cfg: ProDMPConfig,
                show: bool = False) -> List[str]:
    """Render the full diagnostic-plot suite for both arms and save PNGs."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")  # headless rendering
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    saved: List[str] = []
    for arm in sorted(models):
        model = models[arm]
        saved.append(_plot_forcing_validation(plt, model, cfg, out_dir))
        saved.append(_plot_covariance_heatmaps(plt, model, out_dir))
        saved.append(_plot_time_tube(plt, model, "pos", out_dir))
        saved.append(_plot_time_tube(plt, model, "vel", out_dir))
        saved.append(_plot_spatial_3d(plt, model, out_dir))
    saved.append(_plot_bimanual_3d(plt, models, out_dir))

    if show:
        plt.show()
    else:
        plt.close("all")
    return saved


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the ProDMP package for the bimanual task.")
    parser.add_argument("--data-dir", default=os.path.join(_THIS_DIR, "..", "data"),
                        help="Directory that holds (or will hold) the demo CSVs and outputs.")
    parser.add_argument("--num-demos", type=int, default=6, help="Number of synthetic demos to generate (>=5).")
    parser.add_argument("--num-basis", type=int, default=15,
                        help="Number of RBF basis functions. More is not always better: with "
                             "alpha_s~4 the centers are close together, so too many basis "
                             "functions makes the ridge fit ill-conditioned (ringing / "
                             "checkerboard Sigma_w, worse reproduction). ~12-20 is a good range.")
    parser.add_argument("--alpha-s", type=float, default=4.0,
                        help="Phase decay rate. Lower improves shape fidelity (mu_t vs barycenter) "
                             "but needs more settle for the goal to converge (~4.0 is balanced).")
    parser.add_argument("--basis-width", type=float, default=1.0,
                        help="RBF overlap factor (kernel width scaling).")
    parser.add_argument("--settle", type=float, default=2.0,
                        help="Seconds integrated past tau so the attractor converges to the goal.")
    parser.add_argument("--mc-samples", type=int, default=200, help="Monte-Carlo samples for covariance.")
    parser.add_argument("--jobs", type=int, default=1,
                        help="Parallel workers for DBA/DTW (needs joblib; -1 = all cores).")
    parser.add_argument("--dtw-window", type=int, default=0,
                        help="Sakoe-Chiba band in samples for DTW (0 = unconstrained).")
    parser.add_argument("--regenerate", action="store_true", help="Force regeneration of synthetic demos.")
    parser.add_argument("--plot", action="store_true", help="Render and save diagnostic figures.")
    parser.add_argument("--show", action="store_true",
                        help="Display the figures interactively (implies --plot).")
    args = parser.parse_args(argv)

    data_dir = os.path.abspath(args.data_dir)
    demo_dir = os.path.join(data_dir, "bimanual_demos")
    out_dir = os.path.join(data_dir, "validation_output")
    cfg = ProDMPConfig(num_basis=args.num_basis, mc_samples=args.mc_samples,
                       n_jobs=args.jobs, dtw_window=args.dtw_window,
                       alpha_s=args.alpha_s, overlap=args.basis_width, settle=args.settle)

    print("=" * 78)
    print("ProDMP BIMANUAL VALIDATION PROTOCOL")
    print("=" * 78)

    # --- Step 1: LOAD (generate synthetic demos if needed) -----------------
    print("\n[1/3] Loading demonstration trajectories...")
    existing = sorted(glob.glob(os.path.join(demo_dir, "*.csv")))
    if args.regenerate or len(existing) < 5:
        reason = "regeneration requested" if args.regenerate else f"only {len(existing)} CSV(s) found"
        print(f"      Generating {args.num_demos} synthetic demos ({reason})...")
        demos, taus = generate_bimanual_dataset(num_demos=args.num_demos, dt=cfg.dt)
        written = write_demo_csvs(demos, demo_dir)
        print(f"      Wrote {len(written)} CSV files to {demo_dir}")

    demos, taus = load_demo_csvs(demo_dir)
    print(f"      Loaded {len(demos)} demonstrations from {demo_dir}")
    if len(demos) < 5:
        print(f"ERROR: validation requires at least 5 demonstrations, found {len(demos)}.")
        return 1
    for arm in ARMS:
        lengths = {d[arm].shape for d in demos}
        print(f"      Arm '{arm}': {len(demos)} trajectories, sample shapes {sorted(lengths)}")

    # --- Step 2: TRAIN (per arm) -------------------------------------------
    print("\n[2/3] Training ProDMP offline (independently per arm)...")
    models: Dict[str, ArmModel] = {}
    for arm in ARMS:
        print(f"      --- Training arm '{arm}' ---")
        models[arm] = train_arm(arm, demos, taus, cfg)

    # --- Step 3: EVALUATE ---------------------------------------------------
    print("\n[3/3] Evaluating Cartesian mean trajectory and time-varying covariance...")
    all_failures: List[str] = []
    for arm in ARMS:
        models[arm] = evaluate_cartesian_statistics(models[arm], cfg)
        all_failures.extend(validate_model(models[arm], cfg))

    print("\n" + "-" * 78)
    print("VALIDATION SUMMARY")
    print("-" * 78)
    for arm in ARMS:
        summarise_model(models[arm])

    # Persist trained models.
    print("\nSaving validated models:")
    for arm in ARMS:
        print(f"      {save_model(models[arm], out_dir)}")

    # Optional plots.
    if args.plot or args.show:
        print("\nRendering diagnostic figures:")
        for path in plot_models(models, out_dir, cfg, show=args.show):
            print(f"      {path}")

    # Verdict.
    print("\n" + "=" * 78)
    if all_failures:
        print("RESULT: FAILED")
        for failure in all_failures:
            print(f"  - {failure}")
        print("=" * 78)
        return 1
    print("RESULT: PASSED - the ProDMP package correctly outputs mu_t and Sigma_t")
    print("        (position and velocity) in Cartesian space for both end-effectors.")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
