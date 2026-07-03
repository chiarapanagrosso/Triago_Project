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
    from prodmp_core import (  # type: ignore
        ProDMP as _CoreProDMP,
        ProDMPConfig as _CoreConfig,
        required_settle_time as _required_settle_time,
    )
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

    # Defaults below were selected by tune_prodmp_params.py (cross-validated grid
    # search over TRAIN datasets, confirmed to generalise on independent HOLDOUT
    # datasets: ~11% better mean reproduction/ringing/conditioning score than the
    # prior hand-picked defaults, on BOTH the left and right arm independently).
    # Re-run tune_prodmp_params.py if the demonstrated task/duration changes a lot.
    alpha_z: float = 30.0          # transformation-system stiffness
    alpha_s: float = 1.5           # phase decay rate. s(tau)=exp(-1.5)~0.22; good for 10Hz/30s data.
    num_basis: int = 200           # RBF count. 200 needed for 10Hz / 30s teleoperation data.
    overlap: float = 1.0           # basis_width
    dt: float = 0.1                # control timestep [s]; must match the data recording rate
    settle: float = -1.0           # extra seconds integrated past tau so the goal converges.
                                    # -1 (default) = auto-compute from alpha_s/tau/s_floor via
                                    # prodmp_core.required_settle_time(), which GUARANTEES the
                                    # canonical phase (and therefore the forcing-driven
                                    # covariance) has decayed below s_floor by the end of the
                                    # rollout. A fixed hand-picked settle does NOT generalise
                                    # across datasets with different tau/alpha_s.
    s_floor: float = 1e-4          # target canonical-phase floor for the auto-settle formula
    solver: str = "lwr"            # regression solver ('lwr' = paper-exact, per-kernel, no ill-conditioning)
    cov_shrinkage: float = 0.1     # Ledoit-Wolf shrinkage of Sigma_w (rho in [0,1]); regularises
                                    # the rank-deficient (M<<K) sample covariance and damps the
                                    # goal-side kernel variance that balloons the late-phase tube.
    cov_floor: float = 1e-8        # absolute diagonal loading of Sigma_w (numerical PD)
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
    tau_avg: float                  # padded duration used for rollout (includes deceleration zone)
    tau_demo: float = 0.0           # actual (unpadded) demo duration for display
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


def generate_fixed_endpoints_dataset(
    num_demos: int = 10,
    dt: float = 0.01,
    seed: int = 123,
    left_start: np.ndarray = None,
    left_goal: np.ndarray = None,
    right_start: np.ndarray = None,
    right_goal: np.ndarray = None,
    shape_std: float = 0.03,
) -> Tuple[List[Dict[str, np.ndarray]], List[float]]:
    """Generate demonstrations that ALL share the exact same start and goal pose.

    This isolates shape (mid-trajectory) variability from endpoint variability, so
    it is the right dataset to validate the desired characteristic: the position
    covariance tube MUST shrink to (numerically) zero at both the start and the
    goal, since every demo starts/ends at the identical point, while the tube can
    still be wide in the middle of the reach where the demonstrated paths differ.

    Returns
    -------
    demos : list of dict with keys 'time', 'left', 'right' (same format as
        generate_bimanual_dataset).
    taus : list of float per-demonstration duration.
    """
    rng = np.random.default_rng(seed)
    left_start = np.array([0.45, 0.25, 0.95]) if left_start is None else np.asarray(left_start)
    left_goal = np.array([0.55, 0.10, 0.90]) if left_goal is None else np.asarray(left_goal)
    right_start = np.array([0.45, -0.30, 1.05]) if right_start is None else np.asarray(right_start)
    right_goal = np.array([0.56, 0.09, 0.91]) if right_goal is None else np.asarray(right_goal)

    def curved_reach(start: np.ndarray, goal: np.ndarray, phase: np.ndarray) -> np.ndarray:
        """Smooth min-jerk-like reach from start to goal with a random, bounded,
        zero-at-both-ends lateral bump (so the path varies mid-flight but every
        single demo still starts and ends EXACTLY at start/goal)."""
        direction = goal - start
        n = direction / (np.linalg.norm(direction) + 1e-9)
        ref = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(n, ref)) > 0.95:
            ref = np.array([0.0, 1.0, 0.0])
        o1 = np.cross(n, ref); o1 /= np.linalg.norm(o1)
        o2 = np.cross(n, o1)

        smooth = 10 * phase ** 3 - 15 * phase ** 4 + 6 * phase ** 5  # min-jerk profile
        base = start[None, :] + smooth[:, None] * direction[None, :]

        mode1 = np.sin(np.pi * phase)        # vanishes at phase=0 and 1
        mode2 = np.sin(2.0 * np.pi * phase)  # vanishes at phase=0 and 1
        lat1 = rng.normal(0.0, shape_std) * mode1 + rng.normal(0.0, shape_std / 2) * mode2
        lat2 = rng.normal(0.0, shape_std) * mode1 + rng.normal(0.0, shape_std / 2) * mode2
        path = base + lat1[:, None] * o1[None, :] + lat2[:, None] * o2[None, :]
        # No endpoint jitter: force the exact start/goal on every demo (this is
        # the key difference from generate_bimanual_dataset).
        path[0] = start
        path[-1] = goal
        return path

    demos: List[Dict[str, np.ndarray]] = []
    taus: List[float] = []
    for _ in range(num_demos):
        tau_k = float(max(3.0, rng.normal(5.0, 0.5)))
        taus.append(tau_k)
        n_steps = int(tau_k / dt)
        t = np.linspace(0.0, tau_k, n_steps)
        phase = t / tau_k

        left = curved_reach(left_start, left_goal, phase)
        right = curved_reach(right_start, right_goal, phase)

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
    """Load all demonstration CSV files from a directory.

    Supports two formats:
      - Bimanual (validator-generated): columns time, left_x, left_y, left_z, right_x, right_y, right_z
      - Single-arm (data_recorder_node): columns time, pos_x, pos_y, pos_z, ...
        Files named demo_<arm>_*.csv are assigned to that arm; the other arm gets
        a zero-motion placeholder at the first sample's position.
    """
    paths = sorted(glob.glob(os.path.join(demo_dir, "*.csv")))
    demos: List[Dict[str, np.ndarray]] = []
    taus: List[float] = []
    for path in paths:
        rows = np.genfromtxt(path, delimiter=",", names=True)
        if rows.size == 0:
            continue
        t = np.atleast_1d(rows["time"]).astype(float)
        # Detect format from column names.
        col_names = rows.dtype.names
        if "left_x" in col_names and "right_x" in col_names:
            # Bimanual format (validator-generated synthetic data).
            left = np.column_stack([rows["left_x"], rows["left_y"], rows["left_z"]]).astype(float)
            right = np.column_stack([rows["right_x"], rows["right_y"], rows["right_z"]]).astype(float)
        elif "pos_x" in col_names:
            # Single-arm format (data_recorder_node output).
            pos = np.column_stack([rows["pos_x"], rows["pos_y"], rows["pos_z"]]).astype(float)
            basename = os.path.basename(path).lower()
            if "right" in basename:
                right = pos
                left = np.tile(pos[0], (len(t), 1))   # static placeholder
            else:
                left = pos
                right = np.tile(pos[0], (len(t), 1))  # static placeholder
        else:
            continue  # skip unrecognized formats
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
        alpha_z=cfg.alpha_z, alpha_s=cfg.alpha_s, dt=cfg.dt, solver=cfg.solver,
        cov_shrinkage=cfg.cov_shrinkage, cov_floor=cfg.cov_floor,
    )

    cleaned = extractor.preprocess_dataset(dataset)
    barycenter, tau_avg = extractor.run_dba(
        cleaned, taus, max_iter=20, epsilon=1e-5,
        dtw_window=(cfg.dtw_window or None), n_jobs=cfg.n_jobs,
    )
    mu_w, s_phase, _, _, tau_padded = extractor.extract_mean_weight_dba(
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
        tau_avg=float(tau_padded),
        tau_demo=float(tau_avg),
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
    settling = cfg.settle if cfg.settle >= 0.0 else _required_settle_time(
        cfg.alpha_s, model.tau_avg, cfg.s_floor
    )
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

    # NOTE on the shape of Sigma_t/Sigma_dot_t after t = tau:
    # At t = tau the phase is s(tau) = exp(-alpha_s) (~0.018 for alpha_s=4), NOT
    # exactly 0, so a small amount of forcing uncertainty is still injected right
    # after the nominal duration. This produces a genuine, physically correct
    # transient: the variance can bump up slightly past tau before decaying. It
    # THEN decays smoothly toward 0, because the transformation system
    # tau^2*ydd = K(g-y) - D*tau*yd + f(s) is a single deterministic point
    # attractor at g_nom: every Monte-Carlo sample (regardless of its sampled
    # weights) is pulled to the SAME goal, so once the forcing has fully died
    # out there is nothing left to sustain any spread between samples.
    #
    # An earlier version of this function artificially froze Sigma_t/Sigma_dot_t
    # at their t=tau snapshot to hide this transient. That was incorrect: it
    # locked in a mid-transient value rather than the model's true behaviour, and
    # it is not what the current dual-path ProDMP (DBA -> per-demo forcing terms
    # -> RBF weight regression -> Sigma_w) actually predicts. We now report the
    # true propagated covariance, including the bump and the decay to ~0.
    #
    # IMPORTANT CAVEAT this correctly exposes: because the model converges to a
    # single fixed goal, this decay-to-zero does NOT represent genuine
    # hold-pose/placement variability (e.g. each demo settling at a slightly
    # different pose). That variability is a separate, real phenomenon that this
    # forcing-term-only covariance model does not capture - see the discussion of
    # endpoint/placement covariance if you need the tube to reflect real hold
    # tolerance rather than shape-consistency confidence.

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

    # --- Structural characteristics required by the application -------------
    # 1) The position covariance MUST shrink to ~0 at the starting point: every
    #    Monte-Carlo rollout is initialised at the SAME y0_nom regardless of its
    #    sampled weights (see prodmp_core.ProDMP.rollout), so this should hold by
    #    construction; a failure here would indicate a real integration bug.
    start_std = float(np.sqrt(max(np.trace(model.sigma_t[0]), 0.0)))
    check(start_std < 1e-6, f"position std at the start is {start_std*1000:.3f} mm (expected ~0)")

    # 2) The position covariance MUST shrink to ~0 at the goal, once the phase has
    #    actually decayed (the whole point of the phase-multiplied basis, Eq. 8).
    #    This requires the settle window to be long enough - which is exactly what
    #    prodmp_core.required_settle_time()/cfg.s_floor guarantee when cfg.settle<0.
    end_std = float(np.sqrt(max(np.trace(model.sigma_t[-1]), 0.0)))
    check(end_std < 5e-4,
          f"position std at the end of the settle window is {end_std*1000:.3f} mm "
          f"(expected < 0.5 mm; increase settle / lower s_floor if this fails)")

    # 3) The forcing term must vanish exactly at s=0 (phase multiplier, Eq. 8),
    #    independent of the fitted weights - this is a property of the basis
    #    itself and should never fail unless the basis definition regresses.
    core = _make_core(cfg)
    f_at_zero = core.basis(np.array([0.0]))[0] @ model.mu_w.T
    check(np.allclose(f_at_zero, 0.0, atol=1e-9),
          f"forcing term at s=0 is {f_at_zero} (expected exactly [0,0,0])")

    return failures


# --------------------------------------------------------------------------- #
# Reporting + IO
# --------------------------------------------------------------------------- #
def summarise_model(model: ArmModel) -> None:
    """Print a concise numeric summary for one arm."""
    mean_pos_std = np.sqrt(np.maximum(np.trace(model.sigma_t, axis1=1, axis2=2), 0.0))
    mean_vel_std = np.sqrt(np.maximum(np.trace(model.sigma_dot_t, axis1=1, axis2=2), 0.0))
    print(f"  Arm '{model.arm}':")
    print(f"    tau_avg                 : {model.tau_avg:.3f} s (padded: includes deceleration)")
    print(f"    tau_demo                : {model.tau_demo:.3f} s (actual demo duration)")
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
        bary_t = np.linspace(0.0, model.tau_demo, model.barycenter.shape[0])
    for dim in range(3):
        std = np.sqrt(np.maximum(cov[:, dim, dim], 0.0))
        if kind == "pos":
            for j, y in enumerate(model.raw_trajectories):
                axs[dim].plot(np.linspace(0.0, model.tau_demo, len(y)), y[:, dim],
                              color="gray", alpha=0.35, lw=0.8,
                              label="demos (time-normalised)" if j == 0 else "")
            axs[dim].plot(bary_t, model.barycenter[:, dim], color="green", lw=1.5,
                          ls="--", label="DBA barycenter")
        elif kind == "vel":
            # Plot velocity of each demo (finite differences, time-normalised)
            for j, y in enumerate(model.raw_trajectories):
                t_demo = np.linspace(0.0, model.tau_demo, len(y))
                dt_demo = t_demo[1] - t_demo[0] if len(t_demo) > 1 else 0.1
                vel_demo = np.gradient(y[:, dim], dt_demo)
                axs[dim].plot(t_demo, vel_demo, color="gray", alpha=0.35, lw=0.8,
                              label="demos (time-normalised)" if (j == 0 and dim == 0) else "")
        # Crop DMP rollout to [0, tau_demo] for display (the settle/pad zone beyond
        # tau_demo is just flat at the goal and clutters the plot)
        tau_display = model.tau_demo if model.tau_demo > 0 else model.tau_avg
        idx_crop = np.searchsorted(model.time, tau_display, side='right')
        t_display = model.time[:idx_crop]
        mean_display = mean[:idx_crop, dim]
        std_display = std[:idx_crop]
        axs[dim].plot(t_display, mean_display, color="red", lw=2, label=r"$\mu_t$")
        axs[dim].fill_between(t_display, mean_display - 2 * std_display,
                              mean_display + 2 * std_display,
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


def _plot_spatial_invariance(plt, model: ArmModel, cfg: ProDMPConfig, out_dir: str) -> str:
    """Spatial invariance: rollout to a rotated+scaled goal preserves shape.

    Validates that the rotation-based spatial scaling (Cai & Liu) correctly
    generalises: the rolled-out trajectory to a new goal has the SAME geometric
    shape as the nominal rollout, just transformed by gamma*R.
    """
    from prodmp_core import ProDMP as _Core, ProDMPConfig as _Cfg

    core = _Core(_Cfg(alpha_z=cfg.alpha_z, alpha_s=cfg.alpha_s,
                      num_basis=cfg.num_basis, basis_width=cfg.overlap, dt=cfg.dt))
    tau = model.tau_avg
    n_steps = int(tau / cfg.dt) + 1

    # Nominal rollout
    _, pos_nom, _ = core.rollout(model.mu_w, tau, model.y0_nom, model.g_nom,
                                  y0_d=model.y0_nom, g_d=model.g_nom, n_steps=n_steps)

    # New goal: rotate 45° about Z and scale by 0.7
    theta = np.pi / 4
    Rz = np.array([[np.cos(theta), -np.sin(theta), 0],
                   [np.sin(theta),  np.cos(theta), 0],
                   [0, 0, 1]])
    scale = 0.7
    disp_nom = model.g_nom - model.y0_nom
    disp_new = scale * (Rz @ disp_nom)
    g_new = model.y0_nom + disp_new

    # Generalised rollout to new goal
    _, pos_gen, _ = core.rollout(model.mu_w, tau, model.y0_nom, g_new,
                                  y0_d=model.y0_nom, g_d=model.g_nom, n_steps=n_steps)

    # Expected: the nominal trajectory transformed by gamma*R
    gamma, R = core.spatial_scaling(model.y0_nom, g_new, model.y0_nom, model.g_nom)
    pos_expected = model.y0_nom + (gamma * R @ (pos_nom - model.y0_nom).T).T

    fig = plt.figure(figsize=(10, 8))
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(pos_nom[:, 0], pos_nom[:, 1], pos_nom[:, 2], 'b-', lw=2, label='nominal (original goal)')
    ax.plot(pos_gen[:, 0], pos_gen[:, 1], pos_gen[:, 2], 'r-', lw=2, label='generalised (new goal)')
    ax.plot(pos_expected[:, 0], pos_expected[:, 1], pos_expected[:, 2], 'g--', lw=2,
            label=r'expected ($\gamma R$ transform)')
    ax.scatter(*model.y0_nom, c='blue', s=80, marker='o', label='start')
    ax.scatter(*model.g_nom, c='blue', s=80, marker='^', label='goal (nominal)')
    ax.scatter(*g_new, c='red', s=80, marker='^', label='goal (new)')
    ax.set_xlabel('X [m]'); ax.set_ylabel('Y [m]'); ax.set_zlabel('Z [m]')
    ax.set_title(f"Spatial invariance - '{model.arm}' arm\n"
                 rf"(goal rotated {np.degrees(theta):.0f}° about Z, scaled $\gamma$={scale})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(out_dir, f"prodmp_bimanual_{model.arm}_spatial_invariance.png")
    fig.savefig(path, dpi=120)

    # Print numeric check
    err = np.mean(np.linalg.norm(pos_gen - pos_expected, axis=1)) * 1000
    print(f"      [{model.arm}] Spatial invariance error (gen vs gamma*R*nom): {err:.2f} mm")
    return path


def _plot_temporal_invariance(plt, model: ArmModel, cfg: ProDMPConfig, out_dir: str) -> str:
    """Temporal invariance: faster/slower execution preserves the geometric path.

    The DMP's canonical system decouples time from the shape: changing tau only
    changes execution speed, not the path in Cartesian space.
    """
    from prodmp_core import ProDMP as _Core, ProDMPConfig as _Cfg

    core = _Core(_Cfg(alpha_z=cfg.alpha_z, alpha_s=cfg.alpha_s,
                      num_basis=cfg.num_basis, basis_width=cfg.overlap, dt=cfg.dt))
    tau_nom = model.tau_avg

    fig, axs = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    fig.suptitle(f"Temporal invariance - '{model.arm}' arm\n"
                 r"(same shape at $\tau$, $0.5\tau$, $2\tau$)", fontsize=13)
    labels = ['X [m]', 'Y [m]', 'Z [m]']

    for tau_scale, color, label in [(1.0, 'black', r'$\tau$ (nominal)'),
                                     (0.5, 'blue', r'$0.5\tau$ (fast)'),
                                     (2.0, 'green', r'$2\tau$ (slow)')]:
        tau_k = tau_nom * tau_scale
        n_steps = int(tau_k / cfg.dt) + 1
        _, pos_k, _ = core.rollout(model.mu_w, tau_k, model.y0_nom, model.g_nom,
                                    y0_d=model.y0_nom, g_d=model.g_nom, n_steps=n_steps)
        # Plot in NORMALISED time [0, 1] to show shape invariance
        t_norm = np.linspace(0, 1, len(pos_k))
        for dim in range(3):
            axs[dim].plot(t_norm, pos_k[:, dim], color=color, lw=2, label=label if dim == 0 else "")

    for dim in range(3):
        axs[dim].set_ylabel(labels[dim])
        axs[dim].grid(True, alpha=0.3)
    axs[0].legend(fontsize=10, loc='best')
    axs[2].set_xlabel("normalised time [0 = start, 1 = end]")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = os.path.join(out_dir, f"prodmp_bimanual_{model.arm}_temporal_invariance.png")
    fig.savefig(path, dpi=120)

    # Numeric check: shape error between nominal and fast/slow (in normalised time)
    n_compare = 200
    _, pos_nom, _ = core.rollout(model.mu_w, tau_nom, model.y0_nom, model.g_nom,
                                  y0_d=model.y0_nom, g_d=model.g_nom,
                                  n_steps=int(tau_nom / cfg.dt) + 1)
    def resample(p): 
        return np.column_stack([np.interp(np.linspace(0, 1, n_compare),
                                          np.linspace(0, 1, len(p)), p[:, d]) for d in range(3)])
    pos_nom_r = resample(pos_nom)
    for tau_scale, name in [(0.5, 'fast'), (2.0, 'slow')]:
        tau_k = tau_nom * tau_scale
        _, pos_k, _ = core.rollout(model.mu_w, tau_k, model.y0_nom, model.g_nom,
                                    y0_d=model.y0_nom, g_d=model.g_nom,
                                    n_steps=int(tau_k / cfg.dt) + 1)
        pos_k_r = resample(pos_k)
        err = np.mean(np.linalg.norm(pos_nom_r - pos_k_r, axis=1)) * 1000
        print(f"      [{model.arm}] Temporal invariance ({name} vs nominal): {err:.2f} mm")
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
        saved.append(_plot_spatial_invariance(plt, model, cfg, out_dir))
        saved.append(_plot_temporal_invariance(plt, model, cfg, out_dir))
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
    parser.add_argument("--num-basis", type=int, default=200,
                        help="Number of RBF basis functions. Cross-validated optimal for "
                             "smooth reaching. Re-tune on real data.")
    parser.add_argument("--alpha-z", type=float, default=30.0,
                        help="Transformation-system stiffness. See tune_prodmp_params.py for "
                             "cross-validated tuning of this alongside alpha-s/num-basis/basis-width.")
    parser.add_argument("--alpha-s", type=float, default=1.5,
                        help="Phase decay rate. Lower improves shape fidelity (mu_t vs barycenter) "
                             "but needs more settle for the goal to converge; --settle -1 (default) "
                             "auto-computes the needed settle time so this trade-off is handled "
                             "automatically. See tune_prodmp_params.py for cross-validated tuning.")
    parser.add_argument("--basis-width", type=float, default=1.0,
                        help="RBF overlap factor (kernel width scaling).")
    parser.add_argument("--settle", type=float, default=-1.0,
                        help="Seconds integrated past tau so the attractor converges to the goal. "
                             "-1 (default) auto-computes the minimum settle needed for the "
                             "canonical phase to decay below --s-floor (recommended: this "
                             "guarantees the goal-side covariance pinch regardless of alpha_s/tau).")
    parser.add_argument("--s-floor", type=float, default=1e-4,
                        help="Target canonical-phase floor used by the auto-settle computation.")
    parser.add_argument("--fixed-endpoints", action="store_true",
                        help="Generate synthetic demos that ALL share the exact same start/goal "
                             "pose (isolates shape variability from endpoint variability; use "
                             "this to validate that the covariance tube pinches at start/goal).")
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
                       alpha_z=args.alpha_z, alpha_s=args.alpha_s,
                       overlap=args.basis_width, settle=args.settle,
                       s_floor=args.s_floor)

    print("=" * 78)
    print("ProDMP BIMANUAL VALIDATION PROTOCOL")
    print("=" * 78)

    # --- Step 1: LOAD (generate synthetic demos if needed) -----------------
    print("\n[1/3] Loading demonstration trajectories...")
    existing = sorted(glob.glob(os.path.join(demo_dir, "*.csv")))
    if args.regenerate:
        if args.fixed_endpoints:
            print(f"      Generating {args.num_demos} FIXED-ENDPOINT synthetic demos (regeneration requested)...")
            demos, taus = generate_fixed_endpoints_dataset(num_demos=args.num_demos, dt=cfg.dt)
        else:
            print(f"      Generating {args.num_demos} synthetic demos (regeneration requested)...")
            demos, taus = generate_bimanual_dataset(num_demos=args.num_demos, dt=cfg.dt)
        written = write_demo_csvs(demos, demo_dir)
        print(f"      Wrote {len(written)} CSV files to {demo_dir}")
    elif len(existing) == 0:
        print(f"      No CSVs found in {demo_dir}; generating {args.num_demos} synthetic demos...")
        demos, taus = generate_bimanual_dataset(num_demos=args.num_demos, dt=cfg.dt)
        written = write_demo_csvs(demos, demo_dir)
        print(f"      Wrote {len(written)} CSV files to {demo_dir}")

    demos, taus = load_demo_csvs(demo_dir)
    print(f"      Loaded {len(demos)} demonstrations from {demo_dir}")
    if len(demos) < 3:
        print(f"ERROR: validation requires at least 3 demonstrations, found {len(demos)}.")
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
