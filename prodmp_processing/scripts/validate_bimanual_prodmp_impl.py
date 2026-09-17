#!/usr/bin/env python3
"""
validate_bimanual_prodmp.py

Standalone validation/plotting script for the ProDMP extraction pipeline.

Defaults are loaded from ``prodmp_processing/config/prodmp_params.yaml`` and
command-line arguments override YAML values only when explicitly provided.

Input/output handling is explicit:
  --demo-dir       exact directory containing real demonstration CSVs
  --out-dir        exact directory where validation outputs/plots are written
  --no-synthetic   fail if no demos are found instead of generating mock data

If --demo-dir/--out-dir are omitted, the legacy layout is used:
  <data-dir>/bimanual_demos
  <data-dir>/validation_output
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
import yaml

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PKG_ROOT = os.path.normpath(os.path.join(_THIS_DIR, ".."))
_PKG_MODULE_DIR = os.path.join(_PKG_ROOT, "prodmp_processing")
_DEFAULT_YAML = os.path.join(_PKG_ROOT, "config", "prodmp_params.yaml")
if _PKG_MODULE_DIR not in sys.path:
    sys.path.insert(0, _PKG_MODULE_DIR)

try:
    from prodmp_extractor import (  # type: ignore
        ProDMPExtractor, trim_leading_dwell,
        ensure_quaternion_continuity, quaternions_to_relative_rotvec,
        _quat_conjugate, _quat_multiply, _quat_to_rotvec,
    )
    from prodmp_core import ProDMP as CoreProDMP, ProDMPConfig as CoreConfig, required_settle_time  # type: ignore
except Exception as exc:  # pragma: no cover
    raise ImportError(f"Could not import ProDMP modules from {_PKG_MODULE_DIR}: {exc}") from exc

# NOTE: this validation script previously propagated Sigma_w to Cartesian
# position/velocity covariance via Monte Carlo sampling (draw many w_i ~
# N(mu_w, Sigma_w), roll each out through the nonlinear ODE integrator, then
# take the empirical covariance of the resulting trajectories). That is
# unnecessary: for FIXED tau/y0/g, position(t) and velocity(t) are each an
# affine function of the weight vector w (see prodmp_core.ProDMP.position_basis
# docstring), so a Gaussian pushed through an affine map has an EXACT
# closed-form covariance. ProDMP.trajectory_distribution/velocity_distribution
# compute that closed form directly; no sampling, no seed, no approximation
# error, and no per-run variance in the reported numbers. All Monte Carlo
# sampling code (sample_weights/propagate_covariance and --mc-samples) has
# been removed; see ProDMP.trajectory_distribution and
# ProDMP.velocity_distribution in prodmp_core.py for the replacement.

ARMS: Tuple[str, str] = ("left", "right")
CSV_HEADER: List[str] = ["time", "left_x", "left_y", "left_z", "right_x", "right_y", "right_z"]


@dataclass
class ValidationConfig:
    alpha_z: float = 30.0
    alpha_s: float = 1.5
    num_basis: int = 500
    overlap: float = 1.0
    dt: float = 0.1
    cov_shrinkage: float = 0.1
    cov_floor: float = 1e-8
    # The position-space least-squares tie-breaker -- the ONLY weight-fitting
    # regularisation. Read from the YAML like every other parameter: this field
    # must exist here, or the validator silently uses ProDMPExtractor's built-in
    # default and ignores what is configured, letting you validate one setting
    # and deploy another. Replaces lwr_reg, removed with the inverse-dynamics
    # fitting route.
    ridge_reg: float = 1e-2
    covariance_center: str = "dba"
    settle: float = -1.0
    s_floor: float = 2e-2   # canonical value; see prodmp_core.required_settle_time
    n_jobs: int = 1
    dtw_window: int = 0
    trim_dwell: bool = True
    dwell_speed_threshold: float = 0.005
    dwell_min_hold: float = 0.15
    # Which arms to validate. "both" iterates ("left", "right").
    arms: Tuple[str, ...] = ARMS
    # When set, load this .npz instead of retraining from demonstrations.
    model_path: str | None = None
    core_plots_only: bool = False
    data_dir: str = os.path.join(_PKG_ROOT, "data")
    demo_dir: str | None = None
    out_dir: str | None = None


@dataclass
class ArmModel:
    arm: str
    mu_w: np.ndarray
    sigma_w: np.ndarray
    sigma_w_sample_centered: np.ndarray
    sigma_w_dba_centered: np.ndarray
    demo_weight_mean: np.ndarray
    barycenter: np.ndarray
    tau_avg: float
    tau_demo: float
    y0_nom: np.ndarray
    g_nom: np.ndarray
    raw_weights: np.ndarray
    s_phase: np.ndarray
    raw_trajectories: List[np.ndarray]
    aligned_trajectories: np.ndarray = field(default=None)
    s_phase_aligned: np.ndarray = field(default=None)
    sample_mean_mu_w_relative_bias: float = 0.0
    sample_centered_mean_trace: float = 0.0
    dba_centered_mean_trace: float = 0.0
    time: np.ndarray = field(default=None)
    mu_t: np.ndarray = field(default=None)
    mu_dot_t: np.ndarray = field(default=None)
    sigma_t: np.ndarray = field(default=None)
    sigma_dot_t: np.ndarray = field(default=None)
    sigma_t_sample: np.ndarray = field(default=None)
    sigma_dot_t_sample: np.ndarray = field(default=None)
    sigma_t_dba: np.ndarray = field(default=None)
    sigma_dot_t_dba: np.ndarray = field(default=None)
    # Orientation DMP fields (rotation-vector representation)
    mu_w_ori: np.ndarray = field(default=None)
    sigma_w_ori: np.ndarray = field(default=None)
    barycenter_ori: np.ndarray = field(default=None)
    q0_nom: np.ndarray = field(default=None)
    g_ori_nom: np.ndarray = field(default=None)
    mu_t_ori: np.ndarray = field(default=None)
    sigma_t_ori: np.ndarray = field(default=None)
    y0_ori_nom: np.ndarray = field(default=None)
    aligned_trajectories_ori: np.ndarray = field(default=None)
    s_phase_aligned_ori: np.ndarray = field(default=None)
    raw_weights_ori: np.ndarray = field(default=None)


def _yaml_params(path: str) -> dict:
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        data = yaml.safe_load(f) or {}
    params = {}
    params.update(data.get("shared_prodmp_params", {}) or {})
    params.update((data.get("prodmp_offline_extractor", {}) or {}).get("ros__parameters", {}) or {})
    params.update((data.get("prodmp_reference_generator", {}) or {}).get("ros__parameters", {}) or {})
    return params


def _as_float(params: dict, key: str, default: float) -> float:
    return float(params.get(key, default))


def _as_int(params: dict, key: str, default: int) -> int:
    return int(params.get(key, default))


def config_from_yaml_and_args(args: argparse.Namespace) -> ValidationConfig:
    params = _yaml_params(args.config)
    cfg = ValidationConfig(
        alpha_z=_as_float(params, "alpha_z", ValidationConfig.alpha_z),
        alpha_s=_as_float(params, "alpha_s", ValidationConfig.alpha_s),
        num_basis=_as_int(params, "num_basis", ValidationConfig.num_basis),
        overlap=_as_float(params, "basis_width", ValidationConfig.overlap),
        dt=_as_float(params, "dt", ValidationConfig.dt),
        cov_shrinkage=_as_float(params, "cov_shrinkage", ValidationConfig.cov_shrinkage),
        cov_floor=_as_float(params, "cov_floor", ValidationConfig.cov_floor),
        ridge_reg=_as_float(params, "ridge_reg", ValidationConfig.ridge_reg),
        covariance_center=str(params.get("covariance_center", ValidationConfig.covariance_center)),
        settle=_as_float(params, "settle_time", ValidationConfig.settle),
        s_floor=_as_float(params, "s_floor", ValidationConfig.s_floor),
        n_jobs=_as_int(params, "n_jobs", ValidationConfig.n_jobs),
        dtw_window=_as_int(params, "dtw_window", ValidationConfig.dtw_window),
        trim_dwell=bool(params.get("trim_dwell", ValidationConfig.trim_dwell)),
        dwell_speed_threshold=_as_float(params, "dwell_speed_threshold", ValidationConfig.dwell_speed_threshold),
        dwell_min_hold=_as_float(params, "dwell_min_hold", ValidationConfig.dwell_min_hold),
        data_dir=str(params.get("data_dir", ValidationConfig.data_dir)),
    )

    for attr, value in {
        "alpha_z": args.alpha_z,
        "alpha_s": args.alpha_s,
        "num_basis": args.num_basis,
        "overlap": args.basis_width,
        "dt": args.dt,
        "cov_shrinkage": args.cov_shrinkage,
        "cov_floor": args.cov_floor,
        "ridge_reg": args.ridge_reg,
        "covariance_center": args.covariance_center,
        "settle": args.settle,
        "s_floor": args.s_floor,
        "n_jobs": args.jobs,
        "dtw_window": args.dtw_window,
        "trim_dwell": (False if args.no_trim_dwell else (True if args.trim_dwell else None)),
        "dwell_speed_threshold": args.dwell_speed_threshold,
        "dwell_min_hold": args.dwell_min_hold,
        "data_dir": args.data_dir,
        "demo_dir": args.demo_dir,
        "out_dir": args.out_dir,
    }.items():
        if value is not None:
            setattr(cfg, attr, value)

    if cfg.covariance_center not in ("sample", "dba", "both"):
        raise ValueError("covariance_center must be one of: sample, dba, both")
    return cfg


# --------------------------------------------------------------------------- #
# Demonstration IO / generation
# --------------------------------------------------------------------------- #
def generate_bimanual_dataset(num_demos: int = 6, dt: float = 0.1, seed: int = 42):
    rng = np.random.default_rng(seed)
    left_start = np.array([0.45, 0.25, 0.95])
    left_goal = np.array([0.55, 0.10, 0.90])
    right_start = np.array([0.45, -0.30, 1.05])
    right_goal = np.array([0.56, 0.09, 0.91])
    demos, taus = [], []
    for _ in range(num_demos):
        tau = float(max(3.5, rng.normal(5.0, 0.6)))
        taus.append(tau)
        n_steps = max(10, int(tau / dt))
        t = np.linspace(0.0, tau, n_steps)
        phase = t / tau

        left_goal_i = left_goal + rng.normal(0.0, 0.004, 3)
        approach = np.clip(phase / 0.3, 0.0, 1.0)
        smooth = 0.5 * (1.0 - np.cos(np.pi * approach))
        left = left_start + smooth[:, None] * (left_goal_i - left_start)
        left += rng.normal(0.0, 0.0015, left.shape)

        right_goal_i = right_goal + rng.normal(0.0, 0.006, 3)
        direction = right_goal_i - right_start
        n = direction / (np.linalg.norm(direction) + 1e-9)
        ref = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(n, ref)) > 0.95:
            ref = np.array([0.0, 1.0, 0.0])
        o1 = np.cross(n, ref); o1 /= np.linalg.norm(o1)
        o2 = np.cross(n, o1)
        base = right_start + phase[:, None] * direction
        mode1 = np.sin(np.pi * phase)
        mode2 = np.sin(2.0 * np.pi * phase)
        lat1 = rng.normal(0.0, 0.03) * mode1 + rng.normal(0.0, 0.015) * mode2
        lat2 = rng.normal(0.0, 0.03) * mode1 + rng.normal(0.0, 0.015) * mode2
        right = base + lat1[:, None] * o1 + lat2[:, None] * o2
        right += rng.normal(0.0, 0.0015, right.shape)
        demos.append({"time": t, "left": left, "right": right})
    return demos, taus


def write_demo_csvs(demos: List[Dict[str, np.ndarray]], demo_dir: str) -> List[str]:
    os.makedirs(demo_dir, exist_ok=True)
    paths = []
    for i, demo in enumerate(demos):
        path = os.path.join(demo_dir, f"demo_bimanual_{i:02d}.csv")
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_HEADER)
            for k, t in enumerate(demo["time"]):
                writer.writerow([t, *demo["left"][k], *demo["right"][k]])
        paths.append(path)
    return paths


def load_demo_csvs(demo_dir: str):
    paths = sorted(glob.glob(os.path.join(demo_dir, "*.csv")))
    demos, taus = [], []
    for path in paths:
        rows = np.genfromtxt(path, delimiter=",", names=True)
        if rows.size == 0:
            continue
        names = set(rows.dtype.names or [])
        if "time" not in names:
            continue
        t = np.atleast_1d(rows["time"]).astype(float)
        if {"left_x", "left_y", "left_z", "right_x", "right_y", "right_z"}.issubset(names):
            left = np.column_stack([rows["left_x"], rows["left_y"], rows["left_z"]]).astype(float)
            right = np.column_stack([rows["right_x"], rows["right_y"], rows["right_z"]]).astype(float)
        elif {"pos_x", "pos_y", "pos_z"}.issubset(names):
            pos = np.column_stack([rows["pos_x"], rows["pos_y"], rows["pos_z"]]).astype(float)
            basename = os.path.basename(path).lower()
            if "right" in basename:
                right, left = pos, np.tile(pos[0], (len(t), 1))
            else:
                left, right = pos, np.tile(pos[0], (len(t), 1))
        else:
            continue
        if len(t) < 5:
            continue
        demo: Dict[str, np.ndarray] = {"time": t, "left": left, "right": right}
        # Load quaternion data if available (bimanual format)
        if {"left_quat_x", "left_quat_y", "left_quat_z", "left_quat_w"}.issubset(names):
            demo["left_quat"] = np.column_stack([
                rows["left_quat_x"], rows["left_quat_y"],
                rows["left_quat_z"], rows["left_quat_w"]]).astype(float)
        if {"right_quat_x", "right_quat_y", "right_quat_z", "right_quat_w"}.issubset(names):
            demo["right_quat"] = np.column_stack([
                rows["right_quat_x"], rows["right_quat_y"],
                rows["right_quat_z"], rows["right_quat_w"]]).astype(float)
        # Single-arm format quaternion columns
        if {"quat_x", "quat_y", "quat_z", "quat_w"}.issubset(names):
            q = np.column_stack([
                rows["quat_x"], rows["quat_y"],
                rows["quat_z"], rows["quat_w"]]).astype(float)
            basename = os.path.basename(path).lower()
            if "right" in basename:
                demo["right_quat"] = q
            else:
                demo["left_quat"] = q
        demos.append(demo)
        taus.append(float(t[-1]))
    return demos, taus


# --------------------------------------------------------------------------- #
# Training / evaluation
# --------------------------------------------------------------------------- #
def _core(cfg: ValidationConfig) -> CoreProDMP:
    return CoreProDMP(CoreConfig(alpha_z=cfg.alpha_z, alpha_s=cfg.alpha_s,
                                 num_basis=cfg.num_basis, basis_width=cfg.overlap, dt=cfg.dt))


def train_arm(arm: str, demos: List[Dict[str, np.ndarray]], taus: List[float], cfg: ValidationConfig) -> ArmModel:
    dataset = [(d["time"], d[arm]) for d in demos]

    # Check whether quaternion data is available for this arm
    quat_key = f"{arm}_quat"
    has_orientation = all(quat_key in d for d in demos)

    if cfg.trim_dwell:
        dataset, taus_trimmed, trim_report = trim_leading_dwell(
            dataset, taus, speed_threshold=cfg.dwell_speed_threshold,
            min_hold=cfg.dwell_min_hold, verbose=True)
    else:
        taus_trimmed = list(taus)
        trim_report = [{"onset_index": 0} for _ in demos]

    extractor = ProDMPExtractor(alpha_z=cfg.alpha_z, alpha_s=cfg.alpha_s, dt=cfg.dt,
                                ridge_reg=cfg.ridge_reg,
                                cov_shrinkage=cfg.cov_shrinkage,
                                cov_floor=cfg.cov_floor, covariance_center="both")
    cleaned = extractor.preprocess_dataset(dataset)
    barycenter, tau_demo = extractor.run_dba(cleaned, taus_trimmed, max_iter=20, epsilon=1e-5,
                                             dtw_window=(cfg.dtw_window or None), n_jobs=cfg.n_jobs)
    mu_w, s_phase, _, _, tau_padded = extractor.extract_mean_weight_dba(
        barycenter, tau_demo, cfg.num_basis, cfg.overlap)
    _, raw_weights, diag = extractor.extract_covariance_raw_data(
        cleaned, taus_trimmed, barycenter, mu_w, cfg.num_basis, cfg.overlap)
    sigma_sample = diag["sigma_w_sample_centered"]
    sigma_dba = diag["sigma_w_dba_centered"]
    active_center = "sample" if cfg.covariance_center == "both" else cfg.covariance_center
    sigma_w = sigma_sample if active_center == "sample" else sigma_dba

    model = ArmModel(
        arm=arm, mu_w=mu_w, sigma_w=sigma_w,
        sigma_w_sample_centered=sigma_sample,
        sigma_w_dba_centered=sigma_dba,
        demo_weight_mean=diag["demo_weight_mean"],
        barycenter=barycenter,
        tau_avg=float(tau_padded), tau_demo=float(tau_demo),
        y0_nom=barycenter[0].copy(), g_nom=barycenter[-1].copy(),
        raw_weights=raw_weights, s_phase=s_phase,
        raw_trajectories=[y.copy() for _, y in cleaned],
        aligned_trajectories=diag.get("aligned_trajectories"),
        s_phase_aligned=diag.get("s_phase_aligned"),
        sample_mean_mu_w_relative_bias=float(diag.get("sample_mean_mu_w_relative_bias", 0.0)),
        sample_centered_mean_trace=float(diag.get("sample_centered_mean_trace", 0.0)),
        dba_centered_mean_trace=float(diag.get("dba_centered_mean_trace", 0.0)),
    )

    # --- Orientation DMP (rotation-vector representation) ---
    if has_orientation:
        # Apply the same trim as position (use onset_index from trim_report)
        ori_quats = []
        for i, d in enumerate(demos):
            q = d[quat_key].copy()
            onset_idx = trim_report[i]["onset_index"]
            q = q[onset_idx:]
            q = ensure_quaternion_continuity(q)
            ori_quats.append(q)

        # Compute average q0_nom from all demos' initial quaternions (mean then normalize)
        q0_all = np.array([q[0] for q in ori_quats])
        # Ensure all initial quaternions are in the same hemisphere before averaging
        for i in range(1, len(q0_all)):
            if np.dot(q0_all[0], q0_all[i]) < 0.0:
                q0_all[i] = -q0_all[i]
        q0_nom = np.mean(q0_all, axis=0)
        q0_nom = q0_nom / np.linalg.norm(q0_nom)

        # Express each demo as rotation vectors relative to q0_nom
        q0_inv = _quat_conjugate(q0_nom)
        ori_dataset = []
        for i, q in enumerate(ori_quats):
            t_trim = dataset[i][0]  # trimmed time from position
            N = min(len(t_trim), len(q))
            rotvecs = np.zeros((N, 3))
            for k in range(N):
                q_rel = _quat_multiply(q0_inv, q[k])
                rotvecs[k] = _quat_to_rotvec(q_rel)
            ori_dataset.append((t_trim[:N], rotvecs))

        # Run the same DMP pipeline on orientation rotation vectors
        ori_extractor = ProDMPExtractor(
            ridge_reg=cfg.ridge_reg,
            alpha_z=cfg.alpha_z, alpha_s=cfg.alpha_s, dt=cfg.dt,
            cov_shrinkage=cfg.cov_shrinkage,
            cov_floor=cfg.cov_floor, covariance_center="both")
        ori_cleaned = ori_extractor.preprocess_dataset(ori_dataset)
        ori_barycenter, _ = ori_extractor.run_dba(
            ori_cleaned, taus_trimmed, max_iter=20, epsilon=1e-5,
            dtw_window=(cfg.dtw_window or None), n_jobs=cfg.n_jobs)
        ori_mu_w, _, _, _, _ = ori_extractor.extract_mean_weight_dba(
            ori_barycenter, tau_demo, cfg.num_basis, cfg.overlap)
        ori_sigma_w, ori_raw_weights, ori_diag = ori_extractor.extract_covariance_raw_data(
            ori_cleaned, taus_trimmed, ori_barycenter, ori_mu_w, cfg.num_basis, cfg.overlap)

        model.mu_w_ori = ori_mu_w
        # Honour cfg.covariance_center for orientation exactly as evaluate_model does
        # for position. ori_extractor is constructed with "both", which resolves to the
        # SAMPLE-centred variant inside the extractor -- so this path used to draw a
        # different tube from the one extractor_node deploys (it passes the configured
        # centre to both channels), and the orientation calibration would have been
        # measured against the wrong covariance.
        active_center = "sample" if cfg.covariance_center == "both" else cfg.covariance_center
        model.sigma_w_ori = np.asarray(
            ori_diag.get(f"sigma_w_{active_center}_centered", ori_sigma_w), dtype=float)
        model.barycenter_ori = ori_barycenter
        # extract_mean_weight_dba anchors the fit at barycenter[0]; the rollout must
        # use the same start or the two disagree. It is NOT zero: every demo is
        # re-expressed relative to the SHARED mean q0_nom, so a demo's rotation
        # vector at t=0 is its own offset from that mean (2.66 deg on average here).
        model.y0_ori_nom = ori_barycenter[0].copy()
        model.q0_nom = q0_nom
        model.g_ori_nom = ori_barycenter[-1].copy()
        model.raw_weights_ori = ori_raw_weights
        model.aligned_trajectories_ori = ori_diag.get("aligned_trajectories")
        model.s_phase_aligned_ori = ori_diag.get("s_phase_aligned")

    return model


def propagate_covariance_closed_form(model: ArmModel, cfg: ValidationConfig, sigma_w: np.ndarray):
    """Exact position/velocity mean and covariance for w ~ N(mu_w, sigma_w).

    Replaces the previous Monte Carlo estimate (draw samples, roll each out,
    take the empirical covariance) with the closed-form linear-Gaussian
    propagation in ProDMP.trajectory_distribution/velocity_distribution. See
    the note near the top of this file and prodmp_core.ProDMP.position_basis
    for why this is exact rather than approximate.
    """
    settle = cfg.settle if cfg.settle >= 0.0 else required_settle_time(cfg.alpha_s, model.tau_avg, cfg.s_floor)
    n_steps = int((model.tau_avg + settle) / cfg.dt) + 1
    core = _core(cfg)
    time, mu_t, sigma_t = core.trajectory_distribution(
        model.mu_w, sigma_w, model.y0_nom, model.g_nom, model.tau_avg, n_steps=n_steps)
    _, mu_dot_t, sigma_dot_t = core.velocity_distribution(
        model.mu_w, sigma_w, model.y0_nom, model.g_nom, model.tau_avg, n_steps=n_steps)
    return time, mu_t, mu_dot_t, sigma_t, sigma_dot_t


def evaluate_model(model: ArmModel, cfg: ValidationConfig) -> ArmModel:
    (model.time, model.mu_t, model.mu_dot_t,
     model.sigma_t_sample, model.sigma_dot_t_sample) = propagate_covariance_closed_form(
        model, cfg, model.sigma_w_sample_centered)
    _, _, _, model.sigma_t_dba, model.sigma_dot_t_dba = propagate_covariance_closed_form(
        model, cfg, model.sigma_w_dba_centered)
    active_center = "sample" if cfg.covariance_center == "both" else cfg.covariance_center
    if active_center == "dba":
        model.sigma_t = model.sigma_t_dba
        model.sigma_dot_t = model.sigma_dot_t_dba
        model.sigma_w = model.sigma_w_dba_centered
    else:
        model.sigma_t = model.sigma_t_sample
        model.sigma_dot_t = model.sigma_dot_t_sample
        model.sigma_w = model.sigma_w_sample_centered

    # Orientation covariance propagation (if orientation model exists)
    if model.mu_w_ori is not None:
        settle = cfg.settle if cfg.settle >= 0.0 else required_settle_time(cfg.alpha_s, model.tau_avg, cfg.s_floor)
        n_steps = int((model.tau_avg + settle) / cfg.dt) + 1
        core = _core(cfg)
        y0_ori = (model.y0_ori_nom if model.y0_ori_nom is not None
                  else (model.barycenter_ori[0] if model.barycenter_ori is not None
                        else np.zeros(3)))
        g_ori = model.g_ori_nom
        _, mu_t_ori, sigma_t_ori = core.trajectory_distribution(
            model.mu_w_ori, model.sigma_w_ori, y0_ori, g_ori, model.tau_avg, n_steps=n_steps)
        model.mu_t_ori = mu_t_ori
        model.sigma_t_ori = sigma_t_ori

    return model


def validate_model(model: ArmModel, cfg: ValidationConfig) -> List[str]:
    failures = []
    if model.mu_w.shape != (3, cfg.num_basis):
        failures.append(f"[{model.arm}] mu_w shape {model.mu_w.shape} != (3,{cfg.num_basis})")
    for name, sigma_w in (("sample", model.sigma_w_sample_centered), ("dba", model.sigma_w_dba_centered)):
        if sigma_w.shape != (3, cfg.num_basis, cfg.num_basis):
            failures.append(f"[{model.arm}] {name} sigma_w shape {sigma_w.shape} invalid")
        for d in range(3):
            eig = np.linalg.eigvalsh(0.5 * (sigma_w[d] + sigma_w[d].T))
            if np.min(eig) < -1e-6:
                failures.append(f"[{model.arm}] {name} sigma_w[{d}] is not PSD")
    goal_error = float(np.linalg.norm(model.mu_t[-1] - model.g_nom))
    if goal_error > 0.05:
        failures.append(f"[{model.arm}] final mean is {goal_error*1000:.1f} mm from goal")
    return failures


# --------------------------------------------------------------------------- #
# Output / plotting
# --------------------------------------------------------------------------- #
def save_model(model: ArmModel, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"prodmp_bimanual_{model.arm}.npz")
    payload = {
        'arm': model.arm,
        'mu_w': model.mu_w,
        'sigma_w': model.sigma_w,
        'sigma_w_sample_centered': model.sigma_w_sample_centered,
        'sigma_w_dba_centered': model.sigma_w_dba_centered,
        'demo_weight_mean': model.demo_weight_mean,
        'sample_mean_mu_w_relative_bias':
            model.sample_mean_mu_w_relative_bias,
        'sample_centered_mean_trace': model.sample_centered_mean_trace,
        'dba_centered_mean_trace': model.dba_centered_mean_trace,
        'barycenter': model.barycenter,
        'tau_avg': model.tau_avg,
        'tau_demo': model.tau_demo,
        'y0_nom': model.y0_nom,
        'g_nom': model.g_nom,
        'time': model.time,
        'mu_t': model.mu_t,
        'mu_dot_t': model.mu_dot_t,
        'sigma_t': model.sigma_t,
        'sigma_dot_t': model.sigma_dot_t,
        'sigma_t_sample': model.sigma_t_sample,
        'sigma_dot_t_sample': model.sigma_dot_t_sample,
        'sigma_t_dba': model.sigma_t_dba,
        'sigma_dot_t_dba': model.sigma_dot_t_dba,
        'raw_weights': model.raw_weights,
        's_phase': model.s_phase,
        'aligned_trajectories': model.aligned_trajectories,
        's_phase_aligned': model.s_phase_aligned,
    }
    orientation_payload = {
        'mu_w_ori': model.mu_w_ori,
        'sigma_w_ori': model.sigma_w_ori,
        'barycenter_ori': model.barycenter_ori,
        'q0_nom': model.q0_nom,
        'g_ori_nom': model.g_ori_nom,
        'mu_t_ori': model.mu_t_ori,
        'sigma_t_ori': model.sigma_t_ori,
        'aligned_trajectories_ori': model.aligned_trajectories_ori,
        'raw_weights_ori': model.raw_weights_ori,
    }
    payload.update({
        key: value for key, value in orientation_payload.items()
        if value is not None
    })
    np.savez_compressed(path, **payload)
    return path


def load_arm_model(path: str, arm: str) -> ArmModel:
    """Build an ArmModel from a .npz written by extractor_node, WITHOUT retraining.

    This is the "is the file I am about to deploy correct?" path, as opposed to
    the training path ("are my settings good?"). Nothing else in the repository
    checks a deployed model, which is how two stale .npz files stayed in service
    with a sigma_w matching neither covariance variant they claimed to be.
    """
    data = np.load(path, allow_pickle=True)
    required = ["barycenter", "tau_avg", "y0_nom", "g_nom", "mu_w", "sigma_w"]
    missing = [k for k in required if k not in data.files]
    if missing:
        raise KeyError(f"{path} is missing required keys: {missing}")

    sigma_w = np.asarray(data["sigma_w"], dtype=float)
    sample = np.asarray(data["sigma_w_sample_centered"], dtype=float) \
        if "sigma_w_sample_centered" in data.files else sigma_w
    dba = np.asarray(data["sigma_w_dba_centered"], dtype=float) \
        if "sigma_w_dba_centered" in data.files else sigma_w

    barycenter = np.asarray(data["barycenter"], dtype=float)

    # Two self-consistency checks on the SAVED DIAGNOSTICS (not on sigma_w
    # itself, which is written directly and has always been correct).
    #
    # extract_covariance_raw_data used to stash its results on the extractor
    # instance, and extractor_node calls it twice on the same instance -- once
    # for position, once for orientation. The orientation pass overwrote the
    # position results, so models were saved with the ORIENTATION covariance and
    # orientation rotation-vector trajectories under the position field names.
    # Propagating that ~200x-larger-trace covariance through the position
    # dynamics produced a tube roughly 14x too wide and made every calibration
    # and coverage number in this report meaningless.
    centre = str(data["covariance_center"]) if "covariance_center" in data.files else "?"
    stale = False
    if ("sigma_w_sample_centered" in data.files
            and not np.allclose(sigma_w, sample) and not np.allclose(sigma_w, dba)):
        stale = True
        print(f"      WARNING: {os.path.basename(path)}: sigma_w matches neither the sample- nor "
              f"the DBA-centered variant it declares ('{centre}'). The saved diagnostics do not "
              f"describe the active covariance.")

    # The decisive check: the aligned demonstrations must live in the same space
    # as the position barycenter. If they are closer to the ORIENTATION
    # barycenter, the diagnostics are the orientation channel's.
    aligned = np.asarray(data["aligned_trajectories"], dtype=float) \
        if "aligned_trajectories" in data.files else None
    if aligned is not None and aligned.ndim == 3:
        def _rms(a, b):
            n = min(len(a), len(b))
            return float(np.sqrt(np.mean((a[:n] - b[:n]) ** 2)))
        mean_aligned = aligned.mean(axis=0)
        d_pos = _rms(mean_aligned, barycenter)
        d_ori = (_rms(mean_aligned, np.asarray(data["barycenter_ori"], dtype=float))
                 if "barycenter_ori" in data.files else np.inf)
        if d_ori < d_pos:
            stale = True
            print(f"      WARNING: {os.path.basename(path)}: 'aligned_trajectories' match the "
                  f"ORIENTATION barycenter ({d_ori:.4f}) far better than the POSITION one "
                  f"({d_pos:.4f}). The position diagnostics were overwritten by the orientation "
                  f"pass, so the tube calibration and coverage figures below are NOT valid.")
    if stale:
        print(f"      WARNING: {os.path.basename(path)} predates the diagnostics fix. Re-extract. "
              f"The reconstruction/detour/terminal-speed numbers below are still valid "
              f"(they use mu_w and the barycenter, which are correct); the covariance "
              f"calibration and coverage numbers are not.")

    taus = np.asarray(data["taus"], dtype=float) if "taus" in data.files else None
    tau_avg = float(data["tau_avg"])
    tau_demo = float(np.mean(taus)) if taus is not None and taus.size else tau_avg
    raw_traj = [np.asarray(y, dtype=float) for y in data["raw_y"]] if "raw_y" in data.files else []
    mu_w = np.asarray(data["mu_w"], dtype=float)

    model = ArmModel(
        arm=arm,
        mu_w=mu_w,
        sigma_w=sigma_w,
        sigma_w_sample_centered=sample,
        sigma_w_dba_centered=dba,
        demo_weight_mean=np.asarray(data["demo_weight_mean"], dtype=float)
        if "demo_weight_mean" in data.files else mu_w,
        barycenter=barycenter,
        tau_avg=tau_avg,
        tau_demo=tau_demo,
        y0_nom=np.asarray(data["y0_nom"], dtype=float),
        g_nom=np.asarray(data["g_nom"], dtype=float),
        raw_weights=np.asarray(data["raw_weights"], dtype=float)
        if "raw_weights" in data.files else mu_w[None, ...],
        s_phase=np.asarray(data["s_phase_nominal"], dtype=float)
        if "s_phase_nominal" in data.files else np.zeros(len(barycenter)),
        raw_trajectories=raw_traj,
    )
    if "aligned_trajectories" in data.files:
        model.aligned_trajectories = np.asarray(data["aligned_trajectories"], dtype=float)
    if "s_phase_aligned" in data.files:
        model.s_phase_aligned = np.asarray(data["s_phase_aligned"], dtype=float)
    if "barycenter_ori" in data.files:
        # Same start the fit used; see train_arm. Derived rather than stored so
        # existing .npz files get the corrected anchor too.
        model.y0_ori_nom = np.asarray(data["barycenter_ori"], dtype=float)[0].copy()
    for attr, key in (("sample_mean_mu_w_relative_bias", "sample_mean_mu_w_relative_bias"),
                      ("sample_centered_mean_trace", "sample_centered_mean_trace"),
                      ("dba_centered_mean_trace", "dba_centered_mean_trace")):
        if key in data.files:
            setattr(model, attr, float(data[key]))
    for attr, key in (("mu_w_ori", "mu_w_ori"), ("sigma_w_ori", "sigma_w_ori"),
                      ("barycenter_ori", "barycenter_ori"), ("q0_nom", "q0_nom"),
                      ("g_ori_nom", "g_ori_nom"), ("raw_weights_ori", "raw_weights_ori"),
                      ("aligned_trajectories_ori", "aligned_trajectories_ori"),
                      ("s_phase_aligned_ori", "s_phase_aligned_ori")):
        if key in data.files:
            setattr(model, attr, np.asarray(data[key], dtype=float))
    return model


def reproduction_metrics(model: ArmModel) -> Dict[str, float]:
    """The three checks that catch a broken fit, in physical units.

    reconstruction error  -- does the learned mean reproduce the demonstrated
                             average path? (a throttled forcing term shows up
                             here as tens of millimetres)
    detour retained       -- does the learned motion keep the demonstrated
                             CURVATURE, or has it collapsed toward the straight
                             goal-attractor line?
    terminal speed        -- does the motion actually come to rest?
    """
    if model.mu_t is None:
        return {}
    idx = int(np.searchsorted(model.time, model.tau_demo, side="right"))
    idx = max(2, min(idx, len(model.mu_t)))
    mean_path = model.mu_t[:idx]

    # Resample the barycenter onto the mean's time grid: the two live on
    # different sample grids (the barycenter inherits the demo recorder's rate).
    t_mean = np.linspace(0.0, 1.0, idx)
    t_bary = np.linspace(0.0, 1.0, len(model.barycenter))
    bary_on_mean = np.column_stack([np.interp(t_mean, t_bary, model.barycenter[:, d])
                                    for d in range(3)])
    err = np.linalg.norm(mean_path - bary_on_mean, axis=1) * 1000.0

    def length(p):
        return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))

    chord = float(np.linalg.norm(model.barycenter[-1] - model.barycenter[0]))
    demo_detour = length(model.barycenter) - chord
    mean_detour = length(mean_path) - chord
    detour = 100.0 * mean_detour / demo_detour if abs(demo_detour) > 1e-9 else float("nan")

    terminal = float(np.linalg.norm(model.mu_dot_t[-1]) * 1000.0) \
        if model.mu_dot_t is not None else float("nan")
    return {"recon_mean_mm": float(err.mean()), "recon_max_mm": float(err.max()),
            "detour_retained_pct": detour, "terminal_speed_mmps": terminal}


def summarise(model: ArmModel) -> None:
    def max_pos_std(sigma_t):
        return float(np.max(np.sqrt(np.maximum(np.trace(sigma_t, axis1=1, axis2=2), 0.0))))
    def max_vel_std(sigma_dot_t):
        return float(np.max(np.sqrt(np.maximum(np.trace(sigma_dot_t, axis1=1, axis2=2), 0.0))))
    print(f"  Arm '{model.arm}':")
    print(f"    tau_demo / tau_padded        : {model.tau_demo:.3f} / {model.tau_avg:.3f} s")
    print(f"    start / goal                 : {np.round(model.y0_nom,4).tolist()} -> {np.round(model.g_nom,4).tolist()}")
    print(f"    ||w_bar-mu_w_DBA||/||mu_w||  : {model.sample_mean_mu_w_relative_bias:.3e}")
    print(f"    tr Sigma_w sample / DBA      : {model.sample_centered_mean_trace:.3e} / {model.dba_centered_mean_trace:.3e}")
    print(f"    max pos 1-sigma sample/DBA   : {max_pos_std(model.sigma_t_sample)*1000:.2f} / {max_pos_std(model.sigma_t_dba)*1000:.2f} mm")
    print(f"    max vel 1-sigma sample/DBA   : {max_vel_std(model.sigma_dot_t_sample)*1000:.2f} / {max_vel_std(model.sigma_dot_t_dba)*1000:.2f} mm/s")
    print(f"    final error                  : {np.linalg.norm(model.mu_t[-1]-model.g_nom)*1000:.2f} mm")
    rep = reproduction_metrics(model)
    if rep:
        print(f"    reconstruction vs DBA        : {rep['recon_mean_mm']:.1f} mm mean / "
              f"{rep['recon_max_mm']:.1f} mm max")
        print(f"    demonstrated detour retained : {rep['detour_retained_pct']:.0f} %")
        print(f"    terminal speed               : {rep['terminal_speed_mmps']:.2f} mm/s")
    # Orientation summary
    if model.mu_t_ori is not None and model.g_ori_nom is not None:
        ori_goal_error_rad = float(np.linalg.norm(model.mu_t_ori[-1] - model.g_ori_nom))
        ori_goal_error_deg = np.degrees(ori_goal_error_rad)
        max_ori_std_rad = float(np.max(np.sqrt(np.maximum(
            np.trace(model.sigma_t_ori, axis1=1, axis2=2), 0.0))))
        max_ori_std_deg = np.degrees(max_ori_std_rad)
        print(f"    ori goal error               : {ori_goal_error_deg:.3f} deg")
        print(f"    max ori 1-sigma              : {max_ori_std_deg:.3f} deg")


def reconstruct_forcing(model: ArmModel, cfg: ValidationConfig, sigma_w: np.ndarray):
    core = _core(cfg)
    Psi = core.basis(model.s_phase)
    mu_f = Psi @ model.mu_w.T
    f_m = np.stack([Psi @ model.raw_weights[m].T for m in range(model.raw_weights.shape[0])], axis=0)
    sigma_f = np.zeros((len(model.s_phase), 3))
    for d in range(3):
        var = np.einsum("nk,kl,nl->n", Psi, sigma_w[d], Psi)
        sigma_f[:, d] = np.sqrt(np.clip(var, 0.0, None))
    return mu_f, f_m, sigma_f


def _save_report_figure(fig, path_without_ext: str, dpi: int = 150) -> List[str]:
    paths = []
    for ext in ("png", "pdf"):
        path = f"{path_without_ext}.{ext}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        paths.append(path)
    return paths


def _set_phase_axis(ax) -> None:
    """Canonical phase is shown in motion order: s=1 left, s=0 right."""
    ax.set_xlim(1.0, 0.0)
    ax.set_xlabel("aligned canonical phase s")


def _aligned_view(model: ArmModel, space: str = "position"):
    """DTW-aligned demos, DBA reference and model mean on one common grid.

    space="position"    -> metres,  axes X/Y/Z
    space="orientation" -> radians, axes RX/RY/RZ (rotation vector relative to q0_nom)

    Both channels are propagated with the same tau_avg, dt and n_steps, and both
    aligned sets are resampled onto the same phase grid, so the index-by-index
    comparison below is valid for either.
    """
    if space == "orientation":
        demos, bary, mu = (model.aligned_trajectories_ori, model.barycenter_ori, model.mu_t_ori)
        s_all = model.s_phase_aligned_ori if model.s_phase_aligned_ori is not None \
            else model.s_phase_aligned
    else:
        demos, bary, mu = (model.aligned_trajectories, model.barycenter, model.mu_t)
        s_all = model.s_phase_aligned
    if demos is None or s_all is None or bary is None or mu is None:
        return None
    n = min(len(s_all), len(bary), len(mu), demos.shape[1])
    return s_all[:n], demos[:, :n, :], bary[:n], mu[:n]


def _calibration_metrics(model: ArmModel, sigma_t: np.ndarray, eps: float = 1e-9,
                         space: str = "position") -> dict | None:
    view = _aligned_view(model, space)
    if view is None:
        return None
    s, demos, bary, mu = view
    n = len(s)
    # Empirical spread around DBA, not around the sample mean. This directly checks
    # whether demonstrations are spread around the nominal DBA trajectory.
    demo_std = np.sqrt(np.sum((demos - bary[None, :, :]) ** 2, axis=0) / max(demos.shape[0] - 1, 1))
    prodmp_std = np.sqrt(np.maximum(np.diagonal(sigma_t[:n], axis1=1, axis2=2), 0.0))
    ratio = prodmp_std / (demo_std + eps)
    inside = np.abs(demos - mu[None, :, :]) <= (2.0 * prodmp_std[None, :, :] + eps)
    coverage_dim = np.mean(inside.reshape(-1, 3), axis=0)
    coverage_all_axes = float(np.mean(np.all(inside, axis=2)))
    log_ratio_rmse = np.sqrt(np.mean(np.log((prodmp_std + eps) / (demo_std + eps)) ** 2, axis=0))
    return {
        "s": s,
        "demos": demos,
        "barycenter": bary,
        "mu": mu,
        "demo_std": demo_std,
        "prodmp_std": prodmp_std,
        "ratio": ratio,
        "coverage_dim": coverage_dim,
        "coverage_all_axes": coverage_all_axes,
        "log_ratio_rmse": log_ratio_rmse,
    }


def _write_coverage_summary(model: ArmModel, out_dir: str) -> List[str]:
    lines = [
        f"Coverage and covariance calibration summary - {model.arm}",
        "",
        "Coverage is the fraction of DTW-aligned demo points inside the ProDMP mean ±2σ tube.",
        "std ratio = ProDMP propagated std / empirical demo std around DBA.",
        "Values near 1.0 mean the propagated weight distribution matches observed demo spread.",
        "Position axes are X/Y/Z (metres); orientation axes are RX/RY/RZ, the rotation",
        "vector relative to q0_nom (radians). The ratio is dimensionless in both cases.",
        "",
    ]
    for space, labels, all_label, modes in _calibration_channels(model):
        for mode_name, sigma_t in modes:
            metrics = _calibration_metrics(model, sigma_t, space=space)
            if metrics is None:
                continue
            lines.append(f"[{space} covariance"
                         + (f" - {mode_name}-centered]" if space == "position" else "]"))
            for d, label in enumerate(labels):
                ratio = metrics["ratio"][:, d]
                finite = ratio[np.isfinite(ratio)]
                lines.append(
                    f"  {label}: coverage={100.0 * metrics['coverage_dim'][d]:6.2f}% | "
                    f"median std ratio={np.median(finite):7.3f} | "
                    f"p90 std ratio={np.percentile(finite, 90):7.3f} | "
                    f"log-ratio RMSE={metrics['log_ratio_rmse'][d]:7.3f}"
                )
            lines.append(f"  all {all_label} inside simultaneously: "
                         f"{100.0 * metrics['coverage_all_axes']:6.2f}%")
            lines.append("")

    rep = reproduction_metrics(model)
    if rep:
        lines.extend([
            "[reproduction of the demonstrated mean path]",
            "  Does the learned motion actually reproduce what was demonstrated, and keep its shape?",
            f"  reconstruction vs DBA barycenter : {rep['recon_mean_mm']:.1f} mm mean, "
            f"{rep['recon_max_mm']:.1f} mm max",
            f"  demonstrated detour retained     : {rep['detour_retained_pct']:.0f} %"
            "   (100% = the learned path curves exactly as demonstrated;",
            "                                       a low value means it has collapsed toward the",
            "                                       straight goal-attractor line)",
            f"  terminal speed                   : {rep['terminal_speed_mmps']:.2f} mm/s"
            "   (should be ~0: the motion must come to rest)",
            "",
        ])
    path = os.path.join(out_dir, f"prodmp_bimanual_{model.arm}_coverage_summary.txt")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    return [path]


def _calibration_channels(model: ArmModel):
    """(space, axis labels, joint-coverage label, ((mode name, sigma_t), ...)) per channel.

    Position carries two covariance variants because the sample-vs-DBA choice is
    still worth seeing side by side. Orientation carries only the active one --
    sigma_w_ori is a single selected variant, not a pair.
    """
    channels = [("position", ["X", "Y", "Z"], "XYZ",
                 (("sample", model.sigma_t_sample), ("dba", model.sigma_t_dba)))]
    if model.sigma_t_ori is not None:
        channels.append(("orientation", ["RX", "RY", "RZ"], "RXYZ",
                         (("ori", model.sigma_t_ori),)))
    return channels


def _plot_std_ratio_calibration(plt, model: ArmModel, out_dir: str) -> List[str]:
    # Position is plotted in millimetres, orientation in degrees, so each channel
    # carries its own scale factor and unit label.
    units = {"position": (1000.0, "mm"), "orientation": (180.0 / np.pi, "deg")}
    saved = []
    for space, labels, _all_label, modes in _calibration_channels(model):
        scale, unit = units[space]
        for mode_name, sigma_t in modes:
            metrics = _calibration_metrics(model, sigma_t, space=space)
            if metrics is None:
                continue
            s = metrics["s"]
            fig, axs = plt.subplots(3, 2, figsize=(15, 10), sharex=True)
            fig.suptitle(f"Covariance calibration against aligned demos - {model.arm} - "
                         f"{space} - {mode_name}")
            for d, label in enumerate(labels):
                axs[d, 0].plot(s, metrics["demo_std"][:, d] * scale, color="black", lw=2, label="empirical demo std around DBA")
                axs[d, 0].plot(s, metrics["prodmp_std"][:, d] * scale, color="red", lw=2, label="propagated ProDMP std")
                axs[d, 0].set_ylabel(f"{label} std [{unit}]")
                axs[d, 0].grid(True, alpha=0.3)
                _set_phase_axis(axs[d, 0])
                if d == 0:
                    axs[d, 0].legend(fontsize=8)

                ratio = np.clip(metrics["ratio"][:, d], 0.0, 10.0)
                axs[d, 1].plot(s, ratio, color="purple", lw=2)
                axs[d, 1].axhline(1.0, color="black", ls="--", lw=1, label="ideal ratio = 1" if d == 0 else "")
                axs[d, 1].axhspan(0.5, 2.0, color="gray", alpha=0.15, label="0.5-2 acceptable band" if d == 0 else "")
                axs[d, 1].set_ylabel(f"{label} std ratio")
                axs[d, 1].grid(True, alpha=0.3)
                _set_phase_axis(axs[d, 1])
                if d == 0:
                    axs[d, 1].legend(fontsize=8)
            fig.tight_layout(rect=(0, 0, 1, 0.94))
            saved.extend(_save_report_figure(fig, os.path.join(out_dir, f"prodmp_bimanual_{model.arm}_std_ratio_calibration_{mode_name}")))
    return saved


def _plot_coverage_summary(plt, model: ArmModel, out_dir: str) -> List[str]:
    panels = []
    for space, labels, all_label, modes in _calibration_channels(model):
        rows = []
        for mode_name, sigma_t in modes:
            metrics = _calibration_metrics(model, sigma_t, space=space)
            if metrics is None:
                continue
            vals = list(100.0 * metrics["coverage_dim"]) + [100.0 * metrics["coverage_all_axes"]]
            rows.append((mode_name, vals))
        if rows:
            panels.append((space, labels + [all_label], rows))
    if not panels:
        return []
    fig, axs = plt.subplots(1, len(panels), figsize=(6.0 * len(panels), 5), squeeze=False)
    for ax, (space, labels, rows) in zip(axs[0], panels):
        x = np.arange(len(labels))
        width = 0.35 if len(rows) > 1 else 0.5
        for i, (mode_name, vals) in enumerate(rows):
            ax.bar(x + (i - 0.5 * (len(rows) - 1)) * width, vals, width=width, label=mode_name)
        ax.axhline(95.0, color="black", ls="--", lw=1, label="95% reference")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0.0, 105.0)
        ax.set_ylabel("demo points inside ±2σ tube [%]")
        ax.set_title(space)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"ProDMP uncertainty coverage - {model.arm}")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save_report_figure(fig, os.path.join(out_dir, f"prodmp_bimanual_{model.arm}_coverage_summary"))


def _plot_gaussian_phase_diagnostics(plt, model: ArmModel, out_dir: str) -> List[str]:
    """Check whether trajectory residuals around DBA look Gaussian phase-wise.

    This is not a proof that the global weight distribution is Gaussian. It checks
    whether the induced Cartesian residuals y_i(s)-y_DBA(s), pooled over phase,
    look close to a standard normal after normalization by empirical std(s).
    """
    try:
        from scipy.stats import norm
    except Exception:
        return []
    metrics = _calibration_metrics(model, model.sigma_t)
    if metrics is None:
        return []
    labels = ["X", "Y", "Z"]
    demos = metrics["demos"]
    bary = metrics["barycenter"]
    demo_std = metrics["demo_std"]
    z = (demos - bary[None, :, :]) / (demo_std[None, :, :] + 1e-9)

    fig, axs = plt.subplots(3, 2, figsize=(13, 11))
    fig.suptitle(
        f"Gaussianity diagnostic in trajectory space - {model.arm}\n"
        "standardized residuals z=(aligned demo - DBA)/empirical std(s); few demos make this qualitative"
    )
    q_theory = None
    for d, label in enumerate(labels):
        zd = z[:, :, d].reshape(-1)
        zd = zd[np.isfinite(zd)]
        zd = zd[np.abs(zd) < 10.0]
        axs[d, 0].hist(zd, bins=30, density=True, alpha=0.55, label="pooled residuals")
        xs = np.linspace(-4.0, 4.0, 300)
        axs[d, 0].plot(xs, norm.pdf(xs), color="black", lw=2, label="N(0,1)")
        axs[d, 0].set_title(f"{label}: histogram")
        axs[d, 0].set_xlabel("standardized residual")
        axs[d, 0].set_ylabel("density")
        axs[d, 0].grid(True, alpha=0.3)
        if d == 0:
            axs[d, 0].legend(fontsize=8)

        zd_sorted = np.sort(zd)
        p = (np.arange(1, len(zd_sorted) + 1) - 0.5) / max(len(zd_sorted), 1)
        q_theory = norm.ppf(p)
        axs[d, 1].scatter(q_theory, zd_sorted, s=8, alpha=0.55)
        lim = float(max(3.0, np.max(np.abs(q_theory)), np.max(np.abs(zd_sorted)))) if len(zd_sorted) else 3.0
        axs[d, 1].plot([-lim, lim], [-lim, lim], color="black", lw=1, ls="--")
        axs[d, 1].set_xlim(-lim, lim)
        axs[d, 1].set_ylim(-lim, lim)
        axs[d, 1].set_title(f"{label}: normal Q-Q")
        axs[d, 1].set_xlabel("theoretical normal quantile")
        axs[d, 1].set_ylabel("empirical quantile")
        axs[d, 1].grid(True, alpha=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return _save_report_figure(fig, os.path.join(out_dir, f"prodmp_bimanual_{model.arm}_gaussianity_trajectory_residuals"))


def _plot_weight_gaussian_pca_diagnostics(plt, model: ArmModel, out_dir: str) -> List[str]:
    """Qualitative Gaussian check in weight space using principal covariance directions.

    The raw weight vector is high-dimensional and M is usually small, so full
    normality cannot be tested reliably. This plot projects demo weights onto the
    first three covariance eigenvectors and compares standardized scores to N(0,1).
    """
    try:
        from scipy.stats import norm
    except Exception:
        return []
    labels = ["X", "Y", "Z"]
    fig, axs = plt.subplots(3, 2, figsize=(13, 11))
    fig.suptitle(
        f"Gaussianity diagnostic in weight space - {model.arm}\n"
        "PCA scores of demo weights; qualitative only when number of demos is small"
    )
    for d, label in enumerate(labels):
        W = model.raw_weights[:, d, :]
        center = model.mu_w[d]
        cov = 0.5 * (model.sigma_w[d] + model.sigma_w[d].T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]
        keep = eigvals > max(float(eigvals[0]) * 1e-9, 1e-12) if len(eigvals) else []
        if np.sum(keep) == 0:
            continue
        k = min(3, int(np.sum(keep)))
        scores = (W - center[None, :]) @ eigvecs[:, :k] / np.sqrt(eigvals[:k][None, :] + 1e-12)
        pooled = scores.reshape(-1)
        axs[d, 0].hist(pooled, bins=min(20, max(5, len(pooled) // 2)), density=True, alpha=0.55,
                       label="PCA standardized scores")
        xs = np.linspace(-4.0, 4.0, 300)
        axs[d, 0].plot(xs, norm.pdf(xs), color="black", lw=2, label="N(0,1)")
        axs[d, 0].set_title(f"{label}: first {k} PC scores")
        axs[d, 0].set_xlabel("standardized weight score")
        axs[d, 0].set_ylabel("density")
        axs[d, 0].grid(True, alpha=0.3)
        if d == 0:
            axs[d, 0].legend(fontsize=8)

        pooled = np.sort(pooled[np.isfinite(pooled)])
        p = (np.arange(1, len(pooled) + 1) - 0.5) / max(len(pooled), 1)
        q_theory = norm.ppf(p)
        axs[d, 1].scatter(q_theory, pooled, s=18, alpha=0.75)
        lim = float(max(3.0, np.max(np.abs(q_theory)), np.max(np.abs(pooled)))) if len(pooled) else 3.0
        axs[d, 1].plot([-lim, lim], [-lim, lim], color="black", lw=1, ls="--")
        axs[d, 1].set_xlim(-lim, lim)
        axs[d, 1].set_ylim(-lim, lim)
        axs[d, 1].set_title(f"{label}: normal Q-Q")
        axs[d, 1].set_xlabel("theoretical normal quantile")
        axs[d, 1].set_ylabel("empirical quantile")
        axs[d, 1].grid(True, alpha=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return _save_report_figure(fig, os.path.join(out_dir, f"prodmp_bimanual_{model.arm}_gaussianity_weight_pca"))


def _plot_covariance_mode_comparison(plt, model: ArmModel, out_dir: str) -> List[str]:
    labels = ["X", "Y", "Z"]
    modes = [("sample-centered", model.sigma_t_sample), ("DBA-centered", model.sigma_t_dba)]
    fig, axs = plt.subplots(3, 2, figsize=(16, 10), sharex=True)
    fig.suptitle(
        f"Position covariance mode comparison - {model.arm}\n"
        r"sample: $\Sigma=\mathrm{Cov}(w_i-\bar{w})$  vs  DBA: $\Sigma=E[(w_i-\mu_w^{DBA})(w_i-\mu_w^{DBA})^T]$"
    )
    n = min(len(model.s_phase_aligned), len(model.barycenter), len(model.time))
    s = model.s_phase_aligned[:n]
    mu = model.mu_t[:n]
    for col, (title, sigma_t) in enumerate(modes):
        for d in range(3):
            ax = axs[d, col]
            if model.aligned_trajectories is not None:
                for j, y in enumerate(model.aligned_trajectories):
                    ax.plot(s, y[:n, d], color="gray", alpha=0.30, lw=0.8,
                            label="DTW-aligned demos" if j == 0 and d == 0 else "")
            ax.plot(s, model.barycenter[:n, d], color="green", lw=1.5, ls="--",
                    label="DBA barycenter" if d == 0 else "")
            std = np.sqrt(np.maximum(sigma_t[:n, d, d], 0.0))
            ax.plot(s, mu[:, d], color="red", lw=2, label=r"rollout $\mu_w^{DBA}$" if d == 0 else "")
            ax.fill_between(s, mu[:, d] - 2 * std, mu[:, d] + 2 * std,
                            color="blue", alpha=0.2, label=r"$\pm 2\sigma$" if d == 0 else "")
            ax.grid(True, alpha=0.3)
            ax.set_ylabel(f"{labels[d]} [m]")
            _set_phase_axis(ax)
            if d == 0:
                ax.set_title(title)
                ax.legend(fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save_report_figure(fig, os.path.join(out_dir, f"prodmp_bimanual_{model.arm}_covariance_modes_position_phase"))


def _plot_covariance_heatmap_comparison(plt, model: ArmModel, out_dir: str) -> List[str]:
    labels = ["X", "Y", "Z"]
    fig, axs = plt.subplots(3, 2, figsize=(12, 14))
    fig.suptitle(f"Weight covariance comparison - {model.arm}")
    vmax = max(float(np.max(model.sigma_w_sample_centered)), float(np.max(model.sigma_w_dba_centered)))
    vmin = min(float(np.min(model.sigma_w_sample_centered)), float(np.min(model.sigma_w_dba_centered)))
    for d in range(3):
        for col, (title, sigma_w) in enumerate((("sample-centered", model.sigma_w_sample_centered),
                                                ("DBA-centered", model.sigma_w_dba_centered))):
            ax = axs[d, col]
            im = ax.imshow(sigma_w[d], cmap="viridis", origin="upper", aspect="auto", vmin=vmin, vmax=vmax)
            ax.set_title(f"{title} - {labels[d]}")
            ax.set_xlabel("basis j")
            ax.set_ylabel("basis i")
            fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save_report_figure(fig, os.path.join(out_dir, f"prodmp_bimanual_{model.arm}_covariance_modes_heatmap"))


def _plot_active_position_phase(plt, model: ArmModel, out_dir: str, cfg: ValidationConfig) -> List[str]:
    labels = ["X", "Y", "Z"]
    n = min(len(model.s_phase_aligned), len(model.barycenter), len(model.time))
    s = model.s_phase_aligned[:n]
    fig, axs = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    fig.suptitle(f"Active ProDMP position tube in aligned phase - {model.arm} ({cfg.covariance_center})")
    for d in range(3):
        ax = axs[d]
        if model.aligned_trajectories is not None:
            for j, y in enumerate(model.aligned_trajectories):
                ax.plot(s, y[:n, d], color="gray", alpha=0.30, lw=0.8,
                        label="DTW-aligned demos" if j == 0 and d == 0 else "")
        ax.plot(s, model.barycenter[:n, d], color="green", lw=1.5, ls="--", label="DBA" if d == 0 else "")
        std = np.sqrt(np.maximum(model.sigma_t[:n, d, d], 0.0))
        ax.plot(s, model.mu_t[:n, d], color="red", lw=2, label="mean" if d == 0 else "")
        ax.fill_between(s, model.mu_t[:n, d] - 2 * std, model.mu_t[:n, d] + 2 * std,
                        color="blue", alpha=0.2, label="±2σ" if d == 0 else "")
        ax.set_ylabel(f"{labels[d]} [m]")
        ax.grid(True, alpha=0.3)
        _set_phase_axis(ax)
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    return _save_report_figure(fig, os.path.join(out_dir, f"prodmp_bimanual_{model.arm}_tube_pos_active_phase"))


def _save_3d_html(model: ArmModel, out_dir: str) -> List[str]:
    try:
        import plotly.graph_objects as go
    except Exception:
        return []
    fig = go.Figure()
    if model.aligned_trajectories is not None:
        for j, y in enumerate(model.aligned_trajectories):
            fig.add_trace(go.Scatter3d(
                x=y[:, 0], y=y[:, 1], z=y[:, 2], mode="lines",
                line=dict(color="rgba(120,120,120,0.35)", width=2),
                name="aligned demos" if j == 0 else "aligned demo", showlegend=(j == 0)))
    fig.add_trace(go.Scatter3d(x=model.barycenter[:, 0], y=model.barycenter[:, 1], z=model.barycenter[:, 2],
                               mode="lines", line=dict(color="green", width=5), name="DBA barycenter"))
    fig.add_trace(go.Scatter3d(x=model.mu_t[:, 0], y=model.mu_t[:, 1], z=model.mu_t[:, 2],
                               mode="lines", line=dict(color="red", width=5), name="rollout mean"))
    fig.add_trace(go.Scatter3d(x=[model.y0_nom[0]], y=[model.y0_nom[1]], z=[model.y0_nom[2]],
                               mode="markers", marker=dict(size=5, color="blue"), name="start"))
    fig.add_trace(go.Scatter3d(x=[model.g_nom[0]], y=[model.g_nom[1]], z=[model.g_nom[2]],
                               mode="markers", marker=dict(size=6, color="purple", symbol="diamond"), name="goal"))
    fig.update_layout(title=f"3D spatial geometry - {model.arm}",
                      scene=dict(xaxis_title="X [m]", yaxis_title="Y [m]", zaxis_title="Z [m]", aspectmode="data"),
                      legend=dict(itemsizing="constant"))
    path = os.path.join(out_dir, f"prodmp_bimanual_{model.arm}_spatial3d_aligned.html")
    fig.write_html(path, include_plotlyjs="cdn")
    return [path]


def _save_combined_3d_html(models: Dict[str, ArmModel], out_dir: str) -> List[str]:
    try:
        import plotly.graph_objects as go
    except Exception:
        return []
    fig = go.Figure()
    for arm, model in sorted(models.items()):
        color = "blue" if arm == "left" else "red"
        fig.add_trace(go.Scatter3d(x=model.mu_t[:, 0], y=model.mu_t[:, 1], z=model.mu_t[:, 2],
                                   mode="lines", line=dict(color=color, width=5), name=f"{arm} mean"))
        fig.add_trace(go.Scatter3d(x=[model.g_nom[0]], y=[model.g_nom[1]], z=[model.g_nom[2]],
                                   mode="markers", marker=dict(size=6, color=color, symbol="diamond"), name=f"{arm} goal"))
    fig.update_layout(title="Bimanual ProDMP mean trajectories",
                      scene=dict(xaxis_title="X [m]", yaxis_title="Y [m]", zaxis_title="Z [m]", aspectmode="data"))
    path = os.path.join(out_dir, "prodmp_bimanual_combined_3d.html")
    fig.write_html(path, include_plotlyjs="cdn")
    return [path]


def _plot_orientation_phase(plt, model: ArmModel, out_dir: str, cfg: ValidationConfig) -> List[str]:
    """Plot orientation DMP tube in aligned phase (rx, ry, rz in degrees)."""
    if model.mu_t_ori is None or model.sigma_t_ori is None:
        return []
    labels = ["rx", "ry", "rz"]
    # The model lives on model.time (spacing cfg.dt); the aligned demos and the DBA
    # live on their own grid of len(barycenter_ori) samples across tau_demo, which is
    # NOT the same spacing (0.0957 s vs 0.1 s here). Pairing them by index accumulated
    # a growing time skew and made the learned mean look far worse than it is: 1.78 deg
    # mean error as drawn, against 0.74 deg when compared at matching times. Resample
    # the demonstrations onto the model's grid, as the position tube plot already does
    # by giving each curve its own time axis.
    n = int(np.searchsorted(model.time, model.tau_demo, side="right"))
    n = max(2, min(n, len(model.mu_t_ori)))
    t_model = model.time[:n]
    s = np.exp(-(cfg.alpha_s / model.tau_avg) * t_model)

    def _on_model_grid(traj):
        t_src = np.linspace(0.0, model.tau_demo, len(traj))
        return np.column_stack([np.interp(t_model, t_src, traj[:, d]) for d in range(3)])

    fig, axs = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    fig.suptitle(f"Orientation DMP tube in aligned phase - {model.arm}")
    for d in range(3):
        ax = axs[d]
        # Plot aligned demo trajectories
        if model.aligned_trajectories_ori is not None:
            for j, y in enumerate(model.aligned_trajectories_ori):
                ax.plot(s, np.degrees(_on_model_grid(y)[:, d]), color="gray", alpha=0.30, lw=0.8,
                        label="DTW-aligned demos" if j == 0 and d == 0 else "")
        # Plot DBA barycenter
        if model.barycenter_ori is not None:
            ax.plot(s, np.degrees(_on_model_grid(model.barycenter_ori)[:, d]),
                    color="green", lw=1.5, ls="--", label="DBA" if d == 0 else "")
        # Plot rollout mean
        ax.plot(s, np.degrees(model.mu_t_ori[:n, d]), color="red", lw=2,
                label="mean" if d == 0 else "")
        # Plot +/- 2 sigma band
        std = np.sqrt(np.maximum(model.sigma_t_ori[:n, d, d], 0.0))
        ax.fill_between(s,
                        np.degrees(model.mu_t_ori[:n, d] - 2 * std),
                        np.degrees(model.mu_t_ori[:n, d] + 2 * std),
                        color="blue", alpha=0.2, label="\u00b12\u03c3" if d == 0 else "")
        ax.set_ylabel(f"{labels[d]} [deg]")
        ax.grid(True, alpha=0.3)
        _set_phase_axis(ax)
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    return _save_report_figure(fig, os.path.join(out_dir, f"prodmp_bimanual_{model.arm}_tube_ori_phase"))


def plot_models(models: Dict[str, ArmModel], out_dir: str, cfg: ValidationConfig, show: bool = False) -> List[str]:
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    os.makedirs(out_dir, exist_ok=True)
    saved = []
    labels = ["X", "Y", "Z"]
    core_only = bool(getattr(cfg, "core_plots_only", False))
    for arm, model in sorted(models.items()):
        # Secondary figures: the sample-vs-DBA covariance comparison (useful only
        # while still choosing covariance_center), the Gaussianity checks (weak
        # evidence from ~7 demos), and the phase-axis duplicate of the time tube.
        if not core_only:
            saved.extend(_plot_covariance_mode_comparison(plt, model, out_dir))
            saved.extend(_plot_covariance_heatmap_comparison(plt, model, out_dir))
            saved.extend(_plot_active_position_phase(plt, model, out_dir, cfg))
            saved.extend(_plot_gaussian_phase_diagnostics(plt, model, out_dir))
            saved.extend(_plot_weight_gaussian_pca_diagnostics(plt, model, out_dir))
        # Core figures, always emitted.
        saved.extend(_plot_orientation_phase(plt, model, out_dir, cfg))
        saved.extend(_plot_std_ratio_calibration(plt, model, out_dir))
        saved.extend(_plot_coverage_summary(plt, model, out_dir))
        saved.extend(_write_coverage_summary(model, out_dir))

        # Active covariance position tube in time, kept as controller/debug plot.
        fig, axs = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
        fig.suptitle(f"Active ProDMP position tube in time - {arm} ({cfg.covariance_center})")
        idx_crop = np.searchsorted(model.time, model.tau_demo, side="right")
        for d in range(3):
            for j, y in enumerate(model.raw_trajectories):
                axs[d].plot(np.linspace(0.0, model.tau_demo, len(y)), y[:, d], color="gray", alpha=0.35, lw=0.8,
                            label="raw demos" if j == 0 and d == 0 else "")
            axs[d].plot(np.linspace(0.0, model.tau_demo, len(model.barycenter)), model.barycenter[:, d],
                        color="green", lw=1.5, ls="--", label="DBA" if d == 0 else "")
            std = np.sqrt(np.maximum(model.sigma_t[:idx_crop, d, d], 0.0))
            axs[d].plot(model.time[:idx_crop], model.mu_t[:idx_crop, d], color="red", lw=2,
                        label="mean" if d == 0 else "")
            axs[d].fill_between(model.time[:idx_crop], model.mu_t[:idx_crop, d] - 2 * std,
                                model.mu_t[:idx_crop, d] + 2 * std, color="blue", alpha=0.2,
                                label="±2σ" if d == 0 else "")
            axs[d].set_ylabel(f"{labels[d]} [m]")
            axs[d].grid(True, alpha=0.3)
        axs[0].legend(fontsize=8)
        axs[-1].set_xlabel("time [s]")
        fig.tight_layout()
        saved.extend(_save_report_figure(fig, os.path.join(out_dir, f"prodmp_bimanual_{arm}_tube_pos_active_time")))

        # Forcing validation for both modes.
        for mode_name, sigma_w in (("sample", model.sigma_w_sample_centered), ("dba", model.sigma_w_dba_centered)):
            mu_f, f_m, sigma_f = reconstruct_forcing(model, cfg, sigma_w)
            fig, axs = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
            fig.suptitle(f"Forcing validation - {arm} - {mode_name} covariance")
            for d in range(3):
                for m in range(f_m.shape[0]):
                    axs[d].plot(model.s_phase, f_m[m, :, d], color="gray", alpha=0.35, lw=0.8)
                axs[d].plot(model.s_phase, mu_f[:, d], color="red", lw=2)
                axs[d].fill_between(model.s_phase, mu_f[:, d] - 2 * sigma_f[:, d],
                                    mu_f[:, d] + 2 * sigma_f[:, d], color="blue", alpha=0.2)
                axs[d].grid(True, alpha=0.3)
                axs[d].set_ylabel(f"f {labels[d]}")
                _set_phase_axis(axs[d])
            fig.tight_layout()
            saved.extend(_save_report_figure(fig, os.path.join(out_dir, f"prodmp_bimanual_{arm}_forcing_{mode_name}")))

        # 3D spatial plot and HTML.
        fig = plt.figure(figsize=(9, 8))
        ax = fig.add_subplot(111, projection="3d")
        ax.set_title(f"3D spatial geometry - {arm}")
        if model.aligned_trajectories is not None:
            for j, y in enumerate(model.aligned_trajectories):
                ax.plot(y[:, 0], y[:, 1], y[:, 2], color="gray", alpha=0.5, label="aligned demos" if j == 0 else "")
        ax.plot(model.barycenter[:, 0], model.barycenter[:, 1], model.barycenter[:, 2],
                color="green", lw=2, ls="--", label="DBA")
        ax.plot(model.mu_t[:, 0], model.mu_t[:, 1], model.mu_t[:, 2], color="red", lw=2, label="mean")
        ax.scatter(*model.y0_nom, color="blue", s=60, label="start")
        ax.scatter(*model.g_nom, color="purple", s=60, label="goal")

        # Orientation arrows along the mean trajectory (if orientation DMP exists).
        # Each arrow shows the z-axis of the EE frame, giving a visual sense of
        # how tool orientation evolves along the motion.
        if model.mu_t_ori is not None and model.q0_nom is not None:
            from prodmp_extractor import rotvec_to_quaternion as _rv2q  # type: ignore
            n_arrows = min(12, max(4, len(model.mu_t) // 30))
            arrow_idxs = np.linspace(0, len(model.mu_t_ori) - 1, n_arrows).astype(int)
            arrow_len = 0.06
            for idx in arrow_idxs:
                pos_i = model.mu_t[min(idx, len(model.mu_t) - 1)]
                rv_i = model.mu_t_ori[idx]
                q_i = _rv2q(rv_i, model.q0_nom)
                # Convert quaternion to z-axis direction (the "tool" direction)
                # z_axis = R @ [0,0,1], where R is the rotation matrix from q
                x, y_q, z, w = q_i
                # Rotation matrix third column (z-axis in world frame):
                zx = 2.0 * (x * z + w * y_q)
                zy = 2.0 * (y_q * z - w * x)
                zz = 1.0 - 2.0 * (x * x + y_q * y_q)
                ax.quiver(pos_i[0], pos_i[1], pos_i[2],
                          zx * arrow_len, zy * arrow_len, zz * arrow_len,
                          color="red", alpha=0.8, arrow_length_ratio=0.3, linewidth=1.5)

        ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]"); ax.set_zlabel("Z [m]")
        ax.legend(fontsize=8)
        saved.extend(_save_report_figure(fig, os.path.join(out_dir, f"prodmp_bimanual_{arm}_spatial3d_aligned")))
        if not core_only:
            saved.extend(_save_3d_html(model, out_dir))

    # Both arms overlaid. Only meaningful for a multi-arm run: with --arm left
    # or --arm right this would duplicate that arm's own spatial3d figure.
    if len(models) > 1:
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")
        ax.set_title("Bimanual ProDMP mean trajectories")
        for arm, model in sorted(models.items()):
            ax.plot(model.mu_t[:, 0], model.mu_t[:, 1], model.mu_t[:, 2], lw=2.5, label=f"{arm} mean")
            ax.scatter(*model.g_nom, s=80, marker="*")
        ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]"); ax.set_zlabel("Z [m]")
        ax.legend()
        saved.extend(_save_report_figure(fig, os.path.join(out_dir, "prodmp_bimanual_combined_3d")))
        if not core_only:
            saved.extend(_save_combined_3d_html(models, out_dir))

    if show:
        plt.show()
    else:
        plt.close("all")
    return saved


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate/plot the ProDMP package for the bimanual task.")
    parser.add_argument("--config", default=_DEFAULT_YAML, help="Path to prodmp_params.yaml.")
    parser.add_argument("--data-dir", default=None,
                        help="Legacy data root. Defaults to package data/. Used only when --demo-dir or --out-dir are omitted.")
    parser.add_argument("--demo-dir", default=None,
                        help="Exact directory containing real demo CSVs. Overrides <data-dir>/bimanual_demos.")
    parser.add_argument("--out-dir", default=None,
                        help="Exact directory for .npz and plot outputs. Overrides <data-dir>/validation_output.")
    parser.add_argument("--no-synthetic", action="store_true",
                        help="Fail if no demo CSVs are found instead of generating synthetic demos.")
    parser.add_argument("--num-demos", type=int, default=6, help="Number of synthetic demos to generate when allowed.")
    parser.add_argument("--alpha-z", type=float, default=None)
    parser.add_argument("--alpha-s", type=float, default=None)
    parser.add_argument("--num-basis", type=int, default=None)
    parser.add_argument("--basis-width", type=float, default=None)
    parser.add_argument("--dt", type=float, default=None)
    parser.add_argument("--cov-shrinkage", type=float, default=None)
    parser.add_argument("--cov-floor", type=float, default=None)
    parser.add_argument("--ridge-reg", type=float, default=None,
                        help="Position-space least-squares tie-breaker (the only weight-fitting "
                             "regularisation). Defaults to the value in the YAML config.")
    parser.add_argument("--arm", default="both", choices=["left", "right", "both"],
                        help="Which arm(s) to validate. Single-arm runs need demos for that arm only.")
    parser.add_argument("--model", default=None,
                        help="Validate an EXISTING model .npz (e.g. data/<arm>/prodmp_extracted_data_<arm>.npz) "
                             "instead of retraining from demonstrations. Requires a single --arm.")
    parser.add_argument("--core-plots-only", action="store_true",
                        help="Emit only the six plots needed for routine validation, skipping the "
                             "secondary covariance-mode/Gaussianity/phase-duplicate figures.")
    parser.add_argument("--covariance-center", default=None, choices=["sample", "dba", "both"],
                        help="Active covariance mode for saved sigma_w; plots always compare sample vs DBA.")
    parser.add_argument("--settle", type=float, default=None)
    parser.add_argument("--s-floor", type=float, default=None)
    parser.add_argument("--jobs", type=int, default=None)
    parser.add_argument("--dtw-window", type=int, default=None)
    parser.add_argument("--trim-dwell", action="store_true",
                        help="Trim the leading static dwell segment per demo before "
                             "DTW/DBA/derivatives (default from YAML, true unless overridden).")
    parser.add_argument("--no-trim-dwell", action="store_true",
                        help="Disable dwell trimming (use the raw, untrimmed demos), "
                             "useful for an A/B comparison against --trim-dwell.")
    parser.add_argument("--dwell-speed-threshold", type=float, default=None,
                        help="Cartesian speed [m/s] above which a demo is considered moving.")
    parser.add_argument("--dwell-min-hold", type=float, default=None,
                        help="Seconds speed must stay above threshold to count as real onset.")
    parser.add_argument("--regenerate", action="store_true", help="Force regeneration of synthetic demos when synthetic generation is allowed.")
    parser.add_argument("--plot", action="store_true", help="Render diagnostic figures.")
    parser.add_argument("--show", action="store_true", help="Display figures interactively; implies --plot.")
    args = parser.parse_args(argv)

    cfg = config_from_yaml_and_args(args)
    cfg.arms = ARMS if args.arm == "both" else (args.arm,)
    cfg.model_path = args.model
    cfg.core_plots_only = bool(args.core_plots_only)
    if cfg.model_path and len(cfg.arms) != 1:
        print("ERROR: --model validates one saved file, so it needs --arm left or --arm right.")
        return 1
    data_dir = os.path.abspath(cfg.data_dir)
    demo_dir = os.path.abspath(cfg.demo_dir) if cfg.demo_dir else os.path.join(data_dir, "bimanual_demos")
    out_dir = os.path.abspath(cfg.out_dir) if cfg.out_dir else os.path.join(data_dir, "validation_output")

    print("=" * 78)
    print("ProDMP BIMANUAL VALIDATION")
    print("=" * 78)
    print(f"Config file              : {args.config}")
    print(f"data_dir                 : {data_dir}")
    print(f"demo_dir                 : {demo_dir}")
    print(f"out_dir                  : {out_dir}")
    print(f"synthetic fallback       : {'disabled' if args.no_synthetic else 'enabled'}")
    print(f"alpha_z/alpha_s          : {cfg.alpha_z} / {cfg.alpha_s}")
    print(f"num_basis/basis_width    : {cfg.num_basis} / {cfg.overlap}")
    print(f"dt                       : {cfg.dt}")
    print(f"cov_shrinkage/cov_floor  : {cfg.cov_shrinkage} / {cfg.cov_floor}")
    print(f"ridge_reg                : {cfg.ridge_reg:g}")
    print(f"arms                     : {', '.join(cfg.arms)}")
    print(f"source                   : {'saved model ' + cfg.model_path if cfg.model_path else 'retrain from demonstrations'}")
    print(f"active covariance_center : {cfg.covariance_center} (plots compare sample vs DBA)")
    print(f"trim_dwell               : {cfg.trim_dwell} "
          f"(speed_threshold={cfg.dwell_speed_threshold} m/s, min_hold={cfg.dwell_min_hold} s)")

    if cfg.model_path:
        arm = cfg.arms[0]
        print(f"\n[1/3] Loading saved model for '{arm}' (no retraining)...")
        model_file = os.path.abspath(os.path.expanduser(cfg.model_path))
        if not os.path.exists(model_file):
            print(f"ERROR: model file not found: {model_file}")
            return 1
        models = {arm: load_arm_model(model_file, arm)}
        print(f"      {model_file}")
        print("\n[2/3] Evaluating Cartesian mean and BOTH covariance modes...")
        models[arm] = evaluate_model(models[arm], cfg)
        failures = validate_model(models[arm], cfg)
        print("\n" + "-" * 78)
        print("VALIDATION SUMMARY")
        print("-" * 78)
        summarise(models[arm])
        if args.plot or args.show:
            print("\n[3/3] Rendering diagnostic figures:")
            for path in plot_models(models, out_dir, cfg, show=args.show):
                print(f"      {path}")
        print("\n" + "=" * 78)
        if failures:
            print("RESULT: FAILED")
            for failure in failures:
                print(f"  - {failure}")
            print("=" * 78)
            return 1
        print("RESULT: PASSED - saved model produces valid mu_t and Sigma_t.")
        print("=" * 78)
        return 0

    existing = sorted(glob.glob(os.path.join(demo_dir, "*.csv")))
    if args.regenerate and args.no_synthetic:
        print("ERROR: --regenerate requests synthetic data, but --no-synthetic disables synthetic generation.")
        return 1
    if args.regenerate or not existing:
        if args.no_synthetic:
            print(f"ERROR: no demo CSVs found in {demo_dir} and --no-synthetic was set.")
            print("       Pass --demo-dir pointing to your real CSV directory, or remove --no-synthetic for mock data.")
            return 1
        print(f"\n[1/3] Generating {args.num_demos} synthetic bimanual demonstrations...")
        demos, taus = generate_bimanual_dataset(num_demos=args.num_demos, dt=cfg.dt)
        written = write_demo_csvs(demos, demo_dir)
        print(f"      Wrote {len(written)} CSV files to {demo_dir}")

    print("\n[1/3] Loading demonstration trajectories...")
    demos, taus = load_demo_csvs(demo_dir)
    # The arm-isolated loader counts the MINIMUM across arms, so a single-arm
    # folder used to report 0 and abort even after listing its demos. Tell it
    # which arms this run actually needs.
    if hasattr(demos, "arms"):
        demos.arms = cfg.arms
    print(f"      Loaded {len(demos)} demonstrations from {demo_dir}")
    if len(demos) < 3:
        print(f"ERROR: validation requires at least 3 demonstrations, found {len(demos)}.")
        return 1

    print("\n[2/3] Training ProDMP independently per arm...")
    models: Dict[str, ArmModel] = {}
    for arm in cfg.arms:
        print(f"      --- {arm} ---")
        models[arm] = train_arm(arm, demos, taus, cfg)

    print("\n[3/3] Evaluating Cartesian mean and BOTH covariance modes...")
    failures: List[str] = []
    for arm in cfg.arms:
        models[arm] = evaluate_model(models[arm], cfg)
        failures.extend(validate_model(models[arm], cfg))

    print("\n" + "-" * 78)
    print("VALIDATION SUMMARY")
    print("-" * 78)
    for arm in cfg.arms:
        summarise(models[arm])

    print("\nSaving validated models:")
    for arm in cfg.arms:
        print(f"      {save_model(models[arm], out_dir)}")

    if args.plot or args.show:
        print("\nRendering diagnostic figures:")
        for path in plot_models(models, out_dir, cfg, show=args.show):
            print(f"      {path}")

    print("\n" + "=" * 78)
    if failures:
        print("RESULT: FAILED")
        for failure in failures:
            print(f"  - {failure}")
        print("=" * 78)
        return 1
    print("RESULT: PASSED - ProDMP outputs valid mu_t and Sigma_t for both covariance modes.")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
