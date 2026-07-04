#!/usr/bin/env python3
"""
validate_bimanual_prodmp.py

Standalone validation/plotting script for the ProDMP extraction pipeline.

The script now loads its default hyper-parameters from
``prodmp_processing/config/prodmp_params.yaml`` so the validation plots match the
ROS extractor/reference-generator configuration. Command-line arguments override
YAML values only when explicitly provided.

Validation flow per arm:
  1. load demonstrations;
  2. train ProDMPExtractor: DBA mean -> mu_w, DTW-aligned padded demos -> Sigma_w;
  3. roll out the mean and Monte-Carlo samples;
  4. save .npz outputs and optional diagnostic figures.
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
    from prodmp_extractor import ProDMPExtractor  # type: ignore
    from prodmp_core import ProDMP as CoreProDMP, ProDMPConfig as CoreConfig, required_settle_time  # type: ignore
except Exception as exc:  # pragma: no cover
    raise ImportError(f"Could not import ProDMP modules from {_PKG_MODULE_DIR}: {exc}") from exc

ARMS: Tuple[str, str] = ("left", "right")
CSV_HEADER: List[str] = ["time", "left_x", "left_y", "left_z", "right_x", "right_y", "right_z"]


@dataclass
class ValidationConfig:
    alpha_z: float = 30.0
    alpha_s: float = 1.5
    num_basis: int = 200
    overlap: float = 1.0
    dt: float = 0.1
    solver: str = "lwr"
    cov_shrinkage: float = 0.1
    cov_floor: float = 1e-8
    settle: float = -1.0
    s_floor: float = 1e-4
    mc_samples: int = 200
    n_jobs: int = 1
    dtw_window: int = 0
    data_dir: str = os.path.join(_PKG_ROOT, "data")


@dataclass
class ArmModel:
    arm: str
    mu_w: np.ndarray
    sigma_w: np.ndarray
    barycenter: np.ndarray
    tau_avg: float
    tau_demo: float
    y0_nom: np.ndarray
    g_nom: np.ndarray
    raw_weights: np.ndarray
    s_phase: np.ndarray
    raw_trajectories: List[np.ndarray]
    time: np.ndarray = field(default=None)
    mu_t: np.ndarray = field(default=None)
    mu_dot_t: np.ndarray = field(default=None)
    sigma_t: np.ndarray = field(default=None)
    sigma_dot_t: np.ndarray = field(default=None)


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
        solver=str(params.get("solver", ValidationConfig.solver)),
        cov_shrinkage=_as_float(params, "cov_shrinkage", ValidationConfig.cov_shrinkage),
        cov_floor=_as_float(params, "cov_floor", ValidationConfig.cov_floor),
        settle=_as_float(params, "settle_time", ValidationConfig.settle),
        s_floor=_as_float(params, "s_floor", ValidationConfig.s_floor),
        n_jobs=_as_int(params, "n_jobs", ValidationConfig.n_jobs),
        dtw_window=_as_int(params, "dtw_window", ValidationConfig.dtw_window),
        data_dir=str(params.get("data_dir", ValidationConfig.data_dir)),
    )

    # CLI overrides only when explicitly supplied.
    for attr, value in {
        "alpha_z": args.alpha_z,
        "alpha_s": args.alpha_s,
        "num_basis": args.num_basis,
        "overlap": args.basis_width,
        "dt": args.dt,
        "solver": args.solver,
        "cov_shrinkage": args.cov_shrinkage,
        "cov_floor": args.cov_floor,
        "settle": args.settle,
        "s_floor": args.s_floor,
        "mc_samples": args.mc_samples,
        "n_jobs": args.jobs,
        "dtw_window": args.dtw_window,
        "data_dir": args.data_dir,
    }.items():
        if value is not None:
            setattr(cfg, attr, value)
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

        # Left: approach and hold.
        left_goal_i = left_goal + rng.normal(0.0, 0.004, 3)
        approach = np.clip(phase / 0.3, 0.0, 1.0)
        smooth = 0.5 * (1.0 - np.cos(np.pi * approach))
        left = left_start + smooth[:, None] * (left_goal_i - left_start)
        left += rng.normal(0.0, 0.0015, left.shape)

        # Right: reach with bounded shape variability that vanishes at endpoints.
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
        demos.append({"time": t, "left": left, "right": right})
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
    extractor = ProDMPExtractor(alpha_z=cfg.alpha_z, alpha_s=cfg.alpha_s, dt=cfg.dt,
                                solver=cfg.solver, cov_shrinkage=cfg.cov_shrinkage,
                                cov_floor=cfg.cov_floor)
    cleaned = extractor.preprocess_dataset(dataset)
    barycenter, tau_demo = extractor.run_dba(cleaned, taus, max_iter=20, epsilon=1e-5,
                                             dtw_window=(cfg.dtw_window or None), n_jobs=cfg.n_jobs)
    mu_w, s_phase, _, _, tau_padded = extractor.extract_mean_weight_dba(
        barycenter, tau_demo, cfg.num_basis, cfg.overlap)
    sigma_w, raw_weights = extractor.extract_covariance_raw_data(
        cleaned, taus, barycenter, mu_w, cfg.num_basis, cfg.overlap)
    return ArmModel(
        arm=arm, mu_w=mu_w, sigma_w=sigma_w, barycenter=barycenter,
        tau_avg=float(tau_padded), tau_demo=float(tau_demo),
        y0_nom=barycenter[0].copy(), g_nom=barycenter[-1].copy(),
        raw_weights=raw_weights, s_phase=s_phase,
        raw_trajectories=[y.copy() for _, y in cleaned],
    )


def sample_weights(mu_w: np.ndarray, sigma_w: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    sample = np.zeros_like(mu_w)
    for d in range(mu_w.shape[0]):
        cov = 0.5 * (sigma_w[d] + sigma_w[d].T) + np.eye(sigma_w.shape[-1]) * 1e-9
        sample[d] = rng.multivariate_normal(mu_w[d], cov)
    return sample


def evaluate_model(model: ArmModel, cfg: ValidationConfig, seed: int = 7) -> ArmModel:
    settle = cfg.settle if cfg.settle >= 0.0 else required_settle_time(cfg.alpha_s, model.tau_avg, cfg.s_floor)
    n_steps = int((model.tau_avg + settle) / cfg.dt) + 1
    core = _core(cfg)
    time, mu_t, mu_dot_t = core.rollout(model.mu_w, model.tau_avg, model.y0_nom, model.g_nom,
                                        y0_d=model.y0_nom, g_d=model.g_nom, n_steps=n_steps)
    rng = np.random.default_rng(seed)
    pos_samples = np.zeros((cfg.mc_samples, n_steps, 3))
    vel_samples = np.zeros((cfg.mc_samples, n_steps, 3))
    for k in range(cfg.mc_samples):
        w = sample_weights(model.mu_w, model.sigma_w, rng)
        _, p, v = core.rollout(w, model.tau_avg, model.y0_nom, model.g_nom,
                               y0_d=model.y0_nom, g_d=model.g_nom, n_steps=n_steps)
        pos_samples[k] = p
        vel_samples[k] = v
    sigma_t = np.zeros((n_steps, 3, 3))
    sigma_dot_t = np.zeros((n_steps, 3, 3))
    for i in range(n_steps):
        sigma_t[i] = np.cov(pos_samples[:, i, :], rowvar=False)
        sigma_dot_t[i] = np.cov(vel_samples[:, i, :], rowvar=False)
    model.time, model.mu_t, model.mu_dot_t = time, mu_t, mu_dot_t
    model.sigma_t, model.sigma_dot_t = sigma_t, sigma_dot_t
    return model


def validate_model(model: ArmModel, cfg: ValidationConfig) -> List[str]:
    failures = []
    if model.mu_w.shape != (3, cfg.num_basis):
        failures.append(f"[{model.arm}] mu_w shape {model.mu_w.shape} != (3,{cfg.num_basis})")
    if model.sigma_w.shape != (3, cfg.num_basis, cfg.num_basis):
        failures.append(f"[{model.arm}] sigma_w shape {model.sigma_w.shape} invalid")
    for d in range(3):
        eig = np.linalg.eigvalsh(0.5 * (model.sigma_w[d] + model.sigma_w[d].T))
        if np.min(eig) < -1e-6:
            failures.append(f"[{model.arm}] sigma_w[{d}] is not PSD")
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
    np.savez_compressed(path, arm=model.arm, mu_w=model.mu_w, sigma_w=model.sigma_w,
                        barycenter=model.barycenter, tau_avg=model.tau_avg,
                        tau_demo=model.tau_demo, y0_nom=model.y0_nom, g_nom=model.g_nom,
                        time=model.time, mu_t=model.mu_t, mu_dot_t=model.mu_dot_t,
                        sigma_t=model.sigma_t, sigma_dot_t=model.sigma_dot_t,
                        raw_weights=model.raw_weights, s_phase=model.s_phase)
    return path


def summarise(model: ArmModel) -> None:
    pos_std = np.sqrt(np.maximum(np.trace(model.sigma_t, axis1=1, axis2=2), 0.0))
    vel_std = np.sqrt(np.maximum(np.trace(model.sigma_dot_t, axis1=1, axis2=2), 0.0))
    print(f"  Arm '{model.arm}':")
    print(f"    tau_demo / tau_padded : {model.tau_demo:.3f} / {model.tau_avg:.3f} s")
    print(f"    start / goal          : {np.round(model.y0_nom,4).tolist()} -> {np.round(model.g_nom,4).tolist()}")
    print(f"    max position 1-sigma : {np.max(pos_std)*1000:.2f} mm")
    print(f"    max velocity 1-sigma : {np.max(vel_std)*1000:.2f} mm/s")
    print(f"    final error          : {np.linalg.norm(model.mu_t[-1]-model.g_nom)*1000:.2f} mm")


def reconstruct_forcing(model: ArmModel, cfg: ValidationConfig):
    core = _core(cfg)
    Psi = core.basis(model.s_phase)
    mu_f = Psi @ model.mu_w.T
    f_m = np.stack([Psi @ model.raw_weights[m].T for m in range(model.raw_weights.shape[0])], axis=0)
    sigma_f = np.zeros((len(model.s_phase), 3))
    for d in range(3):
        var = np.einsum("nk,kl,nl->n", Psi, model.sigma_w[d], Psi)
        sigma_f[:, d] = np.sqrt(np.clip(var, 0.0, None))
    return mu_f, f_m, sigma_f


def plot_models(models: Dict[str, ArmModel], out_dir: str, cfg: ValidationConfig, show: bool = False) -> List[str]:
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    os.makedirs(out_dir, exist_ok=True)
    saved = []
    labels = ["X", "Y", "Z"]
    for arm, model in sorted(models.items()):
        # Position tube.
        fig, axs = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
        fig.suptitle(f"ProDMP position tube - {arm}")
        idx_crop = np.searchsorted(model.time, model.tau_demo, side="right")
        for d in range(3):
            for j, y in enumerate(model.raw_trajectories):
                axs[d].plot(np.linspace(0.0, model.tau_demo, len(y)), y[:, d], color="gray", alpha=0.35, lw=0.8,
                            label="demos" if j == 0 and d == 0 else "")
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
        path = os.path.join(out_dir, f"prodmp_bimanual_{arm}_tube_pos.png")
        fig.savefig(path, dpi=120); saved.append(path)

        # Forcing validation.
        mu_f, f_m, sigma_f = reconstruct_forcing(model, cfg)
        fig, axs = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
        fig.suptitle(f"Forcing validation - {arm}")
        for d in range(3):
            for m in range(f_m.shape[0]):
                axs[d].plot(model.s_phase, f_m[m, :, d], color="gray", alpha=0.35, lw=0.8)
            axs[d].plot(model.s_phase, mu_f[:, d], color="red", lw=2)
            axs[d].fill_between(model.s_phase, mu_f[:, d] - 2 * sigma_f[:, d],
                                mu_f[:, d] + 2 * sigma_f[:, d], color="blue", alpha=0.2)
            axs[d].invert_xaxis(); axs[d].grid(True, alpha=0.3); axs[d].set_ylabel(f"f {labels[d]}")
        axs[-1].set_xlabel("phase s")
        fig.tight_layout()
        path = os.path.join(out_dir, f"prodmp_bimanual_{arm}_forcing.png")
        fig.savefig(path, dpi=120); saved.append(path)

        # Covariance heatmap.
        fig, axs = plt.subplots(1, 3, figsize=(16, 5))
        fig.suptitle(f"Weight covariance Sigma_w - {arm}")
        for d in range(3):
            im = axs[d].imshow(model.sigma_w[d], cmap="viridis", origin="upper", aspect="auto")
            axs[d].set_title(labels[d]); axs[d].set_xlabel("basis j")
            if d == 0:
                axs[d].set_ylabel("basis i")
            fig.colorbar(im, ax=axs[d], fraction=0.046)
        fig.tight_layout()
        path = os.path.join(out_dir, f"prodmp_bimanual_{arm}_covariance.png")
        fig.savefig(path, dpi=120); saved.append(path)

        # 3D spatial.
        fig = plt.figure(figsize=(9, 8))
        ax = fig.add_subplot(111, projection="3d")
        ax.set_title(f"3D spatial geometry - {arm}")
        for j, y in enumerate(model.raw_trajectories):
            ax.plot(y[:, 0], y[:, 1], y[:, 2], color="gray", alpha=0.5, label="demos" if j == 0 else "")
        ax.plot(model.barycenter[:, 0], model.barycenter[:, 1], model.barycenter[:, 2],
                color="green", lw=2, ls="--", label="DBA")
        ax.plot(model.mu_t[:, 0], model.mu_t[:, 1], model.mu_t[:, 2], color="red", lw=2, label="mean")
        ax.scatter(*model.y0_nom, color="blue", s=60, label="start")
        ax.scatter(*model.g_nom, color="purple", s=60, label="goal")
        ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]"); ax.set_zlabel("Z [m]")
        ax.legend(fontsize=8)
        path = os.path.join(out_dir, f"prodmp_bimanual_{arm}_spatial3d.png")
        fig.savefig(path, dpi=120); saved.append(path)

    # Combined bimanual view.
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_title("Bimanual ProDMP mean trajectories")
    for arm, model in sorted(models.items()):
        ax.plot(model.mu_t[:, 0], model.mu_t[:, 1], model.mu_t[:, 2], lw=2.5, label=f"{arm} mean")
        ax.scatter(*model.g_nom, s=80, marker="*")
    ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]"); ax.set_zlabel("Z [m]")
    ax.legend()
    path = os.path.join(out_dir, "prodmp_bimanual_combined_3d.png")
    fig.savefig(path, dpi=120); saved.append(path)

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
    parser.add_argument("--data-dir", default=None, help="Directory holding demo CSVs and validation outputs.")
    parser.add_argument("--num-demos", type=int, default=6, help="Number of synthetic demos to generate.")
    parser.add_argument("--alpha-z", type=float, default=None)
    parser.add_argument("--alpha-s", type=float, default=None)
    parser.add_argument("--num-basis", type=int, default=None)
    parser.add_argument("--basis-width", type=float, default=None)
    parser.add_argument("--dt", type=float, default=None)
    parser.add_argument("--solver", default=None, choices=["lwr", "ridge"])
    parser.add_argument("--cov-shrinkage", type=float, default=None)
    parser.add_argument("--cov-floor", type=float, default=None)
    parser.add_argument("--settle", type=float, default=None)
    parser.add_argument("--s-floor", type=float, default=None)
    parser.add_argument("--mc-samples", type=int, default=None)
    parser.add_argument("--jobs", type=int, default=None)
    parser.add_argument("--dtw-window", type=int, default=None)
    parser.add_argument("--regenerate", action="store_true", help="Force regeneration of synthetic demos.")
    parser.add_argument("--plot", action="store_true", help="Render diagnostic figures.")
    parser.add_argument("--show", action="store_true", help="Display figures interactively; implies --plot.")
    args = parser.parse_args(argv)

    cfg = config_from_yaml_and_args(args)
    data_dir = os.path.abspath(cfg.data_dir)
    demo_dir = os.path.join(data_dir, "bimanual_demos")
    out_dir = os.path.join(data_dir, "validation_output")

    print("=" * 78)
    print("ProDMP BIMANUAL VALIDATION")
    print("=" * 78)
    print(f"Config file              : {args.config}")
    print(f"data_dir                 : {data_dir}")
    print(f"alpha_z/alpha_s          : {cfg.alpha_z} / {cfg.alpha_s}")
    print(f"num_basis/basis_width    : {cfg.num_basis} / {cfg.overlap}")
    print(f"dt / solver              : {cfg.dt} / {cfg.solver}")
    print(f"cov_shrinkage/cov_floor  : {cfg.cov_shrinkage} / {cfg.cov_floor}")

    existing = sorted(glob.glob(os.path.join(demo_dir, "*.csv")))
    if args.regenerate or not existing:
        print(f"\n[1/3] Generating {args.num_demos} synthetic bimanual demonstrations...")
        demos, taus = generate_bimanual_dataset(num_demos=args.num_demos, dt=cfg.dt)
        written = write_demo_csvs(demos, demo_dir)
        print(f"      Wrote {len(written)} CSV files to {demo_dir}")

    print("\n[1/3] Loading demonstration trajectories...")
    demos, taus = load_demo_csvs(demo_dir)
    print(f"      Loaded {len(demos)} demonstrations from {demo_dir}")
    if len(demos) < 3:
        print(f"ERROR: validation requires at least 3 demonstrations, found {len(demos)}.")
        return 1

    print("\n[2/3] Training ProDMP independently per arm...")
    models: Dict[str, ArmModel] = {}
    for arm in ARMS:
        print(f"      --- {arm} ---")
        models[arm] = train_arm(arm, demos, taus, cfg)

    print("\n[3/3] Evaluating Cartesian mean and covariance...")
    failures: List[str] = []
    for arm in ARMS:
        models[arm] = evaluate_model(models[arm], cfg)
        failures.extend(validate_model(models[arm], cfg))

    print("\n" + "-" * 78)
    print("VALIDATION SUMMARY")
    print("-" * 78)
    for arm in ARMS:
        summarise(models[arm])

    print("\nSaving validated models:")
    for arm in ARMS:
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
    print("RESULT: PASSED - ProDMP outputs valid mu_t and Sigma_t for both arms.")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
