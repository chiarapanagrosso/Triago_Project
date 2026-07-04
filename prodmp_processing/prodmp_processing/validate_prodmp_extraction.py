#!/usr/bin/env python3
"""Offline validation plots for the extracted ProDMP model.

This script validates the statistical model saved by extractor_node:
  * nominal rollout vs DBA barycenter;
  * raw/DTW-aligned demonstrations vs learned mean;
  * +/- sigma covariance tube derived from Sigma_w;
  * empirical coverage of aligned demonstrations inside the tube.

It is intentionally offline and deterministic, so it can be run after every
extraction before sending the reference to the QP controller.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np

try:
    from prodmp_processing.prodmp_core import ProDMP, ProDMPConfig
    from prodmp_processing.prodmp_extractor import ProDMPExtractor
except ImportError:  # pragma: no cover - standalone execution fallback
    from prodmp_core import ProDMP, ProDMPConfig
    from prodmp_extractor import ProDMPExtractor


def _as_object_list(arr) -> list:
    """Convert npz object arrays back to a Python list of ndarrays."""
    if arr is None:
        return []
    return [np.asarray(x, dtype=float) for x in arr]


def _load_model(path: str) -> Dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    required = ["barycenter", "tau_avg", "y0_nom", "g_nom", "mu_w", "sigma_w"]
    missing = [k for k in required if k not in data.files]
    if missing:
        raise KeyError(f"Model file {path} is missing required keys: {missing}")
    return {k: data[k] for k in data.files}


def _aligned_padded_demos(model: Dict[str, np.ndarray], extractor: ProDMPExtractor) -> Tuple[list, float]:
    """Return demos aligned to the barycenter and padded like extraction did."""
    if "raw_y" not in model.files if hasattr(model, "files") else False:
        return [], float(model["tau_avg"])

    raw_y = _as_object_list(model.get("raw_y"))
    if not raw_y:
        return [], float(model["tau_avg"])

    barycenter = np.asarray(model["barycenter"], dtype=float)
    if "taus" in model:
        tau_unpadded = float(np.mean(np.asarray(model["taus"], dtype=float)))
    else:
        # Fallback: the saved tau is padded. This is only used for plotting if the
        # original taus were not stored.
        tau_unpadded = float(model["tau_avg"])

    aligned = []
    for y in raw_y:
        y_aligned = extractor._align_demo_to_reference(y, barycenter)
        y_padded, _tau_padded, _ = extractor._pad_trajectory(y_aligned, tau_unpadded, extractor.dt)
        aligned.append(y_padded)
    return aligned, tau_unpadded


def _trajectory_distribution(core: ProDMP, mu_w: np.ndarray, sigma_w: np.ndarray,
                             y0: np.ndarray, g: np.ndarray, tau: float,
                             n_steps: int):
    t, mu_t, sigma_t = core.trajectory_distribution(
        mu_w, sigma_w, y0, g, tau, n_steps=n_steps, settle=0.0)
    std_t = np.sqrt(np.clip(np.stack([sigma_t[:, i, i] for i in range(3)], axis=1), 0.0, None))
    return t, mu_t, std_t


def _coverage(aligned_demos: list, mu_t: np.ndarray, std_t: np.ndarray, eps: float = 1e-12) -> Dict[str, np.ndarray]:
    if not aligned_demos:
        return {}
    n = min(len(mu_t), *(len(d) for d in aligned_demos))
    demos = np.stack([d[:n] for d in aligned_demos], axis=0)  # M,N,3
    z = np.abs(demos - mu_t[:n][None, :, :]) / (std_t[:n][None, :, :] + eps)
    return {
        "inside_1sigma": np.mean(z <= 1.0, axis=(0, 1)),
        "inside_2sigma": np.mean(z <= 2.0, axis=(0, 1)),
        "inside_3sigma": np.mean(z <= 3.0, axis=(0, 1)),
        "rmse_aligned_to_mean": np.sqrt(np.mean((demos - mu_t[:n][None, :, :]) ** 2, axis=(0, 1))),
    }


def main(args=None):
    parser = argparse.ArgumentParser(description="Validate and plot an extracted ProDMP model.")
    parser.add_argument("--model", required=True, help="Path to prodmp_extracted_data_<arm>.npz")
    parser.add_argument("--out-dir", default=None, help="Directory for PNG plots and summary text")
    parser.add_argument("--alpha-z", type=float, default=30.0)
    parser.add_argument("--alpha-s", type=float, default=1.5)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--basis-width", type=float, default=1.0)
    parser.add_argument("--sigma-scale", type=float, default=2.0)
    opts = parser.parse_args(args=args)

    model_path = Path(opts.model).expanduser().resolve()
    out_dir = Path(opts.out_dir).expanduser().resolve() if opts.out_dir else model_path.with_suffix("")
    out_dir.mkdir(parents=True, exist_ok=True)

    model = _load_model(str(model_path))
    barycenter = np.asarray(model["barycenter"], dtype=float)
    mu_w = np.asarray(model["mu_w"], dtype=float)
    sigma_w = np.asarray(model["sigma_w"], dtype=float)
    tau = float(model["tau_avg"])
    y0 = np.asarray(model["y0_nom"], dtype=float)
    g = np.asarray(model["g_nom"], dtype=float)

    core = ProDMP(ProDMPConfig(alpha_z=opts.alpha_z, alpha_s=opts.alpha_s,
                               num_basis=mu_w.shape[1], basis_width=opts.basis_width,
                               dt=opts.dt))
    n_steps = int(tau / opts.dt) + 1
    t, rollout, vel = core.rollout(mu_w, tau, y0, g, y0_d=y0, g_d=g, n_steps=n_steps, settle=0.0)
    t_dist, mu_t, std_t = _trajectory_distribution(core, mu_w, sigma_w, y0, g, tau, n_steps)

    extractor = ProDMPExtractor(alpha_z=opts.alpha_z, alpha_s=opts.alpha_s, dt=opts.dt)
    aligned_demos, tau_unpadded = _aligned_padded_demos(model, extractor)
    coverage = _coverage(aligned_demos, mu_t, std_t)

    # Barycenter comparison uses the unpadded motion segment length.
    n_motion = min(len(barycenter), len(rollout))
    rmse_bary = np.sqrt(np.mean((rollout[:n_motion] - barycenter[:n_motion]) ** 2, axis=0))
    final_err = np.linalg.norm(rollout[n_motion - 1] - barycenter[n_motion - 1])
    terminal_speed = np.linalg.norm(vel[-1])

    # --- Plot 1: 3D geometry ---
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    for demo in aligned_demos:
        ax.plot(demo[:, 0], demo[:, 1], demo[:, 2], linewidth=0.8, alpha=0.35)
    ax.plot(barycenter[:, 0], barycenter[:, 1], barycenter[:, 2], linewidth=2.0, label="DBA barycenter")
    ax.plot(rollout[:, 0], rollout[:, 1], rollout[:, 2], linestyle="--", linewidth=2.0, label="mu_w rollout")
    ax.scatter([y0[0]], [y0[1]], [y0[2]], marker="o", s=50, label="start")
    ax.scatter([g[0]], [g[1]], [g[2]], marker="x", s=70, label="goal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_title("ProDMP nominal reproduction")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "01_nominal_reproduction_3d.png", dpi=180)
    plt.close(fig)

    # --- Plot 2: axes with covariance bands ---
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    names = ["x", "y", "z"]
    k = opts.sigma_scale
    for d, ax in enumerate(axes):
        for demo in aligned_demos:
            ax.plot(t_dist[:len(demo)], demo[:, d], linewidth=0.7, alpha=0.25)
        lo = mu_t[:, d] - k * std_t[:, d]
        hi = mu_t[:, d] + k * std_t[:, d]
        ax.fill_between(t_dist, lo, hi, alpha=0.25, label=f"±{k:g}σ")
        ax.plot(t_dist, mu_t[:, d], linewidth=2.0, label="mean")
        ax.plot(np.linspace(0.0, tau_unpadded, len(barycenter)), barycenter[:, d], linestyle="--", label="DBA barycenter")
        ax.set_ylabel(f"{names[d]} [m]")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")
    axes[-1].set_xlabel("time [s]")
    fig.suptitle("Aligned demonstrations vs learned ProDMP covariance tube")
    fig.tight_layout()
    fig.savefig(out_dir / "02_axes_covariance_tube.png", dpi=180)
    plt.close(fig)

    # --- Plot 3: standard deviation over time ---
    fig, ax = plt.subplots(figsize=(10, 5))
    for d, name in enumerate(names):
        ax.plot(t_dist, std_t[:, d], label=f"σ_{name}")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("position std [m]")
    ax.set_title("Position uncertainty induced by Sigma_w")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "03_position_std.png", dpi=180)
    plt.close(fig)

    # --- Summary ---
    lines = [
        f"model: {model_path}",
        f"tau_saved_padded: {tau:.6f} s",
        f"tau_unpadded_mean_from_demos: {tau_unpadded:.6f} s",
        f"num_basis: {mu_w.shape[1]}",
        f"num_aligned_demos: {len(aligned_demos)}",
        f"barycenter_rmse_xyz_m: {rmse_bary.tolist()}",
        f"barycenter_final_error_m: {final_err:.6e}",
        f"terminal_speed_after_padded_rollout_mps: {terminal_speed:.6e}",
    ]
    if coverage:
        for key, value in coverage.items():
            lines.append(f"{key}: {value.tolist()}")
    summary_path = out_dir / "validation_summary.txt"
    summary_path.write_text("\n".join(lines) + "\n")

    print("\n".join(lines))
    print(f"\nSaved plots to: {out_dir}")


if __name__ == "__main__":
    main()
