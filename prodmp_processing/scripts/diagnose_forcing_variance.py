#!/usr/bin/env python3
"""Diagnose where ProDMP forcing variance leakage enters the pipeline.

This script is intended to be run AFTER validate_bimanual_prodmp.py has saved a
model .npz file, for example:

  python3 prodmp_processing/scripts/validate_bimanual_prodmp.py \
    --plot --no-synthetic --demo-dir /path/to/demo_csvs \
    --out-dir /tmp/prodmp_validation --covariance-center both

  python3 prodmp_processing/scripts/diagnose_forcing_variance.py \
    --model /tmp/prodmp_validation/prodmp_bimanual_right.npz \
    --out-dir /tmp/prodmp_validation

The diagnostic compares three forcing standard deviations over canonical phase:

  1. raw inverse-dynamics demo std:
       std of f_i(s) recomputed from DTW-aligned trajectories before fitting;
  2. fitted-demo forcing std:
       std of Psi(s) @ w_i from the fitted per-demo weights saved in the model;
  3. Gaussian weight forcing std:
       sqrt(Psi(s) Sigma_w Psi(s)^T) induced by the ProDMP covariance.

Interpretation:

  raw large, fitted large, Gaussian large  -> derivative/inverse-dynamics noise;
  raw small, fitted large                 -> weight fitting / basis issue;
  fitted small, Gaussian large            -> covariance/Gaussian modelling issue.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Tuple

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PKG_ROOT = os.path.normpath(os.path.join(_THIS_DIR, ".."))
_PKG_MODULE_DIR = os.path.join(_PKG_ROOT, "prodmp_processing")
if _PKG_MODULE_DIR not in sys.path:
    sys.path.insert(0, _PKG_MODULE_DIR)

try:
    from prodmp_core import ProDMP as CoreProDMP, ProDMPConfig as CoreConfig, compute_rotation_matrix  # type: ignore
except Exception as exc:  # pragma: no cover
    raise ImportError(f"Could not import ProDMP modules from {_PKG_MODULE_DIR}: {exc}") from exc

try:
    from scipy.interpolate import UnivariateSpline
    from scipy.signal import butter, filtfilt
except Exception as exc:  # pragma: no cover
    raise ImportError("This diagnostic requires scipy for derivative reconstruction.") from exc


LABELS = ("X", "Y", "Z")


def _compute_derivatives(t: np.ndarray, y: np.ndarray, smoothing: float = 1e-4) -> Tuple[np.ndarray, np.ndarray]:
    """Derivative estimate matching the extractor as closely as possible."""
    ydot = np.zeros_like(y)
    yddot = np.zeros_like(y)
    fs = 1.0 / np.mean(np.diff(t))
    cutoff = min(5.0, fs / 3.0)
    b, a = butter(N=2, Wn=cutoff, fs=fs, btype="low", analog=False)
    padlen = 3 * max(len(a), len(b))
    can_filter = len(t) > padlen
    for dim in range(y.shape[1]):
        spline = UnivariateSpline(t, y[:, dim], s=smoothing)
        raw_vel = spline.derivative(n=1)(t)
        filtered_vel = filtfilt(b, a, raw_vel) if can_filter else raw_vel
        ydot[:, dim] = filtered_vel
        vel_spline = UnivariateSpline(t, filtered_vel, s=smoothing)
        raw_acc = vel_spline.derivative(n=1)(t)
        yddot[:, dim] = filtfilt(b, a, raw_acc) if can_filter else raw_acc
    return ydot, yddot


def _inverse_dynamics(y: np.ndarray, ydot: np.ndarray, yddot: np.ndarray,
                      tau: float, alpha_z: float) -> np.ndarray:
    beta_z = alpha_z / 4.0
    g = y[-1]
    return (tau ** 2) * yddot - (alpha_z * beta_z) * (g - y) + (alpha_z * tau) * ydot


def _pad_to_length(y: np.ndarray, n_total: int) -> np.ndarray:
    if len(y) >= n_total:
        return y[:n_total].copy()
    pad = np.tile(y[-1].copy(), (n_total - len(y), 1))
    return np.vstack([y, pad])


def _std_around_reference(samples: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """samples shape (M,N,3), reference shape (N,3)."""
    return np.sqrt(np.sum((samples - reference[None, :, :]) ** 2, axis=0) / max(samples.shape[0] - 1, 1))


def _gaussian_forcing_std(Psi: np.ndarray, sigma_w: np.ndarray) -> np.ndarray:
    out = np.zeros((len(Psi), 3))
    for d in range(3):
        var = np.einsum("ni,ij,nj->n", Psi, sigma_w[d], Psi)
        out[:, d] = np.sqrt(np.clip(var, 0.0, None))
    return out


def compute_forcing_decomposition(data: Dict[str, np.ndarray], alpha_z: float, alpha_s: float,
                                  num_basis: int, basis_width: float, dt: float) -> Dict[str, np.ndarray]:
    mu_w = np.asarray(data["mu_w"], dtype=float)
    raw_weights = np.asarray(data["raw_weights"], dtype=float)
    aligned = np.asarray(data["aligned_trajectories"], dtype=float)
    bary = np.asarray(data["barycenter"], dtype=float)
    s_phase = np.asarray(data["s_phase"], dtype=float)
    tau = float(np.asarray(data["tau_avg"]))
    y0_nom = np.asarray(data["y0_nom"], dtype=float)
    g_nom = np.asarray(data["g_nom"], dtype=float)

    n_total = len(s_phase)
    n_demo = min(aligned.shape[1], len(bary))
    t = np.linspace(0.0, tau, n_total)
    core = CoreProDMP(CoreConfig(alpha_z=alpha_z, alpha_s=alpha_s,
                                 num_basis=num_basis, basis_width=basis_width, dt=dt))
    Psi = core.basis(s_phase)

    # Reference / DBA forcing from the learned mean weights. This is the actual
    # forcing used by rollout and avoids derivative noise in the reference curve.
    f_mu = Psi @ mu_w.T

    # Raw inverse-dynamics forcing recomputed from the DTW-aligned demos before
    # fitting, then expressed in the nominal frame with the same gamma/R convention
    # used by the extractor.
    f_raw = np.zeros((aligned.shape[0], n_total, 3))
    dir_nom = g_nom - y0_nom
    norm_nom = np.linalg.norm(dir_nom) + 1e-9
    n_nom = dir_nom / norm_nom
    for m, y_aligned in enumerate(aligned):
        y_pad = _pad_to_length(y_aligned, n_total)
        ydot, yddot = _compute_derivatives(t, y_pad, smoothing=1e-4)
        f_demo = _inverse_dynamics(y_pad, ydot, yddot, tau, alpha_z)
        dir_i = y_pad[-1] - y_pad[0]
        norm_i = np.linalg.norm(dir_i) + 1e-9
        n_i = dir_i / norm_i
        gamma_i = norm_i / norm_nom
        R_i = compute_rotation_matrix(n_nom, n_i)
        f_raw[m] = ((1.0 / gamma_i) * (R_i.T @ f_demo.T)).T

    # Fitted forcing from the saved per-demo weights.
    f_fit = np.stack([Psi @ raw_weights[m].T for m in range(raw_weights.shape[0])], axis=0)

    sigma_sample = np.asarray(data["sigma_w_sample_centered"], dtype=float)
    sigma_dba = np.asarray(data["sigma_w_dba_centered"], dtype=float)
    std_raw = _std_around_reference(f_raw, f_mu)
    std_fit = _std_around_reference(f_fit, f_mu)
    std_gauss_sample = _gaussian_forcing_std(Psi, sigma_sample)
    std_gauss_dba = _gaussian_forcing_std(Psi, sigma_dba)

    return {
        "s": s_phase[:n_demo],
        "f_mu": f_mu[:n_demo],
        "f_raw": f_raw[:, :n_demo, :],
        "f_fit": f_fit[:, :n_demo, :],
        "std_raw": std_raw[:n_demo],
        "std_fit": std_fit[:n_demo],
        "std_gauss_sample": std_gauss_sample[:n_demo],
        "std_gauss_dba": std_gauss_dba[:n_demo],
    }


def _save_fig(fig, path_no_ext: str) -> List[str]:
    paths = []
    for ext in ("png", "pdf"):
        path = f"{path_no_ext}.{ext}"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        paths.append(path)
    return paths


def plot_decomposition(diag: Dict[str, np.ndarray], out_dir: str, arm: str, mode: str) -> List[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = diag["s"]
    std_gauss = diag["std_gauss_dba"] if mode == "dba" else diag["std_gauss_sample"]
    saved = []

    fig, axs = plt.subplots(3, 2, figsize=(15, 10), sharex=True)
    fig.suptitle(
        f"Forcing variance decomposition - {arm} - {mode}\n"
        "raw inverse-dynamics demo std vs fitted-demo std vs Gaussian weight-induced std"
    )
    for d, label in enumerate(LABELS):
        axs[d, 0].plot(s, diag["std_raw"][:, d], color="black", lw=2, label="raw inverse-dynamics demo std")
        axs[d, 0].plot(s, diag["std_fit"][:, d], color="green", lw=2, label="fitted-demo forcing std")
        axs[d, 0].plot(s, std_gauss[:, d], color="red", lw=2, label="Gaussian weight std")
        axs[d, 0].set_ylabel(f"f {label} std")
        axs[d, 0].grid(True, alpha=0.3)
        axs[d, 0].set_xlim(1.0, 0.0)
        if d == 0:
            axs[d, 0].legend(fontsize=8)

        ratio_fit_raw = diag["std_fit"][:, d] / (diag["std_raw"][:, d] + 1e-9)
        ratio_gauss_fit = std_gauss[:, d] / (diag["std_fit"][:, d] + 1e-9)
        axs[d, 1].plot(s, np.clip(ratio_fit_raw, 0.0, 20.0), color="purple", lw=2,
                       label="fitted/raw" if d == 0 else "")
        axs[d, 1].plot(s, np.clip(ratio_gauss_fit, 0.0, 20.0), color="orange", lw=2,
                       label="Gaussian/fitted" if d == 0 else "")
        axs[d, 1].axhline(1.0, color="black", ls="--", lw=1)
        axs[d, 1].set_ylabel(f"f {label} std ratio")
        axs[d, 1].grid(True, alpha=0.3)
        axs[d, 1].set_xlim(1.0, 0.0)
        if d == 0:
            axs[d, 1].legend(fontsize=8)
    axs[-1, 0].set_xlabel("canonical phase s")
    axs[-1, 1].set_xlabel("canonical phase s")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    saved.extend(_save_fig(fig, os.path.join(out_dir, f"prodmp_bimanual_{arm}_forcing_variance_decomposition_{mode}")))

    return saved


def write_summary(diag: Dict[str, np.ndarray], out_dir: str, arm: str) -> str:
    s = diag["s"]
    # Early phase is the region that has shown the leakage in the user's plots.
    early_mask = s >= 0.7
    if not np.any(early_mask):
        early_mask = np.arange(len(s)) < max(1, len(s) // 4)
    lines = [
        f"Forcing variance decomposition summary - {arm}",
        "",
        "Interpretation:",
        "  raw high at early phase       -> derivative/inverse-dynamics source",
        "  fitted/raw high               -> weight fitting / basis representation source",
        "  Gaussian/fitted high          -> covariance/Gaussian modelling source",
        "",
    ]
    for mode, key in (("sample", "std_gauss_sample"), ("dba", "std_gauss_dba")):
        lines.append(f"[{mode} covariance]")
        for d, label in enumerate(LABELS):
            raw = diag["std_raw"][:, d]
            fit = diag["std_fit"][:, d]
            gau = diag[key][:, d]
            fit_raw = fit / (raw + 1e-9)
            gau_fit = gau / (fit + 1e-9)
            gau_raw = gau / (raw + 1e-9)
            lines.append(
                f"  {label}: early median raw={np.median(raw[early_mask]):.3e}, "
                f"fit={np.median(fit[early_mask]):.3e}, gauss={np.median(gau[early_mask]):.3e} | "
                f"fit/raw={np.median(fit_raw[early_mask]):.3f}, "
                f"gauss/fit={np.median(gau_fit[early_mask]):.3f}, "
                f"gauss/raw={np.median(gau_raw[early_mask]):.3f}"
            )
        lines.append("")
    path = os.path.join(out_dir, f"prodmp_bimanual_{arm}_forcing_variance_decomposition_summary.txt")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    return path


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Diagnose forcing variance leakage in a saved ProDMP validation model.")
    parser.add_argument("--model", required=True, help="Path to prodmp_bimanual_<arm>.npz from validation output.")
    parser.add_argument("--out-dir", default=None, help="Directory for diagnostic plots. Defaults to model directory.")
    parser.add_argument("--arm", default=None, help="Arm label for output filenames; inferred from model if omitted.")
    parser.add_argument("--alpha-z", type=float, default=30.0)
    parser.add_argument("--alpha-s", type=float, required=True,
                        help="alpha_s used to create the validation model.")
    parser.add_argument("--num-basis", type=int, required=True,
                        help="num_basis used to create the validation model.")
    parser.add_argument("--basis-width", type=float, default=1.0)
    parser.add_argument("--dt", type=float, default=0.1)
    args = parser.parse_args(argv)

    model_path = os.path.abspath(args.model)
    out_dir = os.path.abspath(args.out_dir) if args.out_dir else os.path.dirname(model_path)
    os.makedirs(out_dir, exist_ok=True)

    data = dict(np.load(model_path, allow_pickle=True))
    arm = args.arm
    if arm is None:
        raw_arm = data.get("arm", None)
        if raw_arm is not None:
            arm = str(np.asarray(raw_arm).item())
        else:
            base = os.path.basename(model_path)
            arm = "right" if "right" in base else "left" if "left" in base else "arm"

    diag = compute_forcing_decomposition(data, args.alpha_z, args.alpha_s, args.num_basis, args.basis_width, args.dt)
    saved: List[str] = []
    saved.extend(plot_decomposition(diag, out_dir, arm, "sample"))
    saved.extend(plot_decomposition(diag, out_dir, arm, "dba"))
    saved.append(write_summary(diag, out_dir, arm))

    print("Forcing variance decomposition saved:")
    for path in saved:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
