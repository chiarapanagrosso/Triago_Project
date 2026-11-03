"""Validation plotter: pictures that show the core maths working, stage by stage.

Stage 1 draws five figures from synthetic, known weights -- no demonstrations
and no ROS are involved. Later stages add more views as they are built; each
stage's figures are appended, never replacing earlier ones, so the plotter
accumulates into one running record of what has been checked so far.

Usage:
    ros2 run prodmp_learning validation_plotter --stage 1 --out <directory>
or, without a ROS environment sourced:
    python3 -m prodmp_learning.tools.validation_plotter --stage 1 --out <directory>
"""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

from prodmp_learning.core.phase import phase, forcing_basis
from prodmp_learning.core.position_basis import PositionBasis
from prodmp_learning.core.boundary import position, velocity, position_terms
from prodmp_learning.core.distribution import trajectory_distribution
from prodmp_learning.core.spatial_scaling import scaling, scaled_position
from prodmp_learning.core.generalization import generalized_trajectory_distribution
from prodmp_learning.learning.demos import load_demonstrations
from prodmp_learning.learning.preprocess import resample_uniform, trim_to_motion, smooth_position
from prodmp_learning.learning.orientation import reference_orientation, to_rotation_vectors
from prodmp_learning.learning.alignment import normalize_duration, align_with_dba, time_map_to_barycenter
from prodmp_learning.learning.distribution import learn
from prodmp_learning.learning import fit_position

# [Addition] The workspace layout (exchange/ros2_ws_sim/src/...) is fixed by
# convention, but the home directory is not: this ran as /home/chiara on one
# machine and /home/user inside a Docker container, which a hardcoded
# username silently breaks for anyone else. Path.home() resolves to whoever
# is actually running the process. Override with --demos or $PRODMP_DEMOS_DIR
# if your checkout lives somewhere else entirely.
REAL_LEFT_DEMOS = os.environ.get(
    "PRODMP_DEMOS_DIR",
    str(Path.home() / "exchange/ros2_ws_sim/src/prodmp_processing/data/left_demos"))

ALPHA, ALPHA_X, N_BASIS = 25.0, 3.0, 25


def _simulate(tau, t_b, y_b, dy_b, w, g, t_eval, centres, widths):
    beta = ALPHA / 4.0

    def rhs(t, state):
        y, dy = state
        f = (forcing_basis(phase(np.array([t]), tau, ALPHA_X), centres, widths) @ w)[0]
        ddy = (ALPHA * (beta * (g - y) - tau * dy) + f) / tau ** 2
        return [dy, ddy]

    sol = solve_ivp(rhs, (t_b, t_eval[-1]), [y_b, dy_b], t_eval=t_eval,
                     method="DOP853", rtol=1e-12, atol=1e-14)
    return sol.y[0], sol.y[1]


def _random_weights(rng, basis, bend_m=0.15):
    w = rng.normal(0.0, 1.0, basis.n_basis)
    peak = np.abs(basis.Phi[:, :N_BASIS] @ w).max()
    return w * (bend_m / peak)


def fig_clock_and_nudges(out, tau=30.0):
    basis = PositionBasis(tau, ALPHA, ALPHA_X, N_BASIS, t_end=tau, points_per_tau=2000)
    t = np.linspace(0, tau, 400)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(t, phase(t, tau, ALPHA_X), color="#0B6FA4")
    ax1.set(title="Phase (internal clock)", xlabel="seconds", ylabel="phase")
    for i in range(N_BASIS):
        bumps = forcing_basis(phase(t, tau, ALPHA_X), basis.centres, basis.widths)
        ax2.plot(t, bumps[:, i], color="#0B6FA4" if i % 5 == 0 else "#B0B8BF", linewidth=1.2 if i % 5 == 0 else 0.8)
    ax2.set(title=f"{N_BASIS} nudges (every 5th highlighted)", xlabel="seconds", ylabel="push")
    fig.tight_layout()
    fig.savefig(out / "01_clock_and_nudges.png", dpi=130)
    plt.close(fig)


def fig_position_table(out, tau=30.0):
    basis = PositionBasis(tau, ALPHA, ALPHA_X, N_BASIS, t_end=tau, points_per_tau=2000)
    fig, ax = plt.subplots(figsize=(6, 4))
    for i in range(0, N_BASIS, 5):
        col = basis.Phi[:, i]
        ax.plot(basis.t_grid, col / np.abs(col).max(), color="#0B6FA4", linewidth=1)
    ax.plot(basis.t_grid, basis.Phi[:, -1], color="#B06A12", linewidth=2, label="goal")
    ax.set(title="Position table (each nudge column, scaled to its peak)",
           xlabel="seconds", ylabel="share of peak")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "02_position_table.png", dpi=130)
    plt.close(fig)


def fig_table_vs_simulation(out, rng, tau=30.0):
    basis_ref = PositionBasis(tau, ALPHA, ALPHA_X, N_BASIS, t_end=3 * tau, points_per_tau=100000)
    w = _random_weights(rng, basis_ref)
    g = 0.30
    t = np.linspace(0, tau, 401)
    y_sim, _ = _simulate(tau, 0.0, 0.0, 0.0, w, g, t, basis_ref.centres, basis_ref.widths)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(t, y_sim * 100, color="#5D6873", linewidth=3, alpha=0.5, label="simulation")
    errors = {}
    for ppt, color in zip((1000, 10000, 100000), ("#B06A12", "#0B6FA4", "#1A2027")):
        basis = PositionBasis(tau, ALPHA, ALPHA_X, N_BASIS, t_end=3 * tau, points_per_tau=ppt)
        y = position(basis, t, 0.0, 0.0, 0.0, np.r_[w, g])
        errors[ppt] = np.abs(y - y_sim) * 1e6
        ax1.plot(t, y * 100, color=color, linewidth=1, label=f"table, {ppt} pts/tau")
        ax2.plot(t, errors[ppt], color=color, label=f"{ppt} pts/tau")
    ax1.set(title="Table vs step-by-step simulation", xlabel="seconds", ylabel="cm")
    ax1.legend(fontsize=8)
    ax2.set(title="Gap (log scale)", xlabel="seconds", ylabel="µm")
    ax2.set_yscale("log")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "03_table_vs_simulation.png", dpi=130)
    plt.close(fig)
    return errors


def fig_replanning(out, rng, tau=30.0):
    basis = PositionBasis(tau, ALPHA, ALPHA_X, N_BASIS, t_end=3 * tau, points_per_tau=100000)
    w = _random_weights(rng, basis)
    g = 0.30
    t_full = np.linspace(0, tau, 401)
    y_nom, dy_nom = _simulate(tau, 0.0, 0.0, 0.0, w, g, t_full, basis.centres, basis.widths)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, frac in zip(axes, (0.3, 0.9)):
        t_b = frac * tau
        y_b = float(np.interp(t_b, t_full, y_nom)) + 0.05
        dy_b = float(np.interp(t_b, t_full, dy_nom)) + 0.1 / tau
        t2 = np.linspace(t_b, tau, 301)
        y_sim, _ = _simulate(tau, t_b, y_b, dy_b, w, g, t2, basis.centres, basis.widths)
        y = position(basis, t2, t_b, y_b, dy_b, np.r_[w, g])
        ax.plot(t_full, y_nom * 100, color="#5D6873", linewidth=1, linestyle="--", label="nominal")
        ax.plot(t2, y_sim * 100, color="#5D6873", linewidth=3, alpha=0.4, label="simulation from new state")
        ax.plot(t2, y * 100, color="#0B6FA4", linewidth=1.2, label="closed form from new state")
        ax.scatter([t_b], [y_b * 100], color="#B06A12", zorder=5, label="new state")
        ax.set(title=f"Replan at {int(frac*100)}% progress", xlabel="seconds", ylabel="cm")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "04_replanning.png", dpi=130)
    plt.close(fig)


def fig_distribution_vs_montecarlo(out, rng, tau=30.0, n_dof=3):
    basis = PositionBasis(tau, ALPHA, ALPHA_X, N_BASIS, t_end=tau, points_per_tau=30000)
    t = np.linspace(0, tau, 60)
    n_w = n_dof * (N_BASIS + 1)
    a = rng.normal(0, 1, (n_w, n_w))
    sigma = a @ a.T
    _, _, h = position_terms(basis, t, 0.0)
    h_all = np.kron(np.eye(n_dof), h)
    scale = 0.04 / np.sqrt(np.diag(h_all @ sigma @ h_all.T).max())
    sigma *= scale ** 2
    mu = rng.normal(0, 1, n_w) * 5.0
    y_b = np.array([0.4, 0.2, 0.7])
    dy_b = np.zeros(3)
    mean, cov = trajectory_distribution(basis, t, 0.0, y_b, dy_b, mu, sigma)
    sd = np.sqrt(np.diag(cov)).reshape(n_dof, -1)
    mean = mean.reshape(n_dof, -1)

    samples = rng.multivariate_normal(mu, sigma, 300)
    xi1, xi2, _ = position_terms(basis, t, 0.0)

    fig, axes = plt.subplots(1, n_dof, figsize=(4 * n_dof, 4))
    for d, ax in enumerate(axes):
        for s in samples[:60]:
            traj = xi1 * y_b[d] + xi2 * dy_b[d] + h @ s[d * (N_BASIS + 1):(d + 1) * (N_BASIS + 1)]
            ax.plot(t, traj * 100, color="#B0B8BF", linewidth=0.5, alpha=0.5)
        ax.plot(t, mean[d] * 100, color="#0B6FA4", linewidth=2, label="mean")
        ax.fill_between(t, (mean[d] - 2 * sd[d]) * 100, (mean[d] + 2 * sd[d]) * 100,
                         color="#0B6FA4", alpha=0.2, label="±2 sd")
        ax.set(title=f"DoF {d}", xlabel="seconds", ylabel="cm")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "05_distribution_vs_montecarlo.png", dpi=130)
    plt.close(fig)


def fig_rotation_and_shape(out, rng, tau=30.0):
    """Old vs new start-to-goal direction, and the shape rotated toward it."""
    basis = PositionBasis(tau, ALPHA, ALPHA_X, N_BASIS, t_end=tau, points_per_tau=20000)
    weights = rng.normal(0.0, 1.0, (3, N_BASIS))
    for axis in range(2):  # keep z flat; this is a top-down (x, y) figure
        peak = np.abs(basis.Phi[:, :N_BASIS] @ weights[axis]).max()
        weights[axis] *= 0.10 / peak
    weights[2] = 0.0

    start_d, goal_d = np.zeros(3), np.array([0.30, 0.0, 0.0])
    start, goal = np.zeros(3), np.array([0.20, 0.22, 0.0])
    gamma, r = scaling(start_d, goal_d, start, goal)

    t = np.linspace(0, tau, 300)
    y_nominal = scaled_position(basis, t, 0.0, start_d, np.zeros(3), weights, goal_d, 1.0, np.eye(3))
    y_scaled = scaled_position(basis, t, 0.0, start, np.zeros(3), weights, goal, gamma, r)

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot(y_nominal[:, 0] * 100, y_nominal[:, 1] * 100, color="#0B6FA4", label="learned shape")
    ax.plot(y_scaled[:, 0] * 100, y_scaled[:, 1] * 100, color="#B06A12", label="rotated toward new goal")
    ax.plot([start_d[0] * 100, goal_d[0] * 100], [start_d[1] * 100, goal_d[1] * 100],
            "--", color="#0B6FA4", linewidth=1, alpha=0.6)
    ax.plot([start[0] * 100, goal[0] * 100], [start[1] * 100, goal[1] * 100],
            "--", color="#B06A12", linewidth=1, alpha=0.6)
    ax.scatter(*zip(start_d[:2] * 100, goal_d[:2] * 100), color="#0B6FA4", zorder=5)
    ax.scatter(*zip(start[:2] * 100, goal[:2] * 100), color="#B06A12", zorder=5)
    ax.set(title="Rotating a learned shape toward a new goal", xlabel="x (cm)", ylabel="y (cm)")
    ax.set_aspect("equal")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "06_rotation_and_shape.png", dpi=130)
    plt.close(fig)


def fig_scaled_vs_simulation(out, rng, tau=30.0):
    """Closed form with gamma*R vs a from-scratch simulation of the coupled
    3-axis equation, same style as figure 03."""
    from scipy.integrate import solve_ivp

    basis = PositionBasis(tau, ALPHA, ALPHA_X, N_BASIS, t_end=tau, points_per_tau=100000)
    weights = rng.normal(0.0, 1.0, (3, N_BASIS))
    for axis in range(3):
        peak = np.abs(basis.Phi[:, :N_BASIS] @ weights[axis]).max()
        weights[axis] *= 0.10 / peak

    start_d, goal_d = np.zeros(3), np.array([0.30, 0.0, 0.0])
    start, goal = np.zeros(3), np.array([0.20, 0.25, 0.05])
    gamma, r = scaling(start_d, goal_d, start, goal)
    gr = gamma * r
    beta = ALPHA / 4.0

    def rhs(t, state):
        y, dy = state[:3], state[3:]
        push = np.array([(forcing_basis(phase(np.array([t]), tau, ALPHA_X),
                                         basis.centres, basis.widths) @ weights[a])[0]
                          for a in range(3)])
        force = gr @ push
        ddy = (ALPHA * (beta * (goal - y) - tau * dy) + force) / tau ** 2
        return np.r_[dy, ddy]

    t = np.linspace(0.0, tau, 301)
    sol = solve_ivp(rhs, (0.0, tau), np.r_[start, np.zeros(3)], t_eval=t,
                     method="DOP853", rtol=1e-12, atol=1e-14)
    y_sim = sol.y[:3].T
    y_closed = scaled_position(basis, t, 0.0, start, np.zeros(3), weights, goal, gamma, r)
    error = np.linalg.norm(y_closed - y_sim, axis=1) * 1e6

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    for i, label in enumerate("xyz"):
        ax1.plot(t, y_sim[:, i] * 100, color="#5D6873", linewidth=3, alpha=0.4,
                 label="simulation" if i == 0 else None)
        ax1.plot(t, y_closed[:, i] * 100, color=["#0B6FA4", "#B06A12", "#1A2027"][i],
                 linewidth=1, label=f"closed form, {label}")
    ax1.set(title="Coupled 3-axis: closed form vs simulation", xlabel="seconds", ylabel="cm")
    ax1.legend(fontsize=7)
    ax2.plot(t, error, color="#B06A12")
    ax2.set(title="Gap (log scale)", xlabel="seconds", ylabel="µm")
    ax2.set_yscale("log")
    fig.tight_layout()
    fig.savefig(out / "07_scaled_vs_simulation.png", dpi=130)
    plt.close(fig)
    return error


def fig_classical_vs_rotation(out):
    """Reproduces the failure Cai & Liu's Fig. 4 shows: naive per-axis
    scaling blows up when the nominal reach is nearly flat on one axis."""
    start_d, goal_d = np.zeros(3), np.array([0.30, 1e-4, 0.0])
    goals = np.array([[0.30, y, 0.0] for y in np.linspace(0.02, 0.30, 40)])
    with np.errstate(divide="ignore", invalid="ignore"):
        naive = np.abs((goals - start_d) / (goal_d - start_d))[:, 1]
    gammas = [scaling(start_d, goal_d, np.zeros(3), g)[0] for g in goals]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(goals[:, 1] * 100, naive, color="#B06A12", label="naive per-axis ratio (y)")
    ax.plot(goals[:, 1] * 100, gammas, color="#0B6FA4", label="rotation-based gamma")
    ax.axvline(goal_d[1] * 100, color="#5D6873", linestyle="--", linewidth=1,
               label="nominal y (0.01 cm, nearly flat)")
    ax.set(title="Naive scaling blows up near a flat nominal axis",
           xlabel="new goal y (cm)", ylabel="scale factor", yscale="log")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "08_classical_vs_rotation.png", dpi=130)
    plt.close(fig)


def fig_raw_vs_cleaned(out, demos_dir):
    """Raw vs. cleaned position for every demonstration, three axes."""
    raw = load_demonstrations(demos_dir)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for demo in raw:
        uniform = resample_uniform(demo, dt=0.01)
        cleaned = trim_to_motion(uniform)
        for axis, label in zip(range(3), "xyz"):
            axes[axis].plot(demo.t, demo.position[:, axis] * 100, color="#B0B8BF", linewidth=1, alpha=0.7)
            axes[axis].plot(cleaned.t, cleaned.position[:, axis] * 100, color="#0B6FA4", linewidth=1.3)
    for axis, label in zip(range(3), "xyz"):
        axes[axis].set(title=f"Position {label}", xlabel="seconds", ylabel="cm")
    fig.suptitle("Raw (grey) vs. cleaned (blue), every demonstration")
    fig.tight_layout()
    fig.savefig(out / "09_raw_vs_cleaned.png", dpi=130)
    plt.close(fig)
    return raw


def fig_speed_and_trim(out, demos_dir, speed_threshold=0.02, smoothing_seconds=0.3):
    """Speed trace of the first demonstration with the detected onset/offset."""
    raw = load_demonstrations(demos_dir)
    demo = resample_uniform(raw[0], dt=0.01)
    dt = demo.t[1] - demo.t[0]
    smoothed = smooth_position(demo.position, dt, smoothing_seconds)
    speed = np.linalg.norm(np.gradient(smoothed, dt, axis=0), axis=1)
    cleaned = trim_to_motion(demo, speed_threshold, smoothing_seconds)
    onset, offset = demo.t[np.flatnonzero(speed > speed_threshold)[[0, -1]]]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(demo.t, speed * 100, color="#1A2027", linewidth=1)
    ax.axhline(speed_threshold * 100, color="#B06A12", linestyle="--", linewidth=1, label="threshold")
    ax.axvspan(demo.t[0], onset, color="#5D6873", alpha=0.15, label="trimmed")
    ax.axvspan(offset, demo.t[-1], color="#5D6873", alpha=0.15)
    ax.set(title=f"Speed and detected motion window ({cleaned.t[-1]:.1f} s kept)",
           xlabel="seconds", ylabel="cm/s")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "10_speed_and_trim.png", dpi=130)
    plt.close(fig)


def fig_rotation_vectors(out, demos_dir):
    """Rotation-vector components for every cleaned demonstration."""
    raw = load_demonstrations(demos_dir)
    cleaned = [trim_to_motion(resample_uniform(d, dt=0.01)) for d in raw]
    ref = reference_orientation(cleaned)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for demo in cleaned:
        rotvec = np.degrees(to_rotation_vectors(demo.orientation, ref))
        for axis in range(3):
            axes[axis].plot(demo.t, rotvec[:, axis], linewidth=1, alpha=0.8)
    for axis, label in zip(range(3), (1, 2, 3)):
        axes[axis].set(title=f"Rotation vector, part {label}", xlabel="seconds", ylabel="degrees")
    fig.suptitle("Orientation relative to the reference, every demonstration")
    fig.tight_layout()
    fig.savefig(out / "11_rotation_vectors.png", dpi=130)
    plt.close(fig)
    return ref, cleaned


def _corridor_width_cm(data):
    """data: (M demos, T points, 3). Mean and worst per-axis spread across
    demonstrations at matching points -- a rough, fitting-free stand-in for
    the eventual ProDMP corridor, used only to compare alignment methods."""
    sd = data.std(axis=0)
    return sd.mean() * 100, sd.max() * 100


def _leave_one_out_coverage(data):
    """Share of (demo, point, axis) values within 2 std of the rest -- the
    same fitting-free proxy as above, applied to a leave-one-out split."""
    inside, total = 0, 0
    for i in range(data.shape[0]):
        rest = np.delete(data, i, axis=0)
        mu, sd = rest.mean(0), rest.std(0)
        z = np.abs(data[i] - mu) / np.maximum(sd, 1e-6)
        inside += (z <= 2).sum()
        total += z.size
    return inside / total


def fig_dba_barycenter_smoothing(out, barycenter, raw_barycenter, bary_t, shifts):
    """What the post-convergence smoothing pass (compute_barycenter's last
    step) actually changes: the barycenter exactly as DBA's loop converged
    to it (jagged: each point is a plain average of "whichever instant of
    each demonstration currently matches it", which can jump abruptly
    between differently-paced demonstrations) versus the same curve after
    one Savitzky-Golay pass, applied once, only after convergence."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for axis, label in zip(range(3), "xyz"):
        axes[axis].plot(bary_t, raw_barycenter[:, axis] * 100, color="#B0B8BF",
                         linewidth=1.2, label="DBA average, exactly as converged (jagged)")
        axes[axis].plot(bary_t, barycenter[:, axis] * 100, color="#1A2027",
                         linewidth=1.5, label="DBA average, after one smoothing pass")
        axes[axis].set(title=f"Position {label}", xlabel="seconds (barycenter clock)", ylabel="cm")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"Effect of the post-convergence smoothing pass on the DBA average "
                 f"({len(shifts)} iterations, final shift {shifts[-1]:.1e} m before smoothing)")
    fig.tight_layout()
    fig.savefig(out / "12_dba_barycenter_smoothing.png", dpi=130)
    plt.close(fig)


def fig_dba_warp_effect(out, cleaned, aligned, barycenter, shifts, demo_idx=0):
    """One demonstration's position before/after DBA warping, alongside the
    converged (smoothed) barycenter -- an averaged shape, not any single
    recording."""
    demo = cleaned[demo_idx]
    warped = aligned[demo_idx]
    bary_t = warped.t  # aligned demonstrations share the barycenter's own timeline

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for axis, label in zip(range(3), "xyz"):
        axes[axis].plot(bary_t, barycenter[:, axis] * 100, color="#1A2027",
                         linewidth=1.5, label="barycenter (average shape)")
        axes[axis].plot(demo.t, demo.position[:, axis] * 100, color="#B0B8BF",
                         linewidth=1.2, label="demo, own clock")
        axes[axis].plot(bary_t, warped.position[:, axis] * 100, color="#B06A12",
                         linewidth=1.2, label="demo, DBA-warped onto barycenter")
        axes[axis].set(title=f"Position {label}", xlabel="seconds (barycenter clock)", ylabel="cm")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"DBA warp: demo {demo_idx} pulled onto the converged barycenter "
                 f"({len(shifts)} iterations, final shift {shifts[-1]:.1e} m)")
    fig.tight_layout()
    fig.savefig(out / "13_dba_warp_effect.png", dpi=130)
    plt.close(fig)


def fig_warp_functions(out, cleaned, aligned, barycenter):
    """Every demonstration's time-map onto the barycenter's clock."""
    bary_t = aligned[0].t
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, bary_t[-1]], [0, bary_t[-1]], "--", color="#B0B8BF", linewidth=1, label="no warp")
    for k, demo in enumerate(cleaned):
        raw_map = time_map_to_barycenter(demo, barycenter, bary_t, dtw_points=len(bary_t), regularize=False)
        time_map = time_map_to_barycenter(demo, barycenter, bary_t, dtw_points=len(bary_t))
        line, = ax.plot(bary_t, time_map, linewidth=1.4, label=f"demo {k}")
        ax.plot(bary_t, raw_map, linewidth=0.7, linestyle=":", color=line.get_color())
    ax.plot([], [], color="black", linewidth=1.4, label="used (regularized)")
    ax.plot([], [], color="black", linewidth=0.7, linestyle=":", label="raw DTW")
    ax.set(title="Warp onto the barycenter's clock", xlabel="barycenter time (s)", ylabel="demo time (s)")
    ax.set_aspect("equal")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "14_warp_functions.png", dpi=130)
    plt.close(fig)


def fig_alignment_comparison(out, cleaned, dba_aligned):
    """Corridor width and leave-one-out coverage, normalisation vs DBA,
    on raw resampled position -- no ProDMP fitting involved yet."""
    n_points = 200
    s = np.linspace(0.0, 1.0, n_points)

    normed = normalize_duration(cleaned)
    normed_data = np.stack([
        np.stack([np.interp(s, d.t / d.t[-1], d.position[:, k]) for k in range(3)], axis=1)
        for d in normed
    ])

    bary_s = dba_aligned[0].t / dba_aligned[0].t[-1]
    dba_data = np.stack([
        np.stack([np.interp(s, bary_s, d.position[:, k]) for k in range(3)], axis=1)
        for d in dba_aligned
    ])

    results = {}
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, data, color in (("normalisation", normed_data, "#0B6FA4"), ("DBA", dba_data, "#B06A12")):
        mean_w, max_w = _corridor_width_cm(data)
        coverage = _leave_one_out_coverage(data) * 100
        results[name] = (mean_w, max_w, coverage)
        sd = data.std(axis=0).mean(axis=1) * 100
        ax.plot(s * 100, sd, color=color, label=f"{name} (mean {mean_w:.2f} cm)")
    ax.set(title="Corridor width by alignment method (fitting-free proxy)",
           xlabel="% progress", ylabel="mean cross-axis std (cm)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "15_alignment_comparison.png", dpi=130)
    plt.close(fig)
    return results


def _resample_pose(demos, progress_of, reference, n_points=200):
    """Resample every demonstration's position and rotation-vector angles
    onto a common 0-100% progress axis. `progress_of(d)` gives the source
    progress values matching demonstration `d`'s own samples -- each
    demonstration's own fraction of its duration for normalisation, or the
    one shared clock every demonstration already sits on after DTW.
    """
    s = np.linspace(0.0, 1.0, n_points)
    pos = np.empty((len(demos), n_points, 3))
    rot = np.empty((len(demos), n_points, 3))
    for m, d in enumerate(demos):
        s_src = progress_of(d)
        rotvec_deg = np.degrees(to_rotation_vectors(d.orientation, reference))
        for k in range(3):
            pos[m, :, k] = np.interp(s, s_src, d.position[:, k])
            rot[m, :, k] = np.interp(s, s_src, rotvec_deg[:, k])
    return s, pos, rot


def fig_barycenter_corpus(out, cleaned, dba_aligned, barycenter):
    """What DBA warping actually produces: every demonstration, position and
    orientation together, against the shared progress axis.

    The two rows' coloured lines are not the same kind of "average", and
    this figure draws them differently so they are not mistaken for one
    another. Normalisation has no averaging algorithm behind it at all --
    both its position and orientation lines are a plain, instant-by-instant
    mean of the (unwarped) demonstrations, included only as the "do nothing"
    baseline. DBA's position line is the actual converged barycenter
    (`compute_barycenter`'s output, smoothed once after convergence -- see
    alignment.py), the curve the whole alignment step exists to produce, not
    a re-derived average. DBA's orientation line is still a plain mean of
    the barycenter-warped orientations, because DBA's own iteration only
    ever touches position (see align_with_dba) -- there is no equivalent
    "orientation barycenter" to show.
    """
    reference = reference_orientation(cleaned)
    s, normed_pos, normed_rot = _resample_pose(normalize_duration(cleaned), lambda d: d.t / d.t[-1], reference)

    dba_progress = dba_aligned[0].t / dba_aligned[0].t[-1]
    _, dba_pos, dba_rot = _resample_pose(dba_aligned, lambda d: dba_progress, reference)

    bary_s = np.linspace(0.0, 1.0, len(barycenter))
    barycenter_on_s = np.stack([np.interp(s, bary_s, barycenter[:, k]) for k in range(3)], axis=1) * 100

    labels = ["position x", "position y", "position z", "rotation vector 1", "rotation vector 2", "rotation vector 3"]
    units = ["cm", "cm", "cm", "deg", "deg", "deg"]
    fig, axes = plt.subplots(2, 6, figsize=(22, 7))
    for row, (name, pos, rot, color) in enumerate((
        ("Normalisation\n(each demo's own duration)", normed_pos, normed_rot, "#0B6FA4"),
        ("DBA\n(all demos warped onto the barycenter)", dba_pos, dba_rot, "#B06A12"),
    )):
        data6 = np.concatenate([pos * 100, rot], axis=2)  # position in cm, rotation already in degrees
        for col in range(6):
            ax = axes[row, col]
            for m in range(data6.shape[0]):
                ax.plot(s * 100, data6[m, :, col], color="#B0B8BF", linewidth=0.8, alpha=0.7)
            if row == 1 and col < 3:
                avg_label, avg_line = "DBA barycenter", barycenter_on_s[:, col]
            else:
                avg_label, avg_line = "plain average", data6[:, :, col].mean(axis=0)
            ax.plot(s * 100, avg_line, color=color, linewidth=2, label=avg_label)
            if row == 0:
                ax.set_title(f"{labels[col]} ({units[col]})", fontsize=9)
            if col == 0:
                ax.set_ylabel(name, fontsize=9)
            if row == 1:
                ax.set_xlabel("% progress")
            ax.legend(fontsize=6, loc="best")
    fig.suptitle("Every demonstration (grey) against the average (colour) -- a real DBA barycenter for "
                 "DBA's position columns, a plain mean everywhere else")
    fig.tight_layout()
    fig.savefig(out / "16_barycenter_corpus.png", dpi=130)
    plt.close(fig)


def _sharpness(demos, n=400):
    """Peak / mean speed along each demonstration's path, on a progress grid --
    how abrupt the re-timed signal is (a plateau followed by a jump scores
    high). Position only."""
    out = []
    grid = np.linspace(0.0, 1.0, n)
    for d in demos:
        progress = (d.t - d.t[0]) / (d.t[-1] - d.t[0])
        x = np.stack([np.interp(grid, progress, d.position[:, k]) for k in range(3)], axis=1)
        step = np.linalg.norm(np.diff(x, axis=0), axis=1)
        out.append(step.max() / max(step.mean(), 1e-12))
    return float(np.mean(out))


def run_stage4(out_dir, demos_dir=REAL_LEFT_DEMOS):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = load_demonstrations(demos_dir)
    cleaned = [trim_to_motion(resample_uniform(d, dt=0.01)) for d in raw]
    print(f"Cleaned durations (s): {[round(d.t[-1], 1) for d in cleaned]}")

    aligned, barycenter, shifts, raw_barycenter = align_with_dba(cleaned)
    print(f"DBA converged in {len(shifts)} iterations, final shift {shifts[-1]:.2e} m "
          f"(barycenter timeline: {aligned[0].t[-1]:.1f} s, the mean of the cleaned durations)")
    smoothing_diff = np.linalg.norm(barycenter - raw_barycenter, axis=1)
    print(f"Post-convergence smoothing moved the barycenter by {smoothing_diff.mean() * 100:.2f} cm on "
          f"average, {smoothing_diff.max() * 100:.2f} cm at most")

    raw_aligned, _, _, _ = align_with_dba(cleaned, regularize=False)
    print("Sharpness of the aligned demonstrations (peak / mean speed along the path, mean over demos; "
          "lower = smoother):")
    print(f"  normalisation {_sharpness(normalize_duration(cleaned)):.1f}   "
          f"DBA raw DTW warp {_sharpness(raw_aligned):.1f}   DBA regularized warp {_sharpness(aligned):.1f}")

    fig_dba_barycenter_smoothing(out, barycenter, raw_barycenter, aligned[0].t, shifts)
    fig_dba_warp_effect(out, cleaned, aligned, barycenter, shifts)
    fig_warp_functions(out, cleaned, aligned, barycenter)
    results = fig_alignment_comparison(out, cleaned, aligned)
    fig_barycenter_corpus(out, cleaned, aligned, barycenter)
    print("Wrote 5 figures to", out)
    print("\nComparison (raw empirical stats, no ProDMP fitting -- not a final verdict, see build log):")
    for name, (mean_w, max_w, coverage) in results.items():
        print(f"  {name}: mean std {mean_w:.2f} cm, max std {max_w:.2f} cm, leave-one-out coverage {coverage:.1f}%")


DOF_LABELS = ["position x", "position y", "position z",
              "rotation vector 1", "rotation vector 2", "rotation vector 3"]
DOF_UNITS = ["cm", "cm", "cm", "deg", "deg", "deg"]
FIT_BASIS = PositionBasis(1.0, ALPHA, ALPHA_X, N_BASIS, t_end=1.0, points_per_tau=2000)
STAGE5_COMBINATIONS = [("normalization", "position"), ("normalization", "forcing"),
                        ("dba", "position"), ("dba", "forcing")]


def _dof_signal(demo, reference):
    """(n, 6): position in metres, then rotation vector in radians relative
    to `reference` -- the same 6-DoF layout fit.py fits and stacks."""
    return np.concatenate([demo.position, to_rotation_vectors(demo.orientation, reference)], axis=1)


def _fit_kwargs_for(fit_method):
    """Explicit, not relying on fit_position's own default silently: this
    value also needs to be recorded in the saved model file (Stage 6), so
    it is named here once, from the same constant, rather than guessed
    back out of an empty kwargs dict later."""
    return dict(ridge=fit_position.DEFAULT_RIDGE) if fit_method == "position" else {}


def _propagate_band(mean_demo, mu, sigma, reference):
    """The learned mean trajectory and its +-1 std band (core/distribution.py,
    Li et al. Eqs. 16-17), evaluated on the mean path's own progress-fraction
    clock. Returns (s, mean (6, n_points), std (6, n_points))."""
    s = (mean_demo.t - mean_demo.t[0]) / (mean_demo.t[-1] - mean_demo.t[0])
    signals = _dof_signal(mean_demo, reference)
    y_b = np.array([fit_position.boundary_state(mean_demo.t, signals[:, d])[0] for d in range(6)])
    dy_b = np.array([fit_position.boundary_state(mean_demo.t, signals[:, d])[1] for d in range(6)])
    mean_traj, cov_traj = trajectory_distribution(FIT_BASIS, s, 0.0, y_b, dy_b, mu, sigma)
    std_traj = np.sqrt(np.diag(cov_traj))
    n_points = len(s)
    return s, mean_traj.reshape(6, n_points), std_traj.reshape(6, n_points)


def _resample_signal(demo, s_target, reference):
    """One demonstration's 6-DoF signal, resampled onto `s_target` (its own
    progress fraction), for comparison against a band built on that grid."""
    s_src = (demo.t - demo.t[0]) / (demo.t[-1] - demo.t[0])
    signals = _dof_signal(demo, reference)
    return np.stack([np.interp(s_target, s_src, signals[:, d]) for d in range(6)], axis=0)


def _to_display_units(array_6xn):
    """(6, n) in (m, m, m, rad, rad, rad) -> (cm, cm, cm, deg, deg, deg)."""
    out = array_6xn.copy()
    out[:3] *= 100.0
    out[3:] = np.degrees(out[3:])
    return out


def fig_reconstruction_gap(out, cleaned, reference, results):
    """Per-demonstration reconstruction gap: each demonstration refit on its
    own (per_demo_weights from distribution.learn), rebuilt, and compared to
    its own recording -- "rebuild each demonstration from its own weights
    and measure the worst gap" from the Stage 5 proposal. Not leave-one-out:
    this checks the fitting routine's own resolution, not generalisation."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    width = 0.2
    x = np.arange(len(cleaned))
    for i, (align_method, fit_method) in enumerate(STAGE5_COMBINATIONS):
        trajectories = results[(align_method, fit_method)]["trajectories"]
        per_demo = results[(align_method, fit_method)]["per_demo"]
        pos_gap, rot_gap = [], []
        for demo, w in zip(trajectories, per_demo):
            s = (demo.t - demo.t[0]) / (demo.t[-1] - demo.t[0])
            signals = _dof_signal(demo, reference)
            w = w.reshape(6, N_BASIS + 1)
            recon = np.empty_like(signals)
            for d in range(6):
                y_b, dy_b = fit_position.boundary_state(demo.t, signals[:, d])
                recon[:, d] = position(FIT_BASIS, s, 0.0, y_b, dy_b, w[d])
            gap = np.abs(signals - recon)
            pos_gap.append(gap[:, :3].max() * 100)
            rot_gap.append(np.degrees(gap[:, 3:].max()))
        label = f"{align_method} / {fit_method}"
        axes[0].bar(x + (i - 1.5) * width, pos_gap, width, label=label)
        axes[1].bar(x + (i - 1.5) * width, rot_gap, width, label=label)
    axes[0].set(title="Position reconstruction gap", xlabel="demonstration", ylabel="worst gap (cm)")
    axes[1].set(title="Orientation reconstruction gap", xlabel="demonstration", ylabel="worst gap (deg)")
    axes[0].set_xticks(x)
    axes[1].set_xticks(x)
    axes[0].legend(fontsize=7)
    fig.suptitle("Each demonstration reconstructed from its own fitted weights")
    fig.tight_layout()
    fig.savefig(out / "17_reconstruction_gap.png", dpi=130)
    plt.close(fig)


def fig_mean_band(out, cleaned, reference, results, fit_method):
    """The learned mean path and its +-2 std band (from the real fitted
    covariance, not a raw-position proxy), against every demonstration --
    one row per alignment method, one column per degree of freedom."""
    fig, axes = plt.subplots(2, 6, figsize=(22, 7))
    for row, align_method in enumerate(("normalization", "dba")):
        r = results[(align_method, fit_method)]
        s, mean_traj, std_traj = r["band"]
        mean_d, std_d = _to_display_units(mean_traj), _to_display_units(std_traj)
        for col in range(6):
            ax = axes[row, col]
            for demo in r["trajectories"]:
                sig = _to_display_units(_resample_signal(demo, s, reference))
                ax.plot(s * 100, sig[col], color="#B0B8BF", linewidth=0.8, alpha=0.7)
            ax.plot(s * 100, mean_d[col], color="#B06A12", linewidth=2, label="learned mean")
            ax.fill_between(s * 100, mean_d[col] - 2 * std_d[col], mean_d[col] + 2 * std_d[col],
                             color="#B06A12", alpha=0.2, label="+-2 std")
            if row == 0:
                ax.set_title(f"{DOF_LABELS[col]} ({DOF_UNITS[col]})", fontsize=9)
            if col == 0:
                ax.set_ylabel(align_method, fontsize=9)
            if row == 1:
                ax.set_xlabel("% progress")
    axes[0, 0].legend(fontsize=7, loc="best")
    fig.suptitle(f"Learned trajectory distribution, {fit_method} route -- demonstrations (grey) inside the band")
    fig.tight_layout()
    number = "18" if fit_method == "position" else "19"
    fig.savefig(out / f"{number}_mean_band_{fit_method}.png", dpi=130)
    plt.close(fig)


def _reconstruct_from_weights(demo, w, reference, basis=None):
    """(s, real (6, n), reconstructed (6, n)) in SI units (m, rad): `demo`'s
    own recorded signal against what `w` (a weight+goal vector fitted by
    either route) reconstructs for it, through the same closed-form
    equation (core.boundary.position) both routes are meant to be used
    with identically. `basis` defaults to the module's own FIT_BASIS, but
    Stage 6 passes one rebuilt from a saved model file's own settings, to
    prove the file is self-describing rather than relying on this module's
    constants."""
    basis = FIT_BASIS if basis is None else basis
    s = (demo.t - demo.t[0]) / (demo.t[-1] - demo.t[0])
    sig = _dof_signal(demo, reference)
    w6 = w.reshape(6, basis.n_basis + 1)
    recon = np.empty_like(sig)
    for d in range(6):
        y_b, dy_b = fit_position.boundary_state(demo.t, sig[:, d])
        recon[:, d] = position(basis, s, 0.0, y_b, dy_b, w6[d])
    return s, sig.T, recon.T


def fig_demo_reconstruction(out, reference, results, fit_method):
    """Every demonstration's own recording (grey) against what its own
    fitted weights reconstruct for it (dashed) -- the curves behind
    figure 17's bar-chart summary, so a gap can be seen, not just measured."""
    fig, axes = plt.subplots(2, 6, figsize=(22, 7))
    for row, align_method in enumerate(("normalization", "dba")):
        r = results[(align_method, fit_method)]
        for demo, w in zip(r["trajectories"], r["per_demo"]):
            s, sig, recon = _reconstruct_from_weights(demo, w, reference)
            sig_d, recon_d = _to_display_units(sig), _to_display_units(recon)
            for col in range(6):
                axes[row, col].plot(s * 100, sig_d[col], color="#B0B8BF", linewidth=1.0, alpha=0.8)
                axes[row, col].plot(s * 100, recon_d[col], color="#B06A12", linewidth=1.0,
                                     linestyle="--", alpha=0.9)
        axes[row, 0].set_ylabel(align_method, fontsize=9)
    for col in range(6):
        axes[0, col].set_title(f"{DOF_LABELS[col]} ({DOF_UNITS[col]})", fontsize=9)
        axes[1, col].set_xlabel("% progress")
    axes[0, 0].plot([], [], color="#B0B8BF", label="real recording")
    axes[0, 0].plot([], [], color="#B06A12", linestyle="--", label="reconstructed from its own weights")
    axes[0, 0].legend(fontsize=7, loc="best")
    fig.suptitle(f"Every demonstration against its own reconstruction, {fit_method} route")
    fig.tight_layout()
    number = "21" if fit_method == "position" else "22"
    fig.savefig(out / f"{number}_demo_reconstruction_{fit_method}.png", dpi=130)
    plt.close(fig)


def fig_mean_reconstruction(out, reference, results):
    """The minimum useful version of the above: just the average path,
    real against reconstructed, both alignment methods and both fitting
    routes together in one figure."""
    fig, axes = plt.subplots(2, 6, figsize=(22, 7))
    route_colors = {"position": "#0B6FA4", "forcing": "#B06A12"}
    for row, align_method in enumerate(("normalization", "dba")):
        mean_demo = results[(align_method, "position")]["mean_demo"]
        s = (mean_demo.t - mean_demo.t[0]) / (mean_demo.t[-1] - mean_demo.t[0])
        real = _to_display_units(_dof_signal(mean_demo, reference).T)
        for col in range(6):
            axes[row, col].plot(s * 100, real[col], color="#1A2027", linewidth=2)
        for fit_method in ("position", "forcing"):
            mu = results[(align_method, fit_method)]["mu"]
            _, _, recon = _reconstruct_from_weights(mean_demo, mu, reference)
            recon_d = _to_display_units(recon)
            for col in range(6):
                axes[row, col].plot(s * 100, recon_d[col], color=route_colors[fit_method],
                                     linewidth=1.5, linestyle="--")
        axes[row, 0].set_ylabel(align_method, fontsize=9)
    for col in range(6):
        axes[0, col].set_title(f"{DOF_LABELS[col]} ({DOF_UNITS[col]})", fontsize=9)
        axes[1, col].set_xlabel("% progress")
    axes[0, 0].plot([], [], color="#1A2027", linewidth=2, label="real average path")
    axes[0, 0].plot([], [], color=route_colors["position"], linestyle="--", label="reconstructed (position route)")
    axes[0, 0].plot([], [], color=route_colors["forcing"], linestyle="--", label="reconstructed (forcing route)")
    axes[0, 0].legend(fontsize=7, loc="best")
    fig.suptitle("The average path (DBA barycenter / normalisation average) against its own reconstruction")
    fig.tight_layout()
    fig.savefig(out / "23_mean_reconstruction.png", dpi=130)
    plt.close(fig)


def fig_stage5_comparison(out, results):
    """Leave-one-out coverage under the *actual fitted model* (not the
    fitting-free position-spread proxy from Stage 4) -- the comparison the
    alignment decision was deferred to."""
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = [f"{a}\n{f}" for a, f in STAGE5_COMBINATIONS]
    coverage = [results[k]["coverage"] * 100 for k in STAGE5_COMBINATIONS]
    nearest = [results[k]["coverage_nearest"] * 100 for k in STAGE5_COMBINATIONS]
    in_sample = [results[k]["in_sample"] * 100 for k in STAGE5_COMBINATIONS]
    colors = ["#0B6FA4", "#3FA7D6", "#B06A12", "#E0A458"]
    xs = np.arange(len(labels))
    ax.bar(xs - 0.27, in_sample, 0.26, color=colors, hatch="..", edgecolor="white",
           label="training demos as aligned, equal progress (in-sample)")
    ax.bar(xs, coverage, 0.26, color=colors,
           label="held-out demo NOT aligned, equal progress")
    ax.bar(xs + 0.27, nearest, 0.26, color=colors, hatch="//", edgecolor="white",
           label="held-out demo at nearest phase (as the arbitrator does)")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.axhline(95.4, color="black", linestyle="--", linewidth=1, label="95.4% (ideal for a +-2 std band)")
    ax.set(title="Coverage under the fitted model", ylabel="% of samples inside the +-2 std band")
    ax.set_ylim(0, 128)
    ax.legend(fontsize=8, loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(out / "20_stage5_comparison.png", dpi=130)
    plt.close(fig)


def run_stage5(out_dir, demos_dir=REAL_LEFT_DEMOS, n_points=200):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = load_demonstrations(demos_dir)
    cleaned = [trim_to_motion(resample_uniform(d, dt=0.01)) for d in raw]
    reference = reference_orientation(cleaned)

    results = {}
    for align_method, fit_method in STAGE5_COMBINATIONS:
        fit_kwargs = _fit_kwargs_for(fit_method)
        mu, sigma, mean_demo, per_demo, trajectories = learn(
            cleaned, FIT_BASIS, align_method=align_method, fit_method=fit_method,
            shrinkage=1e-6, n_points=n_points, fit_kwargs=fit_kwargs)
        band = _propagate_band(mean_demo, mu, sigma, reference)

        # The training demonstrations exactly as the model saw them (aligned), at equal
        # progress: by construction of the alignment these should sit inside the band.
        s_full, mean_full, std_full = band
        in_sample_inside = sum(
            int((np.abs(_resample_signal(d, s_full, reference) - mean_full) / np.maximum(std_full, 1e-9) <= 2).sum())
            for d in trajectories)
        in_sample = in_sample_inside / (len(trajectories) * mean_full.size)

        inside, total = 0, 0
        inside_n, total_n = 0, 0
        for i in range(len(cleaned)):
            train = cleaned[:i] + cleaned[i + 1:]
            mu_i, sigma_i, mean_demo_i, _, _ = learn(train, FIT_BASIS, align_method=align_method,
                                                      fit_method=fit_method, shrinkage=1e-6,
                                                      n_points=n_points, fit_kwargs=fit_kwargs)
            s_i, mean_i, std_i = _propagate_band(mean_demo_i, mu_i, sigma_i, reference)
            left_out = _resample_signal(cleaned[i], s_i, reference)
            z = np.abs(left_out - mean_i) / np.maximum(std_i, 1e-9)
            inside += int((z <= 2).sum())
            total += z.size
            # Matched the way the arbitrator does at run time: each sample of the
            # held-out demo is compared at the mean-path point NEAREST to it in
            # position (its phase j*), not at the same percentage of progress --
            # which would count a demonstration's different pacing as error
            # against a band whose timing variance was removed on purpose.
            signals_i = _dof_signal(cleaned[i], reference).T
            j_star = np.argmin(((signals_i[:3, :, None] - mean_i[:3, None, :]) ** 2).sum(0), axis=1)
            z_n = np.abs(signals_i - mean_i[:, j_star]) / np.maximum(std_i[:, j_star], 1e-9)
            inside_n += int((z_n <= 2).sum())
            total_n += z_n.size
        coverage = inside / total
        coverage_nearest = inside_n / total_n

        results[(align_method, fit_method)] = dict(
            mu=mu, sigma=sigma, mean_demo=mean_demo, per_demo=per_demo,
            trajectories=trajectories, band=band, coverage=coverage, coverage_nearest=coverage_nearest,
            in_sample=in_sample)
        print(f"{align_method:12s} x {fit_method:8s}: within the +-2 std band -- training demos as aligned, equal "
              f"progress {in_sample * 100:.1f}%;  held-out demo NOT aligned, equal progress {coverage * 100:.1f}%;  "
              f"held-out demo at nearest phase (run-time matching) {coverage_nearest * 100:.1f}%")

    fig_reconstruction_gap(out, cleaned, reference, results)
    fig_mean_band(out, cleaned, reference, results, "position")
    fig_mean_band(out, cleaned, reference, results, "forcing")
    fig_demo_reconstruction(out, reference, results, "position")
    fig_demo_reconstruction(out, reference, results, "forcing")
    fig_mean_reconstruction(out, reference, results)
    fig_stage5_comparison(out, results)
    print("Wrote 7 figures to", out)


def fig_model_roundtrip(out, reference, roundtrip):
    """Model file round trip: save, reload, rebuild the basis from the
    loaded file's own settings (not this module's constants), reconstruct
    -- against the real average path. Proves Step 8's whole point: the
    saved file is self-describing."""
    fig, axes = plt.subplots(2, 6, figsize=(22, 7))
    route_colors = {"position": "#0B6FA4", "forcing": "#B06A12"}
    for row, align_method in enumerate(("normalization", "dba")):
        s = roundtrip[(align_method, "position")]["s"]
        real = roundtrip[(align_method, "position")]["real"]
        for col in range(6):
            axes[row, col].plot(s * 100, real[col], color="#1A2027", linewidth=2)
        for fit_method in ("position", "forcing"):
            recon = roundtrip[(align_method, fit_method)]["recon"]
            for col in range(6):
                axes[row, col].plot(s * 100, recon[col], color=route_colors[fit_method],
                                     linewidth=1.5, linestyle="--")
        axes[row, 0].set_ylabel(align_method, fontsize=9)
    for col in range(6):
        axes[0, col].set_title(f"{DOF_LABELS[col]} ({DOF_UNITS[col]})", fontsize=9)
        axes[1, col].set_xlabel("% progress")
    axes[0, 0].plot([], [], color="#1A2027", linewidth=2, label="real average path")
    axes[0, 0].plot([], [], color=route_colors["position"], linestyle="--",
                    label="reconstructed from the saved+reloaded file (position)")
    axes[0, 0].plot([], [], color=route_colors["forcing"], linestyle="--",
                    label="reconstructed from the saved+reloaded file (forcing)")
    axes[0, 0].legend(fontsize=7, loc="best")
    fig.suptitle("Model file round trip: saved, reloaded, and reconstructed from its own settings alone")
    fig.tight_layout()
    fig.savefig(out / "24_model_roundtrip.png", dpi=130)
    plt.close(fig)


def _generalization_cases(y0_d, g_d):
    """[Addition, Chiara's instruction] A handful of synthetic start/goal
    pairs to sanity-check generalization on, relative to the demonstrated
    reach (`y0_d` -> `g_d`): a nearby goal still inside the training
    spread, the same reach pushed further out, and a new direction from a
    shifted start. None of these has a real recording -- see
    `fig_generalization`'s docstring for what that does and does not mean.
    """
    reach = g_d - y0_d
    return [
        dict(label="near goal", color="#3F7D52",
             y0=y0_d, g=y0_d + reach * 0.85 + np.array([0.02, 0.03, -0.01])),
        dict(label="extended reach", color="#0B6FA4",
             y0=y0_d, g=y0_d + reach * 1.35),
        dict(label="new direction + shifted start", color="#B06A12",
             y0=y0_d + np.array([-0.03, 0.05, 0.02]),
             g=y0_d + np.array([0.12, 0.25, -0.05])),
    ]


def fig_generalization(out, reference, mu, mean_demo, trajectories):
    """[Addition, Chiara's instruction] Does the real, learned shape still
    look like a plausible reach at a start/goal it never saw during
    training?

    Position (x, y, z) uses Cai & Liu's rotate-and-rescale
    (core/spatial_scaling.py, already built in Stage 2) applied to the real
    fitted nudges -- the shape keeps its bend relative to the new
    start-to-goal line, not relative to the old absolute directions.

    Orientation (the 3 rotation-vector axes) uses the *other* method,
    on Chiara's instruction to match `prodmp_processing`'s own choice
    (`prodmp_core.py`, Sec. "Goal-GENERALIZED distributions": orientation is
    "intentionally NOT spatially scaled anywhere" there): the fitted nudges
    are left completely untouched, and only the one number that is each
    orientation axis's own goal is swapped for the new target, expressed as
    a rotation vector relative to the same `reference` orientation the
    model was trained against -- exactly `prodmp_reference_generator.py`'s
    own q0_nom-relative retargeting, translated to this package's identical
    representation. This only changes anything for the one case below that
    asks for a new orientation goal; the other three leave orientation at
    its trained value, which is the correct behaviour, not an omission --
    they are only generalizing position.

    There is no recording at any of these start/goal pairs (nobody
    demonstrated reaching there), so this is a plausibility check by eye,
    not a numeric pass/fail like the reconstruction-gap figures -- stated
    on the figure itself, not just here.
    """
    w = mu.reshape(6, N_BASIS + 1)
    w_pos_nudges = w[:3, :-1]  # Cai & Liu rotates the nudges only, not the goal
    w_ori = w[3:]              # kept whole; only its own goal column ever changes

    signals = _dof_signal(mean_demo, reference)
    y_b = np.array([fit_position.boundary_state(mean_demo.t, signals[:, d])[0] for d in range(6)])
    y0_d, g_d = y_b[:3], signals[-1, :3]
    ori_b, ori_goal_d = y_b[3:], signals[-1, 3:]
    s = (mean_demo.t - mean_demo.t[0]) / (mean_demo.t[-1] - mean_demo.t[0])

    cases = _generalization_cases(y0_d, g_d)

    # A 4th case, isolating the orientation mechanism on its own: same
    # position start/goal as training (gamma=1, R=identity), only the
    # orientation goal changed -- a 20-degree turn added on top of the
    # trained end orientation.
    end_orientation = reference * Rotation.from_rotvec(ori_goal_d)
    new_target_orientation = end_orientation * Rotation.from_euler("y", 20, degrees=True)
    cases.append(dict(label="new orientation goal only", color="#8A3FA0", y0=y0_d, g=g_d,
                       ori_goal=to_rotation_vectors(new_target_orientation, reference)))

    fig, axes = plt.subplots(1, 6, figsize=(22, 4.2))
    for demo in trajectories:
        sig = _to_display_units(_resample_signal(demo, s, reference))
        for col in range(6):
            axes[col].plot(s * 100, sig[col], color="#B0B8BF", linewidth=0.8, alpha=0.6)

    _, _, recon_trained = _reconstruct_from_weights(mean_demo, mu, reference)
    trained_d = _to_display_units(recon_trained)
    for col in range(6):
        axes[col].plot(s * 100, trained_d[col], color="#1A2027", linewidth=1.8)
    axes[0].plot([], [], color="#1A2027", linewidth=1.8, label="trained start/goal")
    axes[0].plot([], [], color="#B0B8BF", linewidth=0.8, label="real recordings")

    for case in cases:
        gamma, r = scaling(y0_d, g_d, case["y0"], case["g"])
        pos_gen = scaled_position(FIT_BASIS, s, 0.0, case["y0"], np.zeros(3),
                                   w_pos_nudges, case["g"], gamma, r)

        w_ori_case = w_ori.copy()
        if "ori_goal" in case:
            w_ori_case[:, -1] = case["ori_goal"]
        ori_gen = np.stack([position(FIT_BASIS, s, 0.0, ori_b[d], 0.0, w_ori_case[d])
                             for d in range(3)], axis=1)

        gen_d = _to_display_units(np.concatenate([pos_gen, ori_gen], axis=1).T)
        for col in range(6):
            axes[col].plot(s * 100, gen_d[col], color=case["color"], linewidth=1.6, linestyle="--")
        axes[0].plot([], [], color=case["color"], linestyle="--", label=case["label"])

    for col in range(6):
        axes[col].set_title(f"{DOF_LABELS[col]} ({DOF_UNITS[col]})", fontsize=9)
        axes[col].set_xlabel("% progress")
    axes[0].legend(fontsize=6.3, loc="best")
    fig.suptitle("Generalization to a new start/goal (real fitted weights, normalization x position) "
                 "-- no recording exists at any of these, so this is a plausibility check by eye, "
                 "not a pass/fail number")
    fig.tight_layout()
    fig.savefig(out / "25_generalization.png", dpi=130)
    plt.close(fig)


def run_stage6(out_dir, demos_dir=REAL_LEFT_DEMOS, n_points=200):
    import tempfile
    from prodmp_learning.learning import model_io
    from prodmp_learning.learning.mean_path import mean_path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = load_demonstrations(demos_dir)
    cleaned = [trim_to_motion(resample_uniform(d, dt=0.01)) for d in raw]
    reference = reference_orientation(cleaned)

    roundtrip = {}
    gen_inputs = None
    with tempfile.TemporaryDirectory() as tmp:
        for align_method, fit_method in STAGE5_COMBINATIONS:
            fit_kwargs = _fit_kwargs_for(fit_method)
            mu, sigma, mean_demo, per_demo, trajectories = learn(
                cleaned, FIT_BASIS, align_method=align_method, fit_method=fit_method,
                shrinkage=1e-6, n_points=n_points, fit_kwargs=fit_kwargs)
            mean_duration = float(mean_demo.t[-1] - mean_demo.t[0])
            ridge = fit_kwargs.get("ridge") if fit_method == "position" else None
            y0_d = np.concatenate([mean_demo.position[0],
                                    to_rotation_vectors(mean_demo.orientation, reference)[0]])

            path = Path(tmp) / f"model_{align_method}_{fit_method}.npz"
            model_io.save_model(path, mu, sigma, reference, mean_duration, ALPHA, ALPHA_X, N_BASIS,
                                 align_method, fit_method, [d.source for d in raw], y0_d,
                                 ridge=ridge, shrinkage=1e-6)
            model = model_io.load_model(path)
            assert np.array_equal(model.mu, mu), "loaded mu does not match what was saved"
            assert np.array_equal(model.sigma, sigma), "loaded sigma does not match what was saved"

            basis_from_file = PositionBasis(1.0, model.alpha, model.alpha_x, model.n_basis,
                                             t_end=1.0, points_per_tau=2000)
            s, real, recon = _reconstruct_from_weights(mean_demo, model.mu, model.reference,
                                                        basis=basis_from_file)
            roundtrip[(align_method, fit_method)] = dict(s=s, real=_to_display_units(real),
                                                          recon=_to_display_units(recon))
            print(f"{align_method:12s} x {fit_method:8s}: saved to {path.name}, "
                  f"reloaded exactly ({model.mean_duration:.1f} s, ridge={model.ridge})")

            if (align_method, fit_method) == ("normalization", "position"):
                gen_inputs = dict(mu=mu, mean_demo=mean_demo, trajectories=trajectories)

    fig_model_roundtrip(out, reference, roundtrip)
    fig_generalization(out, reference, gen_inputs["mu"], gen_inputs["mean_demo"], gen_inputs["trajectories"])
    print("Wrote 2 figures to", out)


def fig_generalized_band(out, reference, mu, sigma, mean_demo, trajectories):
    """Stage 8: the whole trajectory *distribution* -- mean and band, not
    just the mean path -- generalized to synthetic start/goal pairs never
    trained on, using the real fitted model. Extends figure 25 (mean only)
    to the covariance, via core/generalization.py's joint propagation:
    position rotated/rescaled (Cai & Liu) together with its real learned
    spread; orientation kept at its trained goal here (unchanged from the
    training corridor), since these 3 cases only retarget position -- the
    same split figure 25 uses, for the same reason.
    """
    signals = _dof_signal(mean_demo, reference)
    y_b = np.array([fit_position.boundary_state(mean_demo.t, signals[:, d])[0] for d in range(6)])
    y0_d, g_d = y_b[:3], signals[-1, :3]
    s = (mean_demo.t - mean_demo.t[0]) / (mean_demo.t[-1] - mean_demo.t[0])

    cases = _generalization_cases(y0_d, g_d)

    fig, axes = plt.subplots(1, 6, figsize=(22, 4.2))
    for demo in trajectories:
        sig = _to_display_units(_resample_signal(demo, s, reference))
        for col in range(6):
            axes[col].plot(s * 100, sig[col], color="#B0B8BF", linewidth=0.8, alpha=0.6)

    for case in cases:
        y0_full = np.concatenate([case["y0"], y_b[3:]])
        goal_full = np.concatenate([case["g"], signals[-1, 3:]])
        mean, cov = generalized_trajectory_distribution(
            FIT_BASIS, s, 0.0, y0_full, np.zeros(6), mu, sigma, y_b, goal_full)
        mean_d = _to_display_units(mean.reshape(6, len(s)))
        std_d = _to_display_units(np.sqrt(np.clip(np.diag(cov), 0.0, None)).reshape(6, len(s)))
        for col in range(6):
            axes[col].plot(s * 100, mean_d[col], color=case["color"], linewidth=1.6)
            axes[col].fill_between(s * 100, mean_d[col] - 2 * std_d[col], mean_d[col] + 2 * std_d[col],
                                    color=case["color"], alpha=0.15)
        axes[0].plot([], [], color=case["color"], linestyle="-", label=case["label"])

    for col in range(6):
        axes[col].set_title(f"{DOF_LABELS[col]} ({DOF_UNITS[col]})", fontsize=9)
        axes[col].set_xlabel("% progress")
    axes[0].plot([], [], color="#B0B8BF", label="real recordings")
    axes[0].legend(fontsize=6.5, loc="best")
    fig.suptitle("Generalized band (mean +-2 std), real fitted model, three synthetic start/goal "
                 "cases -- no recording exists at any of these")
    fig.tight_layout()
    fig.savefig(out / "26_generalized_band.png", dpi=130)
    plt.close(fig)


def run_stage8(out_dir, demos_dir=REAL_LEFT_DEMOS, n_points=200):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = load_demonstrations(demos_dir)
    cleaned = [trim_to_motion(resample_uniform(d, dt=0.01)) for d in raw]
    reference = reference_orientation(cleaned)

    mu, sigma, mean_demo, per_demo, trajectories = learn(
        cleaned, FIT_BASIS, align_method="normalization", fit_method="position",
        shrinkage=1e-6, n_points=n_points, fit_kwargs=dict(ridge=fit_position.DEFAULT_RIDGE))

    fig_generalized_band(out, reference, mu, sigma, mean_demo, trajectories)
    print("Wrote 1 figure to", out)


def run_stage3(out_dir, demos_dir=REAL_LEFT_DEMOS):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = fig_raw_vs_cleaned(out, demos_dir)
    fig_speed_and_trim(out, demos_dir)
    ref, cleaned = fig_rotation_vectors(out, demos_dir)
    print(f"Wrote 3 figures to {out}")
    print("Raw durations (s):", [round(d.t[-1], 1) for d in raw])
    print("Clean durations (s):", [round(d.t[-1], 1) for d in cleaned])
    from prodmp_learning.learning.orientation import max_angle_from_reference
    angles = [round(np.degrees(max_angle_from_reference(d.orientation, ref)), 1) for d in cleaned]
    print("Max angle from reference per demo (deg):", angles)


def run_stage2(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2)
    fig_rotation_and_shape(out, rng)
    error = fig_scaled_vs_simulation(out, rng)
    fig_classical_vs_rotation(out)
    print(f"Wrote 3 figures to {out}")
    print("Coupled closed-form-vs-simulation max error (um):", round(error.max(), 4))


def run_stage1(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    fig_clock_and_nudges(out)
    fig_position_table(out)
    errors = fig_table_vs_simulation(out, rng)
    fig_replanning(out, rng)
    fig_distribution_vs_montecarlo(out, rng)
    print(f"Wrote 5 figures to {out}")
    print("Table-vs-simulation max error (um):",
          {k: round(v.max(), 4) for k, v in errors.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, default=1, choices=[1, 2, 3, 4, 5, 6, 8])
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--demos", type=str, default=REAL_LEFT_DEMOS,
                         help="demonstration directory for stages 3-6 (default: your left-arm demos)")
    args = parser.parse_args()
    if args.stage == 1:
        run_stage1(args.out)
    elif args.stage == 2:
        run_stage2(args.out)
    elif args.stage == 3:
        run_stage3(args.out, args.demos)
    elif args.stage == 4:
        run_stage4(args.out, args.demos)
    elif args.stage == 5:
        run_stage5(args.out, args.demos)
    elif args.stage == 6:
        run_stage6(args.out, args.demos)
    elif args.stage == 8:
        run_stage8(args.out, args.demos)


if __name__ == "__main__":
    main()
