#!/usr/bin/env python3
"""Stage 9, step 2: a non-invasive, offline comparison between what
`prodmp_learning`'s generalized trajectory distribution produces and what
`prodmp_processing`'s own `ProDMP.generalized_trajectory_distribution`
produces, for the same real fitted models and the same new start/goal.

[Addition]: not part of any of the three trusted sources, and not part of
the package's own build stages -- a diagnostic for the Stage 9 migration
decision. Reads a saved `prodmp_learning` model (.npz from `extract_model`)
and `prodmp_processing`'s own saved extraction (.npz from
`prodmp_processing/data/<arm>/prodmp_extracted_data_<arm>.npz`) and nothing
else: it does not import, run, or modify anything from the live ROS graph,
and writes only to `--out`. `prodmp_processing` is read, never edited, so
this script changing nothing about the guarantee it stays untouched.

Deliberately scoped to POSITION retargeting only, matching the convention
the package's own Stage 8 figure already uses (`fig_generalized_band` in
validation_plotter.py, cases in `_generalization_cases`): orientation is
kept at each model's own trained goal in both reconstructions, since
neither package spatially scales orientation, so comparing it under a
retargeted position isolates exactly the one thing that differs between
the two packages' math -- the covariance propagation Stage 8's README
section documents (full joint 6-DoF covariance here vs. per-axis variance,
`_generalized_moments`, in `prodmp_processing`).

Usage (run from the `src/` directory so both packages import as plain
Python, no ROS/colcon build needed for either):

    PYTHONPATH="$PWD/prodmp_learning:$PWD/prodmp_processing:$PYTHONPATH" \\
    python3 prodmp_learning/prodmp_learning/tools/compare_generalization.py \\
        --model ~/prodmp_learning_checks/model.npz \\
        --old-data prodmp_processing/data/left/prodmp_extracted_data_left.npz \\
        --start 0.55 0.05 0.70 --goal 0.62 -0.12 0.78 \\
        --out ~/prodmp_learning_checks/stage9_compare

That retargeting comparison above is honest about *shape agreement*, but is
NOT a fair test of which package's covariance is more trustworthy: the two
saved models it reads (`--model`, `--old-data`) were fitted with different
basis counts (25 vs 80), different ridge values, and possibly a different
alignment method each -- three confounds layered on top of whatever the
covariance math itself contributes. `--leave-one-out` below removes those
confounds instead of reporting through them.

    PYTHONPATH="$PWD/prodmp_learning:$PWD/prodmp_processing:$PYTHONPATH" \\
    python3 prodmp_learning/prodmp_learning/tools/compare_generalization.py \\
        --leave-one-out --demos prodmp_processing/data/left_demos \\
        --out ~/prodmp_learning_checks/stage9_fair
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from prodmp_learning.core.position_basis import PositionBasis
from prodmp_learning.core.generalization import generalized_trajectory_distribution
from prodmp_learning.core.distribution import trajectory_distribution
from prodmp_learning.learning import model_io, fit_position
from prodmp_learning.learning.demos import load_demonstrations
from prodmp_learning.learning.preprocess import resample_uniform, trim_to_motion
from prodmp_learning.learning.distribution import learn

from prodmp_processing.prodmp_core import ProDMP, ProDMPConfig

AXIS_LABELS = ("x", "y", "z")
AXIS_COLORS = ("#B06A12", "#0B6FA4", "#5C8A3A")

# The one set of settings both engines are made to share for --leave-one-out,
# so neither package gets an advantage from being tuned harder than the
# other: prodmp_learning's own Stage-5-tuned defaults (extract_model.py),
# handed to prodmp_processing's ProDMPConfig under its own names
# (alpha_z<-ALPHA, alpha_s<-ALPHA_X, num_basis<-N_BASIS) and to its own
# fit_weights_position's ridge argument.
SHARED_ALPHA, SHARED_ALPHA_X, SHARED_N_BASIS = 25.0, 3.0, 25
SHARED_RIDGE = fit_position.DEFAULT_RIDGE


def load_old(npz_path):
    data = np.load(npz_path)
    return dict(
        mu_w=data["mu_w"], sigma_w=data["sigma_w"],
        y0_nom=data["y0_nom"], g_nom=data["g_nom"],
        tau_avg=float(data["tau_avg"]),
    )


def reconstruct_old(old, start, goal):
    """`prodmp_processing`'s own generalized position distribution, at the
    model's own trained num_basis/alpha (80/30.0/4.0, config/prodmp_params.yaml
    -- read from the array shapes rather than hardcoded, so a differently
    configured old model is not silently mis-read)."""
    n_basis = old["mu_w"].shape[1]
    core = ProDMP(ProDMPConfig(alpha_z=30.0, alpha_s=4.0, num_basis=n_basis,
                                basis_width=1.0, dt=0.01))
    t, mu_t, sigma_t = core.generalized_trajectory_distribution(
        old["mu_w"], old["sigma_w"], np.asarray(start, dtype=float),
        np.asarray(goal, dtype=float), old["y0_nom"], old["g_nom"], old["tau_avg"])
    return t / old["tau_avg"] * 100.0, mu_t, sigma_t


def trained_goal(model, d):
    """The d-th degree of freedom's own fitted goal weight -- exactly each
    DoF's last entry, per model_io.py's docstring (no separate field)."""
    block = model.n_basis + 1
    return float(model.mu[d * block + model.n_basis])


def reconstruct_new(model, start, goal):
    """`prodmp_learning`'s own generalized position+covariance, orientation
    held at the model's own trained values (see module docstring)."""
    basis = PositionBasis(1.0, model.alpha, model.alpha_x, model.n_basis,
                           t_end=1.0, points_per_tau=10000)
    s = np.linspace(0.0, 1.0, 200)
    n_pts = len(s)
    y0_full = np.concatenate([start, model.y0_d[3:]])
    goal_ori = np.array([trained_goal(model, d) for d in range(3, 6)])
    goal_full = np.concatenate([goal, goal_ori])
    mean, cov = generalized_trajectory_distribution(
        basis, s, 0.0, y0_full, np.zeros(6), model.mu, model.sigma, model.y0_d, goal_full)
    mean = mean.reshape(6, n_pts)
    sd = np.zeros((6, n_pts))
    for d in range(6):
        idx = d * n_pts + np.arange(n_pts)
        sd[d] = np.sqrt(np.clip(cov[idx, idx], 0.0, None))
    return s * 100.0, mean[:3], sd, cov


def off_diagonal_position_correlation(cov6, n_pts, at_progress_frac):
    """Correlation between the x and y position channels at one progress
    fraction, from the flat (6*n_pts, 6*n_pts) covariance -- the number
    this whole comparison exists to check: does it survive being nonzero."""
    idx = int(round(at_progress_frac * (n_pts - 1)))
    ix, iy = 0 * n_pts + idx, 1 * n_pts + idx
    var_x, var_y, cov_xy = cov6[ix, ix], cov6[iy, iy], cov6[ix, iy]
    if var_x <= 0 or var_y <= 0:
        return 0.0
    return float(cov_xy / np.sqrt(var_x * var_y))


def _old_core_shared():
    return ProDMP(ProDMPConfig(alpha_z=SHARED_ALPHA, alpha_s=SHARED_ALPHA_X,
                                num_basis=SHARED_N_BASIS, basis_width=1.0, dt=0.01))


def _old_resample_dt(demo, dt=0.01):
    """prodmp_processing's own basis (position_basis/rollout) always builds
    its own time grid as k*cfg.dt in real seconds -- it never reads a
    demonstration's own sample spacing. mean_path()'s output (mean_demo,
    and the `trajectories` it hands back per fold) is instead resampled to
    a fixed *point count* (n_points=200 over a possibly 30+ second reach,
    so dt~=0.15-0.2 s there). Feeding that straight to fit_weights_position
    silently tells the old engine this demo is 2-4 seconds long (n_steps *
    cfg.dt), collapsing its phase basis onto a near-constant sliver and
    making the least-squares matrix singular. Re-interpolating onto the
    dt the old engine actually assumes, over the SAME real duration, is
    the fix -- not a change to the old engine, just feeding it data shaped
    the way it already expects."""
    t = np.asarray(demo.t, dtype=float) - demo.t[0]
    tau = float(t[-1])
    n_steps = int(round(tau / dt)) + 1
    t_grid = np.arange(n_steps) * dt
    pos = np.stack([np.interp(t_grid, t, demo.position[:, d]) for d in range(3)], axis=1)
    return t_grid, pos, tau


def _old_fit_demo_position(core, demo, ridge=SHARED_RIDGE):
    """(3, num_basis): prodmp_processing's own fit_weights_position, fit
    against this demonstration's own real duration and its own start/end
    (exactly the boundary convention fit_position.fit_dof uses for the new
    engine, just in real seconds instead of progress fraction). Unlike the
    new engine, prodmp_processing fits all 3 position axes in one call --
    y0/g are 3-vectors, y_target is the full (n, 3) position array."""
    _, y, tau = _old_resample_dt(demo, dt=core.cfg.dt)
    return core.fit_weights_position(y, tau, y[0], y[-1], ridge=ridge)


def _old_mean_and_cov_position(core, mean_demo, trajectories):
    """Chiara's own estimator (learning/distribution.py's convention),
    replicated by hand for the old engine: mean = weights of the mean path
    itself; covariance = spread of every demonstration's own weights around
    that fixed mean, divided by N. Per axis, since prodmp_processing's own
    fit (and its own trajectory_distribution) never mixes axes -- this is
    the fairest like-for-like: both engines get the true empirical spread
    of their own per-axis weights, with nothing about the retargeting
    rotation involved yet."""
    mu_w = _old_fit_demo_position(core, mean_demo)                       # (3, n_basis)
    per_demo = np.stack([_old_fit_demo_position(core, d) for d in trajectories])  # (N, 3, n_basis)
    deviations = per_demo - mu_w
    sigma_w = np.stack([(deviations[:, d, :].T @ deviations[:, d, :]) / len(trajectories)
                         for d in range(3)])                              # (3, n_basis, n_basis)
    return mu_w, sigma_w


def _old_band_on_grid(core, mu_w, sigma_w, y0, g, tau, s_grid):
    """prodmp_processing's own trajectory_distribution, native (real
    seconds, fixed dt), resampled onto a shared progress-fraction grid so
    it can be compared point-for-point against the new engine's."""
    t, mu_t, sigma_t = core.trajectory_distribution(mu_w, sigma_w, y0, g, tau)
    s_native = t / tau
    mean = np.stack([np.interp(s_grid, s_native, mu_t[:, d]) for d in range(3)])
    std = np.stack([np.interp(s_grid, s_native, np.sqrt(np.clip(sigma_t[:, d, d], 0.0, None)))
                     for d in range(3)])
    return mean, std


def _new_band_on_grid(mean_demo, mu, sigma, reference, s_grid):
    """The new engine's own trajectory_distribution (core/distribution.py),
    same idea, sliced to the 3 position channels."""
    from prodmp_learning.learning.orientation import to_rotation_vectors
    signals = np.concatenate([mean_demo.position, to_rotation_vectors(mean_demo.orientation, reference)], axis=1)
    y_b = np.array([fit_position.boundary_state(mean_demo.t, signals[:, d])[0] for d in range(6)])
    dy_b = np.array([fit_position.boundary_state(mean_demo.t, signals[:, d])[1] for d in range(6)])
    mean_traj, cov_traj = trajectory_distribution(SHARED_BASIS, s_grid, 0.0, y_b, dy_b, mu, sigma)
    n = len(s_grid)
    mean_traj = mean_traj.reshape(6, n)[:3]
    std_traj = np.sqrt(np.clip(np.diag(cov_traj), 0.0, None)).reshape(6, n)[:3]
    return mean_traj, std_traj


def run_leave_one_out(demos_dir, out):
    from prodmp_learning.learning.orientation import reference_orientation

    global SHARED_BASIS
    SHARED_BASIS = PositionBasis(1.0, SHARED_ALPHA, SHARED_ALPHA_X, SHARED_N_BASIS,
                                  t_end=1.0, points_per_tau=2000)

    raw = load_demonstrations(demos_dir)
    cleaned = [trim_to_motion(resample_uniform(d, dt=0.01)) for d in raw]
    n_demos = len(cleaned)
    print(f"{n_demos} demonstrations from {demos_dir}, matched settings for both engines: "
          f"{SHARED_N_BASIS} basis functions, stiffness alpha={SHARED_ALPHA}, "
          f"phase decay alpha_x/alpha_s={SHARED_ALPHA_X}, ridge={SHARED_RIDGE}\n")

    old_core = _old_core_shared()
    s_grid = np.linspace(0.0, 1.0, 200)

    old_inside = old_total = 0
    new_inside = new_total = 0
    per_axis_old = {a: [] for a in AXIS_LABELS}
    per_axis_new = {a: [] for a in AXIS_LABELS}
    example = None

    for i in range(n_demos):
        train = cleaned[:i] + cleaned[i + 1:]
        held_out = cleaned[i]
        reference = reference_orientation(train)

        mu, sigma, mean_demo_i, per_demo, trajectories = learn(
            train, SHARED_BASIS, align_method="normalization", fit_method="position",
            shrinkage=1e-6, n_points=200, fit_kwargs=dict(ridge=SHARED_RIDGE))
        new_mean, new_std = _new_band_on_grid(mean_demo_i, mu, sigma, reference, s_grid)

        old_mu_w, old_sigma_w = _old_mean_and_cov_position(old_core, mean_demo_i, trajectories)
        _, old_mean_demo_pos, old_tau = _old_resample_dt(mean_demo_i, dt=old_core.cfg.dt)
        y0, g = old_mean_demo_pos[0], old_mean_demo_pos[-1]
        old_mean, old_std = _old_band_on_grid(old_core, old_mu_w, old_sigma_w, y0, g, old_tau, s_grid)

        s_held = (held_out.t - held_out.t[0]) / (held_out.t[-1] - held_out.t[0])
        held_on_grid = np.stack([np.interp(s_grid, s_held, held_out.position[:, d]) for d in range(3)])

        z_old = np.abs(held_on_grid - old_mean) / np.maximum(old_std, 1e-9)
        z_new = np.abs(held_on_grid - new_mean) / np.maximum(new_std, 1e-9)
        old_inside += int((z_old <= 2).sum()); old_total += z_old.size
        new_inside += int((z_new <= 2).sum()); new_total += z_new.size
        for d, axis in enumerate(AXIS_LABELS):
            per_axis_old[axis].append(float((z_old[d] <= 2).mean()))
            per_axis_new[axis].append(float((z_new[d] <= 2).mean()))

        if example is None:
            example = (s_grid, held_on_grid, old_mean, old_std, new_mean, new_std, i)

    print("Leave-one-out coverage, position only, matched settings -- the share of a held-out "
          "recording's own real motion that landed inside each engine's own +-2 std corridor, "
          f"pooled over all {n_demos} folds and all 3 axes:")
    print(f"  prodmp_processing (per-axis variance):   {100 * old_inside / old_total:.1f}%")
    print(f"  prodmp_learning (joint covariance):      {100 * new_inside / new_total:.1f}%")
    print("\nPer-axis breakdown (mean over the folds):")
    for axis in AXIS_LABELS:
        print(f"  {axis}: old {100 * np.mean(per_axis_old[axis]):.1f}%   "
              f"new {100 * np.mean(per_axis_new[axis]):.1f}%")

    s_grid, held_on_grid, old_mean, old_std, new_mean, new_std, fold_i = example
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for d, (axis, ax) in enumerate(zip(AXIS_LABELS, axes)):
        ax.plot(s_grid * 100, held_on_grid[d] * 100, color="#1A2027", linewidth=1.2,
                label=f"held-out demo #{fold_i}")
        ax.plot(s_grid * 100, old_mean[d] * 100, color="#5D6873", linewidth=2, label="prodmp_processing")
        ax.fill_between(s_grid * 100, (old_mean[d] - 2 * old_std[d]) * 100, (old_mean[d] + 2 * old_std[d]) * 100,
                         color="#5D6873", alpha=0.15)
        ax.plot(s_grid * 100, new_mean[d] * 100, color=AXIS_COLORS[d], linewidth=2, label="prodmp_learning")
        ax.fill_between(s_grid * 100, (new_mean[d] - 2 * new_std[d]) * 100, (new_mean[d] + 2 * new_std[d]) * 100,
                         color=AXIS_COLORS[d], alpha=0.2)
        ax.set(title=f"{axis} (leave-one-out fold #{fold_i})", xlabel="% progress", ylabel="cm")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "compare_leave_one_out.png", dpi=130)
    plt.close(fig)
    print(f"\nWrote {out / 'compare_leave_one_out.png'} (one representative fold)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="prodmp_learning model .npz (extract_model)")
    ap.add_argument("--old-data", help="prodmp_processing's own prodmp_extracted_data_<arm>.npz")
    ap.add_argument("--start", nargs=3, type=float, metavar=("X", "Y", "Z"))
    ap.add_argument("--goal", nargs=3, type=float, metavar=("X", "Y", "Z"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--leave-one-out", action="store_true",
                     help="run the fair, matched-settings leave-one-out coverage check instead "
                          "of the retargeting comparison (see module docstring)")
    ap.add_argument("--demos", help="demonstration CSV directory, required with --leave-one-out")
    args = ap.parse_args()

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    if args.leave_one_out:
        if not args.demos:
            ap.error("--leave-one-out requires --demos")
        run_leave_one_out(args.demos, out)
        return

    if not (args.model and args.old_data and args.start and args.goal):
        ap.error("--model, --old-data, --start and --goal are required without --leave-one-out")

    model = model_io.load_model(args.model)
    old = load_old(args.old_data)
    start, goal = np.asarray(args.start), np.asarray(args.goal)

    s_old, mu_old, sigma_old = reconstruct_old(old, start, goal)
    s_new, mu_new, sd_new, cov_new_full = reconstruct_new(model, start, goal)
    sd_old = np.sqrt(np.clip(np.diagonal(sigma_old, axis1=1, axis2=2), 0.0, None)).T  # (3, N)

    print(f"Old model: {old['mu_w'].shape[1]} basis functions, tau_avg={old['tau_avg']:.3f} s, "
          f"trained start={old['y0_nom']}, trained goal={old['g_nom']}")
    print(f"New model: {model.n_basis} basis functions, {model.align_method} x {model.fit_method}, "
          f"mean_duration={model.mean_duration:.3f} s, demonstrated start={model.y0_d[:3]}")
    print(f"Retargeting both to start={start}, goal={goal}\n")

    print("Mean-path gap between the two packages' reconstructions, matched by percent progress")
    print("(the new package's grid is denser; the old one is linearly interpolated onto it):")
    report_rows = []
    for d, axis in enumerate(AXIS_LABELS):
        old_on_new_grid = np.interp(s_new, s_old, mu_old[:, d])
        gap_mm = np.abs(old_on_new_grid - mu_new[d]) * 1000.0
        print(f"  {axis}: max {gap_mm.max():.2f} mm, median {np.median(gap_mm):.2f} mm")
        report_rows.append((axis, gap_mm.max(), np.median(gap_mm)))

    print("\nBand half-width (2 std, mm) at 10% / 50% / 90% progress -- how wide a corridor "
          "each package would hand the arbitrator around this same retargeted mean:")
    for d, axis in enumerate(AXIS_LABELS):
        old_at = np.interp([10, 50, 90], s_old, sd_old[d]) * 2000.0
        new_at = np.interp([10, 50, 90], s_new, sd_new[d]) * 2000.0
        print(f"  {axis}: old [{old_at[0]:.1f}, {old_at[1]:.1f}, {old_at[2]:.1f}] mm  "
              f"vs new [{new_at[0]:.1f}, {new_at[1]:.1f}, {new_at[2]:.1f}] mm")

    n_pts_old, n_pts_new = mu_old.shape[0], len(s_new)
    corr_old = float(sigma_old[n_pts_old // 2, 0, 1] /
                      np.sqrt(sigma_old[n_pts_old // 2, 0, 0] * sigma_old[n_pts_old // 2, 1, 1] + 1e-30))
    corr_new = off_diagonal_position_correlation(cov_new_full, n_pts_new, 0.5)
    print(f"\nx-y correlation at 50% progress under this retargeting: old {corr_old:+.3f}, "
          f"new {corr_new:+.3f}")

    _, mu_old0, sigma_old0 = reconstruct_old(old, old["y0_nom"], old["g_nom"])
    new_trained_goal = np.array([trained_goal(model, d) for d in range(3)])
    _, mu_new0, sd_new0, cov_new0_full = reconstruct_new(model, model.y0_d[:3], new_trained_goal)
    n_pts_old0, n_pts_new0 = mu_old0.shape[0], sd_new0.shape[1]
    corr_old0 = float(sigma_old0[n_pts_old0 // 2, 0, 1] /
                       np.sqrt(sigma_old0[n_pts_old0 // 2, 0, 0] * sigma_old0[n_pts_old0 // 2, 1, 1] + 1e-30))
    corr_new0 = off_diagonal_position_correlation(cov_new0_full, n_pts_new0, 0.5)
    print(f"Same check with NO retargeting (each package's own trained start/goal), where any "
          f"correlation can only come from what was actually learned, not from rotation: "
          f"old {corr_old0:+.3f}, new {corr_new0:+.3f}")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for d, (axis, ax) in enumerate(zip(AXIS_LABELS, axes)):
        ax.plot(s_old, mu_old[:, d] * 100, color="#5D6873", linewidth=2, label="prodmp_processing")
        ax.fill_between(s_old, (mu_old[:, d] - 2 * sd_old[d]) * 100, (mu_old[:, d] + 2 * sd_old[d]) * 100,
                         color="#5D6873", alpha=0.15)
        ax.plot(s_new, mu_new[d] * 100, color=AXIS_COLORS[d], linewidth=2, label="prodmp_learning")
        ax.fill_between(s_new, (mu_new[d] - 2 * sd_new[d]) * 100, (mu_new[d] + 2 * sd_new[d]) * 100,
                         color=AXIS_COLORS[d], alpha=0.2)
        ax.set(title=f"{axis} (retargeted)", xlabel="% progress", ylabel="cm")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "compare_generalization.png", dpi=130)
    plt.close(fig)
    print(f"\nWrote {out / 'compare_generalization.png'}")


if __name__ == "__main__":
    main()
