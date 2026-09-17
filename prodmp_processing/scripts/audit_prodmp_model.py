#!/usr/bin/env python3
"""Read-only audit of a deployed ProDMP model against the demonstrations it was trained on.

This script is the evidence behind src/ARCHITECTURE_STATUS.md. Every number that file
quotes is produced here, so a claim in it can always be re-checked rather than believed.
It changes nothing: it loads <data_dir>/<arm>/<output_filename>_<arm>.npz plus the recorded
CSV demonstrations, and calls the REAL pipeline code (ProDMP, ProDMPExtractor,
compute_warping_path) -- no metric is reimplemented against a private copy of the maths.

What it reports, and why each one is here:

  grid assertion      Where the demonstrated motion ends on the padded time grid. It must
                      land on the mean demonstration duration. It does not at a fine dt,
                      because _pad_trajectory counts pad rows in dt while the demo rows are
                      at the recording rate (ARCH-10).
  reconstruction      How far the learned mean path is from the barycentre it was fitted to.
  corridor calibration
                      Corridor width divided by the real spread of the demonstrations, per
                      axis and per phase. 1.0 is honest; today the early phase is inflated
                      by the isotropic shrinkage target (ARCH-20).
  coverage            Share of aligned demonstration samples inside +-2 sigma. Reported both
                      in-sample and leave-one-out, because in-sample coverage of the data you
                      trained on is optimistic (ARCH-13).
  shrinkage share     How much of the corridor's variance is manufactured by shrinkage rather
                      than measured from disagreement between demonstrations (ARCH-20).
  barycentre bias     Corner cutting and endpoint drift caused by smoothing (ARCH-30/31).
  two averages        Distance between the path of mu_w and the path of the average
                      per-demonstration weights, which dba-centring charges to the corridor
                      (ARCH-23).
  wrist clock         Angle between the stored orientation mean and one rebuilt using the
                      POSITION warping paths -- i.e. how wrong the wrist target is at the
                      point of the path where the arbitrator actually reads it (ARCH-40).
  confidence inputs   n_active/n_traj, the C_R range the arbitrator will calibrate against,
                      and how often the corridor is thinner than the arbitrator's floor.

Exit code is non-zero when any threshold is breached, so this can gate a re-extraction.
Thresholds are deliberately the ones written into ARCHITECTURE_STATUS.md; several of them
FAIL today, which is the point.

Usage:
    python3 prodmp_processing/scripts/audit_prodmp_model.py
    python3 prodmp_processing/scripts/audit_prodmp_model.py --arm right --dt-model 0.01
    python3 prodmp_processing/scripts/audit_prodmp_model.py --json audit.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG_ROOT = os.path.dirname(_HERE)
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from prodmp_processing.prodmp_core import ProDMP, ProDMPConfig  # noqa: E402
from prodmp_processing.prodmp_extractor import (  # noqa: E402
    ProDMPExtractor, compute_warping_path, ensure_quaternion_continuity,
    _quat_conjugate, _quat_multiply, _quat_to_rotvec, _rotvec_to_quat)

# Demo folders per arm. The left model is trained from the 10 Hz copies of the left
# recordings (the 100 Hz originals live in left_demos); see ARCH-33.
DEMO_DIRS = {'right': 'right_demos', 'left': 'left_demos_10hz'}

# Phase windows in seconds, matching the values quoted in ARCHITECTURE_STATUS.md.
PHASES = (('early', 1.0, 8.0), ('middle', 8.0, 20.0), ('late', 20.0, None))

OK, BAD = 'ok', 'FAIL'


class Report:
    """Collects lines and threshold verdicts so the exit code reflects the findings."""

    def __init__(self):
        self.failures = []
        self.data = {}

    def line(self, text=''):
        print(text)

    def head(self, text):
        print(f'\n{text}\n' + '-' * len(text))

    def check(self, label, value, lo, hi, unit='', fmt='{:.2f}'):
        """Record a measurement and whether it sits inside [lo, hi]."""
        good = (lo is None or value >= lo) and (hi is None or value <= hi)
        if not good:
            self.failures.append(f'{label} = {fmt.format(value)}{unit}')
        bound = []
        if lo is not None:
            bound.append(f'>= {fmt.format(lo)}')
        if hi is not None:
            bound.append(f'<= {fmt.format(hi)}')
        print(f'  {label:<52s} {fmt.format(value):>10s}{unit:<6s} '
              f'[{OK if good else BAD}, want {" and ".join(bound)}]')
        return good


def rotvec_angle(a, b):
    """Angle in degrees between two rotations given as rotation vectors."""
    q = _quat_multiply(_quat_conjugate(_rotvec_to_quat(a)), _rotvec_to_quat(b))
    return float(np.degrees(np.linalg.norm(_quat_to_rotvec(q))))


def shrink(scatter, rho, target, floor, num_basis):
    """Reproduce ProDMPExtractor._shrink_covariance for a chosen target."""
    scatter = 0.5 * (scatter + scatter.T)
    if target == 'iso':
        reg = (np.trace(scatter) / max(num_basis, 1)) * np.eye(num_basis)
    else:
        reg = np.diag(np.diag(scatter))
    sigma = (1.0 - rho) * scatter + rho * reg + floor * np.eye(num_basis)
    return 0.5 * (sigma + sigma.T)


def audit_arm(arm, args, report):
    data_dir = args.data_dir
    npz_path = os.path.join(data_dir, arm, f'{args.output_filename}_{arm}.npz')
    if not os.path.exists(npz_path):
        report.line(f'[{arm}] no model at {npz_path} -- skipped')
        return
    model = np.load(npz_path, allow_pickle=True)

    tau_padded = float(model['tau_avg'])
    mu_w, sigma_w = model['mu_w'], model['sigma_w']
    y0_nom, g_nom = model['y0_nom'], model['g_nom']
    barycentre = model['barycenter']
    taus = model['taus']
    aligned = model['aligned_trajectories']
    raw_weights = model['raw_weights']
    raw_y = model['raw_y']
    n_basis = mu_w.shape[1]
    tau_demo = float(np.mean(taus))
    m_demos = len(taus)

    core = ProDMP(ProDMPConfig(alpha_z=args.alpha_z, alpha_s=args.alpha_s,
                               num_basis=n_basis, dt=args.dt_model))
    extractor = ProDMPExtractor(alpha_z=args.alpha_z, alpha_s=args.alpha_s, dt=args.dt_extract)

    report.head(f'{arm.upper()} ARM  --  {os.path.relpath(npz_path, data_dir)}')
    report.line(f'  demonstrations        : {m_demos}, durations '
                f'{np.round(taus, 1).tolist()} s (mean {tau_demo:.2f} s)')
    report.line(f'  stored tau_avg        : {tau_padded:.3f} s '
                f'(= mean duration + {tau_padded - tau_demo:.2f} s of goal padding)')
    report.line(f'  basis functions       : {n_basis}   ridge {float(model["ridge_reg"]):.1e}   '
                f'covariance centre "{model["covariance_center"]}"')
    report.line(f'  barycentre            : {len(barycentre)} samples '
                f'({tau_demo / max(len(barycentre) - 1, 1):.4f} s apart)')

    # ---------------------------------------------------------------- grid assertion
    report.head('Grid assertion (ARCH-10): where does the demonstrated motion end?')
    report.line('  The padded array must place the last real demonstration sample at the mean')
    report.line('  demonstration duration. If it does not, the model is fitted against a motion')
    report.line('  running at the wrong speed.')
    for dt in sorted({args.dt_extract, args.dt_model}):
        ex = ProDMPExtractor(alpha_z=args.alpha_z, alpha_s=args.alpha_s, dt=dt)
        padded, tp, _ = ex._pad_trajectory(barycentre, tau_demo, dt)
        t_end = (len(barycentre) - 1) * tp / max(len(padded) - 1, 1)
        tol = max(2.0 * dt, 0.01 * tp)
        report.check(f'dt={dt:<6g} motion ends at (should be {tau_demo:.2f} s)',
                     t_end, tau_demo - tol, tau_demo + tol, ' s')

    # ---------------------------------------------------------------- reconstruction
    padded, tau_p, _ = extractor._pad_trajectory(barycentre, tau_demo, args.dt_extract)
    bary_grid = extractor._resample_to_dt_grid(padded, tau_p)
    n_fit = len(bary_grid)
    core_fit = ProDMP(ProDMPConfig(alpha_z=args.alpha_z, alpha_s=args.alpha_s,
                                   num_basis=n_basis, dt=args.dt_extract))
    _, path_fit, _ = core_fit.rollout(mu_w, tau_padded, y0_nom, g_nom,
                                      y0_d=y0_nom, g_d=g_nom, n_steps=n_fit)
    err = np.linalg.norm(bary_grid - path_fit, axis=1)

    n_steps = int(tau_padded / args.dt_model) + 1
    t_grid = np.arange(n_steps) * args.dt_model
    _, mu_t, sigma_t = core.trajectory_distribution(mu_w, sigma_w, y0_nom, g_nom,
                                                    tau_padded, n_steps=n_steps)
    seg = np.linalg.norm(np.diff(mu_t, axis=0), axis=1)
    moving = np.where(seg > args.settle_tol)[0]
    n_active = int(moving[-1]) + 2 if moving.size else len(mu_t)

    report.head('Mean path')
    report.check('reconstruction vs barycentre, mean', 1e3 * err.mean(), None, 5.0, ' mm')
    report.check('reconstruction vs barycentre, max', 1e3 * err.max(), None, 15.0, ' mm')
    report.line(f'  rollout at dt={args.dt_model}: {n_steps} samples, '
                f'{n_active} active ({100.0 * n_active / n_steps:.1f}%), '
                f'settle tail {n_steps - n_active}')
    report.check('terminal sample to goal', 1e3 * np.linalg.norm(mu_t[-1] - g_nom),
                 None, 1.0, ' mm', '{:.3f}')

    # ------------------------------------------------------- barycentre bias (ARCH-30/31)
    demo_ends = np.array([np.asarray(r, dtype=float)[-1] for r in raw_y])
    gap_to_mean = np.linalg.norm(aligned.mean(axis=0) - barycentre, axis=1)
    report.head('Barycentre bias (ARCH-30 / ARCH-31): what the smoothing did')
    report.check('nominal goal vs mean demonstration endpoint',
                 1e3 * np.linalg.norm(demo_ends.mean(axis=0) - barycentre[-1]), None, 5.0, ' mm')
    report.check('worst corner cut vs plain average of aligned demos',
                 1e3 * gap_to_mean.max(), None, 10.0, ' mm')
    report.line(f'  (worst point at {100.0 * np.argmax(gap_to_mean) / len(gap_to_mean):.0f}% '
                f'of the path)')

    # ------------------------------------------------- two estimates of the average (ARCH-23)
    w_bar = raw_weights.mean(axis=0)
    _, path_wbar, _ = core.rollout(w_bar, tau_padded, y0_nom, g_nom,
                                   y0_d=y0_nom, g_d=g_nom, n_steps=n_steps)
    two_avg = np.linalg.norm(path_wbar - mu_t, axis=1)
    report.head('Two estimates of "the average motion" (ARCH-23)')
    report.check('path of w_bar vs path of mu_w, mean', 1e3 * two_avg.mean(), None, 10.0, ' mm')
    report.check('path of w_bar vs path of mu_w, max', 1e3 * two_avg.max(), None, 20.0, ' mm')

    # ------------------------------------------------------ corridor calibration (ARCH-20/22)
    t_bary = np.linspace(0.0, tau_p, len(padded))[:len(barycentre)]
    demo_std = aligned.std(axis=0, ddof=1)
    model_std = np.sqrt(np.stack([sigma_t[:, i, i] for i in range(3)], axis=1))
    _, basis_P, _ = core.position_basis(tau_padded, n_steps=n_steps)
    lever_sq = np.sum(basis_P ** 2, axis=1)

    report.head('Corridor calibration (ARCH-20 / ARCH-22): width / real demonstration spread')
    report.line('  1.00 means the corridor is exactly as wide as the demonstrations really are.')
    ratios = {}
    for name, lo_s, hi_s in PHASES:
        hi_s = hi_s if hi_s is not None else n_active * args.dt_model
        window = (t_bary >= lo_s) & (t_bary < hi_s)
        if not window.any():
            continue
        for i, axis in enumerate('xyz'):
            ratio = float(np.median(np.interp(t_bary[window], t_grid, model_std[:, i])
                                    / np.maximum(demo_std[window, i], 1e-4)))
            ratios[f'{name}_{axis}'] = ratio
            report.check(f'{name:<7s} {axis} corridor / demo spread', ratio, 0.7, 1.4)

    # shrinkage share of the corridor variance
    report.head('Shrinkage share of the corridor variance (ARCH-20)')
    report.line('  How much of the corridor is manufactured rather than measured. The isotropic')
    report.line('  target spreads variance evenly over weights whose leverage differs ~2300:1.')
    shares = {}
    for name, lo_s, hi_s in PHASES:
        hi_s = hi_s if hi_s is not None else n_active * args.dt_model
        window = (t_grid >= lo_s) & (t_grid < hi_s)
        if not window.any():
            continue
        per_axis = []
        for d in range(3):
            dev = raw_weights[:, d, :] - mu_w[d]
            scatter = dev.T @ dev / max(m_demos - 1, 1)
            manufactured = (args.rho * np.trace(scatter) / n_basis) * lever_sq[window]
            per_axis.append(manufactured / np.maximum(sigma_t[window, d, d], 1e-30))
        shares[name] = float(np.median(np.array(per_axis)))
        report.check(f'{name:<7s} shrinkage share', 100.0 * shares[name], None, 20.0, ' %')

    ranks = [int(np.linalg.matrix_rank(raw_weights[:, d, :] - mu_w[d])) for d in range(3)]
    report.line(f'  rank of the weight scatter: {ranks} out of {n_basis} '
                f'(a corridor from {m_demos} demonstrations can bend in at most '
                f'{m_demos} independent ways -- ARCH-50)')

    # ------------------------------------------------------------------ coverage (ARCH-13)
    def coverage(sigma_per_axis, subset):
        inside = []
        active_window = (t_bary > 0.5) & (t_bary < n_active * args.dt_model)
        for k in subset:
            for i in range(3):
                mu_i = np.interp(t_bary[active_window], t_grid, mu_t[:, i])
                sd_i = np.interp(t_bary[active_window], t_grid, sigma_per_axis[:, i])
                inside.append(np.abs(aligned[k][active_window, i] - mu_i) <= 2.0 * sd_i)
        return 100.0 * float(np.mean(np.concatenate(inside)))

    report.head('Coverage: share of demonstration samples inside the +-2 sigma corridor')
    report.line('  A +-2 sigma band is defined to hold 95.4%. In-sample coverage is measured on')
    report.line('  the demonstrations the model was trained on, so it flatters the model.')
    in_sample = coverage(model_std, range(m_demos))
    report.check('in-sample', in_sample, 90.0, 97.0, ' %')

    loo = []
    for k in range(m_demos):
        keep = [j for j in range(m_demos) if j != k]
        sigma_k = np.zeros_like(sigma_w)
        for d in range(3):
            dev = raw_weights[keep, d, :] - mu_w[d]
            sigma_k[d] = shrink(dev.T @ dev / max(len(keep) - 1, 1),
                                args.rho, 'iso', args.cov_floor, n_basis)
        _, _, sig_k = core.trajectory_distribution(mu_w, sigma_k, y0_nom, g_nom,
                                                   tau_padded, n_steps=n_steps)
        std_k = np.sqrt(np.stack([sig_k[:, i, i] for i in range(3)], axis=1))
        loo.append(coverage(std_k, [k]))
    report.check('leave-one-out', float(np.mean(loo)), 90.0, 97.0, ' %')
    report.line(f'  (per held-out demonstration: {np.round(loo, 1).tolist()})')
    report.line('  NOTE: the corridor is rebuilt without the held-out demonstration, but the mean')
    report.line('  path mu_w still saw it. This is a partial leave-one-out, not a full one.')

    # --------------------------------------------------------- confidence inputs (ARCH-24)
    floor_var = args.sigma_floor_m ** 2
    eig = np.linalg.eigvalsh(sigma_t[1:n_active])
    c_r = -np.log(np.clip(eig, floor_var, None).sum(axis=1))
    binding = 100.0 * float(np.mean(model_std[1:n_active] < args.sigma_floor_m))
    report.head('What the arbitrator will see')
    report.line(f'  C_R over the reachable range: min {c_r.min():.2f}, '
                f'median {np.median(c_r):.2f}, max {c_r.max():.2f} '
                f'(cap from the {1e3 * args.sigma_floor_m:.0f} mm floor: '
                f'{-np.log(3 * floor_var):.2f})')
    report.line(f'  i.e. a typical corridor half-width of '
                f'{1e3 * np.sqrt(np.exp(-np.median(c_r)) / 3):.0f} mm')
    report.check('corridor thinner than the arbitrator floor', binding, None, 10.0, ' %')

    # ------------------------------------------------------------- wrist clock (ARCH-40)
    if 'barycenter_ori' in model.files and args.demo_dir_for(arm):
        report.head('Wrist clock (ARCH-40): is the orientation on the same clock as the position?')
        report.line('  Online, j* comes from the POSITION path and is used to read the wrist')
        report.line('  table. This rebuilds the wrist average using the position pairings and')
        report.line('  compares it with the stored one.')
        bary_ori = model['barycenter_ori']
        q0_nom = model['q0_nom']
        files = sorted(glob.glob(os.path.join(args.demo_dir_for(arm), f'demo_{arm}_*.csv')))
        accum = np.zeros_like(bary_ori)
        counts = np.zeros(len(bary_ori))
        used = 0
        for k, path in enumerate(files):
            if k >= len(raw_y):
                break
            rows = np.genfromtxt(path, delimiter=',', names=True)
            names = set(rows.dtype.names or ())
            if not {'quat_x', 'quat_y', 'quat_z', 'quat_w'}.issubset(names):
                continue
            quats = np.column_stack([rows['quat_x'], rows['quat_y'],
                                     rows['quat_z'], rows['quat_w']])
            trimmed = np.asarray(raw_y[k], dtype=float)
            quats = ensure_quaternion_continuity(quats[len(quats) - len(trimmed):])
            rotvecs = np.array([_quat_to_rotvec(_quat_multiply(_quat_conjugate(q0_nom), q))
                                for q in quats])
            rotvecs = extractor.preprocess_dataset(
                [(np.arange(len(rotvecs)) * 0.1, rotvecs)])[0][1]
            for i_demo, i_ref in compute_warping_path(trimmed, barycentre):
                accum[i_ref] += rotvecs[i_demo]
                counts[i_ref] += 1.0
            used += 1
        if used:
            synced = accum / np.maximum(counts, 1.0)[:, None]
            gaps = np.array([rotvec_angle(bary_ori[j], synced[j]) for j in range(len(bary_ori))])
            report.check('wrist gap at the same point of the path, median',
                         float(np.median(gaps)), None, 3.0, ' deg')
            report.check('wrist gap, 90th percentile',
                         float(np.percentile(gaps, 90)), None, 8.0, ' deg')
            report.line(f'  worst {gaps.max():.1f} deg, from {used} demonstrations')
            report.line(f'  wrist start offset |barycenter_ori[0]| = '
                        f'{np.degrees(np.linalg.norm(bary_ori[0])):.2f} deg '
                        f'(the runtime rollout starts at 0 -- ARCH-42)')
            ratios['wrist_gap_median'] = float(np.median(gaps))

    report.data[arm] = {
        'tau_padded': tau_padded, 'tau_demo': tau_demo, 'n_demos': m_demos,
        'n_traj': n_steps, 'n_active': n_active,
        'reconstruction_mm_mean': float(1e3 * err.mean()),
        'endpoint_bias_mm': float(1e3 * np.linalg.norm(demo_ends.mean(axis=0) - barycentre[-1])),
        'corner_cut_mm': float(1e3 * gap_to_mean.max()),
        'two_averages_mm_mean': float(1e3 * two_avg.mean()),
        'coverage_in_sample_pct': in_sample, 'coverage_loo_pct': float(np.mean(loo)),
        'shrinkage_share': shares, 'ratios': ratios, 'rank': ranks,
        'c_r': [float(c_r.min()), float(np.median(c_r)), float(c_r.max())],
    }


def main(argv=None):
    default_data = os.path.join(_PKG_ROOT, 'data')
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--arm', action='append', dest='arms',
                        choices=sorted(DEMO_DIRS), help='repeatable; default: both')
    parser.add_argument('--data-dir', default=default_data)
    parser.add_argument('--demo-dir', default=None,
                        help='override the demonstration folder (single arm only)')
    parser.add_argument('--output-filename', default='prodmp_extracted_data')
    parser.add_argument('--alpha-z', type=float, default=30.0)
    parser.add_argument('--alpha-s', type=float, default=4.0)
    parser.add_argument('--dt-extract', type=float, default=0.1,
                        help='the dt the model was fitted with (prodmp_params.yaml)')
    parser.add_argument('--dt-model', type=float, default=0.01,
                        help='the dt the arbitrator rebuilds with (arbitrator_params.yaml)')
    parser.add_argument('--rho', type=float, default=0.1, help='cov_shrinkage')
    parser.add_argument('--cov-floor', type=float, default=1e-8)
    parser.add_argument('--settle-tol', type=float, default=1e-5,
                        help='settle_motion_tol_m, per sample at --dt-model')
    parser.add_argument('--sigma-floor-m', type=float, default=0.002)
    parser.add_argument('--json', default=None, help='also write the numbers to this file')
    args = parser.parse_args(argv)
    args.arms = args.arms or sorted(DEMO_DIRS)

    def demo_dir_for(arm):
        if args.demo_dir:
            return args.demo_dir
        path = os.path.join(args.data_dir, DEMO_DIRS[arm])
        return path if os.path.isdir(path) else None
    args.demo_dir_for = demo_dir_for

    report = Report()
    print(f'ProDMP model audit  --  data_dir={args.data_dir}')
    print('Thresholds are the ones recorded in src/ARCHITECTURE_STATUS.md. Several of them are')
    print('expected to FAIL until the items listed there are fixed.')
    for arm in args.arms:
        audit_arm(arm, args, report)

    print('\n' + '=' * 78)
    if report.failures:
        print(f'{len(report.failures)} threshold(s) breached:')
        for item in report.failures:
            print(f'  - {item}')
        print('See src/ARCHITECTURE_STATUS.md for the item that owns each of these.')
    else:
        print('All thresholds met.')
    if args.json:
        with open(args.json, 'w', encoding='utf-8') as handle:
            json.dump(report.data, handle, indent=2)
        print(f'Numbers written to {args.json}')
    return 1 if report.failures else 0


if __name__ == '__main__':
    sys.exit(main())
