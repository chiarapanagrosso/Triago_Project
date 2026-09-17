#!/usr/bin/env python3
"""
static_plot_shared_autonomy.py

STATIC (offline, non-animated) plots of the shared-control parameters from a
recorded run. This is the offline counterpart of
shared_autonomy_arbitrator/live_plotter_shared_autonomy.py: same quantities,
but rendered once to PNG from a finished recording instead of animated from
live subscriptions, so a run can be analysed after the fact.

INPUT is the CSV written by bag_dump_confidence.py, NOT the bag itself. That
is deliberate: bag_dump_confidence.py already owns the rosbag2 reader and the
/arbitrator/confidence_debug_<channel> bundle layout (which must stay in sync
with arbitrator_node.py's _build_confidence_diag), so duplicating either here
would create a second thing to keep in sync. It also means this script needs
only numpy + matplotlib -- no ROS environment required.

Usage:
  # 1. dump the bag (needs ROS sourced)
  python3 bag_dump_confidence.py --bag my_bag --arm right --channel lin --csv run_lin.csv
  python3 bag_dump_confidence.py --bag my_bag --arm right --channel ang --csv run_ang.csv
  # 2. plot (no ROS needed)
  python3 static_plot_shared_autonomy.py --csv run_lin.csv --out run_lin
  python3 static_plot_shared_autonomy.py --csv run_ang.csv --out run_ang --channel ang

Two figures are written:
  <out>_blend.png     the blend law itself -- alpha and its two terms, C_Rs,
                      C_Hs, C_H/M_Da. These are the shared-control params.
  <out>_geometry.png  what drives them -- tube width, per-axis deviation
                      against the learned tube, M_D vs M_Da, and phase j*.

A run whose reference stops advancing (j* frozen while the operator input has
gone quiet) is shaded in every panel: numbers from that region describe a
parked arm, not the control law, and reading them as if the arm were moving
has repeatedly caused misdiagnosis.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')          # headless: write files, never open a window
import matplotlib.pyplot as plt

ALPHA_MAX_DEFAULT = 0.8
C_HS_CEILING = 0.5             # C_Hs = 0.5*(1-C_H) is bounded above by 0.5


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def moving_mask(j_star, t):
    """True where j* is still advancing.

    j* frozen for the remainder of the run means the arbitrator's reference
    stopped (typically the synthetic/real operator went quiet and the
    human_active deadband gate zeroed alpha), so x_ref no longer integrates.
    Everything after that point is a parked arm repeating one sample.
    """
    if j_star is None:
        return np.ones_like(t, dtype=bool)
    last = np.flatnonzero(np.diff(j_star) != 0)
    if last.size == 0:
        return np.ones_like(t, dtype=bool)
    m = np.zeros_like(t, dtype=bool)
    m[:last[-1] + 1] = True
    return m


def shade_frozen(ax, t, mov):
    if mov.all():
        return
    ax.axvspan(t[mov][-1], t[-1], color='0.85', zorder=0)


def load(path):
    raw = np.genfromtxt(path, delimiter=',', names=True)
    if raw.dtype.names is None or raw.size == 0:
        sys.exit(f"{path}: no rows / unreadable")
    return {n: np.atleast_1d(raw[n]) for n in raw.dtype.names}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--csv', required=True,
                   help='CSV from bag_dump_confidence.py')
    p.add_argument('--out', required=True,
                   help='Output prefix; writes <out>_blend.png and <out>_geometry.png')
    p.add_argument('--channel', default='lin', choices=['lin', 'ang'],
                   help='Which channel this CSV is (sets units: m/cm vs rad/deg)')
    p.add_argument('--gain', type=float, default=None,
                   help='c_r_sigmoid_gain for this channel, to draw the C_Rs '
                        'clamp lines. Inferred from the data if omitted.')
    p.add_argument('--alpha-max', type=float, default=ALPHA_MAX_DEFAULT)
    args = p.parse_args()

    c = load(args.csv)
    t = c['t_s'] - c['t_s'][0]
    ang = args.channel == 'ang'
    scale, unit = (180.0 / np.pi, 'deg') if ang else (100.0, 'cm')

    js = c.get('j_star')
    mov = moving_mask(js, t)
    have = lambda k: k in c

    # C_Rs clamps at +-gain by construction (_scale_C_R_median); if the run
    # reached a clamp the extreme value IS the gain.
    if args.gain is not None:
        gain = args.gain
    elif have('C_Rs'):
        gain = float(np.ceil(max(abs(c['C_Rs'].min()), abs(c['C_Rs'].max()))))
    else:
        gain = 10.0

    # ---------------- Figure 1: the blend law ----------------------------
    fig, ax = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
    fig.suptitle(f'Shared-control parameters ({args.channel} channel) — {args.csv}',
                 fontsize=13)

    if have('C_Rs') and have('C_Hs'):
        rob = 0.5 * sigmoid(c['C_Rs'])
        hum = c['C_Hs']
        ax[0].plot(t, rob, label=r'robot term  $0.5\,\sigma(C_{Rs})$', lw=1.2)
        ax[0].plot(t, hum, label=r'human term  $C_{Hs}$', lw=1.2)
        if have('alpha'):
            ax[0].plot(t, c['alpha'], 'k', lw=1.6, label=r'$\alpha$ (as applied)')
        ax[0].axhline(args.alpha_max, color='r', ls='--', lw=1,
                      label=fr'$\alpha_{{max}}$ = {args.alpha_max}')
        ax[0].axhline(0.5, color='0.6', ls=':', lw=1, label='0.5 = each term\'s ceiling')
        ax[0].set_ylabel(r'$\alpha$ contribution')
        ax[0].set_title(r'Blend law   $\alpha = 0.5\,\sigma(C_{Rs}) + C_{Hs}$   '
                        '(gap between the black line and the sum = the human_active gate)',
                        fontsize=10)
        ax[0].legend(fontsize=8, ncol=2, loc='upper right')

    if have('C_Rs'):
        ax[1].plot(t, c['C_Rs'], lw=1.2, color='tab:blue')
        ax[1].axhline(0, color='k', lw=1)
        ax[1].axhline(+gain, color='r', ls='--', lw=1)
        ax[1].axhline(-gain, color='r', ls='--', lw=1, label=f'clamps at $\\pm$gain = {gain:g}')
        ax[1].set_ylabel(r'$C_{Rs}$')
        ax[1].set_title('Robot confidence $C_{Rs}$ — 0 is the trajectory\'s MEDIAN tube '
                        'width; negative = tube here is wider than typical', fontsize=10)
        ax[1].legend(fontsize=8, loc='upper right')

    if have('C_Hs'):
        ax[2].plot(t, c['C_Hs'], lw=1.2, color='tab:orange')
        ax[2].axhline(C_HS_CEILING, color='r', ls='--', lw=1, label='ceiling 0.5')
        ax[2].set_ylabel(r'$C_{Hs}$')
        ax[2].set_ylim(0, max(0.52, float(c['C_Hs'].max()) * 1.1))
        ax[2].set_title(r'Human confidence $C_{Hs} = 0.5(1-C_H)$ — how far the operator '
                        'has strayed, in tube-widths', fontsize=10)
        ax[2].legend(fontsize=8, loc='upper right')

    if have('C_H') and have('M_Da'):
        ax[3].plot(t, c['C_H'], lw=1.2, color='tab:green', label=r'$C_H = e^{-M_{Da}/q}$')
        ax[3].set_ylabel(r'$C_H$')
        ax[3].set_ylim(0, 1.05)
        a2 = ax[3].twinx()
        a2.plot(t, c['M_Da'], lw=1.0, color='tab:red', alpha=0.7, label=r'$M_{Da}$')
        a2.set_ylabel(r'$M_{Da}$  (tube-widths)', color='tab:red')
        a2.tick_params(axis='y', colors='tab:red')
        ax[3].set_title(r'Human-confidence chain: $M_{Da}$ (red, right axis) drives $C_H$ (green)',
                        fontsize=10)
        ax[3].legend(fontsize=8, loc='lower left')

    for a in ax:
        a.grid(True, ls='--', alpha=0.4)
        shade_frozen(a, t, mov)
    ax[-1].set_xlabel('t (s)      [grey band = reference frozen, arm parked]')
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(f'{args.out}_blend.png', dpi=130)
    print(f'wrote {args.out}_blend.png')

    # ---------------- Figure 2: the geometry -----------------------------
    fig2, bx = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
    fig2.suptitle(f'What drives them — geometry ({args.channel} channel)', fontsize=13)

    if have('sigma_rms'):
        bx[0].plot(t, c['sigma_rms'] * scale, 'k', lw=1.4, label=r'$\sigma_{rms}$ (tube half-width)')
        for a_, col in zip('xyz', ['tab:red', 'tab:green', 'tab:blue']):
            if have('std_' + a_):
                bx[0].plot(t, c['std_' + a_] * scale, lw=1, alpha=0.7, color=col,
                           label=fr'$\sigma_{a_}$')
        bx[0].set_ylabel(f'tube ({unit})')
        bx[0].set_title('Learned tube width at the current phase — wide = demonstrations '
                        'disagreed, narrow = they all did the same thing', fontsize=10)
        bx[0].legend(fontsize=8, ncol=4, loc='upper right')

    for a_, col in zip('xyz', ['tab:red', 'tab:green', 'tab:blue']):
        if have('err_' + a_) and have('std_' + a_):
            bx[1].plot(t, c['err_' + a_] * scale, lw=1.1, color=col, label=fr'err$_{a_}$')
            bx[1].fill_between(t, -c['std_' + a_] * scale, c['std_' + a_] * scale,
                               color=col, alpha=0.12)
    bx[1].axhline(0, color='k', lw=1)
    bx[1].set_ylabel(f'deviation ({unit})')
    bx[1].set_title('Reference minus learned mean, per axis, against that axis\' '
                    r'$\pm1\sigma$ band (shaded). Inside the band = unremarkable.', fontsize=10)
    bx[1].legend(fontsize=8, ncol=3, loc='upper right')

    if have('M_D') and have('M_Da'):
        bx[2].plot(t, c['M_D'], lw=0.8, alpha=0.5, label=r'$M_D$ (instantaneous)')
        bx[2].plot(t, c['M_Da'], lw=1.5, label=r'$M_{Da}$ (averaged, $T_f$ ticks)')
        if have('euclidean_err_m'):
            b2 = bx[2].twinx()
            b2.plot(t, c['euclidean_err_m'] * scale, color='0.5', lw=1, ls=':',
                    label=f'raw error ({unit})')
            b2.set_ylabel(f'raw error ({unit})', color='0.4')
        bx[2].set_ylabel(r'$M_D$ (tube-widths)')
        bx[2].set_title('Mahalanobis distance vs raw error — divergence between the two '
                        'IS the tube-width normalisation at work', fontsize=10)
        bx[2].legend(fontsize=8, loc='upper left')

    if js is not None:
        bx[3].plot(t, js, lw=1.4, color='tab:purple', label=r'$j^*$ (arbitrator phase)')
        if have('idx'):
            bx[3].plot(t, c['idx'], lw=1.0, ls='--', color='0.5', label='replay rollout idx')
        bx[3].set_ylabel(r'$j^*$')
        bx[3].set_title('Phase progress — a flat $j^*$ means the reference stopped advancing',
                        fontsize=10)
        bx[3].legend(fontsize=8, loc='upper left')

    for a in bx:
        a.grid(True, ls='--', alpha=0.4)
        shade_frozen(a, t, mov)
    bx[-1].set_xlabel('t (s)      [grey band = reference frozen, arm parked]')
    fig2.tight_layout(rect=[0, 0, 1, 0.98])
    fig2.savefig(f'{args.out}_geometry.png', dpi=130)
    print(f'wrote {args.out}_geometry.png')

    # ---------------- numeric summary over the MOVING phase --------------
    n_mov = int(mov.sum())
    print(f'\nMoving phase: {n_mov} of {len(t)} samples '
          f'({t[mov][-1] if n_mov else 0:.1f} s of {t[-1]:.1f} s). '
          f'Summary over the moving phase only:')
    for name, key, k in [('alpha', 'alpha', 1), ('C_Rs', 'C_Rs', 1),
                         ('C_Hs', 'C_Hs', 1), ('C_H', 'C_H', 1),
                         ('M_Da', 'M_Da', 1), (f'err ({unit})', 'euclidean_err_m', scale),
                         (f'tube ({unit})', 'sigma_rms', scale)]:
        if have(key):
            v = c[key][mov] * k
            print(f'   {name:<14} p10 {np.percentile(v,10):9.4f}  '
                  f'p50 {np.percentile(v,50):9.4f}  p90 {np.percentile(v,90):9.4f}  '
                  f'max {v.max():9.4f}')
    if have('C_Rs'):
        rob = 0.5 * sigmoid(c['C_Rs'][mov])
        print(f'   {"robot term":<14} p10 {np.percentile(rob,10):9.4f}  '
              f'p50 {np.percentile(rob,50):9.4f}  p90 {np.percentile(rob,90):9.4f}  '
              f'max {rob.max():9.4f}   (of 0.5)')
        print(f'   C_Rs at the -{gain:g} clamp for '
              f'{100*(c["C_Rs"][mov] <= -gain + 1e-6).mean():.1f}% of the moving phase')


if __name__ == '__main__':
    main()
