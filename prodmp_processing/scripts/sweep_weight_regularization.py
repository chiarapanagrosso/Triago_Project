#!/usr/bin/env python3
"""Sweep the ProDMP locally-weighted-regression denominator floor (lwr_reg).

This is a thin driver around validate_bimanual_prodmp.py.  It sets the
PRODMP_LWR_REG environment variable before each validation run;
ProDMPExtractor reads it when it is instantiated.

NOTE: this script used to sweep two solvers (lwr / ridge) and a PRODMP_WEIGHT_REG
penalty as well. The ridge fitting branch and weight_reg were removed -- there is
one fitting method now, and lwr_reg is its only regularisation. The filename is
kept for continuity.

Example:

python3 prodmp_processing/scripts/sweep_weight_regularization.py \
  --plot \
  --no-synthetic \
  --demo-dir /path/to/demo_csvs \
  --out-root /tmp/prodmp_weight_reg_sweep \
  --num-basis 300 \
  --alpha-s 4.0 \
  --lwr-regs 0 1e-6 1e-5 1e-4 1e-3 1e-2 1e-1

Each run writes the standard validation plots, including the std-ratio and
coverage diagnostics, to:

  <out-root>/lwr_reg_<value>/
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import validate_bimanual_prodmp as validation  # noqa: E402


def _reg_tag(value: float) -> str:
    if value == 0.0:
        return "0"
    return f"{value:.0e}".replace("+", "").replace("-", "m")


def _append_opt(argv: List[str], name: str, value) -> None:
    if value is not None:
        argv.extend([name, str(value)])


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sweep the ProDMP LWR denominator floor (lwr_reg).")
    parser.add_argument("--config", default=None, help="Path to prodmp_params.yaml.")
    parser.add_argument("--data-dir", default=None, help="Legacy data root for validation.")
    parser.add_argument("--demo-dir", default=None, help="Exact directory containing demo CSVs.")
    parser.add_argument("--out-root", required=True, help="Root directory for sweep outputs.")
    parser.add_argument("--no-synthetic", action="store_true", help="Fail if no demo CSVs are found.")
    parser.add_argument("--plot", action="store_true", help="Render validation plots for every run.")
    parser.add_argument("--lwr-regs", nargs="+", type=float,
                        default=[0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
                        help="lwr_reg values to test (the LWR denominator floor).")
    parser.add_argument("--alpha-z", type=float, default=None)
    parser.add_argument("--alpha-s", type=float, default=None)
    parser.add_argument("--num-basis", type=int, default=None)
    parser.add_argument("--basis-width", type=float, default=None)
    parser.add_argument("--dt", type=float, default=None)
    parser.add_argument("--cov-shrinkage", type=float, default=None)
    parser.add_argument("--cov-floor", type=float, default=None)
    parser.add_argument("--covariance-center", default="both", choices=["sample", "dba", "both"])
    parser.add_argument("--settle", type=float, default=None)
    parser.add_argument("--s-floor", type=float, default=None)
    parser.add_argument("--jobs", type=int, default=None)
    parser.add_argument("--dtw-window", type=int, default=None)
    args = parser.parse_args(argv)

    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    failures = []
    for reg in args.lwr_regs:
        tag = f"lwr_reg_{_reg_tag(reg)}"
        out_dir = out_root / tag
        out_dir.mkdir(parents=True, exist_ok=True)

        os.environ["PRODMP_LWR_REG"] = str(reg)

        run_args: List[str] = ["--out-dir", str(out_dir),
                               "--covariance-center", args.covariance_center]
        if args.plot:
            run_args.append("--plot")
        if args.no_synthetic:
            run_args.append("--no-synthetic")
        _append_opt(run_args, "--config", args.config)
        _append_opt(run_args, "--data-dir", args.data_dir)
        _append_opt(run_args, "--demo-dir", args.demo_dir)
        _append_opt(run_args, "--alpha-z", args.alpha_z)
        _append_opt(run_args, "--alpha-s", args.alpha_s)
        _append_opt(run_args, "--num-basis", args.num_basis)
        _append_opt(run_args, "--basis-width", args.basis_width)
        _append_opt(run_args, "--dt", args.dt)
        _append_opt(run_args, "--cov-shrinkage", args.cov_shrinkage)
        _append_opt(run_args, "--cov-floor", args.cov_floor)
        _append_opt(run_args, "--settle", args.settle)
        _append_opt(run_args, "--s-floor", args.s_floor)
        _append_opt(run_args, "--jobs", args.jobs)
        _append_opt(run_args, "--dtw-window", args.dtw_window)

        print("\n" + "=" * 90)
        print(f"SWEEP RUN: lwr_reg={reg:.3e}, out_dir={out_dir}")
        print("=" * 90)
        rc = validation.main(run_args)
        if rc != 0:
            failures.append((reg, rc))

    os.environ.pop("PRODMP_LWR_REG", None)

    print("\n" + "=" * 90)
    print("LWR REGULARISATION SWEEP SUMMARY")
    print("=" * 90)
    if failures:
        for reg, rc in failures:
            print(f"FAILED: lwr_reg={reg:.3e}, return_code={rc}")
        return 1
    print(f"All sweep runs completed. Outputs: {out_root}")
    print("Use the *_std_ratio_calibration_*.pdf and *_coverage_summary.txt files to choose the best setting.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
