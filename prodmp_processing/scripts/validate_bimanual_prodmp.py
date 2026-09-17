#!/usr/bin/env python3
"""
Arm-isolated entry point for the ProDMP bimanual validation utility.

The validation/training/plotting implementation lives in
``validate_bimanual_prodmp_impl.py``.  This entry point changes only how real
CSV demonstrations are loaded and dispatched:

* ``demo_right_*.csv`` contributes only to the right-arm model.
* ``demo_left_*.csv`` contributes only to the left-arm model.
* A genuinely synchronized bimanual CSV containing both ``left_*`` and
  ``right_*`` columns contributes one real trajectory to each arm.
* Missing-arm trajectories are never fabricated as stationary copies.

This preserves the same ProDMP extraction, DTW/DBA, covariance, rollout and
plotting pipeline for both arms while preventing cross-contamination between
separate single-arm recordings.
"""

from __future__ import annotations

import glob
import os
from typing import Dict, List

import numpy as np

import validate_bimanual_prodmp_impl as _impl
from validate_bimanual_prodmp_impl import *  # noqa: F401,F403


class _ArmIsolatedDemos:
    """Container used by the legacy main() while keeping datasets per arm."""

    def __init__(
        self,
        demos_by_arm: Dict[str, List[Dict[str, np.ndarray]]],
        files_by_arm: Dict[str, List[str]],
    ) -> None:
        self.by_arm = demos_by_arm
        self.files_by_arm = files_by_arm
        # Which arms this run actually needs; main() overwrites it from --arm.
        # Defaults to both, preserving the previous behaviour for callers that
        # never set it.
        self.arms = tuple(ARMS)

    def __len__(self) -> int:
        # main() uses one length check to decide whether there is enough real
        # data. Count only the arms being validated: taking the minimum over
        # BOTH arms meant a single-arm folder reported 0 -- and aborted -- even
        # after listing the demonstrations it had just loaded for that arm.
        return min((len(self.by_arm[arm]) for arm in self.arms), default=0)


def load_demo_csvs(demo_dir: str):
    """Load demonstrations into strictly isolated per-arm datasets.

    Standard single-arm recorder files are classified only by the explicit
    ``demo_left_`` / ``demo_right_`` filename prefix.  The previous behavior of
    filling the missing arm with a constant trajectory is intentionally
    removed because it made one arm's recordings alter the other arm's DBA,
    learned weights, covariance and rollout.
    """

    paths = sorted(glob.glob(os.path.join(demo_dir, "*.csv")))
    demos_by_arm: Dict[str, List[Dict[str, np.ndarray]]] = {
        arm: [] for arm in ARMS
    }
    taus_by_arm: Dict[str, List[float]] = {arm: [] for arm in ARMS}
    files_by_arm: Dict[str, List[str]] = {arm: [] for arm in ARMS}

    for path in paths:
        rows = np.genfromtxt(path, delimiter=",", names=True)
        if rows.size == 0:
            print(f"WARNING: skipping empty CSV: {path}")
            continue

        names = set(rows.dtype.names or [])
        if "time" not in names:
            print(f"WARNING: skipping CSV without 'time': {path}")
            continue

        t = np.atleast_1d(rows["time"]).astype(float)
        if len(t) < 5:
            print(f"WARNING: skipping too-short CSV ({len(t)} samples): {path}")
            continue

        tau = float(t[-1])
        basename = os.path.basename(path).lower()

        # True synchronized bimanual format: both arms are physically present
        # in the same recording, so each arm receives its own real trajectory.
        if {
            "left_x", "left_y", "left_z",
            "right_x", "right_y", "right_z",
        }.issubset(names):
            for arm in ARMS:
                demo: Dict[str, np.ndarray] = {
                    "time": t.copy(),
                    arm: np.column_stack([
                        rows[f"{arm}_x"],
                        rows[f"{arm}_y"],
                        rows[f"{arm}_z"],
                    ]).astype(float),
                }
                quat_cols = {
                    f"{arm}_quat_x", f"{arm}_quat_y",
                    f"{arm}_quat_z", f"{arm}_quat_w",
                }
                if quat_cols.issubset(names):
                    demo[f"{arm}_quat"] = np.column_stack([
                        rows[f"{arm}_quat_x"],
                        rows[f"{arm}_quat_y"],
                        rows[f"{arm}_quat_z"],
                        rows[f"{arm}_quat_w"],
                    ]).astype(float)

                demos_by_arm[arm].append(demo)
                taus_by_arm[arm].append(tau)
                files_by_arm[arm].append(path)
            continue

        # Standard one-arm recorder format.  The filename prefix is the source
        # of truth for which arm was actually recorded.
        if {"pos_x", "pos_y", "pos_z"}.issubset(names):
            if basename.startswith("demo_right_"):
                arm = "right"
            elif basename.startswith("demo_left_"):
                arm = "left"
            else:
                print(
                    "WARNING: skipping ambiguous single-arm CSV; expected "
                    f"'demo_left_*' or 'demo_right_*': {path}"
                )
                continue

            demo = {
                "time": t,
                arm: np.column_stack([
                    rows["pos_x"], rows["pos_y"], rows["pos_z"]
                ]).astype(float),
            }
            if {"quat_x", "quat_y", "quat_z", "quat_w"}.issubset(names):
                demo[f"{arm}_quat"] = np.column_stack([
                    rows["quat_x"], rows["quat_y"],
                    rows["quat_z"], rows["quat_w"],
                ]).astype(float)

            demos_by_arm[arm].append(demo)
            taus_by_arm[arm].append(tau)
            files_by_arm[arm].append(path)
            continue

        print(f"WARNING: skipping unsupported CSV schema: {path}")

    print("      Strict arm-isolated real-data inputs:")
    for arm in ARMS:
        print(f"      {arm}: {len(demos_by_arm[arm])} real demonstrations")
        for path in files_by_arm[arm]:
            print(f"        - {os.path.basename(path)}")

    return _ArmIsolatedDemos(demos_by_arm, files_by_arm), taus_by_arm


_original_train_arm = _impl.train_arm


def train_arm(arm, demos, taus, cfg):
    """Dispatch the unchanged ProDMP training pipeline to one arm's real data."""
    if isinstance(demos, _ArmIsolatedDemos):
        return _original_train_arm(arm, demos.by_arm[arm], taus[arm], cfg)
    return _original_train_arm(arm, demos, taus, cfg)


def main(argv=None) -> int:
    # Reuse the existing CLI, validation, extraction and plotting pipeline.
    # Only the loader and per-arm dispatch are replaced.
    _impl.load_demo_csvs = load_demo_csvs
    _impl.train_arm = train_arm
    return _impl.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
