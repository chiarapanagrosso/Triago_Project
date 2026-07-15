#!/usr/bin/env python3
"""Resample recorded ProDMP demonstration CSVs onto a uniform time grid.

The raw recordings are left untouched. Position, velocity, and other scalar
columns are linearly interpolated; quaternion columns are interpolated with
SLERP so orientation stays on SO(3).

Example:
    python3 downsample_demo_csvs.py \
        --input-dir ../data/left_demos \
        --output-dir ../data/left_demos_10hz \
        --target-hz 10
"""

from __future__ import annotations

import argparse
import glob
import os
from typing import List, Sequence

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

QUATERNION_COLUMNS = ("quat_x", "quat_y", "quat_z", "quat_w")


def _uniform_time_grid(t: np.ndarray, target_hz: float) -> np.ndarray:
    if target_hz <= 0.0:
        raise ValueError("target_hz must be > 0")
    if len(t) < 2:
        return t.copy()

    step = 1.0 / float(target_hz)
    duration = float(t[-1] - t[0])
    n_regular = int(np.floor(duration / step)) + 1
    grid = t[0] + np.arange(n_regular, dtype=float) * step

    # Preserve the exact final timestamp. A short final interval is preferable to
    # silently shortening the demonstrated motion.
    if t[-1] - grid[-1] > 1e-9:
        grid = np.append(grid, t[-1])
    else:
        grid[-1] = t[-1]
    return grid


def _clean_rows(rows: np.ndarray, time_name: str = "time") -> np.ndarray:
    rows = np.atleast_1d(rows)
    t = np.asarray(rows[time_name], dtype=float)
    finite = np.isfinite(t)
    rows = rows[finite]
    t = t[finite]
    if len(t) < 2:
        return rows

    # Keep chronological order and remove duplicate/non-increasing timestamps.
    order = np.argsort(t, kind="stable")
    rows = rows[order]
    t = np.asarray(rows[time_name], dtype=float)
    keep = np.concatenate(([True], np.diff(t) > 1e-12))
    return rows[keep]


def _slerp_quaternions(t: np.ndarray, q: np.ndarray, t_new: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float).copy()
    norms = np.linalg.norm(q, axis=1)
    if np.any(norms < 1e-12):
        raise ValueError("encountered a zero-norm quaternion")
    q /= norms[:, None]

    # q and -q are the same rotation. Enforce one temporal hemisphere before
    # constructing the Rotation sequence to avoid artificial sign jumps.
    for i in range(1, len(q)):
        if np.dot(q[i - 1], q[i]) < 0.0:
            q[i] = -q[i]

    rotations = Rotation.from_quat(q)
    return Slerp(t, rotations)(t_new).as_quat()


def downsample_csv(path: str, output_path: str, target_hz: float) -> dict:
    rows = np.genfromtxt(path, delimiter=",", names=True)
    if rows.size == 0:
        raise ValueError("CSV is empty")

    names: Sequence[str] = rows.dtype.names or ()
    if "time" not in names:
        raise ValueError("CSV has no 'time' column")

    rows = _clean_rows(rows)
    if len(rows) < 2:
        raise ValueError("CSV has fewer than two unique timestamps")

    t = np.asarray(rows["time"], dtype=float)
    t_new = _uniform_time_grid(t, target_hz)
    output = np.empty((len(t_new), len(names)), dtype=float)

    quat_set = set(QUATERNION_COLUMNS)
    has_quaternion = quat_set.issubset(names)

    for col_idx, name in enumerate(names):
        if name == "time":
            output[:, col_idx] = t_new
        elif name in quat_set and has_quaternion:
            # Filled together below using SLERP.
            continue
        else:
            values = np.asarray(rows[name], dtype=float)
            output[:, col_idx] = np.interp(t_new, t, values)

    if has_quaternion:
        q = np.column_stack([np.asarray(rows[name], dtype=float) for name in QUATERNION_COLUMNS])
        q_new = _slerp_quaternions(t, q, t_new)
        for q_idx, name in enumerate(QUATERNION_COLUMNS):
            output[:, names.index(name)] = q_new[:, q_idx]

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.savetxt(
        output_path,
        output,
        delimiter=",",
        header=",".join(names),
        comments="",
        fmt="%.9f",
    )

    source_dt = np.diff(t)
    source_hz = 1.0 / float(np.median(source_dt[source_dt > 0]))
    return {
        "input_rows": len(t),
        "output_rows": len(t_new),
        "source_hz": source_hz,
        "target_hz": float(target_hz),
        "duration": float(t[-1] - t[0]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Resample ProDMP demo CSVs to a uniform frequency without modifying the raw files."
    )
    parser.add_argument("--input-dir", required=True, help="Directory containing source demo CSVs.")
    parser.add_argument("--output-dir", required=True, help="Separate directory for resampled CSVs.")
    parser.add_argument("--target-hz", type=float, default=10.0, help="Target sampling rate (default: 10 Hz).")
    parser.add_argument("--pattern", default="*.csv", help="Input glob pattern (default: *.csv).")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output files.")
    args = parser.parse_args()

    input_dir = os.path.abspath(os.path.expanduser(args.input_dir))
    output_dir = os.path.abspath(os.path.expanduser(args.output_dir))
    if input_dir == output_dir:
        parser.error("--output-dir must differ from --input-dir; raw recordings are intentionally preserved")

    paths: List[str] = sorted(glob.glob(os.path.join(input_dir, args.pattern)))
    if not paths:
        print(f"ERROR: no files matching {args.pattern!r} in {input_dir}")
        return 1

    print(f"Resampling {len(paths)} demonstration CSVs to {args.target_hz:g} Hz")
    print(f"  input : {input_dir}")
    print(f"  output: {output_dir}")

    failures = 0
    for path in paths:
        output_path = os.path.join(output_dir, os.path.basename(path))
        if os.path.exists(output_path) and not args.overwrite:
            print(f"SKIP  {os.path.basename(path)} (output exists; use --overwrite)")
            continue
        try:
            stats = downsample_csv(path, output_path, args.target_hz)
        except Exception as exc:
            failures += 1
            print(f"ERROR {os.path.basename(path)}: {exc}")
            continue
        print(
            f"OK    {os.path.basename(path)}: "
            f"{stats['input_rows']} -> {stats['output_rows']} rows, "
            f"source≈{stats['source_hz']:.1f} Hz -> {stats['target_hz']:.1f} Hz, "
            f"duration={stats['duration']:.3f}s"
        )

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
