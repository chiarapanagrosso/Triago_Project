#!/usr/bin/env python3
"""
bag_compare_idx_jstar.py

Offline, GUI-free replacement for plotting idx_right vs. right/j_star (and
the confidence decomposition) out of a rosbag2 recording -- e.g. one made
with:

  ros2 bag record -o idx_jstar_debug \
    /debug_replay/idx_right /arbitrator/right/j_star \
    /arbitrator/confidence_debug_lin

For each /debug_replay/idx_<arm> sample (the replay script's own rollout
index, ~10 Hz), finds the nearest-in-time /arbitrator/<arm>/j_star sample
(~200 Hz) and the nearest /arbitrator/confidence_debug_lin sample, and
prints one synchronized row per idx sample: idx, j*, their difference, and
the confidence decomposition's euclidean_err/sigma_rms at that instant.

Usage:
  python3 bag_compare_idx_jstar.py --bag idx_jstar_debug --arm right
  python3 bag_compare_idx_jstar.py --bag idx_jstar_debug --arm right --csv out.csv
"""
from __future__ import annotations

import argparse
import bisect
import csv as csv_module
import sys

import rosbag2_py
from rclpy.serialization import deserialize_message
from std_msgs.msg import Float64, Float64MultiArray

IDX_EUCL = 0
IDX_M_D = 1
IDX_M_DA = 2
IDX_C_H = 3
IDX_SIGMA_RMS = 4


def read_bag(bag_path: str, arm: str):
    reader = rosbag2_py.SequentialReader()
    storage_options = rosbag2_py.StorageOptions(uri=bag_path, storage_id='sqlite3')
    converter_options = rosbag2_py.ConverterOptions('', '')
    reader.open(storage_options, converter_options)

    idx_topic = f'/debug_replay/idx_{arm}'
    jstar_topic = f'/arbitrator/{arm}/j_star'
    conf_topic = '/arbitrator/confidence_debug_lin'

    idx_samples = []      # (t_ns, value)
    jstar_samples = []    # (t_ns, value)
    conf_samples = []     # (t_ns, euclidean_err, sigma_rms, M_D, M_Da, C_H)

    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        if topic == idx_topic:
            idx_samples.append((t_ns, deserialize_message(data, Float64).data))
        elif topic == jstar_topic:
            jstar_samples.append((t_ns, deserialize_message(data, Float64).data))
        elif topic == conf_topic:
            arr = deserialize_message(data, Float64MultiArray).data
            conf_samples.append(
                (t_ns, arr[IDX_EUCL], arr[IDX_SIGMA_RMS], arr[IDX_M_D],
                 arr[IDX_M_DA], arr[IDX_C_H]))

    idx_samples.sort()
    jstar_samples.sort()
    conf_samples.sort()
    return idx_topic, jstar_topic, idx_samples, jstar_samples, conf_samples


def nearest(sorted_samples, t_ns, key=lambda s: s[0]):
    """Return the sample in sorted_samples whose timestamp is closest to t_ns."""
    if not sorted_samples:
        return None
    keys = [key(s) for s in sorted_samples]
    i = bisect.bisect_left(keys, t_ns)
    candidates = []
    if i < len(sorted_samples):
        candidates.append(sorted_samples[i])
    if i > 0:
        candidates.append(sorted_samples[i - 1])
    return min(candidates, key=lambda s: abs(key(s) - t_ns))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bag', required=True, help='Path to the bag directory')
    parser.add_argument('--arm', default='right')
    parser.add_argument('--csv', default=None, help='Optional path to write a CSV')
    args = parser.parse_args()

    idx_topic, jstar_topic, idx_samples, jstar_samples, conf_samples = read_bag(
        args.bag, args.arm)

    if not idx_samples:
        print(f"No messages found on {idx_topic} -- check the bag/topic name.")
        sys.exit(1)
    if not jstar_samples:
        print(f"No messages found on {jstar_topic} -- check the bag/topic name.")
        sys.exit(1)

    rows = []
    for t_ns, idx_val in idx_samples:
        j_sample = nearest(jstar_samples, t_ns)
        c_sample = nearest(conf_samples, t_ns) if conf_samples else None
        j_val = j_sample[1] if j_sample else float('nan')
        err = c_sample[1] if c_sample else float('nan')
        sigma_rms = c_sample[2] if c_sample else float('nan')
        m_d = c_sample[3] if c_sample else float('nan')
        m_da = c_sample[4] if c_sample else float('nan')
        c_h = c_sample[5] if c_sample else float('nan')
        rows.append((t_ns, idx_val, j_val, j_val - idx_val, err, sigma_rms,
                     m_d, m_da, c_h))

    print(f"{'t (s)':>10}  {'idx':>7}  {'j*':>7}  {'j*-idx':>8}  "
          f"{'err (m)':>9}  {'sigma_rms (m)':>13}  {'M_D':>7}  {'M_Da':>7}  {'C_H':>7}")
    t0 = rows[0][0]
    for t_ns, idx_val, j_val, diff, err, sigma_rms, m_d, m_da, c_h in rows:
        print(f"{(t_ns - t0) / 1e9:10.2f}  {idx_val:7.1f}  {j_val:7.1f}  "
              f"{diff:+8.1f}  {err:9.4f}  {sigma_rms:13.4f}  {m_d:7.4f}  "
              f"{m_da:7.4f}  {c_h:7.4f}")

    if args.csv:
        with open(args.csv, 'w', newline='') as f:
            writer = csv_module.writer(f)
            writer.writerow(['t_s', 'idx', 'j_star', 'j_star_minus_idx',
                              'euclidean_err_m', 'sigma_rms_m', 'M_D', 'M_Da', 'C_H'])
            for t_ns, idx_val, j_val, diff, err, sigma_rms, m_d, m_da, c_h in rows:
                writer.writerow(
                    [(t_ns - t0) / 1e9, idx_val, j_val, diff, err, sigma_rms,
                     m_d, m_da, c_h])
        print(f"\nWrote {len(rows)} rows to {args.csv}")


if __name__ == '__main__':
    main()
