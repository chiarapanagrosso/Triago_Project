#!/usr/bin/env python3
"""
bag_dump_confidence.py

Dump the arbitrator's confidence decomposition from a rosbag2 recording to a
CSV, for offline tuning of q (the Mahalanobis scale in C_H = exp(-M_Da/q))
and inspection of the C_R/C_H terms.

Unlike bag_compare_idx_jstar.py, this does NOT require
/debug_replay/idx_<arm>, so it works on a bag recorded from a REAL
teleoperation run on the full simulation stack (Gazebo + teleop_arms_sim),
not just from debug_replay_prodmp_as_human.py.

It keys every row off /arbitrator/confidence_debug_<channel> (the 11-float
bundle published by arbitrator_node.py's _build_confidence_diag) and
attaches the nearest-in-time sample of each optional scalar topic
(C_Hs, C_Rs, alpha, j_star) that is present in the bag.

Because M_Da does NOT depend on q -- q only enters at C_H = exp(-M_Da/q) --
a single recording is enough to evaluate every candidate q offline; there
is no need to re-record per value. sigma_floor DOES affect M_D, so the bag
must come from a build with the sigma_floor you intend to keep.

Usage:
  python3 bag_dump_confidence.py --bag my_bag --arm right --csv out.csv
  python3 bag_dump_confidence.py --bag my_bag --arm right --channel ang --csv out_ang.csv
"""
from __future__ import annotations

import argparse
import bisect
import csv as csv_module
import sys

import rosbag2_py
from rclpy.serialization import deserialize_message
from std_msgs.msg import Float64, Float64MultiArray

# Layout of /arbitrator/confidence_debug_{lin,ang} -- keep in sync with
# arbitrator_node.py's _build_confidence_diag.
IDX_EUCL = 0
IDX_M_D = 1
IDX_M_DA = 2
IDX_C_H = 3
IDX_SIGMA_RMS = 4
IDX_ERR = slice(5, 8)
IDX_STD = slice(8, 11)


def nearest(sorted_pairs, t_ns):
    """Value of the (t_ns, value) pair whose timestamp is closest to t_ns."""
    if not sorted_pairs:
        return float('nan')
    keys = [p[0] for p in sorted_pairs]
    i = bisect.bisect_left(keys, t_ns)
    cands = []
    if i < len(sorted_pairs):
        cands.append(sorted_pairs[i])
    if i > 0:
        cands.append(sorted_pairs[i - 1])
    return min(cands, key=lambda p: abs(p[0] - t_ns))[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bag', required=True, help='Path to the bag directory')
    parser.add_argument('--arm', default='right')
    parser.add_argument('--channel', default='lin', choices=['lin', 'ang'])
    parser.add_argument('--csv', default=None)
    args = parser.parse_args()

    conf_topic = f'/arbitrator/confidence_debug_{args.channel}'
    scalar_topics = {
        'C_Hs': f'/arbitrator/C_Hs_{args.channel}',
        'C_Rs': f'/arbitrator/C_Rs_{args.channel}',
        'alpha': f'/arbitrator/{args.arm}/alpha_{args.channel}',
        'j_star': f'/arbitrator/{args.arm}/j_star',
    }

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=args.bag, storage_id='sqlite3'),
                rosbag2_py.ConverterOptions('', ''))

    conf_samples = []
    scalars = {name: [] for name in scalar_topics}
    topic_to_name = {t: n for n, t in scalar_topics.items()}

    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        if topic == conf_topic:
            a = deserialize_message(data, Float64MultiArray).data
            if len(a) >= 11:
                conf_samples.append((t_ns, list(a)))
        elif topic in topic_to_name:
            scalars[topic_to_name[topic]].append(
                (t_ns, deserialize_message(data, Float64).data))

    if not conf_samples:
        print(f"No messages on {conf_topic} -- was the arbitrator actually "
              f"blending (tables ready, assistance arm active)?")
        sys.exit(1)

    conf_samples.sort()
    for name in scalars:
        scalars[name].sort()
    present = [n for n, v in scalars.items() if v]
    print(f"{len(conf_samples)} samples on {conf_topic}; "
          f"also found: {', '.join(present) if present else '(none)'}")

    t0 = conf_samples[0][0]
    header = ['t_s', 'euclidean_err_m', 'M_D', 'M_Da', 'C_H', 'sigma_rms',
              'err_x', 'err_y', 'err_z', 'std_x', 'std_y', 'std_z'] + present
    rows = []
    for t_ns, a in conf_samples:
        row = [(t_ns - t0) / 1e9, a[IDX_EUCL], a[IDX_M_D], a[IDX_M_DA],
               a[IDX_C_H], a[IDX_SIGMA_RMS], *a[IDX_ERR], *a[IDX_STD]]
        row += [nearest(scalars[n], t_ns) for n in present]
        rows.append(row)

    md = [r[3] for r in rows]  # M_Da column
    srt = sorted(md)
    def pct(p):
        return srt[min(len(srt) - 1, int(p / 100.0 * len(srt)))]
    print(f"M_Da over the run: min={srt[0]:.3f}  p25={pct(25):.3f}  "
          f"median={pct(50):.3f}  p75={pct(75):.3f}  p95={pct(95):.3f}  "
          f"max={srt[-1]:.3f}")

    if args.csv:
        with open(args.csv, 'w', newline='') as f:
            w = csv_module.writer(f)
            w.writerow(header)
            w.writerows(rows)
        print(f"Wrote {len(rows)} rows to {args.csv}")


if __name__ == '__main__':
    main()
