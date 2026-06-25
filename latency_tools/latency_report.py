#!/usr/bin/env python3
"""Generate a readable latency report from latency_probe CSV output.

The probe writes per-ping samples with:
    ros2 run triago_teleop_arms latency_probe.py --count 2000 --csv run.csv

Then turn that into a full report:
    python3 latency_tools/latency_report.py run.csv --loop-hz 100

What it produces (no third-party deps required):
  * summary stats (min/mean/median/p95/p99/p99.9/max/jitter) for one-way,
    round-trip and clock offset,
  * packet-loss accounting (gaps in the seq column),
  * an ASCII histogram of one-way latency,
  * a control-loop verdict: how the worst-case latency/jitter compares to one
    control period (--loop-hz), which is what actually matters for teleop,
  * a Markdown file (--out report.md) you can commit or share,
  * optional PNG plots (histogram, time-series, CDF) if matplotlib is present
    (--plots).

Compare two runs (e.g. BEST_EFFORT vs RELIABLE):
    python3 latency_tools/latency_report.py reliable.csv --compare best_effort.csv
"""

import argparse
import csv
import math
import os
import statistics


def read_csv(path):
    """Return dict of column-lists: seq, send_time_s, one_way_ms,
    round_trip_ms, offset_ms (offset may contain None)."""
    seq, ts, ow, rtt, off = [], [], [], [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            seq.append(int(row["seq"]))
            ts.append(float(row["send_time_s"]))
            ow.append(float(row["one_way_ms"]))
            rtt.append(float(row["round_trip_ms"]))
            o = row.get("offset_ms", "")
            off.append(float(o) if o not in ("", None) else None)
    return {"seq": seq, "ts": ts, "one_way": ow, "rtt": rtt, "offset": off}


def pct(sorted_vals, q):
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = q / 100.0 * (len(sorted_vals) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def summarize(vals):
    s = sorted(vals)
    return {
        "n": len(s),
        "min": s[0],
        "mean": statistics.mean(s),
        "median": pct(s, 50),
        "p95": pct(s, 95),
        "p99": pct(s, 99),
        "p999": pct(s, 99.9),
        "max": s[-1],
        "jitter": statistics.pstdev(s) if len(s) > 1 else 0.0,
    }


def loss_stats(seq):
    """Estimate loss from gaps in the sequence numbers actually received."""
    if not seq or min(seq) < 0:
        return None  # relay/old data without usable seq
    received = set(seq)
    expected = max(seq) - min(seq) + 1
    lost = expected - len(received)
    return {"expected": expected, "received": len(received),
            "lost": lost, "loss_pct": 100.0 * lost / expected if expected else 0.0}


def ascii_hist(vals, bins=20, width=46):
    lo, hi = min(vals), max(vals)
    if math.isclose(lo, hi):
        return [f"  {lo:.3f} ms | {'#' * width} ({len(vals)})"]
    step = (hi - lo) / bins
    counts = [0] * bins
    for v in vals:
        i = min(int((v - lo) / step), bins - 1)
        counts[i] += 1
    peak = max(counts) or 1
    lines = []
    for i, c in enumerate(counts):
        edge = lo + i * step
        bar = "#" * int(round(width * c / peak))
        lines.append(f"  {edge:7.3f} | {bar:<{width}} {c}")
    return lines


def fmt(s, unit="ms"):
    return (f"min={s['min']:.3f} mean={s['mean']:.3f} median={s['median']:.3f} "
            f"p95={s['p95']:.3f} p99={s['p99']:.3f} p99.9={s['p999']:.3f} "
            f"max={s['max']:.3f} jitter={s['jitter']:.3f} {unit}")


def verdict(ow, loss, loop_hz):
    """Plain-language assessment relative to one control period."""
    period_ms = 1000.0 / loop_hz
    worst = ow["max"]
    frac = worst / period_ms
    lines = [
        f"Control loop: {loop_hz:.0f} Hz  ->  one period = {period_ms:.2f} ms",
        f"Worst-case one-way latency = {worst:.3f} ms = {frac*100:.1f}% of a period",
        f"Jitter (std) = {ow['jitter']:.3f} ms",
    ]
    if loss and loss["loss_pct"] > 0:
        lines.append(f"Packet loss = {loss['loss_pct']:.2f}% "
                     f"({loss['lost']}/{loss['expected']})")
    else:
        lines.append("Packet loss = 0%")

    if frac < 0.1 and ow["jitter"] < 0.1 * period_ms and (not loss or loss["loss_pct"] == 0):
        rating = "EXCELLENT - network latency is negligible for this loop."
    elif frac < 0.3 and (not loss or loss["loss_pct"] < 0.5):
        rating = "GOOD - latency is a small fraction of the control period."
    elif frac < 1.0:
        rating = ("MARGINAL - worst-case latency is a notable fraction of a "
                  "period; investigate jitter/QoS/networking.")
    else:
        rating = ("POOR - worst-case latency exceeds one control period; this "
                  "will affect the loop. Check networking, QoS and Docker mode.")
    lines.append(f"Assessment: {rating}")
    return lines


def text_report(data, loop_hz, title):
    ow = summarize(data["one_way"])
    rtt = summarize(data["rtt"])
    offs = [o for o in data["offset"] if o is not None]
    loss = loss_stats(data["seq"])
    out = []
    out.append("=" * 66)
    out.append(f"  {title}")
    out.append("=" * 66)
    out.append(f"  samples received : {ow['n']}")
    if loss:
        out.append(f"  packet loss      : {loss['lost']}/{loss['expected']} "
                   f"({loss['loss_pct']:.2f}%)")
    out.append("")
    out.append("  ONE-WAY latency (ms)")
    out.append("    " + fmt(ow))
    out.append("  ROUND-TRIP delay (ms)")
    out.append("    " + fmt(rtt))
    if offs:
        so = summarize(offs)
        out.append("  CLOCK OFFSET robot-probe (ms)")
        out.append("    " + fmt(so))
        out.append(f"    -> a one-way 'ros2 topic delay' reading is biased by "
                   f"~{so['median']:.3f} ms")
    else:
        out.append("  CLOCK OFFSET: not available (relay mode)")
    out.append("")
    out.append("  ONE-WAY latency distribution (ms):")
    out.extend(ascii_hist(data["one_way"]))
    out.append("")
    out.append("  VERDICT")
    for ln in verdict(ow, loss, loop_hz):
        out.append("    " + ln)
    out.append("=" * 66)
    return "\n".join(out), ow, rtt, offs, loss


def markdown_report(data, loop_hz, title):
    ow = summarize(data["one_way"])
    rtt = summarize(data["rtt"])
    offs = [o for o in data["offset"] if o is not None]
    loss = loss_stats(data["seq"])

    def row(name, s):
        return (f"| {name} | {s['min']:.3f} | {s['mean']:.3f} | "
                f"{s['median']:.3f} | {s['p95']:.3f} | {s['p99']:.3f} | "
                f"{s['max']:.3f} | {s['jitter']:.3f} |")

    md = [f"# {title}", ""]
    md.append(f"- Samples received: **{ow['n']}**")
    if loss:
        md.append(f"- Packet loss: **{loss['loss_pct']:.2f}%** "
                  f"({loss['lost']}/{loss['expected']})")
    md.append("")
    md.append("| metric | min | mean | median | p95 | p99 | max | jitter |")
    md.append("|--------|-----|------|--------|-----|-----|-----|--------|")
    md.append(row("one-way (ms)", ow))
    md.append(row("round-trip (ms)", rtt))
    if offs:
        md.append(row("clock offset (ms)", summarize(offs)))
    md.append("")
    md.append("## Verdict")
    for ln in verdict(ow, loss, loop_hz):
        md.append(f"- {ln}")
    return "\n".join(md)


def make_plots(data, prefix):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not installed - skipping PNG plots)")
        return []
    made = []

    plt.figure()
    plt.hist(data["one_way"], bins=40)
    plt.xlabel("one-way latency (ms)")
    plt.ylabel("count")
    plt.title("One-way latency distribution")
    f1 = f"{prefix}_hist.png"
    plt.savefig(f1, dpi=120, bbox_inches="tight")
    made.append(f1)

    plt.figure()
    plt.plot(data["ts"], data["one_way"], linewidth=0.6)
    plt.xlabel("time since start (s)")
    plt.ylabel("one-way latency (ms)")
    plt.title("One-way latency over time")
    f2 = f"{prefix}_timeseries.png"
    plt.savefig(f2, dpi=120, bbox_inches="tight")
    made.append(f2)

    plt.figure()
    s = sorted(data["one_way"])
    cdf = [100.0 * (i + 1) / len(s) for i in range(len(s))]
    plt.plot(s, cdf)
    plt.xlabel("one-way latency (ms)")
    plt.ylabel("percentile (%)")
    plt.title("One-way latency CDF")
    f3 = f"{prefix}_cdf.png"
    plt.savefig(f3, dpi=120, bbox_inches="tight")
    made.append(f3)
    return made


def main():
    p = argparse.ArgumentParser(description="Report generator for latency_probe CSV.")
    p.add_argument("csv", help="CSV produced by 'latency_probe --csv ...'")
    p.add_argument("--loop-hz", type=float, default=100.0,
                   help="Control loop rate, for the verdict (default 100).")
    p.add_argument("--out", default=None, help="Write a Markdown report here.")
    p.add_argument("--plots", action="store_true",
                   help="Also write PNG plots (needs matplotlib).")
    p.add_argument("--compare", default=None,
                   help="A second CSV to compare against (A/B QoS runs).")
    args = p.parse_args()

    data = read_csv(args.csv)
    if not data["one_way"]:
        print("No samples in CSV.")
        return
    label = os.path.basename(args.csv)
    txt, ow, rtt, offs, loss = text_report(
        data, args.loop_hz, f"LATENCY REPORT - {label}")
    print(txt)

    if args.compare:
        d2 = read_csv(args.compare)
        label2 = os.path.basename(args.compare)
        txt2, ow2, *_ = text_report(
            d2, args.loop_hz, f"LATENCY REPORT - {label2}")
        print("\n" + txt2)
        print("\n" + "=" * 66)
        print("  COMPARISON (one-way, ms)")
        print("=" * 66)
        print(f"  {'metric':<10}{label:>22}{label2:>22}")
        for k in ("mean", "median", "p99", "max", "jitter"):
            print(f"  {k:<10}{ow[k]:>22.3f}{ow2[k]:>22.3f}")
        print("=" * 66)

    if args.out:
        with open(args.out, "w") as f:
            f.write(markdown_report(data, args.loop_hz, f"Latency report - {label}"))
        print(f"\nMarkdown report written to: {args.out}")

    if args.plots:
        prefix = os.path.splitext(args.csv)[0]
        for fn in make_plots(data, prefix):
            print(f"  plot: {fn}")


if __name__ == "__main__":
    main()
