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
  * a PDF report with embedded plots + a methodology section (--pdf report.pdf),
  * optional standalone PNG plots if matplotlib is present (--plots).

Compare two runs (e.g. baseline vs loaded, or BEST_EFFORT vs RELIABLE):
    python3 latency_tools/latency_report.py loaded.csv --compare baseline.csv --pdf

With --compare, --pdf produces a single comparison PDF (overlaid plots + a
plain-language interpretation). All produced files (copies of the input CSVs
and the reports) are collected into one folder, 'latency_tools/results/' by
default (override with --outdir).
"""

import argparse
import csv
import math
import os
import shutil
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


METHODOLOGY = (
    "METHODOLOGY - round-trip (NTP four-timestamp) method\n"
    "\n"
    "A probe node (Docker) sends timestamped 'ping' messages to a responder\n"
    "node (robot), which echoes them straight back as 'pong'. Four timestamps\n"
    "are captured per message:\n"
    "    t0 = ping sent      (Docker clock)\n"
    "    t1 = ping received  (robot clock)\n"
    "    t2 = pong sent      (robot clock)\n"
    "    t3 = pong received  (Docker clock)\n"
    "\n"
    "From these:\n"
    "    round_trip   = (t3 - t0) - (t2 - t1)     # robot processing removed\n"
    "    one_way      ~= round_trip / 2           # assumes a symmetric path\n"
    "    clock_offset = ((t1 - t0) + (t2 - t3))/2 # robot clock - Docker clock\n"
    "\n"
    "Because every quantity is derived from a SINGLE machine's clock, the\n"
    "measurement needs NO prior clock synchronisation between the two\n"
    "computers. 'one_way' is the publish->receive delay across the network +\n"
    "DDS; 'jitter' (std-dev) is its variability, which matters most for control\n"
    "stability. The clock_offset is exactly the bias that would corrupt a\n"
    "one-way 'ros2 topic delay' reading on a timestamped topic.\n"
    "(In relay mode the offset is unavailable, but round-trip stays valid.)"
)


# Presentation-ready methodology as a structured document. Each block is a
# (kind, payload) tuple rendered by FlowDoc with proper typography (styled
# headings, wrapped paragraphs, bullet lists, formula blocks and real tables).
PALETTE = {
    "band": "#1f3b63", "rule": "#1f3b63", "head": "#1f3b63",
    "hdr_bg": "#1f3b63", "row_bg": "#eef2f7", "code_bg": "#f2f2f2",
    "muted": "#555555",
}

METHODOLOGY_BLOCKS = [
    ("title", "Cross-machine communication latency"),
    ("subtitle", "Methodology & interpretation - teleoperation (Docker) vs "
                 "QP controller (robot)"),
    ("p", "Evaluation of the communication delay between the arm teleoperation "
          "(triago_teleop_arms, running in a Docker container) and the QP "
          "controller (running on the real robot), which share a single "
          "CycloneDDS domain."),

    ("h1", "Part 1 - Methodology (Method A: round-trip / four-timestamp)"),
    ("h2", "Setup"),
    ("p", "Two small dedicated nodes are added: a probe (Docker) publishes "
          "timestamped messages on /latency/ping, and an echo/responder (robot) "
          "re-publishes them on /latency/pong. A message therefore travels "
          "Docker -> robot -> Docker, and four timestamps are captured:"),
    ("table",
     ["Symbol", "Event", "Clock"],
     [["t0", "ping sent", "Docker"],
      ["t1", "ping received", "Robot"],
      ["t2", "pong sent", "Robot"],
      ["t3", "pong received", "Docker"]],
     [0.18, 0.52, 0.30]),
    ("h2", "Formulas"),
    ("code",
     ["round_trip   = (t3 - t0) - (t2 - t1)        # robot processing removed",
      "one_way     ~= round_trip / 2               # assumes a symmetric path",
      "clock_offset = ((t1 - t0) + (t2 - t3)) / 2  # robot clock - Docker clock"]),
    ("h2", "Why this method"),
    ("p", "A naive one-way measurement (arrival on robot minus send on Docker) "
          "mixes two different clocks: if they disagree by X ms the result is "
          "wrong by X ms, and can even be negative. Method A derives every "
          "quantity from a SINGLE machine's clock (t0,t3 on Docker; t1,t2 on the "
          "robot, used only as same-machine differences). Therefore no clock "
          "synchronisation (NTP/PTP) is required to obtain a valid latency "
          "number - a major advantage on a deployed robot."),
    ("h2", "Limitations (stated honestly)"),
    ("bullet", "It measures a dedicated path, not the literal control topics. "
               "It is a representative proxy (same machines, DDS, network, "
               "domain), made representative by matching QoS (RELIABLE), message "
               "size (~400 B) and rate (100 Hz)."),
    ("bullet", "It injects a small amount of traffic (observer effect): "
               "~40 KB/s plus minor CPU - negligible vs link capacity, but "
               "non-zero."),
    ("bullet", "One-way assumes a symmetric path; round-trip and offset do not."),
    ("bullet", "Run idle (baseline) and with the full system running (loaded) "
               "to reflect realistic contention."),
    ("p", "The actual control topics can be measured directly with "
          "'ros2 topic delay' (both /qp_debug/ee_real and /qp/target_state/* "
          "carry a stamped header), but that needs synchronised clocks; "
          "Method A's measured offset quantifies the bias of such a reading."),

    ("h1", "Part 2 - Parameters reported and plotted"),
    ("h2", "Core measured quantities"),
    ("table",
     ["Parameter", "Meaning"],
     [["one-way latency", "publish-to-receive delay between the two machines"],
      ["round-trip delay", "full Docker->robot->Docker time (~2x one-way); the "
                           "delay seen by any closed loop"],
      ["clock offset", "difference between the two machine clocks"],
      ["packet loss", "fraction of pings with no reply (sequence-number gaps)"]],
     [0.26, 0.74]),
    ("h2", "Latency statistics (the distribution)"),
    ("table",
     ["Statistic", "How to read it"],
     [["min", "best case - floor set by the raw network/DDS"],
      ["mean", "average - typical case, but sensitive to spikes"],
      ["median (p50)", "middle value - typical case, robust to spikes"],
      ["p95 / p99 / p99.9", "95/99/99.9% of messages are faster - the TAIL"],
      ["max", "single worst message - worst disturbance the controller sees"],
      ["jitter (std-dev)", "spread / variability - MOST important for control"]],
     [0.26, 0.74]),
    ("p", "If the mean is much larger than the median, the distribution is "
          "skewed by spikes; the high percentiles and the max quantify those "
          "spikes, which is exactly what perturbs a control loop."),
    ("h2", "Plots"),
    ("table",
     ["Plot", "What to look for"],
     [["histogram", "tight single peak = good; long right tail = spikes"],
      ["latency over time", "are spikes one-off or periodic?"],
      ["CDF", "read any percentile directly (p95/p99 marked)"],
      ["clock offset over time", "stable = good; a slope = clock drift"],
      ["bar chart (compare)", "mean/p99/max/jitter, baseline vs loaded"]],
     [0.30, 0.70]),

    ("h1", "Part 3 - Consequences of delay (teleop in Docker <-> QP on robot)"),
    ("p", "Data flow (the loop crosses the network twice): Docker -> robot, "
          "triago_teleop_arms publishes QpTarget (desired end-effector pose) on "
          "/qp/target_state/*; robot -> Docker, the QP controller publishes "
          "QpState (real state) on /qp_debug/ee_real (visualisation and any "
          "force feedback)."),
    ("bullet", "Command lag (Docker -> robot): the robot feels sluggish / less "
               "responsive; the operator over-corrects, which can induce "
               "oscillation."),
    ("bullet", "Stale feedback (robot -> Docker): the operator (or a feedback "
               "algorithm) sees old state - critical if a haptic / force loop "
               "is present (haption_force_manager)."),
    ("bullet", "Closed-loop instability (key for bilateral teleop): delay inside "
               "a feedback loop adds phase lag; beyond a threshold it reduces "
               "the stability margin and can cause oscillation or instability. "
               "Higher gains tolerate less delay - hence passivity / "
               "wave-variable methods in haptic teleoperation."),
    ("bullet", "Jitter is worse than constant delay: controllers assume a fixed "
               "sample interval; jitter breaks it - bursty setpoints, noisier "
               "velocity estimates, jerky motion. A constant delay is easy to "
               "compensate, a random one is not."),
    ("bullet", "Spikes and safety (QP + CBF): safety constraints assume CURRENT "
               "state. A spike (e.g. ~46 ms ~= 4-5 cycles at 100 Hz) makes the "
               "safety filter act on stale state, and a delayed-then-resumed "
               "target creates a position jump -> large velocity/accel command "
               "-> jerk, limit/constraint violation, or abrupt CBF intervention."),
    ("bullet", "Packet loss x QoS: RELIABLE retransmits a lost packet -> "
               "head-of-line blocking -> latency spikes under load; BEST_EFFORT "
               "drops it -> a stale setpoint is held until the next arrives. A "
               "trade-off, now quantifiable."),
    ("h2", "Tying it to the measurements"),
    ("p", "A typical ~1 ms latency is negligible for a 10 ms control cycle, so "
          "the steady-state loop is fine. Jitter of ~2 ms and a max of ~46 ms "
          "under load are the presentable concern: occasional spikes of several "
          "control cycles that cause transient tracking errors, jerk, and (with "
          "a networked haptic loop) degraded stability. The mitigation space - "
          "QoS tuning, CPU/scheduling/real-time priority, Docker host-networking "
          "- can now be measured change-by-change."),
]

PAGE_W, PAGE_H = 8.27, 11.69  # A4 portrait, inches


class FlowDoc:
    """Minimal flowing-layout engine that renders styled blocks onto one or
    more A4 PDF pages (headings, paragraphs, bullets, code, tables)."""

    LEFT, RIGHT, TOP, BOTTOM = 0.07, 0.93, 0.95, 0.055

    def __init__(self, pdf, plt):
        self.pdf, self.plt = pdf, plt
        self.fig = self.ax = None
        self.y = 0.0
        self._new_page()

    def _new_page(self):
        if self.fig is not None:
            self.pdf.savefig(self.fig)
            self.plt.close(self.fig)
        self.fig = self.plt.figure(figsize=(PAGE_W, PAGE_H))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, 1)
        self.ax.set_ylim(0, 1)
        self.ax.axis("off")
        self.y = self.TOP

    def close(self):
        if self.fig is not None:
            self.pdf.savefig(self.fig)
            self.plt.close(self.fig)
            self.fig = None

    @staticmethod
    def _line_h(fs, spacing=1.5):
        return fs / 72.0 / PAGE_H * spacing

    def _wrap(self, text, fs, width_frac):
        import textwrap
        content_in = width_frac * PAGE_W
        char_w = 0.50 * fs / 72.0          # avg proportional char width (in)
        maxchars = max(8, int(content_in / char_w))
        return textwrap.wrap(text, maxchars) or [""]

    def _ensure(self, h):
        if self.y - h < self.BOTTOM:
            self._new_page()

    # --- block renderers -------------------------------------------------
    def title(self, text):
        fs = 17
        self._ensure(self._line_h(fs, 1.8))
        self.ax.text(self.LEFT, self.y, text, fontsize=fs, weight="bold",
                     color=PALETTE["head"], va="top")
        self.y -= self._line_h(fs, 1.9)

    def subtitle(self, text):
        fs = 10.5
        for ln in self._wrap(text, fs, self.RIGHT - self.LEFT):
            self._ensure(self._line_h(fs))
            self.ax.text(self.LEFT, self.y, ln, fontsize=fs,
                         color=PALETTE["muted"], va="top")
            self.y -= self._line_h(fs)
        self.y -= self._line_h(fs, 0.8)

    def h1(self, text):
        fs = 12
        band_h = self._line_h(fs, 2.0)
        self.y -= self._line_h(fs, 0.8)
        self._ensure(band_h + self._line_h(fs, 0.6))
        from matplotlib.patches import Rectangle
        self.ax.add_patch(Rectangle(
            (self.LEFT, self.y - band_h), self.RIGHT - self.LEFT, band_h,
            facecolor=PALETTE["band"], edgecolor="none"))
        self.ax.text(self.LEFT + 0.012, self.y - band_h / 2.0, text,
                     fontsize=fs, weight="bold", color="white", va="center")
        self.y -= band_h + self._line_h(fs, 0.5)

    def h2(self, text):
        fs = 11
        self.y -= self._line_h(fs, 0.5)
        self._ensure(self._line_h(fs, 1.6))
        self.ax.text(self.LEFT, self.y, text, fontsize=fs, weight="bold",
                     color=PALETTE["head"], va="top")
        self.y -= self._line_h(fs, 1.15)
        self.ax.plot([self.LEFT, self.RIGHT], [self.y, self.y],
                     color=PALETTE["rule"], linewidth=0.7)
        self.y -= self._line_h(fs, 0.5)

    def paragraph(self, text):
        fs = 9.5
        for ln in self._wrap(text, fs, self.RIGHT - self.LEFT):
            self._ensure(self._line_h(fs))
            self.ax.text(self.LEFT, self.y, ln, fontsize=fs, va="top")
            self.y -= self._line_h(fs)
        self.y -= self._line_h(fs, 0.6)

    def bullet(self, text):
        fs = 9.5
        indent = 0.025
        lines = self._wrap(text, fs, self.RIGHT - self.LEFT - indent)
        for i, ln in enumerate(lines):
            self._ensure(self._line_h(fs))
            if i == 0:
                self.ax.text(self.LEFT, self.y, "\u2022", fontsize=fs,
                             color=PALETTE["head"], va="top", weight="bold")
            self.ax.text(self.LEFT + indent, self.y, ln, fontsize=fs, va="top")
            self.y -= self._line_h(fs)
        self.y -= self._line_h(fs, 0.4)

    def code(self, lines):
        fs = 8.5
        lh = self._line_h(fs, 1.45)
        block_h = lh * len(lines) + lh * 0.6
        self._ensure(block_h)
        from matplotlib.patches import Rectangle
        top = self.y
        self.ax.add_patch(Rectangle(
            (self.LEFT, top - block_h), self.RIGHT - self.LEFT, block_h,
            facecolor=PALETTE["code_bg"], edgecolor="#dddddd", linewidth=0.6))
        yy = top - lh * 0.6
        for ln in lines:
            self.ax.text(self.LEFT + 0.012, yy, ln, fontsize=fs,
                         family="monospace", va="top")
            yy -= lh
        self.y = top - block_h - self._line_h(fs, 0.6)

    def table(self, headers, rows, widths):
        fs = 8.8
        lh = self._line_h(fs, 1.35)
        from matplotlib.patches import Rectangle
        xs, x = [], self.LEFT
        for w in widths:
            xs.append(x)
            x += w * (self.RIGHT - self.LEFT)

        def cell_lines(row):
            wrapped = []
            for txt, w in zip(row, widths):
                col_w = w * (self.RIGHT - self.LEFT) - 0.016
                wrapped.append(self._wrap(txt, fs, col_w))
            return wrapped

        def row_height(wrapped):
            return max(len(c) for c in wrapped) * lh + lh * 0.5

        # Header.
        hdr_wrapped = cell_lines(headers)
        hh = row_height(hdr_wrapped)
        self._ensure(hh)
        top = self.y
        self.ax.add_patch(Rectangle(
            (self.LEFT, top - hh), self.RIGHT - self.LEFT, hh,
            facecolor=PALETTE["hdr_bg"], edgecolor="none"))
        for ci, cell in enumerate(hdr_wrapped):
            yy = top - lh * 0.5
            for ln in cell:
                self.ax.text(xs[ci] + 0.012, yy, ln, fontsize=fs, weight="bold",
                             color="white", va="top")
                yy -= lh
        self.y = top - hh

        # Data rows (zebra striping).
        for ri, row in enumerate(rows):
            wrapped = cell_lines(row)
            rh = row_height(wrapped)
            self._ensure(rh)
            top = self.y
            if ri % 2 == 0:
                self.ax.add_patch(Rectangle(
                    (self.LEFT, top - rh), self.RIGHT - self.LEFT, rh,
                    facecolor=PALETTE["row_bg"], edgecolor="none"))
            for ci, cell in enumerate(wrapped):
                yy = top - lh * 0.5
                for ln in cell:
                    self.ax.text(xs[ci] + 0.012, yy, ln, fontsize=fs, va="top")
                    yy -= lh
            self.y = top - rh
        self.y -= self._line_h(fs, 0.8)

    # --- driver ----------------------------------------------------------
    def render(self, blocks):
        dispatch = {
            "title": self.title, "subtitle": self.subtitle,
            "h1": self.h1, "h2": self.h2, "p": self.paragraph,
            "bullet": self.bullet, "code": self.code,
        }
        for block in blocks:
            kind = block[0]
            if kind == "table":
                self.table(block[1], block[2], block[3])
            else:
                dispatch[kind](block[1])


def _methodology_pages(pdf, plt):
    """Render the methodology as styled, formatted A4 pages (not plain text)."""
    doc = FlowDoc(pdf, plt)
    doc.render(METHODOLOGY_BLOCKS)
    doc.close()


def make_pdf(data, loop_hz, path, label, methodology=False):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
    except ImportError:
        print("  (matplotlib not installed - cannot build PDF; "
              "install with 'pip install matplotlib')")
        return None

    ow = summarize(data["one_way"])
    rtt = summarize(data["rtt"])
    offs = [o for o in data["offset"] if o is not None]
    loss = loss_stats(data["seq"])

    def stat_line(name, s):
        return (f"  {name:<18} min={s['min']:7.3f}  mean={s['mean']:7.3f}  "
                f"med={s['median']:7.3f}  p95={s['p95']:7.3f}  "
                f"p99={s['p99']:7.3f}  max={s['max']:7.3f}  "
                f"jit={s['jitter']:6.3f}")

    summary = ["SUMMARY (milliseconds)",
               "",
               stat_line("one-way", ow),
               stat_line("round-trip", rtt)]
    if offs:
        summary.append(stat_line("clock offset", summarize(offs)))
    else:
        summary.append("  clock offset       not available (relay mode)")
    summary.append("")
    summary.append(f"  samples received   {ow['n']}")
    if loss:
        summary.append(f"  packet loss        {loss['lost']}/{loss['expected']} "
                       f"({loss['loss_pct']:.2f}%)")
    summary.append("")
    summary.append("VERDICT")
    summary.append("")
    for ln in verdict(ow, loss, loop_hz):
        summary.append(f"  {ln}")

    with PdfPages(path) as pdf:
        if methodology:
            _methodology_pages(pdf, plt)
        # --- Page 1: title, methodology, summary, verdict (text only) ---
        fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
        fig.text(0.06, 0.965, "Cross-machine latency report",
                 fontsize=18, weight="bold")
        fig.text(0.06, 0.945, f"source: {label}", fontsize=9, color="#555555")
        fig.text(0.06, 0.90, METHODOLOGY, fontsize=8.5, family="monospace",
                 va="top")
        fig.text(0.06, 0.40, "\n".join(summary), fontsize=9,
                 family="monospace", va="top")
        pdf.savefig(fig)
        plt.close(fig)

        # --- Page 2: plots ---
        fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))  # A4 landscape
        fig.suptitle(f"Latency plots - {label}", fontsize=14, weight="bold")

        ax = axes[0][0]
        ax.hist(data["one_way"], bins=40, color="#3b7dd8")
        ax.set_title("One-way latency distribution")
        ax.set_xlabel("one-way latency (ms)")
        ax.set_ylabel("count")

        ax = axes[0][1]
        ax.plot(data["ts"], data["one_way"], linewidth=0.6, color="#3b7dd8")
        ax.set_title("One-way latency over time")
        ax.set_xlabel("time since start (s)")
        ax.set_ylabel("one-way latency (ms)")

        ax = axes[1][0]
        s = sorted(data["one_way"])
        cdf = [100.0 * (i + 1) / len(s) for i in range(len(s))]
        ax.plot(s, cdf, color="#3b7dd8")
        for q in (95, 99):
            ax.axvline(pct(s, q), color="#d8643b", linestyle="--", linewidth=0.8)
            ax.text(pct(s, q), 50, f" p{q}", color="#d8643b", fontsize=8)
        ax.set_title("One-way latency CDF")
        ax.set_xlabel("one-way latency (ms)")
        ax.set_ylabel("percentile (%)")

        ax = axes[1][1]
        if offs:
            ax.plot(data["ts"], [o if o is not None else float("nan")
                                 for o in data["offset"]],
                    linewidth=0.6, color="#6aa84f")
            ax.set_title("Clock offset over time (robot - Docker)")
            ax.set_xlabel("time since start (s)")
            ax.set_ylabel("offset (ms)")
        else:
            ax.axis("off")
            ax.text(0.5, 0.5, "clock offset\nnot available\n(relay mode)",
                    ha="center", va="center", fontsize=11, color="#999999")

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        pdf.savefig(fig)
        plt.close(fig)

        d = pdf.infodict()
        d["Title"] = f"Cross-machine latency report - {label}"
        d["Subject"] = "ROS 2 QP-controller <-> teleop round-trip latency"
    return path


def make_pdf_compare(da, la, db, lb, loop_hz, path, methodology=False):
    """Two-run comparison PDF (e.g. baseline vs loaded, or BEST_EFFORT vs
    RELIABLE). la/lb are short labels for run A and run B."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
    except ImportError:
        print("  (matplotlib not installed - cannot build comparison PDF)")
        return None

    owa, owb = summarize(da["one_way"]), summarize(db["one_way"])
    lossa, lossb = loss_stats(da["seq"]), loss_stats(db["seq"])

    def cmp_line(metric):
        a, b = owa[metric], owb[metric]
        ratio = (b / a) if a else float("inf")
        return f"  {metric:<10}{a:>14.3f}{b:>14.3f}{ratio:>12.2f}x"

    lines = ["COMPARISON SUMMARY (one-way latency, milliseconds)",
             "",
             f"  {'metric':<10}{la[:14]:>14}{lb[:14]:>14}{'B/A':>12}",
             "  " + "-" * 48]
    for m in ("min", "mean", "median", "p95", "p99", "max", "jitter"):
        lines.append(cmp_line(m))
    lines.append("")
    la_loss = f"{lossa['loss_pct']:.2f}%" if lossa else "n/a"
    lb_loss = f"{lossb['loss_pct']:.2f}%" if lossb else "n/a"
    lines.append(f"  packet loss   A={la_loss}   B={lb_loss}")
    lines.append("")
    # Plain-language interpretation of the difference.
    lines.append("INTERPRETATION")
    lines.append("")
    mean_x = (owb["mean"] / owa["mean"]) if owa["mean"] else float("inf")
    jit_x = (owb["jitter"] / owa["jitter"]) if owa["jitter"] else float("inf")
    period = 1000.0 / loop_hz
    lines.append(f"  Typical (mean) latency changed {mean_x:.1f}x: "
                 f"{owa['mean']:.3f} -> {owb['mean']:.3f} ms.")
    lines.append(f"  Jitter (variability) changed {jit_x:.1f}x: "
                 f"{owa['jitter']:.3f} -> {owb['jitter']:.3f} ms.")
    lines.append(f"  Worst-case latency: {owa['max']:.3f} -> {owb['max']:.3f} ms "
                 f"(= {owb['max']/period:.1f} control periods at {loop_hz:.0f} Hz).")
    if owb["max"] > period:
        lines.append("  -> Run B has spikes exceeding one control period. The")
        lines.append("     average is fine; the TAIL (max/jitter) is the concern.")
        lines.append("     Likely CPU/scheduling contention under load, not the")
        lines.append("     raw network. Inspect the time-series for periodicity.")
    else:
        lines.append("  -> Both runs stay within one control period; healthy.")

    with PdfPages(path) as pdf:
        if methodology:
            _methodology_pages(pdf, plt)
        # Page 1: methodology + comparison table + interpretation.
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.06, 0.965, "Latency comparison report",
                 fontsize=18, weight="bold")
        fig.text(0.06, 0.945, f"A = {la}    B = {lb}", fontsize=9,
                 color="#555555")
        fig.text(0.06, 0.90, METHODOLOGY, fontsize=8.5, family="monospace",
                 va="top")
        fig.text(0.06, 0.42, "\n".join(lines), fontsize=9, family="monospace",
                 va="top")
        pdf.savefig(fig)
        plt.close(fig)

        # Page 2: overlaid plots.
        fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
        fig.suptitle("Comparison plots", fontsize=14, weight="bold")
        ca, cb = "#3b7dd8", "#d8643b"

        ax = axes[0][0]
        ax.hist(da["one_way"], bins=40, alpha=0.6, color=ca, label=la)
        ax.hist(db["one_way"], bins=40, alpha=0.6, color=cb, label=lb)
        ax.set_title("Latency distribution")
        ax.set_xlabel("one-way latency (ms)")
        ax.set_ylabel("count")
        ax.legend(fontsize=8)

        ax = axes[0][1]
        ax.plot(da["ts"], da["one_way"], linewidth=0.5, color=ca, label=la)
        ax.plot(db["ts"], db["one_way"], linewidth=0.5, color=cb, label=lb)
        ax.set_title("Latency over time")
        ax.set_xlabel("time since start (s)")
        ax.set_ylabel("one-way latency (ms)")
        ax.legend(fontsize=8)

        ax = axes[1][0]
        for d, c, lab in ((da, ca, la), (db, cb, lb)):
            s = sorted(d["one_way"])
            cdf = [100.0 * (i + 1) / len(s) for i in range(len(s))]
            ax.plot(s, cdf, color=c, label=lab)
        ax.set_title("Latency CDF")
        ax.set_xlabel("one-way latency (ms)")
        ax.set_ylabel("percentile (%)")
        ax.legend(fontsize=8)

        ax = axes[1][1]
        metrics = ["mean", "p99", "max", "jitter"]
        xa = range(len(metrics))
        xb = [x + 0.38 for x in xa]
        ax.bar(list(xa), [owa[m] for m in metrics], width=0.38, color=ca, label=la)
        ax.bar(xb, [owb[m] for m in metrics], width=0.38, color=cb, label=lb)
        ax.set_xticks([x + 0.19 for x in xa])
        ax.set_xticklabels(metrics)
        ax.set_title("Key metrics (ms)")
        ax.set_ylabel("ms")
        ax.legend(fontsize=8)

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        pdf.savefig(fig)
        plt.close(fig)

        d = pdf.infodict()
        d["Title"] = f"Latency comparison - {la} vs {lb}"
        d["Subject"] = "ROS 2 QP-controller <-> teleop round-trip latency comparison"
    return path


def main():
    p = argparse.ArgumentParser(description="Report generator for latency_probe CSV.")
    p.add_argument("csv", help="CSV produced by 'latency_probe --csv ...'")
    p.add_argument("--loop-hz", type=float, default=100.0,
                   help="Control loop rate, for the verdict (default 100).")
    p.add_argument("--out", default=None, help="Write a Markdown report (filename).")
    p.add_argument("--pdf", nargs="?", const="__auto__", default=None,
                   help="Write a PDF report (plots + methodology). With "
                        "--compare this becomes a comparison PDF. Optional "
                        "filename; defaults to <csv>.pdf / compare_<A>_vs_<B>.pdf.")
    p.add_argument("--plots", action="store_true",
                   help="Also write standalone PNG plots (needs matplotlib).")
    p.add_argument("--methodology", action="store_true",
                   help="Prepend the full methodology write-up as front pages "
                        "of the PDF (for a self-contained handout).")
    p.add_argument("--compare", default=None,
                   help="A second CSV to compare against (A/B runs).")
    p.add_argument("--outdir", default=None,
                   help="Folder for all produced files (csv copies + reports). "
                        "Defaults to 'results/' inside the latency_tools folder.")
    args = p.parse_args()

    # All produced files go into a dedicated folder. Default: latency_tools/results.
    script_dir = os.path.dirname(os.path.abspath(__file__))
    outdir = args.outdir or os.path.join(script_dir, "results")
    os.makedirs(outdir, exist_ok=True)

    def in_outdir(name):
        """Resolve a filename into outdir (absolute paths are respected)."""
        if os.path.isabs(name):
            return name
        return os.path.join(outdir, os.path.basename(name))

    def collect_csv(src):
        """Copy an input CSV into outdir so inputs+outputs live together."""
        dst = os.path.join(outdir, os.path.basename(src))
        if os.path.abspath(src) != os.path.abspath(dst):
            shutil.copy2(src, dst)
        return dst

    data = read_csv(args.csv)
    if not data["one_way"]:
        print("No samples in CSV.")
        return
    label = os.path.basename(args.csv)
    collect_csv(args.csv)
    txt, ow, rtt, offs, loss = text_report(
        data, args.loop_hz, f"LATENCY REPORT - {label}")
    print(txt)

    d2 = ow2 = label2 = None
    if args.compare:
        d2 = read_csv(args.compare)
        label2 = os.path.basename(args.compare)
        collect_csv(args.compare)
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
        out_path = in_outdir(args.out)
        with open(out_path, "w") as f:
            f.write(markdown_report(data, args.loop_hz, f"Latency report - {label}"))
        print(f"\nMarkdown report written to: {out_path}")

    if args.pdf:
        if args.compare:
            # Comparison PDF (run A = first csv, run B = --compare csv).
            la = os.path.splitext(label)[0]
            lb = os.path.splitext(label2)[0]
            name = (f"compare_{la}_vs_{lb}.pdf"
                    if args.pdf == "__auto__" else args.pdf)
            result = make_pdf_compare(data, la, d2, lb, args.loop_hz,
                                      in_outdir(name), methodology=args.methodology)
            if result:
                print(f"\nComparison PDF written to: {result}")
        else:
            name = (os.path.basename(os.path.splitext(args.csv)[0]) + ".pdf"
                    if args.pdf == "__auto__" else args.pdf)
            result = make_pdf(data, args.loop_hz, in_outdir(name), label,
                              methodology=args.methodology)
            if result:
                print(f"\nPDF report written to: {result}")

    if args.plots:
        prefix = os.path.join(outdir, os.path.basename(os.path.splitext(args.csv)[0]))
        for fn in make_plots(data, prefix):
            print(f"  plot: {fn}")

    print(f"\nAll outputs are in: {outdir}")


if __name__ == "__main__":
    main()
