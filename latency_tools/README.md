# Cross-machine latency analysis (QP controller <-> arm teleop)

Tools to measure and diagnose the delay between the **real robot** (running the
QP controller) and the **Docker container** (running
`teleop_arms_robot.launch.py`), which share the same DDS / `ROS_DOMAIN_ID`.

> **Deployment note:** the measurement nodes live *inside the packages that get
> built and deployed*, not as loose scripts (loose scripts never reach the
> robot). So they ship with your normal `colcon build` + deploy:
> - robot responder  -> `triago_qp_controller` (C++ pkg, installs the script)
> - docker probe      -> `triago_teleop_arms` (installs `scripts/latency_probe.py`)
>
> This folder keeps only the docs and the pure-shell diagnostics
> (`check_network.sh`), which need no build.

## The pipeline being measured

```
   REAL ROBOT (qp_controller, 100 Hz / 10 ms loop)
        |  publishes  /qp_debug/ee_real        (QpState  - header IS stamped)
        v
   DOCKER (target_manager, 100 Hz)
        |  publishes  /qp/target_state/left    (QpTarget)
        |  publishes  /qp/target_state/right   (QpTarget)
        v
   REAL ROBOT (qp_controller targetLeft/RightCallback)
```

The teleop control loop crosses the network **twice**: `ee_real`
(robot -> docker) and `target_state/*` (docker -> robot).

## The core problem: you are comparing two clocks

A one-way delay measured as `receive_time(B) - publish_time(A)` is only correct
if both machines agree on the time. A 5 ms clock offset makes every one-way
number wrong by 5 ms (it can even go negative).

| Method | Needs clock sync? | What it gives |
|--------|-------------------|----------------|
| **A. Round-trip** — `latency_probe` + responder | **No** | one-way latency, round-trip, jitter, loss, (and clock offset in echo mode) |
| **B. Header timestamp** — `ros2 topic delay` | **Yes** | direct one-way delay on the real topics |

Run **Method A first**: it is the reliable ground truth and (in echo mode) also
reports the clock offset, which tells you how much to trust Method B.

---

## Method A — Round-trip (recommended, no clock sync needed)

Four-timestamp (NTP) scheme; each derived value uses a single clock as
reference:

```
t0 = probe send   (docker clock)
t1 = robot recv   (robot clock)
t2 = robot send   (robot clock)
t3 = probe recv   (docker clock)

round_trip  = (t3 - t0) - (t2 - t1)        # remote processing removed
one_way     ~= round_trip / 2              # assumes symmetric path
clock_offset = ((t1 - t0) + (t2 - t3)) / 2 # robot clock - probe clock
```

### Step 1 - start a responder ON THE ROBOT

**Option A1 - deployed echo node (recommended, also gives clock offset).**
After building/deploying `triago_qp_controller`:

```bash
ros2 run triago_qp_controller latency_echo.py
# mirror the control topics' QoS:
ros2 run triago_qp_controller latency_echo.py --reliability reliable --depth 10
```

**Option A2 - no-build fallback (`topic_tools relay`).** Needs no file on the
robot at all; `topic_tools` ships with ROS 2 desktop:

```bash
ros2 run topic_tools relay /latency/ping /latency/pong
```

The relay forwards the message, so the round-trip is timed entirely on the
**docker clock** -> still **clock-offset-free**. You only lose the (tiny) relay
processing subtraction and the clock-offset readout.

### Step 2 - run the probe INSIDE DOCKER

After building/deploying `triago_teleop_arms`:

```bash
ros2 run triago_teleop_arms latency_probe.py --rate 100 --count 1000
# mirror QoS + message size of QpState/QpTarget (~300-450 B):
ros2 run triago_teleop_arms latency_probe.py --rate 100 --reliability reliable --payload-bytes 400
```

The probe auto-detects echo vs relay mode and prints:

```
ONE-WAY latency
  min=0.41  mean=0.83  median=0.78  ms
  p95=1.40  p99=2.10  max=5.6  ms
  jitter (std)=0.32 ms
CLOCK OFFSET (robot clock - probe clock)
  mean=4.812 ms  median=4.800 ms       # echo mode only; "not available" with relay
```

> Match `--reliability` and `--payload-bytes` to the real topics, and use the
> same `--rate` as the control loop (100 Hz), so the numbers are representative.

### Step 3 - generate a full report (stats, histogram, verdict, plots)

Have the probe dump per-ping samples, then turn them into a report:

```bash
# in docker: record raw samples
ros2 run triago_teleop_arms latency_probe.py --count 2000 --csv run.csv

# anywhere with python3: build the report
python3 latency_tools/latency_report.py run.csv --loop-hz 100
python3 latency_tools/latency_report.py run.csv --loop-hz 100 --out report.md --plots
# a shareable PDF with plots + a methodology section (needs matplotlib):
python3 latency_tools/latency_report.py run.csv --loop-hz 100 --pdf report.pdf
```

`latency_report.py` prints summary stats (min/mean/median/p95/p99/p99.9/max/
jitter) for one-way, round-trip and clock offset, an ASCII histogram, a
packet-loss count, and a **control-loop verdict** that compares the worst-case
latency/jitter to one control period (`--loop-hz`). With `--out` it writes a
Markdown report; with `--pdf` it writes a shareable two-page PDF (methodology +
summary + verdict on page 1, histogram / time-series / CDF / clock-offset plots
on page 2); with `--plots` it writes standalone PNGs. The PDF and PNG outputs
need matplotlib (`pip install matplotlib`).

**All produced files (copies of the input CSVs and every report) are collected
into one folder: `latency_tools/results/` by default** (override with
`--outdir`). So after a run, that folder holds the CSVs and the PDF together.

To A/B two runs (e.g. baseline vs loaded, or BEST_EFFORT vs RELIABLE) and get a
**comparison PDF** (overlaid histogram / time-series / CDF / bar charts plus a
plain-language interpretation):

```bash
python3 latency_tools/latency_report.py loaded.csv --compare baseline.csv --loop-hz 100 --pdf
```

`--pdf` becomes a comparison PDF automatically when `--compare` is given. Run A
is the first CSV, run B is the `--compare` CSV.

### Self-contained presentation handout (`--methodology`)

Add `--methodology` to prepend the full methodology write-up (Method A
explanation, every parameter, and the control-delay consequences) as front
pages of the PDF, so the file is a complete handout: methodology + your real
plots + verdict.

```bash
# single run, full handout
python3 latency_tools/latency_report.py loaded.csv --loop-hz 100 --pdf --methodology
# baseline-vs-loaded comparison handout
python3 latency_tools/latency_report.py loaded.csv --compare baseline.csv --loop-hz 100 --pdf --methodology
```

The same write-up also lives as a standalone Markdown document,
[`latency_tools/METHODOLOGY.md`](METHODOLOGY.md), for reading or converting with
pandoc.

---

## Method B — Header timestamps on the real topics (needs synced clocks)

Both real topics carry a stamped header:
- `/qp_debug/ee_real` — stamped by the QP controller (already in the code).
- `/qp/target_state/{left,right}` — stamped by `target_manager` after the patch
  in this change (previously the header was empty, so `ros2 topic delay` could
  not work on this direction). **Rebuild `triago_teleop_arms`** for it to apply.

With clocks synced:

```bash
ros2 topic delay /qp_debug/ee_real       # robot -> docker  (run in docker)
ros2 topic delay /qp/target_state/right  # docker -> robot  (run on the robot)
ros2 topic delay /qp/target_state/left
```

### Synchronising the clocks
- The Docker container shares the **host kernel clock**, so sync the *host*.
- `chrony` (same source on both) gets ~1 ms on a LAN; `linuxptp` (PTP) gets
  sub-ms with NIC hardware timestamping.
- Verify with `chronyc tracking`; compare its offset to the offset reported by
  Method A.

---

## One-shot diagnostics: `check_network.sh`

Pure shell (no build). Run on **both** machines and compare:

```bash
./latency_tools/check_network.sh <PEER_IP> 5   # PEER_IP = the other machine
```

Reports: environment (`ROS_DOMAIN_ID`, `RMW_IMPLEMENTATION`,
`ROS_LOCALHOST_ONLY`, `CYCLONEDDS_URI`), clock sync, ping RTT/jitter, DDS
discovery/multicast, `ros2 topic hz/bw/delay`, and QoS on the three control
topics.

---

## What to check, and likely culprits

- **Clock offset first** (Method A, echo mode) before trusting `ros2 topic delay`.
- **`ros2 topic hz` on both ends:** publisher 100 Hz but subscriber lower/jittery
  = drops/buffering, not just latency.
- **Docker networking:** if the container is **not** on `--network host`, DDS
  traverses a NAT/bridge that adds latency and often breaks multicast discovery.
  Host networking is strongly recommended for real-time teleop.
- **QoS:** both control topics use the default **RELIABLE, KEEP_LAST depth 10**.
  Under loss, RELIABLE retransmits and can cause latency spikes; for a high-rate
  streaming command where only the latest sample matters, try **BEST_EFFORT,
  depth 1** and compare with Method A.
- **Multicast:** confirm `ros2 multicast send` / `receive` across machines; if
  it fails, set CycloneDDS `Peers` for unicast discovery.
- **Loop rates:** QP loop = 10 ms, teleop = 100 Hz; end-to-end command age also
  includes up to one loop period per side on top of network latency.
- **Socket buffers:** for bursty/high-rate data, set `CYCLONEDDS_URI` to an XML
  enlarging the receive socket buffer.

## Files / where each node lives

| Node | Package (deploys to) | How to run |
|------|----------------------|------------|
| responder | `triago_qp_controller/scripts/latency_echo.py` (robot) | `ros2 run triago_qp_controller latency_echo.py` |
| probe | `triago_teleop_arms/scripts/latency_probe.py` (docker) | `ros2 run triago_teleop_arms latency_probe.py` |
| diagnostics | `latency_tools/check_network.sh` (no build) | `./latency_tools/check_network.sh <peer_ip>` |
| report generator | `latency_tools/latency_report.py` (no build) | `python3 latency_tools/latency_report.py run.csv --loop-hz 100` |
| output folder | `latency_tools/results/` | all CSV copies + PDFs/PNGs land here (override with `--outdir`) |
| methodology doc | `latency_tools/METHODOLOGY.md` | presentation write-up; also embeddable in the PDF via `--methodology` |

No-deploy alternative to the responder: `ros2 run topic_tools relay
/latency/ping /latency/pong`.
