# Cross-machine latency analysis (QP controller <-> arm teleop)

Tools to measure and diagnose the delay between the **real robot** (running the
QP controller via `simulation.launch` / `robot.launch.py`) and the **Docker
container** (running `teleop_arms_robot.launch.py`), which share the same DDS /
`ROS_DOMAIN_ID`.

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

So the teleop control loop crosses the network **twice**:
`ee_real` (robot -> docker) and `target_state/*` (docker -> robot).

## The core problem: you are comparing two clocks

A one-way delay measured as `receive_time(machineB) - publish_time(machineA)`
is only correct if both machines agree on the time. A 5 ms clock offset makes
every one-way number wrong by 5 ms (it can even go negative). There are two
ways to deal with this, and this folder supports both.

| Method | Needs clock sync? | What it gives |
|--------|-------------------|----------------|
| **A. Round-trip (NTP)** — `latency_echo.py` + `latency_probe.py` | **No** | one-way latency, round-trip, jitter, loss, **and** the clock offset |
| **B. Header timestamp** — `ros2 topic delay` / `check_network.sh` | **Yes** | direct one-way delay on the real topics |

Recommended: run **Method A first**. It is the reliable ground truth and it
also tells you the clock offset, which then tells you how much to trust
Method B.

---

## Method A — Round-trip, no clock sync needed (recommended)

Uses the IEEE-1588 / NTP four-timestamp trick so each derived quantity uses a
single clock as reference:

```
t0 = probe send   (probe/docker clock)
t1 = robot recv   (robot clock)
t2 = robot send   (robot clock)
t3 = probe recv   (probe/docker clock)

round_trip  = (t3 - t0) - (t2 - t1)        # remote processing removed
one_way     ~= round_trip / 2              # assumes symmetric path
clock_offset = ((t1 - t0) + (t2 - t3)) / 2 # robot clock - probe clock
```

There are two ways to provide the robot-side responder. **Pick A1 if you cannot
copy new files onto the robot** (recommended for deployed robots); pick A2 if
you also want the clock offset.

### A1. No-deploy responder: `topic_tools relay` (nothing to install/copy)

`topic_tools` ships with every ROS 2 desktop install, so this needs **no file
on the robot** — just a shell:

```bash
# ON THE ROBOT (no custom script needed):
ros2 run topic_tools relay /latency/ping /latency/pong
```

```bash
# INSIDE DOCKER:
python3 latency_tools/latency_probe.py --rate 100 --count 1000
```

The relay simply forwards the message, so the round-trip is timed entirely on
the **Docker clock** -> it is still **clock-offset-free**. You get one-way
latency, round-trip, jitter and packet loss. The only things you lose vs A2 are
the (tiny) relay processing subtraction and the clock-offset readout.

> If `topic_tools` is missing on the robot, install with
> `sudo apt install ros-$ROS_DISTRO-topic-tools`, or use A2.

### A2. Full responder: `latency_echo.py` (also reports clock offset)

Use this only if you can run the script on the robot (e.g. include it in your
deployment, or copy it once with `scp`/`docker cp`). It additionally removes
the remote processing time and recovers the clock offset.

```bash
# ON THE ROBOT (same shell env as the QP controller):
python3 latency_tools/latency_echo.py
# To characterise the control topics, mirror their QoS:
python3 latency_tools/latency_echo.py --reliability reliable --depth 10
```

```bash
# INSIDE DOCKER:
python3 latency_tools/latency_probe.py --rate 100 --count 1000
# Mirror QoS + message size of QpState/QpTarget (~300-450 B):
python3 latency_tools/latency_probe.py --rate 100 --reliability reliable --payload-bytes 400
```

The probe auto-detects which responder is in use and prints a report:

```
ONE-WAY latency
  min=0.41  mean=0.83  median=0.78  ms
  p95=1.40  p99=2.10  max=5.6  ms
  jitter (std)=0.32 ms
CLOCK OFFSET (robot clock - probe clock)
  mean=4.812 ms  median=4.800 ms       # (A2 only; "not available" in A1/relay)
```

> Match `--reliability` and `--payload-bytes` to the real topics so the numbers
> are representative. Run at the same `--rate` as the control loop (100 Hz).

---

## Method B — Header timestamps on the real topics (needs synced clocks)

Both real topics now carry a stamped header:
- `/qp_debug/ee_real` — stamped by the QP controller (already in the code).
- `/qp/target_state/{left,right}` — stamped by `target_manager` **after the
  patch in this change** (previously the header was left empty, so
  `ros2 topic delay` could not work on this direction). **Rebuild
  `triago_teleop_arms` for the patch to take effect.**

Then, with clocks synced (see below):

```bash
# robot -> docker  (run inside docker)
ros2 topic delay /qp_debug/ee_real

# docker -> robot  (run on the robot)
ros2 topic delay /qp/target_state/right
ros2 topic delay /qp/target_state/left
```

### Synchronising the clocks

- The Docker container shares the **host kernel clock**, so sync the *host*,
  not the container.
- `chrony` (point both machines at the same source) gets ~1 ms on a LAN.
- `linuxptp` (PTP, IEEE-1588) gets sub-millisecond if NICs support hardware
  timestamping — appropriate for a tight control loop.
- Verify with `chronyc tracking`; compare its offset to the offset reported by
  Method A.

---

## One-shot diagnostics: `check_network.sh`

Run on **both** machines and compare:

```bash
# inside docker, PEER_IP = robot IP
./latency_tools/check_network.sh 192.168.x.x 5
# on the robot, PEER_IP = docker-host IP
./latency_tools/check_network.sh 192.168.y.y 5
```

It reports, in order:
1. **Environment** — `ROS_DOMAIN_ID`, `RMW_IMPLEMENTATION`, `ROS_LOCALHOST_ONLY`,
   `CYCLONEDDS_URI` (must match across machines).
2. **Clock sync** — chrony/ntp offset (the bias of Method B).
3. **Reachability** — `ping` RTT + jitter, route/interface to the peer.
4. **DDS discovery / multicast** — participant list + how to test multicast.
5. **Topic rate** — `ros2 topic hz` on the three control topics.
6. **Bandwidth** — `ros2 topic bw`.
7. **One-way delay** — `ros2 topic delay` (Method B).
8. **QoS profiles** — `ros2 topic info --verbose` to catch mismatches.

---

## What to check, and likely culprits in this setup

- **Clock offset first.** Establish it with Method A before trusting any
  `ros2 topic delay` reading.
- **`ros2 topic hz` on both ends.** If the robot publishes `ee_real` at 100 Hz
  but docker sees 70 Hz with high jitter, you have drops/buffering, not just
  latency.
- **Docker networking.** If the container is **not** on `--network host`, DDS
  goes through a NAT/bridge that adds latency and frequently breaks multicast
  discovery. Host networking is strongly recommended for real-time teleop.
- **QoS choice.** Both control topics currently use the **default RELIABLE,
  KEEP_LAST depth 10** profile. Under packet loss, RELIABLE retransmits and can
  cause head-of-line blocking / latency spikes. For a high-rate streaming
  control signal where only the latest sample matters, consider **BEST_EFFORT,
  depth 1**. Use Method A with both settings to compare.
- **Multicast.** Confirm `ros2 multicast send` / `ros2 multicast receive` work
  across the two machines; if not, configure CycloneDDS `Peers` for unicast
  discovery.
- **Loop rates.** QP loop = 10 ms (100 Hz), teleop = 100 Hz. End-to-end
  command age also includes up to one loop period on each side on top of the
  network latency.
- **Socket buffers (CycloneDDS).** For bursty/high-rate data, set
  `CYCLONEDDS_URI` to an XML that enlarges the receive socket buffer.

## Files

| File | Runs on | Purpose |
|------|---------|---------|
| `latency_echo.py`  | robot  | full responder (A2): echoes pings, enables clock-offset readout. Needs the file on the robot. |
| `latency_probe.py` | docker | sends pings, prints one-way/RTT/jitter/loss (and offset in A2) |
| `check_network.sh` | both   | environment + clock + network + topic diagnostics |

> **No-deploy tip:** if you can't put files on the robot, you don't need
> `latency_echo.py` at all — use `ros2 run topic_tools relay /latency/ping
> /latency/pong` on the robot (method A1) and only `latency_probe.py` in docker.
