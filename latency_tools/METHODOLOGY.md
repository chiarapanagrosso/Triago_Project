# Cross-machine communication latency — methodology & interpretation

Evaluation of the communication delay between the **arm teleoperation**
(`triago_teleop_arms`, running inside a Docker container) and the **QP
controller** (running on the real robot), which share a single CycloneDDS
domain.

---

## Part 1 — Methodology (Method A: round-trip / NTP four-timestamp)

### Setup

Two machines share a CycloneDDS domain:
- the **robot**, running the QP controller, and
- the **Docker container**, running `triago_teleop_arms`.

Two small dedicated nodes are added for the measurement:
- a **probe** (Docker) that publishes timestamped messages on `/latency/ping`;
- an **echo / responder** (robot) that immediately re-publishes them on
  `/latency/pong`.

A message therefore travels **Docker → robot → Docker**, and four timestamps
are captured:

| Symbol | Event          | Clock used |
|--------|----------------|------------|
| t0     | ping sent      | Docker     |
| t1     | ping received  | Robot      |
| t2     | pong sent      | Robot      |
| t3     | pong received  | Docker     |

### Formulas

```
round_trip   = (t3 - t0) - (t2 - t1)        # robot processing removed
one_way      ~= round_trip / 2              # assumes a symmetric path
clock_offset = ((t1 - t0) + (t2 - t3)) / 2  # robot clock - Docker clock
```

- `(t2 - t1)` is the time spent being processed on the robot; subtracting it
  isolates pure transport time.
- One-way latency is half the round-trip (under a symmetric-path assumption).
- The clock offset between the two machines falls out of the same algebra.

### Why this method

A naive one-way measurement, `arrival_time(robot) - send_time(Docker)`, mixes
**two different clocks**: if they disagree by *X* ms, the result is wrong by
*X* ms (and can even be negative). Method A computes **every quantity from a
single machine's clock** (t0,t3 on Docker; t1,t2 on the robot, used only as
same-machine differences). Therefore **no clock synchronisation (NTP/PTP) is
required** to obtain a valid latency number — a major practical advantage on a
deployed robot.

### Limitations (stated honestly)

1. **It measures a dedicated path, not the literal control topics.** It is a
   *representative proxy*: same machines, same DDS/network, same domain. It is
   made representative by matching the control topics' **QoS (RELIABLE)**,
   **message size (~400 B)** and **rate (100 Hz)**.
2. **It injects a small amount of traffic** (observer effect): ~40 KB/s plus
   minor CPU — negligible versus link capacity, but non-zero.
3. **One-way assumes a symmetric path** (uplink ~ downlink). Round-trip and
   offset do not depend on this assumption.
4. The test is run **idle (baseline)** and **with the full system running
   (loaded)** so results reflect realistic contention.

> The actual control topics can be measured directly with `ros2 topic delay`
> (both `/qp_debug/ee_real` and `/qp/target_state/*` carry a stamped header),
> but that requires synchronised clocks; Method A's measured offset quantifies
> the bias of such a reading.

---

## Part 2 — Parameters reported and plotted

### Core measured quantities

| Parameter         | Definition                                                | Why it matters |
|-------------------|-----------------------------------------------------------|----------------|
| One-way latency   | Publish-to-receive delay between the two machines         | How late each message is |
| Round-trip delay  | Full Docker→robot→Docker time (remote processing removed) | ~2x one-way; delay seen by any closed loop |
| Clock offset      | Difference between the two machine clocks                 | Bias of any `ros2 topic delay` reading |
| Packet loss       | Fraction of pings with no reply (sequence-number gaps)    | Lost messages = missed setpoints/state |

### Latency statistics (the distribution)

A single average hides the behaviour that matters for control, so the full
distribution is reported:

| Statistic        | Meaning                                  | How to read it |
|------------------|------------------------------------------|----------------|
| min              | Best case                                | Floor set by raw network/DDS |
| mean             | Average                                  | Typical case, but sensitive to spikes |
| median (p50)     | Middle value                             | Typical case, robust to spikes |
| p95 / p99 / p99.9| 95/99/99.9% of messages are faster       | The tail — how bad the occasional message gets |
| max              | Single worst message                     | Worst disturbance the controller could see |
| jitter (std-dev) | Spread / variability                     | Most important for control: predictability |

If mean >> median, the distribution is skewed by spikes; the high percentiles
and max quantify those spikes, which is exactly what perturbs a control loop.

### Plots

| Plot                  | Shows                                          | Look for |
|-----------------------|------------------------------------------------|----------|
| Histogram             | How often each latency value occurs            | Tight single peak good; long right tail = spikes |
| Latency over time     | Latency of each message vs. time               | Are spikes one-off or periodic? |
| CDF                   | % of messages under a latency (p95/p99 marked) | Read any percentile; long flat tail = rare big delays |
| Clock offset vs time  | Drift between the two clocks                    | Stable good; sloping = drift |
| Bar chart (compare)   | mean/p99/max/jitter, baseline vs loaded         | How much load degrades the link |

---

## Part 3 — Consequences of delay (teleop in Docker ↔ QP controller on robot)

Data flow (the loop crosses the network twice):
- **Docker → robot:** `triago_teleop_arms` publishes `QpTarget` (desired
  end-effector pose) on `/qp/target_state/*`.
- **Robot → Docker:** the QP controller publishes the real state `QpState` on
  `/qp_debug/ee_real` (visualisation and any feedback, e.g. the Haption force
  loop).

### 1. Command lag (Docker → robot)
The operator's intended motion reaches the robot late: the robot feels
**sluggish / less responsive**, prompting over-correction that can induce
oscillation.

### 2. Stale feedback (robot → Docker)
The state the operator (or a feedback algorithm) sees is **old**. Critical if a
**haptic / force-feedback loop** is present (`haption_force_manager`): forces
are rendered from outdated robot state.

### 3. Closed-loop instability (most important for bilateral teleop)
Delay **inside a feedback loop** (operator → robot → force feedback → operator)
adds **phase lag**. Beyond a threshold it **reduces the stability margin and can
cause sustained oscillation or instability** — a well-known result in bilateral
teleoperation. Higher feedback gains tolerate less delay; this is why haptic
systems use passivity / wave-variable methods to remain stable under delay.

### 4. Jitter is worse than constant delay
Digital controllers assume a roughly fixed sample interval. **Jitter breaks
that assumption:** setpoints arrive in irregular bursts, velocity/derivative
estimates become noisier, and motion becomes **jerky**. A constant delay is
easy to compensate; a random one is not — hence the emphasis on jitter and the
high percentiles rather than the mean alone.

### 5. Spikes and safety (QP + CBF)
The QP/CBF safety constraints assume the state they act on is **current**. If
`ee_real` or `target_state` is delayed by a spike (e.g. ~46 ms ≈ 4–5 control
cycles at 100 Hz):
- the safety filter computes barriers on **stale** state, degrading the safety
  guarantee — a motion may be unsafe by the time it executes;
- a delayed-then-resumed target creates a **position jump**, which the
  controller turns into a large velocity/acceleration command → jerk, possible
  limit/constraint violation, or an abrupt CBF intervention.

### 6. Packet loss interacts with QoS
- **RELIABLE** (current setting): a lost packet triggers retransmission →
  **head-of-line blocking** → latency spikes under load.
- **BEST_EFFORT**: lost packets are dropped → the controller holds a **stale
  setpoint** until the next arrives.

Neither is automatically correct — it is a trade-off, now quantifiable with the
A/B (baseline vs loaded, or RELIABLE vs BEST_EFFORT) comparison.

### Tying it to the measurements
- **Typical ~1 ms latency** → negligible for a 10 ms control cycle; the steady
  state loop is fine.
- **Jitter ~2 ms and max ~46 ms under load** → the presentable concern:
  occasional spikes of several control cycles that can cause transient tracking
  errors, jerk, and (if a haptic loop is closed over the network) degraded
  stability. The mitigation space — QoS tuning, CPU/scheduling/real-time
  priority, Docker host-networking — can now be measured change-by-change.
