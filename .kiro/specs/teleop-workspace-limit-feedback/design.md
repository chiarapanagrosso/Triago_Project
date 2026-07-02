# Design Document: Teleop Workspace Limit + Haptic Boundary Feedback

## Overview

During teleoperation the `triago_teleop_arms` node (`TargetManager`) integrates a
*virtual reference pose* forward from operator velocity
(`p_curr += v_curr * dt`) and publishes it as a `triago_qp_msgs/QpTarget`. Today
this integration is **unbounded**: the only guard is `safety.target_policy: hold`,
which compares the target against the *real* end-effector pose (a wind-up check),
not against a reachability limit. As a result the reference can drift outside the
reachable arm workspace, forcing the QP/CBF layer to chase an unreachable goal and
producing large, persistent target-vs-real error.

This feature adds two coupled capabilities:

1. **Reference clamping** — the teleop reference is projected back into a
   configured, per-arm workspace *before* it is published, so the published
   `QpTarget` position is always reachable. Clamping happens at the reference
   source (not in the CBF layer) because the user's intent is that the *reference*
   never leaves the workspace, and because a bounded reference is exactly what the
   QP/CBF controller is best able to track.

2. **Instantaneous haptic cue** — when the reference first hits the boundary,
   `TargetManager` emits a one-shot *boundary-hit event* carrying which arm was
   clamped, the outward normal, and how hard the operator was pushing. A short,
   decaying vibration pulse is then produced on the Virtuose handle. The pulse is a
   **transient** cue, distinct from the existing *continuous* `workspace_boundaries`
   force strategy, and it is **summed into the continuous feedback wrench and sent
   on the existing `virtuose/external_force_cmd` topic**, so no new router input is
   needed and the existing router force/torque caps still bound it.

Both capabilities are **off by default** (`workspace.enabled: false`,
`feedback.pulse.enabled: false`) so existing behaviour is preserved until explicitly
configured, following the package's YAML-driven convention.

---

## Architecture

```mermaid
graph TD
    subgraph teleop["triago_teleop_arms (Python)"]
        DEV[Input strategy<br/>Haption / joypad / rviz] -->|set_teleop_velocity| TM[TargetManager._update_arm]
        TM --> WL[WorkspaceLimiter.project]
        WL -->|clamped p_curr| PUB[QpTarget publisher]
        WL -->|rising-edge hit| EVT[WorkspaceBoundaryEvent publisher]
    end

    PUB -->|qp/target_state/left,right| QP[QP + CBF controller<br/>triago_cbf_constructor]
    QP -->|qp_debug/ee_real| TM
    QP -->|qp/cbf_haptic_wrench/*| STRAT

    subgraph hfm["haption_force_manager (C++)"]
        EVT -->|teleop/workspace_boundary_event<br/>triago_qp_msgs/WorkspaceBoundaryEvent| STRAT[HapticStrategyBase<br/>pose_error / qp_residual / workspace_boundaries / pulse_only<br/>+ pulse overlay]
        STRAT -->|virtuose/external_force_cmd<br/>continuous feedback + pulse, summed| ROUTER[force_router_node<br/>unchanged]
        JOY[joystick centering] -->|virtuose/joystick_force_cmd| ROUTER
        ROUTER -->|virtuose/force_cmd<br/>capped| BRIDGE[haption_interface bridge]
    end
```

**Key architectural decisions**

- **Reference clamp lives in `TargetManager`, not the CBF layer.** The CBF
  (`triago_cbf_constructor`) enforces *dynamic* safety on the *real* robot (capsule
  collision + reachable-set barriers on `arm_left_`/`arm_right_` chains) and emits
  `qp/cbf_haptic_wrench/*`. The workspace clamp is a *kinematic reachability
  pre-filter* on the *reference*. They are complementary: the clamp guarantees the
  reference is always inside the reachable region, keeping target-vs-real error
  bounded and giving the QP/CBF a goal it can actually track. The workspace region
  is configured at or inside the CBF-admissible region, so the two never disagree —
  the clamp simply prevents the reference from ever entering the range where the CBF
  would have to fight it.

- **The pulse is summed into the continuous feedback and sent on the same topic.**
  Rather than adding a new router input, the pulse is generated as an **overlay
  inside `HapticStrategyBase`** (the shared base of every feedback strategy). Each
  tick the base computes its continuous feedback wrench, adds the transient pulse
  wrench, clamps the sum to `feedback.max_force_n`, and publishes the single
  combined wrench on the existing `virtuose/external_force_cmd`. The
  `force_router_node` is **unchanged** and re-caps the final command at
  `router.max_force_n`. A new lightweight `pulse_only` strategy (zero continuous
  feedback) lets the vibration run even when no continuous feedback is desired,
  still on the same topic.

---

## Sequence Diagrams

### Reference clamp + boundary-hit emission (per control tick, 100 Hz)

```mermaid
sequenceDiagram
    participant OP as Operator (Haption)
    participant TM as TargetManager._update_arm
    participant WL as WorkspaceLimiter
    participant PUB as qp/target_state/*
    participant EVT as teleop/workspace_boundary_event

    OP->>TM: velocity v_curr
    TM->>TM: p_next = p_curr + v_curr*dt   (candidate)
    TM->>WL: project(p_next, v_curr, arm)
    alt p_next inside workspace
        WL-->>TM: (p_next, v_curr, hit=false)
    else p_next outside workspace
        WL->>WL: p_clamped = project_to_workspace(p_next)
        WL->>WL: n = outward_normal; v_tangent = remove_outward(v_curr, n)
        WL-->>TM: (p_clamped, v_tangent, hit=true on rising edge)
        WL->>EVT: publish WorkspaceBoundaryEvent{arm, n, outward_speed, penetration}
    end
    TM->>PUB: QpTarget(p_curr := clamped, twist := v_tangent)
```

### Vibration pulse (summed into continuous feedback)

```mermaid
sequenceDiagram
    participant EVT as teleop/workspace_boundary_event
    participant S as HapticStrategyBase (active strategy)
    participant R as force_router_node
    participant B as haption bridge

    EVT->>S: WorkspaceBoundaryEvent{arm, outward_speed, ...}
    S->>S: gate: pulse.enabled AND arm==active_arm AND feedback_enabled AND retrigger ok
    S->>S: A = clamp(base_amp + gain*outward_speed, 0, pulse.max_force_n); t0 = now
    loop every 1/feedback.publish_rate_hz
        S->>S: f_fb = R_robot2haption * limit(continuous_feedback, max_force_n)
        S->>S: f_pulse = A*exp(-t/tau)*sin(2*pi*f*t) * dir_haption   (0 after duration)
        S->>S: f_out = limit(f_fb + f_pulse, max_force_n)
        S->>R: virtuose/external_force_cmd = f_out
    end
    R->>R: cmd = external + joystick (+ deadman hold); cap by router.max_force_n/max_torque_nm
    R->>B: virtuose/force_cmd (capped)
```

---

## Components and Interfaces

### Component 1: `WorkspaceLimiter` (new, `triago_teleop_arms`, Python)

**Purpose**: Represent each arm's reachable workspace and project a candidate
reference position back into it, while detecting rising-edge boundary contacts.

**Interface**:
```python
class WorkspaceLimiter:
    def __init__(self, arm: str, region: "WorkspaceRegion", params: dict) -> None: ...

    def project(
        self,
        p_candidate: np.ndarray,   # (3,) candidate reference position
        v_candidate: np.ndarray,   # (3,) integrated velocity this tick
    ) -> "ClampResult": ...
        # Returns clamped position, tangent velocity, rising-edge hit flag,
        # plus the outward normal / outward speed / penetration for the event.

    def contains(self, p: np.ndarray) -> bool: ...
    def reset(self) -> None: ...   # clears contact latch/hysteresis (on re-init)
```

**Responsibilities**:
- Own one arm's `WorkspaceRegion` and its clamping math.
- Project the candidate back inside and remove the outward velocity component.
- Produce a *rising-edge* boundary-hit signal with hysteresis + debounce so the
  haptic cue fires once per contact, carrying normal/speed/penetration.

### Component 2: `WorkspaceRegion` (new, `triago_teleop_arms`, Python)

**Purpose**: Geometric description of one arm's reachable space and the nearest-point
projection onto it.

**Interface**:
```python
class WorkspaceRegion:
    center: np.ndarray      # shoulder (arm_*_1_link) position in workspace frame (3,)
    reach_min_m: float      # inner radius (keep clear of torso)
    reach_max_m: float      # outer radius (usable arm reach)
    box_min: np.ndarray     # axis-aligned box lower corner (3,)
    box_max: np.ndarray     # axis-aligned box upper corner (3,)

    def contains(self, p: np.ndarray) -> bool: ...
    def project(self, p: np.ndarray) -> np.ndarray: ...   # nearest interior point
    def outward_normal(self, p: np.ndarray) -> np.ndarray: ...  # unit normal at contact
    def signed_margin(self, p: np.ndarray) -> float: ...   # >0 inside, <=0 on/outside
```

The region is the **intersection** of a shoulder-centred spherical shell
(`reach_min_m <= ||p - center|| <= reach_max_m`) and an axis-aligned box
(`box_min <= p <= box_max`). The shell captures kinematic arm reach; the box trims
the torso/floor/self-collision side. The box is configured generously so the shell
is the dominant active constraint.

### Component 3: Pulse overlay in `HapticStrategyBase` (modified, `haption_force_manager`, C++)

**Purpose**: Add a transient vibration wrench to whatever continuous feedback the
active strategy computes, and publish the summed wrench on the existing external
feedback topic.

**Interface (additions to the existing base)**:
```cpp
// New subscription: feedback.pulse.event_topic (triago_qp_msgs/WorkspaceBoundaryEvent)
// New helper, called inside the existing timer_callback:
Eigen::Vector3d compute_pulse_force_haption(double t_since_trigger) const;
void on_boundary_event(const triago_qp_msgs::msg::WorkspaceBoundaryEvent & e);
```

**Responsibilities**:
- Gate incoming events (`pulse.enabled`, active-arm match, feedback enabled,
  retrigger interval) and (re)start a pulse with intensity-scaled amplitude.
- Produce a damped-sinusoid force along a configured Haption-frame direction.
- Sum it with the (already frame-rotated) continuous feedback, then clamp the sum to
  `feedback.max_force_n` before publishing on `virtuose/external_force_cmd`.

### Component 4: `pulse_only` strategy (new, `haption_force_manager`, C++)

A trivial `HapticStrategyBase` subclass whose `compute_feedback_force()` returns a
zero wrench. Selecting `feedback:=pulse_only` gives the vibration cue with **no**
continuous feedback, still summed and published on `virtuose/external_force_cmd`.
Registered in `feedback_node.cpp` alongside the existing three strategies.

> The `force_router_node` is **not modified** by this feature.

---

## Data Models

### Model 1: `ClampResult` (Python)

```python
@dataclass
class ClampResult:
    position: np.ndarray     # (3,) clamped reference position, guaranteed inside
    velocity: np.ndarray     # (3,) velocity with outward component removed
    clamped: bool            # True if position was modified this tick
    boundary_hit: bool       # True only on the rising edge of a contact (debounced)
    normal: np.ndarray       # (3,) outward unit normal at contact (zero if no hit)
    outward_speed: float     # m/s, operator speed along normal at contact
    penetration: float       # m, candidate overshoot beyond boundary before clamp
```

**Validation rules**:
- `region.contains(position)` MUST be true (or `position` falls back to the last
  known interior point — see algorithm).
- `boundary_hit == True` implies `clamped == True`.
- `boundary_hit` is never `True` on two consecutive ticks without an intervening
  re-arm (operator leaving the boundary by `event.hysteresis_m`).

### Model 2: New custom message `triago_qp_msgs/WorkspaceBoundaryEvent.msg`

Per the steering decision, the event is carried by a **new custom message** added to
`triago_qp_msgs` (alongside `QpTarget.msg` / `QpState.msg`), so it can carry hit
intensity used to modulate the pulse amplitude:

```
# WorkspaceBoundaryEvent.msg
std_msgs/Header header
string arm                     # "left" or "right"
geometry_msgs/Vector3 normal   # outward boundary normal in header.frame_id (unit)
float64 outward_speed          # m/s, operator velocity component along normal (intensity)
float64 penetration            # m, candidate overshoot beyond the boundary before clamp
```

- Published **once** per rising-edge contact of an arm (subject to debounce).
- `header.frame_id` = `workspace.frame` (default `base_footprint`).
- Build wiring: add `"msg/WorkspaceBoundaryEvent.msg"` to `rosidl_generate_interfaces`
  in `triago_qp_msgs/CMakeLists.txt` (deps `std_msgs`, `geometry_msgs` already
  present). `haption_force_manager` gains a `triago_qp_msgs` dependency
  (`package.xml` + `CMakeLists.txt`); `triago_teleop_arms` already depends on it.

### Model 3: Workspace parameters (`triago_teleop_arms`, declared in `_declare_parameters`)

> **Values below are ESTIMATES** for the TIAGo-based dual-arm TRIAGo, expressed in
> `base_footprint` (X forward, Y left, Z up) at a nominal torso-lift height. They are
> intended as safe starting points and **must be calibrated** before trusting them on
> hardware (see "Workspace estimation & calibration" below).

```yaml
workspace.enabled: false                # master switch; false preserves behaviour
workspace.frame: base_footprint         # must equal visualization.frame_id / QpTarget frame

# Shoulder (arm_*_1_link) centres — estimated from the TIAGo dual-arm mounting.
workspace.left.shoulder_xyz:  [0.05,  0.20, 1.10]
workspace.right.shoulder_xyz: [0.05, -0.20, 1.10]

# Reachable spherical shell per arm. reach_max < full ~0.87 m extension to stay out
# of the wrist/elbow singular shell; reach_min keeps the EE off the torso.
workspace.left.reach_min_m:  0.20
workspace.left.reach_max_m:  0.80
workspace.right.reach_min_m: 0.20
workspace.right.reach_max_m: 0.80

# Generous trimming box (front/side half-space, floor & overhead margins).
workspace.left.box_min:  [-0.10, -0.10, 0.40]
workspace.left.box_max:  [ 0.85,  0.85, 1.70]
workspace.right.box_min: [-0.10, -0.85, 0.40]
workspace.right.box_max: [ 0.85,  0.10, 1.70]

# Rising-edge boundary event emission.
workspace.event.enabled: true
workspace.event.topic: teleop/workspace_boundary_event
workspace.event.min_interval_s: 0.30               # debounce between events per arm
workspace.event.enter_speed_threshold_mps: 0.005   # min outward speed to count as a hit
workspace.event.hysteresis_m: 0.01                 # must exit boundary by this to re-arm
```

**Workspace estimation & calibration** (how the estimate is grounded and refined):
- **Shoulder centres** are estimated from the TIAGo dual-arm torso mounting and can
  be replaced with the exact value by a one-off TF lookup of `arm_left_1_link` /
  `arm_right_1_link` relative to `base_footprint` (the same link prefixes the CBF
  constructor uses, `arm_left_` / `arm_right_`).
- **Reach radii** are estimated from the TIAGo arm's ~0.87 m maximum extension, kept
  conservative (`reach_max = 0.80`) to avoid the near-singular fully-extended shell.
- **Empirical refinement**: the repo already ships
  `haption_interface/scripts/haption_workspace_mapper.py`, which records the reachable
  point cloud and prints axis-aligned `X/Y/Z` limits and a centre. Its box output maps
  directly onto `box_min`/`box_max`, and its traced outer sphere onto `reach_max_m`.

### Model 4: Pulse parameters (`haption_force_manager`, in `haption_feedback.yaml`)

```yaml
feedback.pulse.enabled: false
feedback.pulse.event_topic: teleop/workspace_boundary_event
feedback.pulse.amplitude_n: 3.0          # base amplitude
feedback.pulse.intensity_gain_ns_per_m: 8.0   # extra amplitude per m/s of outward_speed
feedback.pulse.frequency_hz: 60.0        # perceptible vibration frequency
feedback.pulse.duration_s: 0.15          # "instantaneous" transient
feedback.pulse.decay_tau_s: 0.05         # exponential envelope time constant
feedback.pulse.direction_haption: [1.0, 0.0, 0.0]   # unit direction in Haption frame
feedback.pulse.min_retrigger_interval_s: 0.20
feedback.pulse.max_force_n: 6.0          # local clamp; MUST be <= feedback.max_force_n
feedback.pulse.require_active_arm_match: true
```

The pulse is summed with the continuous feedback and bounded by the existing
`feedback.max_force_n` (base) and `router.max_force_n` (router). No `router.*`
parameter changes are required.

---

## Algorithmic Pseudocode

### Algorithm 1: Reference clamp inside `_update_arm` (TELEOP branch)

```python
def project(self, p_candidate, v_candidate):
    """Project a candidate reference into the arm workspace.

    Preconditions:
      - self.p_last is a position previously certified inside the region
        (seeded at init from the real EE pose, clamped once if needed).
      - p_candidate == self.p_last + v_candidate * dt.
    Postconditions:
      - region.contains(result.position) is True.
      - ||result.position - self.p_last|| <= ||p_candidate - self.p_last||.
      - result.boundary_hit is True only on a rising edge (debounced/hysteresis).
    """
    if self.region.contains(p_candidate):
        if self.region.signed_margin(p_candidate) > self.hysteresis_m:
            self.in_contact = False          # re-arm once clear of the surface
        self.p_last = p_candidate
        return ClampResult(p_candidate, v_candidate, clamped=False, boundary_hit=False,
                           normal=ZERO3, outward_speed=0.0, penetration=0.0)

    p_clamped = self.region.project(p_candidate)
    if not self.region.contains(p_clamped):
        p_clamped = self.p_last              # numerical fallback: last certified point

    n = self.region.outward_normal(p_clamped)
    outward_speed = max(np.dot(v_candidate, n), 0.0)
    v_tangent = v_candidate - outward_speed * n     # remove only the escaping part
    penetration = float(np.linalg.norm(p_candidate - p_clamped))

    hit = (not self.in_contact) and (outward_speed >= self.enter_speed_threshold)
    if hit and (self.now() - self.last_event_time) >= self.min_interval_s:
        boundary_hit = True
        self.last_event_time = self.now()
    else:
        boundary_hit = False
    self.in_contact = True

    self.p_last = p_clamped
    return ClampResult(p_clamped, v_tangent, clamped=True, boundary_hit=boundary_hit,
                       normal=n, outward_speed=outward_speed, penetration=penetration)
```

Integration into the existing TELEOP branch (unchanged when `workspace.enabled == false`):

```python
p_next = p_curr + v_curr * self.dt
if self.workspace_enabled:
    result = self.limiter[arm].project(p_next, v_curr)
    p_curr = result.position           # guaranteed inside the region
    v_curr = result.velocity           # tangent, published in QpTarget.twist
    if result.boundary_hit and self.event_enabled:
        self._publish_boundary_event(arm, result)   # WorkspaceBoundaryEvent
else:
    p_curr = p_next                    # legacy unbounded behaviour preserved
```

### Algorithm 2: Nearest-point projection onto shell ∩ box

```python
def project(self, p):
    """Project p onto (spherical shell) ∩ (axis-aligned box).

    The box is configured generously so the shell dominates; `contains` is
    re-checked by the caller, which falls back to the last interior point if a
    corner case (box face cutting the shell) leaves p outside both.
    """
    q = np.clip(p, self.box_min, self.box_max)      # box projection
    d = q - self.center
    r = np.linalg.norm(d)
    if r < 1e-9:
        return q
    if r > self.reach_max_m:
        q = self.center + d * (self.reach_max_m / r)
    elif r < self.reach_min_m:
        q = self.center + d * (self.reach_min_m / r)
    return np.clip(q, self.box_min, self.box_max)
```

### Algorithm 3: Damped-sinusoid pulse overlay in `HapticStrategyBase::timer_callback` (C++)

```cpp
// on_boundary_event: gate and (re)start the pulse, scaling amplitude by intensity.
void on_boundary_event(const triago_qp_msgs::msg::WorkspaceBoundaryEvent & e) {
    const bool arm_ok  = !require_active_arm_match_ ||
        (e.arm == "left"  && current_active_arm_ == ActiveArm::LEFT) ||
        (e.arm == "right" && current_active_arm_ == ActiveArm::RIGHT);
    const bool rate_ok = (now() - last_trigger_) >= min_retrigger_interval_s_;
    if (pulse_enabled_ && arm_ok && feedback_enabled_.load() && rate_ok) {
        pulse_amplitude_ = std::min(base_amplitude_ + intensity_gain_ * e.outward_speed,
                                    pulse_max_force_n_);
        trigger_time_ = now(); last_trigger_ = trigger_time_; pulse_active_ = true;
    }
}

// compute_pulse_force_haption: zero outside [0, duration]; ||f|| <= pulse_max_force_n.
Eigen::Vector3d compute_pulse_force_haption(double t) const {
    if (!pulse_active_ || t < 0.0 || t > pulse_duration_s_) return Eigen::Vector3d::Zero();
    const double env = std::exp(-t / pulse_decay_tau_s_);
    const double osc = std::sin(2.0 * M_PI * pulse_frequency_hz_ * t);
    Eigen::Vector3d f = pulse_amplitude_ * env * osc * pulse_dir_haption_;
    const double m = f.norm();
    return (m > pulse_max_force_n_) ? f * (pulse_max_force_n_ / m) : f;
}

// timer_callback (existing), summing continuous feedback + pulse on ONE topic:
Eigen::Vector3d f_fb = robot_to_haption_rotation_ *
    limit_vector(feedback_force_robot, max_force_);        // continuous, frame-rotated
Eigen::Vector3d f_pulse = compute_pulse_force_haption(now() - trigger_time_);
Eigen::Vector3d force = limit_vector(f_fb + f_pulse, max_force_);   // summed, capped
// torque: continuous only (pulse is pure force by default), limited to max_torque_.
force_command_pub_->publish(/* Wrench{force, torque} on virtuose/external_force_cmd */);
```

---

## Correctness Properties

Let `W_arm` be the configured workspace region and `p_pub` the position placed in
each published `QpTarget`.

1. **Reference containment (primary invariant).**
   `workspace.enabled ⇒ ∀ published targets: region.contains(p_pub)`.
   Established at init (seed clamped once) and preserved every tick, since `project`
   returns an interior point or falls back to `p_last`, itself interior by induction.

2. **Identity inside.** `∀ p ∈ W: project(p) == p`.

3. **Idempotence.** `project(project(p)) == project(p)` (within numeric tolerance).

4. **No added motion.** `||project(p_candidate) − p_last|| ≤ ||p_candidate − p_last||`.

5. **Anti-windup.** After a clamp, the published twist has non-positive outward
   normal component: `dot(v_pub, n) ≤ 0`.

6. **Rising-edge events.** A boundary event is emitted at most once per contact and
   no more often than `event.min_interval_s`; re-arming requires leaving the surface
   by `event.hysteresis_m`. ⇒ bounded event rate.

7. **Pulse bounded by router cap (primary haptic invariant).**
   `∀ t: ||pulse_force(t)|| ≤ pulse.max_force_n ≤ feedback.max_force_n`. Because the
   base clamps `feedback + pulse` to `feedback.max_force_n` and publishes the sum on
   `virtuose/external_force_cmd`, and the router re-caps the final command at
   `router.max_force_n`, the vibration pulse contribution can never make
   `virtuose/force_cmd` exceed `router.max_force_n`.

8. **Transient pulse.** `pulse_force(t) → 0` for `t ≥ pulse.duration_s`; when idle the
   overlay contributes exactly zero, so continuous feedback is unaffected between hits.

9. **Gated emission.** A pulse starts only when `pulse.enabled` and (if configured)
   the event arm matches the active arm and feedback is enabled — so it never fires
   for an arm the operator is not controlling or while feedback is suppressed
   (e.g. clutch held / deadman released).

10. **Backwards compatibility.** With `workspace.enabled: false` and
    `feedback.pulse.enabled: false`, `TargetManager` integration and every feedback
    strategy's published wrench are identical to current behaviour; the router is
    untouched.

---

## Error Handling

### Scenario 1: Uninitialised reference / missing `qp_debug/ee_real`
**Condition**: `is_initialized == false`.
**Response**: The control loop already returns early; clamping is never invoked before
initialisation. On the first real pose the seed is clamped once into `W_arm`.

### Scenario 2: Degenerate box/shell intersection (corner geometry)
**Condition**: A projected point still lies outside `W_arm`.
**Response**: Fall back to `p_last` (last certified-inside point); log a throttled
warning once per second.

### Scenario 3: Misconfigured region (`reach_min ≥ reach_max`, non-positive reach, inverted box, wrong frame)
**Condition**: Startup parameter validation.
**Response**: Raise `ValueError` at construction with a clear message (require
`reach_min_m < reach_max_m`, at least one reach value positive, and
`box_min ≤ box_max` per axis); the node refuses to start. `workspace.frame` must equal
the `QpTarget` frame (`visualization.frame_id`).

### Scenario 4: Event storm / oscillation at the boundary
**Condition**: Operator holds the handle exactly on the surface.
**Response**: Debounce (`min_interval_s`) + hysteresis (`hysteresis_m`) on the emitter
and `min_retrigger_interval_s` on the receiver bound the haptic rate.

### Scenario 5: `feedback:=none` (no strategy node running)
**Condition**: `feedback_node` requires one of the strategies; with `none` there is no
node to host the pulse overlay.
**Response**: Select `feedback:=pulse_only` to get the vibration with zero continuous
feedback. Documented in the README/launch help.

### Scenario 6: Stale active-arm / feedback-enabled signals
**Condition**: Gating inputs not yet received.
**Response**: Conservative defaults (`ActiveArm::NONE`, `feedback_enabled=false`) so no
pulse fires until the gating inputs are known.

### Scenario 7: `triago_qp_msgs` not rebuilt after adding the message
**Condition**: Consumers can't find `WorkspaceBoundaryEvent`.
**Response**: Documented build ordering — rebuild `triago_qp_msgs` first, then the two
dependent packages; both declare the dependency in `package.xml`.

---

## Testing Strategy

### Unit Testing
- `WorkspaceRegion.contains`/`project`/`outward_normal`: interior unchanged; exterior
  lands on the surface within tolerance; box-only, shell-only, combined cases.
- Rising-edge / hysteresis / debounce logic and outward-velocity removal.
- `compute_pulse_force_haption`: magnitude ≤ cap, zero outside `[0, duration]`, envelope
  decay; amplitude scales with `outward_speed` up to the cap.
- Base overlay: `limit(f_fb + f_pulse, max_force_n)` never exceeds `feedback.max_force_n`.

### Property-Based Testing
**Library**: `hypothesis` (Python) for geometry/clamp properties; a small randomised
C++ loop for the pulse magnitude bound.
- P1/P2/P3: random `p` ⇒ `contains(project(p))`; identity inside; idempotence.
- P4: random steps ⇒ clamped step never longer than the free step.
- P5: random velocities ⇒ published twist has `dot(v, n) ≤ 0` after a clamp.
- P7/P8: random trigger times + intensities ⇒ `||f_fb + f_pulse|| ≤ feedback.max_force_n`
  and pulse is zero after `duration_s`.

### Integration Testing
- `teleop_arms_sim.launch.py` with `workspace.enabled:=true`: drive the reference at a
  wall; assert every `qp/target_state/*` sample is inside `W_arm` and exactly one
  `teleop/workspace_boundary_event` fires per contact with a sane `normal`/`outward_speed`.
- With `feedback:=pose_error feedback.pulse.enabled:=true` (and separately
  `feedback:=pulse_only`): assert `virtuose/force_cmd` magnitude never exceeds
  `router.max_force_n` during a pulse, and the pulse is suppressed while the clutch is
  held (feedback disabled).

---

## Performance Considerations

- Clamping is O(1) per arm per tick at 100 Hz — negligible next to the existing
  min-jerk/quaternion math.
- The pulse overlay adds two transcendental calls per tick inside the existing 250 Hz
  feedback timer; no new node, thread, or publisher.
- No new allocations in the hot path.

## Security / Safety Considerations

- The **force cap invariant (P7)** is the key safety property: the base clamps
  `feedback + pulse` to `feedback.max_force_n`, and the unchanged router re-caps the
  summed command at `router.max_force_n`/`router.max_torque_nm`. The pulse also
  self-clamps to `pulse.max_force_n`.
- The pulse produces **zero torque** by default (pure translational vibration).
- Deadman/clutch gating is preserved: the Virtuose applies force only while the
  physical deadman is held, and feedback (hence the pulse) is disabled while the clutch
  is held.
- The reference clamp is configured at or inside the CBF-admissible region, so it never
  commands the reference into a state the CBF would consider unsafe.

## Dependencies

- **New interface message**: `triago_qp_msgs/WorkspaceBoundaryEvent.msg` added to
  `triago_qp_msgs` (deps `std_msgs`, `geometry_msgs` already declared).
  `haption_force_manager` gains a `triago_qp_msgs` build/exec dependency;
  `triago_teleop_arms` already depends on it.
- Python: `numpy` (already used by `TargetManager`).
- C++: `Eigen`, `rclcpp`, `geometry_msgs`, `std_msgs` (already used).
- Packages touched: `triago_qp_msgs` (new msg + `CMakeLists.txt`),
  `triago_teleop_arms` (`target_manager.py`, `config/robot.yaml`, `config/grasp_sim.yaml`,
  launch), `haption_force_manager` (`haption_strategy_base.hpp` pulse overlay,
  new `pulse_only` strategy + `feedback_node.cpp`, `config/haption_feedback.yaml`,
  `package.xml`, `CMakeLists.txt`). The `force_router_node` is **unchanged**.
- Relies on existing `qp_debug/ee_real` (`QpState`), `qp/target_state/*` (`QpTarget`),
  and the `virtuose/active_arm` / `virtuose/feedback_enabled` gating signals.
