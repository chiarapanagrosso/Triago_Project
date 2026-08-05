# TRIAGo shared-autonomy experiment architecture and metrics

This page describes the formal experiment infrastructure on `main`, including
Williams Latin-square counterbalancing, trial recording, the mandatory
post-trial questionnaire, final modality ranking, and metrics available for a
shared-autonomy teleoperation study.

> **Available now** means the value is already stored in metadata, CSV, events,
> or the participant report. **Derived from rosbag** means the necessary signals
> are recorded but an offline analysis pipeline is still required.

## 1. System architecture

The experiment manager surrounds, but does not launch or own, the robot and
teleoperation processes. Robot/simulation and condition-specific teleoperation
are started separately; the GUI displays the expected launch command and
records the resulting ROS graph.

```mermaid
flowchart LR
    P[Participant] --> H[Haption device]
    H --> U[Raw human target]
    D[ProDMP learned reference] --> A[Shared-autonomy arbitrator]
    U --> A
    A --> Q[QP controller]
    Q --> R[TRIAGo robot / simulation]
    A --> F[Haptic force manager]
    F --> H

    L[counterbalancing.yaml] --> E[Experiment manager]
    E --> S[Assigned Williams sequence]
    E --> B[ros2 bag record]
    E --> M[Participant / session / trial metadata]
    E --> N[Mandatory 1-7 questionnaire]
    E --> K[Final modality ranking]
    E --> X[Git / ROS / parameter snapshot]

    U --> B
    D --> B
    A --> B
    Q --> B
    R --> B
    F --> B
    H --> B
```

## 2. Experimental modalities

The six tested modalities represent two main factors:

- **F - explicit haptic guidance**;
- **B - robot-motion blending with the learned reference**.

| Modality | F | B | Guidance renderer |
| --- | ---: | ---: | --- |
| `C` | off | off | none |
| `CF-impedance` | on | off | impedance |
| `CF-vector_field` | on | off | vector field |
| `CB` | off | on | none |
| `CFB-impedance` | on | on | impedance |
| `CFB-vector_field` | on | on | vector field |

Renderer is defined only when F is enabled. It should therefore be modeled as
nested inside F-enabled conditions rather than as a fully crossed third factor.

## 3. Williams Latin-square counterbalancing

For six modalities, the manager creates six Williams rows. Across every
complete cohort of six participants:

- every modality appears exactly once in every ordinal position;
- every modality immediately precedes every other modality exactly once;
- every sequence is assigned exactly once.

The canonical rows are:

| Sequence | Order |
| --- | --- |
| `LS01` | `C -> CF-impedance -> CFB-vector_field -> CF-vector_field -> CFB-impedance -> CB` |
| `LS02` | `CF-impedance -> CF-vector_field -> C -> CB -> CFB-vector_field -> CFB-impedance` |
| `LS03` | `CF-vector_field -> CB -> CF-impedance -> CFB-impedance -> C -> CFB-vector_field` |
| `LS04` | `CB -> CFB-impedance -> CF-vector_field -> CFB-vector_field -> CF-impedance -> C` |
| `LS05` | `CFB-impedance -> CFB-vector_field -> CB -> C -> CF-vector_field -> CF-impedance` |
| `LS06` | `CFB-vector_field -> C -> CFB-impedance -> CF-impedance -> CB -> CF-vector_field` |

Participant allocation is persisted in `counterbalancing.yaml` under an
exclusive filesystem lock. The immutable design hash covers modality order,
design ID, seed, assignment policy, and repetition count. The manager stops
allocation when the configuration changes or when the ledger and participant
folders disagree.

Aborted attempts preserve their data and do not consume the assigned position.
The same position is retried with a new physical attempt ID.

## 4. Trial and questionnaire lifecycle

1. **Create Session + Assign Latin Square** reserves the next sequence.
2. **Start Trial** performs preflight checks, captures reproducibility data,
   starts rosbag, and publishes `TRIAL_START`.
3. **Finish: Success/Failure** publishes the task outcome and `TRIAL_END`, stops
   rosbag, and opens the post-trial questionnaire.
4. The participant completes all applicable 1-7 items and clicks
   **Save Post-Trial Questionnaire**.
5. Only after that save can the next condition start or ranking controls become
   available.
6. **Abort Trial** preserves the attempt and allows a retry without requiring a
   questionnaire.
7. After the final trial and questionnaire, the participant saves the final
   best-to-worst ranking of all six modalities.

Unsaved answers are not treated as completed responses. The attempt stores
`questionnaire_status: pending` or `draft`; saved responses store
`questionnaire_status: complete`, a version ID, and completion timestamp.
Changing a saved slider invalidates the response until it is saved again.

## 5. Post-trial questionnaire

The supplied questionnaire is administered directly in the GUI using a reduced
NASA-TLX section plus all Control/Trust/Comfort items. Every scale is 1-7.

### 5.1 Section A - retained workload items

| Field | Prompt | 1 anchor | 7 anchor | Interpretation |
| --- | --- | --- | --- | --- |
| `mental_demand_1_7` | How mentally demanding was the task? | Very Low | Very High | lower workload is normally preferable |
| `physical_demand_1_7` | How physically demanding was the task? | Very Low | Very High | lower workload is normally preferable |
| `performance_1_7` | How successful were you in accomplishing the task? | Perfect | Failure | **lower is better** |

Temporal Demand, Effort, and Frustration are intentionally not administered in
this protocol.

### 5.2 Section B - all retained items

| Field | Statement | 1 anchor | 7 anchor |
| --- | --- | --- | --- |
| `control_1_7` | I felt in control of the robot's motion. | Strongly Disagree | Strongly Agree |
| `trust_1_7` | I trusted the robot to do what I intended. | Strongly Disagree | Strongly Agree |
| `smoothness_comfort_1_7` | The robot's motion felt smooth and comfortable. | Strongly Disagree | Strongly Agree |
| `safety_1_7` | I felt safe during this trial. | Strongly Disagree | Strongly Agree |

Trust is automatically blank/N/A for `C`, where neither F nor B assistance is
active. It is required for all other modalities. Missing Trust values from
no-assistance trials must be excluded from Trust means, not imputed as a neutral
score.

Optional qualitative observations are stored as post-trial notes.

## 6. Final modality ranking

The participant arranges all tested modalities from best to worst. Provisional
movement may occur between trials after the current questionnaire is saved, but
**Save Session Ranking** is available only after the final trial and final
questionnaire.

The ranking is stored in:

- `session_ranking.yaml`;
- `session.yaml` under `modality_ranking`.

The presentation sequence and preference ranking are different variables and
must never be conflated.

## 7. Dataset structure

```text
<output_root>/triago_shared_autonomy_latin_square_v1/
  counterbalancing.yaml
  .counterbalancing.lock
  P0001/
    participant.yaml
    participant_report.html
    session_YYYYMMDD_HHMMSS/
      session.yaml
      trial_schedule.yaml
      session_ranking.yaml
      trials.csv
      trial_003_attempt_01_CF-vector_field/
        trial.yaml
        recorded_topics.txt
        events.jsonl
        recorder.log
        system_snapshot.yaml
        parameters/
        ros_graph/
        bag/
```

### Trial-level analysis fields

`trials.csv` contains:

- participant/session and attempt IDs;
- condition, renderer, outcome, duration, attempt number;
- assigned sequence, block sequence, sequence position, cohort cycle, slot;
- questionnaire version/status/completion timestamp;
- all seven questionnaire fields;
- optional notes.

`trial.yaml` additionally stores preflight results, launch command, rosbag
return code, and the complete questionnaire payload.

`events.jsonl` contains timestamped trial and note events, including
`POST_TRIAL_QUESTIONNAIRE_SAVED`.

## 8. Recorded rosbag signals

### Human input and device state

- raw per-arm teleoperation targets;
- Haption pose and velocity;
- buttons, deadman, active arm, feedback and joystick gates.

### Learned reference and arbitration

- ProDMP generalizations and target states;
- guidance targets and policy fields;
- per-arm linear/angular authority;
- human/robot confidence terms;
- `j_star` and guidance-stiffness scaling.

### Haptic force chain

- synchronization wrench;
- guidance wrench;
- composed wrench;
- external, joystick and final force commands.

### Robot execution and safety

- QP target and measured end-effector state;
- joint states and velocity commands;
- CLF/CBF slacks and multipliers;
- vision-CBF diagnostics;
- QP/CBF rates and manipulability information.

### Perception, grasp and handover

- tracked/frozen scene and perception diagnostics;
- grasp states and errors;
- held-object state and ownership;
- handover assistance/skill handshakes;
- workspace-boundary events.

### Synchronization and reproducibility

- experiment events, TF, clock, diagnostics and parameter events;
- Git state and uncommitted diff;
- ROS graph, package prefixes and selected parameter dumps.

## 9. Metrics available immediately

| Family | Metrics | Source |
| --- | --- | --- |
| outcome | success/failure/abort rates | CSV/report |
| retry burden | attempts per assigned position | CSV/schedule |
| efficiency | trial duration | CSV/YAML |
| counterbalancing | sequence, position, previous modality, cohort cycle | CSV/schedule |
| workload | Mental Demand, Physical Demand | questionnaire |
| perceived performance | Performance, where lower is better | questionnaire |
| HRI experience | Control, Trust, Smoothness/Comfort, Safety | questionnaire |
| preference | final modality ranking | ranking files |
| data quality | missing topics, rosbag return code, questionnaire status | trial YAML/CSV |
| reproducibility | code, ROS graph, parameters, host | snapshots |

## 10. Recommended rosbag-derived metrics

### Task performance

- success probability and completion time;
- executed path length and path efficiency;
- translational/angular tracking error and final pose error;
- Cartesian velocity, acceleration and jerk;
- command-to-motion latency.

### Human contribution and agency

- human target path length and smoothness;
- deadman-active ratio and pauses;
- human-to-executed-command deviation;
- human-to-learned-reference disagreement;
- bimanual coordination lag.

### Autonomy behavior

- mean and integrated linear/angular authority;
- time in low/medium/high authority bands;
- authority transitions and response delay;
- confidence margin and confidence-authority consistency;
- fraction of disagreement resolved toward the learned reference.

### Guidance and haptic interaction

- cross-track/along-trajectory error;
- trajectory convergence time and `j_star` regressions;
- force/torque RMS, peak and percentiles;
- guidance dose, impulse, power and absolute work;
- synchronization versus guidance contribution;
- time above preregistered comfort/safety thresholds.

### QP safety

- minimum CBF value;
- CBF/CLF slack peak, RMS and integral;
- active-constraint and violation duration;
- joint-limit proximity and saturation;
- QP/CBF rate, jitter and deadline misses;
- minimum manipulability and time below threshold.

### Grasp, handover and perception

- time to grasp and handover duration;
- grasp retries and grasp error;
- held-object stability and ownership transitions;
- skill command-to-ready latency;
- scene freeze time, track continuity and identity switches.

## 11. Recommended primary endpoints

A compact preregistered primary set is:

1. success probability and completion time;
2. executed path efficiency and Cartesian jerk;
3. minimum CBF value and integrated CBF slack;
4. human-to-executed-command deviation;
5. integrated linear/angular authority;
6. haptic force RMS, peak and absolute work;
7. the seven post-trial questionnaire items;
8. final modality ranking.

Do not collapse the seven questionnaire items into one unvalidated total score.
In particular, Performance is reverse-direction and Trust is structurally
missing for no-assistance trials.

## 12. Statistical analysis

Because every participant experiences repeated modalities, use
within-participant or mixed-effects methods.

Recommended fixed effects:

- F, B and F x B;
- renderer nested within F-enabled conditions;
- sequence position and repetition block;
- previous modality / first-order carry-over;
- cohort cycle when recruitment spans multiple squares.

Recommended random effects:

- participant intercept;
- participant slopes when sample size supports them.

Use logistic mixed models for binary success, suitable transformed/generalized
models for skewed time/work metrics, and mixed or ordinal models for 1-7
questionnaire items. Analyze each questionnaire item according to its direction.
For ranking, use descriptive paired ranks, pairwise preference models, or a
Plackett-Luce model.

Report participant-level paired points, effect sizes, and uncertainty intervals
rather than p-values alone.

## 13. Preprocessing and quality rules

- Segment trials with `TRIAL_START` and `TRIAL_END`.
- Use task events as authoritative outcomes.
- Analyze aborted attempts separately.
- Include only `questionnaire_status: complete` responses in questionnaire
  analyses.
- Treat blank Trust in `C` as N/A, not zero or neutral.
- Preserve the original 1=Perfect, 7=Failure Performance coding, or explicitly
  document any reversed analysis copy.
- Retain participant, sequence, position, previous modality, repetition block,
  condition, renderer, and attempt number in every derived row.
- Use per-arm arbitration topics in dual-arm analyses.
- Compute orientation errors geodesically rather than subtracting Euler angles.
- Flag missing core topics, recorder failures, severe rate loss, or invalid
  device gates before inferential analysis.

The recommended offline output is one tidy row per physical attempt containing
metadata, questionnaire responses, and derived objective metrics, with separate
time-series/phase tables when needed.

## 14. Current limitations and next priorities

The manager now guarantees counterbalancing, recording, mandatory questionnaire
completion, and final ranking. It does not yet automatically provide:

1. objective rosbag metric extraction;
2. post-recording bag integrity and publication-rate validation;
3. automated task-phase segmentation and failure taxonomy;
4. study-level reports across participants;
5. mixed-effects models and publication-ready figures;
6. a machine-readable metric-definition registry with units and formulas.

The next high-value component is an offline analyzer that validates each bag,
segments task phases, computes preregistered metrics, and writes one study-level
analysis table plus participant- and modality-level plots.
