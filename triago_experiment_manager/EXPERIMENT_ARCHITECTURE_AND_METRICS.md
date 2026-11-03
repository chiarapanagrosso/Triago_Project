# TRIAGo shared-autonomy experiment architecture and metrics

This page describes the formal experiment infrastructure on `main`: Williams
Latin-square counterbalancing, trial recording, optional Google Forms/QR
administration, the local questionnaire fallback, iterative/final ranking, and
the metrics available for a shared-autonomy teleoperation study.

> **Available now** means the value is already stored in metadata, CSV, events,
> or the participant report. **Derived from rosbag** means the required signals
> are recorded but still need an offline analysis pipeline.

## 1. System architecture

The manager surrounds, but does not launch or own, the robot and teleoperation
processes.

```mermaid
flowchart LR
    P[Participant phone / tablet] --> GI[Intake Google Form]
    P --> GQ[Condition Google Form]
    P --> GR[Final ranking Google Form]

    H[Haption device] --> U[Raw human target]
    D[ProDMP reference] --> A[Shared-autonomy arbitrator]
    U --> A
    A --> Q[QP controller]
    Q --> R[TRIAGo robot / simulation]
    A --> F[Haptic force manager]
    F --> H

    L[counterbalancing.yaml] --> E[Experiment manager GUI]
    E -- QR with pre-filled Participant ID --> P

    E --> S[Assigned Williams sequence]
    E --> B[ros2 bag record]
    E --> M[Local participant/session/trial metadata]
    E --> K[Iterative GUI ranking]
    E --> X[Git / ROS / parameter snapshot]

    U --> B
    D --> B
    A --> B
    Q --> B
    R --> B
    F --> B
    H --> B
```

The manager never reads Google Forms back. It only renders a QR code whose link
pre-fills the Participant ID (and optionally the condition), so the responses
that stay in Google Forms can be joined to the local dataset offline.

## 2. Experimental modalities

| Modality | Haptic guidance F | Robot blending B | Renderer |
| --- | ---: | ---: | --- |
| `C` | off | off | none |
| `CFI` | on | off | impedance |
| `CFV` | on | off | vector field |
| `CB` | off | on | none |
| `CFBI` | on | on | impedance |
| `CFBV` | on | on | vector field |

Renderer exists only when F is enabled and should be modeled as nested inside
F-enabled conditions.

## 3. Williams Latin-square counterbalancing

Each modality is a condition block of two consecutive trials, `shield_world`
then `rack_world` (one trial per world, fixed world order), so a participant
runs 12 recorded trials. The square below permutes the six blocks; the world
order inside a block is not counterbalanced. The questionnaire is administered
once per block, after the rack trial, and mirrored into both trials of the
block (`questionnaire_scope: condition_block`). The tutorial practice run
(condition `C`) is outside the design and is not recorded.

For six modalities, the manager generates six Williams rows:

| Sequence | Order |
| --- | --- |
| `LS01` | `C -> CFI -> CFBV -> CFV -> CFBI -> CB` |
| `LS02` | `CFI -> CFV -> C -> CB -> CFBV -> CFBI` |
| `LS03` | `CFV -> CB -> CFI -> CFBI -> C -> CFBV` |
| `LS04` | `CB -> CFBI -> CFV -> CFBV -> CFI -> C` |
| `LS05` | `CFBI -> CFBV -> CB -> C -> CFV -> CFI` |
| `LS06` | `CFBV -> C -> CFBI -> CFI -> CB -> CFV` |

Across each complete six-participant cohort:

- every modality appears once in every ordinal position;
- every modality immediately precedes every other modality once;
- every sequence is assigned once.

Allocation is persisted in `counterbalancing.yaml` under an exclusive lock.
A slot whose participant was removed from the ledger (folder and assignment
deleted) is released: the next participant refills the lowest released slot,
with `refilled_released_slot: true`, before a new slot is opened, so its
Williams row is not lost.
The design hash covers modality order, design ID, seed, assignment policy and
repetition count.

## 4. QR questionnaires and GUI state machine

The operator decides when to show each form (`config/qr_forms.yaml`); a line
above the buttons only suggests the next one and never blocks anything.

### 4.1 Participant intake

The intake QR is shown before the session, pre-filled with the next Participant
ID. Age, arm and experience live in the form, not in the manager
(`participant.yaml` records that they were collected in the intake form). The
form should not collect name, email or another direct identity field.

### 4.2 Condition questionnaire

After the last trial of a condition block (the rack trial), the participant
places the condition in the ranking while the **Condition questionnaire** QR,
pre-filled with the condition label, is shown.

### 4.3 Iterative ranking

The ranking starts empty. A finished condition is appended at the bottom, the
participant moves it to its place with Move Up / Move Down (earlier entries can
be adjusted too) and the operator presses **Confirm placement**; the next trial
unlocks only then. Each confirmation is written to `session_ranking.yaml` and
appended to `ranking_history.jsonl`.

### 4.4 Final ranking form

Once every condition is placed, the **Final ranking** QR shows the ranking to
copy and can pre-fill the six rank fields (`{rank_1}` ... `{rank_6}`). The
submitted form is not read back.

### 4.5 Resuming

A participant can be resumed from the latest session: completed trials, ranking,
forms already shown and the next trial are restored, and an interrupted
recording is kept as an aborted attempt whose slot is repeated.

## 5. Condition questionnaire (Google Form)

The protocol retains NASA-TLX Section A items 1, 2 and 4, plus every Section B
item, on the original adapted 1–7 scales.

| Field | Prompt | 1 anchor | 7 anchor | Direction |
| --- | --- | --- | --- | --- |
| `mental_demand_1_7` | How mentally demanding was the task? | Very Low | Very High | lower demand |
| `physical_demand_1_7` | How physically demanding was the task? | Very Low | Very High | lower demand |
| `performance_1_7` | How successful were you? | Failure | Perfect | higher is better |
| `control_1_7` | I felt in control of the robot's motion. | Strongly Disagree | Strongly Agree | higher is better |
| `trust_1_7` | I trusted the robot to do what I intended. | Strongly Disagree | Strongly Agree | higher is better |
| `smoothness_comfort_1_7` | The motion felt smooth and comfortable. | Strongly Disagree | Strongly Agree | higher is better |
| `safety_1_7` | I felt safe during this trial. | Strongly Disagree | Strongly Agree | higher is better |

Trust was answered for every modality, including `C` (trust in the robot under
plain teleoperation); the analysis keeps it.

The published form anchors Performance as 1 = Failure, 7 = Perfect, the reverse
of the original NASA-TLX item; responses are used as recorded.

Do not collapse these items into an unvalidated total: Mental and Physical
Demand are lower-is-better, every other item is higher-is-better.

## 6. Join and audit data

The **Participant ID** is the join key between the Google Forms responses and the
local dataset; the condition label, block ID and session ID can be pre-filled as
convenience fields. Every QR shown is logged to `form_events.jsonl`
(`FORM_QR_SHOWN`: form, participant, URL, condition/block, wall time) in the
session folder. Because responses are not imported, `trials.csv` carries no
questionnaire values; the participant report shows those columns empty.

## 7. Dataset structure

```text
<output_root>/triago_shared_autonomy_latin_square_v3/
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
      trial_003_attempt_01_CFV/
        trial.yaml
        recorded_topics.txt
        events.jsonl
        recorder.log
        system_snapshot.yaml
        parameters/
        ros_graph/
        bag/
```

Important order-analysis fields include sequence ID, block sequence, sequence
position, assignment index, cohort cycle, slot, repetition and previous
modality.

## 8. Recorded rosbag signals

### Human input and device state

- raw per-arm teleoperation targets;
- Haption pose and velocity;
- buttons, deadman, active arm, feedback and joystick gates.

### Learned reference and arbitration

- ProDMP generalizations and target states;
- guidance targets and policy fields;
- per-arm linear/angular authority;
- human/robot confidence;
- `j_star` and guidance-stiffness scaling.

### Haptic force chain

- synchronization wrench;
- guidance wrench;
- composed wrench;
- external, joystick and final force commands;
- the vibration channel (`/virtuose/cue_force_cmd`), its triggers
  (`/virtuose/haptic_cue`) and the ownership flag (`/virtuose/autonomous_motion`).

### Robot execution and safety

- QP target and measured end-effector state;
- joint states and velocity commands;
- CLF/CBF slacks and multipliers;
- vision-CBF diagnostics;
- controller rates and manipulability.

### Perception, grasp and handover

- tracked/frozen scene and diagnostics;
- grasp states and errors;
- the grasp pose shown to the operator, its type, READY flag and errors
  (`/grasp_module/solution/<arm>`, layout in `triago_teleop_arms/grasp_solution_layout.py`)
  and the label of its candidate on change (`/grasp_module/solution_key/<arm>`),
  from which pose switches can be counted;
- gripper commands and controller state, Gazebo object poses (`/model_states`,
  simulation only);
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
| counterbalancing | sequence, position, previous modality, cohort | CSV/schedule |
| workload | Mental Demand, Physical Demand | questionnaire |
| perceived performance | Performance, higher is better | questionnaire |
| HRI experience | Control, Trust, Smoothness/Comfort, Safety | questionnaire |
| preference | provisional and final rank | session/ranking files |
| online data quality | source, token hash, Google response ID/status | YAML/CSV |
| recording quality | missing topics and rosbag return code | trial YAML |
| reproducibility | code, ROS graph, parameters and host | snapshots |

## 10. Recommended rosbag-derived metrics

### Task and motion

- success probability and completion time;
- executed path length and path efficiency;
- translational/angular tracking and final error;
- Cartesian velocity, acceleration and jerk;
- command-to-motion latency.

### Human contribution and agency

- human target path and smoothness;
- deadman-active ratio and pauses;
- human-to-executed-command deviation;
- human-to-reference disagreement;
- bimanual coordination lag.

### Autonomy behavior

- mean/integrated linear and angular authority;
- time in low/medium/high authority bands;
- transitions and response delay;
- confidence-authority consistency;
- resolution of human/reference disagreement.

### Guidance and haptics

- cross-track and along-trajectory error;
- convergence time and `j_star` regressions;
- force/torque RMS, peak and percentiles;
- guidance dose, impulse, power and work;
- synchronization/guidance contribution;
- time above preregistered thresholds.

### QP safety

- minimum CBF value;
- CBF/CLF slack peak, RMS and integral;
- active-constraint/violation duration;
- joint-limit proximity and saturation;
- controller rate, jitter and deadline misses;
- manipulability minimum and low-manipulability duration.

### Grasp, handover and perception

- time to grasp and handover duration;
- grasp retries/error;
- held-object stability and ownership transitions;
- skill-ready latency;
- scene freeze time, track continuity and identity switches.

## 11. Recommended primary endpoints

1. success probability and completion time;
2. executed path efficiency and Cartesian jerk;
3. minimum CBF and integrated CBF slack;
4. human-to-executed-command deviation;
5. integrated linear/angular authority;
6. haptic force RMS, peak and absolute work;
7. the seven questionnaire items;
8. final modality ranking.

## 12. Statistical analysis

Use within-participant or mixed-effects models.

Recommended fixed effects:

- F, B and F × B;
- renderer nested within F-enabled conditions;
- sequence position and repetition;
- previous modality / carry-over;
- cohort cycle.

Recommended random effects:

- participant intercept;
- participant slopes where supported.

Use logistic mixed models for success, suitable transformed/generalized models
for skewed duration/work, and mixed or ordinal models for 1–7 items. Ranking can
be analyzed with paired ranks, pairwise preference models or Plackett–Luce
models.

## 13. Preprocessing and quality rules

- segment with `TRIAL_START` and `TRIAL_END`;
- analyze aborted attempts separately;
- join the Google Forms responses on Participant ID and condition label;
- keep Performance as recorded (1 = Failure, 7 = Perfect);
- retain sequence, position, previous modality and attempt number;
- use per-arm arbitration topics;
- compute orientation error geodesically;
- flag missing topics, recorder failures and invalid device gates.

## 14. Current limitations and next priorities

The manager now covers counterbalancing, recording, QR-based questionnaire
administration, iterative ranking and the participant report. It does not
yet automatically provide:

1. objective rosbag metric extraction;
2. post-recording bag integrity/rate validation;
3. automated task-phase segmentation;
4. study-level reports across participants;
5. mixed-effects analyses and publication-ready figures;
6. automated creation/publication of the three Google Forms;
7. importing the form responses back into the dataset.

The forms themselves must be created and published by the study owner, then
linked in `config/qr_forms.yaml`.
