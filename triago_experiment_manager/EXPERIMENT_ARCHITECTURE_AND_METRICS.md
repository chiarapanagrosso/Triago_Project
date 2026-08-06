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
    P --> GQ[Post-trial Google Form]
    P --> GR[Final ranking Google Form]

    H[Haption device] --> U[Raw human target]
    D[ProDMP reference] --> A[Shared-autonomy arbitrator]
    U --> A
    A --> Q[QP controller]
    Q --> R[TRIAGo robot / simulation]
    A --> F[Haptic force manager]
    F --> H

    L[counterbalancing.yaml] --> E[Experiment manager GUI]
    GI --> API[Google Forms API]
    GQ --> API
    GR --> API
    API --> E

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

The local dataset is authoritative. Google Forms are an asynchronous response
channel: a response must match a random token, pass validation, and be copied
to local YAML/CSV before the experiment state advances.

## 2. Experimental modalities

| Modality | Haptic guidance F | Robot blending B | Renderer |
| --- | ---: | ---: | --- |
| `C` | off | off | none |
| `CF-impedance` | on | off | impedance |
| `CF-vector_field` | on | off | vector field |
| `CB` | off | on | none |
| `CFB-impedance` | on | on | impedance |
| `CFB-vector_field` | on | on | vector field |

Renderer exists only when F is enabled and should be modeled as nested inside
F-enabled conditions.

## 3. Williams Latin-square counterbalancing

For six modalities, the manager generates six Williams rows:

| Sequence | Order |
| --- | --- |
| `LS01` | `C -> CF-impedance -> CFB-vector_field -> CF-vector_field -> CFB-impedance -> CB` |
| `LS02` | `CF-impedance -> CF-vector_field -> C -> CB -> CFB-vector_field -> CFB-impedance` |
| `LS03` | `CF-vector_field -> CB -> CF-impedance -> CFB-impedance -> C -> CFB-vector_field` |
| `LS04` | `CB -> CFB-impedance -> CF-vector_field -> CFB-vector_field -> CF-impedance -> C` |
| `LS05` | `CFB-impedance -> CFB-vector_field -> CB -> C -> CF-vector_field -> CF-impedance` |
| `LS06` | `CFB-vector_field -> C -> CFB-impedance -> CF-impedance -> CB -> CF-vector_field` |

Across each complete six-participant cohort:

- every modality appears once in every ordinal position;
- every modality immediately precedes every other modality once;
- every sequence is assigned once.

Allocation is persisted in `counterbalancing.yaml` under an exclusive lock.
The design hash covers modality order, design ID, seed, assignment policy and
repetition count.

## 4. Online form and GUI state machine

### 4.1 Participant intake

1. The manager issues an intake token and QR code.
2. The form collects age, teleoperation arm, experience fields and notes.
3. The manager polls the Forms API for the matching token.
4. Values are checked against `study_config.yaml`.
5. Only after import can a Latin-square participant/session be created.

The form should not collect name, email or another direct identity field.

### 4.2 Post-trial questionnaire

After every Success or Failure:

1. rosbag and trial metadata are closed;
2. a token specific to the physical attempt is generated;
3. the QR URL may be prefilled with participant/session/trial/condition data;
4. the participant completes the form while the operator prepares the next
   condition;
5. background polling retrieves responses submitted after token issue;
6. the token and seven values are validated;
7. the accepted response is copied to `trial.yaml` and `trials.csv`;
8. the next trial and provisional ranking are unlocked.

An invalid or mismatching response is rejected without advancing the state. The
participant may submit a corrected response through the same QR. The direct GUI
questionnaire remains an explicit offline fallback.

### 4.3 Iterative ranking

After every accepted questionnaire, the participant may move modalities up or
down in the GUI. Each change is persisted in `session.yaml` as
`provisional_modality_ranking` and emits `PROVISIONAL_RANKING_UPDATED`.

No Google ranking form is required between trials.

### 4.4 Final ranking confirmation

After the final questionnaire:

1. the participant completes the GUI best-to-worst order;
2. **Save Session Ranking** freezes that order and shows a QR;
3. the QR window displays the order as a manual copying reference;
4. the participant fills six required rank dropdowns;
5. the manager requires a complete permutation of the exact modality labels;
6. the submitted order must exactly match the frozen GUI order;
7. `session_ranking.yaml` is finalized only after confirmation.

This deliberately avoids attempting to reconstruct an evolving ranking from
multiple external form submissions.

## 5. Post-trial questionnaire

The protocol retains NASA-TLX Section A items 1, 2 and 4, plus every Section B
item, on the original adapted 1–7 scales.

| Field | Prompt | 1 anchor | 7 anchor | Direction |
| --- | --- | --- | --- | --- |
| `mental_demand_1_7` | How mentally demanding was the task? | Very Low | Very High | lower demand |
| `physical_demand_1_7` | How physically demanding was the task? | Very Low | Very High | lower demand |
| `performance_1_7` | How successful were you? | Perfect | Failure | **lower is better** |
| `control_1_7` | I felt in control of the robot's motion. | Strongly Disagree | Strongly Agree | higher is better |
| `trust_1_7` | I trusted the robot to do what I intended. | Strongly Disagree | Strongly Agree | higher is better |
| `smoothness_comfort_1_7` | The motion felt smooth and comfortable. | Strongly Disagree | Strongly Agree | higher is better |
| `safety_1_7` | I felt safe during this trial. | Strongly Disagree | Strongly Agree | higher is better |

Trust is N/A for `C`, where neither F nor B assistance is active. It is required
for every other modality.

Do not collapse these items into an unvalidated total. Performance has the
opposite coding direction and Trust is structurally missing in `C`.

## 6. Google Forms join and audit data

The random response token is the authoritative join key. Visible prefilled
participant/trial fields are convenience fields only.

Local metadata stores:

```text
form_id
response_id
token_sha256
issued_at
submitted_at
imported_at
source
status
```

`trials.csv` additionally includes:

```text
questionnaire_source
google_form_id
google_response_id
google_submitted_at
questionnaire_imported_at
questionnaire_token_sha256
```

Accepted events include:

```text
POST_TRIAL_QUESTIONNAIRE_IMPORTED
PROVISIONAL_RANKING_UPDATED
FINAL_RANKING_GOOGLE_FORM_CONFIRMED
```

OAuth credentials and refresh tokens remain outside Git and outside the
participant dataset.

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
- external, joystick and final force commands.

### Robot execution and safety

- QP target and measured end-effector state;
- joint states and velocity commands;
- CLF/CBF slacks and multipliers;
- vision-CBF diagnostics;
- controller rates and manipulability.

### Perception, grasp and handover

- tracked/frozen scene and diagnostics;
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
| counterbalancing | sequence, position, previous modality, cohort | CSV/schedule |
| workload | Mental Demand, Physical Demand | questionnaire |
| perceived performance | Performance, lower is better | questionnaire |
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
- include only questionnaire rows with complete status;
- distinguish `google_form`, `gui_fallback` and `gui`;
- de-duplicate by Google `response_id`;
- treat Trust N/A in `C` as structural missingness;
- preserve Performance's original 1=Perfect, 7=Failure coding;
- retain sequence, position, previous modality and attempt number;
- use per-arm arbitration topics;
- compute orientation error geodesically;
- flag missing topics, recorder failures and invalid device gates.

## 14. Current limitations and next priorities

The manager now covers counterbalancing, recording, online/local questionnaire
administration, iterative ranking and final external confirmation. It does not
yet automatically provide:

1. objective rosbag metric extraction;
2. post-recording bag integrity/rate validation;
3. automated task-phase segmentation;
4. study-level reports across participants;
5. mixed-effects analyses and publication-ready figures;
6. automated creation/publication of the three Google Forms.

The forms themselves must be created and published by the study owner, then
mapped in `config/google_forms.yaml`.
