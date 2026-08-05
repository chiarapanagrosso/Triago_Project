# TRIAGo shared-autonomy experiment architecture and metrics

This page describes the experiment infrastructure available on the `main`
branch, the study-level counterbalancing guaranteed by
`triago_experiment_manager`, the data captured in each attempt, and the metrics
that can be derived for a shared-autonomy teleoperation study.

> Metrics marked **available now** are already present in metadata, CSV files,
> events, or the participant report. Metrics marked **derived from rosbag** are
> supported by the recorded signals but still require an offline analysis
> pipeline.

## 1. System boundary

The experiment manager is the experimenter's control panel around the TRIAGo
teleoperation stack. It owns participant/session metadata, Williams Latin-square
allocation, trial recording, experiment events, post-trial feedback, preference
ranking, reproducibility snapshots, and participant reports.

The manager intentionally does not own the robot or simulation processes. The
robot/simulation stack and the condition-specific teleoperation launch are
started separately. The manager displays the expected launch command and
records the resulting ROS graph with `ros2 bag record`.

```mermaid
flowchart LR
    P[Participant] --> H[Haption device]
    H --> T[Raw teleoperation target]
    D[ProDMP learned reference] --> A[Shared-autonomy arbitrator]
    T --> A
    A --> Q[QP controller]
    Q --> R[TRIAGo robot or simulation]
    A --> F[Haptic force manager]
    F --> H

    L[counterbalancing.yaml] --> E[Experiment manager GUI]
    E --> S[Assigned Williams sequence]
    E --> M[Participant / session / trial metadata]
    E --> B[ros2 bag record]
    E --> X[Git / ROS / parameter snapshot]
    E --> V[Ratings and modality ranking]

    T --> B
    D --> B
    A --> B
    Q --> B
    R --> B
    F --> B
    H --> B
```

## 2. Experimental factors and modalities

The canonical conditions use two primary factors:

- **F — explicit haptic guidance**: learned-trajectory guidance forces are
  enabled or disabled;
- **B — robot-motion blending**: the robot command is human-only or blended
  with the learned reference.

The feedback strategy remains `clutch_shared_autonomy` in every cell, reducing
structural differences between conditions.

| Modality | Haptic guidance F | Robot blending B | Renderer |
| --- | ---: | ---: | --- |
| `C` | off | off | none |
| `CF-impedance` | on | off | impedance |
| `CF-vector_field` | on | off | vector field |
| `CB` | off | on | none |
| `CFB-impedance` | on | on | impedance |
| `CFB-vector_field` | on | on | vector field |

This is a core F × B design with renderer nested inside F-enabled conditions.
Renderer is undefined for `C` and `CB`, so the six modalities are not a fully
crossed F × B × renderer design.

## 3. Study-level Williams Latin square

### 3.1 Why independent randomization is not used

A random order generated separately for each participant may be reproducible,
but it does not guarantee that conditions are balanced across ordinal positions
or first-order carry-over transitions. The formal study therefore uses a
Williams balanced Latin square.

For six modalities, the generated canonical rows are:

| Sequence | Order |
| --- | --- |
| `LS01` | `C → CF-impedance → CFB-vector_field → CF-vector_field → CFB-impedance → CB` |
| `LS02` | `CF-impedance → CF-vector_field → C → CB → CFB-vector_field → CFB-impedance` |
| `LS03` | `CF-vector_field → CB → CF-impedance → CFB-impedance → C → CFB-vector_field` |
| `LS04` | `CB → CFB-impedance → CF-vector_field → CFB-vector_field → CF-impedance → C` |
| `LS05` | `CFB-impedance → CFB-vector_field → CB → C → CF-vector_field → CF-impedance` |
| `LS06` | `CFB-vector_field → C → CFB-impedance → CF-impedance → CB → CF-vector_field` |

Across every complete cohort of six participants:

- each modality appears once in each sequence position;
- each modality immediately precedes every other modality once;
- each Williams row is assigned once.

At intermediate sample sizes the sequence-count difference is at most one. Full
balance is restored at 6, 12, 18, ... allocated participants.

### 3.2 Persistent allocation

The condition-to-sequence rows are deterministic. The order in which sequence
IDs are assigned to participants is shuffled once with the study-level
`base_seed` and stored in:

```text
<output_root>/<study_name>/counterbalancing.yaml
```

The ledger stores:

- design schema, ID, type and SHA-256 hash;
- ordered modality labels;
- repetition count;
- base seed and assignment policy;
- every Williams row;
- seeded participant-assignment order;
- next global allocation index;
- one assignment record per participant.

Participant allocation is protected by an exclusive filesystem lock. Two GUI
instances cannot consume the same slot. The manager also checks that participant
folders and ledger assignments match before allocating another participant.

### 3.3 Immutable study design

After the first allocation, the manager refuses to continue if any hashed design
property changes, including:

- modality labels/order;
- design ID or design type;
- base seed;
- sequence-assignment randomization policy;
- repetition count.

The GUI exposes the study seed and repetition count as read-only fields in
Latin-square mode.

The formal default study name is
`triago_shared_autonomy_latin_square_v1`. A changed protocol must use a new
versioned study name or output root.

A dataset containing participant folders but no `counterbalancing.yaml` is
rejected. Historical pilot/randomized data are never silently treated as valid
Latin-square allocations.

### 3.4 Repetitions, aborts and retries

With one repetition, each participant follows the assigned row directly. With
multiple locked repetitions, successive blocks use successive Williams rows
cyclically. Each repetition block is therefore balanced across a complete
participant cohort.

An aborted physical attempt:

- keeps its bag and metadata;
- receives `status: aborted`;
- does not consume the scheduled position;
- does not alter the participant's assigned sequence;
- is retried with a new attempt ID at the same sequence position.

## 4. What the manager currently supports

### 4.1 Participant and session management

The GUI supports:

- automatic pseudonymous IDs (`P0001`, `P0002`, ...);
- age, teleoperation arm, robotics experience, haptics experience and notes;
- simulation or real-robot environment selection;
- world, task, repository path and recording profile;
- automatic sequence allocation and cohort progress;
- one participant directory with timestamped session data.

Only pseudonymous IDs should be stored in the dataset. Consent forms and any
identity mapping must remain outside the experiment directory.

### 4.2 Trial lifecycle

1. **Create Session + Assign Latin Square** allocates and persists the next
   sequence, then writes participant, session and trial-schedule metadata.
2. **Start Trial** checks expected topics, creates a unique attempt directory,
   captures reproducibility data, starts rosbag, and publishes `TRIAL_START`.
3. **Finish: Success** publishes `TASK_SUCCESS` and `TRIAL_END`, stops rosbag,
   and completes the scheduled position.
4. **Finish: Failure** publishes `TASK_FAILURE` and `TRIAL_END`, stops rosbag,
   and completes the scheduled position.
5. **Abort Trial** publishes `TRIAL_ABORT` and `TRIAL_END`, preserves the
   attempt, and leaves the same position pending.
6. Post-trial ratings and notes remain editable until the next trial starts.
7. A provisional modality ranking may be changed between completed trials; the
   final ranking is saved only after the schedule is complete.

Every scheduled position has a stable ID such as `trial_003`. Every physical
recording has a unique ID such as `trial_003_attempt_02`.

### 4.3 Preflight and recording profiles

Before recording, the manager checks:

- core topics expected in all modalities;
- F-specific topics when haptic guidance is active;
- B-specific topics when blending is active.

Missing topics produce an explicit warning and are saved in `trial.yaml`.

Topic selection is centralized in `config/experiment_topics.yaml`:

| Profile | Intended use |
| --- | --- |
| `full` | default scientific recording |
| `full_with_logs` | full recording plus `/rosout` |
| `lightweight` | smaller pilot/debug recording |

### 4.4 Subjective feedback and reports

The current 1–100 post-trial ratings are:

- guidance / assistance helpfulness;
- predictability;
- comfort;
- physical effort.

The participant report currently displays attempt counts, outcomes, retries,
durations, individual ratings, condition-wise mean ratings and final modality
ranking. Objective rosbag-derived metrics are not yet computed automatically.

## 5. Dataset structure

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
        uncommitted_changes.diff       # when relevant
        parameters/
        ros_graph/
        bag/
```

Important analysis fields are repeated in participant/session/trial metadata and
`trials.csv`:

- `counterbalancing_design_id` and `counterbalancing_design_hash`;
- `assigned_sequence_id`;
- `block_sequence_id`;
- `sequence_position`;
- `assignment_index`;
- `cohort_cycle` and `slot_in_cycle`;
- `repetition_block` and `trial_number`;
- stable scheduled-trial ID and unique attempt ID.

These fields allow order and carry-over effects to be modeled explicitly.

## 6. What is recorded

The `full` profile attempts to record a common schema in every modality. Topics
not published in a given condition remain absent from that bag.

### 6.1 Human input and Haption state

- raw per-arm teleoperation targets;
- device pose and velocity;
- buttons, deadman and active arm;
- feedback-enable and joystick-mode gates.

These support operator path length, speed, pauses, clutch/deadman usage,
workspace interactions and movement-smoothness metrics.

### 6.2 Learned reference and shared autonomy

- ProDMP generalizations and target states;
- per-arm guidance targets;
- linear/angular authority `alpha`;
- human and robot confidence terms;
- policy fields and selected reference index `j_star`;
- guidance-stiffness scaling.

These support authority exposure, confidence/authority consistency, human–robot
disagreement, phase progression and guidance convergence metrics.

### 6.3 Haptic-force chain

- synchronization wrench;
- guidance wrench;
- composed wrench;
- external, joystick and final device-force commands.

The complete chain supports force/torque RMS and peaks, impulse, power, work,
component contribution, directional alignment and oscillation analyses.

### 6.4 QP execution and safety

- QP target states and measured end-effector state;
- joint states and commanded joint velocities;
- CLF/CBF slacks and multipliers;
- vision-CBF diagnostics;
- QP/CBF update frequencies;
- manipulability information.

These support tracking error, path efficiency, jerk, constraint activity,
safety margins, controller timing and manipulability metrics.

### 6.5 Perception, grasp and handover

- tracked scene, frozen world snapshot and perception diagnostics;
- grasp state and per-arm grasp error;
- workspace-boundary events;
- held-object pose, twist, validity, identity and owner;
- assistance-arm and skill-ready handshakes.

These support phase segmentation, scene stability, grasp quality, object
stability, handover timing and failure-cause analysis.

### 6.6 Synchronization and reproducibility

- experiment events;
- `/tf`, `/tf_static` and `/clock`;
- parameter events and diagnostics;
- Git branch/commit/dirty state and uncommitted diff;
- ROS node/topic/service graph;
- package prefixes and selected node parameter dumps.

## 7. Metrics available now

| Family | Metric | Source |
| --- | --- | --- |
| outcome | success, failure and abort counts/rates | `trials.csv`, report |
| retry burden | attempts per scheduled position | `trials.csv` |
| efficiency | attempt duration | `trials.csv`, `trial.yaml` |
| subjective | helpfulness, predictability, comfort, physical effort | `trials.csv` |
| preference | final and provisional rank information | ranking/event files |
| order effects | sequence ID, position, assignment index, block | metadata/CSV |
| data quality | missing preflight topics, rosbag return code | `trial.yaml` |
| reproducibility | code, parameters, ROS graph and host | snapshot files |

## 8. Recommended rosbag-derived metrics

### Human behavior

- operator path length;
- velocity, acceleration and jerk;
- pauses and deadman-active ratio;
- clutch/button usage;
- bimanual coordination lag.

### Robot performance

- completion time and success probability;
- executed path length and path efficiency;
- translational and geodesic angular tracking error;
- final pose error;
- Cartesian and joint-level smoothness;
- command-to-motion latency.

### Shared autonomy and agency

- mean/integrated linear and angular authority;
- time in low/medium/high autonomy ranges;
- authority transitions and response delay;
- human–reference and human–executed disagreement;
- confidence margin and authority/confidence consistency;
- similarity between human command and executed command.

### Guidance quality

- cross-track and along-trajectory error;
- `j_star` progression/regression;
- velocity/policy-field alignment;
- convergence time after deviation;
- time inside a preregistered trajectory tube;
- impedance versus vector-field differences.

### Haptic interaction

- force/torque RMS, peak and percentiles;
- wrench impulse and guidance dose;
- synchronization versus guidance contribution;
- mechanical power and positive/negative/absolute work;
- time above preregistered comfort/safety thresholds;
- wrench/error directional alignment.

### QP safety

- minimum CBF value;
- CBF/CLF slack RMS, peak and integral;
- duration/count of safety violations;
- active-constraint fraction and multiplier integral;
- joint-limit proximity and command saturation;
- QP/CBF rate, jitter and deadline misses;
- manipulability minimum and time below threshold.

### Grasp, handover and perception

- time to grasp and handover-phase duration;
- grasp retries and grasp error;
- held-object pose/twist stability;
- skill command-to-ready latency;
- scene freeze time, track continuity and identity switches;
- downstream relationship between perception uncertainty, CBF activation and
  outcome.

## 9. Recommended primary endpoints

A compact preregistered primary set is:

1. success probability and completion time;
2. executed path efficiency and Cartesian jerk;
3. minimum CBF value and integrated CBF slack;
4. human-to-executed-command deviation;
5. integrated linear/angular authority;
6. haptic force RMS, peak and absolute work;
7. helpfulness, predictability, comfort and physical effort;
8. final modality ranking.

Secondary metrics should explain why a primary outcome changed rather than
replace it.

## 10. Statistical design

Every participant experiences repeated conditions, so analyses should use
within-participant or mixed-effects methods.

Recommended fixed effects:

- F, B and F × B;
- renderer nested within F-enabled modalities;
- sequence position and repetition block;
- previous modality or explicit first-order carry-over term when supported by
  sample size;
- cohort cycle when recruitment spans multiple complete squares.

Recommended random effects:

- participant intercept;
- participant slopes when sample size supports them.

Use logistic mixed models for binary success, suitable transformed/generalized
models for skewed duration/work metrics, and mixed or ordinal models for rating
scales. Report participant-level paired data, effect sizes and uncertainty
intervals in addition to p-values.

## 11. Preprocessing and quality rules

Define before final analysis:

- segment with `TRIAL_START` and `TRIAL_END`;
- use task events as authoritative outcomes;
- retain aborted attempts but analyze them separately;
- flag missing core topics or failed rosbag return codes;
- use per-arm authority topics in dual-arm trials;
- separate translation and rotation;
- use geodesic quaternion orientation errors;
- document every filter and resampling operation;
- retain participant, modality, renderer, sequence, position, previous modality,
  repetition block and attempt number in each derived row.

The recommended offline output is one tidy table per physical attempt plus an
optional per-sample/per-phase time-series table.

## 12. Current limitations and next priorities

Not yet automatic:

1. objective metric extraction from rosbag;
2. post-recording bag integrity/rate validation;
3. task-phase segmentation and failure taxonomy;
4. study-level reports across participants;
5. statistical tests and publication-ready plots;
6. standardized questionnaires beyond the four custom ratings;
7. explicit calibration/threshold metadata;
8. withdrawal/recruitment status management in the allocation ledger.

The highest-value next component is an offline analyzer that validates every
attempt, computes preregistered metrics, and writes one study-level table with
participant- and condition-level plots.

## 13. Relevant implementation files

- `config/study_config.yaml`: formal study name, modalities, design ID, seed and
  locked repetitions;
- `latin_square.py`: Williams construction, validation, design hash and schedule
  expansion;
- `counterbalancing_manager.py`: filesystem lock, ledger validation and
  participant allocation;
- `experiment_manager_counterbalanced.py`: GUI integration and sequence fields
  in `trials.csv`;
- `experiment_manager_report.py`: active executable layer and report refresh;
- `condition_scheduler.py`: condition parsing and legacy randomized scheduler;
- `experiment_manager_ranking_refined.py`: attempt IDs, preserved aborts and
  ranking workflow;
- `config/experiment_topics.yaml`: recording groups and profiles;
- `metadata_manager.py`: dataset/YAML persistence;
- `system_snapshot.py`: Git/ROS/parameter snapshot;
- `report_generator.py`: participant-level descriptive report;
- `test/test_latin_square_counterbalancing.py`: balance, persistence and design
  locking tests.
