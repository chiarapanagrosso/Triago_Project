# TRIAGo shared-autonomy experiment architecture and metrics

This page describes the experiment infrastructure currently available on the
`main` branch, the data captured by `triago_experiment_manager`, and the metrics
that can be derived for a shared-autonomy teleoperation study.

> Scope: this document describes the current implementation. Metrics marked
> **available in the participant report** are already computed automatically.
> Metrics marked **derived from rosbag** are supported by the recorded signals
> but still require an offline analysis pipeline.

## 1. Purpose and system boundary

`triago_experiment_manager` is the experimenter's control panel around the
TRIAGo teleoperation stack. It manages participant/session metadata,
experimental-condition scheduling, trial recording, post-trial feedback,
preference ranking, reproducibility snapshots, and participant-level reports.

The manager intentionally does **not** own the robot or simulation processes.
The robot/simulation stack and the teleoperation launch are started separately.
For each randomized trial, the GUI displays the expected teleoperation launch
command and records the resulting ROS graph with `ros2 bag record`.

```mermaid
flowchart LR
    P[Participant] --> H[Haption device]
    H --> T[Teleoperation targets]
    D[ProDMP / learned reference] --> A[Shared-autonomy arbitrator]
    T --> A
    A --> Q[QP controller]
    Q --> R[TRIAGo robot or simulation]
    A --> F[Haptic force manager]
    F --> H

    E[Experiment manager GUI] --> S[Randomized schedule]
    E --> M[Participant / session / trial metadata]
    E --> B[ros2 bag record]
    E --> X[System and parameter snapshot]
    E --> V[Post-trial ratings and ranking]

    T --> B
    D --> B
    A --> B
    Q --> B
    R --> B
    F --> B
    H --> B
```

## 2. Experimental factors and supported modalities

The canonical condition mapping uses two experimental factors:

- **F — explicit haptic guidance**: learned-trajectory guidance forces are
  enabled or disabled;
- **B — robot-motion blending**: the robot command is human-only or blended
  with the learned reference.

The feedback strategy remains `clutch_shared_autonomy` in every condition, so
the same architecture stays active and only the F/B factors change.

| Condition | Haptic guidance F | Robot blending B | Robot command | Guidance renderer |
| --- | ---: | ---: | --- | --- |
| `C` | off | off | human command through the common arbitrator pipeline | none |
| `CF-impedance` | on | off | human command | impedance |
| `CF-vector_field` | on | off | human command | vector field |
| `CB` | off | on | human/learned-reference blend | none |
| `CFB-impedance` | on | on | human/learned-reference blend | impedance |
| `CFB-vector_field` | on | on | human/learned-reference blend | vector field |

This is a core 2 × 2 F/B design with the haptic renderer as a sub-factor that
exists only when F is enabled. The default configuration contains one
repetition of all six modalities; the repetition count is configurable.

## 3. What the experiment manager currently supports

### 3.1 Participant and session management

The GUI currently supports:

- automatic pseudonymous participant IDs (`P0001`, `P0002`, ...);
- age, teleoperation arm, robotics experience, haptics experience, and notes;
- simulation or real-robot environment selection;
- world, task, repository path, recording profile, repetition count, and random
  seed selection;
- one participant directory containing one or more timestamped sessions.

Only pseudonymous IDs should be stored in the experiment dataset. Consent forms
and identity mappings must remain outside the recorded data.

### 3.2 Reproducible condition scheduling

For every repetition block, the six configured modalities are independently
shuffled. The manager:

- stores the random seed;
- writes the complete schedule before the first trial;
- avoids repeating the same condition across consecutive block boundaries when
  possible;
- keeps a stable scheduled-trial ID such as `trial_003`;
- assigns a unique physical-attempt ID such as `trial_003_attempt_02`.

An aborted attempt is preserved but does not consume its scheduled condition.
The same condition remains pending and can be retried.

### 3.3 Trial lifecycle and experiment events

The active entry point is:

```bash
ros2 run triago_experiment_manager experiment_manager
```

It uses the following lifecycle:

1. **Create Session + Randomize Order** creates participant/session metadata and
   the persisted randomized schedule.
2. **Start Trial** performs the topic preflight, creates a unique attempt
   directory, captures the system snapshot, starts rosbag, and publishes
   `TRIAL_START`.
3. **Finish: Success** publishes `TASK_SUCCESS` and `TRIAL_END`, stops rosbag,
   and marks the scheduled trial complete.
4. **Finish: Failure** publishes `TASK_FAILURE` and `TRIAL_END`, stops rosbag,
   and marks the scheduled trial complete.
5. **Abort Trial** publishes `TRIAL_ABORT` and `TRIAL_END`, preserves the bag and
   metadata, and leaves the scheduled condition pending for a new attempt.
6. After a completed trial, ratings and notes remain editable until the next
   trial starts.

Experiment events contain ROS time, wall time, participant/session/trial IDs,
condition, renderer, and event-specific fields. They are both published on
`/experiment/events` and appended to `events.jsonl` in the attempt directory.

### 3.4 Preflight checks

Before recording, the manager checks topic visibility. It separates missing
signals into:

- core topics expected in every condition;
- F-specific topics expected when haptic guidance is active;
- B-specific topics expected when blending is active.

Missing topics produce a warning rather than a hard failure because some
signals appear only after the active arm and learned reference are ready. The
missing-topic result is saved in `trial.yaml` for later data-quality filtering.

### 3.5 Rosbag profiles

Topic selection is centralized in `config/experiment_topics.yaml`.

| Profile | Intended use | Content |
| --- | --- | --- |
| `full` | default scientific recording | all analysis groups except `/rosout` |
| `full_with_logs` | debugging-heavy recording | `full` plus `/rosout` |
| `lightweight` | smaller bags / pilot trials | human input, arbitration, Haption, haptic feedback, task/handover and experiment events |

A standalone recorder is also available for a single ad-hoc real or simulated
trial when the complete participant-session GUI is unnecessary.

### 3.6 Post-trial feedback and preference ranking

The current 1–100 post-trial ratings are:

- guidance / assistance helpfulness;
- predictability;
- comfort;
- physical effort.

Ratings are saved live to `trial.yaml` and the corresponding `trials.csv` row.
Timestamped post-trial notes are stored in the trial metadata and appended as
`POST_TRIAL_NOTE` events.

A provisional best-to-worst ranking can be updated between completed trials.
The final ranking can be saved only after every scheduled condition is
complete. It is stored independently from the randomized presentation order.

### 3.7 Automatic participant report

Each participant directory contains a self-contained HTML report:

```text
P0001/participant_report.html
```

The report is regenerated after session creation, attempt completion/abort,
rating or note changes, and final ranking changes.

The report currently computes and displays:

- number of recorded attempts;
- success, failure, and abort counts;
- attempt IDs, scheduled-trial IDs, retry numbers, conditions, outcomes and
  durations;
- individual post-trial ratings;
- mean post-trial ratings by condition;
- final modality ranking.

The report does **not yet compute objective rosbag-derived metrics** such as
trajectory error, smoothness, autonomy use, force exposure, or safety margins.
The signals required for those analyses are already included in the recording
profiles described below.

### 3.8 Reproducibility snapshot

Before every recording, the manager captures best-effort:

- host/platform, ROS distribution, ROS domain ID, and RMW implementation;
- Git branch, commit, dirty state, and uncommitted diff;
- ROS node, topic, and service graph;
- package installation prefixes;
- parameter dumps for the arbitrator, force manager/router, target manager, and
  QP controller when available;
- exact topic list and rosbag command used for the attempt.

## 4. Dataset structure

```text
<output_root>/triago_shared_autonomy/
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
        uncommitted_changes.diff       # only when relevant
        parameters/
        ros_graph/
        bag/
```

The files serve different levels of analysis:

- `participant.yaml`: participant covariates;
- `session.yaml`: environment, task, seed, repetitions, profile and ranking;
- `trial_schedule.yaml`: randomized order and completion state;
- `trials.csv`: one analysis-friendly row per physical attempt;
- `trial.yaml`: complete attempt metadata, preflight result, launch command,
  outcome, timing, ratings and notes;
- `events.jsonl`: timestamped experiment annotations;
- `bag/`: synchronized high-rate experimental signals;
- `system_snapshot.yaml`, `parameters/`, `ros_graph/`: reproducibility and
  confound diagnosis.

## 5. What is recorded

The default `full` profile attempts to record the same schema in all
conditions. A topic that is not published in a particular condition is simply
absent from that bag.

### 5.1 QP performance and robot execution

Representative topics:

- `/qp/target_state/right`, `/qp/target_state/left`;
- `/qp_debug/ee_real`;
- `/joint_states` and per-arm joint-velocity commands;
- CLF/CBF slacks and Lagrange multipliers;
- vision-CBF constraint, slack and multipliers;
- QP and CBF update frequencies;
- CLF parameters and manipulability information.

These signals support executed-motion reconstruction, target tracking,
constraint activity, safety-margin, smoothness, and controller timing metrics.

### 5.2 Raw human input

Representative topics:

- `/teleop/target_state/right`;
- `/teleop/target_state/left`.

These are the operator-generated targets before shared-autonomy modification.
They are essential for separating human intent from the command executed by the
robot.

### 5.3 Shared-autonomy state

Representative topics:

- per-arm guidance targets;
- per-arm linear/angular blending authority `alpha`;
- per-arm guidance-stiffness scaling;
- human and robot confidence terms;
- selected learned-reference index `j_star`;
- per-arm policy fields;
- linear and angular confidence diagnostics.

Both legacy unqualified and per-arm authority topics are recorded. In dual-arm
analysis, the per-arm topics should be treated as authoritative.

### 5.4 ProDMP context

Representative topics:

- per-arm ProDMP generalizations;
- per-arm ProDMP target states.

These signals provide the learned nominal trajectory and its current target,
which can be compared with operator intent and executed robot motion.

### 5.5 Haption device state

Representative topics:

- pose and velocity;
- buttons and deadman state;
- active arm;
- feedback-enabled gate;
- joystick-mode state.

These signals support device-motion, clutch/deadman usage, interaction-time and
human-effort analyses.

### 5.6 Haptic force chain

Representative topics:

- synchronization wrench;
- guidance wrench;
- composed wrench;
- external-force command;
- joystick-force command;
- final device-force command.

Recording the complete chain makes it possible to distinguish synchronization,
guidance and final rendered-force contributions instead of analyzing only the
final wrench.

### 5.7 Task, safety, grasp and handover

Representative topics:

- grasp state and per-arm grasp error;
- workspace-boundary events;
- held-object pose, twist, validity, identity and owner;
- selected assistance arm;
- left-skill command/readiness handshake;
- learned terminal orientation.

These support task-phase segmentation, grasp/handover quality, object stability
and failure-cause analysis.

### 5.8 Perception

Representative topics:

- bounding boxes and tracked scene;
- frozen world snapshot;
- shape/classifier diagnostics;
- world and exploration state;
- perception-integration gate;
- head-control owner.

The default profile records perception results, not raw RGB-D streams. The
standalone recorder can optionally include raw RGB-D and intermediate point
clouds for perception-validation trials.

### 5.9 Synchronization and diagnostics

The profiles can also record:

- `/experiment/events`;
- `/tf` and `/tf_static`;
- `/clock`;
- `/parameter_events` and `/diagnostics`;
- `/rosout` only in `full_with_logs`.

## 6. Metrics available for a shared-autonomy study

### 6.1 Metrics already available without rosbag processing

These are directly available in `trials.csv`, YAML metadata, events, or the
participant report:

| Family | Metric | Source |
| --- | --- | --- |
| task outcome | success rate, failure rate, abort rate | `trials.csv` |
| retry burden | attempts per scheduled trial, aborted-attempt count | `trials.csv`, `trial_schedule.yaml` |
| efficiency | trial completion duration | `trials.csv`, `trial.yaml` |
| subjective | helpfulness, predictability, comfort, physical effort | `trials.csv` |
| preference | final rank and provisional changes | `session_ranking.yaml`, experiment events |
| order effects | trial number, repetition block, randomized order | `trial_schedule.yaml` |
| data quality | missing preflight topics, rosbag return code | `trial.yaml` |
| reproducibility | code version, parameters, ROS graph and host | snapshot files |

### 6.2 Human-input metrics — derived from rosbag

Using Haption pose/velocity and raw teleoperation targets:

- operator path length;
- translation and rotation completion time;
- mean, RMS and peak operator speed;
- acceleration and jerk RMS;
- spectral-arc-length or another validated smoothness measure;
- number and duration of motion pauses;
- deadman-active ratio and inactive time;
- clutch/button activation count and duration, where message fields expose it;
- workspace-boundary event count;
- bimanual coordination lag when both arms are active.

These metrics describe workload and movement quality before the robot modifies
the command.

### 6.3 Robot execution and tracking metrics — derived from rosbag

Using raw human targets, ProDMP targets, QP targets and measured end-effector
state:

- executed end-effector path length;
- translational and angular tracking error to the QP target;
- integrated absolute error and RMS error;
- final pose error;
- human-to-executed-command deviation;
- learned-reference-to-executed-command deviation;
- joint-velocity RMS and peak;
- robot Cartesian velocity/acceleration/jerk;
- command-to-motion latency through timestamped cross-correlation;
- path efficiency: straight-line distance divided by executed path length.

For orientation errors, use a quaternion/geodesic angular distance rather than
subtracting Euler angles.

### 6.4 Arbitration and authority metrics — derived from rosbag

Using per-arm `alpha`, confidence terms, guidance targets and policy fields:

- mean, median and time distribution of linear/angular authority;
- fraction of trial spent in low, medium and high autonomy;
- authority variation and number of significant authority transitions;
- integrated autonomy exposure: time integral of `alpha`;
- human/robot confidence margin and disagreement duration;
- correlation between confidence difference and selected authority;
- authority response delay after confidence changes;
- operator-versus-reference disagreement angle;
- fraction of disagreement resolved in the learned-reference direction;
- per-arm differences and authority handoff during bimanual phases.

Report linear and angular authority separately; combining them prematurely can
hide condition-specific effects.

### 6.5 Guidance-quality metrics — derived from rosbag

Using guidance targets, policy fields, `j_star`, ProDMP states and human motion:

- distance from the operator/device state to the guidance trajectory;
- along-trajectory and cross-track errors;
- phase/index progression and regressions in `j_star`;
- alignment between human velocity and policy-field direction;
- guidance convergence rate after a deviation;
- time spent inside a chosen trajectory tube;
- guidance-stiffness exposure, separately for translation and rotation;
- renderer comparison: impedance versus vector-field convergence, overshoot and
  residual cross-track error.

### 6.6 Haptic-interaction metrics — derived from rosbag

Using device velocity and the synchronization/guidance/composed/final wrenches:

- force and torque RMS, mean, peak and percentile values;
- force/torque impulse: integral of wrench magnitude over time;
- synchronization-force and guidance-force contributions;
- composed-to-commanded wrench consistency;
- rendered mechanical power `P = force · linear_velocity + torque · angular_velocity`;
- positive, negative and absolute haptic work;
- time above comfort/safety force thresholds;
- force-direction alignment with trajectory error or desired correction;
- oscillation/content in selected frequency bands;
- force onset latency after a guidance error.

Thresholds must be defined from the device specification and the approved
experimental safety protocol rather than selected after inspecting outcomes.

### 6.7 QP safety and controller metrics — derived from rosbag

Using CBF values, slacks, multipliers, command rates and joint states:

- minimum CBF value and minimum distance-to-boundary proxy;
- number and total duration of CBF violations;
- CBF slack peak, RMS and integral;
- CLF slack peak, RMS and integral;
- fraction of samples with active safety constraints;
- CBF and joint-constraint multiplier magnitude/integral;
- vision-CBF activation and violation duration;
- joint-limit proximity and commanded-velocity saturation;
- QP/CBF mean frequency, jitter and deadline-miss fraction;
- manipulability minimum, mean and time below threshold.

The sign convention of each CBF topic must be verified once in the controller
implementation before interpreting a negative or positive value as unsafe.

### 6.8 Task, grasp and handover metrics — derived from rosbag/events

Using grasp state, errors, held-object state and skill handshakes:

- time to first grasp;
- grasp-phase and handover-phase durations;
- grasp error at closure and over the hold phase;
- number of grasp retries;
- held-object pose/twist stability;
- invalid-held-object duration and ownership transitions;
- assistance-arm selection correctness;
- skill-command-to-ready latency;
- task success conditioned on grasp/handover phase;
- failure taxonomy from events and experimenter notes.

### 6.9 Perception metrics — derived from rosbag

Using tracked scene, frozen snapshot and diagnostics:

- scene-exploration and freeze time;
- number of detected/tracked objects;
- track-ID continuity and identity switches;
- pose/size jitter before freeze;
- classifier confidence and shape-consistency statistics;
- integration-gate availability;
- perception-to-control readiness latency;
- pose/geometry error against Gazebo ground truth in simulation;
- downstream effect of perception uncertainty on CBF activation and task
  outcome.

### 6.10 Subjective and preference metrics

From the four 1–100 ratings and final ranking:

- condition-wise mean/median and confidence intervals;
- within-participant condition differences;
- helpfulness-versus-authority and effort-versus-force correlations;
- renderer preference within F-enabled conditions;
- rank scores, pairwise preference counts or a Plackett–Luce ranking model;
- agreement between objective performance and subjective preference.

Do not treat repeated trials from the same participant as statistically
independent.

### 6.11 Useful composite metrics

Composite metrics can be useful, but should be preregistered and reported with
their components. Candidate definitions include:

- **path efficiency** = direct start-to-goal distance / executed path length;
- **assistance exposure** = integral of authority over trial duration;
- **guidance dose** = integral of guidance-wrench magnitude over time;
- **intervention efficiency** = reduction in task error per unit assistance
  exposure;
- **safety-normalized completion time** = completion time plus a preregistered
  penalty for CBF violations/slack;
- **agency preservation** = similarity between raw human command and executed
  command, interpreted together with task success and safety;
- **handover quality score** = preregistered combination of success, duration,
  object stability and grasp error.

A composite score should not replace the underlying outcome, safety, workload
and agency metrics.

## 7. Recommended primary study endpoints

A compact analysis set that avoids excessive metric fishing is:

1. **Task performance**: success probability and completion time.
2. **Motion quality**: executed path efficiency and Cartesian jerk.
3. **Safety**: minimum CBF value and integrated CBF slack.
4. **Human contribution / agency**: human-to-executed-command deviation.
5. **Autonomy use**: mean/integrated per-arm linear and angular authority.
6. **Haptic burden**: force RMS, peak and absolute haptic work.
7. **Subjective response**: helpfulness, predictability, comfort and physical
   effort.
8. **Preference**: final modality ranking.

Secondary metrics can then explain *why* a condition improved or degraded a
primary endpoint.

## 8. Suggested statistical design

Because every participant experiences multiple conditions, analyses should be
within-participant or mixed-effects rather than independent-sample tests.

Recommended model structure:

- fixed effects: F, B, F × B, renderer nested within F-enabled trials, trial
  order and repetition block;
- random effects: participant intercept, with participant slopes when the sample
  size supports them;
- binary outcomes: logistic mixed-effects model;
- positive/skewed durations and force/work metrics: transformed linear mixed
  model or an appropriate generalized mixed model;
- 1–100 ratings: mixed-effects model with residual checks, or an ordinal model
  if the scale is treated ordinally;
- final ranking: pairwise/rank model or descriptive within-participant rank
  summaries.

The six default modalities are not a fully crossed F × B × renderer design,
because renderer is undefined when F is off. Renderer comparisons should
therefore be restricted to `CF-*` and `CFB-*` trials or represented as nested
within F.

Always report participant-level points or paired changes in addition to group
means. Include effect sizes and uncertainty intervals, not only p-values.

## 9. Preprocessing and data-quality rules

Define these rules before the final analysis:

- use `/clock` consistently for simulation and ROS timestamps for signal
  alignment;
- segment trials with `TRIAL_START` and `TRIAL_END`, not bag start/stop alone;
- use `TASK_SUCCESS`, `TASK_FAILURE` and `TRIAL_ABORT` as authoritative outcome
  annotations;
- preserve aborted attempts but analyze them separately from completed trials;
- exclude or flag attempts with missing core topics, failed rosbag return codes,
  severe frequency loss or invalid device gates;
- resample signals only after checking native publication rates;
- unwrap quaternion signs and compute geodesic orientation errors;
- filter only when justified, and report filter type/cutoff;
- separate translation and rotation metrics;
- use per-arm arbitration topics for dual-arm experiments;
- retain condition label, renderer, participant, trial order, repetition block
  and attempt number in every derived-metric row.

A recommended offline output is one tidy table with one row per physical
attempt and columns for metadata, subjective ratings, and every derived metric.
Time-series features can be stored in a separate per-sample or per-phase table.

## 10. Current limitations and next implementation priorities

The current manager provides strong recording and reproducibility support, but
the following study components are not yet automatic:

1. objective metric extraction from rosbag;
2. bag integrity/rate validation after each trial;
3. automated task-phase segmentation and failure taxonomy;
4. group-level reports across participants;
5. statistical tests and publication-ready plots;
6. standardized questionnaires beyond the four custom 1–100 ratings;
7. explicit device/robot calibration metadata and threshold validation;
8. a machine-readable metric-definition file with units, formulas and required
   topics.

The highest-value next component is an offline analysis package that reads each
session, validates required topics, segments attempts from experiment events,
computes the recommended primary metrics, and writes a single study-level CSV
plus participant- and condition-level plots.

## 11. Relevant implementation files

- `setup.py`: active console entry point;
- `config/study_config.yaml`: participant fields, conditions, ratings,
  repetitions and snapshot nodes;
- `config/experiment_topics.yaml`: recording groups and profiles;
- `condition_scheduler.py`: reproducible randomized schedule;
- `experiment_manager.py`: base GUI, preflight, events and recording lifecycle;
- `experiment_manager_refactored.py`: strict post-trial state machine;
- `experiment_manager_ranking_refined.py`: preserved aborted attempts, unique
  attempt IDs and ranking workflow;
- `experiment_manager_rating_reset.py`: rating reset at the next successful
  trial start;
- `experiment_manager_report.py`: active GUI and automatic HTML-report updates;
- `metadata_manager.py`: dataset structure and metadata persistence;
- `bag_manager.py`: rosbag process management;
- `system_snapshot.py`: Git/ROS/system reproducibility snapshot;
- `report_generator.py`: current participant-level descriptive report.
