# TRIAGo Experiment Session Manager

`triago_experiment_manager` is the experimenter's control panel for the
C/CF/CB/CFB shared-autonomy user study. It keeps robot/simulation launch
processes independent from the recorder, while managing participant metadata,
study-level Williams Latin-square counterbalancing, rosbag recording, a
mandatory post-trial questionnaire, session ranking, automatic participant
reports, and software/ROS snapshots.

It also owns the lightweight standalone recorder used for a single real-robot
handover or an ad-hoc simulation trial. Use
[`EXPERIMENT_RECORDING.md`](EXPERIMENT_RECORDING.md) when the full participant
session GUI is not needed.

For a study-facing description of the full architecture, recorded signals,
objective and subjective metrics, preprocessing rules, and suggested
statistical models, see
[`EXPERIMENT_ARCHITECTURE_AND_METRICS.md`](EXPERIMENT_ARCHITECTURE_AND_METRICS.md).

## Experimental modalities

The default study configuration contains these six meaningful modalities:

- `C`
- `CF-impedance`
- `CF-vector_field`
- `CB`
- `CFB-impedance`
- `CFB-vector_field`

`C` and `CB` have no renderer because explicit guidance F is disabled. The six
modalities are assigned through a Williams balanced Latin square rather than
being shuffled independently for every participant.

## Study-level Latin-square counterbalancing

The formal study uses the `balanced_latin_square` mode configured in
`config/study_config.yaml`. For six modalities, the manager constructs six
Williams sequences. Across every complete cohort of six participants:

- every modality appears exactly once in every presentation position;
- every modality immediately precedes every other modality exactly once;
- every sequence is assigned exactly once.

The canonical rows are generated from the configured modality order. Their
participant-assignment order is shuffled only once with the study-level
`base_seed` and then persisted. It is never shuffled independently inside a
participant session.

When a session is created, the manager takes an exclusive filesystem lock and
atomically reserves the next sequence slot in:

```text
<output_root>/<study_name>/counterbalancing.yaml
```

The ledger contains the immutable design ID/hash, all Williams rows, the seeded
sequence-assignment order, the next allocation index, and one assignment record
per participant. The GUI displays the assigned sequence, cohort cycle, and slot.
The seed and repetition fields are read-only in Latin-square mode.

The manager refuses to create a new session when:

- the configured modalities, design ID, seed, repetition count, or assignment
  policy differ from the persisted design hash;
- participant folders already exist for the study but no
  `counterbalancing.yaml` ledger exists;
- the ledger and participant directories are inconsistent.

This prevents an existing randomized/pilot dataset from being silently mixed
with the formal counterbalanced cohort. The default formal-study name is
`triago_shared_autonomy_latin_square_v1`; use a new versioned study name when
the experimental design changes.

An aborted physical attempt does not consume or change the participant's
sequence position. Its data are preserved, while the same scheduled condition
remains pending and receives a new attempt ID when retried.

With more than one repetition, the participant starts from the assigned
Williams row and successive repetition blocks use successive rows cyclically.
Thus each repetition block remains counterbalanced across a complete
participant cohort.

## Mandatory post-trial questionnaire

The formal workflow administers the questionnaire directly in the GUI. A
Google Form is therefore not required and no external form response has to be
matched back to participant/trial IDs.

The questionnaire is completed immediately after every trial that ends with
**Success** or **Failure**, before the next condition can start. It uses a
1–7 scale and keeps the requested subset of the supplied questionnaire:

### Section A - Workload

1. **Mental Demand** - How mentally demanding was the task?
   `1 = Very Low`, `7 = Very High`.
2. **Physical Demand** - How physically demanding was the task?
   `1 = Very Low`, `7 = Very High`.
3. **Performance** (original item 4) - How successful were you in accomplishing
   the task? `1 = Perfect`, `7 = Failure`.

The Performance item has the opposite desirable direction from most positive
HRI ratings: a lower Performance score means better perceived performance.
Do not reverse or average this item silently during analysis.

### Section B - Control, Trust & Comfort

4. **Control** - I felt in control of the robot's motion.
5. **Trust** - I trusted the robot to do what I intended.
6. **Smoothness / comfort** - The robot's motion felt smooth and comfortable.
7. **Safety** - I felt safe during this trial.

All Section B items use `1 = Strongly Disagree` and `7 = Strongly Agree`.
For a condition with no active assistance (`C`), Trust is automatically stored
as not applicable/blank and its slider is disabled. Trust remains required for
`CF-*`, `CB`, and `CFB-*` because at least haptic guidance or robot blending is
active.

The questionnaire has an explicit **Save Post-Trial Questionnaire** button.
Until it is saved:

- **Start Trial** remains disabled;
- provisional and final ranking controls remain disabled;
- closing the manager through the normal window action is blocked;
- the attempt is marked `questionnaire_status: pending` or `draft` rather than
  being treated as a completed response.

Changing a value after saving invalidates the previous response and requires a
new save. A successful save writes the seven fields to `trial.yaml` and
`trials.csv`, records `questionnaire_completed_at`, and appends a
`POST_TRIAL_QUESTIONNAIRE_SAVED` event to `events.jsonl` and
`/experiment/events`.

Optional qualitative observations remain available through **Add Post-Trial
Note**.

## Trial lifecycle

The GUI uses a strict recording and questionnaire lifecycle:

1. **Start Trial** creates a unique recording-attempt directory, captures the
   software/ROS snapshot, and starts `ros2 bag record`.
2. **Finish: Success** or **Finish: Failure** publishes the final in-bag events,
   stops rosbag cleanly with `SIGINT`, and marks the assigned schedule slot as
   completed.
3. The seven questionnaire sliders, optional note control, and questionnaire
   save button become available.
4. The participant completes and explicitly saves the questionnaire. Only then
   does the next trial become available.
5. Starting the next trial freezes the previous response and resets the sliders
   to the neutral value `4` without modifying the saved response.
6. **Abort Trial** stops rosbag, keeps the attempt directory and bag, saves
   `trial.yaml` with `status: aborted`, and writes one aborted-attempt row to
   `trials.csv`. An aborted attempt does not require a questionnaire and the
   counterbalanced schedule slot remains pending.
7. Every physical recording attempt gets a unique ID such as
   `trial_003_attempt_01`, while `schedule_trial_id: trial_003` remains stable
   across aborted retries and the eventual completed attempt.
8. After a completed questionnaire, the participant may update a provisional
   best-to-worst modality ranking using **Move Up** / **Move Down**.
9. **Save Session Ranking** remains disabled until the final scheduled trial and
   its questionnaire have been completed.

## Participant data

A new pseudonymous matriculus is generated automatically from the dataset
folder, for example `P0001`, `P0002`, and so on. The teleoperation-arm field is
limited to `left` or `right`. Robotics and haptics experience use the configured
eight-level spectrum in `config/study_config.yaml`.

`participant.yaml` and `session.yaml` also store the design ID/hash, assigned
sequence, global assignment index, cohort cycle, slot in the six-participant
cycle, and assignment timestamp.

## Final modality ranking

The participant may update a provisional ranking of the six modalities between
trials, but only after the immediately preceding questionnaire has been saved.
The final best-to-worst ranking can be saved only after all scheduled trials and
the final questionnaire are complete.

The ranking is separate from the counterbalanced presentation order and is
written to:

- `session_ranking.yaml`;
- `session.yaml` under `modality_ranking`.

## Automatic participant report

Each participant directory contains a self-contained HTML report:

```text
P0001/participant_report.html
```

The report is regenerated automatically when a session is created, after every
Success/Failure/Abort attempt, when a questionnaire is saved or invalidated,
when notes change, and when the final ranking is saved. The GUI also provides
**Open Participant Report**.

The report contains:

- participant data;
- total recorded attempts and success/failure/abort counts;
- a full attempt table including stable scheduled-trial ID and retry number;
- individual 1–7 questionnaire responses;
- mean questionnaire responses by modality;
- the saved final modality ranking.

Blank Trust values for no-assistance trials are displayed as `N/A` and excluded
from the Trust mean. Aborted attempts remain visible but do not contribute to
questionnaire means.

## Run

```bash
colcon build --symlink-install --packages-up-to triago_experiment_manager
source install/setup.bash
ros2 run triago_experiment_manager experiment_manager
```

For one standalone bag, start this launch file before scene exploration and
stop it with `Ctrl-C` after the task finishes:

```bash
ros2 launch triago_experiment_manager experiment_record.launch.py \
  trial_id:=T001 condition:=CF \
  include_rgbd:=false notes:="real RGB-D right pick, left handover"
```

Typical formal-study workflow:

1. Start the robot or simulation stack separately.
2. Create a participant session and inspect the assigned Latin-square sequence.
3. Copy the displayed teleop launch command and launch the requested condition.
4. Click **Start Trial** immediately before the participant begins the task.
5. Click **Finish: Success** or **Finish: Failure**, or **Abort Trial** for a
   technical/invalid attempt that must be preserved and repeated.
6. For Success/Failure, let the participant complete all applicable 1–7 items,
   add any optional note, and click **Save Post-Trial Questionnaire**.
7. Optionally update the provisional modality ranking.
8. Start the next assigned condition, or retry the same condition after an
   aborted attempt.
9. After the final questionnaire, arrange all six tested modalities from best
   to worst and click **Save Session Ranking**.

## Dataset layout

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

The corresponding `trials.csv` rows contain:

- `counterbalancing_design_id` and `counterbalancing_design_hash`;
- `assigned_sequence_id`, `block_sequence_id`, and `sequence_position`;
- `assignment_index`, `cohort_cycle`, and `slot_in_cycle`;
- stable `schedule_trial_id`, unique physical `trial_id`, and `attempt_number`;
- `questionnaire_version`, `questionnaire_status`, and
  `questionnaire_completed_at`;
- `mental_demand_1_7`;
- `physical_demand_1_7`;
- `performance_1_7`;
- `control_1_7`;
- `trust_1_7` (blank for no-assistance conditions);
- `smoothness_comfort_1_7`;
- `safety_1_7`;
- outcome, duration, and notes.

## Recording profiles

`config/experiment_topics.yaml` is the single source of truth for topic
selection. The default `full` profile records the same schema for every
condition, including QP/controller metrics, raw human input, shared-autonomy
state, ProDMP context, Haption device state, the complete haptic-force chain,
task/safety events, experiment events, TF, clock, and parameter events.

Add newly introduced task/perception topics to a topic group in the YAML rather
than editing the GUI code.

## Reproducibility snapshots

Before every recording, the manager captures best-effort:

- current Git branch, commit, dirty state, and uncommitted diff;
- ROS distribution/domain/RMW and host information;
- ROS node/topic/service graph;
- package installation prefixes;
- parameter dumps for the arbitrator, force manager/router, target manager,
  and QP controller when those nodes are available.

## Privacy

Use only the generated pseudonymous matriculus in the dataset. Keep consent
forms and any mapping from real identity to matriculus outside the recorded
experiment data.
