# TRIAGo Experiment Session Manager

`triago_experiment_manager` is the experimenter's control panel for the
C/CF/CB/CFB shared-autonomy user study. It keeps robot/simulation launch
processes independent from the recorder, while managing participant metadata,
study-level Williams Latin-square counterbalancing, rosbag recording,
post-trial feedback, session ranking, automatic participant reports, and
software/ROS snapshots.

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
The seed field is read-only in Latin-square mode.

The manager refuses to create a new session when:

- the configured modalities, design ID, seed, or assignment policy differ from
  the persisted design hash;
- participant folders already exist for the study but no
  `counterbalancing.yaml` ledger exists.

This prevents an existing randomized/pilot dataset from being silently mixed
with the formal counterbalanced cohort. The default formal-study name is
`triago_shared_autonomy_latin_square_v1`; use a new versioned study name when
the experimental design changes.

An aborted physical attempt does not consume or change the participant's
sequence position. Its data are preserved, while the same scheduled condition
remains pending and receives a new attempt ID when retried.

With more than one repetition, the participant starts from the assigned
Williams row and successive repetition blocks use successive rows
cyclically. Thus each repetition block remains counterbalanced across a
complete participant cohort.

## Trial lifecycle

The GUI uses a strict recording lifecycle:

1. **Start Trial** creates a unique recording-attempt directory, captures the
   software/ROS snapshot, and starts `ros2 bag record`.
2. **Finish: Success** or **Finish: Failure** publishes the final in-bag events,
   stops rosbag cleanly with `SIGINT`, and marks the assigned schedule slot as
   completed.
3. The rating sliders and **Add Post-Trial Note** become editable only after a
   successful or failed completed trial. Changes are persisted back into
   `trial.yaml` and update the existing attempt row in `trials.csv`.
4. Starting the next trial freezes the previous trial's post-trial feedback and
   resets all 1–100 sliders to the configured default value, currently `50`,
   without modifying the previous trial's saved ratings.
5. **Abort Trial** stops rosbag, keeps the attempt directory and bag, saves
   `trial.yaml` with `status: aborted`, and writes one aborted-attempt row to
   `trials.csv`. The counterbalanced schedule slot remains pending so the same
   condition can be retried.
6. Every physical recording attempt gets a unique ID such as
   `trial_003_attempt_01`, while `schedule_trial_id: trial_003` remains stable
   across aborted retries and the eventual completed attempt.
7. After each completed trial, the participant may update a provisional
   best-to-worst modality ranking using **Move Up** / **Move Down**. Ranking
   editing is disabled while a trial is actively recording.
8. **Save Session Ranking** remains disabled until the final scheduled trial has
   been completed. The participant can then make final adjustments and save the
   overall ranking.

## Participant data

A new pseudonymous matriculus is generated automatically from the dataset
folder, for example `P0001`, `P0002`, and so on. The teleoperation-arm field is
limited to `left` or `right`. Robotics and haptics experience use the broader
configured eight-level spectrum in `config/study_config.yaml`.

`participant.yaml` and `session.yaml` also store the design ID/hash, assigned
sequence, global assignment index, cohort cycle, slot in the six-participant
cycle, and assignment timestamp.

## Post-trial feedback

The default 1–100 sliders are:

- guidance / assistance helpfulness;
- predictability;
- comfort;
- physical effort.

They are disabled while a trial is recording and enabled after Finish. Slider
changes are saved live for the most recently completed trial. Post-trial notes
are stored in `trial.yaml`, mirrored into the session `trials.csv` notes field,
and appended to the trial's `events.jsonl` as `POST_TRIAL_NOTE` events.

## Session ranking

The participant may update a provisional ranking of the six modalities between
completed trials. This allows the preference order to evolve as more modalities
are experienced. **Move Up** and **Move Down** are available during the
post-trial phase and disabled while recording.

The ranking can be saved as the final session ranking only after all scheduled
trials are complete. The saved ranking is separate from the counterbalanced
presentation order and is written to:

- `session_ranking.yaml`;
- `session.yaml` under `modality_ranking`.

## Automatic participant report

Each participant directory contains a self-contained HTML report:

```text
P0001/participant_report.html
```

The report is regenerated automatically when a session is created, after every
Success/Failure/Abort attempt, when post-trial ratings or notes change, and when
the final ranking is saved. The GUI also provides **Open Participant Report** to
open the current report in the default browser.

The report contains:

- participant data: matriculus, age, teleoperation arm, robotics experience,
  haptics experience, and participant notes;
- total number of recorded attempts;
- counts labelled **Finished (success)**, **Finished (failure)**, and **Abort**;
- a full attempt table including the stable scheduled-trial ID and retry number;
- mean 1–100 ratings for each condition;
- the individual rated attempts used to form those condition summaries;
- the saved final modality ranking.

Aborted attempts remain visible in the attempt table. When an aborted attempt
has no post-trial ratings, it does not contribute to the condition rating mean.
The HTML file is self-contained and can be copied or opened without a web
server.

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
3. Copy the displayed teleop launch command with the **Copy** button and launch
   the requested condition.
4. Click **Start Trial** immediately before the participant begins the task.
5. Click **Finish: Success** or **Finish: Failure** as soon as the task ends, or
   **Abort Trial** if the attempt must be preserved but repeated.
6. For a completed Success/Failure trial, collect the participant's 1–100
   ratings and optional post-trial notes.
7. Optionally update the provisional modality ranking and open the participant
   report to inspect progress.
8. Start the next assigned condition, or retry the same condition after an
   aborted attempt.
9. After the last scheduled condition is completed, make any final ranking
   adjustments and click **Save Session Ranking**.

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
        trial.yaml              # status: aborted
        recorded_topics.txt
        events.jsonl
        recorder.log
        system_snapshot.yaml
        parameters/
        ros_graph/
        bag/
      trial_003_attempt_02_CF-vector_field/
        trial.yaml              # status: complete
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
- `assigned_sequence_id` — the participant's Williams row;
- `block_sequence_id` — the row used for this repetition block;
- `sequence_position` — ordinal position inside the block;
- `assignment_index`, `cohort_cycle`, and `slot_in_cycle`;
- `schedule_trial_id` — stable assigned schedule slot, e.g. `trial_003`;
- `trial_id` — unique physical recording attempt, e.g.
  `trial_003_attempt_01` and `trial_003_attempt_02`;
- `attempt_number` — `1`, `2`, and so on.

This preserves aborted data for later analysis while keeping the participant's
counterbalanced sequence unchanged until one attempt completes with Success or
Failure.

## Recording profiles

`config/experiment_topics.yaml` is the single source of truth for topic
selection. The default `full` profile records the same schema for every
condition, including the original QP/controller metrics plus raw human input,
shared-autonomy state, ProDMP context, Haption device state, the complete
haptic-force chain, task/safety events, experiment events, TF, clock, and
parameter events.

Add newly introduced task/perception topics to a topic group in the YAML rather
than editing the GUI code.

## Reproducibility snapshots

Before each recording start, the manager captures best-effort:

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
