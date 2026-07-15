# TRIAGo Experiment Session Manager

`triago_experiment_manager` is the experimenter's control panel for the
C/CF/CB/CFB shared-autonomy user study. It does **not** start or stop the robot
controller: robot/simulation launch processes remain independent for safety.
The manager owns participant/session/trial metadata, reproducible randomized
condition order, rosbag recording, experiment events, and software/ROS
snapshots.

## Experimental modalities

The default study configuration randomizes these six meaningful modalities:

- `C`
- `CF-impedance`
- `CF-vector_field`
- `CB`
- `CFB-impedance`
- `CFB-vector_field`

`C` and `CB` have no renderer because explicit guidance F is disabled. Each
repetition is independently shuffled with a persisted random seed; the
scheduler avoids an identical condition at adjacent repetition-block
boundaries when possible. The exact order is written to
`trial_schedule.yaml` before the first trial starts.

## Run

```bash
colcon build --symlink-install --packages-up-to triago_experiment_manager
source install/setup.bash
ros2 run triago_experiment_manager experiment_manager
```

Typical workflow:

1. Start the robot or simulation stack separately.
2. Enter a pseudonymous participant ID and session settings.
3. Set the number of repetitions and optionally a fixed random seed.
4. Click **Create Session + Randomize Order**.
5. Use the displayed launch command for the next condition.
6. Click **Start Trial**. The manager captures system state and starts rosbag.
7. Finish with Success, Failure, or Abort; the bag is stopped with `SIGINT` so
   rosbag metadata is finalized cleanly.

## Dataset layout

```text
<output_root>/triago_shared_autonomy/
  P007/
    participant.yaml
    session_YYYYMMDD_HHMMSS/
      session.yaml
      trial_schedule.yaml
      trials.csv
      trial_001_CF-vector_field/
        trial.yaml
        system_snapshot.yaml
        uncommitted_changes.diff      # only when the configured repo is dirty
        recorded_topics.txt
        events.jsonl
        recorder.log
        parameters/
        ros_graph/
        bag/
```

The folder name is never the only source of truth: `trial.yaml` stores the
condition, renderer, repetition block, environment, task, preflight result,
rosbag command, timestamps, outcome, ratings, notes, and exact expected teleop
launch command.

## Recording profiles

`config/experiment_topics.yaml` is the single source of truth for topic
selection. The default `full` profile records the same schema for every
condition, including topics that may remain silent in F-off or B-off trials.
This makes downstream analysis consistent.

Beyond the pre-existing QP performance topics, the default profile adds:

- raw human commands: `/teleop/target_state/{left,right}`;
- complete arbitration state: guidance targets, stiffness scales, alpha,
  robot/human confidences, scaled confidences, `j_star`, and confidence debug;
- ProDMP generalization/target context;
- Haption pose, velocity, buttons, deadman, active arm, feedback enable state;
- `W_sync`, `W_guide`, composed wrench, external/joystick/final force commands;
- grasp state and workspace-boundary events;
- `/experiment/events`;
- `/tf`, `/tf_static`, `/clock`, and `/parameter_events`.

`full_with_logs` additionally records `/rosout`. It is not the default because
high-volume logs can significantly enlarge bags.

Add newly introduced task/perception topics to a topic group in the YAML rather
than editing the GUI code.

## Experiment events

The manager publishes JSON on `/experiment/events` and mirrors each event to
`events.jsonl`. Events include exact ROS and wall-clock timestamps and trial
identity. Automatic events currently include:

- `TRIAL_START`
- `TASK_SUCCESS`
- `TASK_FAILURE`
- `TRIAL_ABORT`
- `TRIAL_END`

The **Add Event / Note** button publishes `EXPERIMENTER_NOTE` with free text.
The event topic is part of every default recording profile.

## Reproducibility snapshots

Before starting rosbag, each trial captures best-effort:

- current Git branch, commit, dirty state, and uncommitted diff;
- ROS distribution/domain/RMW and host information;
- ROS node/topic/service graph;
- package installation prefixes;
- parameter dumps for the arbitrator, force manager/router, target manager,
  and QP controller when those nodes are available.

Snapshot failures are recorded rather than silently aborting the entire study.

## Preflight behavior

The GUI reports missing core, F-specific, and B-specific topics before a trial.
This is advisory rather than an unconditional block because some guidance
publishers legitimately appear only after an active arm and generalized
trajectory are ready. The experimenter must explicitly confirm continuation
when expected topics are missing.

## Privacy

Use pseudonymous participant IDs in the dataset. Keep consent forms and any
mapping from real identity to participant ID outside the recorded dataset.
