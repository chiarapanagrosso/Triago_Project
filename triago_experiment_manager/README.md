# TRIAGo Experiment Session Manager

`triago_experiment_manager` is the experimenter's control panel for the C/CF/CB/CFB shared-autonomy user study. It manages participant/session/trial metadata, reproducible randomized condition order, rosbag recording, experiment events, post-trial ratings, and a final per-session ranking of the tested modalities.

It intentionally does **not** start or stop the robot controller. Robot/simulation launch processes remain independent from the recorder for safety.

## Run

```bash
colcon build --symlink-install --packages-up-to triago_experiment_manager
source install/setup.bash
colcon test --packages-select triago_experiment_manager --event-handlers console_direct+
colcon test-result --verbose
ros2 run triago_experiment_manager experiment_manager
```

## Participant matriculus

The participant ID is generated automatically from the dataset directory as `P0001`, `P0002`, `P0003`, and so on. The prefix and width are configured in `config/study_config.yaml`. Existing participant folders are scanned and the next numeric ID is selected automatically. The matriculus field is read-only in the GUI.

The participant form records age, teleoperation arm (`right` or `left`), robotics experience, haptics experience, and optional notes. Both experience fields use an eight-level spectrum from none to professional/researcher.

Use the generated matriculus as the pseudonymous participant identifier. Keep any mapping to real identities outside the recorded dataset.

## Randomized conditions

The default session contains six modalities: `C`, `CF-impedance`, `CF-vector_field`, `CB`, `CFB-impedance`, and `CFB-vector_field`.

Each repetition block contains every modality exactly once and is independently shuffled using a persisted random seed. A fixed seed reproduces the exact same schedule. `C` and `CB` never carry a renderer because explicit haptic guidance F is disabled in those conditions.

The randomized presentation order is stored in `trial_schedule.yaml` before data collection starts.

## Session modality ranking

The bottom section of the GUI contains a best-to-worst ranking editor for the six tested modalities. Select a modality and use **Move Up** / **Move Down**. Save the result with **Save Session Ranking**. The ranking is stored in `session_ranking.yaml` and mirrored into `session.yaml`. It is independent from the randomized presentation order.

## Post-trial ratings

Every trial has integer sliders from `1` to `100` for guidance/assistance helpfulness, predictability, comfort, and physical effort. Values are saved in both `trial.yaml` and the session-level `trials.csv` index.

## Launch command copy

For the next randomized condition, the GUI displays the expected teleoperation launch command. The **Copy** button places the full command on the system clipboard.

## Recording profiles

`config/experiment_topics.yaml` is the single source of truth for rosbag topic selection. The default `full` profile preserves the existing QP performance topics and adds raw human target commands, shared-autonomy confidence/authority state, ProDMP context, Haption device state, the complete haptic force chain, task/safety events, experiment events, TF, clock, parameter events, and diagnostics when available.

The optional `full_with_logs` profile additionally records `/rosout`.

Add new task/perception topics to the YAML rather than hard-coding them in the GUI.

## Trial lifecycle

1. Start the robot or simulation stack separately.
2. Start the experiment manager.
3. Verify the automatically generated matriculus and enter participant data.
4. Set repetitions and optionally a fixed random seed.
5. Click **Create Session + Randomize Order**.
6. Copy and launch the displayed teleoperation command for the next condition.
7. Check ROS preflight status.
8. Click **Start Trial**.
9. Finish with Success, Failure, or Abort.
10. Adjust the 1–100 post-trial ratings.
11. Continue through the randomized order.
12. Build and save the final best-to-worst modality ranking.

`ros2 bag record` runs in a separate process group. Trial completion sends `SIGINT` so rosbag can finalize its metadata cleanly.

## Dataset layout

```text
<output_root>/triago_shared_autonomy/
  P0001/
    participant.yaml
    session_YYYYMMDD_HHMMSS/
      session.yaml
      trial_schedule.yaml
      session_ranking.yaml
      trials.csv
      trial_001_CF-vector_field/
        trial.yaml
        system_snapshot.yaml
        uncommitted_changes.diff
        recorded_topics.txt
        events.jsonl
        recorder.log
        parameters/
        ros_graph/
        bag/
```

Before each trial, the manager captures best-effort Git state, ROS graph information, package prefixes, and parameter dumps for the main arbitration, haptic, teleoperation, and QP nodes.

## Experiment events

The manager publishes JSON on `/experiment/events`. Trial events are also mirrored to `events.jsonl`. Automatic events include `TRIAL_START`, `TASK_SUCCESS`, `TASK_FAILURE`, `TRIAL_ABORT`, `TRIAL_END`, and `SESSION_RANKING_UPDATED`. The **Add Event / Note** button publishes `EXPERIMENTER_NOTE` during an active trial.
