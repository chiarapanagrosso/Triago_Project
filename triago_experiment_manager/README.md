# triago_experiment_manager

The experimenter's control panel for the shared-autonomy user study. A Tk
window that:
- allocates each participant a condition order from a Williams Latin square,
  persisted across participants;
- records one rosbag per trial attempt, with metadata, events and a snapshot
  of the software and ROS graph;
- shows the questionnaires (Google Forms) as QR codes, with the Participant
  ID pre-filled;
- builds the participant's ranking of the conditions, one condition at a
  time;
- writes an HTML participant report.

It does not start the robot or the simulation; it shows the launch commands
to run for each trial. The package also contains `analyze_trial`, a data check
for a recorded trial, and `experiment_record.launch.py`, a recorder without
the GUI.

## Run it

```bash
ros2 run triago_experiment_manager experiment_manager
```

The GUI shows two launch commands for the current trial, each with a Copy
button: the simulation (`triago_qp_controller simulation.launch.py
world_name:=…`) and the teleoperation (`triago_teleop_arms
teleop_arms_sim.launch.py … condition:=… world_name:=…`). Restart both before
every trial, since the world changes inside each condition block. **Practice
commands** shows the commands of the practice run, which is not recorded.

**Data check of a recorded trial.** It verifies that the trial was recorded
properly; it computes no study metrics.

```bash
ros2 run triago_experiment_manager analyze_trial --participant P0001 --condition C --world shield_world
# optional: --session <session folder>, --root <dataset root>
```

It writes `data_check.txt` / `.json` and plots (`plots/plot_health.png`, one
`plot_triago_<arm>.png` per arm, `plot_haption.png`) into the trial folder.
The verdict is OK, WARN or FAIL; the exit status is 1 on FAIL. What it
expects of each topic (rate, stream or event, which arms per task) is the
`TOPIC_SPEC` block at the top of `analyze_trial.py`.

**Recording without the GUI** (for example on the robot):

```bash
ros2 launch triago_experiment_manager experiment_record.launch.py trial_id:=T001 condition:=CFI
```

| Argument | Default | Purpose |
| --- | --- | --- |
| `output_root` | `./Triago_Real_Bags` | Folder for the bags. Each bag is `<timestamp>_<condition>_<trial_id>`, with a `*_trial.yaml` next to it. |
| `trial_id`, `condition`, `notes` | `T001`, `CFI`, empty | Labels stored in the sidecar. |
| `profile` | `full_with_logs` | Recording profile of `config/experiment_topics.yaml`. |
| `include_rgbd` | `false` | Also record the camera's clouds and images (large). |
| `camera_prefix` | `head_arm_rgbd` | Camera namespace; `camera_head_camera_rgbd` in simulation. |
| `storage_id` | `sqlite3` | rosbag2 storage plugin. |

Stop it with `Ctrl-C`.

## Interfaces

| | Topic | Type | Notes |
| --- | --- | --- | --- |
| out | `/experiment/events` | `std_msgs/String` | JSON events: `TRIAL_START`, `TRIAL_END`, `TRIAL_ABORT`, notes, `FORM_QR_SHOWN`, … with ROS and wall time. |

The recorded topics are the selected profile of
`config/experiment_topics.yaml`, which is shared with the launch file. Before
a trial starts, the manager checks which of the expected topics are missing
and asks before recording without them.

## Configuration

- **`config/study_config.yaml`**:
  - `study`: study name (also the dataset folder name), output root,
    defaults (environment, recording profile);
  - `worlds`: the two worlds in their fixed order, each with its task;
  - `practice`: world and condition of the unrecorded practice run;
  - `conditions`: the six conditions. The name alone sets blending, guidance
    and renderer, resolved by `triago_teleop_arms/condition_mapping.py`;
  - `randomization`: Williams design ID, seed, repetitions;
  - `participant`: ID prefix and width (`P0001`);
  - `snapshot`: nodes whose parameters are dumped, and packages whose paths
    are recorded;
  - `rosbag`: storage and compression;
  - `post_trial_ratings`, `session_ranking`: used by the GUI layers below
    (the rating sliders are hidden in the QR version).
- **`config/qr_forms.yaml`**: the three forms (`intake`, `condition`,
  `final_ranking`) as Google Forms pre-filled links, with `{participant_id}`
  and other placeholders. The file's header explains how to get a link.
- **`config/experiment_topics.yaml`**: topic groups, and the profiles
  `full`, `full_with_logs` and `lightweight` built from them. It also lists
  the topics the preflight check expects for every condition, and those
  expected only with guidance (F) or blending (B).

## How it works

**Study design.** Each participant runs the six conditions once in each
world. A condition is a block of two consecutive trials (`shield_world`, then
`rack_world`), so 12 recorded trials. The Williams square permutes the six
blocks: across six participants, each condition appears once in each
position and follows every other condition once.

**Allocation.** The order is drawn when the session is created and stored in
`<output_root>/<study name>/counterbalancing.yaml`. That file is the
authoritative ledger: a file lock protects it, and a study whose design, seed
or conditions change after the first participant is rejected.
`sequence_grid.csv` and `sequence_grid.md` are derived views of it; do not
edit them.

**A trial attempt.** **Start Trial** creates the attempt folder, starts
`ros2 bag record` with the profile's topics, takes the snapshot in the
background and publishes `TRIAL_START`. **Finish: Success / Failure**
closes it. **Abort Trial** keeps the bag with status `aborted` and leaves
the slot pending, so the next attempt of the same condition gets a new attempt
number. The order is never re-drawn.

**Ranking.** It starts empty. When a condition is finished in both worlds,
it is added at the bottom. The participant moves it to its place, and the
experimenter presses **Confirm placement**; the next trial unlocks only then.
The final ranking form is a copy of this ranking.

**Questionnaires.** The QR panel has one button per form. A line above
suggests the next one but never blocks. The manager only builds the link;
nothing is read back. Responses stay in Google Forms and are joined to the
dataset through the Participant ID.

**Resume.** **Resume participant** / **Resume session** reload the latest
session of a participant: completed trials, ranking, forms already shown, next
trial. A recording interrupted by a crash is kept as an aborted attempt.

**Report.** `participant_report.html` is regenerated after every session
event and opens from the QR panel. A failure to write it is printed and never
stops the experiment.

**Code structure.** The GUI class is a chain of subclasses, each adding one
feature on top of the previous one:

```
experiment_manager.ExperimentApp                   base window, session, recording, snapshot, preflight
 └ experiment_manager_refactored                   post-trial notes and ratings flow
   └ experiment_manager_ranking_refined            attempt IDs, abort that keeps the bag
     └ experiment_manager_rating_reset             reset of the rating sliders
       └ experiment_manager_counterbalanced        Williams allocation
         └ experiment_manager_qr                   QR panel, ranking placement, resume, report
```

`experiment_manager_qr` is the entry point. It hides the widgets of earlier
layers that it replaces (the rating sliders, the separate participant
section). The helper modules have no GUI code:
- `latin_square`, `counterbalancing_manager` and `sequence_grid`: allocation;
- `metadata_manager`: dataset files;
- `bag_manager`: the recorder process;
- `system_snapshot`;
- `qr_forms`, `qr_encoder` and `qr_render`;
- `session_resume`;
- `report_generator` and `report_viewer`;
- `trial_data` and `analyze_trial`: offline checking.

**Dataset layout.**

```text
<output_root>/<study name>/
  counterbalancing.yaml, sequence_grid.csv, sequence_grid.md
  P0001/
    participant.yaml, participant_report.html
    session_<YYYYMMDD_HHMMSS>/
      session.yaml, trial_schedule.yaml, trials.csv
      session_ranking.yaml, ranking_history.jsonl
      form_events.jsonl, session_resume.jsonl
      trial_003_attempt_01_CFV/
        trial.yaml, events.jsonl, recorded_topics.txt, recorder.log
        system_snapshot.yaml, parameters/, ros_graph/
        bag/
```

Use only pseudonymous participant IDs, and keep any mapping to real
identities outside the dataset. The questionnaire answers are stored by
Google Forms, so the consent and ethics approval must cover that.

## Dependencies outside rosdep

- None for the QR codes: `qr_render` uses `qrcode`, `segno` or the
  `qrencode` command if installed, and otherwise its own encoder
  (`qr_encoder.py`).
- `analyze_trial` needs `numpy` and `matplotlib`, which `package.xml` does
  not declare.
- The three Google Forms, whose links are in `config/qr_forms.yaml`.
