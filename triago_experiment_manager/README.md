# TRIAGo Experiment Session Manager

`triago_experiment_manager` is the experimenter's control panel for the
C/CFI/CFV/CB/CFBI/CFBV shared-autonomy user study. It manages:

- study-level Williams Latin-square allocation;
- participant/session/trial metadata;
- rosbag recording and experiment events;
- QR codes that open the Google Forms questionnaires on the participant's phone;
- iterative and final modality ranking;
- an automatic participant report;
- software, ROS-graph and parameter snapshots.

The robot/simulation and teleoperation stacks remain separate from the manager.

For the full signal and metric catalogue, see
[`EXPERIMENT_ARCHITECTURE_AND_METRICS.md`](EXPERIMENT_ARCHITECTURE_AND_METRICS.md).
For the standalone recorder, see
[`EXPERIMENT_RECORDING.md`](EXPERIMENT_RECORDING.md).

## Experimental modalities

The default study contains six conditions. The name of a condition is also the
label used for sequences, trial folders, questionnaires and rankings, and it
alone fixes blending, guidance and the guidance renderer (resolved by
`triago_teleop_arms/condition_mapping.py`, the same table the launch files use):

| Condition | Blending (B) | Haptic guidance (F) | Renderer |
| --- | --- | --- | --- |
| `C` | off | off | none |
| `CFI` | off | on | impedance |
| `CFV` | off | on | tube / vector field |
| `CB` | on | off | none |
| `CFBI` | on | on | impedance |
| `CFBV` | on | on | tube / vector field |

`C` and `CB` have no haptic renderer because explicit guidance F is disabled.
`conditions:` in `config/study_config.yaml` therefore lists only
`- condition: <name>`; a `renderer:` that contradicts the condition is rejected,
and the former `CF`/`CFB` names (renderer-ambiguous) are no longer accepted.

## Study design: 6 conditions × 2 worlds, one trial each

Every participant tests each of the six conditions once in each world, always
in the same world order (`shield_world`, then `rack_world`), for 12 recorded
trials. The worlds and their tasks are defined in the `worlds` section of
`config/study_config.yaml`:

| World | Task |
| --- | --- |
| `shield_world` | right-arm pick, left-arm handover |
| `rack_world` | left-arm pick |

Each condition is a *condition block* of two consecutive trials (shield, rack).
The Williams square permutes the six blocks; the world order inside a block is
fixed and is therefore not counterbalanced (world is confounded with the
position inside the block).

**Questionnaire.** The condition questionnaire (Google Form, shown as a QR) is
filled in once per condition, after the rack trial of the block; after the
shield trial the manager moves straight on to the next trial. The final
modality ranking form is a copy of the ranking built condition by condition.

**Practice.** Before the first trial the participant tries plain teleoperation
(condition `C`) in the `tutorial` world to learn the device and the on-screen
information. It is not recorded, not rated and outside the Latin square; the
**Practice commands** button shows its launch commands.

## Launch commands

The simulation needs two terminals. The GUI shows both commands for the
current trial, with a Copy button each:

```bash
# 1. Gazebo / QP controller (restart whenever the world changes)
ros2 launch triago_qp_controller simulation.launch.py world_name:=shield_world

# 2. Teleoperation stack (the condition also resolves the guidance renderer)
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py \
  teleop_device:=haption haption_mode:=clutch \
  condition:=CFBV world_name:=shield_world
```

Both launches must use the same `world_name`. Because the world alternates
inside every condition block, both launches are restarted before every trial.
The condition derives the complete simulated handover stack. Real-robot
commands retain the robot launch's existing `strategy` and `left_handover`
arguments, and no simulation command is shown.

## Williams Latin-square counterbalancing

The formal configuration uses `balanced_latin_square` in
`config/study_config.yaml`. Across every complete cohort of six participants:

- every modality (condition block) appears once in every presentation position;
- every modality immediately precedes every other modality once;
- every Williams row is assigned once.

A Williams square is a Latin square for an even number of conditions that also
balances first-order carry-over, so each condition always follows a different
one instead of the same predecessor.

Assignments are serialized and persisted in:

```text
<output_root>/<study_name>/counterbalancing.yaml
```

The manager locks allocation across processes and rejects:

- modality/world/design/seed/repetition changes after the study begins;
- participant folders without a counterbalancing ledger;
- ledger/filesystem inconsistencies.

Aborted attempts retain their bag and metadata, do not consume the schedule
position, and are retried with a new attempt ID.

## Data check after a trial (`analyze_trial`)

Verifies that a trial was recorded properly; it computes no study metrics.

```bash
ros2 run triago_experiment_manager analyze_trial --participant P0001 --condition C --world shield_world
# optional: --session <session_dir> (several sessions), --root <dataset_root>
```

It writes into the trial folder `data_check.txt/json` and, in its `plots/` subfolder, `plot_health.png` (message raster per requested
topic + mean rate vs the expected minimum, with the verdict), `plot_triago_<arm>.png`
(robot side, ALWAYS one per arm; the assisted spans are tinted and arm switches marked), `plot_haption.png` (device side;
rows adapt to feedback/blending); the verdict is OK / WARN / FAIL.
A "no data" panel means the topic was not recorded. The exit status is 1 if a
trial FAILS. What is judged (expected rates, which topics are streams, events or
latched, arms per task, tolerated gaps) is the `TOPIC_SPEC` block at the top of
`analyze_trial.py`: edit it to match your system. Topics expected by the study
but absent from the recorded profile are reported as such (for example
`/arbitrator/<arm>/reference_debug` for bags recorded before it was added to `experiment_topics.yaml`).
Needs `matplotlib` and a sourced ROS 2 environment.

## Running the manager and the QR questionnaires

`experiment_manager` is the only GUI. The manager shows a QR code, the participant fills the
Google Form on a phone, and nothing is read back (no Google API, no OAuth, no
polling, no extra Python packages). Responses stay in Google Forms and are
joined to the dataset through the **Participant ID** field of each form.

```bash
ros2 run triago_experiment_manager experiment_manager
```

The window has one **Session and recording** section (the Participant ID is
generated automatically), the **Condition order** (the Williams Latin-square row
assigned to the participant, one line per condition with its progress), the
**ranking** and the **Participant questionnaires (QR)** panel.

**Resuming a participant.** In *Session and recording*, **Resume participant**
lists every participant of the dataset with its progress (the unfinished one
is preselected). **Resume session** reloads the latest session: completed
trials, the ranking built so far, the forms already shown and the next trial.
A recording interrupted by a crash or a closed window is kept as an `aborted`
attempt (`outcome: interrupted`) and its slot is repeated with a new attempt
number; if a finished condition was not yet placed in the ranking, the
placement is asked again. The sequence is never reallocated. Restart the
simulation and teleop before the next trial. Each resume is logged in
`session_resume.jsonl`.

**Participant report.** **Open Participant Report** (QR panel) opens
`participant_report.html` in the browser or a built-in viewer. The file is
regenerated after the session is created or resumed, after every finished trial
and after every confirmed ranking placement; a failure to write it is only
printed and never interrupts the experiment. Because the questionnaires live in
Google Forms and are not read back, the report lists attempts, outcomes,
durations, notes and the ranking, and shows the questionnaire columns as empty.

**Ranking.** It starts empty. After a condition is finished in both worlds it
is added at the bottom; the participant moves it to its place (Move Up / Move
Down, earlier entries can be adjusted too) and you press **Confirm placement**.
The next trial unlocks only after that. Every confirmation is saved to
`session_ranking.yaml` and appended to `ranking_history.jsonl`, so the final
ranking form is just a copy of the ranking built trial after trial.

The QR panel has one button per form and you decide when to switch:

- *Intake*: shown before the session with the next Participant ID. The manager
  no longer stores age/arm/experience (`participant.yaml` says they were
  collected in the intake form).
- *Condition questionnaire*: pre-filled with the condition of the last
  completed trial. Show it after the rack trial of the block.
- *Final ranking*: available once every condition is placed. It shows the
  ranking to copy and can pre-fill the six rank fields with `{rank_1}` ...
  `{rank_6}` (the choice text must equal the condition label).

A line above the buttons suggests the next form; it never blocks anything.
Every QR you show is logged to `form_events.jsonl` in the session folder.

Form links live in `config/qr_forms.yaml`. For each form add (or rename the old
"response token" question to) a short-answer question **Participant ID**, then
*More > Get pre-filled link*, type any text in it, copy the link and replace the
text with `{participant_id}`. You may pre-fill more fields with `{label}`,
`{condition}`, `{blending}`, `{feedback}`, `{worlds}`, `{trial_ids}`,
`{sequence_position}`, `{assigned_sequence_id}`, `{block_id}`, `{session_id}`
and `{study_name}`. The committed templates assume the old token question was
renamed (same entry ID); edit them if you created a new field.

## Post-trial questionnaire

The condition questionnaire (Google Form) uses this 1–7 protocol.

### Section A — retained NASA-TLX items

1. **Mental Demand** — How mentally demanding was the task?
   `1 = Very Low`, `7 = Very High`.
2. **Physical Demand** — How physically demanding was the task?
   `1 = Very Low`, `7 = Very High`.
3. **Performance** — How successful were you in accomplishing the task?
   `1 = Failure`, `7 = Perfect` (as published on the Google Form).

Performance is higher-is-better, unlike the original NASA-TLX item
(`1 = Perfect`), so it must not be reverse-coded.

### Section B — all retained

- **Control** — I felt in control of the robot's motion.
- **Trust** — I trusted the robot to do what I intended.
- **Smoothness / comfort** — The robot's motion felt smooth and comfortable.
- **Safety** — I felt safe during this trial.

Section B uses `1 = Strongly Disagree`, `7 = Strongly Agree`.

For `C`, where no haptic guidance or robot blending is active, Trust may be
submitted as `N/A` and is stored as blank. For `CFI`, `CFV`, `CB`, `CFBI`, and `CFBV`, Trust
must be a valid integer from 1 to 7.

## Trial lifecycle

1. Show the **Intake** QR before the session; the participant fills it in.
2. Create the session and inspect the assigned Latin-square sequence.
3. Launch the requested teleoperation condition (the GUI shows both commands).
4. Press **Start Trial** immediately before the participant starts.
5. Press Success, Failure or Abort.
6. After the second world of a condition, the participant places the condition
   in the ranking and you press **Confirm placement**; the next trial unlocks
   only then. Show the **Condition questionnaire** QR meanwhile.
7. Repeat for every assigned condition.
8. When every condition is placed, show the **Final ranking** QR, which
   pre-fills the ranking built so far.

## Form events

Every QR you show is appended to `form_events.jsonl` in the session folder
(form, participant, URL, condition/block). Ranking placements are appended to
`ranking_history.jsonl` and the current ranking is kept in
`session_ranking.yaml`.

## Dataset layout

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


## Run

```bash
colcon build --symlink-install --packages-up-to triago_experiment_manager
source install/setup.bash
ros2 run triago_experiment_manager experiment_manager
```

## Recording profiles and snapshots

`config/experiment_topics.yaml` is the source of truth for recorded topics.
Before every recording, the manager captures best-effort:

- Git branch, commit, dirty state and diff;
- ROS distribution/domain/RMW and host information;
- ROS node/topic/service graph;
- package prefixes;
- selected node parameter dumps.

## Privacy

Use only pseudonymous participant identifiers. Keep consent forms and any
identity-to-matriculus mapping outside the recorded dataset.

Using Google Forms introduces an external data processor and an online copy of
questionnaire responses. The study protocol, consent information, retention
policy and institutional approval should explicitly cover that data flow.
