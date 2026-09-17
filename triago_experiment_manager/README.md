# TRIAGo Experiment Session Manager

`triago_experiment_manager` is the experimenter's control panel for the
C/CF/CB/CFB shared-autonomy user study. It manages:

- study-level Williams Latin-square allocation;
- participant/session/trial metadata;
- rosbag recording and experiment events;
- an optional Google Forms + QR workflow;
- a local 1–7 questionnaire fallback;
- iterative and final modality ranking;
- automatic participant reports;
- software, ROS-graph and parameter snapshots.

The robot/simulation and teleoperation stacks remain separate from the manager.

For the full signal and metric catalogue, see
[`EXPERIMENT_ARCHITECTURE_AND_METRICS.md`](EXPERIMENT_ARCHITECTURE_AND_METRICS.md).
For the standalone recorder, see
[`EXPERIMENT_RECORDING.md`](EXPERIMENT_RECORDING.md).

## Experimental modalities

The default study contains:

- `C`
- `CF-impedance`
- `CF-vector_field`
- `CB`
- `CFB-impedance`
- `CFB-vector_field`

`C` and `CB` have no haptic renderer because explicit guidance F is disabled.

For simulation trials, the GUI now emits the simulation launch's public
device interface, for example:

```bash
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py \
  teleop_device:=haption haption_mode:=clutch \
  condition:=CFB guidance_renderer:=vector_field world_name:=tutorial
```

The condition derives the complete simulated handover stack. Real-robot
commands retain the robot launch's existing `strategy` and `left_handover`
arguments.

## Williams Latin-square counterbalancing

The formal configuration uses `balanced_latin_square` in
`config/study_config.yaml`. Across every complete cohort of six participants:

- every modality appears once in every presentation position;
- every modality immediately precedes every other modality once;
- every Williams row is assigned once.

Assignments are serialized and persisted in:

```text
<output_root>/<study_name>/counterbalancing.yaml
```

The manager locks allocation across processes and rejects:

- modality/design/seed/repetition changes after the study begins;
- participant folders without a counterbalancing ledger;
- ledger/filesystem inconsistencies.

Aborted attempts retain their bag and metadata, do not consume the schedule
position, and are retried with a new attempt ID.

## Google Forms + QR workflow

Google Forms integration is optional and disabled in the committed template
until form IDs and OAuth credentials are configured.

The local experiment dataset remains authoritative. A Google response is never
considered complete merely because it exists online: the manager must match its
unique token, validate every value, and import it into local YAML/CSV files.

The recommended workflow uses three forms.

### 1. Participant intake form

Before a Latin-square sequence is allocated, the GUI displays a QR code for a
single intake form. It should collect only:

- age;
- teleoperation arm;
- robotics experience;
- haptics experience;
- optional notes;
- the required prefilled response token.

Do not collect name, email address or another direct identity field. After the
matching response is imported, the GUI fields are populated and the operator
may create the participant session. Sequence allocation therefore happens only
after valid intake data are available.

### 2. Reusable post-trial form

After each Success or Failure:

1. the trial and bag are closed;
2. the GUI issues a new random response token;
3. a prefilled URL and QR code are generated for that exact attempt;
4. the participant fills the form on a phone/tablet;
5. the manager polls the Google Forms API in a background thread;
6. the matching response is validated and copied to `trial.yaml` and
   `trials.csv`;
7. only then are the next trial and iterative ranking controls unlocked.

This lets the experimenter prepare the next robot/simulation condition while
the participant completes the questionnaire.

The prefilled URL may also include participant/session/trial/modality metadata,
but the random response token is the authoritative join key. The manager stores
only its SHA-256 hash in the experiment metadata.

### 3. Final ranking form

The participant builds the preference order **iteratively in the GUI** after
each imported post-trial questionnaire. No Google ranking submission is needed
between trials.

After the final trial:

1. the participant finishes arranging all six modalities in the GUI;
2. the operator presses **Save Session Ranking**;
3. the GUI freezes the current order and displays a final QR code;
4. the QR window shows the selected best-to-worst order as a copying reference;
5. the participant manually copies it into the final Google Form;
6. the manager validates that every modality appears exactly once and that the
   submitted order exactly matches the GUI;
7. only then is `session_ranking.yaml` finalized.

Use six required dropdown questions:

```text
Rank 1 (best)
Rank 2
Rank 3
Rank 4
Rank 5
Rank 6 (worst)
```

Each dropdown must contain the exact six modality labels. Do not use free-text
ranking fields. The form should permit another submission so an invalid or
mismatching response can be corrected.

### Local fallback

The QR window includes **Use Local GUI Fallback** for the post-trial
questionnaire. This preserves experiment continuity during:

- internet failure;
- Google authentication failure;
- phone/tablet problems;
- Google service interruption;
- form configuration mistakes.

Both paths write the same seven questionnaire fields. The data source is
recorded as `google_form`, `gui_fallback`, or `gui`.

## Post-trial questionnaire

The post-trial form and local fallback use the same 1–7 protocol.

### Section A — retained NASA-TLX items

1. **Mental Demand** — How mentally demanding was the task?
   `1 = Very Low`, `7 = Very High`.
2. **Physical Demand** — How physically demanding was the task?
   `1 = Very Low`, `7 = Very High`.
3. **Performance** — How successful were you in accomplishing the task?
   `1 = Perfect`, `7 = Failure`.

Performance is lower-is-better and must not be silently combined with
higher-is-better HRI items.

### Section B — all retained

- **Control** — I felt in control of the robot's motion.
- **Trust** — I trusted the robot to do what I intended.
- **Smoothness / comfort** — The robot's motion felt smooth and comfortable.
- **Safety** — I felt safe during this trial.

Section B uses `1 = Strongly Disagree`, `7 = Strongly Agree`.

For `C`, where no haptic guidance or robot blending is active, Trust may be
submitted as `N/A` and is stored as blank. For `CF-*`, `CB`, and `CFB-*`, Trust
must be a valid integer from 1 to 7.

## Configure Google Forms

### Install Python dependencies

The package declares the required Python dependencies. In an existing ROS
environment they can also be installed explicitly:

```bash
python3 -m pip install --upgrade \
  qrcode[pil] \
  google-api-python-client \
  google-auth-httplib2 \
  google-auth-oauthlib
```

### Create Google Cloud credentials

1. Create/select a Google Cloud project.
2. Enable the **Google Forms API**.
3. Configure the OAuth consent screen.
4. Create an OAuth client of type **Desktop app**.
5. Save the downloaded JSON as:

```text
~/.config/triago/google_forms/credentials.json
```

The first API check opens a browser for authorization and then stores the local
refresh token at:

```text
~/.config/triago/google_forms/token.json
```

Keep both files outside Git and outside the participant dataset.

### Create and publish the forms

Create and publish the three forms described above. Recommended responder
settings:

- do not collect email addresses;
- do not require participant sign-in unless the approved protocol requires it;
- do not enable “limit to one response”;
- do not shuffle questions;
- require every applicable questionnaire/ranking answer;
- keep the token question required and label it “Do not edit”.

### Generate each prefilled URL template

For each form:

1. Open **More → Pre-fill form**.
2. Put a distinctive marker such as `TRIAGO_RESPONSE_TOKEN` in the token field.
3. Generate and copy the prefilled responder link.
4. Replace that marker in the copied URL with `{response_token}`.
5. Paste the result into `config/google_forms.yaml`.

The renderer also accepts Google-encoded `%7Bresponse_token%7D`.

Other available post-trial placeholders include:

```text
{participant_id}
{session_id}
{trial_id}
{schedule_trial_id}
{condition}
{renderer}
{modality}
{sequence_position}
{assigned_sequence_id}
```

Only add a placeholder when the corresponding Google Form field is included in
the generated prefilled URL.

### Obtain Forms API question IDs

The `entry.*` numbers in a prefilled URL are not the Forms API question IDs.
After inserting each form's API `form_id` in `config/google_forms.yaml`, run:

```bash
ros2 run triago_experiment_manager google_forms_inspect --form intake
ros2 run triago_experiment_manager google_forms_inspect --form post_trial
ros2 run triago_experiment_manager google_forms_inspect --form final_ranking
```

Copy the printed question IDs into the YAML mappings.

For the final ranking, list the six API question IDs in best-to-worst order:

```yaml
rank_question_ids:
  - <Rank 1 question ID>
  - <Rank 2 question ID>
  - <Rank 3 question ID>
  - <Rank 4 question ID>
  - <Rank 5 question ID>
  - <Rank 6 question ID>
```

Finally set:

```yaml
google_forms:
  enabled: true
```

Rebuild after changing the installed configuration source:

```bash
colcon build --symlink-install --packages-up-to triago_experiment_manager
source install/setup.bash
```

## Trial lifecycle

1. Import participant intake through its QR code.
2. Create the session and inspect the assigned Latin-square sequence.
3. Launch the requested teleoperation condition.
4. Press **Start Trial** immediately before the participant starts.
5. Press Success, Failure or Abort.
6. For Success/Failure, let the participant complete the post-trial QR form.
7. While waiting, prepare the next condition.
8. When the manager imports the response, update the provisional ranking.
9. Repeat for every assigned condition.
10. After the final questionnaire, arrange the final GUI ranking.
11. Press **Save Session Ranking** and let the participant copy it into the
    final ranking form.
12. Continue only after the manager confirms an exact match.

A rejected Google submission does not unlock the next state. The QR remains
valid and the participant may submit a corrected response.

## Google Forms metadata

Imported responses record:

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

Post-trial attempts additionally record:

```text
questionnaire_version
questionnaire_status
questionnaire_completed_at
mental_demand_1_7
physical_demand_1_7
performance_1_7
control_1_7
trust_1_7
smoothness_comfort_1_7
safety_1_7
```

The final ranking confirmation is copied to both `session.yaml` and
`session_ranking.yaml`.

## Iterative and final ranking

After every valid questionnaire import, **Move Up** and **Move Down** become
available for provisional ranking changes. Final save remains locked until:

- every scheduled modality is complete;
- the final trial questionnaire is imported/saved;
- the final Google ranking submission matches the current GUI order.

The final ranking remains independent from presentation order.

## Automatic participant report

Each participant directory contains:

```text
P0001/participant_report.html
```

The report includes attempts, outcomes, durations, questionnaire results,
condition-level means and final ranking. Trust N/A is excluded from Trust means.
The report is regenerated after local or Google questionnaire imports and after
ranking confirmation.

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

Google credentials and OAuth tokens must never be stored in this tree.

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
