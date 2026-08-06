# TRIAGo experiment-manager GUI variants

The package intentionally exposes two independent GUI workflows.

## 1. Local GUI

Run:

```bash
ros2 run triago_experiment_manager experiment_manager
```

or explicitly:

```bash
ros2 run triago_experiment_manager experiment_manager_local
```

This GUI contains the complete local workflow:

- participant metadata panel;
- session and recording configuration;
- Williams Latin-square schedule;
- trial controls and rosbag recording;
- local post-trial questionnaire;
- iterative and final ranking;
- participant report.

It does not require Google Forms or OAuth during operation.

## 2. Google Forms operator GUI

Run:

```bash
ros2 run triago_experiment_manager experiment_manager_google
```

This GUI is intentionally operator-facing and omits duplicated participant
interfaces:

- no local participant metadata panel;
- no local post-trial questionnaire panel;
- no local questionnaire fallback button.

Participant intake and post-trial ratings are collected through token-bound
Google Forms and imported into the same local YAML/CSV dataset. The GUI retains:

- a permanent **Current Google Form** section inside the main window;
- session and recording configuration;
- Williams Latin-square schedule;
- current-trial controls and rosbag recording;
- ROS preflight/status;
- iterative modality ranking;
- final ranking Google Form confirmation;
- participant report access.

The inline Google Form section occupies the space used by the participant panel
in the local GUI. It updates in place through the workflow:

1. participant-intake QR;
2. post-trial questionnaire QR for the current completed attempt;
3. final-ranking confirmation QR;
4. idle/completed state when no response is pending.

No separate Tk window is opened. The section displays:

- the current form title and instructions;
- the QR code;
- a read-only responder URL;
- **Open Form**, **Copy Link**, and **Check Now** actions;
- polling/import status;
- the exact ranking to copy for the final-ranking form;
- **Cancel and Edit Ranking** only during final ranking confirmation.

The intake QR is generated automatically when Google Forms intake is enabled and
no intake response has yet been imported.

The Google GUI intentionally cannot fall back to hidden local questionnaire
controls. If Google Forms cannot be used, restart the local GUI with:

```bash
ros2 run triago_experiment_manager experiment_manager
```

## Why the GUIs are separate

The split is deliberate rather than a runtime checkbox:

- the local GUI remains usable when internet or Google access is unavailable;
- the Google GUI avoids duplicated participant input surfaces;
- operators cannot accidentally enter some ratings locally and others through
  Google Forms in the same GUI;
- each executable has an unambiguous experimental protocol.

## Build and verify

```bash
colcon build --symlink-install --packages-select triago_experiment_manager
source install/setup.bash
ros2 pkg executables triago_experiment_manager
```

Expected executables:

```text
triago_experiment_manager experiment_manager
triago_experiment_manager experiment_manager_local
triago_experiment_manager experiment_manager_google
triago_experiment_manager google_forms_inspect
```

Package version for the inline QR panel:

```text
0.5.1
```
