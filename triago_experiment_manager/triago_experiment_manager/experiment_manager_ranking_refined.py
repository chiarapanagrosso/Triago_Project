"""Final experiment workflow for TRIAGo shared-autonomy user studies.

The randomized schedule keeps one stable schedule trial ID per condition position,
while every recorded attempt gets its own attempt ID. Aborted attempts are kept
for analysis, but do not consume the scheduled condition.
"""

from __future__ import annotations

import csv
from pathlib import Path
import threading
import time
import tkinter as tk
from tkinter import messagebox
from typing import Any

import rclpy
from rclpy.executors import SingleThreadedExecutor

from triago_experiment_manager.experiment_manager import ExperimentEventNode
from triago_experiment_manager.experiment_manager_refactored import (
    ExperimentApp as RefactoredExperimentApp,
)
from triago_experiment_manager.metadata_manager import now_iso
from triago_experiment_manager.system_snapshot import capture_snapshot


TRIAL_CSV_FIELDS = [
    'participant_id', 'session_id', 'schedule_trial_id', 'trial_id',
    'attempt_number', 'trial_number', 'repetition_block', 'condition',
    'renderer', 'label', 'started_at', 'ended_at', 'duration_s', 'status',
    'outcome', 'guidance_helpfulness_1_100', 'predictability_1_100',
    'comfort_1_100', 'physical_effort_1_100', 'notes',
]


class ExperimentApp(RefactoredExperimentApp):
    """Experiment workflow with preserved aborted attempts and provisional ranking."""

    def _has_completed_trial(self) -> bool:
        return any(trial.get('status') == 'complete' for trial in self.schedule)

    def _set_ranking_controls(self, enabled: bool) -> None:
        """Allow provisional ranking edits between trials; save only at the end."""
        session_complete = (
            self.metadata is not None
            and self.current_trial is None
            and self._current_pending_trial() is None
        )
        provisional_editing = (
            self.metadata is not None
            and self.current_trial is None
            and self._has_completed_trial()
            and not session_complete
        )

        for button in self._ranking_buttons:
            text = str(button.cget('text'))
            if text == 'Save Session Ranking':
                button.configure(
                    state='normal' if session_complete and enabled else 'disabled'
                )
            else:
                allow_edit = (session_complete and enabled) or provisional_editing
                button.configure(state='normal' if allow_edit else 'disabled')

    def _move_ranking(self, delta: int) -> None:
        """Allow ranking edits after any completed trial, but never during recording."""
        if self.current_trial is not None or not self._has_completed_trial():
            return
        selection = self.ranking_list.curselection()
        if not selection:
            return
        index = selection[0]
        new_index = index + delta
        if new_index < 0 or new_index >= self.ranking_list.size():
            return
        value = self.ranking_list.get(index)
        self.ranking_list.delete(index)
        self.ranking_list.insert(new_index, value)
        self.ranking_list.selection_set(new_index)
        self.ranking_saved = False
        self.status_text.set(
            'Provisional modality ranking updated. Continue adjusting it between '
            'trials; final Save unlocks after the last scheduled trial.'
        )

    @staticmethod
    def _row_from_trial(trial: dict[str, Any]) -> dict[str, Any]:
        subjective = trial.get('subjective', {})
        row = {field: trial.get(field) for field in TRIAL_CSV_FIELDS}
        row.update({
            'guidance_helpfulness_1_100': subjective.get(
                'guidance_helpfulness_1_100'
            ),
            'predictability_1_100': subjective.get('predictability_1_100'),
            'comfort_1_100': subjective.get('comfort_1_100'),
            'physical_effort_1_100': subjective.get('physical_effort_1_100'),
        })
        return row

    def _upsert_trial_csv(self, trial: dict[str, Any]) -> None:
        """Write one row per unique recorded attempt, including aborted attempts."""
        if self.metadata is None or self.metadata.session_dir is None:
            return
        path = self.metadata.session_dir / 'trials.csv'
        replacement = self._row_from_trial(trial)
        rows: list[dict[str, Any]] = []
        replaced = False
        if path.exists():
            with path.open('r', newline='', encoding='utf-8') as stream:
                for row in csv.DictReader(stream):
                    if row.get('trial_id') == str(trial.get('trial_id')):
                        rows.append(replacement)
                        replaced = True
                    else:
                        rows.append({field: row.get(field) for field in TRIAL_CSV_FIELDS})
        if not replaced:
            rows.append(replacement)
        temporary = path.with_suffix('.csv.tmp')
        with temporary.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=TRIAL_CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)

    def _start_trial(self) -> None:
        """Start one uniquely identified recording attempt for the pending schedule slot."""
        if self.metadata is None or self.session is None or self.bag_manager.running:
            return
        schedule_trial = self._current_pending_trial()
        if schedule_trial is None:
            messagebox.showinfo('Session complete', 'No pending trials remain.')
            return

        missing = self._missing_topics_for(schedule_trial)
        missing_all = missing['core'] + missing['F'] + missing['B']
        if missing_all:
            warning = (
                'The following expected topics are not currently visible:\n\n'
                + '\n'.join(missing_all)
                + '\n\nSome guidance topics appear only after the active arm and '
                'ProDMP generalization are ready. Continue only if this is expected.'
            )
            if not messagebox.askyesno('Preflight warning', warning):
                return

        attempt_number = int(schedule_trial.get('attempt_count', 0)) + 1
        schedule_trial['attempt_count'] = attempt_number
        schedule_trial_id = str(schedule_trial['trial_id'])
        attempt_id = f'{schedule_trial_id}_attempt_{attempt_number:02d}'

        trial_data = dict(schedule_trial)
        trial_data.update({
            'trial_id': attempt_id,
            'schedule_trial_id': schedule_trial_id,
            'attempt_number': attempt_number,
            'participant_id': self.session['participant_id'],
            'session_id': self.session['session_id'],
            'environment': self.environment.get(),
            'world': self.world.get().strip(),
            'task': self.task.get().strip(),
            'recording_profile': self.recording_profile.get(),
            'status': 'starting',
            'started_at': now_iso(),
            'expected_launch_command': self.launch_command.get(),
            'preflight_missing_topics': missing,
            'subjective': {},
        })

        try:
            trial_dir = self.metadata.create_trial_dir(trial_data)
            topics = self._profile_topics()
            (trial_dir / 'recorded_topics.txt').write_text(
                '\n'.join(topics) + '\n', encoding='utf-8'
            )
            self.metadata.write_yaml(trial_dir / 'trial.yaml', trial_data)
            self.status_text.set('Capturing system and parameter snapshot...')
            self.root.update_idletasks()
            capture_snapshot(
                trial_dir=trial_dir,
                repository_path=(
                    None
                    if not self.repository_path.get().strip()
                    else Path(self.repository_path.get())
                ),
                parameter_nodes=list(self.study_config['snapshot']['parameter_nodes']),
                package_names=list(self.study_config['snapshot']['package_names']),
            )
            bag_command = self.bag_manager.start(
                output_path=trial_dir / 'bag',
                topics=topics,
                log_path=trial_dir / 'recorder.log',
                storage_id=str(self.study_config['rosbag'].get('storage_id', '')),
                compression_mode=str(
                    self.study_config['rosbag'].get('compression_mode', '')
                ),
                compression_format=str(
                    self.study_config['rosbag'].get('compression_format', '')
                ),
            )
        except Exception as exc:
            messagebox.showerror('Failed to start trial', str(exc))
            self.status_text.set(f'Failed to start trial: {exc}')
            return

        trial_data['bag_command'] = bag_command
        trial_data['bag_pid'] = self.bag_manager.pid
        trial_data['status'] = 'recording'
        self.current_trial = trial_data
        self.current_trial_dir = trial_dir
        self.events_path = trial_dir / 'events.jsonl'
        self.started_monotonic = time.monotonic()
        self.metadata.write_yaml(trial_dir / 'trial.yaml', trial_data)
        self._emit_event('TRIAL_START')

        schedule_trial['status'] = 'recording'
        self._refresh_schedule_row(schedule_trial)
        self.start_button.configure(state='disabled')
        for button in (self.success_button, self.failure_button, self.abort_button):
            button.configure(state='normal')
        self._set_post_trial_controls(False)
        self._set_ranking_controls(False)
        self.status_text.set(
            f'Recording {attempt_id} to {trial_dir / "bag"}. '
            f'Schedule condition {schedule_trial_id} is on attempt {attempt_number}.'
        )
        self._update_trial_preview()

    def _finish_trial(self, outcome: str) -> None:
        if outcome == 'aborted':
            self._abort_trial_preserving_data()
            return

        super()._finish_trial(outcome)
        if outcome in ('success', 'failure') and self.last_completed_trial is not None:
            if self._current_pending_trial() is not None:
                self._set_ranking_controls(False)
                self.status_text.set(
                    f'Trial saved with outcome: {outcome}. Add post-trial ratings '
                    'and notes now. You may also update the provisional modality '
                    'ranking with Move Up/Move Down. Final Save remains locked '
                    'until the last scheduled trial.'
                )
            else:
                self._set_ranking_controls(True)

    def _abort_trial_preserving_data(self) -> None:
        """Save an aborted recording attempt and leave the schedule slot pending."""
        if (
            self.current_trial is None
            or self.current_trial_dir is None
            or self.metadata is None
        ):
            return
        if not messagebox.askyesno(
            'Abort and preserve attempt',
            'Abort this attempt? The rosbag and trial files will be kept with '
            'status=aborted, and the same randomized condition will remain pending '
            'for another attempt.',
        ):
            return

        self._emit_event('TRIAL_ABORT', {'outcome': 'aborted'})
        self._emit_event('TRIAL_END', {'outcome': 'aborted'})
        time.sleep(0.25)
        bag_code = self.bag_manager.stop()
        duration = (
            0.0
            if self.started_monotonic is None
            else time.monotonic() - self.started_monotonic
        )

        self.current_trial.update({
            'ended_at': now_iso(),
            'duration_s': round(duration, 3),
            'status': 'aborted',
            'outcome': 'aborted',
            'rosbag_returncode': bag_code,
            'subjective': {},
            'post_trial_notes': [],
            'notes': '',
        })
        self.metadata.write_yaml(
            self.current_trial_dir / 'trial.yaml', self.current_trial
        )
        self._upsert_trial_csv(self.current_trial)

        schedule_trial = self.schedule[self.current_index]
        schedule_trial['status'] = 'pending'
        schedule_trial['last_attempt_outcome'] = 'aborted'
        schedule_trial['last_attempt_id'] = self.current_trial['trial_id']
        self._refresh_schedule_row(schedule_trial)
        if self.metadata.session_dir is not None:
            self.metadata.write_yaml(
                self.metadata.session_dir / 'trial_schedule.yaml',
                {'trials': self.schedule},
            )

        aborted_attempt_id = self.current_trial['trial_id']
        self.current_trial = None
        self.current_trial_dir = None
        self.events_path = None
        self.started_monotonic = None
        self.elapsed_text.set('00:00.0')
        for button in (self.success_button, self.failure_button, self.abort_button):
            button.configure(state='disabled')
        self._set_post_trial_controls(False)
        self.start_button.configure(state='normal')
        self._set_ranking_controls(False)
        self.status_text.set(
            f'{aborted_attempt_id} was saved with status=aborted. Its bag and '
            'metadata were preserved. The same randomized condition remains '
            'pending and is ready for the next attempt.'
        )
        self._update_trial_preview()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ExperimentEventNode()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()
    root = tk.Tk()
    ExperimentApp(root, node)
    try:
        root.mainloop()
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()
        spin_thread.join(timeout=2.0)


if __name__ == '__main__':
    main()
