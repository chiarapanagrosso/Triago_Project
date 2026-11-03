"""Post-trial workflow refactor for the TRIAGo experiment manager GUI."""

from __future__ import annotations

import csv
import shutil
import threading
import time
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk
from typing import Any, Iterator

import rclpy
from rclpy.executors import SingleThreadedExecutor

from triago_experiment_manager.experiment_manager import (
    ExperimentApp as BaseExperimentApp,
    ExperimentEventNode,
)
from triago_experiment_manager.metadata_manager import MetadataManager, now_iso


TRIAL_CSV_FIELDS = [
    'participant_id', 'session_id', 'trial_id', 'trial_number',
    'repetition_block', 'condition', 'renderer', 'label', 'started_at',
    'ended_at', 'duration_s', 'status', 'outcome',
    'guidance_helpfulness_1_100', 'predictability_1_100',
    'comfort_1_100', 'physical_effort_1_100', 'notes',
]


class ExperimentApp(BaseExperimentApp):
    """Experiment manager with a strict recording/post-trial state machine."""

    def __init__(self, root: tk.Tk, node: ExperimentEventNode) -> None:
        self.last_completed_trial: dict[str, Any] | None = None
        self.last_completed_trial_dir = None
        self.last_completed_events_path = None
        self._rating_scales: list[tk.Scale] = []
        self._ranking_buttons: list[ttk.Button] = []
        super().__init__(root, node)
        self._discover_post_trial_widgets()
        self.note_button.configure(text='Add Post-Trial Note')
        self._hide_legacy_trial_notes_entry()
        for variable in self.rating_vars.values():
            variable.trace_add('write', self._on_rating_var_changed)
        self._set_post_trial_controls(False)
        self._set_ranking_controls(False)

    def _walk_widgets(self, widget: tk.Misc) -> Iterator[tk.Misc]:
        for child in widget.winfo_children():
            yield child
            yield from self._walk_widgets(child)

    def _discover_post_trial_widgets(self) -> None:
        self._rating_scales = [
            widget for widget in self._walk_widgets(self.root)
            if isinstance(widget, tk.Scale)
        ]
        ranking_labels = {'Move Up', 'Move Down', 'Save Session Ranking'}
        self._ranking_buttons = [
            widget for widget in self._walk_widgets(self.root)
            if isinstance(widget, ttk.Button)
            and str(widget.cget('text')) in ranking_labels
        ]

    def _hide_legacy_trial_notes_entry(self) -> None:
        variable_name = str(self.trial_notes)
        for widget in self._walk_widgets(self.root):
            if isinstance(widget, ttk.Entry):
                if str(widget.cget('textvariable')) == variable_name:
                    widget.grid_remove()
            elif isinstance(widget, ttk.Label):
                if str(widget.cget('text')) == 'Trial notes':
                    widget.grid_remove()

    def _set_post_trial_controls(self, enabled: bool) -> None:
        state = tk.NORMAL if enabled else tk.DISABLED
        for scale in self._rating_scales:
            scale.configure(state=state)
        self.note_button.configure(state='normal' if enabled else 'disabled')

    def _set_ranking_controls(self, enabled: bool) -> None:
        state = 'normal' if enabled else 'disabled'
        for button in self._ranking_buttons:
            button.configure(state=state)

    def _create_session(self) -> None:
        super()._create_session()
        if self.metadata is not None:
            self._set_ranking_controls(False)
            self._set_post_trial_controls(False)
            self.status_text.set(
                self.status_text.get()
                + ' Ranking stays locked until all randomized trials are complete.'
            )

    def _start_trial(self) -> None:
        super()._start_trial()
        if self.current_trial is not None and self.bag_manager.running:
            # A newly started trial freezes the previous trial's post-trial data.
            self.last_completed_trial = None
            self.last_completed_trial_dir = None
            self.last_completed_events_path = None
            self._set_post_trial_controls(False)
            self._set_ranking_controls(False)
            self.note_button.configure(state='disabled')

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
                        rows.append(row)
        if not replaced:
            rows.append(replacement)
        temporary = path.with_suffix('.csv.tmp')
        with temporary.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=TRIAL_CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)

    def _finish_trial(self, outcome: str) -> None:
        if outcome == 'aborted':
            self._abort_trial()
            return
        if outcome not in ('success', 'failure'):
            raise ValueError("outcome must be 'success', 'failure', or 'aborted'")
        if (
            self.current_trial is None
            or self.metadata is None
            or self.current_trial_dir is None
        ):
            return

        event_name = 'TASK_SUCCESS' if outcome == 'success' else 'TASK_FAILURE'
        self._emit_event(event_name, {'outcome': outcome})
        self._emit_event('TRIAL_END', {'outcome': outcome})
        time.sleep(0.25)
        self._wait_snapshot()
        bag_code = self.bag_manager.stop()
        duration = (
            0.0 if self.started_monotonic is None
            else time.monotonic() - self.started_monotonic
        )
        subjective = {
            f'{key}_1_100': int(variable.get())
            for key, variable in self.rating_vars.items()
        }
        self.current_trial.update({
            'ended_at': now_iso(),
            'duration_s': round(duration, 3),
            'status': 'complete',
            'outcome': outcome,
            'rosbag_returncode': bag_code,
            'subjective': subjective,
            'post_trial_notes': self.current_trial.get('post_trial_notes', []),
            'notes': self.current_trial.get('notes', ''),
        })
        self.metadata.write_yaml(
            self.current_trial_dir / 'trial.yaml', self.current_trial
        )
        self._upsert_trial_csv(self.current_trial)

        schedule_trial = self.schedule[self.current_index]
        schedule_trial['status'] = 'complete'
        schedule_trial['outcome'] = outcome
        self._refresh_schedule_row(schedule_trial)
        if self.metadata.session_dir is not None:
            self.metadata.write_yaml(
                self.metadata.session_dir / 'trial_schedule.yaml',
                {'trials': self.schedule},
            )

        self.last_completed_trial = self.current_trial
        self.last_completed_trial_dir = self.current_trial_dir
        self.last_completed_events_path = self.events_path

        self.current_index += 1
        self.current_trial = None
        self.current_trial_dir = None
        self.events_path = None
        self.started_monotonic = None
        self.elapsed_text.set('00:00.0')
        for button in (self.success_button, self.failure_button, self.abort_button):
            button.configure(state='disabled')
        self._set_post_trial_controls(True)

        if self._current_pending_trial() is not None:
            self.start_button.configure(state='normal')
            self._set_ranking_controls(False)
            self.status_text.set(
                f'Trial saved with outcome: {outcome}. Add post-trial ratings '
                'and notes now. Slider positions are preserved; starting the '
                'next trial freezes this feedback.'
            )
        else:
            self.start_button.configure(state='disabled')
            self._set_ranking_controls(True)
            self.status_text.set(
                'All trials are complete. Add final post-trial ratings/notes, '
                'then build and save the best-to-worst modality ranking.'
            )
        self._update_trial_preview()

    def _abort_trial(self) -> None:
        if self.current_trial is None or self.current_trial_dir is None:
            return
        if not messagebox.askyesno(
            'Discard trial data',
            'Abort this trial? The rosbag and every file for this attempt will '
            'be deleted. The same randomized condition will remain pending so '
            'it can be retried.',
        ):
            return

        self._wait_snapshot()
        self.bag_manager.stop()
        trial_dir = self.current_trial_dir
        schedule_trial = self.schedule[self.current_index]
        schedule_trial['status'] = 'pending'
        schedule_trial.pop('outcome', None)
        self._refresh_schedule_row(schedule_trial)

        self.current_trial = None
        self.current_trial_dir = None
        self.events_path = None
        self.started_monotonic = None
        self.elapsed_text.set('00:00.0')
        for button in (self.success_button, self.failure_button, self.abort_button):
            button.configure(state='disabled')
        self.note_button.configure(state='disabled')
        self.start_button.configure(state='normal')

        try:
            shutil.rmtree(trial_dir)
        except OSError as exc:
            messagebox.showerror(
                'Abort cleanup failed',
                f'The recording stopped, but the attempt directory could not '
                f'be fully deleted:\n{exc}',
            )
            self.status_text.set(
                f'Abort cleanup incomplete. Delete {trial_dir} manually.'
            )
            return

        if self.metadata is not None and self.metadata.session_dir is not None:
            self.metadata.write_yaml(
                self.metadata.session_dir / 'trial_schedule.yaml',
                {'trials': self.schedule},
            )
        self.status_text.set(
            'Trial aborted and discarded. No trial directory or trials.csv row '
            'was kept. The same condition is ready to retry.'
        )
        self._update_trial_preview()

    def _on_rating_var_changed(self, *_args) -> None:
        if (
            self.last_completed_trial is None
            or self.last_completed_trial_dir is None
            or self.metadata is None
        ):
            return
        self.last_completed_trial['subjective'] = {
            f'{key}_1_100': int(variable.get())
            for key, variable in self.rating_vars.items()
        }
        self.metadata.write_yaml(
            self.last_completed_trial_dir / 'trial.yaml',
            self.last_completed_trial,
        )
        self._upsert_trial_csv(self.last_completed_trial)
        self.status_text.set(
            f"Post-trial ratings updated for "
            f"{self.last_completed_trial['trial_id']}."
        )

    def _add_note(self) -> None:
        if (
            self.last_completed_trial is None
            or self.last_completed_trial_dir is None
            or self.metadata is None
        ):
            return
        note = simpledialog.askstring(
            'Post-trial note',
            'Add a note/event for the completed trial:',
        )
        if not note or not note.strip():
            return
        text = note.strip()
        notes = self.last_completed_trial.setdefault('post_trial_notes', [])
        notes.append({'wall_time': now_iso(), 'text': text})
        self.last_completed_trial['notes'] = ' | '.join(
            item['text'] for item in notes
        )
        self.metadata.write_yaml(
            self.last_completed_trial_dir / 'trial.yaml',
            self.last_completed_trial,
        )
        self._upsert_trial_csv(self.last_completed_trial)

        event = self.node.publish_event({
            'event': 'POST_TRIAL_NOTE',
            'participant_id': self.last_completed_trial.get('participant_id'),
            'session_id': self.last_completed_trial.get('session_id'),
            'trial_id': self.last_completed_trial.get('trial_id'),
            'condition': self.last_completed_trial.get('condition'),
            'renderer': self.last_completed_trial.get('renderer'),
            'label': self.last_completed_trial.get('label'),
            'text': text,
        })
        if self.last_completed_events_path is not None:
            MetadataManager.append_event(self.last_completed_events_path, event)
        self.status_text.set(
            f"Post-trial note saved for {self.last_completed_trial['trial_id']}."
        )

    def _move_ranking(self, delta: int) -> None:
        if self.current_trial is not None or self._current_pending_trial() is not None:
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

    def _on_close(self) -> None:
        if self.bag_manager.running:
            if not messagebox.askyesno(
                'Recording active',
                'A trial is recording. Abort it, discard this attempt, and close?',
            ):
                return
            self._wait_snapshot()
            self.bag_manager.stop()
            if self.current_trial_dir is not None:
                shutil.rmtree(self.current_trial_dir, ignore_errors=True)
            if self.current_index < len(self.schedule):
                self.schedule[self.current_index]['status'] = 'pending'
        if (
            self.metadata is not None
            and self._current_pending_trial() is None
            and not self.ranking_saved
        ):
            if messagebox.askyesno(
                'Save ranking',
                'All trials are complete. Save the current session modality '
                'ranking before closing?',
            ):
                self._save_ranking(False)
        self.root.destroy()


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
