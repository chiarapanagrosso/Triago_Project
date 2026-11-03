"""Experiment manager (`ros2 run triago_experiment_manager experiment_manager`).

Questionnaires are shown as QR codes and nothing is polled or imported: the
operator picks which form to show (intake, condition questionnaire, final
ranking) and the participant scans it. The form's Participant ID field is
pre-filled so the responses can be joined to the dataset offline.

The condition order shows one row per condition (the Williams Latin-square
row), not one per world. After each condition (both worlds) the participant
places it in the ranking and confirms; the next trial unlocks only then. The
final ranking form is therefore just a copy of the ranking built so far.

A self-contained HTML participant report (trials, outcomes, durations, notes,
ranking) is regenerated after every session event and opens from the QR panel.
Report generation never interrupts the experiment: failures are only printed.
"""

from __future__ import annotations

import json
from pathlib import Path
import threading
import tkinter as tk
from tkinter import font as tkfont, messagebox, ttk
from typing import Any

from ament_index_python.packages import get_package_share_directory
import yaml
import rclpy
from rclpy.executors import SingleThreadedExecutor

from triago_experiment_manager.experiment_manager import ExperimentEventNode
from triago_experiment_manager.experiment_manager_counterbalanced import (
    ExperimentApp as CounterbalancedExperimentApp,
)
from triago_experiment_manager.metadata_manager import MetadataManager, now_iso
from triago_experiment_manager.questionnaire_report import generate_participant_report
from triago_experiment_manager.report_viewer import open_participant_report
from triago_experiment_manager.qr_forms import (
    FORM_NAMES,
    QrFormError,
    build_form_url,
    condition_values,
    last_completed_trial,
    load_qr_forms,
    suggest_form,
)
from triago_experiment_manager.session_resume import (
    describe,
    list_sessions,
    load_session,
    unplaced_condition,
)
from triago_experiment_manager.qr_render import (
    INSTALL_HINT,
    QrUnavailableError,
    qr_backend_status,
    render_qr_photo,
)

FORM_BUTTON_TEXT = {
    'intake': 'Intake form',
    'condition': 'Condition questionnaire',
    'final_ranking': 'Final ranking form',
}
COLLECTED_IN_FORM = 'collected in the intake form'


class ExperimentApp(CounterbalancedExperimentApp):
    """Counterbalanced trial manager with an operator-driven QR panel."""

    def __init__(self, root: tk.Tk, node: ExperimentEventNode) -> None:
        share = Path(get_package_share_directory('triago_experiment_manager'))
        self.qr_forms = load_qr_forms(share / 'config' / 'qr_forms.yaml')
        self._shown_forms: set[tuple[str, str]] = set()
        self._qr_photo: tk.PhotoImage | None = None
        self._qr_url = tk.StringVar(master=root, value='')
        self._qr_info = tk.StringVar(master=root, value='No form is shown.')
        self._qr_suggestion = tk.StringVar(master=root, value='')
        self._qr_label: ttk.Label | None = None
        self._qr_buttons: dict[str, ttk.Button] = {}
        self._report_button: ttk.Button | None = None
        self._intake_participant_id: str | None = None
        self._ranking_pending: str | None = None
        self._order_frame: ttk.LabelFrame | None = None
        self._resumable: list[dict[str, Any]] = []
        self._resume_choice = tk.StringVar(master=root, value='')
        self._resume_box: ttk.Combobox | None = None
        super().__init__(root, node)
        self.root.title('TRIAGo Experiment Manager — questionnaire QR codes')
        print(f'[triago_experiment_manager] QR forms: {qr_backend_status()}', flush=True)

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        super()._build_ui()
        ranking_title = self.study_config['session_ranking']['title']
        outer = None
        frames: dict[str, ttk.LabelFrame] = {}
        for widget in self._walk_widgets(self.root):
            if isinstance(widget, ttk.LabelFrame):
                text = str(widget.cget('text'))
                if text == ranking_title:
                    outer = widget.master
                    frames['ranking'] = widget
                elif text.startswith('Post-trial ratings'):
                    widget.grid_remove()
                elif text == 'Participant':
                    frames['participant'] = widget
                elif text == 'Session and recording':
                    frames['session'] = widget
                elif text.startswith('Condition order'):
                    self._order_frame = widget
            elif isinstance(widget, ttk.Label) and str(widget.cget('text')).startswith('Best / most preferred'):
                widget.configure(
                    text='Best at the top. After each condition (both worlds) place it '
                         'with Move Up / Move Down and press Confirm placement.')
        if 'participant' in frames and 'session' in frames:
            self._merge_participant_into_session(frames['participant'], frames['session'])
        for name in ('handedness', 'robotics_experience', 'haptics_experience'):
            getattr(self, name).set(COLLECTED_IN_FORM)
        self.age.set('')
        self.participant_notes.set('')
        self.save_ranking_button.configure(
            text='Confirm placement', command=self._confirm_ranking_placement)
        # Row height follows the font: the default 20 px clips large/HiDPI fonts.
        line = tkfont.nametofont('TkDefaultFont').metrics('linespace')
        ttk.Style(self.root).configure('Order.Treeview', rowheight=line + 10)
        self.schedule_tree.configure(style='Order.Treeview', height=8)
        if self._order_frame is not None:
            self._order_frame.configure(text='Condition order')
        self.schedule_tree.configure(displaycolumns=('n', 'label', 'status'))
        self.schedule_tree.heading('label', text='Condition')
        self.schedule_tree.column('label', width=190)
        self.schedule_tree.column('status', width=110)
        if outer is not None:
            self._build_qr_panel(outer)

    def _merge_participant_into_session(
        self, participant_frame: ttk.LabelFrame, session_frame: ttk.LabelFrame,
    ) -> None:
        """One 'Session and recording' section; age/arm/experience/notes live in the intake form."""
        for child in session_frame.winfo_children():
            child.grid_configure(row=int(child.grid_info()['row']) + 2)
        ttk.Label(session_frame, text='Participant ID (automatic)').grid(
            row=0, column=0, sticky='w', padx=4, pady=3)
        ttk.Entry(session_frame, textvariable=self.participant_id, state='readonly', width=32).grid(
            row=0, column=1, sticky='ew', padx=4, pady=3)
        ttk.Button(session_frame, text='Refresh', command=self._refresh_matriculus_preview).grid(
            row=0, column=2, padx=4, pady=3)
        ttk.Label(session_frame, text='Resume participant').grid(
            row=1, column=0, sticky='w', padx=4, pady=3)
        self._resume_box = ttk.Combobox(
            session_frame, textvariable=self._resume_choice, state='readonly')
        self._resume_box.grid(row=1, column=1, sticky='ew', padx=4, pady=3)
        ttk.Button(session_frame, text='Resume session', command=self._resume_session).grid(
            row=1, column=2, padx=4, pady=3)
        participant_frame.grid_remove()
        session_frame.grid_configure(column=0, columnspan=2, sticky='nsew', padx=0)

    def _build_qr_panel(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text='Participant questionnaires (QR)', padding=8)
        frame.grid(row=3, column=0, columnspan=2, sticky='ew', pady=(8, 0))
        frame.columnconfigure(1, weight=1)

        self._qr_label = ttk.Label(frame, text='QR', anchor='center', width=44)
        self._qr_label.grid(row=0, column=0, rowspan=5, padx=(0, 12), sticky='n')

        ttk.Label(frame, textvariable=self._qr_suggestion,
                  font=('TkDefaultFont', 11, 'bold'), wraplength=620,
                  justify='left').grid(row=0, column=1, sticky='w')
        buttons = ttk.Frame(frame)
        buttons.grid(row=1, column=1, sticky='w', pady=6)
        for name in FORM_NAMES:
            button = ttk.Button(buttons, text=f'Show: {FORM_BUTTON_TEXT[name]}',
                                command=lambda n=name: self._show_form(n))
            button.pack(side=tk.LEFT, padx=(0, 6))
            self._qr_buttons[name] = button
        ttk.Label(frame, textvariable=self._qr_info, wraplength=620,
                  justify='left').grid(row=2, column=1, sticky='w')
        ttk.Entry(frame, textvariable=self._qr_url, state='readonly').grid(
            row=3, column=1, sticky='ew', pady=(6, 4))
        actions = ttk.Frame(frame)
        actions.grid(row=4, column=1, sticky='w')
        ttk.Button(actions, text='Copy Link', command=self._copy_qr_link).pack(side=tk.LEFT)
        self._report_button = ttk.Button(
            actions, text='Open Participant Report', command=self._open_report,
            state='disabled')
        self._report_button.pack(side=tk.LEFT, padx=(6, 0))

    # -------------------------------------------------------------- report
    def _participant_report_path(self) -> Path | None:
        if self.metadata is None or self.metadata.participant_dir is None:
            return None
        return Path(self.metadata.participant_dir) / 'participant_report.html'

    def _regenerate_report(self) -> None:
        """Rebuild participant_report.html; never raises into the experiment flow."""
        if self.metadata is None or self.metadata.participant_dir is None:
            return
        try:
            generate_participant_report(Path(self.metadata.participant_dir))
        except Exception as exc:
            print(f'[triago_experiment_manager] participant report failed: {exc}', flush=True)
            return
        if self._report_button is not None:
            self._report_button.configure(state='normal')

    def _open_report(self) -> None:
        path = self._participant_report_path()
        if path is None:
            return
        self._regenerate_report()
        if not path.exists():
            messagebox.showerror(
                'Report unavailable', 'The participant report could not be generated.')
            return
        try:
            mode = open_participant_report(self.root, path)
        except OSError as exc:
            messagebox.showerror('Report unavailable', str(exc))
            return
        where = 'in the browser' if mode == 'browser' else 'in the built-in viewer'
        self.status_text.set(f'Participant report opened {where}: {path}')

    # ------------------------------------------------------------- showing
    def _condition_context(self) -> dict[str, Any] | None:
        trial = last_completed_trial(self.schedule)
        return None if trial is None else condition_values(trial, self.schedule)

    def _show_form(self, name: str) -> None:
        spec = self.qr_forms[name]
        condition: dict[str, Any] | None = None
        block_id = ''
        if name == 'condition':
            condition = self._condition_context()
            if condition is None:
                messagebox.showinfo('No condition yet', 'Complete a trial before showing the condition questionnaire.')
                return
            block_id = str(condition['block_id'])
        ranking: list[str] | None = None
        if name == 'final_ranking':
            ranking = self._ranking_values()
            if self._ranking_pending or len(ranking) != len(self.conditions):
                messagebox.showinfo(
                    'Ranking incomplete',
                    'Every condition must be placed in the ranking (and confirmed) '
                    'before the final ranking form is shown.')
                return
        session_id = '' if self.session is None else str(self.session.get('session_id', ''))
        try:
            url = build_form_url(
                spec,
                participant_id=self.participant_id.get(),
                session_id=session_id,
                study_name=str(self.study_config['study']['name']),
                condition=condition,
                ranking=ranking,
            )
        except QrFormError as exc:
            messagebox.showerror('Cannot build the form link', str(exc))
            return

        if name == 'intake' and self.metadata is None:
            self._intake_participant_id = self.participant_id.get()
        self._qr_url.set(url)
        description = f"{spec.get('title', name)} — participant {self.participant_id.get()}"
        if condition is not None:
            description += f" — condition {condition['label']} ({condition['worlds'] or 'no world'})"
        if ranking:
            description += '\nRanking to copy (best first): ' + ' > '.join(
                f'{index}. {label}' for index, label in enumerate(ranking, start=1))
        self._qr_info.set(description)
        try:
            self._qr_photo = render_qr_photo(self.root, url, max_px=300)
            self._qr_label.configure(image=self._qr_photo, text='')
        except QrUnavailableError as exc:
            self._qr_photo = None
            self._qr_label.configure(image='', text='QR unavailable')
            self._qr_info.set(f'{description}\nQR code unavailable ({exc}). {INSTALL_HINT} '
                              'Meanwhile use Copy Link.')
        self._shown_forms.add((name, block_id))
        self._log_form_shown(name, url, condition)
        self._refresh_form_suggestion()

    def _copy_qr_link(self) -> None:
        url = self._qr_url.get()
        if url:
            self.root.clipboard_clear()
            self.root.clipboard_append(url)
            self.root.update()
            self.status_text.set('Form link copied to clipboard.')

    def _log_form_shown(self, name: str, url: str, condition: dict[str, Any] | None) -> None:
        """Append an audit line (session-level) and publish the event."""
        event = {
            'event': 'FORM_QR_SHOWN',
            'form': name,
            'participant_id': self.participant_id.get(),
            'url': url,
            'wall_time': now_iso(),
        }
        if condition is not None:
            event.update({'label': condition['label'], 'block_id': condition['block_id']})
        try:
            enriched = self.node.publish_event(event)
            if self.metadata is not None and self.metadata.session_dir is not None:
                MetadataManager.append_event(self.metadata.session_dir / 'form_events.jsonl', enriched)
        except Exception as exc:  # never block the experiment on logging
            print(f'[triago_experiment_manager] could not log form event: {exc}', flush=True)

    def _refresh_form_suggestion(self) -> None:
        name, reason = suggest_form(
            has_session=self.metadata is not None,
            recording=self.current_trial is not None,
            schedule=self.schedule,
            shown=self._shown_forms,
            ranking_pending=self._ranking_pending,
        )
        self._qr_suggestion.set(reason if name is None else f'Suggested: {FORM_BUTTON_TEXT[name]}. {reason}')
        for form_name, button in self._qr_buttons.items():
            button.configure(state='disabled' if self.current_trial is not None else 'normal')

    # ---------------------------------------------------------- overrides
    def _update_trial_preview(self) -> None:
        super()._update_trial_preview()
        if self._qr_buttons:
            self._refresh_form_suggestion()

    def _refresh_matriculus_preview(self) -> None:
        super()._refresh_matriculus_preview()
        self._refresh_resumable()

    def _refresh_resumable(self) -> None:
        """List the participants of this dataset whose latest session can be reopened."""
        if self._resume_box is None:
            return
        try:
            study_dir = MetadataManager(
                Path(self.output_root.get()), self.study_config['study']['name']).study_dir
            prefix = str(self.study_config['participant']['matriculus_prefix'])
            self._resumable = list_sessions(study_dir, prefix)
        except OSError:
            self._resumable = []
        self._resume_box.configure(values=[describe(e) for e in self._resumable])
        unfinished = [e for e in self._resumable if not e['complete']]
        self._resume_choice.set(describe(unfinished[-1]) if unfinished else '')

    def _resume_session(self) -> None:
        """Continue a previous participant exactly where the experiment stopped."""
        if self.metadata is not None:
            messagebox.showerror(
                'Session open', 'Close this application before resuming another participant.')
            return
        entry = next((e for e in self._resumable if describe(e) == self._resume_choice.get()), None)
        if entry is None:
            messagebox.showinfo('Resume participant', 'Select a participant to resume.')
            return
        try:
            state = load_session(entry['session_dir'])
        except OSError as exc:
            messagebox.showerror('Cannot resume', str(exc))
            return
        metadata = MetadataManager(
            Path(self.output_root.get()), self.study_config['study']['name'])
        metadata.participant_dir = entry['session_dir'].parent
        metadata.session_dir = entry['session_dir']
        self.metadata = metadata
        self.session = state['session']
        self.schedule = state['schedule']
        self.participant_id.set(entry['participant_id'])
        if self.session.get('environment'):
            self.environment.set(self.session['environment'])
        if self.session.get('recording_profile') in self.topics_config['profiles']:
            self.recording_profile.set(self.session['recording_profile'])
        self.current_index = 0
        self._shown_forms = set(state['shown_forms'])
        self.ranking_list.delete(0, tk.END)
        for label in state['ranking']:
            self.ranking_list.insert(tk.END, label)
        self._populate_schedule()
        for trial_dir in sorted(entry['session_dir'].glob('trial_*')):
            self._upsert_resumed_attempt(trial_dir)
        if self._order_frame is not None and self.schedule:
            self._order_frame.configure(
                text=f"Condition order ({self.schedule[0].get('assigned_sequence_id', '?')})")
        pending_label = unplaced_condition(self.schedule, state['ranking'])
        MetadataManager.append_event(entry['session_dir'] / 'session_resume.jsonl', {
            'wall_time': now_iso(),
            'completed_trials': entry['done'],
            'interrupted_attempts': state['interrupted_attempts'],
        })
        MetadataManager.write_yaml(
            entry['session_dir'] / 'trial_schedule.yaml', {'trials': self.schedule})
        if pending_label is not None:
            self._begin_ranking_placement(pending_label)
        else:
            self._ranking_pending = None
            self._set_ranking_controls(False)
            has_pending = self._current_pending_trial() is not None
            self.start_button.configure(state='normal' if has_pending else 'disabled')
        note = (f" {len(state['interrupted_attempts'])} interrupted recording(s) were kept as "
                "aborted attempts." if state['interrupted_attempts'] else '')
        self.status_text.set(
            f"Resumed {entry['participant_id']}: {entry['done']}/{entry['total']} trials "
            f"completed.{note} Restart the simulation and teleop for the next trial.")
        self._update_trial_preview()
        self._regenerate_report()

    def _upsert_resumed_attempt(self, trial_dir: Path) -> None:
        """Make sure an attempt interrupted by a crash has its trials.csv row."""
        path = trial_dir / 'trial.yaml'
        if not path.exists():
            return
        data = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
        if data.get('outcome') == 'interrupted':
            self._upsert_trial_csv(data)

    def _populate_ranking(self) -> None:
        """The ranking starts empty and grows by one condition after each block."""
        self.ranking_list.delete(0, tk.END)

    @staticmethod
    def _block_key(trial: dict[str, Any]) -> str:
        return str(trial.get('condition_block_id') or trial['trial_id'])

    def _block_row(self, key: str) -> tuple[Any, ...]:
        order: list[str] = []
        for trial in self.schedule:
            if self._block_key(trial) not in order:
                order.append(self._block_key(trial))
        members = [t for t in self.schedule if self._block_key(t) == key]
        done = sum(t['status'] == 'complete' for t in members)
        if any(t['status'] == 'recording' for t in members):
            status = 'recording'
        elif done == len(members):
            status = 'done'
        else:
            status = f'{done}/{len(members)}' if done else 'pending'
        return (order.index(key) + 1, members[0]['label'], '', status)

    def _populate_schedule(self) -> None:
        for item in self.schedule_tree.get_children():
            self.schedule_tree.delete(item)
        for trial in self.schedule:
            key = self._block_key(trial)
            if not self.schedule_tree.exists(key):
                self.schedule_tree.insert('', 'end', iid=key, values=self._block_row(key))

    def _refresh_schedule_row(self, trial: dict[str, Any]) -> None:
        key = self._block_key(trial)
        if self.schedule_tree.exists(key):
            self.schedule_tree.item(key, values=self._block_row(key))
            self.schedule_tree.see(key)

    def _set_ranking_controls(self, enabled: bool) -> None:
        """Move buttons whenever no trial records; Confirm only for a pending placement."""
        editable = (
            self.metadata is not None
            and self.current_trial is None
            and self.ranking_list.size() > 0
        )
        for button in self._ranking_buttons:
            button.configure(state='normal' if editable else 'disabled')
        self.save_ranking_button.configure(
            state='normal' if editable and self._ranking_pending else 'disabled')

    def _create_session(self) -> None:
        had_session = self.metadata is not None
        super()._create_session()
        if had_session or self.metadata is None:
            return
        self._ranking_pending = None
        self._populate_ranking()
        self._refresh_resumable()
        if self._order_frame is not None and self.schedule:
            self._order_frame.configure(
                text=f"Condition order ({self.schedule[0].get('assigned_sequence_id', '?')})")
        shown = self._intake_participant_id
        if shown and shown != self.participant_id.get():
            messagebox.showwarning(
                'Participant ID changed',
                f'The intake QR was shown for {shown}, but the session was created '
                f'as {self.participant_id.get()}. Re-show the intake form or fix the '
                'Participant ID in its response.')
        self.status_text.set(
            self.status_text.get() + ' Questionnaires are shown with the QR panel below.')
        self._regenerate_report()

    def _start_trial(self) -> None:
        if self._ranking_pending:
            messagebox.showinfo(
                'Ranking required',
                f'Place {self._ranking_pending} in the ranking and press Confirm placement first.')
            return
        super()._start_trial()

    def _finish_trial(self, outcome: str) -> None:
        super()._finish_trial(outcome)
        self._regenerate_report()
        if outcome not in ('success', 'failure'):
            return
        trial = self.last_completed_trial
        if trial is not None and trial.get('is_last_in_condition_block', True):
            self._begin_ranking_placement(str(trial['label']))
        else:
            self.status_text.set(
                f'Trial saved with outcome: {outcome}. Continue with the next world '
                'of the same condition.')

    def _begin_ranking_placement(self, label: str) -> None:
        """Add the finished condition at the bottom; the next trial waits for its placement."""
        if label not in self._ranking_values():
            self.ranking_list.insert(tk.END, label)
        self.ranking_list.selection_clear(0, tk.END)
        self.ranking_list.selection_set(tk.END)
        self.ranking_list.activate(tk.END)
        self._ranking_pending = label
        self.ranking_saved = False
        self.start_button.configure(state='disabled')
        self._set_ranking_controls(False)
        self.status_text.set(
            f'{label} is complete in both worlds. Ask the participant to place it in the '
            'ranking (Move Up / Move Down) and press Confirm placement; the next trial '
            'unlocks afterwards. The condition questionnaire QR can be shown meanwhile.')
        self._refresh_form_suggestion()

    def _confirm_ranking_placement(self) -> None:
        label = self._ranking_pending
        if label is None or self.metadata is None:
            return
        ranking = self._ranking_values()
        self._ranking_pending = None
        self._save_ranking(False)
        if self.metadata.session_dir is not None:
            MetadataManager.append_event(self.metadata.session_dir / 'ranking_history.jsonl', {
                'wall_time': now_iso(),
                'placed': label,
                'position': ranking.index(label) + 1,
                'ranking': ranking,
            })
        remaining = self._current_pending_trial() is not None
        if remaining:
            self.start_button.configure(state='normal')
            self.status_text.set(
                f'{label} placed at position {ranking.index(label) + 1}. The next condition is ready.')
        else:
            self.status_text.set(
                'All conditions are placed. Show the last condition questionnaire (if not yet) '
                'and the final ranking form: it is a copy of this ranking.')
        self._set_ranking_controls(False)
        self._refresh_form_suggestion()
        self._regenerate_report()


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
