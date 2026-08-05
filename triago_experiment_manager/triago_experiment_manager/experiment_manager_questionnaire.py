"""Mandatory reduced NASA-TLX and HRI questionnaire workflow.

The participant completes the questionnaire directly in the experiment GUI
after every successful or failed trial. The next trial and the final modality
ranking remain locked until the questionnaire is explicitly saved.
"""

from __future__ import annotations

import csv
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any

from triago_experiment_manager.experiment_manager_counterbalanced import (
    ExperimentApp as CounterbalancedExperimentApp,
)
from triago_experiment_manager.metadata_manager import MetadataManager, now_iso


QUESTIONNAIRE_VERSION = 'reduced_nasa_tlx_control_trust_comfort_v1'

QUESTIONNAIRE_TRIAL_CSV_FIELDS = [
    'participant_id', 'session_id',
    'counterbalancing_design_id', 'counterbalancing_design_hash',
    'assigned_sequence_id', 'block_sequence_id', 'sequence_position',
    'assignment_index', 'cohort_cycle', 'slot_in_cycle',
    'schedule_trial_id', 'trial_id', 'attempt_number', 'trial_number',
    'repetition_block', 'condition', 'renderer', 'label', 'started_at',
    'ended_at', 'duration_s', 'status', 'outcome',
    'questionnaire_version', 'questionnaire_status',
    'questionnaire_completed_at',
    'mental_demand_1_7', 'physical_demand_1_7', 'performance_1_7',
    'control_1_7', 'trust_1_7', 'smoothness_comfort_1_7', 'safety_1_7',
    'notes',
]


class ExperimentApp(CounterbalancedExperimentApp):
    """Add a mandatory seven-item post-trial questionnaire to the GUI."""

    def __init__(self, root: tk.Tk, node) -> None:
        self.questionnaire_confirmed = False
        self._suspend_questionnaire_callbacks = False
        self._trust_na_allowed = False
        self._trust_na_var: tk.BooleanVar | None = None
        self._trust_scale: tk.Scale | None = None
        self._questionnaire_save_button: ttk.Button | None = None
        self.questionnaire_status_text = tk.StringVar(
            master=root,
            value='Complete and save the questionnaire after every finished trial.',
        )
        super().__init__(root, node)

    def _build_ui(self) -> None:
        super()._build_ui()
        self.root.geometry('1580x1040')

        ratings = next(
            (
                widget for widget in self._walk_widgets(self.root)
                if isinstance(widget, ttk.LabelFrame)
                and str(widget.cget('text')).startswith('Post-trial ratings')
            ),
            None,
        )
        if ratings is None:
            return

        ratings.configure(
            text='Post-trial questionnaire (1-7; save before the next trial)'
        )
        ratings.columnconfigure(0, weight=2)
        ratings.columnconfigure(1, weight=1)

        rating_cfg = self.study_config['post_trial_ratings']
        categories = list(rating_cfg['categories'])
        for widget in ratings.winfo_children():
            if isinstance(widget, ttk.Label):
                widget.configure(wraplength=470, justify='left')

        for row, item in enumerate(categories):
            ttk.Label(
                ratings,
                text=f"1 = {item['low_anchor']}   |   7 = {item['high_anchor']}",
                justify='left',
            ).grid(row=row, column=2, sticky='w', padx=(8, 4))

        trust_row = next(
            index for index, item in enumerate(categories)
            if item['key'] == 'trust'
        )
        self._trust_na_var = tk.BooleanVar(master=self.root, value=False)
        ttk.Checkbutton(
            ratings,
            text='N/A - no assistance active',
            variable=self._trust_na_var,
            state='disabled',
        ).grid(row=trust_row, column=3, sticky='w', padx=4)

        trust_variable_name = str(self.rating_vars['trust'])
        self._trust_scale = next(
            (
                widget for widget in ratings.winfo_children()
                if isinstance(widget, tk.Scale)
                and str(widget.cget('variable')) == trust_variable_name
            ),
            None,
        )

        action_row = len(categories) + 1
        self._questionnaire_save_button = ttk.Button(
            ratings,
            text='Save Post-Trial Questionnaire',
            command=self._save_post_trial_questionnaire,
            state='disabled',
        )
        self._questionnaire_save_button.grid(
            row=action_row,
            column=0,
            columnspan=4,
            sticky='ew',
            padx=4,
            pady=(10, 4),
        )
        ttk.Label(
            ratings,
            textvariable=self.questionnaire_status_text,
            wraplength=1050,
            justify='left',
        ).grid(
            row=action_row + 1,
            column=0,
            columnspan=4,
            sticky='w',
            padx=4,
            pady=(2, 4),
        )

    def _questionnaire_categories(self) -> list[dict[str, Any]]:
        return list(self.study_config['post_trial_ratings']['categories'])

    def _questionnaire_payload(self) -> dict[str, int | None]:
        payload: dict[str, int | None] = {}
        for item in self._questionnaire_categories():
            field = str(item.get('field') or f"{item['key']}_1_7")
            if (
                item.get('not_applicable_when_no_assistance', False)
                and self._trust_na_allowed
            ):
                payload[field] = None
            else:
                payload[field] = int(self.rating_vars[item['key']].get())
        return payload

    @staticmethod
    def _trial_has_assistance(trial: dict[str, Any]) -> bool:
        if bool(trial.get('guidance_enabled')):
            return True
        return str(trial.get('guidance_mode') or '') in {
            'blending_only',
            'haptic_and_blending',
        }

    def _set_post_trial_controls(self, enabled: bool) -> None:
        super()._set_post_trial_controls(enabled)
        if self._trust_scale is not None:
            trust_enabled = enabled and not self._trust_na_allowed
            self._trust_scale.configure(
                state=tk.NORMAL if trust_enabled else tk.DISABLED
            )
        if self._questionnaire_save_button is not None:
            self._questionnaire_save_button.configure(
                state='normal'
                if enabled and not self.questionnaire_confirmed
                else 'disabled'
            )

    def _force_ranking_controls_disabled(self) -> None:
        for button in self._ranking_buttons:
            button.configure(state='disabled')

    @staticmethod
    def _row_from_trial(trial: dict[str, Any]) -> dict[str, Any]:
        subjective = trial.get('subjective') or {}
        row = {
            field: trial.get(field)
            for field in QUESTIONNAIRE_TRIAL_CSV_FIELDS
        }
        for field in (
            'mental_demand_1_7', 'physical_demand_1_7', 'performance_1_7',
            'control_1_7', 'trust_1_7', 'smoothness_comfort_1_7',
            'safety_1_7',
        ):
            row[field] = subjective.get(field)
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
                        rows.append({
                            field: row.get(field)
                            for field in QUESTIONNAIRE_TRIAL_CSV_FIELDS
                        })
        if not replaced:
            rows.append(replacement)
        temporary = path.with_suffix('.csv.tmp')
        with temporary.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(
                stream, fieldnames=QUESTIONNAIRE_TRIAL_CSV_FIELDS
            )
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)

    def _finish_trial(self, outcome: str) -> None:
        super()._finish_trial(outcome)
        if outcome not in ('success', 'failure') or self.last_completed_trial is None:
            return

        self._suspend_questionnaire_callbacks = True
        self._trust_na_allowed = not self._trial_has_assistance(
            self.last_completed_trial
        )
        if self._trust_na_var is not None:
            self._trust_na_var.set(self._trust_na_allowed)
        self._suspend_questionnaire_callbacks = False

        self.questionnaire_confirmed = False
        self.last_completed_trial.update({
            'questionnaire_version': QUESTIONNAIRE_VERSION,
            'questionnaire_status': 'pending',
            'questionnaire_completed_at': None,
            'subjective': {},
        })
        if self.metadata is not None and self.last_completed_trial_dir is not None:
            self.metadata.write_yaml(
                self.last_completed_trial_dir / 'trial.yaml',
                self.last_completed_trial,
            )
            self._upsert_trial_csv(self.last_completed_trial)

        self.start_button.configure(state='disabled')
        self._force_ranking_controls_disabled()
        self._set_post_trial_controls(True)
        trust_note = (
            ' Trust is automatically stored as N/A because this condition has '
            'no active assistance.'
            if self._trust_na_allowed else ''
        )
        self.questionnaire_status_text.set(
            'Questionnaire pending. Select one value for each applicable item '
            'and click Save Post-Trial Questionnaire.' + trust_note
        )
        self.status_text.set(
            f'Trial saved with outcome: {outcome}. The next trial and modality '
            'ranking are locked until the post-trial questionnaire is saved.'
        )

    def _on_rating_var_changed(self, *_args) -> None:
        if (
            self._suspend_questionnaire_callbacks
            or self.last_completed_trial is None
            or self.last_completed_trial_dir is None
            or self.metadata is None
        ):
            return

        # A change after confirmation invalidates the saved response until the
        # participant explicitly saves the revised questionnaire.
        if self.questionnaire_confirmed:
            self.questionnaire_confirmed = False
            self.last_completed_trial.update({
                'questionnaire_status': 'draft',
                'questionnaire_completed_at': None,
                'subjective': {},
            })
            self.metadata.write_yaml(
                self.last_completed_trial_dir / 'trial.yaml',
                self.last_completed_trial,
            )
            self._upsert_trial_csv(self.last_completed_trial)

        self.start_button.configure(state='disabled')
        self._force_ranking_controls_disabled()
        if self._questionnaire_save_button is not None:
            self._questionnaire_save_button.configure(state='normal')
        self.questionnaire_status_text.set(
            'Unsaved questionnaire changes. Save before continuing.'
        )

    def _save_post_trial_questionnaire(self) -> None:
        if (
            self.last_completed_trial is None
            or self.last_completed_trial_dir is None
            or self.metadata is None
        ):
            return

        completed_at = now_iso()
        self.last_completed_trial.update({
            'questionnaire_version': QUESTIONNAIRE_VERSION,
            'questionnaire_status': 'complete',
            'questionnaire_completed_at': completed_at,
            'questionnaire_source': 'gui',
            'subjective': self._questionnaire_payload(),
        })
        self.metadata.write_yaml(
            self.last_completed_trial_dir / 'trial.yaml',
            self.last_completed_trial,
        )
        self._upsert_trial_csv(self.last_completed_trial)

        event = self.node.publish_event({
            'event': 'POST_TRIAL_QUESTIONNAIRE_SAVED',
            'participant_id': self.last_completed_trial.get('participant_id'),
            'session_id': self.last_completed_trial.get('session_id'),
            'trial_id': self.last_completed_trial.get('trial_id'),
            'condition': self.last_completed_trial.get('condition'),
            'renderer': self.last_completed_trial.get('renderer'),
            'label': self.last_completed_trial.get('label'),
            'questionnaire_version': QUESTIONNAIRE_VERSION,
            'trust_not_applicable': self._trust_na_allowed,
            'responses': self._questionnaire_payload(),
        })
        if self.last_completed_events_path is not None:
            MetadataManager.append_event(self.last_completed_events_path, event)

        self.questionnaire_confirmed = True
        if self._questionnaire_save_button is not None:
            self._questionnaire_save_button.configure(state='disabled')
        self.questionnaire_status_text.set(
            f'Questionnaire saved at {completed_at}.'
        )

        if self._current_pending_trial() is not None:
            self.start_button.configure(state='normal')
            # This restores the existing provisional ranking behavior between
            # completed trials, while final Save remains locked.
            self._set_ranking_controls(False)
            self.status_text.set(
                'Post-trial questionnaire saved. The next assigned condition is '
                'ready; the provisional modality ranking may also be updated.'
            )
        else:
            self.start_button.configure(state='disabled')
            self._set_ranking_controls(True)
            self.status_text.set(
                'Final post-trial questionnaire saved. Complete and save the '
                'best-to-worst ranking of all tested modalities.'
            )

    def _start_trial(self) -> None:
        if self.last_completed_trial is not None and not self.questionnaire_confirmed:
            messagebox.showerror(
                'Questionnaire required',
                'Save the post-trial questionnaire before starting the next trial.',
            )
            return
        super()._start_trial()
        if self.current_trial is not None and self.bag_manager.running:
            self.questionnaire_confirmed = False
            self._trust_na_allowed = False
            if self._trust_na_var is not None:
                self._suspend_questionnaire_callbacks = True
                self._trust_na_var.set(False)
                self._suspend_questionnaire_callbacks = False
            self.questionnaire_status_text.set(
                'Questionnaire is disabled while a trial is recording.'
            )

    def _save_ranking(self, show_message: bool) -> None:
        if self.last_completed_trial is not None and not self.questionnaire_confirmed:
            messagebox.showerror(
                'Questionnaire required',
                'Save the final post-trial questionnaire before saving the ranking.',
            )
            return
        super()._save_ranking(show_message)

    def _on_close(self) -> None:
        if self.last_completed_trial is not None and not self.questionnaire_confirmed:
            messagebox.showerror(
                'Questionnaire incomplete',
                'Save the post-trial questionnaire before closing the manager.',
            )
            return
        super()._on_close()
