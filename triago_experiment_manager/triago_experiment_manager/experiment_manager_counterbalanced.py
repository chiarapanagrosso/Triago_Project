"""Williams Latin-square integration for the TRIAGo experiment GUI."""

from __future__ import annotations

import csv
from datetime import datetime
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any

from triago_experiment_manager.counterbalancing_manager import (
    CounterbalancedSessionAllocator,
    CounterbalancingError,
)
from triago_experiment_manager.experiment_manager_rating_reset import (
    ExperimentApp as RatingResetExperimentApp,
)
from triago_experiment_manager.latin_square import normalize_worlds
from triago_experiment_manager.metadata_manager import MetadataManager, now_iso


COUNTERBALANCED_TRIAL_CSV_FIELDS = [
    'participant_id', 'session_id',
    'counterbalancing_design_id', 'counterbalancing_design_hash',
    'assigned_sequence_id', 'block_sequence_id', 'sequence_position',
    'assignment_index', 'cohort_cycle', 'slot_in_cycle',
    'schedule_trial_id', 'trial_id', 'attempt_number', 'trial_number',
    'repetition_block', 'world', 'task', 'world_index',
    'condition_block_id', 'is_last_in_condition_block',
    'condition', 'renderer', 'label', 'started_at',
    'ended_at', 'duration_s', 'status', 'outcome',
    'guidance_helpfulness_1_100', 'predictability_1_100',
    'comfort_1_100', 'physical_effort_1_100', 'notes',
]


class ExperimentApp(RatingResetExperimentApp):
    """Guarantee study-level balanced sequence allocation across participants."""

    def _build_ui(self) -> None:
        super()._build_ui()
        randomization = self.study_config.get('randomization', {})
        if randomization.get('mode') != 'balanced_latin_square':
            return

        self.seed.set(str(int(randomization.get('base_seed', 0))))
        worlds = self._study_worlds()
        if worlds:
            self.world.set(' → '.join(world['name'] for world in worlds))
            self.task.set(' / '.join(world['task'] for world in worlds))
        locked_world_variables = (
            {str(self.world), str(self.task)} if worlds else set()
        )
        seed_variable_name = str(self.seed)
        repetitions_variable_name = str(self.repetitions)
        for widget in self._walk_widgets(self.root):
            if isinstance(widget, ttk.LabelFrame):
                if str(widget.cget('text')) == 'Randomized presentation order':
                    widget.configure(text='Condition order (Williams Latin square)')
            elif isinstance(widget, ttk.Label):
                text = str(widget.cget('text'))
                if text == 'Random seed (blank=random)':
                    widget.configure(text='Study sequence seed (read-only)')
                elif text == 'Repetitions':
                    widget.configure(text='Repetitions (study-locked)')
            elif isinstance(widget, ttk.Spinbox):
                if str(widget.cget('textvariable')) == repetitions_variable_name:
                    widget.configure(state='readonly')
            elif isinstance(widget, ttk.Entry):
                variable_name = str(widget.cget('textvariable'))
                if variable_name == seed_variable_name:
                    widget.configure(state='readonly')
                elif variable_name in locked_world_variables:
                    # World and task are defined per trial by the study design.
                    widget.configure(state='readonly')
            elif isinstance(widget, ttk.Button):
                if str(widget.cget('text')) == 'Create Session + Randomize Order':
                    widget.configure(text='Create Session + Assign Latin Square')

    def _study_worlds(self) -> list[dict[str, str]]:
        return normalize_worlds(self.study_config.get('worlds'))

    def _create_session(self) -> None:
        randomization = self.study_config.get('randomization', {})
        if randomization.get('mode') != 'balanced_latin_square':
            super()._create_session()
            return
        if self.metadata is not None:
            messagebox.showerror(
                'Session exists',
                'Close this application before creating another participant session.',
            )
            return

        metadata = MetadataManager(
            self.output_root.get(), self.study_config['study']['name']
        )
        participant_cfg = self.study_config['participant']
        participant = {
            'age': self.age.get().strip() or None,
            'teleoperation_arm': self.handedness.get(),
            'handedness': self.handedness.get(),
            'experience': {
                'robotics': self.robotics_experience.get(),
                'haptics': self.haptics_experience.get(),
            },
            'notes': self.participant_notes.get().strip(),
            'created_at': now_iso(),
        }
        session_id = datetime.now().strftime('session_%Y%m%d_%H%M%S')
        session = {
            'session_id': session_id,
            'created_at': now_iso(),
            'environment': self.environment.get(),
            'world': self.world.get().strip(),
            'task': self.task.get().strip(),
            'worlds': self._study_worlds(),
            'recording_profile': self.recording_profile.get(),
            'repetitions': self.repetitions.get(),
            'study_config': str(self.study_config_path),
            'topics_config': str(self.topics_config_path),
            'modality_ranking': None,
        }

        try:
            participant_id, session_dir, schedule, assignment = (
                CounterbalancedSessionAllocator(metadata).create_session(
                    participant=participant,
                    session=session,
                    conditions=self.conditions,
                    repetitions=self.repetitions.get(),
                    participant_prefix=str(participant_cfg['matriculus_prefix']),
                    participant_width=int(participant_cfg['matriculus_width']),
                    randomization_config=randomization,
                    worlds=self._study_worlds(),
                )
            )
        except (CounterbalancingError, ValueError, TypeError, OSError) as exc:
            messagebox.showerror('Cannot create counterbalanced session', str(exc))
            self.status_text.set(f'Cannot create counterbalanced session: {exc}')
            return

        self.metadata = metadata
        self.participant_id.set(participant_id)
        self.seed.set(str(int(randomization.get('base_seed', 0))))
        self.session = session
        self.schedule = schedule
        self.current_index = 0
        self.ranking_saved = False
        self._populate_schedule()
        self.start_button.configure(state='normal')
        self._set_post_trial_controls(False)
        self._set_ranking_controls(False)
        self.status_text.set(
            f'Session created at {session_dir}. Participant {participant_id} was '
            f'assigned {assignment["assigned_sequence_id"]}; cohort cycle '
            f'{assignment["cohort_cycle"]}, slot {assignment["slot_in_cycle"]}/'
            f'{len(self.conditions)}. This assignment is persisted in '
            'counterbalancing.yaml and cannot be reshuffled.'
        )
        self._update_trial_preview()

    @staticmethod
    def _row_from_trial(trial: dict[str, Any]) -> dict[str, Any]:
        subjective = trial.get('subjective', {})
        row = {
            field: trial.get(field)
            for field in COUNTERBALANCED_TRIAL_CSV_FIELDS
        }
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
                        rows.append({
                            field: row.get(field)
                            for field in COUNTERBALANCED_TRIAL_CSV_FIELDS
                        })
        if not replaced:
            rows.append(replacement)
        temporary = path.with_suffix('.csv.tmp')
        with temporary.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(
                stream, fieldnames=COUNTERBALANCED_TRIAL_CSV_FIELDS
            )
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
