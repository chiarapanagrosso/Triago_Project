"""Dataset directory and metadata persistence helpers."""

from __future__ import annotations

import csv
from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any

import yaml


_SAFE_ID = re.compile(r'[^A-Za-z0-9_.-]+')


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec='seconds')


def safe_id(value: str) -> str:
    cleaned = _SAFE_ID.sub('_', value.strip())
    return cleaned.strip('._-') or 'unnamed'


class MetadataManager:
    """Own participant/session/trial files and the session index."""

    def __init__(self, output_root: Path, study_name: str) -> None:
        self.study_root = output_root.expanduser().resolve() / safe_id(study_name)
        self.study_root.mkdir(parents=True, exist_ok=True)
        self.participant_dir: Path | None = None
        self.session_dir: Path | None = None

    def create_session(
        self,
        participant: dict[str, Any],
        session: dict[str, Any],
        schedule: list[dict[str, Any]],
    ) -> Path:
        participant_id = safe_id(str(participant['participant_id']))
        self.participant_dir = self.study_root / participant_id
        self.participant_dir.mkdir(parents=True, exist_ok=True)
        self.write_yaml(self.participant_dir / 'participant.yaml', participant)

        session_id = safe_id(str(session['session_id']))
        self.session_dir = self.participant_dir / session_id
        self.session_dir.mkdir(parents=True, exist_ok=False)
        self.write_yaml(self.session_dir / 'session.yaml', session)
        self.write_yaml(self.session_dir / 'trial_schedule.yaml', {'trials': schedule})
        self._init_trials_csv(self.session_dir / 'trials.csv')
        return self.session_dir

    def create_trial_dir(self, trial: dict[str, Any]) -> Path:
        if self.session_dir is None:
            raise RuntimeError('Session has not been created.')
        label = safe_id(str(trial['label']))
        trial_dir = self.session_dir / f"{trial['trial_id']}_{label}"
        trial_dir.mkdir(parents=True, exist_ok=False)
        (trial_dir / 'parameters').mkdir()
        (trial_dir / 'ros_graph').mkdir()
        return trial_dir

    def append_trial_row(self, trial: dict[str, Any]) -> None:
        if self.session_dir is None:
            raise RuntimeError('Session has not been created.')
        path = self.session_dir / 'trials.csv'
        fields = [
            'participant_id', 'session_id', 'trial_id', 'trial_number',
            'repetition_block', 'label', 'condition', 'renderer',
            'environment', 'world', 'task', 'started_at', 'ended_at',
            'duration_s', 'status', 'outcome',
        ]
        row = {key: trial.get(key, '') for key in fields}
        with path.open('a', newline='', encoding='utf-8') as stream:
            csv.DictWriter(stream, fieldnames=fields).writerow(row)

    @staticmethod
    def write_yaml(path: Path, data: Any) -> None:
        temp_path = path.with_suffix(path.suffix + '.tmp')
        with temp_path.open('w', encoding='utf-8') as stream:
            yaml.safe_dump(data, stream, sort_keys=False, allow_unicode=True)
        temp_path.replace(path)

    @staticmethod
    def append_event(path: Path, event: dict[str, Any]) -> None:
        with path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(event, sort_keys=True) + '\n')

    @staticmethod
    def _init_trials_csv(path: Path) -> None:
        fields = [
            'participant_id', 'session_id', 'trial_id', 'trial_number',
            'repetition_block', 'label', 'condition', 'renderer',
            'environment', 'world', 'task', 'started_at', 'ended_at',
            'duration_s', 'status', 'outcome',
        ]
        with path.open('w', newline='', encoding='utf-8') as stream:
            csv.DictWriter(stream, fieldnames=fields).writeheader()
