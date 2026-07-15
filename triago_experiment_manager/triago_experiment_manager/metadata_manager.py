"""Filesystem and metadata helpers for experiment datasets."""
from __future__ import annotations
import csv
from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any
import yaml


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec='seconds')


class MetadataManager:
    def __init__(self, output_root: Path, study_name: str) -> None:
        self.output_root = Path(output_root).expanduser().resolve()
        self.study_name = study_name
        self.study_dir = self.output_root / study_name
        self.study_dir.mkdir(parents=True, exist_ok=True)
        self.participant_dir: Path | None = None
        self.session_dir: Path | None = None

    def next_matriculus(self, prefix: str = 'P', width: int = 4) -> str:
        if width < 1:
            raise ValueError('matriculus width must be positive')
        pattern = re.compile(rf'^{re.escape(prefix)}(\d+)$')
        maximum = 0
        for path in self.study_dir.iterdir():
            if path.is_dir():
                match = pattern.match(path.name)
                if match:
                    maximum = max(maximum, int(match.group(1)))
        return f'{prefix}{maximum + 1:0{width}d}'

    @staticmethod
    def write_yaml(path: Path, data: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.tmp')
        with temporary.open('w', encoding='utf-8') as stream:
            yaml.safe_dump(data, stream, sort_keys=False, allow_unicode=True)
        temporary.replace(path)

    @staticmethod
    def append_event(path: Path, event: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(event, sort_keys=True) + '\n')

    def create_session(self, participant: dict[str, Any], session: dict[str, Any], schedule: list[dict[str, Any]]) -> Path:
        participant_id = str(participant['participant_id'])
        self.participant_dir = self.study_dir / participant_id
        self.participant_dir.mkdir(parents=True, exist_ok=True)
        self.write_yaml(self.participant_dir / 'participant.yaml', participant)
        self.session_dir = self.participant_dir / str(session['session_id'])
        if self.session_dir.exists():
            raise ValueError(f'Session already exists: {self.session_dir}')
        self.session_dir.mkdir(parents=True)
        self.write_yaml(self.session_dir / 'session.yaml', session)
        self.write_yaml(self.session_dir / 'trial_schedule.yaml', {'trials': schedule})
        self.write_yaml(self.session_dir / 'session_ranking.yaml', {'ranking': []})
        return self.session_dir

    def create_trial_dir(self, trial: dict[str, Any]) -> Path:
        if self.session_dir is None:
            raise RuntimeError('Session has not been created.')
        safe_label = re.sub(r'[^A-Za-z0-9_.-]+', '_', str(trial['label']))
        path = self.session_dir / f"{trial['trial_id']}_{safe_label}"
        path.mkdir(parents=False, exist_ok=False)
        return path

    def save_session_ranking(self, ranking: list[str]) -> None:
        if self.session_dir is None:
            raise RuntimeError('Session has not been created.')
        payload = {'updated_at': now_iso(), 'ranking': ranking}
        self.write_yaml(self.session_dir / 'session_ranking.yaml', payload)
        session_path = self.session_dir / 'session.yaml'
        with session_path.open('r', encoding='utf-8') as stream:
            session = yaml.safe_load(stream) or {}
        session['modality_ranking'] = ranking
        session['ranking_updated_at'] = payload['updated_at']
        self.write_yaml(session_path, session)

    def append_trial_row(self, trial: dict[str, Any]) -> None:
        if self.session_dir is None:
            raise RuntimeError('Session has not been created.')
        path = self.session_dir / 'trials.csv'
        fields = ['participant_id','session_id','trial_id','trial_number','repetition_block','condition','renderer','label','started_at','ended_at','duration_s','status','outcome','guidance_helpfulness_1_100','predictability_1_100','comfort_1_100','physical_effort_1_100','notes']
        subjective = trial.get('subjective', {})
        row = {key: trial.get(key) for key in fields}
        row.update({
            'guidance_helpfulness_1_100': subjective.get('guidance_helpfulness_1_100'),
            'predictability_1_100': subjective.get('predictability_1_100'),
            'comfort_1_100': subjective.get('comfort_1_100'),
            'physical_effort_1_100': subjective.get('physical_effort_1_100'),
        })
        write_header = not path.exists()
        with path.open('a', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            if write_header:
                writer.writeheader()
            writer.writerow(row)
