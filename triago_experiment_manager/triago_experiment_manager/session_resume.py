"""Find and reload unfinished participant sessions so an experiment can continue."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

import yaml

from triago_experiment_manager.metadata_manager import MetadataManager, now_iso

ATTEMPT_DIR = re.compile(r'^(trial_\d+)_attempt_(\d+)_')


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open('r', encoding='utf-8') as stream:
        return yaml.safe_load(stream) or {}


def latest_session_dir(participant_dir: Path) -> Path | None:
    sessions = sorted(
        p for p in participant_dir.glob('session_*')
        if (p / 'trial_schedule.yaml').exists())
    return sessions[-1] if sessions else None


def list_sessions(study_dir: Path, prefix: str = 'P') -> list[dict[str, Any]]:
    """Latest session of every participant with its progress, oldest participant first."""
    pattern = re.compile(rf'^{re.escape(prefix)}\d+$')
    found: list[dict[str, Any]] = []
    for participant_dir in sorted(study_dir.iterdir()):
        if not (participant_dir.is_dir() and pattern.match(participant_dir.name)):
            continue
        session_dir = latest_session_dir(participant_dir)
        if session_dir is None:
            continue
        schedule = _load_yaml(session_dir / 'trial_schedule.yaml').get('trials') or []
        done = sum(1 for trial in schedule if trial.get('status') == 'complete')
        found.append({
            'participant_id': participant_dir.name,
            'session_dir': session_dir,
            'done': done,
            'total': len(schedule),
            'complete': bool(schedule) and done == len(schedule),
        })
    return found


def describe(entry: dict[str, Any]) -> str:
    state = 'complete' if entry['complete'] else 'unfinished'
    return f"{entry['participant_id']} — {entry['done']}/{entry['total']} trials ({state})"


def _attempt_counts(session_dir: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for path in session_dir.iterdir():
        match = ATTEMPT_DIR.match(path.name)
        if path.is_dir() and match:
            counts[match.group(1)] = max(counts.get(match.group(1), 0), int(match.group(2)))
    return counts


def interrupted_attempts(session_dir: Path) -> list[Path]:
    """Attempt folders whose recording never finished (manager closed or crashed)."""
    found = []
    for path in sorted(session_dir.iterdir()):
        if path.is_dir() and ATTEMPT_DIR.match(path.name):
            if _load_yaml(path / 'trial.yaml').get('status') in ('recording', 'starting'):
                found.append(path)
    return found


def shown_forms(session_dir: Path) -> set[tuple[str, str]]:
    shown: set[tuple[str, str]] = set()
    path = session_dir / 'form_events.jsonl'
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get('form'):
                shown.add((str(event['form']), str(event.get('block_id') or '')))
    return shown


def load_session(session_dir: Path) -> dict[str, Any]:
    """Reload a session and make its schedule safe to continue.

    An unfinished recording becomes an ``interrupted`` attempt (its bag is kept)
    and its schedule slot is pending again; attempt numbering continues after the
    folders already on disk so no attempt directory is reused.
    """
    session_dir = Path(session_dir)
    session = _load_yaml(session_dir / 'session.yaml')
    schedule = _load_yaml(session_dir / 'trial_schedule.yaml').get('trials') or []
    interrupted = interrupted_attempts(session_dir)
    interrupted_ids = []
    for path in interrupted:
        trial = _load_yaml(path / 'trial.yaml')
        trial.update({
            'status': 'aborted', 'outcome': 'interrupted', 'ended_at': now_iso(),
            'notes': (str(trial.get('notes') or '') + ' | session closed during recording').strip(' |'),
        })
        MetadataManager.write_yaml(path / 'trial.yaml', trial)
        interrupted_ids.append(trial.get('trial_id'))
    attempts = _attempt_counts(session_dir)
    for trial in schedule:
        if trial.get('status') in ('recording', 'starting'):
            trial['status'] = 'pending'
        trial['attempt_count'] = max(
            int(trial.get('attempt_count', 0)), attempts.get(str(trial['trial_id']), 0))
    ranking = _load_yaml(session_dir / 'session_ranking.yaml').get('ranking') or []
    return {
        'session': session,
        'schedule': schedule,
        'ranking': [str(label) for label in ranking],
        'shown_forms': shown_forms(session_dir),
        'interrupted_attempts': interrupted_ids,
    }


def unplaced_condition(schedule: list[dict[str, Any]], ranking: list[str]) -> str | None:
    """Label of a fully completed condition block that is not yet in the ranking."""
    blocks: dict[str, list[dict[str, Any]]] = {}
    for trial in schedule:
        blocks.setdefault(str(trial.get('condition_block_id') or trial['trial_id']), []).append(trial)
    for members in blocks.values():
        label = str(members[0]['label'])
        if all(t.get('status') == 'complete' for t in members) and label not in ranking:
            return label
    return None
