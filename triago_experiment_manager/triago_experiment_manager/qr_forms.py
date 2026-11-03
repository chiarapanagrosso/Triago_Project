"""QR-only questionnaire links: build the pre-filled URL, suggest the next form.

The manager never reads Google Forms back. It only renders a link that
pre-fills the Participant ID (and optionally the condition) so the responses
can be joined to the dataset afterwards.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

import yaml

from triago_teleop_arms.condition_mapping import uses_blending

FORM_NAMES = ('intake', 'condition', 'final_ranking')

KNOWN_PLACEHOLDERS = (
    'participant_id', 'session_id', 'study_name', 'label', 'condition',
    'blending', 'feedback', 'sequence_position', 'assigned_sequence_id',
    'block_id', 'worlds', 'trial_ids', 'ranking',
    'rank_1', 'rank_2', 'rank_3', 'rank_4', 'rank_5', 'rank_6',
)


class QrFormError(RuntimeError):
    """A form is missing or its template cannot be rendered."""


class _StrictTemplateValues(dict[str, str]):
    def __missing__(self, key: str) -> str:
        raise QrFormError(f'Unknown placeholder {{{key}}} in url_template.')


def render_prefilled_url(template: str, values: dict[str, Any]) -> str:
    """Substitute URL-encoded values into a Google-generated prefilled URL.

    Google may percent-encode braces in a prefilled marker. Both
    ``{participant_id}`` and ``%7Bparticipant_id%7D`` are therefore accepted.
    """
    if not template:
        raise QrFormError('url_template cannot be empty.')

    normalized = str(template)
    for key in values:
        literal = '{' + str(key) + '}'
        normalized = normalized.replace(quote_plus(literal), literal)
        normalized = normalized.replace(quote_plus(literal).lower(), literal)

    if '{' not in normalized:
        raise QrFormError('url_template must contain at least {participant_id}.')

    encoded = _StrictTemplateValues({
        str(key): quote_plus('' if value is None else str(value))
        for key, value in values.items()
    })
    try:
        return normalized.format_map(encoded)
    except ValueError as exc:
        raise QrFormError(f'Invalid url_template: {exc}') from exc

def load_qr_forms(path: Path) -> dict[str, dict[str, Any]]:
    with Path(path).open('r', encoding='utf-8') as stream:
        forms = (yaml.safe_load(stream) or {}).get('forms') or {}
    missing = [name for name in FORM_NAMES if name not in forms]
    if missing:
        raise QrFormError(f'qr_forms.yaml is missing the forms: {", ".join(missing)}')
    return {name: dict(forms[name]) for name in FORM_NAMES}


def block_trials(schedule: list[dict[str, Any]], trial: dict[str, Any]) -> list[dict[str, Any]]:
    """Scheduled trials of the condition block of ``trial`` (itself if unblocked)."""
    block_id = trial.get('condition_block_id')
    if not block_id:
        return [trial]
    return [item for item in schedule if item.get('condition_block_id') == block_id]


def condition_values(
    trial: dict[str, Any],
    schedule: list[dict[str, Any]],
) -> dict[str, Any]:
    """Placeholders describing the condition block that a form refers to."""
    members = block_trials(schedule, trial)
    renderer = trial.get('renderer')
    return {
        'label': trial.get('label'),
        'condition': trial.get('condition'),
        'blending': 'present' if uses_blending(str(trial.get('condition'))) else 'absent',
        'feedback': renderer or 'sync_only',
        'sequence_position': trial.get('sequence_position'),
        'assigned_sequence_id': trial.get('assigned_sequence_id'),
        'block_id': trial.get('condition_block_id') or trial.get('trial_id'),
        'worlds': ','.join(str(item['world']) for item in members if item.get('world')),
        'trial_ids': ','.join(str(item['trial_id']) for item in members),
    }


def build_form_url(
    spec: dict[str, Any],
    *,
    participant_id: str,
    session_id: str = '',
    study_name: str = '',
    condition: dict[str, Any] | None = None,
    ranking: list[str] | None = None,
) -> str:
    template = str(spec.get('url_template') or '').strip()
    if not template or 'REPLACE' in template:
        raise QrFormError(
            f'The "{spec.get("title", "form")}" url_template in qr_forms.yaml is not set.')
    participant_id = str(participant_id or '').strip()
    if not participant_id or participant_id == 'ERROR':
        raise QrFormError('There is no participant ID yet.')
    values: dict[str, Any] = {name: '' for name in KNOWN_PLACEHOLDERS}
    values.update(condition or {})
    ranking = list(ranking or [])
    values['ranking'] = ','.join(ranking)
    for position, label in enumerate(ranking, start=1):
        values[f'rank_{position}'] = label
    values.update({
        'participant_id': participant_id,
        'session_id': session_id,
        'study_name': study_name,
    })
    try:
        return render_prefilled_url(template, values)
    except Exception as exc:  # unknown placeholder, malformed template
        raise QrFormError(str(exc)) from exc


def last_completed_trial(schedule: list[dict[str, Any]]) -> dict[str, Any] | None:
    done = [item for item in schedule if item.get('status') == 'complete']
    return max(done, key=lambda item: item['trial_number']) if done else None


def suggest_form(
    *,
    has_session: bool,
    recording: bool,
    schedule: list[dict[str, Any]],
    shown: set[tuple[str, str]],
    ranking_pending: str | None = None,
) -> tuple[str | None, str]:
    """Return (form name or None, reason) for what the operator will probably show next."""
    if recording:
        return None, 'A trial is recording.'
    if ranking_pending:
        return None, f'Place {ranking_pending} in the ranking and confirm it.'
    if not has_session:
        return 'intake', 'Before the session: participant intake.'
    last = last_completed_trial(schedule)
    if last is None:
        return None, 'No trial completed yet.'
    block_id = str(last.get('condition_block_id') or last.get('trial_id'))
    block_done = bool(last.get('is_last_in_condition_block', True))
    if block_done and ('condition', block_id) not in shown:
        return 'condition', f"Both worlds of {last['label']} are done: condition questionnaire."
    if all(item.get('status') == 'complete' for item in schedule) and (
            'final_ranking', '') not in shown:
        return 'final_ranking', 'All trials are done: final modality ranking.'
    return None, 'Nothing to show now.'
