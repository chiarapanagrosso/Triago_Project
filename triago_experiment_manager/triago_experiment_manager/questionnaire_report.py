"""Participant-report adapter for the 1-7 post-trial questionnaire."""

from __future__ import annotations

from triago_experiment_manager import report_generator as _base


RATING_FIELDS = [
    ('mental_demand_1_7', 'Mental demand'),
    ('physical_demand_1_7', 'Physical demand'),
    ('performance_1_7', 'Performance (1 perfect, 7 failure)'),
    ('control_1_7', 'Control'),
    ('trust_1_7', 'Trust'),
    ('smoothness_comfort_1_7', 'Smoothness / comfort'),
    ('safety_1_7', 'Safety'),
]

_ORIGINAL_LOAD_CSV = _base._load_csv


def _bar_1_to_7(value: float | None) -> str:
    if value is None:
        return '<span class="muted">N/A</span>'
    bounded = max(1.0, min(7.0, value))
    percentage = bounded / 7.0 * 100.0
    return (
        '<div class="rating-cell">'
        f'<span class="rating-number">{bounded:.1f}</span>'
        '<div class="bar-track">'
        f'<div class="bar-fill" style="width:{percentage:.1f}%"></div>'
        '</div></div>'
    )


def _load_questionnaire_csv(path):
    """Expose ratings only for explicitly completed questionnaire rows."""
    rows = _ORIGINAL_LOAD_CSV(path)
    for row in rows:
        if str(row.get('questionnaire_status') or '').lower() != 'complete':
            for field, _label in RATING_FIELDS:
                row[field] = ''
    return rows


def generate_participant_report(participant_dir):
    """Generate the existing report using the configured 1-7 item schema."""
    _base.RATING_FIELDS = list(RATING_FIELDS)
    _base._bar = _bar_1_to_7
    _base._load_csv = _load_questionnaire_csv
    return _base.generate_participant_report(participant_dir)
