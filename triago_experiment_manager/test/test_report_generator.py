import csv
from pathlib import Path

import yaml

from triago_experiment_manager.questionnaire_report import (
    generate_participant_report,
)


def _write_yaml(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding='utf-8')


def test_participant_report_contains_user_trials_questionnaire_and_ranking(tmp_path):
    participant_dir = tmp_path / 'triago_shared_autonomy' / 'P0001'
    session_dir = participant_dir / 'session_20260715_120000'
    session_dir.mkdir(parents=True)

    _write_yaml(participant_dir / 'participant.yaml', {
        'participant_id': 'P0001',
        'age': 29,
        'teleoperation_arm': 'right',
        'experience': {
            'robotics': '4 - Intermediate',
            'haptics': '2 - Beginner',
        },
    })
    _write_yaml(session_dir / 'session.yaml', {
        'session_id': 'session_20260715_120000',
        'environment': 'simulation',
        'world': 'handover',
        'task': 'right_arm_handover',
    })
    _write_yaml(session_dir / 'session_ranking.yaml', {
        'ranking': ['CF-vector_field', 'C', 'CB'],
    })

    questionnaire_fields = [
        'mental_demand_1_7', 'physical_demand_1_7', 'performance_1_7',
        'control_1_7', 'trust_1_7', 'smoothness_comfort_1_7', 'safety_1_7',
    ]
    fields = [
        'participant_id', 'session_id', 'schedule_trial_id', 'trial_id',
        'attempt_number', 'trial_number', 'repetition_block', 'condition',
        'renderer', 'label', 'started_at', 'ended_at', 'duration_s', 'status',
        'outcome', 'questionnaire_version', 'questionnaire_status',
        'questionnaire_completed_at', *questionnaire_fields, 'notes',
    ]
    rows = [
        {
            'participant_id': 'P0001', 'session_id': 'session_20260715_120000',
            'schedule_trial_id': 'trial_001', 'trial_id': 'trial_001_attempt_01',
            'attempt_number': '1', 'trial_number': '1', 'repetition_block': '1',
            'condition': 'CF', 'renderer': 'vector_field', 'label': 'CF-vector_field',
            'duration_s': '42.0', 'status': 'complete', 'outcome': 'success',
            'questionnaire_version': 'reduced_nasa_tlx_control_trust_comfort_v1',
            'questionnaire_status': 'complete',
            'mental_demand_1_7': '3', 'physical_demand_1_7': '2',
            'performance_1_7': '2', 'control_1_7': '6', 'trust_1_7': '6',
            'smoothness_comfort_1_7': '5', 'safety_1_7': '7', 'notes': '',
        },
        {
            'participant_id': 'P0001', 'session_id': 'session_20260715_120000',
            'schedule_trial_id': 'trial_002', 'trial_id': 'trial_002_attempt_01',
            'attempt_number': '1', 'trial_number': '2', 'repetition_block': '1',
            'condition': 'C', 'renderer': '', 'label': 'C', 'duration_s': '38.0',
            'status': 'complete', 'outcome': 'failure',
            'questionnaire_version': 'reduced_nasa_tlx_control_trust_comfort_v1',
            'questionnaire_status': 'complete',
            'mental_demand_1_7': '6', 'physical_demand_1_7': '5',
            'performance_1_7': '6', 'control_1_7': '3', 'trust_1_7': '',
            'smoothness_comfort_1_7': '3', 'safety_1_7': '5', 'notes': '',
        },
        {
            'participant_id': 'P0001', 'session_id': 'session_20260715_120000',
            'schedule_trial_id': 'trial_003', 'trial_id': 'trial_003_attempt_01',
            'attempt_number': '1', 'trial_number': '3', 'repetition_block': '1',
            'condition': 'CB', 'renderer': '', 'label': 'CB', 'duration_s': '12.0',
            'status': 'aborted', 'outcome': 'aborted',
            'questionnaire_status': '',
            **{field: '' for field in questionnaire_fields},
            'notes': '',
        },
    ]
    with (session_dir / 'trials.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    report = generate_participant_report(participant_dir)
    html = report.read_text(encoding='utf-8')

    assert report.name == 'participant_report.html'
    assert 'P0001' in html
    assert 'Finished (success)' in html
    assert 'Finished (failure)' in html
    assert 'Abort' in html
    assert 'CF-vector_field' in html
    assert 'Mental demand' in html
    assert 'Performance (1 perfect, 7 failure)' in html
    assert '6.0' in html
    assert 'N/A' in html
    assert 'Final ranking' in html
