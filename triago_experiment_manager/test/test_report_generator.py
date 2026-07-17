import csv
from pathlib import Path

import yaml

from triago_experiment_manager.report_generator import generate_participant_report


def _write_yaml(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding='utf-8')


def test_participant_report_contains_user_trials_ratings_and_ranking(tmp_path):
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

    fields = [
        'participant_id', 'session_id', 'schedule_trial_id', 'trial_id',
        'attempt_number', 'trial_number', 'repetition_block', 'condition',
        'renderer', 'label', 'started_at', 'ended_at', 'duration_s', 'status',
        'outcome', 'guidance_helpfulness_1_100', 'predictability_1_100',
        'comfort_1_100', 'physical_effort_1_100', 'notes',
    ]
    rows = [
        {
            'participant_id': 'P0001', 'session_id': 'session_20260715_120000',
            'schedule_trial_id': 'trial_001', 'trial_id': 'trial_001_attempt_01',
            'attempt_number': '1', 'trial_number': '1', 'repetition_block': '1',
            'condition': 'CF', 'renderer': 'vector_field', 'label': 'CF-vector_field',
            'duration_s': '42.0', 'status': 'complete', 'outcome': 'success',
            'guidance_helpfulness_1_100': '80', 'predictability_1_100': '70',
            'comfort_1_100': '90', 'physical_effort_1_100': '30', 'notes': '',
        },
        {
            'participant_id': 'P0001', 'session_id': 'session_20260715_120000',
            'schedule_trial_id': 'trial_002', 'trial_id': 'trial_002_attempt_01',
            'attempt_number': '1', 'trial_number': '2', 'repetition_block': '1',
            'condition': 'C', 'renderer': '', 'label': 'C', 'duration_s': '38.0',
            'status': 'complete', 'outcome': 'failure',
            'guidance_helpfulness_1_100': '40', 'predictability_1_100': '60',
            'comfort_1_100': '55', 'physical_effort_1_100': '75', 'notes': '',
        },
        {
            'participant_id': 'P0001', 'session_id': 'session_20260715_120000',
            'schedule_trial_id': 'trial_003', 'trial_id': 'trial_003_attempt_01',
            'attempt_number': '1', 'trial_number': '3', 'repetition_block': '1',
            'condition': 'CB', 'renderer': '', 'label': 'CB', 'duration_s': '12.0',
            'status': 'aborted', 'outcome': 'aborted',
            'guidance_helpfulness_1_100': '', 'predictability_1_100': '',
            'comfort_1_100': '', 'physical_effort_1_100': '', 'notes': '',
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
    assert 'Guidance helpfulness' in html
    assert '80.0' in html
    assert 'Final ranking' in html
    assert 'CF-vector_field' in html
