import yaml

from triago_experiment_manager.session_resume import (
    describe,
    list_sessions,
    load_session,
    unplaced_condition,
)


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data), encoding='utf-8')


def _trial(n, label, world, status, last):
    return {'trial_id': f'trial_{n:03d}', 'trial_number': n, 'label': label,
            'world': world, 'status': status, 'is_last_in_condition_block': last,
            'condition_block_id': f'block1_pos1_{label}'}


def _dataset(tmp_path):
    session = tmp_path / 'P0001' / 'session_20261001_100000'
    schedule = [_trial(1, 'C', 'shield_world', 'complete', False),
                _trial(2, 'C', 'rack_world', 'complete', True),
                _trial(3, 'CB', 'shield_world', 'pending', False),
                _trial(4, 'CB', 'rack_world', 'pending', True)]
    _write(session / 'session.yaml', {'session_id': session.name})
    _write(session / 'trial_schedule.yaml', {'trials': schedule})
    _write(session / 'session_ranking.yaml', {'ranking': []})
    # attempt 1 of trial_003 crashed while recording
    _write(session / 'trial_003_attempt_01_CB' / 'trial.yaml',
           {'trial_id': 'trial_003_attempt_01', 'status': 'recording'})
    (session / 'form_events.jsonl').write_text(
        '{"form": "condition", "block_id": "block1_pos1_C"}\nnot json\n', encoding='utf-8')
    _write(tmp_path / 'P0002' / 'session_20261002_100000' / 'trial_schedule.yaml',
           {'trials': [_trial(1, 'C', 'shield_world', 'complete', True)]})
    return session


def test_lists_every_participant_with_progress(tmp_path):
    _dataset(tmp_path)
    entries = list_sessions(tmp_path)
    assert [describe(e) for e in entries] == [
        'P0001 — 2/4 trials (unfinished)', 'P0002 — 1/1 trials (complete)']


def test_resume_keeps_progress_and_never_reuses_an_attempt_folder(tmp_path):
    session = _dataset(tmp_path)
    state = load_session(session)
    done = [t['status'] for t in state['schedule']]
    assert done == ['complete', 'complete', 'pending', 'pending']
    assert state['schedule'][2]['attempt_count'] == 1  # next attempt will be 02
    assert state['interrupted_attempts'] == ['trial_003_attempt_01']
    crashed = yaml.safe_load((session / 'trial_003_attempt_01_CB' / 'trial.yaml').read_text())
    assert (crashed['status'], crashed['outcome']) == ('aborted', 'interrupted')
    assert state['shown_forms'] == {('condition', 'block1_pos1_C')}
    assert load_session(session)['interrupted_attempts'] == []  # idempotent


def test_finished_condition_missing_from_the_ranking_is_still_to_place(tmp_path):
    state = load_session(_dataset(tmp_path))
    assert unplaced_condition(state['schedule'], []) == 'C'
    assert unplaced_condition(state['schedule'], ['C']) is None
