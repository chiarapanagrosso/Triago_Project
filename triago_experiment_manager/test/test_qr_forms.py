from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

from triago_experiment_manager.qr_forms import (
    QrFormError,
    build_form_url,
    condition_values,
    load_qr_forms,
    suggest_form,
)

CONFIG = Path(__file__).resolve().parents[1] / 'config' / 'qr_forms.yaml'


def _trial(number, label, world, last, status='complete', condition='CFI', renderer='impedance'):
    return {
        'trial_number': number, 'trial_id': f'trial_{number:03d}', 'label': label,
        'condition': condition, 'renderer': renderer, 'world': world,
        'condition_block_id': f'block1_pos1_{label}', 'status': status,
        'is_last_in_condition_block': last, 'sequence_position': 1,
        'assigned_sequence_id': 'LS03',
    }


def _block(status=('complete', 'complete')):
    return [
        _trial(1, 'CFI', 'shield_world', False, status[0]),
        _trial(2, 'CFI', 'rack_world', True, status[1]),
    ]


def test_committed_config_has_the_three_forms_with_participant_id():
    forms = load_qr_forms(CONFIG)
    for name, spec in forms.items():
        url = build_form_url(spec, participant_id='P0007')
        assert parse_qs(urlparse(url).query)['usp'] == ['pp_url']
        assert 'P0007' in url, name


def test_condition_values_decompose_the_factors():
    values = condition_values(_block()[1], _block())
    assert values['worlds'] == 'shield_world,rack_world'
    assert values['trial_ids'] == 'trial_001,trial_002'
    assert (values['blending'], values['feedback']) == ('absent', 'impedance')
    cb = _trial(3, 'CB', 'rack_world', True, condition='CB', renderer=None)
    values = condition_values(cb, [cb])
    assert (values['blending'], values['feedback']) == ('present', 'sync_only')


def test_extra_placeholders_and_encoded_braces_are_filled():
    spec = {'title': 't', 'url_template': (
        'https://x/viewform?usp=pp_url&entry.1=%7Bparticipant_id%7D'
        '&entry.2={label}&entry.3={worlds}')}
    url = build_form_url(spec, participant_id='P0001',
                         condition=condition_values(_block()[1], _block()))
    query = parse_qs(urlparse(url).query)
    assert query['entry.1'] == ['P0001']
    assert query['entry.2'] == ['CFI']
    assert query['entry.3'] == ['shield_world,rack_world']


@pytest.mark.parametrize('template', [
    '', 'https://x/viewform?entry.1=REPLACE_ME={participant_id}',
    'https://x/viewform?entry.1=fixed', 'https://x/?e={nope}',
])
def test_bad_templates_and_missing_ids_are_rejected(template):
    with pytest.raises(QrFormError):
        build_form_url({'title': 't', 'url_template': template}, participant_id='P0001')
    with pytest.raises(QrFormError):
        build_form_url({'title': 't', 'url_template': 'https://x/?e={participant_id}'},
                       participant_id='')


def test_suggestions_follow_the_study_progress():
    schedule = _block()
    shown: set = set()
    assert suggest_form(has_session=False, recording=False, schedule=[], shown=shown)[0] == 'intake'
    assert suggest_form(has_session=True, recording=True, schedule=schedule, shown=shown)[0] is None
    assert suggest_form(has_session=True, recording=False, schedule=_block(('pending',) * 2), shown=shown)[0] is None
    # only the shield trial done: the block is not finished
    assert suggest_form(has_session=True, recording=False, schedule=_block(('complete', 'pending')), shown=shown)[0] is None
    # both worlds done: condition questionnaire, once
    assert suggest_form(has_session=True, recording=False, schedule=schedule, shown=shown)[0] == 'condition'
    shown.add(('condition', 'block1_pos1_CFI'))
    assert suggest_form(has_session=True, recording=False, schedule=schedule, shown=shown)[0] == 'final_ranking'
    shown.add(('final_ranking', ''))
    assert suggest_form(has_session=True, recording=False, schedule=schedule, shown=shown)[0] is None


def test_final_ranking_placeholders_copy_the_confirmed_ranking():
    spec = {'title': 't', 'url_template': (
        'https://x/viewform?entry.1={participant_id}&entry.2={rank_1}&entry.3={rank_2}')}
    url = build_form_url(spec, participant_id='P0001',
                         ranking=['CB', 'CFV', 'C'])
    query = parse_qs(urlparse(url).query)
    assert (query['entry.2'], query['entry.3']) == (['CB'], ['CFV'])


def test_pending_ranking_placement_blocks_every_suggestion():
    name, reason = suggest_form(
        has_session=True, recording=False, schedule=_block(), shown=set(),
        ranking_pending='CFI')
    assert name is None and 'CFI' in reason


def test_prefilled_url_encodes_values_and_accepts_google_encoded_braces():
    from urllib.parse import parse_qs, urlparse

    from triago_experiment_manager.qr_forms import render_prefilled_url

    url = render_prefilled_url(
        'https://example.test/viewform?entry.1={participant_id}&entry.2={label}',
        {'participant_id': 'P 0001 / x', 'label': 'CFBV'},
    )
    query = parse_qs(urlparse(url).query)
    assert query['entry.1'] == ['P 0001 / x']
    assert query['entry.2'] == ['CFBV']

    encoded = render_prefilled_url(
        'https://example.test/viewform?entry.1=%7Bparticipant_id%7D',
        {'participant_id': 'P0002'},
    )
    assert parse_qs(urlparse(encoded).query)['entry.1'] == ['P0002']


def test_prefilled_url_rejects_unknown_placeholder_and_empty_template():
    from triago_experiment_manager.qr_forms import QrFormError, render_prefilled_url

    with pytest.raises(QrFormError):
        render_prefilled_url('https://x.test/?a={nope}', {'participant_id': 'P1'})
    with pytest.raises(QrFormError):
        render_prefilled_url('', {'participant_id': 'P1'})
