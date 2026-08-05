from pathlib import Path

import yaml


EXPECTED_FIELDS = {
    'mental_demand_1_7',
    'physical_demand_1_7',
    'performance_1_7',
    'control_1_7',
    'trust_1_7',
    'smoothness_comfort_1_7',
    'safety_1_7',
}


def _questionnaire_config():
    path = Path(__file__).parents[1] / 'config' / 'study_config.yaml'
    return yaml.safe_load(path.read_text(encoding='utf-8'))['post_trial_ratings']


def test_reduced_nasa_tlx_and_hri_items_match_study_protocol():
    config = _questionnaire_config()
    items = list(config['categories'])

    assert config['questionnaire_id'] == 'reduced_nasa_tlx_control_trust_comfort_v1'
    assert (config['minimum'], config['maximum'], config['default']) == (1, 7, 4)
    assert {item['field'] for item in items} == EXPECTED_FIELDS

    section_a = [item['item_number'] for item in items if item['section'] == 'A']
    section_b = [item['item_number'] for item in items if item['section'] == 'B']
    assert section_a == [1, 2, 4]
    assert section_b == [7, 8, 9, 10]


def test_performance_direction_and_optional_trust_are_explicit():
    items = {item['key']: item for item in _questionnaire_config()['categories']}

    performance = items['performance']
    assert performance['low_anchor'] == 'Perfect'
    assert performance['high_anchor'] == 'Failure'
    assert performance['direction'] == 'lower_is_better'

    trust = items['trust']
    assert trust['not_applicable_when_no_assistance'] is True
