"""Each condition is tested once per world, as one block of consecutive trials."""
from collections import Counter
from types import SimpleNamespace

import pytest
import yaml

from triago_experiment_manager.condition_scheduler import parse_condition_specs
from triago_experiment_manager.counterbalancing_manager import (
    CounterbalancedSessionAllocator,
    CounterbalancingError,
)
from triago_experiment_manager.latin_square import (
    build_counterbalanced_schedule,
    build_williams_design,
)
from triago_experiment_manager.launch_command import build_sim_launch_command
from triago_experiment_manager.metadata_manager import MetadataManager
from triago_experiment_manager.sequence_grid import SEQUENCE_GRID_MARKDOWN


SPECS = [
    {'label': 'C', 'condition': 'C'},
    {'label': 'CFI', 'condition': 'CFI', 'renderer': 'impedance'},
    {'label': 'CFV', 'condition': 'CFV', 'renderer': 'vector_field'},
    {'label': 'CB', 'condition': 'CB'},
    {'label': 'CFBI', 'condition': 'CFBI', 'renderer': 'impedance'},
    {'label': 'CFBV', 'condition': 'CFBV', 'renderer': 'vector_field'},
]
WORLDS = [
    {'name': 'shield_world', 'task': 'right_arm_handover'},
    {'name': 'rack_world', 'task': 'left_arm_pick'},
]
RANDOMIZATION = {
    'mode': 'balanced_latin_square',
    'design_id': 'test-two-world-v2',
    'base_seed': 20260805,
    'randomize_sequence_assignment_order': True,
}


def _allocate(tmp_path, index, worlds=WORLDS):
    metadata = MetadataManager(tmp_path, 'study')
    return CounterbalancedSessionAllocator(metadata).create_session(
        participant={
            'age': 30, 'teleoperation_arm': 'right', 'handedness': 'right',
            'experience': {'robotics': '0 - None', 'haptics': '0 - None'},
            'notes': '',
        },
        session={
            'session_id': f'session_{index:03d}',
            'environment': 'simulation',
            'world': 'shield_world → rack_world',
            'task': 'right_arm_handover / left_arm_pick',
            'recording_profile': 'full',
            'repetitions': 1,
            'modality_ranking': None,
        },
        conditions=parse_condition_specs(SPECS),
        repetitions=1,
        participant_prefix='P',
        participant_width=4,
        randomization_config=RANDOMIZATION,
        worlds=worlds,
    )


def test_every_condition_is_tested_once_per_world_shield_first(tmp_path):
    _, _, schedule, _ = _allocate(tmp_path, 0)

    assert len(schedule) == 12
    pairs = Counter((trial['label'], trial['world']) for trial in schedule)
    assert len(pairs) == 12 and set(pairs.values()) == {1}

    for first, second in zip(schedule[0::2], schedule[1::2]):
        assert first['label'] == second['label']
        assert (first['world'], second['world']) == ('shield_world', 'rack_world')
        assert first['condition_block_id'] == second['condition_block_id']
        assert first['is_last_in_condition_block'] is False
        assert second['is_last_in_condition_block'] is True
        assert first['sequence_position'] == second['sequence_position']
    assert [t['trial_number'] for t in schedule] == list(range(1, 13))
    assert {t['task'] for t in schedule if t['world'] == 'rack_world'} == {
        'left_arm_pick'
    }


def test_condition_blocks_stay_williams_balanced_across_a_cohort(tmp_path):
    orders = []
    for index in range(6):
        _, _, schedule, _ = _allocate(tmp_path, index)
        orders.append([trial['label'] for trial in schedule[0::2]])

    labels = {spec['label'] for spec in SPECS}
    for position in range(6):
        assert {order[position] for order in orders} == labels
    transitions = Counter()
    for order in orders:
        transitions.update(zip(order, order[1:]))
    assert len(transitions) == 30 and set(transitions.values()) == {1}


def test_schedule_without_worlds_is_unchanged(tmp_path):
    conditions = parse_condition_specs(SPECS)
    design = build_williams_design(
        conditions, design_id='d', base_seed=1, repetitions=1,
        randomize_sequence_assignment_order=False,
    )
    schedule = build_counterbalanced_schedule(
        conditions, design=design, assigned_sequence_id='LS01', repetitions=1,
        assignment_metadata={
            'assignment_index': 1, 'cohort_cycle': 1, 'slot_in_cycle': 1,
        },
    )
    assert len(schedule) == 6
    assert 'world' not in schedule[0] and 'is_last_in_condition_block' not in schedule[0]
    assert 'worlds' not in design


def test_worlds_are_part_of_the_locked_design(tmp_path):
    _allocate(tmp_path, 0)
    with pytest.raises(CounterbalancingError, match='design mismatch'):
        _allocate(tmp_path, 1, worlds=list(reversed(WORLDS)))
    with pytest.raises(CounterbalancingError, match='design mismatch'):
        _allocate(tmp_path, 1, worlds=None)


def test_ledger_and_grid_record_the_worlds(tmp_path):
    _allocate(tmp_path, 0)
    study_dir = tmp_path / 'study'
    ledger = yaml.safe_load((study_dir / 'counterbalancing.yaml').read_text())
    assert [w['name'] for w in ledger['worlds']] == ['shield_world', 'rack_world']
    grid = (study_dir / SEQUENCE_GRID_MARKDOWN).read_text(encoding='utf-8')
    assert '`shield_world` → `rack_world`' in grid


def test_duplicate_worlds_are_rejected():
    with pytest.raises(ValueError, match='Duplicate'):
        build_williams_design(
            parse_condition_specs(SPECS), design_id='d', base_seed=1,
            repetitions=1, worlds=[WORLDS[0], WORLDS[0]],
        )


def test_sim_launch_command_matches_teleop_world():
    assert build_sim_launch_command(world=' rack_world ') == (
        'ros2 launch triago_qp_controller simulation.launch.py '
        'world_name:=rack_world')
    with pytest.raises(ValueError):
        build_sim_launch_command(world='  ')
