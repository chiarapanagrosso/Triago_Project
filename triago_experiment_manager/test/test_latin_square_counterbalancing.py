from collections import Counter

import pytest

from triago_experiment_manager.condition_scheduler import parse_condition_specs
from triago_experiment_manager.counterbalancing_manager import (
    CounterbalancedSessionAllocator,
    CounterbalancingError,
)
from triago_experiment_manager.latin_square import (
    build_counterbalanced_schedule,
    build_williams_design,
    build_williams_square,
    validate_williams_design,
)
from triago_experiment_manager.metadata_manager import MetadataManager


SPECS = [
    {'label': 'C', 'condition': 'C'},
    {'label': 'CF-impedance', 'condition': 'CF', 'renderer': 'impedance'},
    {'label': 'CF-vector_field', 'condition': 'CF', 'renderer': 'vector_field'},
    {'label': 'CB', 'condition': 'CB'},
    {'label': 'CFB-impedance', 'condition': 'CFB', 'renderer': 'impedance'},
    {'label': 'CFB-vector_field', 'condition': 'CFB', 'renderer': 'vector_field'},
]


RANDOMIZATION = {
    'mode': 'balanced_latin_square',
    'design_id': 'test-six-modality-williams-v1',
    'base_seed': 20260805,
    'randomize_sequence_assignment_order': True,
}


def _participant():
    return {
        'age': 30,
        'teleoperation_arm': 'right',
        'handedness': 'right',
        'experience': {'robotics': '0 - None', 'haptics': '0 - None'},
        'notes': '',
    }


def _session(index: int, repetitions: int = 1):
    return {
        'session_id': f'session_{index:03d}',
        'environment': 'simulation',
        'world': 'handover',
        'task': 'right_arm_handover',
        'recording_profile': 'full',
        'repetitions': repetitions,
        'modality_ranking': None,
    }


def test_williams_square_balances_positions_and_first_order_carryover():
    conditions = parse_condition_specs(SPECS)
    square = build_williams_square(conditions)
    labels = {condition.label for condition in conditions}

    assert len(square) == len(conditions) == 6
    for row in square:
        assert {condition.label for condition in row} == labels

    for position in range(len(conditions)):
        assert {row[position].label for row in square} == labels

    transitions = Counter()
    for row in square:
        transitions.update(
            (left.label, right.label) for left, right in zip(row, row[1:])
        )
    assert len(transitions) == len(conditions) * (len(conditions) - 1)
    assert set(transitions.values()) == {1}


def test_design_is_deterministic_and_valid():
    conditions = parse_condition_specs(SPECS)
    first = build_williams_design(
        conditions,
        design_id='test',
        base_seed=42,
        repetitions=1,
        randomize_sequence_assignment_order=True,
    )
    second = build_williams_design(
        conditions,
        design_id='test',
        base_seed=42,
        repetitions=1,
        randomize_sequence_assignment_order=True,
    )
    assert first == second
    validate_williams_design(first)


def test_multiple_repetitions_use_successive_balanced_rows():
    conditions = parse_condition_specs(SPECS)
    design = build_williams_design(
        conditions,
        design_id='test',
        base_seed=42,
        repetitions=2,
        randomize_sequence_assignment_order=False,
    )
    assignment = {
        'assignment_index': 1,
        'cohort_cycle': 1,
        'slot_in_cycle': 1,
    }
    schedule = build_counterbalanced_schedule(
        conditions,
        design=design,
        assigned_sequence_id='LS01',
        repetitions=2,
        assignment_metadata=assignment,
    )
    block_one = [row for row in schedule if row['repetition_block'] == 1]
    block_two = [row for row in schedule if row['repetition_block'] == 2]
    assert [row['label'] for row in block_one] == design['sequences']['LS01']
    assert [row['label'] for row in block_two] == design['sequences']['LS02']
    assert block_one[-1]['label'] != block_two[0]['label']


def test_six_and_twelve_participants_are_balanced_across_restarts(tmp_path):
    conditions = parse_condition_specs(SPECS)
    assignments = []
    for index in range(12):
        # A new manager instance simulates closing and reopening the GUI.
        metadata = MetadataManager(tmp_path, 'study')
        _, _, schedule, assignment = CounterbalancedSessionAllocator(
            metadata
        ).create_session(
            participant=_participant(),
            session=_session(index),
            conditions=conditions,
            repetitions=1,
            participant_prefix='P',
            participant_width=4,
            randomization_config=RANDOMIZATION,
        )
        assignments.append(assignment['assigned_sequence_id'])
        assert all(
            trial['assigned_sequence_id'] == assignment['assigned_sequence_id']
            for trial in schedule
        )

    first_cycle = Counter(assignments[:6])
    all_assignments = Counter(assignments)
    assert set(first_cycle.values()) == {1}
    assert set(all_assignments.values()) == {2}


def test_changed_design_is_rejected_after_first_allocation(tmp_path):
    conditions = parse_condition_specs(SPECS)
    metadata = MetadataManager(tmp_path, 'study')
    CounterbalancedSessionAllocator(metadata).create_session(
        participant=_participant(),
        session=_session(0),
        conditions=conditions,
        repetitions=1,
        participant_prefix='P',
        participant_width=4,
        randomization_config=RANDOMIZATION,
    )

    changed_specs = list(SPECS)
    changed_specs[0] = {'label': 'C-renamed', 'condition': 'C'}
    changed_conditions = parse_condition_specs(changed_specs)
    restarted = MetadataManager(tmp_path, 'study')
    with pytest.raises(CounterbalancingError, match='design mismatch'):
        CounterbalancedSessionAllocator(restarted).create_session(
            participant=_participant(),
            session=_session(1),
            conditions=changed_conditions,
            repetitions=1,
            participant_prefix='P',
            participant_width=4,
            randomization_config=RANDOMIZATION,
        )


def test_changed_repetition_count_is_rejected_after_first_allocation(tmp_path):
    conditions = parse_condition_specs(SPECS)
    metadata = MetadataManager(tmp_path, 'study')
    CounterbalancedSessionAllocator(metadata).create_session(
        participant=_participant(),
        session=_session(0),
        conditions=conditions,
        repetitions=1,
        participant_prefix='P',
        participant_width=4,
        randomization_config=RANDOMIZATION,
    )

    restarted = MetadataManager(tmp_path, 'study')
    with pytest.raises(CounterbalancingError, match='design mismatch'):
        CounterbalancedSessionAllocator(restarted).create_session(
            participant=_participant(),
            session=_session(1, repetitions=2),
            conditions=conditions,
            repetitions=2,
            participant_prefix='P',
            participant_width=4,
            randomization_config=RANDOMIZATION,
        )


def test_existing_untracked_participants_are_not_silently_migrated(tmp_path):
    metadata = MetadataManager(tmp_path, 'study')
    (metadata.study_dir / 'P0001').mkdir()
    conditions = parse_condition_specs(SPECS)
    with pytest.raises(CounterbalancingError, match='no counterbalancing.yaml'):
        CounterbalancedSessionAllocator(metadata).create_session(
            participant=_participant(),
            session=_session(0),
            conditions=conditions,
            repetitions=1,
            participant_prefix='P',
            participant_width=4,
            randomization_config=RANDOMIZATION,
        )
