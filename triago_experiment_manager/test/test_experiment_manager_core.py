from triago_experiment_manager.condition_scheduler import (
    build_randomized_schedule,
    parse_condition_specs,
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


def test_schedule_is_reproducible_and_complete():
    conditions = parse_condition_specs(SPECS)
    seed_a, schedule_a = build_randomized_schedule(conditions, repetitions=3, seed=12345)
    seed_b, schedule_b = build_randomized_schedule(conditions, repetitions=3, seed=12345)
    assert seed_a == seed_b == 12345
    assert schedule_a == schedule_b
    assert len(schedule_a) == 18
    expected = {item['label'] for item in SPECS}
    for block in range(1, 4):
        labels = {trial['label'] for trial in schedule_a if trial['repetition_block'] == block}
        assert labels == expected


def test_f_off_conditions_drop_renderer():
    conditions = parse_condition_specs([
        {'label': 'C-test', 'condition': 'C', 'renderer': 'vector_field'},
        {'label': 'CB-test', 'condition': 'CB', 'renderer': 'impedance'},
    ])
    assert all(condition.renderer is None for condition in conditions)


def test_matriculus_increments_existing_participant_directories(tmp_path):
    manager = MetadataManager(tmp_path, 'study')
    assert manager.next_matriculus('P', 4) == 'P0001'
    (manager.study_dir / 'P0001').mkdir()
    (manager.study_dir / 'P0007').mkdir()
    (manager.study_dir / 'notes').mkdir()
    assert manager.next_matriculus('P', 4) == 'P0008'
