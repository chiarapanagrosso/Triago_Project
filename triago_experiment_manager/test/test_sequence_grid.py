import csv

import yaml

from triago_experiment_manager.condition_scheduler import parse_condition_specs
from triago_experiment_manager.counterbalancing_manager import (
    CounterbalancedSessionAllocator,
)
from triago_experiment_manager.metadata_manager import MetadataManager
from triago_experiment_manager.sequence_grid import (
    SEQUENCE_GRID_CSV,
    SEQUENCE_GRID_MARKDOWN,
)


SPECS = [
    {"label": "C", "condition": "C"},
    {
        "label": "CF-impedance",
        "condition": "CF",
        "renderer": "impedance",
    },
    {
        "label": "CF-vector_field",
        "condition": "CF",
        "renderer": "vector_field",
    },
    {"label": "CB", "condition": "CB"},
    {
        "label": "CFB-impedance",
        "condition": "CFB",
        "renderer": "impedance",
    },
    {
        "label": "CFB-vector_field",
        "condition": "CFB",
        "renderer": "vector_field",
    },
]

RANDOMIZATION = {
    "mode": "balanced_latin_square",
    "design_id": "sequence-grid-test-v1",
    "base_seed": 20260805,
    "randomize_sequence_assignment_order": True,
}


def _participant():
    return {
        "age": 30,
        "teleoperation_arm": "right",
        "handedness": "right",
        "experience": {
            "robotics": "0 - None",
            "haptics": "0 - None",
        },
        "notes": "",
    }


def _session(index: int, repetitions: int = 1):
    return {
        "session_id": f"session_{index:03d}",
        "environment": "simulation",
        "world": "handover",
        "task": "right_arm_handover",
        "recording_profile": "full",
        "repetitions": repetitions,
        "modality_ranking": None,
    }


def _allocate(tmp_path, index: int, repetitions: int = 1):
    metadata = MetadataManager(tmp_path, "study")
    return CounterbalancedSessionAllocator(metadata).create_session(
        participant=_participant(),
        session=_session(index, repetitions),
        conditions=parse_condition_specs(SPECS),
        repetitions=repetitions,
        participant_prefix="P",
        participant_width=4,
        randomization_config=RANDOMIZATION,
    )


def test_first_allocation_creates_complete_current_cycle_grid(tmp_path):
    participant_id, _, _, assignment = _allocate(tmp_path, 0)
    study_dir = tmp_path / "study"
    csv_path = study_dir / SEQUENCE_GRID_CSV
    markdown_path = study_dir / SEQUENCE_GRID_MARKDOWN

    assert csv_path.exists()
    assert markdown_path.exists()

    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    assert len(rows) == 6
    assert rows[0]["assignment_index"] == "1"
    assert rows[0]["participant_id"] == participant_id == "P0001"
    assert rows[0]["allocation_status"] == "allocated"
    assert rows[0]["assigned_sequence_id"] == assignment["assigned_sequence_id"]
    assert sum(row["allocation_status"] == "pending" for row in rows) == 5

    position_fields = [f"position_{index}" for index in range(1, 7)]
    assert all(
        set(row[field] for field in position_fields)
        == {spec["label"] for spec in SPECS}
        for row in rows
    )

    markdown = markdown_path.read_text(encoding="utf-8")
    assert "# TRIAGo Williams sequence grid" in markdown
    assert "P0001" in markdown
    assert "Position 1" in markdown
    assert "CFB-vector_field" in markdown


def test_grid_refreshes_after_each_participant_allocation(tmp_path):
    _allocate(tmp_path, 0)
    second_id, _, _, second_assignment = _allocate(tmp_path, 1)
    study_dir = tmp_path / "study"

    with (study_dir / SEQUENCE_GRID_CSV).open(
        newline="", encoding="utf-8"
    ) as stream:
        rows = list(csv.DictReader(stream))

    second = next(row for row in rows if row["assignment_index"] == "2")
    assert second["participant_id"] == second_id == "P0002"
    assert second["allocation_status"] == "allocated"
    assert second["assigned_sequence_id"] == second_assignment["assigned_sequence_id"]

    ledger = yaml.safe_load(
        (study_dir / "counterbalancing.yaml").read_text(encoding="utf-8")
    )
    assert ledger["next_allocation_index"] == 2
    assert set(ledger["assignments"]) == {"P0001", "P0002"}


def test_grid_expands_repetition_blocks(tmp_path):
    _allocate(tmp_path, 0, repetitions=2)
    study_dir = tmp_path / "study"

    with (study_dir / SEQUENCE_GRID_CSV).open(
        newline="", encoding="utf-8"
    ) as stream:
        rows = list(csv.DictReader(stream))

    assert len(rows) == 12
    first_slot = [row for row in rows if row["assignment_index"] == "1"]
    assert [row["repetition_block"] for row in first_slot] == ["1", "2"]
    assert first_slot[0]["block_sequence_id"] != first_slot[1]["block_sequence_id"]
