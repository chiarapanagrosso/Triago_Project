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
    {"label": "CFI", "condition": "CFI"},
    {"label": "CFV", "condition": "CFV"},
    {"label": "CB", "condition": "CB"},
    {"label": "CFBI", "condition": "CFBI"},
    {"label": "CFBV", "condition": "CFBV"},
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
    assert "CFBV" in markdown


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


def test_released_slots_are_refilled_before_new_slots(tmp_path):
    # Reproduces a mid-cycle manual removal: slots 3 and 4 were allocated, then
    # their participants were deleted from the ledger and the filesystem.
    for index in range(4):
        _allocate(tmp_path, index)
    study_dir = tmp_path / "study"
    ledger_path = study_dir / "counterbalancing.yaml"
    ledger = yaml.safe_load(ledger_path.read_text(encoding="utf-8"))
    released = {
        ledger["assignments"].pop(pid)["assignment_index"]: pid
        for pid in ("P0003", "P0004")
    }
    ledger_path.write_text(yaml.safe_dump(ledger), encoding="utf-8")
    for pid in released.values():
        for path in sorted((study_dir / pid).rglob("*"), reverse=True):
            path.unlink() if path.is_file() else path.rmdir()
        (study_dir / pid).rmdir()
    order = ledger["sequence_assignment_order"]

    _, _, _, refill_a = _allocate(tmp_path, 4)
    _, _, _, refill_b = _allocate(tmp_path, 5)
    _, _, _, fresh = _allocate(tmp_path, 6)

    assert [refill_a["assignment_index"], refill_b["assignment_index"]] == [3, 4]
    assert refill_a["assigned_sequence_id"] == order[2]
    assert refill_b["assigned_sequence_id"] == order[3]
    assert refill_a["refilled_released_slot"] is True
    assert fresh["assignment_index"] == 5
    assert "refilled_released_slot" not in fresh

    ledger = yaml.safe_load(ledger_path.read_text(encoding="utf-8"))
    assert ledger["next_allocation_index"] == 5
    assert len(ledger["assignments"]) == 5
    markdown = (study_dir / SEQUENCE_GRID_MARKDOWN).read_text(encoding="utf-8")
    assert "Allocated participants: `5`" in markdown
