"""Generate human-readable study-level Williams sequence grids.

The files produced here are derived views of ``counterbalancing.yaml``. The
ledger remains authoritative; the CSV and Markdown files make the complete
planned execution order easy to inspect without reading nested YAML.
"""

from __future__ import annotations

import csv
from math import ceil
from pathlib import Path
from typing import Any


SEQUENCE_GRID_CSV = "sequence_grid.csv"
SEQUENCE_GRID_MARKDOWN = "sequence_grid.md"


def _sequence_ids(registry: dict[str, Any]) -> list[str]:
    sequences = registry.get("sequences") or {}
    return sorted(
        (str(sequence_id) for sequence_id in sequences),
        key=lambda value: (
            0,
            int(value[2:]),
        )
        if value.startswith("LS") and value[2:].isdigit()
        else (1, value),
    )


def _assignments_by_index(registry: dict[str, Any]) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    for participant_id, raw in (registry.get("assignments") or {}).items():
        assignment = dict(raw or {})
        assignment.setdefault("participant_id", participant_id)
        try:
            index = int(assignment.get("assignment_index"))
        except (TypeError, ValueError):
            continue
        result[index] = assignment
    return result


def build_sequence_grid_rows(
    registry: dict[str, Any],
) -> tuple[list[str], list[dict[str, Any]]]:
    """Return CSV field names and the actual participant execution grid.

    One row is generated per participant allocation slot and repetition block.
    Pending slots in the current cohort cycle are included, so the file shows
    the sequences that will be assigned before those participants are created.
    """
    labels = [str(value) for value in registry.get("condition_labels") or []]
    sequences = {
        str(key): [str(value) for value in values]
        for key, values in (registry.get("sequences") or {}).items()
    }
    assignment_order = [
        str(value) for value in registry.get("sequence_assignment_order") or []
    ]
    canonical_ids = _sequence_ids(registry)
    repetitions = int(registry.get("repetitions") or 1)

    if not labels or not assignment_order or not canonical_ids:
        raise ValueError("Counterbalancing ledger does not contain a sequence design.")
    if repetitions <= 0:
        raise ValueError("Counterbalancing repetitions must be positive.")
    if set(assignment_order) != set(canonical_ids):
        raise ValueError("Sequence assignment order does not match the design rows.")

    next_index = int(registry.get("next_allocation_index") or 0)
    assignments = _assignments_by_index(registry)
    highest_assigned = max(assignments, default=0)
    allocated_count = max(next_index, highest_assigned)
    sequence_count = len(assignment_order)
    cohort_cycles = max(1, ceil(max(1, allocated_count) / sequence_count))

    fields = [
        "assignment_index",
        "cohort_cycle",
        "slot_in_cycle",
        "participant_id",
        "allocation_status",
        "assigned_sequence_id",
        "repetition_block",
        "block_sequence_id",
        *[f"position_{index}" for index in range(1, len(labels) + 1)],
    ]

    rows: list[dict[str, Any]] = []
    for cycle in range(1, cohort_cycles + 1):
        for slot, assigned_sequence_id in enumerate(assignment_order, start=1):
            assignment_index = (cycle - 1) * sequence_count + slot
            assignment = assignments.get(assignment_index, {})
            participant_id = str(assignment.get("participant_id") or "")
            status = str(assignment.get("status") or "pending")
            if not participant_id:
                status = "pending"

            assigned_canonical_index = canonical_ids.index(assigned_sequence_id)
            for block in range(1, repetitions + 1):
                block_sequence_id = canonical_ids[
                    (assigned_canonical_index + block - 1) % len(canonical_ids)
                ]
                sequence = sequences.get(block_sequence_id) or []
                if len(sequence) != len(labels):
                    raise ValueError(
                        f"Sequence {block_sequence_id} has an invalid number of positions."
                    )
                row: dict[str, Any] = {
                    "assignment_index": assignment_index,
                    "cohort_cycle": cycle,
                    "slot_in_cycle": slot,
                    "participant_id": participant_id,
                    "allocation_status": status,
                    "assigned_sequence_id": assigned_sequence_id,
                    "repetition_block": block,
                    "block_sequence_id": block_sequence_id,
                }
                row.update({
                    f"position_{position}": label
                    for position, label in enumerate(sequence, start=1)
                })
                rows.append(row)

    return fields, rows


def _markdown_escape(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _world_lines(registry: dict[str, Any]) -> list[str]:
    worlds = [
        str(world.get("name")) for world in registry.get("worlds") or []
    ]
    if not worlds:
        return []
    return [
        "- Worlds per condition (fixed order, one trial each): "
        + " → ".join(f"`{_markdown_escape(name)}`" for name in worlds),
        "- Each position below is a condition block of "
        f"{len(worlds)} consecutive trials; the questionnaire is administered "
        "once, after the last world of the block.",
    ]


def _render_markdown(
    registry: dict[str, Any],
    fields: list[str],
    rows: list[dict[str, Any]],
) -> str:
    position_fields = [field for field in fields if field.startswith("position_")]
    display_fields = [
        "assignment_index",
        "cohort_cycle",
        "slot_in_cycle",
        "participant_id",
        "allocation_status",
        "assigned_sequence_id",
        "repetition_block",
        "block_sequence_id",
        *position_fields,
    ]
    labels = {
        "assignment_index": "Assignment",
        "cohort_cycle": "Cycle",
        "slot_in_cycle": "Slot",
        "participant_id": "Participant",
        "allocation_status": "Status",
        "assigned_sequence_id": "Assigned row",
        "repetition_block": "Block",
        "block_sequence_id": "Block row",
        **{
            field: f"Position {index}"
            for index, field in enumerate(position_fields, start=1)
        },
    }

    lines = [
        "# TRIAGo Williams sequence grid",
        "",
        "This file is generated automatically from `counterbalancing.yaml`. ",
        "Do not edit it manually; the YAML ledger remains authoritative.",
        "",
        f"- Design ID: `{_markdown_escape(registry.get('design_id') or '')}`",
        f"- Design type: `{_markdown_escape(registry.get('design_type') or '')}`",
        f"- Design hash: `{_markdown_escape(registry.get('design_hash') or '')}`",
        f"- Repetitions: `{int(registry.get('repetitions') or 1)}`",
        *_world_lines(registry),
        f"- Allocated participants: `{len(registry.get('assignments') or {})}`",
        f"- Ledger updated: `{_markdown_escape(registry.get('updated_at') or registry.get('created_at') or '')}`",
        "",
        "The participant column is empty for sequence slots that have not yet been allocated.",
        "",
        "| " + " | ".join(labels[field] for field in display_fields) + " |",
        "| " + " | ".join("---" for _ in display_fields) + " |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(_markdown_escape(row.get(field, "")) for field in display_fields)
            + " |"
        )
    lines.append("")
    return "\n".join(lines)


def write_sequence_grid(
    study_dir: Path,
    registry: dict[str, Any],
) -> tuple[Path, Path]:
    """Atomically write CSV and Markdown sequence grids into the study folder."""
    study_dir = Path(study_dir).expanduser().resolve()
    study_dir.mkdir(parents=True, exist_ok=True)
    fields, rows = build_sequence_grid_rows(registry)

    csv_path = study_dir / SEQUENCE_GRID_CSV
    csv_tmp = csv_path.with_suffix(".csv.tmp")
    with csv_tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    csv_tmp.replace(csv_path)

    markdown_path = study_dir / SEQUENCE_GRID_MARKDOWN
    markdown_tmp = markdown_path.with_suffix(".md.tmp")
    markdown_tmp.write_text(
        _render_markdown(registry, fields, rows),
        encoding="utf-8",
    )
    markdown_tmp.replace(markdown_path)
    return csv_path, markdown_path
