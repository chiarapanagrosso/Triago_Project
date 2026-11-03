"""Study-level Williams balanced Latin-square scheduling.

The experiment has an even number of modalities, so one Williams square with
``n`` rows balances both presentation position and first-order carry-over:
across a complete cohort of ``n`` participants, every modality appears once in
every position and immediately precedes every other modality once.

When the study defines worlds, each modality is a *condition block*: one trial
per world, always in the configured world order. The square permutes the
blocks; the world order inside a block is fixed and therefore not
counterbalanced.
"""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any

from triago_experiment_manager.condition_scheduler import TrialCondition


DESIGN_TYPE = 'williams_balanced_latin_square'


def build_williams_square(
    conditions: list[TrialCondition],
) -> list[list[TrialCondition]]:
    """Return an even-order Williams balanced Latin square.

    For six conditions the first row is ``A B F C E D`` and every subsequent
    row is obtained by adding one modulo six. Odd-order studies require a
    doubled Williams design and are intentionally rejected instead of silently
    providing weaker counterbalancing.
    """
    size = len(conditions)
    if size < 2:
        raise ValueError('A Latin-square study requires at least two conditions.')
    if size % 2:
        raise ValueError(
            'Williams balanced Latin-square scheduling currently requires an '
            'even number of conditions.'
        )

    first_row = [0]
    for offset in range(1, size):
        if offset % 2:
            first_row.append((offset + 1) // 2)
        else:
            first_row.append(size - offset // 2)

    return [
        [conditions[(index + row_offset) % size] for index in first_row]
        for row_offset in range(size)
    ]


def _design_hash(payload: dict[str, Any]) -> str:
    serialized = json.dumps(payload, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(serialized.encode('utf-8')).hexdigest()


def normalize_worlds(worlds: list[dict[str, Any]] | None) -> list[dict[str, str]]:
    """Validate the ordered world list; an empty list means no world blocking."""
    result: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in worlds or []:
        name = str(item.get('name') or '').strip()
        if not name or name in seen:
            raise ValueError(f'Duplicate or empty world name: {name!r}')
        seen.add(name)
        result.append({'name': name, 'task': str(item.get('task') or '').strip()})
    return result


def build_williams_design(
    conditions: list[TrialCondition],
    *,
    design_id: str,
    base_seed: int,
    repetitions: int,
    randomize_sequence_assignment_order: bool = True,
    worlds: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the immutable study design stored in ``counterbalancing.yaml``."""
    if repetitions <= 0:
        raise ValueError('repetitions must be positive')
    world_list = normalize_worlds(worlds)
    rows = build_williams_square(conditions)
    sequence_ids = [f'LS{index:02d}' for index in range(1, len(rows) + 1)]
    sequences = {
        sequence_id: [condition.label for condition in row]
        for sequence_id, row in zip(sequence_ids, rows)
    }
    assignment_order = list(sequence_ids)
    if randomize_sequence_assignment_order:
        random.Random(base_seed).shuffle(assignment_order)

    core = {
        'schema_version': 1,
        'design_id': str(design_id),
        'design_type': DESIGN_TYPE,
        'condition_labels': [condition.label for condition in conditions],
        'base_seed': int(base_seed),
        'repetitions': int(repetitions),
        'randomize_sequence_assignment_order': bool(
            randomize_sequence_assignment_order
        ),
        'sequences': sequences,
        'sequence_assignment_order': assignment_order,
    }
    if world_list:
        # Only present for world-blocked designs so that the hash of a design
        # without worlds is unchanged.
        core['worlds'] = world_list
    return {**core, 'design_hash': _design_hash(core)}


def validate_williams_design(design: dict[str, Any]) -> None:
    """Raise if a generated or loaded design is not position/carry-over balanced."""
    labels = list(design.get('condition_labels') or [])
    sequences = design.get('sequences') or {}
    rows = [
        list(sequences.get(f'LS{index:02d}') or [])
        for index in range(1, len(labels) + 1)
    ]
    if len(rows) != len(labels) or any(len(row) != len(labels) for row in rows):
        raise ValueError('Counterbalancing design has an invalid square shape.')

    expected = set(labels)
    if any(set(row) != expected for row in rows):
        raise ValueError('Every Latin-square row must contain every modality once.')

    for position in range(len(labels)):
        if {row[position] for row in rows} != expected:
            raise ValueError('Latin-square position balance validation failed.')

    transitions: dict[tuple[str, str], int] = {}
    for row in rows:
        for source, target in zip(row, row[1:]):
            transitions[(source, target)] = transitions.get((source, target), 0) + 1
    expected_transition_count = len(labels) * (len(labels) - 1)
    if (
        len(transitions) != expected_transition_count
        or set(transitions.values()) != {1}
    ):
        raise ValueError('Williams first-order carry-over balance validation failed.')


def build_counterbalanced_schedule(
    conditions: list[TrialCondition],
    *,
    design: dict[str, Any],
    assigned_sequence_id: str,
    repetitions: int,
    assignment_metadata: dict[str, Any],
) -> list[dict[str, Any]]:
    """Expand one participant assignment into the persisted trial schedule.

    With multiple repetitions, successive Williams rows are used
    deterministically. Therefore each repetition remains balanced across a
    complete participant cohort and an individual participant does not simply
    repeat the same ordering.

    When the design defines worlds, every condition expands into one trial per
    world (in design order) forming one condition block. The block is the unit
    of the post-trial questionnaire: only its last trial is flagged
    ``is_last_in_condition_block``.
    """
    if repetitions <= 0:
        raise ValueError('repetitions must be positive')
    if int(design.get('repetitions', repetitions)) != repetitions:
        raise ValueError('Session repetitions do not match the locked study design.')
    validate_williams_design(design)

    by_label = {condition.label: condition for condition in conditions}
    sequence_ids = [f'LS{index:02d}' for index in range(1, len(conditions) + 1)]
    if assigned_sequence_id not in sequence_ids:
        raise ValueError(f'Unknown assigned sequence: {assigned_sequence_id}')
    assigned_index = sequence_ids.index(assigned_sequence_id)

    worlds = normalize_worlds(design.get('worlds'))
    schedule: list[dict[str, Any]] = []
    for block in range(1, repetitions + 1):
        block_sequence_id = sequence_ids[
            (assigned_index + block - 1) % len(sequence_ids)
        ]
        labels = list(design['sequences'][block_sequence_id])
        for sequence_position, label in enumerate(labels, start=1):
            for world_index, world in enumerate(worlds or [None], start=1):
                trial_number = len(schedule) + 1
                entry = by_label[label].as_dict()
                entry.update({
                    'trial_number': trial_number,
                    'trial_id': f'trial_{trial_number:03d}',
                    'repetition_block': block,
                    'status': 'pending',
                    'counterbalancing_design_id': design['design_id'],
                    'counterbalancing_design_hash': design['design_hash'],
                    'assigned_sequence_id': assigned_sequence_id,
                    'block_sequence_id': block_sequence_id,
                    'sequence_position': sequence_position,
                    'assignment_index': assignment_metadata['assignment_index'],
                    'cohort_cycle': assignment_metadata['cohort_cycle'],
                    'slot_in_cycle': assignment_metadata['slot_in_cycle'],
                })
                if world is not None:
                    entry.update({
                        'world': world['name'],
                        'task': world['task'],
                        'world_index': world_index,
                        'condition_block_id': (
                            f'block{block}_pos{sequence_position}_{label}'
                        ),
                        'is_last_in_condition_block': world_index == len(worlds),
                    })
                schedule.append(entry)
    return schedule
