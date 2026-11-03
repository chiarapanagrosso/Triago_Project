"""Reproducible randomized trial-order generation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import random
import secrets
from typing import Iterable

from triago_teleop_arms.condition_mapping import resolve_condition


@dataclass(frozen=True)
class TrialCondition:
    """One experimentally meaningful condition/rendering combination."""

    label: str
    condition: str
    renderer: str | None

    def as_dict(self) -> dict:
        data = asdict(self)
        data.update(resolve_condition(self.condition))
        return data


def parse_condition_specs(raw_specs: Iterable[dict]) -> list[TrialCondition]:
    """Validate configured condition specifications.

    ``condition`` is one of the canonical names (C, CFI, CFV, CB, CFBI, CFBV)
    and fixes the renderer, so a spec needs nothing else; ``label`` defaults to
    the condition name. A ``renderer`` that contradicts an F-on condition is
    rejected; for F-off conditions (C, CB) there is no renderer and any value
    is ignored.
    """
    parsed: list[TrialCondition] = []
    labels: set[str] = set()
    for item in raw_specs:
        condition = str(item['condition']).strip().upper()
        label = str(item.get('label') or condition).strip()
        renderer = resolve_condition(condition)['renderer']
        renderer_raw = item.get('renderer')
        requested = (
            None if renderer_raw in (None, '', 'none', 'null') else str(renderer_raw))
        if renderer is not None and requested not in (None, renderer):
            raise ValueError(
                f"Condition {label!r} ({condition}) renders with {renderer!r}, "
                f'not {requested!r}; the renderer is part of the condition name.')
        if not label or label in labels:
            raise ValueError(f'Duplicate or empty condition label: {label!r}')
        labels.add(label)
        parsed.append(TrialCondition(label=label, condition=condition, renderer=renderer))
    if not parsed:
        raise ValueError('At least one condition must be configured.')
    return parsed


def build_randomized_schedule(
    conditions: list[TrialCondition],
    repetitions: int,
    seed: int | None = None,
) -> tuple[int, list[dict]]:
    """Shuffle each repetition block reproducibly and avoid boundary repeats."""
    if repetitions <= 0:
        raise ValueError('repetitions must be positive')
    if seed is None:
        seed = secrets.randbits(32)
    rng = random.Random(seed)
    schedule: list[dict] = []
    previous_label: str | None = None

    for block in range(1, repetitions + 1):
        block_conditions = list(conditions)
        rng.shuffle(block_conditions)
        if previous_label is not None and len(block_conditions) > 1 and block_conditions[0].label == previous_label:
            swap_index = next(
                (i for i, condition in enumerate(block_conditions[1:], start=1)
                 if condition.label != previous_label),
                None,
            )
            if swap_index is not None:
                block_conditions[0], block_conditions[swap_index] = (
                    block_conditions[swap_index], block_conditions[0]
                )

        for condition in block_conditions:
            trial_number = len(schedule) + 1
            entry = condition.as_dict()
            entry.update({
                'trial_number': trial_number,
                'trial_id': f'trial_{trial_number:03d}',
                'repetition_block': block,
                'status': 'pending',
            })
            schedule.append(entry)
            previous_label = condition.label

    return seed, schedule
