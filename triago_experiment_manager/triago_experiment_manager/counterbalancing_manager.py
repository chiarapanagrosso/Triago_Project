"""Persistent, auditable participant allocation for the Williams design."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import fcntl
from pathlib import Path
import re
import shutil
from typing import Any, Iterator

import yaml

from triago_experiment_manager.condition_scheduler import TrialCondition
from triago_experiment_manager.latin_square import (
    build_counterbalanced_schedule,
    build_williams_design,
    validate_williams_design,
)
from triago_experiment_manager.metadata_manager import MetadataManager, now_iso
from triago_experiment_manager.sequence_grid import (
    SEQUENCE_GRID_CSV,
    SEQUENCE_GRID_MARKDOWN,
    write_sequence_grid,
)


class CounterbalancingError(RuntimeError):
    """Raised when study-level counterbalancing cannot be guaranteed."""


@contextmanager
def _exclusive_study_lock(study_dir: Path) -> Iterator[None]:
    """Serialize participant allocation across manager processes on Linux."""
    lock_path = study_dir / '.counterbalancing.lock'
    with lock_path.open('a+', encoding='utf-8') as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open('r', encoding='utf-8') as stream:
        return yaml.safe_load(stream) or {}


def _existing_participants(study_dir: Path, prefix: str) -> list[str]:
    pattern = re.compile(rf'^{re.escape(prefix)}\d+$')
    return sorted(
        path.name for path in study_dir.iterdir()
        if path.is_dir() and pattern.match(path.name)
    )


def _validate_registry_filesystem(
    registry: dict[str, Any],
    study_dir: Path,
    participant_prefix: str,
) -> None:
    """Reject partial/corrupt allocations instead of silently skipping them."""
    folders = set(_existing_participants(study_dir, participant_prefix))
    assignments = set((registry.get('assignments') or {}).keys())
    if folders == assignments:
        return
    only_folders = sorted(folders - assignments)
    only_registry = sorted(assignments - folders)
    details = []
    if only_folders:
        details.append('folders without assignments: ' + ', '.join(only_folders))
    if only_registry:
        details.append('assignments without folders: ' + ', '.join(only_registry))
    raise CounterbalancingError(
        'Counterbalancing ledger/filesystem mismatch; allocation is stopped to '
        'protect the study sequence. ' + '; '.join(details)
    )


def _released_allocations(
    registry: dict[str, Any],
    next_allocation: int,
) -> list[int]:
    """Zero-based allocation slots below ``next_allocation`` with no assignment."""
    used = set()
    for assignment in (registry.get('assignments') or {}).values():
        try:
            used.add(int((assignment or {}).get('assignment_index')) - 1)
        except (TypeError, ValueError):
            continue
    return [index for index in range(next_allocation) if index not in used]


class CounterbalancedSessionAllocator:
    """Allocate exactly one persisted Williams row to each participant."""

    def __init__(self, metadata: MetadataManager) -> None:
        self.metadata = metadata
        self.registry_path = metadata.study_dir / 'counterbalancing.yaml'

    def _restore_study_views(
        self,
        previous_registry: dict[str, Any] | None,
    ) -> None:
        """Best-effort rollback after a failed session/grid transaction."""
        if previous_registry is not None:
            MetadataManager.write_yaml(self.registry_path, previous_registry)
            write_sequence_grid(self.metadata.study_dir, previous_registry)
            return

        for path in (
            self.registry_path,
            self.metadata.study_dir / SEQUENCE_GRID_CSV,
            self.metadata.study_dir / SEQUENCE_GRID_MARKDOWN,
        ):
            try:
                path.unlink()
            except FileNotFoundError:
                pass

    def create_session(
        self,
        *,
        participant: dict[str, Any],
        session: dict[str, Any],
        conditions: list[TrialCondition],
        repetitions: int,
        participant_prefix: str,
        participant_width: int,
        randomization_config: dict[str, Any],
        worlds: list[dict[str, Any]] | None = None,
    ) -> tuple[str, Path, list[dict[str, Any]], dict[str, Any]]:
        """Allocate, persist and create one participant/session safely.

        The filesystem lock prevents two GUI instances from consuming the same
        sequence slot. A new formal cohort is refused when participant folders
        already exist without a registry, because their historical orders
        cannot safely be reconstructed as Latin-square assignments.
        """
        design_id = str(
            randomization_config.get('design_id')
            or f'{self.metadata.study_name}-williams-v1'
        )
        base_seed = int(randomization_config.get('base_seed', 0))
        randomize_order = bool(
            randomization_config.get('randomize_sequence_assignment_order', True)
        )
        design = build_williams_design(
            conditions,
            design_id=design_id,
            base_seed=base_seed,
            repetitions=repetitions,
            randomize_sequence_assignment_order=randomize_order,
            worlds=worlds,
        )
        validate_williams_design(design)

        with _exclusive_study_lock(self.metadata.study_dir):
            registry_existed = self.registry_path.exists()
            registry = _load_yaml(self.registry_path)
            previous_registry = deepcopy(registry) if registry_existed else None

            if not registry:
                existing = _existing_participants(
                    self.metadata.study_dir, participant_prefix
                )
                if existing:
                    raise CounterbalancingError(
                        'The dataset already contains participant directories but '
                        'has no counterbalancing.yaml ledger. Start the formal '
                        'Latin-square study with a new study name/output root, or '
                        'migrate the historical assignments explicitly. Existing: '
                        + ', '.join(existing)
                    )
                registry = {
                    **design,
                    'created_at': now_iso(),
                    'next_allocation_index': 0,
                    'assignments': {},
                }
            else:
                if registry.get('design_hash') != design['design_hash']:
                    raise CounterbalancingError(
                        'Counterbalancing design mismatch. The condition set, '
                        'design ID, seed, repetitions, worlds, or assignment policy '
                        'changed after the study began. Restore the original '
                        'configuration or create a new versioned study dataset.'
                    )
                validate_williams_design(registry)
                _validate_registry_filesystem(
                    registry, self.metadata.study_dir, participant_prefix
                )

            participant_id = self.metadata.next_matriculus(
                participant_prefix, participant_width
            )
            next_allocation = int(registry.get('next_allocation_index', 0))
            released = _released_allocations(registry, next_allocation)
            # A released slot (its participant removed from the ledger) is
            # refilled before a new slot is opened, so its Williams row is not
            # lost and the cohort stays balanced.
            allocation_zero_based = released[0] if released else next_allocation
            sequence_count = len(design['sequence_assignment_order'])
            slot_zero_based = allocation_zero_based % sequence_count
            cohort_cycle = allocation_zero_based // sequence_count + 1
            sequence_id = design['sequence_assignment_order'][slot_zero_based]
            assignment = {
                'participant_id': participant_id,
                'design_id': design['design_id'],
                'design_hash': design['design_hash'],
                'design_type': design['design_type'],
                'assigned_sequence_id': sequence_id,
                'assignment_index': allocation_zero_based + 1,
                'cohort_cycle': cohort_cycle,
                'slot_in_cycle': slot_zero_based + 1,
                'assigned_at': now_iso(),
                'status': 'allocated',
            }
            if released:
                assignment['refilled_released_slot'] = True
            schedule = build_counterbalanced_schedule(
                conditions,
                design=design,
                assigned_sequence_id=sequence_id,
                repetitions=repetitions,
                assignment_metadata=assignment,
            )

            participant.update({
                'participant_id': participant_id,
                'matriculus': participant_id,
                'counterbalancing': dict(assignment),
            })
            session.update({
                'participant_id': participant_id,
                'randomization_seed': base_seed,
                'schedule': schedule,
                'counterbalancing': {
                    **assignment,
                    'sequence_assignment_order': list(
                        design['sequence_assignment_order']
                    ),
                    'condition_labels': list(design['condition_labels']),
                    'repetitions': int(design['repetitions']),
                    'worlds': [
                        dict(world) for world in design.get('worlds') or []
                    ],
                },
            })

            participant_dir = self.metadata.study_dir / participant_id
            try:
                session_dir = self.metadata.create_session(
                    participant, session, schedule
                )
                registry['assignments'][participant_id] = dict(assignment)
                registry['next_allocation_index'] = max(
                    next_allocation, allocation_zero_based + 1
                )
                registry['updated_at'] = now_iso()
                MetadataManager.write_yaml(self.registry_path, registry)
                write_sequence_grid(self.metadata.study_dir, registry)
            except Exception:
                if participant_dir.exists():
                    shutil.rmtree(participant_dir, ignore_errors=True)
                self.metadata.participant_dir = None
                self.metadata.session_dir = None
                try:
                    self._restore_study_views(previous_registry)
                except Exception:
                    pass
                raise

        return participant_id, session_dir, schedule, assignment
