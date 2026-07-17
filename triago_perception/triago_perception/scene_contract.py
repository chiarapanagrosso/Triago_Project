"""Pure helpers for the RGB-D scene contract adapter.

This module intentionally contains no ROS imports. Keeping the convergence and
surface-confidence logic independent from rclpy makes the rules easy to unit
test and prevents message-transport details from being mixed with scene policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, sqrt
from typing import Dict, Iterable, Optional, Sequence, Tuple


Vector3 = Tuple[float, float, float]


@dataclass(frozen=True)
class TrackedSample:
    """Minimal tracked-object state required by the convergence gate."""

    track_id: int
    confidence: float
    lifecycle_state: int
    position: Vector3
    dimensions: Tuple[float, ...]


@dataclass(frozen=True)
class ConvergenceSettings:
    """Configuration for trusted-scene convergence."""

    confirmed_state: int
    min_confirmed_objects: int = 1
    min_object_confidence: float = 0.60
    max_position_drift_m: float = 0.01
    max_dimension_drift_m: float = 0.01
    stable_frames_required: int = 5


@dataclass(frozen=True)
class ConvergenceResult:
    """Result returned after evaluating one tracked scene."""

    converged: bool
    scene_version: int
    stable_frame_count: int
    confirmed_object_count: int
    reason: str


def stable_object_id(track_id: int) -> str:
    """Return the role-independent identifier shared by scene and CBF output."""

    if track_id < 0:
        raise ValueError("track_id must be non-negative")
    return f"object_{track_id}"


def _euclidean_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute Euclidean distance while rejecting mismatched vector lengths."""

    if len(a) != len(b):
        return float("inf")
    return sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


class ConvergenceGate:
    """Stateful convergence evaluator for the canonical RGB-D scene.

    The gate deliberately requires at least ``min_confirmed_objects``. This
    prevents an empty scene from satisfying an ``all confirmed tracks are
    confident`` check vacuously. A scene must also retain the same confirmed
    track IDs and remain within the configured pose/dimension drift limits for
    the requested number of consecutive frames.
    """

    def __init__(self, settings: ConvergenceSettings) -> None:
        if settings.min_confirmed_objects < 1:
            raise ValueError("min_confirmed_objects must be at least one")
        if settings.stable_frames_required < 1:
            raise ValueError("stable_frames_required must be at least one")

        self.settings = settings
        self._previous: Dict[int, TrackedSample] = {}
        self._stable_frame_count = 0
        self._converged = False
        self._scene_version = 0

    def reset(self) -> None:
        """Forget temporal history and force a fresh convergence sequence."""

        self._previous.clear()
        self._stable_frame_count = 0
        self._converged = False

    def update(
        self,
        samples: Iterable[TrackedSample],
        *,
        stale: bool,
    ) -> ConvergenceResult:
        """Evaluate one frame and update the temporal convergence state."""

        confirmed = {
            sample.track_id: sample
            for sample in samples
            if sample.lifecycle_state == self.settings.confirmed_state
        }

        reason = "stable"
        stable = True

        if stale:
            stable = False
            reason = "scene_stale"
        elif len(confirmed) < self.settings.min_confirmed_objects:
            stable = False
            reason = "insufficient_confirmed_objects"
        elif any(
            sample.confidence < self.settings.min_object_confidence
            for sample in confirmed.values()
        ):
            stable = False
            reason = "object_confidence"
        elif set(confirmed) != set(self._previous):
            # The first eligible frame initializes history. A changing set of
            # IDs also restarts convergence because the world model changed.
            stable = False
            reason = "track_set_changed"
        else:
            for track_id, sample in confirmed.items():
                previous = self._previous[track_id]
                if _euclidean_distance(sample.position, previous.position) > (
                    self.settings.max_position_drift_m
                ):
                    stable = False
                    reason = "position_drift"
                    break
                if _euclidean_distance(sample.dimensions, previous.dimensions) > (
                    self.settings.max_dimension_drift_m
                ):
                    stable = False
                    reason = "dimension_drift"
                    break

        if stable:
            self._stable_frame_count += 1
        else:
            self._stable_frame_count = 0

        newly_converged = (
            self._stable_frame_count >= self.settings.stable_frames_required
        )
        if newly_converged and not self._converged:
            # scene_version counts completed convergence epochs, not raw frames.
            self._scene_version += 1
        self._converged = newly_converged

        # Preserve only an eligible confirmed set. Stale or incomplete scenes
        # must rebuild history from a later clean frame.
        if not stale and len(confirmed) >= self.settings.min_confirmed_objects:
            self._previous = confirmed
        else:
            self._previous = {}

        return ConvergenceResult(
            converged=self._converged,
            scene_version=self._scene_version,
            stable_frame_count=self._stable_frame_count,
            confirmed_object_count=len(confirmed),
            reason=reason,
        )


def support_surface_confidence(
    *,
    normal: Vector3,
    half_extent_u: float,
    half_extent_v: float,
    current_center: Vector3,
    current_extents: Tuple[float, float],
    previous_center: Optional[Vector3] = None,
    previous_extents: Optional[Tuple[float, float]] = None,
) -> float:
    """Estimate a conservative support-surface confidence in ``[0, 1]``.

    The current perception node does not yet expose RANSAC residuals in the ROS
    message, so this adapter uses only observable quantities:

    * agreement of the published normal with +Z in ``base_footprint``;
    * finite, non-trivial footprint extents;
    * temporal stability of the table center and footprint size.

    This replaces the previous unconditional confidence of 1.0. A later table
    detector refactor should add plane residual and inlier-quality terms.
    """

    nx, ny, nz = (float(value) for value in normal)
    norm = sqrt(nx * nx + ny * ny + nz * nz)
    normal_quality = 0.0 if norm <= 1e-9 else max(0.0, min(1.0, nz / norm))

    finite_extents = (
        half_extent_u > 0.0
        and half_extent_v > 0.0
        and all(value == value for value in (half_extent_u, half_extent_v))
    )
    # A support surface with at least 10 cm full width in both axes receives
    # full footprint-quality credit. Smaller patches remain possible but less
    # trusted as a complete table estimate.
    extent_quality = (
        min(1.0, min(half_extent_u, half_extent_v) / 0.05)
        if finite_extents
        else 0.0
    )

    if previous_center is None or previous_extents is None:
        temporal_quality = 0.5
    else:
        center_drift = _euclidean_distance(current_center, previous_center)
        extent_drift = _euclidean_distance(current_extents, previous_extents)
        temporal_quality = exp(-center_drift / 0.02 - extent_drift / 0.05)

    confidence = (
        0.45 * normal_quality
        + 0.25 * extent_quality
        + 0.30 * temporal_quality
    )
    return max(0.0, min(1.0, confidence))
