#!/usr/bin/env python3
"""Unit tests for the pure RGB-D scene contract helpers."""

from triago_perception.scene_contract import (
    ConvergenceGate,
    ConvergenceSettings,
    TrackedSample,
    stable_object_id,
    support_surface_confidence,
)


CONFIRMED = 1


def sample(
    track_id=10,
    confidence=0.9,
    position=(0.5, 0.0, 0.8),
    dimensions=(0.1, 0.1, 0.2),
):
    """Create one confirmed object sample with convenient defaults."""

    return TrackedSample(
        track_id=track_id,
        confidence=confidence,
        lifecycle_state=CONFIRMED,
        position=position,
        dimensions=dimensions,
    )


def settings(**overrides):
    """Build test settings while allowing one rule to be overridden."""

    values = dict(
        confirmed_state=CONFIRMED,
        min_confirmed_objects=1,
        min_object_confidence=0.60,
        max_position_drift_m=0.01,
        max_dimension_drift_m=0.01,
        stable_frames_required=2,
    )
    values.update(overrides)
    return ConvergenceSettings(**values)


def test_stable_object_id_is_role_independent():
    assert stable_object_id(17) == "object_17"


def test_empty_scene_never_converges():
    gate = ConvergenceGate(settings(stable_frames_required=1))

    for _ in range(5):
        result = gate.update([], stale=False)
        assert result.converged is False
        assert result.reason == "insufficient_confirmed_objects"
        assert result.confirmed_object_count == 0


def test_scene_converges_only_after_required_stable_frames():
    gate = ConvergenceGate(settings(stable_frames_required=2))

    # First eligible frame initializes the previous-track snapshot.
    first = gate.update([sample()], stale=False)
    assert first.converged is False
    assert first.reason == "track_set_changed"

    second = gate.update([sample()], stale=False)
    assert second.converged is False
    assert second.stable_frame_count == 1

    third = gate.update([sample()], stale=False)
    assert third.converged is True
    assert third.scene_version == 1
    assert third.stable_frame_count == 2


def test_stale_scene_resets_convergence_history():
    gate = ConvergenceGate(settings(stable_frames_required=1))

    gate.update([sample()], stale=False)
    converged = gate.update([sample()], stale=False)
    assert converged.converged is True

    stale = gate.update([sample()], stale=True)
    assert stale.converged is False
    assert stale.reason == "scene_stale"
    assert stale.stable_frame_count == 0

    # Recovery starts a new temporal sequence rather than immediately
    # restoring the previous converged result.
    recovered = gate.update([sample()], stale=False)
    assert recovered.converged is False
    assert recovered.reason == "track_set_changed"


def test_position_drift_restarts_stable_frame_count():
    gate = ConvergenceGate(settings(stable_frames_required=2))

    gate.update([sample()], stale=False)
    gate.update([sample()], stale=False)

    moved = sample(position=(0.53, 0.0, 0.8))
    result = gate.update([moved], stale=False)
    assert result.converged is False
    assert result.reason == "position_drift"
    assert result.stable_frame_count == 0


def test_minimum_confirmed_object_count_is_enforced():
    gate = ConvergenceGate(settings(min_confirmed_objects=2, stable_frames_required=1))

    one_object = gate.update([sample(track_id=10)], stale=False)
    assert one_object.reason == "insufficient_confirmed_objects"

    two_objects = [sample(track_id=10), sample(track_id=11)]
    initialization = gate.update(two_objects, stale=False)
    assert initialization.reason == "track_set_changed"

    converged = gate.update(two_objects, stale=False)
    assert converged.converged is True


def test_surface_confidence_is_not_unconditionally_one():
    first = support_surface_confidence(
        normal=(0.0, 0.0, 1.0),
        half_extent_u=0.5,
        half_extent_v=0.3,
        current_center=(0.7, 0.0, 0.75),
        current_extents=(0.5, 0.3),
    )
    assert 0.0 < first < 1.0

    stable = support_surface_confidence(
        normal=(0.0, 0.0, 1.0),
        half_extent_u=0.5,
        half_extent_v=0.3,
        current_center=(0.7, 0.0, 0.75),
        current_extents=(0.5, 0.3),
        previous_center=(0.7, 0.0, 0.75),
        previous_extents=(0.5, 0.3),
    )
    assert stable > first
    assert stable == 1.0
