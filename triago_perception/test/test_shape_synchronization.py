"""Regression tests for object-shape frame synchronization."""

import pytest

from triago_perception.shape_synchronization import (
    plan_synchronization_maintenance,
)


def _plan(clouds, boxes, scenes, now=20.0, timeout=10.0):
    """Build a maintenance plan from compact timestamp->arrival mappings."""

    return plan_synchronization_maintenance(
        cloud_arrivals=clouds,
        box_arrivals=boxes,
        scene_arrivals=scenes,
        now_wall_s=now,
        incomplete_timeout_wall_s=timeout,
    )


def test_complete_exact_timestamp_frame_is_never_rejected_for_wall_age():
    """A coherent triple remains processable even after long pipeline latency."""

    plan = _plan(
        clouds={100: 1.0},
        boxes={100: 2.0},
        scenes={100: 3.0},
        now=100.0,
        timeout=10.0,
    )

    assert plan.complete_keys == {100}
    assert not plan.fallback_keys
    assert not plan.drop_keys


def test_recent_incomplete_frame_remains_buffered():
    """A missing stream is allowed to arrive during the configured timeout."""

    plan = _plan(
        clouds={},
        boxes={101: 15.0},
        scenes={101: 16.0},
        now=20.0,
        timeout=10.0,
    )

    assert not plan.complete_keys
    assert not plan.fallback_keys
    assert not plan.drop_keys


def test_boxes_and_scene_without_cloud_eventually_publish_fallback():
    """A coherent UNKNOWN-OBB fallback is possible when only cloud is missing."""

    plan = _plan(
        clouds={},
        boxes={102: 1.0},
        scenes={102: 2.0},
        now=20.0,
        timeout=10.0,
    )

    assert plan.fallback_keys == {102}
    assert not plan.drop_keys


def test_single_stream_timeout_is_dropped_without_publishing():
    """A lone input cannot form a coherent marker/scene output."""

    plan = _plan(
        clouds={103: 1.0},
        boxes={},
        scenes={},
        now=20.0,
        timeout=10.0,
    )

    assert plan.drop_keys == {103}
    assert not plan.fallback_keys


def test_complete_frame_takes_precedence_over_old_arrival_times():
    """Timeout maintenance must not race and discard a newly completed triple."""

    plan = _plan(
        clouds={104: 1.0, 105: 1.0},
        boxes={104: 2.0, 105: 2.0},
        scenes={104: 19.9},
        now=20.0,
        timeout=10.0,
    )

    assert plan.complete_keys == {104}
    assert plan.drop_keys == {105}
    assert not plan.fallback_keys


def test_non_positive_timeout_is_rejected():
    with pytest.raises(ValueError):
        _plan({}, {}, {}, timeout=0.0)
