"""Tests for display-independent perception debug geometry helpers."""

import math

import numpy as np
import pytest

from triago_perception.debug_plotting import (
    projected_half_extent_xy,
    quaternion_to_yaw_xyzw,
    rotated_rectangle_xy,
    stable_subsample,
    track_id_from_namespace,
)


def test_track_id_supports_internal_and_canonical_namespaces():
    assert track_id_from_namespace("target_15", 15) == 15
    assert track_id_from_namespace("obstacle_22", 22) == 22
    assert track_id_from_namespace("object_7", 7) == 7
    assert track_id_from_namespace("table_bbox", 0) is None
    assert track_id_from_namespace("debug_outline", 7) is None


def test_quaternion_to_yaw_normalizes_input():
    yaw = quaternion_to_yaw_xyzw([0.0, 0.0, 2.0, 2.0])
    assert yaw == pytest.approx(math.pi / 2.0)


def test_rotated_rectangle_and_projection_are_consistent():
    corners = rotated_rectangle_xy([1.0, 2.0], [2.0, 1.0], math.pi / 2.0)
    assert corners.shape == (5, 2)
    assert corners[0] == pytest.approx([1.5, 1.0])
    assert corners[-1] == pytest.approx(corners[0])

    assert projected_half_extent_xy([2.0, 1.0], math.pi / 2.0, 0) == pytest.approx(
        0.5
    )
    assert projected_half_extent_xy([2.0, 1.0], math.pi / 2.0, 1) == pytest.approx(
        1.0
    )


def test_stable_subsample_is_deterministic_and_keeps_endpoints():
    points = np.arange(60, dtype=float).reshape((20, 3))
    first = stable_subsample(points, 5)
    second = stable_subsample(points, 5)

    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first[0], points[0])
    np.testing.assert_array_equal(first[-1], points[-1])


def test_helper_validation_rejects_bad_input():
    with pytest.raises(ValueError):
        quaternion_to_yaw_xyzw([0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        rotated_rectangle_xy([0.0, 0.0], [-1.0, 1.0], 0.0)
    with pytest.raises(ValueError):
        projected_half_extent_xy([1.0, 1.0], 0.0, 2)
    with pytest.raises(ValueError):
        stable_subsample(np.zeros((4, 3)), 0)
