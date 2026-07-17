"""Tests for conservative object OBB correction."""

import math

import numpy as np
import pytest

from triago_perception.object_geometry import (
    UprightObb,
    assign_points_to_nearest_centers,
    containment_ratio,
    fit_conservative_upright_obb,
    oriented_box_corners,
)


def _rotation(yaw_rad):
    return np.asarray(
        [
            [math.cos(yaw_rad), -math.sin(yaw_rad), 0.0],
            [math.sin(yaw_rad), math.cos(yaw_rad), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def _box_surface_points(center, rotation, dimensions, count=800):
    rng = np.random.default_rng(44)
    half = 0.5 * np.asarray(dimensions, dtype=float)
    local = []
    for _ in range(count):
        face = int(rng.integers(0, 5))
        point = rng.uniform(-half, half)
        if face == 0:
            point[0] = half[0]
        elif face == 1:
            point[0] = -half[0]
        elif face == 2:
            point[1] = half[1]
        elif face == 3:
            point[1] = -half[1]
        else:
            point[2] = half[2]
        local.append(point)
    return np.asarray(local) @ rotation.T + np.asarray(center)


def test_nearest_center_assignment_does_not_depend_on_bad_obb():
    points = np.asarray(
        [
            [0.01, 0.00, 0.70],
            [0.03, 0.01, 0.71],
            [0.40, 0.00, 0.70],
            [0.43, -0.01, 0.69],
            [2.00, 2.00, 2.00],
        ]
    )
    assigned = assign_points_to_nearest_centers(
        points,
        {12: [0.0, 0.0, 0.70], 13: [0.4, 0.0, 0.70]},
        max_distance_m=0.12,
    )

    assert assigned[12].shape == (2, 3)
    assert assigned[13].shape == (2, 3)


def test_rotated_cloud_orientation_overrides_bad_prior_and_is_fully_enclosed():
    center = np.asarray([0.8, -0.2, 0.75])
    true_rotation = _rotation(math.radians(31.0))
    points = _box_surface_points(center, true_rotation, [0.10, 0.055, 0.09])

    bad_rotation = _rotation(math.radians(-8.0))
    previous_corners = oriented_box_corners(
        center,
        bad_rotation,
        [0.075, 0.045, 0.085],
    )
    corrected = fit_conservative_upright_obb(
        points,
        previous_corners,
        previous_rotation_world_from_local=bad_rotation,
        outward_margin_m=0.002,
    )

    assert containment_ratio(points, corrected) == pytest.approx(1.0)
    assert containment_ratio(previous_corners, corrected) == pytest.approx(1.0)
    assert corrected.full_dimensions[0] > 0.095 or corrected.full_dimensions[1] > 0.095

    # The old box affects safe extents, but it must not pull the estimated axes away
    # from the real cloud orientation. Account for equivalent U/V representations.
    alignment = max(
        abs(float(np.dot(corrected.rotation_world_from_local[:, 0], true_rotation[:, 0]))),
        abs(float(np.dot(corrected.rotation_world_from_local[:, 0], true_rotation[:, 1]))),
    )
    assert alignment > 0.99


def test_previous_collision_volume_cannot_shrink():
    center = np.asarray([0.5, 0.1, 0.8])
    rotation = _rotation(math.radians(20.0))
    previous_dimensions = np.asarray([0.12, 0.07, 0.11])
    previous_corners = oriented_box_corners(center, rotation, previous_dimensions)

    # Visible points cover only one small camera-facing patch.
    visible = _box_surface_points(center, rotation, [0.05, 0.03, 0.05], count=100)
    corrected = fit_conservative_upright_obb(
        visible,
        previous_corners,
        previous_rotation_world_from_local=rotation,
        outward_margin_m=0.0,
    )

    assert containment_ratio(previous_corners, corrected, tolerance_m=1e-8) == 1.0


def test_equivalent_axis_choice_follows_previous_orientation():
    center = np.asarray([0.7, 0.2, 0.8])
    rotation = _rotation(math.radians(78.0))
    points = _box_surface_points(center, rotation, [0.09, 0.05, 0.08])
    previous_corners = oriented_box_corners(center, rotation, [0.09, 0.05, 0.08])

    corrected = fit_conservative_upright_obb(
        points,
        previous_corners,
        previous_rotation_world_from_local=rotation,
        outward_margin_m=0.001,
    )

    alignment = float(
        np.dot(corrected.rotation_world_from_local[:, 0], rotation[:, 0])
        + np.dot(corrected.rotation_world_from_local[:, 1], rotation[:, 1])
    )
    assert alignment > 1.8


def test_containment_ratio_exposes_underfit():
    center = np.asarray([0.0, 0.0, 0.0])
    rotation = np.eye(3)
    points = np.asarray(
        [
            [-0.06, 0.0, 0.0],
            [0.06, 0.0, 0.0],
            [0.0, -0.04, 0.0],
            [0.0, 0.04, 0.0],
        ]
    )
    underfit = UprightObb(center, rotation, np.asarray([0.08, 0.06, 0.02]))

    assert containment_ratio(points, underfit) == pytest.approx(0.0)
