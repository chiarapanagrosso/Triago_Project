"""Unit tests for robust support-surface footprint fitting."""

import math

import numpy as np
import pytest

from triago_perception.table_footprint import (
    fit_table_footprint,
    minimum_area_rectangle,
    quaternion_to_rotation_matrix,
    robust_minimum_area_rectangle,
    rotation_matrix_to_quaternion,
)


def _rectangle_points(length, width, angle_rad=0.0, center=(0.0, 0.0), count=41):
    """Return a dense rectangular grid transformed by a planar rigid pose."""

    xs = np.linspace(-0.5 * length, 0.5 * length, count)
    ys = np.linspace(-0.5 * width, 0.5 * width, count)
    boundary = []
    for x in xs:
        boundary.append((x, ys[0]))
        boundary.append((x, ys[-1]))
    for y in ys[1:-1]:
        boundary.append((xs[0], y))
        boundary.append((xs[-1], y))

    points = np.asarray(boundary, dtype=float)
    rotation = np.asarray(
        [
            [math.cos(angle_rad), -math.sin(angle_rad)],
            [math.sin(angle_rad), math.cos(angle_rad)],
        ],
        dtype=float,
    )
    return points @ rotation.T + np.asarray(center, dtype=float)


def test_minimum_area_rectangle_recovers_rotated_dimensions():
    points = _rectangle_points(1.20, 0.70, angle_rad=math.radians(31.0), center=(0.4, -0.2))

    rectangle = minimum_area_rectangle(points)
    extents = sorted([2.0 * rectangle.half_extent_u, 2.0 * rectangle.half_extent_v])

    assert extents == pytest.approx([0.70, 1.20], abs=1.0e-6)
    assert rectangle.center == pytest.approx([0.4, -0.2], abs=1.0e-6)
    assert rectangle.area == pytest.approx(0.84, abs=1.0e-6)


def test_robust_rectangle_rejects_isolated_boundary_outlier():
    points = _rectangle_points(1.00, 0.50, angle_rad=math.radians(-18.0), count=101)
    points = np.vstack([points, np.asarray([[4.0, 4.0]])])

    rectangle, retained_count = robust_minimum_area_rectangle(
        points,
        trim_percentile=1.0,
        outward_margin=0.0,
    )
    extents = sorted([2.0 * rectangle.half_extent_u, 2.0 * rectangle.half_extent_v])

    assert retained_count < points.shape[0]
    assert extents == pytest.approx([0.50, 1.00], abs=0.03)


def test_outward_margin_is_applied_after_fitting():
    points = _rectangle_points(1.00, 0.50)

    rectangle, _ = robust_minimum_area_rectangle(
        points,
        trim_percentile=0.0,
        outward_margin=0.02,
    )
    extents = sorted([2.0 * rectangle.half_extent_u, 2.0 * rectangle.half_extent_v])

    # Padding is applied on both sides, so full dimensions grow by 0.04 m.
    assert extents == pytest.approx([0.54, 1.04], abs=1.0e-6)


def test_three_dimensional_fit_uses_support_plane_and_reference_axis():
    normal = np.asarray([0.10, -0.20, 0.974679434], dtype=float)
    normal /= np.linalg.norm(normal)
    reference_u = np.asarray([1.0, 0.0, 0.0], dtype=float)
    reference_u -= np.dot(reference_u, normal) * normal
    reference_u /= np.linalg.norm(reference_u)
    reference_v = np.cross(normal, reference_u)
    origin = np.asarray([0.8, -0.1, 0.75], dtype=float)

    planar = _rectangle_points(1.10, 0.60, angle_rad=math.radians(24.0), center=(0.07, -0.03))
    points_xyz = (
        origin
        + planar[:, 0, None] * reference_u
        + planar[:, 1, None] * reference_v
    )

    footprint = fit_table_footprint(
        points_xyz,
        plane_origin=origin,
        plane_normal=normal,
        reference_u=reference_u,
        trim_percentile=0.0,
    )

    assert np.dot(footprint.axis_u, footprint.axis_v) == pytest.approx(0.0, abs=1.0e-7)
    assert np.dot(footprint.axis_u, footprint.normal) == pytest.approx(0.0, abs=1.0e-7)
    assert np.cross(footprint.axis_u, footprint.axis_v) == pytest.approx(normal, abs=1.0e-7)
    assert np.dot(footprint.center - origin, normal) == pytest.approx(0.0, abs=1.0e-7)
    extents = sorted([2.0 * footprint.half_extent_u, 2.0 * footprint.half_extent_v])
    assert extents == pytest.approx([0.60, 1.10], abs=1.0e-6)


def test_quaternion_rotation_round_trip():
    angle = math.radians(37.0)
    rotation = np.asarray(
        [
            [math.cos(angle), -math.sin(angle), 0.0],
            [math.sin(angle), math.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )

    quaternion = rotation_matrix_to_quaternion(rotation)
    reconstructed = quaternion_to_rotation_matrix(quaternion)

    assert quaternion[3] >= 0.0
    assert reconstructed == pytest.approx(rotation, abs=1.0e-7)


def test_degenerate_points_are_rejected():
    with pytest.raises(ValueError):
        minimum_area_rectangle([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
