"""Regression tests for upright box/cylinder recognition and hysteresis."""

import math

import numpy as np
import pytest

from triago_perception.primitive_shapes import (
    SHAPE_BOX,
    SHAPE_CYLINDER,
    SHAPE_UNKNOWN,
    ShapeHysteresisState,
    assign_points_to_oriented_boxes,
    crop_points_to_oriented_box,
    fit_upright_primitives,
    select_candidate,
    update_shape_hysteresis,
)


_RNG = np.random.default_rng(42)


def _cylinder_points(radius=0.05, height=0.12, count=1800):
    """Generate a visible half-cylinder side plus a noisy complete top disk."""

    theta = _RNG.uniform(-0.5 * math.pi, 0.5 * math.pi, count)
    z = _RNG.uniform(-0.5 * height, 0.5 * height, count)
    side = np.column_stack(
        (radius * np.cos(theta), radius * np.sin(theta), z)
    )
    side += _RNG.normal(0.0, 0.001, side.shape)

    top_count = count // 4
    radial = radius * np.sqrt(_RNG.random(top_count))
    top_theta = _RNG.uniform(0.0, 2.0 * math.pi, top_count)
    top = np.column_stack(
        (
            radial * np.cos(top_theta),
            radial * np.sin(top_theta),
            np.full(top_count, 0.5 * height),
        )
    )
    top += _RNG.normal(0.0, 0.001, top.shape)
    return np.vstack((side, top))


def _box_points(length=0.12, width=0.06, height=0.10, count=1800):
    """Generate two visible vertical box faces plus a noisy complete top face."""

    z = _RNG.uniform(-0.5 * height, 0.5 * height, count)
    first_face = _RNG.random(count) < 0.5
    x = np.where(
        first_face,
        0.5 * length,
        _RNG.uniform(-0.5 * length, 0.5 * length, count),
    )
    y = np.where(
        first_face,
        _RNG.uniform(-0.5 * width, 0.5 * width, count),
        0.5 * width,
    )
    side = np.column_stack((x, y, z))
    side += _RNG.normal(0.0, 0.001, side.shape)

    top_count = count // 4
    top = np.column_stack(
        (
            _RNG.uniform(-0.5 * length, 0.5 * length, top_count),
            _RNG.uniform(-0.5 * width, 0.5 * width, top_count),
            np.full(top_count, 0.5 * height),
        )
    )
    top += _RNG.normal(0.0, 0.001, top.shape)
    return np.vstack((side, top))


def test_upright_cylinder_uses_circle_and_top_hull_evidence():
    reference = np.asarray([0.11, 0.11, 0.13])
    fit = fit_upright_primitives(
        _cylinder_points(),
        reference_full_dimensions=reference,
    )

    assert fit.cylinder.valid
    assert fit.cylinder.confidence > fit.box.confidence
    assert select_candidate(fit) == SHAPE_CYLINDER
    assert fit.top_circularity > 0.90
    assert fit.top_rectangularity == pytest.approx(math.pi / 4.0, abs=0.10)

    # Classification must not shrink or translate collision geometry from a
    # partial visible arc. The stable OBB remains the geometry reference.
    assert fit.cylinder.center_local == pytest.approx([0.0, 0.0, 0.0])
    assert fit.cylinder.full_dimensions == pytest.approx(reference)


def test_elongated_box_is_selected():
    reference = np.asarray([0.13, 0.07, 0.11])
    fit = fit_upright_primitives(
        _box_points(),
        reference_full_dimensions=reference,
    )

    assert fit.box.valid
    assert fit.box.confidence > fit.cylinder.confidence
    assert select_candidate(fit) == SHAPE_BOX
    assert fit.top_rectangularity > 0.90
    assert fit.box.center_local == pytest.approx([0.0, 0.0, 0.0])
    assert fit.box.full_dimensions == pytest.approx(reference)


def test_square_box_is_not_forced_to_cylinder():
    fit = fit_upright_primitives(
        _box_points(length=0.08, width=0.08),
        reference_full_dimensions=[0.09, 0.09, 0.11],
    )

    assert fit.top_rectangularity > 0.90
    assert select_candidate(fit) == SHAPE_BOX


def test_sparse_cluster_remains_unknown():
    fit = fit_upright_primitives(
        _cylinder_points(count=12),
        reference_full_dimensions=[0.11, 0.11, 0.13],
    )

    assert select_candidate(fit) == SHAPE_UNKNOWN
    assert fit.point_count < 20


def test_oriented_box_crop_returns_local_points():
    angle = math.radians(35.0)
    rotation = np.asarray(
        [
            [math.cos(angle), -math.sin(angle), 0.0],
            [math.sin(angle), math.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    local = np.asarray([[0.02, -0.01, 0.03], [-0.03, 0.01, -0.02]])
    center = np.asarray([0.8, -0.2, 0.75])
    world = local @ rotation.T + center
    world = np.vstack((world, np.asarray([[2.0, 2.0, 2.0]])))

    cropped = crop_points_to_oriented_box(
        world,
        center_world=center,
        rotation_world_from_local=rotation,
        full_dimensions=[0.12, 0.08, 0.12],
    )

    assert cropped.shape == (2, 3)
    assert np.sort(cropped, axis=0) == pytest.approx(np.sort(local, axis=0))


def test_overlapping_crops_assign_each_point_to_one_track():
    rotation = np.eye(3)
    points = np.asarray(
        [
            [-0.04, 0.0, 0.0],
            [-0.01, 0.0, 0.0],
            [0.01, 0.0, 0.0],
            [0.04, 0.0, 0.0],
        ]
    )
    assignments = assign_points_to_oriented_boxes(
        points,
        boxes=[
            (10, [-0.03, 0.0, 0.0], rotation, [0.08, 0.08, 0.08]),
            (11, [0.03, 0.0, 0.0], rotation, [0.08, 0.08, 0.08]),
        ],
    )

    assert assignments[10].shape[0] == 2
    assert assignments[11].shape[0] == 2
    assert assignments[10].shape[0] + assignments[11].shape[0] == points.shape[0]


def test_hysteresis_requires_confirmation_and_resists_one_frame_flip():
    state = ShapeHysteresisState()

    assert update_shape_hysteresis(state, SHAPE_CYLINDER, 2, 3, 3) == SHAPE_UNKNOWN
    assert update_shape_hysteresis(state, SHAPE_CYLINDER, 2, 3, 3) == SHAPE_CYLINDER
    assert update_shape_hysteresis(state, SHAPE_BOX, 2, 3, 3) == SHAPE_CYLINDER
    assert update_shape_hysteresis(state, SHAPE_CYLINDER, 2, 3, 3) == SHAPE_CYLINDER


def test_hysteresis_switches_after_persistent_new_evidence():
    state = ShapeHysteresisState(committed_shape=SHAPE_BOX)

    assert update_shape_hysteresis(state, SHAPE_CYLINDER, 2, 3, 3) == SHAPE_BOX
    assert update_shape_hysteresis(state, SHAPE_CYLINDER, 2, 3, 3) == SHAPE_BOX
    assert update_shape_hysteresis(state, SHAPE_CYLINDER, 2, 3, 3) == SHAPE_CYLINDER


def test_unknown_evidence_eventually_clears_wrong_committed_shape():
    state = ShapeHysteresisState(committed_shape=SHAPE_CYLINDER)

    assert update_shape_hysteresis(state, SHAPE_UNKNOWN, 2, 3, 3) == SHAPE_CYLINDER
    assert update_shape_hysteresis(state, SHAPE_UNKNOWN, 2, 3, 3) == SHAPE_CYLINDER
    assert update_shape_hysteresis(state, SHAPE_UNKNOWN, 2, 3, 3) == SHAPE_UNKNOWN
