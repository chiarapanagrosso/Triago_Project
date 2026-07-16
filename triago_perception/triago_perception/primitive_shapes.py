"""Pure upright box/cylinder classification with conservative geometry.

This module intentionally has no ROS dependencies.  The runtime adapter and unit
suite therefore execute exactly the same association, scoring and hysteresis
rules.

The important safety boundary is that classification and geometry estimation are
separate concerns:

* the persistent tracked OBB remains the conservative pose/dimension reference;
* partial RGB-D points are used only to decide BOX, CYLINDER or UNKNOWN;
* no primitive fit is allowed to shrink or translate collision geometry;
* UNKNOWN evidence eventually clears a previously committed shape.

Two complementary cues are evaluated for each upright target:

1. middle-height points are compared with rectangle faces and a circular side;
2. upper-band points are summarized by convex-hull circularity and rectangularity.

A box and cylinder can both explain a short visible arc.  Requiring agreement
between side and top-surface evidence makes the decision much less sensitive to
viewpoint and partial occlusion.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi
from typing import Iterable, Sequence

import numpy as np

# Numeric values intentionally match triago_perception_msgs/PerceivedObject.
SHAPE_BOX = 0
SHAPE_CYLINDER = 1
SHAPE_SPHERE = 2
SHAPE_UNKNOWN = 3

_EPS = 1.0e-9


@dataclass(frozen=True)
class PrimitiveHypothesis:
    """One shape-specific explanation of a tracked object's visible points."""

    shape: int
    # Geometry stays centered in the tracked OBB.  The classifier does not move
    # collision objects from partial observations.
    center_local: np.ndarray
    # Full dimensions use the stable tracked OBB dimensions.  For cylinders the
    # two horizontal extents are conservatively collapsed to one diameter.
    full_dimensions: np.ndarray
    fit_rms: float
    inlier_ratio: float
    confidence: float
    valid: bool


@dataclass(frozen=True)
class PrimitiveFit:
    """Box/cylinder hypotheses plus metrics useful for runtime diagnostics."""

    box: PrimitiveHypothesis
    cylinder: PrimitiveHypothesis
    candidate_shape: int
    candidate_confidence: float
    score_margin: float

    point_count: int
    side_point_count: int
    top_point_count: int
    top_circularity: float
    top_rectangularity: float
    reference_xy_aspect: float


@dataclass
class ShapeHysteresisState:
    """Per-track memory used to resist flicker and clear stale decisions."""

    committed_shape: int = SHAPE_UNKNOWN
    pending_shape: int = SHAPE_UNKNOWN
    pending_frames: int = 0
    unknown_frames: int = 0


def _points(points: Iterable[Sequence[float]]) -> np.ndarray:
    """Return finite points as an ``N x 3`` floating-point array."""

    value = np.asarray(points, dtype=float)
    if value.ndim != 2 or value.shape[1] != 3:
        raise ValueError("points must be an N x 3 array")
    return value[np.all(np.isfinite(value), axis=1)]


def crop_points_to_oriented_box(
    points_world: Iterable[Sequence[float]],
    center_world: Sequence[float],
    rotation_world_from_local: Iterable[Sequence[float]],
    full_dimensions: Sequence[float],
    padding_m: float = 0.0,
) -> np.ndarray:
    """Return points inside one OBB, expressed in that OBB's local frame.

    ``rotation_world_from_local`` stores local axes as matrix columns.  For
    row-vector points the world-to-local transform is ``(point-center) @ R``.
    """

    points = _points(points_world)
    center = np.asarray(center_world, dtype=float)
    rotation = np.asarray(rotation_world_from_local, dtype=float)
    dimensions = np.asarray(full_dimensions, dtype=float)
    if center.shape != (3,) or rotation.shape != (3, 3) or dimensions.shape != (3,):
        raise ValueError("invalid oriented-box geometry")
    if np.any(dimensions <= 0.0) or padding_m < 0.0:
        raise ValueError("box dimensions must be positive and padding non-negative")

    local = (points - center) @ rotation
    half = 0.5 * dimensions + float(padding_m)
    return local[np.all(np.abs(local) <= half, axis=1)]


def assign_points_to_oriented_boxes(
    points_world: Iterable[Sequence[float]],
    boxes: Sequence[tuple[int, Sequence[float], np.ndarray, Sequence[float]]],
    padding_m: float = 0.0,
) -> dict[int, np.ndarray]:
    """Assign every point to at most one overlapping OBB.

    Independent crops let nearby objects share the same depth points.  That can
    make two tracks receive almost identical shape evidence.  This routine uses
    the normalized squared local distance as a deterministic ownership cost and
    assigns each point only to the best containing box.

    Each box tuple is ``(track_id, center_world, rotation_world_from_local,
    full_dimensions)``.  Returned points are expressed in the winning box frame.
    """

    points = _points(points_world)
    if padding_m < 0.0:
        raise ValueError("padding_m must be non-negative")

    result = {int(track_id): np.empty((0, 3), dtype=float) for track_id, *_ in boxes}
    if points.shape[0] == 0 or not boxes:
        return result

    best_cost = np.full(points.shape[0], np.inf, dtype=float)
    best_track = np.full(points.shape[0], -1, dtype=int)
    local_by_track: dict[int, np.ndarray] = {}

    for track_id_raw, center_raw, rotation_raw, dimensions_raw in boxes:
        track_id = int(track_id_raw)
        center = np.asarray(center_raw, dtype=float)
        rotation = np.asarray(rotation_raw, dtype=float)
        dimensions = np.asarray(dimensions_raw, dtype=float)
        if center.shape != (3,) or rotation.shape != (3, 3) or dimensions.shape != (3,):
            raise ValueError("invalid oriented-box geometry")
        if np.any(dimensions <= 0.0):
            raise ValueError("box dimensions must be positive")

        local = (points - center) @ rotation
        half = 0.5 * dimensions + float(padding_m)
        inside = np.all(np.abs(local) <= half, axis=1)
        # Normalization prevents a large OBB from winning only because its metric
        # is expressed in larger absolute units.
        normalized_cost = np.sum((local / np.maximum(half, _EPS)) ** 2, axis=1)
        take = inside & (normalized_cost < best_cost)
        best_cost[take] = normalized_cost[take]
        best_track[take] = track_id
        local_by_track[track_id] = local

    for track_id, local in local_by_track.items():
        result[track_id] = local[best_track == track_id]
    return result


def _trimmed_rms(residuals: np.ndarray, upper_percentile: float = 90.0) -> float:
    """Return RMS after capping the largest residual tail."""

    if residuals.size == 0:
        return float("inf")
    cap = float(np.percentile(residuals, upper_percentile))
    bounded = np.minimum(residuals, cap)
    return float(np.sqrt(np.mean(bounded * bounded)))


def _circle_fit(points_xy: np.ndarray):
    """Fit ``(x-cx)^2 + (y-cy)^2 = r^2`` by linear least squares."""

    if points_xy.shape[0] < 3:
        return None
    matrix = np.column_stack(
        (2.0 * points_xy[:, 0], 2.0 * points_xy[:, 1], np.ones(points_xy.shape[0]))
    )
    rhs = np.sum(points_xy * points_xy, axis=1)
    solution, _, rank, _ = np.linalg.lstsq(matrix, rhs, rcond=None)
    if rank < 3:
        return None

    center = solution[:2]
    radius_squared = float(solution[2] + np.dot(center, center))
    if not np.isfinite(radius_squared) or radius_squared <= _EPS:
        return None
    radius = float(np.sqrt(radius_squared))
    residuals = np.abs(np.linalg.norm(points_xy - center, axis=1) - radius)
    return center, radius, residuals


def _convex_hull(points_xy: np.ndarray) -> np.ndarray:
    """Compute a deterministic counter-clockwise 2D convex hull."""

    unique = np.unique(np.asarray(points_xy, dtype=float), axis=0)
    if unique.ndim != 2 or unique.shape[1] != 2 or unique.shape[0] < 3:
        raise ValueError("convex hull requires three 2D points")

    ordered = sorted((float(point[0]), float(point[1])) for point in unique)

    def cross(origin, first, second) -> float:
        return (
            (first[0] - origin[0]) * (second[1] - origin[1])
            - (first[1] - origin[1]) * (second[0] - origin[0])
        )

    lower = []
    for point in ordered:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= _EPS:
            lower.pop()
        lower.append(point)

    upper = []
    for point in reversed(ordered):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= _EPS:
            upper.pop()
        upper.append(point)

    hull = np.asarray(lower[:-1] + upper[:-1], dtype=float)
    if hull.shape[0] < 3:
        raise ValueError("convex hull is degenerate")
    return hull


def _top_shape_metrics(points_xy: np.ndarray) -> tuple[float, float]:
    """Return polygon circularity and minimum-rectangle occupancy.

    Circularity is ``4*pi*area/perimeter^2``.  Rectangularity is hull area divided
    by the area of its minimum-area enclosing rectangle.  Ideal values are:

    * disk: circularity ~= 1, rectangularity ~= pi/4;
    * rectangle: rectangularity ~= 1, lower circularity.
    """

    hull = _convex_hull(points_xy)
    x_values = hull[:, 0]
    y_values = hull[:, 1]
    area = 0.5 * abs(
        float(
            np.dot(x_values, np.roll(y_values, -1))
            - np.dot(y_values, np.roll(x_values, -1))
        )
    )
    perimeter = float(
        np.sum(np.linalg.norm(hull - np.roll(hull, -1, axis=0), axis=1))
    )
    if area <= _EPS or perimeter <= _EPS:
        raise ValueError("top hull has zero area or perimeter")

    minimum_rectangle_area = float("inf")
    for index in range(hull.shape[0]):
        edge = hull[(index + 1) % hull.shape[0]] - hull[index]
        edge_norm = float(np.linalg.norm(edge))
        if edge_norm <= _EPS:
            continue
        axis_u = edge / edge_norm
        axis_v = np.asarray([-axis_u[1], axis_u[0]], dtype=float)
        rectangle_area = float(np.ptp(hull @ axis_u) * np.ptp(hull @ axis_v))
        minimum_rectangle_area = min(minimum_rectangle_area, rectangle_area)

    circularity = 4.0 * pi * area / max(perimeter * perimeter, _EPS)
    rectangularity = area / max(minimum_rectangle_area, _EPS)
    return (
        float(np.clip(circularity, 0.0, 1.0)),
        float(np.clip(rectangularity, 0.0, 1.0)),
    )


def _invalid_fit(point_count: int = 0) -> PrimitiveFit:
    invalid = PrimitiveHypothesis(
        shape=SHAPE_UNKNOWN,
        center_local=np.zeros(3),
        full_dimensions=np.zeros(3),
        fit_rms=-1.0,
        inlier_ratio=0.0,
        confidence=0.0,
        valid=False,
    )
    return PrimitiveFit(
        box=invalid,
        cylinder=invalid,
        candidate_shape=SHAPE_UNKNOWN,
        candidate_confidence=0.0,
        score_margin=0.0,
        point_count=int(point_count),
        side_point_count=0,
        top_point_count=0,
        top_circularity=0.0,
        top_rectangularity=0.0,
        reference_xy_aspect=float("inf"),
    )


def fit_upright_primitives(
    points_local: Iterable[Sequence[float]],
    reference_full_dimensions: Sequence[float],
    trim_percentile: float = 1.0,
    side_band_fraction: float = 0.15,
    top_band_fraction: float = 0.12,
    max_cylinder_xy_aspect: float = 1.35,
) -> PrimitiveFit:
    """Score upright BOX and CYLINDER models without changing tracked geometry."""

    points = _points(points_local)
    reference = np.asarray(reference_full_dimensions, dtype=float)
    if (
        points.shape[0] < 20
        or reference.shape != (3,)
        or not np.all(np.isfinite(reference))
        or np.any(reference <= 0.005)
    ):
        return _invalid_fit(points.shape[0])
    if not 0.0 <= trim_percentile < 25.0:
        raise ValueError("trim_percentile must be in [0, 25)")
    if not 0.0 <= side_band_fraction < 0.5:
        raise ValueError("side_band_fraction must be in [0, 0.5)")
    if not 0.0 < top_band_fraction < 0.5:
        raise ValueError("top_band_fraction must be in (0, 0.5)")

    z_low, z_high = np.percentile(
        points[:, 2], [trim_percentile, 100.0 - trim_percentile]
    )
    visible_height = float(z_high - z_low)
    if visible_height <= 0.005:
        return _invalid_fit(points.shape[0])

    low_side = z_low + side_band_fraction * visible_height
    high_side = z_high - side_band_fraction * visible_height
    side_points = points[(points[:, 2] >= low_side) & (points[:, 2] <= high_side)]
    if side_points.shape[0] < max(20, points.shape[0] // 10):
        side_points = points

    top_points = points[points[:, 2] >= z_high - top_band_fraction * visible_height]
    # Remove isolated top-band XY tails before computing a convex hull.  The crop
    # already limits points to the tracked OBB; this small trim handles depth
    # speckles without inventing a new object extent.
    if top_points.shape[0] >= 20 and trim_percentile > 0.0:
        x_low, x_high = np.percentile(
            top_points[:, 0], [trim_percentile, 100.0 - trim_percentile]
        )
        y_low, y_high = np.percentile(
            top_points[:, 1], [trim_percentile, 100.0 - trim_percentile]
        )
        trimmed_top = top_points[
            (top_points[:, 0] >= x_low)
            & (top_points[:, 0] <= x_high)
            & (top_points[:, 1] >= y_low)
            & (top_points[:, 1] <= y_high)
        ]
        if trimmed_top.shape[0] >= 10:
            top_points = trimmed_top

    top_circularity = 0.0
    top_rectangularity = 0.0
    if top_points.shape[0] >= 10:
        try:
            top_circularity, top_rectangularity = _top_shape_metrics(
                top_points[:, :2]
            )
        except ValueError:
            # Side evidence remains usable when the top slice is degenerate.
            pass

    reference_aspect = float(
        np.max(reference[:2]) / max(np.min(reference[:2]), _EPS)
    )

    # BOX side evidence is measured against the stable tracked OBB boundary, not
    # extents recomputed from the same partial point set.  This removes the old
    # self-fulfilling fit where almost any cloud produced a low box residual.
    half_x = 0.5 * float(reference[0])
    half_y = 0.5 * float(reference[1])
    rectangle_residuals = np.minimum(
        np.abs(np.abs(side_points[:, 0]) - half_x),
        np.abs(np.abs(side_points[:, 1]) - half_y),
    )
    box_rms = _trimmed_rms(rectangle_residuals)
    box_threshold = max(0.005, 0.08 * float(np.min(reference[:2])))
    box_inlier_ratio = float(np.mean(rectangle_residuals <= box_threshold))
    box_scale = max(0.004, 0.06 * float(np.min(reference[:2])))
    box_side_score = float(
        np.exp(-box_rms / box_scale) * (0.35 + 0.65 * box_inlier_ratio)
    )
    box_rectangle_score = float(
        np.clip((top_rectangularity - 0.84) / 0.14, 0.0, 1.0)
    )
    box_non_circular_score = 1.0 - float(
        np.clip((top_circularity - 0.80) / 0.15, 0.0, 1.0)
    )
    box_confidence = float(
        np.clip(
            0.45 * box_side_score
            + 0.40 * box_rectangle_score
            + 0.15 * box_non_circular_score,
            0.0,
            1.0,
        )
    )
    box = PrimitiveHypothesis(
        shape=SHAPE_BOX,
        center_local=np.zeros(3),
        full_dimensions=reference.copy(),
        fit_rms=box_rms,
        inlier_ratio=box_inlier_ratio,
        confidence=box_confidence,
        valid=True,
    )

    cylinder = _invalid_fit().cylinder
    circle = _circle_fit(side_points[:, :2])
    if circle is not None:
        circle_center, radius, radial_residuals = circle
        expected_diameter = float(np.mean(reference[:2]))
        diameter_ratio = (2.0 * radius) / max(expected_diameter, _EPS)
        center_offset = float(np.linalg.norm(circle_center))

        if (
            radius > 0.005
            and reference_aspect <= max_cylinder_xy_aspect
            and 0.65 <= diameter_ratio <= 1.35
            and center_offset <= 0.35 * float(np.mean(reference[:2]))
        ):
            cylinder_rms = _trimmed_rms(radial_residuals)
            cylinder_threshold = max(0.005, 0.08 * radius)
            cylinder_inlier_ratio = float(
                np.mean(radial_residuals <= cylinder_threshold)
            )
            cylinder_scale = max(0.004, 0.08 * radius)
            cylinder_side_score = float(
                np.exp(-cylinder_rms / cylinder_scale)
                * (0.35 + 0.65 * cylinder_inlier_ratio)
            )
            cylinder_circularity_score = float(
                np.clip((top_circularity - 0.82) / 0.14, 0.0, 1.0)
            )
            cylinder_rectangle_score = float(
                np.exp(-((top_rectangularity - pi / 4.0) / 0.10) ** 2)
            )
            cylinder_aspect_score = float(
                np.exp(-((reference_aspect - 1.0) / 0.25) ** 2)
            )
            cylinder_center_score = float(
                np.exp(
                    -(
                        center_offset
                        / max(0.25 * float(np.mean(reference[:2])), 0.005)
                    )
                    ** 2
                )
            )
            cylinder_confidence = float(
                np.clip(
                    0.40 * cylinder_side_score
                    + 0.35 * cylinder_circularity_score
                    + 0.10 * cylinder_rectangle_score
                    + 0.10 * cylinder_aspect_score
                    + 0.05 * cylinder_center_score,
                    0.0,
                    1.0,
                )
            )
            conservative_diameter = float(np.max(reference[:2]))
            cylinder = PrimitiveHypothesis(
                shape=SHAPE_CYLINDER,
                center_local=np.zeros(3),
                full_dimensions=np.asarray(
                    [conservative_diameter, conservative_diameter, reference[2]],
                    dtype=float,
                ),
                fit_rms=cylinder_rms,
                inlier_ratio=cylinder_inlier_ratio,
                confidence=cylinder_confidence,
                valid=True,
            )

    scores = {
        SHAPE_BOX: box.confidence if box.valid else 0.0,
        SHAPE_CYLINDER: cylinder.confidence if cylinder.valid else 0.0,
    }
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    candidate_shape, candidate_confidence = ordered[0]
    score_margin = float(candidate_confidence - ordered[1][1])

    return PrimitiveFit(
        box=box,
        cylinder=cylinder,
        candidate_shape=candidate_shape,
        candidate_confidence=float(candidate_confidence),
        score_margin=score_margin,
        point_count=int(points.shape[0]),
        side_point_count=int(side_points.shape[0]),
        top_point_count=int(top_points.shape[0]),
        top_circularity=float(top_circularity),
        top_rectangularity=float(top_rectangularity),
        reference_xy_aspect=reference_aspect,
    )


def select_candidate(
    fit: PrimitiveFit,
    min_confidence: float = 0.50,
    min_score_margin: float = 0.08,
) -> int:
    """Return BOX/CYLINDER only when the evidence is sufficiently decisive."""

    if fit.candidate_confidence < min_confidence or fit.score_margin < min_score_margin:
        return SHAPE_UNKNOWN
    return fit.candidate_shape


def update_shape_hysteresis(
    state: ShapeHysteresisState,
    observed_shape: int,
    confirmation_frames: int = 2,
    switch_frames: int = 3,
    unknown_reset_frames: int = 3,
) -> int:
    """Commit persistent evidence and clear stale shapes after UNKNOWN frames."""

    if confirmation_frames < 1 or switch_frames < 1 or unknown_reset_frames < 1:
        raise ValueError("hysteresis frame counts must be positive")

    if observed_shape == SHAPE_UNKNOWN:
        state.pending_shape = SHAPE_UNKNOWN
        state.pending_frames = 0
        state.unknown_frames += 1
        if state.unknown_frames >= unknown_reset_frames:
            state.committed_shape = SHAPE_UNKNOWN
        return state.committed_shape

    state.unknown_frames = 0
    required = confirmation_frames if state.committed_shape == SHAPE_UNKNOWN else switch_frames
    if observed_shape == state.committed_shape:
        state.pending_shape = SHAPE_UNKNOWN
        state.pending_frames = 0
        return state.committed_shape

    if observed_shape != state.pending_shape:
        state.pending_shape = observed_shape
        state.pending_frames = 1
    else:
        state.pending_frames += 1

    if state.pending_frames >= required:
        state.committed_shape = observed_shape
        state.pending_shape = SHAPE_UNKNOWN
        state.pending_frames = 0
    return state.committed_shape
