"""Conservative upright object-OBB correction from RGB-D points.

The legacy tracker estimates horizontal orientation with PCA and smooths dimensions
independently.  For near-square objects those two states can become inconsistent:
the retained orientation may describe one local frame while the dimensions were
measured in another.  This module provides ROS-independent helpers used by the
runtime adapter to repair that contract before primitive classification.

Safety policy:

* points are assigned by nearest tracked center, not by a potentially wrong OBB;
* the fitted upright rectangle encloses the visible cloud and the previous OBB;
* no correction may shrink away previously published collision volume;
* equivalent rectangle-axis representations are aligned with temporal history.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np

_EPS = 1.0e-9


@dataclass(frozen=True)
class UprightObb:
    """An upright oriented bounding box expressed in a world frame."""

    center: np.ndarray
    rotation_world_from_local: np.ndarray
    full_dimensions: np.ndarray


def _finite_points(points: Iterable[Sequence[float]]) -> np.ndarray:
    value = np.asarray(points, dtype=float)
    if value.ndim != 2 or value.shape[1] != 3:
        raise ValueError("points must be an N x 3 array")
    return value[np.all(np.isfinite(value), axis=1)]


def assign_points_to_nearest_centers(
    points_world: Iterable[Sequence[float]],
    centers_world: Mapping[int, Sequence[float]],
    max_distance_m: float,
) -> dict[int, np.ndarray]:
    """Assign each point to at most one nearest tracked center.

    This association deliberately does not depend on the incoming OBB orientation or
    dimensions, because those are exactly the quantities being debugged.  The radius
    prevents distant under-table/environment points from being attached to a target.
    """

    points = _finite_points(points_world)
    if max_distance_m <= 0.0:
        raise ValueError("max_distance_m must be positive")

    result = {
        int(track_id): np.empty((0, 3), dtype=float)
        for track_id in centers_world
    }
    if points.shape[0] == 0 or not centers_world:
        return result

    track_ids = np.asarray([int(key) for key in centers_world], dtype=int)
    centers = np.asarray([centers_world[int(key)] for key in track_ids], dtype=float)
    if centers.ndim != 2 or centers.shape[1] != 3 or not np.all(np.isfinite(centers)):
        raise ValueError("centers_world must contain finite 3D centers")

    squared = np.sum((points[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    winner = np.argmin(squared, axis=1)
    winner_distance = np.sqrt(squared[np.arange(points.shape[0]), winner])

    for index, track_id in enumerate(track_ids):
        mask = (winner == index) & (winner_distance <= max_distance_m)
        result[int(track_id)] = points[mask]
    return result


def oriented_box_corners(
    center_world: Sequence[float],
    rotation_world_from_local: Iterable[Sequence[float]],
    full_dimensions: Sequence[float],
) -> np.ndarray:
    """Return the eight world-frame corners of one OBB."""

    center = np.asarray(center_world, dtype=float)
    rotation = np.asarray(rotation_world_from_local, dtype=float)
    dimensions = np.asarray(full_dimensions, dtype=float)
    if center.shape != (3,) or rotation.shape != (3, 3) or dimensions.shape != (3,):
        raise ValueError("invalid oriented-box geometry")
    if not np.all(np.isfinite(center)) or not np.all(np.isfinite(rotation)):
        raise ValueError("oriented-box geometry must be finite")
    if np.any(dimensions <= 0.0) or not np.all(np.isfinite(dimensions)):
        raise ValueError("oriented-box dimensions must be finite and positive")

    half = 0.5 * dimensions
    signs = np.asarray(
        [
            [sx, sy, sz]
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ],
        dtype=float,
    )
    local = signs * half
    return local @ rotation.T + center


def _convex_hull(points_xy: np.ndarray) -> np.ndarray:
    unique = np.unique(np.asarray(points_xy, dtype=float), axis=0)
    if unique.ndim != 2 or unique.shape[1] != 2 or unique.shape[0] < 3:
        raise ValueError("at least three non-collinear XY points are required")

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
        raise ValueError("XY convex hull is degenerate")
    return hull


def _align_equivalent_axes(
    axis_u: np.ndarray,
    axis_v: np.ndarray,
    extent_u: float,
    extent_v: float,
    previous_rotation: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Choose the equivalent rectangle representation nearest temporal history."""

    variants = [
        (axis_u, axis_v, extent_u, extent_v),
        (-axis_u, -axis_v, extent_u, extent_v),
        (axis_v, -axis_u, extent_v, extent_u),
        (-axis_v, axis_u, extent_v, extent_u),
    ]
    if previous_rotation is None:
        # Deterministic sign in the first frame.
        selected = max(variants[:2], key=lambda item: (item[0][0], item[0][1]))
        return selected

    previous = np.asarray(previous_rotation, dtype=float)
    if previous.shape != (3, 3) or not np.all(np.isfinite(previous)):
        raise ValueError("previous_rotation must be a finite 3 x 3 matrix")
    previous_u = previous[:2, 0]
    previous_v = previous[:2, 1]

    return max(
        variants,
        key=lambda item: float(np.dot(item[0], previous_u) + np.dot(item[1], previous_v)),
    )


def fit_conservative_upright_obb(
    visible_points_world: Iterable[Sequence[float]],
    previous_corners_world: Iterable[Sequence[float]],
    *,
    previous_rotation_world_from_local: Iterable[Sequence[float]] | None = None,
    outward_margin_m: float = 0.002,
) -> UprightObb:
    """Fit a minimum-area upright OBB enclosing visible points and prior corners.

    No percentile trimming is performed here: the upstream cloud has already passed
    voxel and statistical-outlier filtering, and this correction exists specifically
    to prevent underfitting.  A small configurable margin is added on every side.
    """

    visible = _finite_points(visible_points_world)
    previous_corners = _finite_points(previous_corners_world)
    if visible.shape[0] < 3:
        raise ValueError("at least three visible points are required")
    if previous_corners.shape[0] != 8:
        raise ValueError("previous_corners_world must contain eight corners")
    if outward_margin_m < 0.0:
        raise ValueError("outward_margin_m must be non-negative")

    combined = np.vstack((visible, previous_corners))
    hull = _convex_hull(combined[:, :2])

    best = None
    for index in range(hull.shape[0]):
        edge = hull[(index + 1) % hull.shape[0]] - hull[index]
        norm = float(np.linalg.norm(edge))
        if norm <= _EPS:
            continue
        axis_u = edge / norm
        axis_v = np.asarray([-axis_u[1], axis_u[0]], dtype=float)
        projected_u = combined[:, :2] @ axis_u
        projected_v = combined[:, :2] @ axis_v
        min_u, max_u = float(np.min(projected_u)), float(np.max(projected_u))
        min_v, max_v = float(np.min(projected_v)), float(np.max(projected_v))
        area = (max_u - min_u) * (max_v - min_v)
        candidate = (area, axis_u, axis_v, min_u, max_u, min_v, max_v)
        if best is None or candidate[0] < best[0]:
            best = candidate

    if best is None:
        raise ValueError("could not fit an upright rectangle")

    _, axis_u, axis_v, min_u, max_u, min_v, max_v = best
    extent_u = max_u - min_u
    extent_v = max_v - min_v
    previous_rotation = (
        None
        if previous_rotation_world_from_local is None
        else np.asarray(previous_rotation_world_from_local, dtype=float)
    )
    axis_u, axis_v, extent_u, extent_v = _align_equivalent_axes(
        axis_u,
        axis_v,
        extent_u,
        extent_v,
        previous_rotation,
    )

    # Reproject after a possible U/V swap so center coordinates match the selected axes.
    projected_u = combined[:, :2] @ axis_u
    projected_v = combined[:, :2] @ axis_v
    min_u, max_u = float(np.min(projected_u)), float(np.max(projected_u))
    min_v, max_v = float(np.min(projected_v)), float(np.max(projected_v))
    min_z, max_z = float(np.min(combined[:, 2])), float(np.max(combined[:, 2]))

    center_xy = (
        axis_u * (0.5 * (min_u + max_u))
        + axis_v * (0.5 * (min_v + max_v))
    )
    center = np.asarray(
        [center_xy[0], center_xy[1], 0.5 * (min_z + max_z)],
        dtype=float,
    )
    rotation = np.asarray(
        [
            [axis_u[0], axis_v[0], 0.0],
            [axis_u[1], axis_v[1], 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    dimensions = np.asarray(
        [
            max_u - min_u + 2.0 * outward_margin_m,
            max_v - min_v + 2.0 * outward_margin_m,
            max_z - min_z + 2.0 * outward_margin_m,
        ],
        dtype=float,
    )
    return UprightObb(center, rotation, dimensions)


def containment_ratio(
    points_world: Iterable[Sequence[float]],
    obb: UprightObb,
    tolerance_m: float = 0.0,
) -> float:
    """Return the fraction of finite points contained by an OBB."""

    points = _finite_points(points_world)
    if points.shape[0] == 0:
        return 1.0
    if tolerance_m < 0.0:
        raise ValueError("tolerance_m must be non-negative")

    local = (points - obb.center) @ obb.rotation_world_from_local
    half = 0.5 * obb.full_dimensions + float(tolerance_m)
    return float(np.mean(np.all(np.abs(local) <= half, axis=1)))
