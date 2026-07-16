"""Pure geometry helpers for robust support-surface footprint fitting.

The functions in this module deliberately have no ROS dependencies.  They can
therefore be unit-tested with synthetic point sets before being used by the
runtime table-footprint adapter.

The fitting procedure is intentionally conservative and deterministic:

1. project table inliers into a two-dimensional support-plane basis;
2. compute their convex hull with the monotonic-chain algorithm;
3. evaluate a bounding rectangle aligned with every hull edge;
4. trim points in the first rectangle basis to reduce isolated edge outliers;
5. refit the minimum-area rectangle and add configurable outward padding;
6. align the equivalent rectangle orientation with the previous/reference U axis.

Only the table inlier cloud is used.  The upstream ``/filtered_cloud`` chain and
the support-plane detector are not changed by this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np


_EPS = 1.0e-9


@dataclass(frozen=True)
class Rectangle2D:
    """Minimum-area rectangle expressed in the input two-dimensional basis."""

    center: np.ndarray
    axis_u: np.ndarray
    axis_v: np.ndarray
    half_extent_u: float
    half_extent_v: float
    area: float


@dataclass(frozen=True)
class TableFootprint3D:
    """Oriented table footprint expressed in the scene reference frame."""

    center: np.ndarray
    axis_u: np.ndarray
    axis_v: np.ndarray
    normal: np.ndarray
    half_extent_u: float
    half_extent_v: float
    inlier_count: int


def _as_finite_points(points: Iterable[Sequence[float]], dimensions: int) -> np.ndarray:
    """Return a finite ``N x dimensions`` floating-point array."""

    array = np.asarray(points, dtype=float)
    if array.ndim != 2 or array.shape[1] != dimensions:
        raise ValueError(f"Expected an N x {dimensions} point array")
    array = array[np.all(np.isfinite(array), axis=1)]
    if array.shape[0] < 3:
        raise ValueError("At least three finite points are required")
    return array


def _normalize(vector: Sequence[float], name: str) -> np.ndarray:
    """Normalize a finite vector and reject degenerate input explicitly."""

    value = np.asarray(vector, dtype=float)
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must be finite")
    norm = float(np.linalg.norm(value))
    if norm <= _EPS:
        raise ValueError(f"{name} must have non-zero length")
    return value / norm


def convex_hull(points: Iterable[Sequence[float]]) -> np.ndarray:
    """Compute a counter-clockwise two-dimensional convex hull.

    Duplicate points are removed.  Collinear interior points are omitted because
    they cannot define a new candidate rectangle orientation.
    """

    points_array = _as_finite_points(points, 2)
    unique = np.unique(points_array, axis=0)
    if unique.shape[0] < 3:
        raise ValueError("Convex hull requires three non-collinear points")

    ordered = sorted((float(p[0]), float(p[1])) for p in unique)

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
        raise ValueError("Convex hull points are collinear")
    return hull


def minimum_area_rectangle(points: Iterable[Sequence[float]]) -> Rectangle2D:
    """Fit the minimum-area rectangle whose axes follow convex-hull edges."""

    points_array = _as_finite_points(points, 2)
    hull = convex_hull(points_array)

    best: Optional[Rectangle2D] = None
    for index in range(hull.shape[0]):
        edge = hull[(index + 1) % hull.shape[0]] - hull[index]
        edge_norm = float(np.linalg.norm(edge))
        if edge_norm <= _EPS:
            continue

        axis_u = edge / edge_norm
        axis_v = np.asarray([-axis_u[1], axis_u[0]], dtype=float)

        projected_u = points_array @ axis_u
        projected_v = points_array @ axis_v
        min_u, max_u = float(np.min(projected_u)), float(np.max(projected_u))
        min_v, max_v = float(np.min(projected_v)), float(np.max(projected_v))
        extent_u = max_u - min_u
        extent_v = max_v - min_v
        area = extent_u * extent_v

        center = (
            0.5 * (min_u + max_u) * axis_u
            + 0.5 * (min_v + max_v) * axis_v
        )
        candidate = Rectangle2D(
            center=center,
            axis_u=axis_u,
            axis_v=axis_v,
            half_extent_u=0.5 * extent_u,
            half_extent_v=0.5 * extent_v,
            area=area,
        )

        # Use area as the primary objective.  The deterministic secondary key
        # prevents arbitrary orientation changes for equal-area rectangles.
        candidate_key = (
            candidate.area,
            -max(candidate.half_extent_u, candidate.half_extent_v),
            round(float(candidate.axis_u[0]), 12),
            round(float(candidate.axis_u[1]), 12),
        )
        if best is None:
            best = candidate
            best_key = candidate_key
        elif candidate_key < best_key:
            best = candidate
            best_key = candidate_key

    if best is None or best.area <= _EPS:
        raise ValueError("Could not fit a non-degenerate minimum-area rectangle")
    return best


def robust_minimum_area_rectangle(
    points: Iterable[Sequence[float]],
    trim_percentile: float = 1.0,
    outward_margin: float = 0.0,
) -> Tuple[Rectangle2D, int]:
    """Fit a two-pass, percentile-trimmed minimum-area rectangle.

    Trimming happens in the first fitted rectangle basis rather than in the
    arbitrary projection basis.  This avoids the rotation-dependent clipping
    produced by ordinary world-axis percentile bounds.
    """

    points_array = _as_finite_points(points, 2)
    trim = float(trim_percentile)
    margin = float(outward_margin)
    if trim < 0.0 or trim >= 25.0:
        raise ValueError("trim_percentile must be in [0, 25)")
    if margin < 0.0 or not np.isfinite(margin):
        raise ValueError("outward_margin must be finite and non-negative")

    first = minimum_area_rectangle(points_array)
    retained = points_array

    if trim > 0.0 and points_array.shape[0] >= 20:
        values_u = points_array @ first.axis_u
        values_v = points_array @ first.axis_v
        low_u, high_u = np.percentile(values_u, [trim, 100.0 - trim])
        low_v, high_v = np.percentile(values_v, [trim, 100.0 - trim])
        mask = (
            (values_u >= low_u)
            & (values_u <= high_u)
            & (values_v >= low_v)
            & (values_v <= high_v)
        )
        candidate = points_array[mask]
        if candidate.shape[0] >= 3:
            try:
                # Keep the trimmed set only when it remains two-dimensional.
                convex_hull(candidate)
                retained = candidate
            except ValueError:
                retained = points_array

    fitted = minimum_area_rectangle(retained)
    padded = Rectangle2D(
        center=fitted.center,
        axis_u=fitted.axis_u,
        axis_v=fitted.axis_v,
        half_extent_u=fitted.half_extent_u + margin,
        half_extent_v=fitted.half_extent_v + margin,
        area=(
            2.0 * (fitted.half_extent_u + margin)
            * 2.0 * (fitted.half_extent_v + margin)
        ),
    )
    return padded, int(retained.shape[0])


def _support_basis(
    normal: np.ndarray,
    reference_u: Optional[Sequence[float]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a right-handed support-plane basis ``U x V = normal``."""

    if reference_u is not None:
        reference = np.asarray(reference_u, dtype=float)
        reference = reference - float(np.dot(reference, normal)) * normal
        if np.all(np.isfinite(reference)) and np.linalg.norm(reference) > _EPS:
            axis_u = reference / np.linalg.norm(reference)
            return axis_u, np.cross(normal, axis_u)

    # Choose the global axis least parallel to the normal for good conditioning.
    candidates = np.eye(3)
    seed = min(candidates, key=lambda axis: abs(float(np.dot(axis, normal))))
    axis_u = seed - float(np.dot(seed, normal)) * normal
    axis_u /= np.linalg.norm(axis_u)
    return axis_u, np.cross(normal, axis_u)


def fit_table_footprint(
    points_xyz: Iterable[Sequence[float]],
    plane_origin: Sequence[float],
    plane_normal: Sequence[float],
    reference_u: Optional[Sequence[float]] = None,
    trim_percentile: float = 1.0,
    outward_margin: float = 0.0,
) -> TableFootprint3D:
    """Fit a robust oriented rectangle to three-dimensional table inliers."""

    points = _as_finite_points(points_xyz, 3)
    origin = np.asarray(plane_origin, dtype=float)
    if origin.shape != (3,) or not np.all(np.isfinite(origin)):
        raise ValueError("plane_origin must contain three finite values")

    normal = _normalize(plane_normal, "plane_normal")
    basis_u, basis_v = _support_basis(normal, reference_u)

    relative = points - origin
    projected = np.column_stack((relative @ basis_u, relative @ basis_v))
    rectangle, inlier_count = robust_minimum_area_rectangle(
        projected,
        trim_percentile=trim_percentile,
        outward_margin=outward_margin,
    )

    axis_u = rectangle.axis_u[0] * basis_u + rectangle.axis_u[1] * basis_v
    axis_u = _normalize(axis_u, "fitted axis_u")
    axis_v = _normalize(np.cross(normal, axis_u), "fitted axis_v")
    half_u = rectangle.half_extent_u
    half_v = rectangle.half_extent_v

    # A rectangle has four equivalent U/V representations.  Select the one
    # closest to the previous/reference U axis to prevent 90/180-degree jumps.
    if reference_u is not None:
        reference = np.asarray(reference_u, dtype=float)
        reference = reference - float(np.dot(reference, normal)) * normal
        if np.all(np.isfinite(reference)) and np.linalg.norm(reference) > _EPS:
            reference /= np.linalg.norm(reference)
            candidates = [
                (axis_u, axis_v, half_u, half_v),
                (-axis_u, -axis_v, half_u, half_v),
                (axis_v, -axis_u, half_v, half_u),
                (-axis_v, axis_u, half_v, half_u),
            ]
            axis_u, axis_v, half_u, half_v = max(
                candidates,
                key=lambda item: float(np.dot(item[0], reference)),
            )

    center = origin + rectangle.center[0] * basis_u + rectangle.center[1] * basis_v
    # Numerical projection guarantees the returned center lies on the plane.
    center -= float(np.dot(center - origin, normal)) * normal

    return TableFootprint3D(
        center=center,
        axis_u=axis_u,
        axis_v=axis_v,
        normal=normal,
        half_extent_u=float(half_u),
        half_extent_v=float(half_v),
        inlier_count=inlier_count,
    )


def rotation_matrix_to_quaternion(rotation: Iterable[Sequence[float]]) -> np.ndarray:
    """Convert a proper 3x3 rotation matrix to quaternion ``[x, y, z, w]``."""

    matrix = np.asarray(rotation, dtype=float)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError("rotation must be a finite 3x3 matrix")

    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (matrix[2, 1] - matrix[1, 2]) / scale
        y = (matrix[0, 2] - matrix[2, 0]) / scale
        z = (matrix[1, 0] - matrix[0, 1]) / scale
    else:
        diagonal = np.diag(matrix)
        index = int(np.argmax(diagonal))
        if index == 0:
            scale = np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
            w = (matrix[2, 1] - matrix[1, 2]) / scale
            x = 0.25 * scale
            y = (matrix[0, 1] + matrix[1, 0]) / scale
            z = (matrix[0, 2] + matrix[2, 0]) / scale
        elif index == 1:
            scale = np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
            w = (matrix[0, 2] - matrix[2, 0]) / scale
            x = (matrix[0, 1] + matrix[1, 0]) / scale
            y = 0.25 * scale
            z = (matrix[1, 2] + matrix[2, 1]) / scale
        else:
            scale = np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
            w = (matrix[1, 0] - matrix[0, 1]) / scale
            x = (matrix[0, 2] + matrix[2, 0]) / scale
            y = (matrix[1, 2] + matrix[2, 1]) / scale
            z = 0.25 * scale

    quaternion = np.asarray([x, y, z, w], dtype=float)
    quaternion /= np.linalg.norm(quaternion)
    if quaternion[3] < 0.0:
        quaternion = -quaternion
    return quaternion


def quaternion_to_rotation_matrix(quaternion_xyzw: Sequence[float]) -> np.ndarray:
    """Convert quaternion ``[x, y, z, w]`` to a normalized rotation matrix."""

    quaternion = _normalize(quaternion_xyzw, "quaternion")
    if quaternion.shape != (4,):
        raise ValueError("quaternion must contain four values")
    x, y, z, w = quaternion
    return np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )
