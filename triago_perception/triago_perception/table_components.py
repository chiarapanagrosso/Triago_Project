"""Connected-component selection for disconnected coplanar support surfaces.

This module has no ROS dependencies. It separates projected plane inliers into
spatially connected components, rejects tiny patches, and selects one physical
support surface with temporal continuity. The selected point set can then be
passed to the minimum-area rectangle fitter without bridging empty gaps between
separate coplanar tables.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np

from triago_perception.table_footprint import minimum_area_rectangle

_EPS = 1.0e-9


@dataclass(frozen=True)
class SurfaceComponent:
    """One valid connected tabletop patch in plane and world coordinates."""

    indices: np.ndarray
    points_xyz: np.ndarray
    points_uv: np.ndarray
    center_xyz: np.ndarray
    point_count: int
    area_m2: float


@dataclass(frozen=True)
class ComponentSelection:
    """Selected component plus diagnostics about the candidate set."""

    selected: SurfaceComponent
    valid_component_count: int
    selection_reason: str


def _finite_points(points: Iterable[Sequence[float]], dimensions: int) -> np.ndarray:
    """Return a finite ``N x dimensions`` floating-point array."""

    array = np.asarray(points, dtype=float)
    if array.ndim != 2 or array.shape[1] != dimensions:
        raise ValueError(f"Expected an N x {dimensions} point array")
    mask = np.all(np.isfinite(array), axis=1)
    array = array[mask]
    if array.shape[0] < 3:
        raise ValueError("At least three finite points are required")
    return array


def _normalize(vector: Sequence[float], name: str) -> np.ndarray:
    """Normalize a finite vector and reject a degenerate input."""

    value = np.asarray(vector, dtype=float)
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must be finite")
    norm = float(np.linalg.norm(value))
    if norm <= _EPS:
        raise ValueError(f"{name} must have non-zero length")
    return value / norm


def support_basis(
    plane_normal: Sequence[float],
    reference_u: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a right-handed ``(u, v, normal)`` support-plane basis."""

    normal = _normalize(plane_normal, "plane_normal")
    if reference_u is not None:
        reference = np.asarray(reference_u, dtype=float)
        reference = reference - float(np.dot(reference, normal)) * normal
        if np.all(np.isfinite(reference)) and np.linalg.norm(reference) > _EPS:
            axis_u = reference / np.linalg.norm(reference)
            axis_v = np.cross(normal, axis_u)
            axis_v /= np.linalg.norm(axis_v)
            return axis_u, axis_v, normal

    candidates = np.eye(3)
    seed = min(candidates, key=lambda axis: abs(float(np.dot(axis, normal))))
    axis_u = seed - float(np.dot(seed, normal)) * normal
    axis_u /= np.linalg.norm(axis_u)
    axis_v = np.cross(normal, axis_u)
    axis_v /= np.linalg.norm(axis_v)
    return axis_u, axis_v, normal


def connected_components_2d(
    points_uv: Iterable[Sequence[float]],
    distance_threshold_m: float,
) -> Tuple[np.ndarray, ...]:
    """Cluster 2D points with a radius-neighbour connected-components graph.

    A uniform grid limits each neighbour search to the current cell and its eight
    neighbours. Components are deterministic because seeds and candidate indices
    are visited in ascending input order.
    """

    points = _finite_points(points_uv, 2)
    threshold = float(distance_threshold_m)
    if not np.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("distance_threshold_m must be finite and positive")

    cell_coordinates = np.floor(points / threshold).astype(np.int64)
    grid = defaultdict(list)
    for index, cell in enumerate(cell_coordinates):
        grid[(int(cell[0]), int(cell[1]))].append(index)

    visited = np.zeros(points.shape[0], dtype=bool)
    threshold_sq = threshold * threshold
    components = []

    for seed_index in range(points.shape[0]):
        if visited[seed_index]:
            continue

        visited[seed_index] = True
        queue = deque([seed_index])
        component = []

        while queue:
            current = queue.popleft()
            component.append(current)
            cell_x, cell_y = cell_coordinates[current]

            for offset_x in (-1, 0, 1):
                for offset_y in (-1, 0, 1):
                    candidates = grid.get(
                        (int(cell_x + offset_x), int(cell_y + offset_y)),
                        (),
                    )
                    for candidate in candidates:
                        if visited[candidate]:
                            continue
                        delta = points[candidate] - points[current]
                        if float(np.dot(delta, delta)) <= threshold_sq:
                            visited[candidate] = True
                            queue.append(candidate)

        components.append(np.asarray(sorted(component), dtype=np.int64))

    return tuple(components)


def _component_area(points_uv: np.ndarray) -> float:
    """Return minimum-area rectangle area, or zero for degenerate patches."""

    try:
        return float(minimum_area_rectangle(points_uv).area)
    except ValueError:
        return 0.0


def select_surface_component(
    points_xyz: Iterable[Sequence[float]],
    plane_origin: Sequence[float],
    plane_normal: Sequence[float],
    reference_u: Optional[Sequence[float]] = None,
    cluster_tolerance_m: float = 0.05,
    min_points: int = 100,
    min_area_m2: float = 0.08,
    previous_center_xyz: Optional[Sequence[float]] = None,
    max_center_jump_m: float = 0.35,
) -> ComponentSelection:
    """Select one physical tabletop from disconnected coplanar inlier patches.

    Selection policy:

    1. Project all points into the support plane.
    2. Build radius-connected components.
    3. Reject components below ``min_points`` or ``min_area_m2``.
    4. When a previous center exists, keep the closest valid component within
       ``max_center_jump_m``.
    5. Otherwise choose the largest valid component, using area as a tie-breaker.
    """

    points = _finite_points(points_xyz, 3)
    origin = np.asarray(plane_origin, dtype=float)
    if origin.shape != (3,) or not np.all(np.isfinite(origin)):
        raise ValueError("plane_origin must contain three finite values")
    if int(min_points) < 3:
        raise ValueError("min_points must be at least 3")
    if not np.isfinite(min_area_m2) or min_area_m2 < 0.0:
        raise ValueError("min_area_m2 must be finite and non-negative")
    if not np.isfinite(max_center_jump_m) or max_center_jump_m < 0.0:
        raise ValueError("max_center_jump_m must be finite and non-negative")

    axis_u, axis_v, normal = support_basis(plane_normal, reference_u)
    relative = points - origin
    projected = np.column_stack((relative @ axis_u, relative @ axis_v))
    component_indices = connected_components_2d(projected, cluster_tolerance_m)

    valid_components = []
    for indices in component_indices:
        if indices.size < int(min_points):
            continue
        component_uv = projected[indices]
        area = _component_area(component_uv)
        if area < float(min_area_m2):
            continue

        component_xyz = points[indices]
        center_uv = np.mean(component_uv, axis=0)
        center_xyz = origin + center_uv[0] * axis_u + center_uv[1] * axis_v
        center_xyz -= float(np.dot(center_xyz - origin, normal)) * normal
        valid_components.append(
            SurfaceComponent(
                indices=indices,
                points_xyz=component_xyz,
                points_uv=component_uv,
                center_xyz=center_xyz,
                point_count=int(indices.size),
                area_m2=area,
            )
        )

    if not valid_components:
        raise ValueError("No connected support-surface component passed the gates")

    previous = None
    if previous_center_xyz is not None:
        previous = np.asarray(previous_center_xyz, dtype=float)
        if previous.shape != (3,) or not np.all(np.isfinite(previous)):
            previous = None

    if previous is not None:
        ranked = sorted(
            (
                (float(np.linalg.norm(component.center_xyz - previous)), component)
                for component in valid_components
            ),
            key=lambda item: (item[0], -item[1].point_count, -item[1].area_m2),
        )
        if ranked[0][0] <= float(max_center_jump_m):
            return ComponentSelection(
                selected=ranked[0][1],
                valid_component_count=len(valid_components),
                selection_reason="temporal_continuity",
            )

    selected = max(
        valid_components,
        key=lambda component: (
            component.point_count,
            component.area_m2,
            -float(component.center_xyz[0]),
            -float(component.center_xyz[1]),
        ),
    )
    return ComponentSelection(
        selected=selected,
        valid_component_count=len(valid_components),
        selection_reason="largest_valid_component",
    )


def point_inside_footprint(
    point_xyz: Sequence[float],
    center_xyz: Sequence[float],
    axis_u: Sequence[float],
    axis_v: Sequence[float],
    half_extent_u: float,
    half_extent_v: float,
    margin_m: float = 0.0,
) -> bool:
    """Return whether a 3D point lies inside an oriented table rectangle."""

    point = np.asarray(point_xyz, dtype=float)
    center = np.asarray(center_xyz, dtype=float)
    u = _normalize(axis_u, "axis_u")
    v = _normalize(axis_v, "axis_v")
    if point.shape != (3,) or center.shape != (3,):
        raise ValueError("point_xyz and center_xyz must contain three values")
    if not np.all(np.isfinite(point)) or not np.all(np.isfinite(center)):
        return False
    if half_extent_u < 0.0 or half_extent_v < 0.0 or margin_m < 0.0:
        raise ValueError("Footprint extents and margin must be non-negative")

    relative = point - center
    projected_u = abs(float(np.dot(relative, u)))
    projected_v = abs(float(np.dot(relative, v)))
    return (
        projected_u <= float(half_extent_u) + float(margin_m)
        and projected_v <= float(half_extent_v) + float(margin_m)
    )
