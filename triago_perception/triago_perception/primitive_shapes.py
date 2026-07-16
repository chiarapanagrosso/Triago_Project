"""Pure upright box/cylinder fitting and shape-selection hysteresis.

The functions in this module deliberately have no ROS dependencies.  Runtime
adapters and unit tests therefore use exactly the same fitting and selection
rules.

The input point set is expressed in the local frame of the conservative OBB
published by ``tabletop_perception_node``.  The fitter evaluates two models:

* BOX: points in the middle height band should lie near one of four vertical
  rectangle faces;
* CYLINDER: the same middle-band points should lie near a common circle and the
  conservative OBB should have approximately equal horizontal dimensions.

Weak or nearly tied evidence is reported as UNKNOWN.  UNKNOWN keeps the OBB as
collision geometry instead of forcing an unsafe primitive interpretation.
"""

from __future__ import annotations

from dataclasses import dataclass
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
    """One shape-specific geometric explanation of a local cluster."""

    shape: int
    center_local: np.ndarray
    full_dimensions: np.ndarray
    fit_rms: float
    inlier_ratio: float
    confidence: float
    valid: bool


@dataclass(frozen=True)
class PrimitiveFit:
    """Box/cylinder hypotheses and the current frame-level winner."""

    box: PrimitiveHypothesis
    cylinder: PrimitiveHypothesis
    candidate_shape: int
    candidate_confidence: float
    score_margin: float


@dataclass
class ShapeHysteresisState:
    """Per-track memory used to avoid BOX/CYLINDER flicker."""

    committed_shape: int = SHAPE_UNKNOWN
    pending_shape: int = SHAPE_UNKNOWN
    pending_frames: int = 0


def _points(points: Iterable[Sequence[float]]) -> np.ndarray:
    """Return finite points as an ``N x 3`` float array."""

    value = np.asarray(points, dtype=float)
    if value.ndim != 2 or value.shape[1] != 3:
        raise ValueError("points must be an N x 3 array")
    return value[np.all(np.isfinite(value), axis=1)]


def _percentile_bounds(
    values: np.ndarray,
    trim_percentile: float,
) -> tuple[float, float]:
    """Return robust lower/upper bounds for one coordinate."""

    if values.size == 0:
        raise ValueError("cannot estimate bounds from an empty array")
    trim = float(trim_percentile)
    if trim < 0.0 or trim >= 25.0:
        raise ValueError("trim_percentile must be in [0, 25)")
    low, high = np.percentile(values, [trim, 100.0 - trim])
    return float(low), float(high)


def crop_points_to_oriented_box(
    points_world: Iterable[Sequence[float]],
    center_world: Sequence[float],
    rotation_world_from_local: Iterable[Sequence[float]],
    full_dimensions: Sequence[float],
    padding_m: float = 0.0,
) -> np.ndarray:
    """Return points inside an OBB, expressed in that OBB's local frame.

    ``rotation_world_from_local`` stores the local axes as matrix columns.  With
    row-vector points the world-to-local transform is therefore
    ``(point - center) @ rotation``.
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
    radial = np.linalg.norm(points_xy - center, axis=1)
    residuals = np.abs(radial - radius)
    return center, radius, residuals


def _trimmed_rms(
    residuals: np.ndarray,
    upper_percentile: float = 90.0,
) -> float:
    """Compute RMS after capping the largest residual tail."""

    if residuals.size == 0:
        return float("inf")
    cap = float(np.percentile(residuals, upper_percentile))
    bounded = np.minimum(residuals, cap)
    return float(np.sqrt(np.mean(bounded * bounded)))


def fit_upright_primitives(
    points_local: Iterable[Sequence[float]],
    reference_full_dimensions: Sequence[float],
    trim_percentile: float = 1.0,
    side_band_fraction: float = 0.15,
    max_cylinder_xy_aspect: float = 1.35,
) -> PrimitiveFit:
    """Fit upright BOX and CYLINDER hypotheses in an OBB-local frame.

    The top and bottom bands are excluded from the face/circle residual because
    top-surface points fill a disk/rectangle interior and do not describe the
    vertical primitive boundary.
    """

    points = _points(points_local)
    reference = np.asarray(reference_full_dimensions, dtype=float)
    invalid = PrimitiveHypothesis(
        shape=SHAPE_UNKNOWN,
        center_local=np.zeros(3),
        full_dimensions=np.zeros(3),
        fit_rms=float("inf"),
        inlier_ratio=0.0,
        confidence=0.0,
        valid=False,
    )
    if points.shape[0] < 20 or reference.shape != (3,) or np.any(reference <= 0.0):
        return PrimitiveFit(invalid, invalid, SHAPE_UNKNOWN, 0.0, 0.0)

    x_low, x_high = _percentile_bounds(points[:, 0], trim_percentile)
    y_low, y_high = _percentile_bounds(points[:, 1], trim_percentile)
    z_low, z_high = _percentile_bounds(points[:, 2], trim_percentile)
    dimensions = np.asarray([x_high - x_low, y_high - y_low, z_high - z_low])
    center = np.asarray(
        [0.5 * (x_low + x_high), 0.5 * (y_low + y_high), 0.5 * (z_low + z_high)]
    )
    if np.any(dimensions <= 0.005):
        return PrimitiveFit(invalid, invalid, SHAPE_UNKNOWN, 0.0, 0.0)

    height = dimensions[2]
    low_side = z_low + side_band_fraction * height
    high_side = z_high - side_band_fraction * height
    side_points = points[(points[:, 2] >= low_side) & (points[:, 2] <= high_side)]
    if side_points.shape[0] < max(20, points.shape[0] // 10):
        side_points = points

    # BOX hypothesis: local OBB axes are already aligned with the rectangle.
    half_x = 0.5 * dimensions[0]
    half_y = 0.5 * dimensions[1]
    centered_xy = side_points[:, :2] - center[:2]
    rectangle_residuals = np.minimum(
        np.abs(np.abs(centered_xy[:, 0]) - half_x),
        np.abs(np.abs(centered_xy[:, 1]) - half_y),
    )
    box_rms = _trimmed_rms(rectangle_residuals)
    box_threshold = max(0.006, 0.08 * min(dimensions[0], dimensions[1]))
    box_inlier_ratio = float(np.mean(rectangle_residuals <= box_threshold))
    box_scale = max(0.004, 0.06 * min(dimensions[0], dimensions[1]))
    box_confidence = float(
        np.exp(-box_rms / box_scale) * (0.4 + 0.6 * box_inlier_ratio)
    )
    box = PrimitiveHypothesis(
        shape=SHAPE_BOX,
        center_local=center,
        full_dimensions=dimensions,
        fit_rms=box_rms,
        inlier_ratio=box_inlier_ratio,
        confidence=float(np.clip(box_confidence, 0.0, 1.0)),
        valid=True,
    )

    # CYLINDER hypothesis: require both a good radial fit and a near-square
    # conservative horizontal OBB.  The latter prevents an arc fit from turning
    # a clearly elongated box into a cylinder.
    cylinder = invalid
    circle = _circle_fit(side_points[:, :2])
    if circle is not None:
        circle_center, radius, radial_residuals = circle
        diameter = 2.0 * radius
        reference_xy = reference[:2]
        aspect = float(np.max(reference_xy) / max(np.min(reference_xy), _EPS))
        mean_reference_diameter = float(np.mean(reference_xy))
        diameter_ratio = diameter / max(mean_reference_diameter, _EPS)
        if (
            radius > 0.005
            and aspect <= max_cylinder_xy_aspect
            and 0.65 <= diameter_ratio <= 1.35
        ):
            cylinder_rms = _trimmed_rms(radial_residuals)
            cylinder_threshold = max(0.006, 0.08 * radius)
            cylinder_inlier_ratio = float(
                np.mean(radial_residuals <= cylinder_threshold)
            )
            aspect_score = float(np.exp(-((aspect - 1.0) / 0.30) ** 2))
            diameter_score = float(
                np.exp(
                    -abs(diameter - mean_reference_diameter)
                    / max(0.25 * mean_reference_diameter, 0.005)
                )
            )
            cylinder_scale = max(0.004, 0.08 * radius)
            cylinder_confidence = float(
                np.exp(-cylinder_rms / cylinder_scale)
                * (0.4 + 0.6 * cylinder_inlier_ratio)
                * aspect_score
                * diameter_score
            )
            cylinder = PrimitiveHypothesis(
                shape=SHAPE_CYLINDER,
                center_local=np.asarray(
                    [circle_center[0], circle_center[1], center[2]], dtype=float
                ),
                full_dimensions=np.asarray([diameter, diameter, height], dtype=float),
                fit_rms=cylinder_rms,
                inlier_ratio=cylinder_inlier_ratio,
                confidence=float(np.clip(cylinder_confidence, 0.0, 1.0)),
                valid=True,
            )

    scores = {
        SHAPE_BOX: box.confidence if box.valid else 0.0,
        SHAPE_CYLINDER: cylinder.confidence if cylinder.valid else 0.0,
    }
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    candidate_shape, candidate_confidence = ordered[0]
    margin = candidate_confidence - ordered[1][1]
    return PrimitiveFit(box, cylinder, candidate_shape, candidate_confidence, margin)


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
) -> int:
    """Commit stable evidence and resist one-frame BOX/CYLINDER flips."""

    if confirmation_frames < 1 or switch_frames < 1:
        raise ValueError("hysteresis frame counts must be positive")
    if observed_shape == SHAPE_UNKNOWN:
        state.pending_shape = SHAPE_UNKNOWN
        state.pending_frames = 0
        return state.committed_shape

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
