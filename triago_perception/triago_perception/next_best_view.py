"""Estimate a stable table belief and generate safe table-centric optical viewpoints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from triago_perception.head_motion_geometry import (
    look_at_optical_pose,
    quaternion_xyzw_to_matrix,
)


@dataclass(frozen=True)
class TableBelief:
    """Filtered support-surface geometry expressed in the scene/world frame."""

    center: np.ndarray
    rotation: np.ndarray
    half_extent_u: float
    half_extent_v: float
    confidence: float
    observation_count: int


class TableBeliefEstimator:
    """Build a conservative table belief from repeated SupportSurface observations."""

    def __init__(
        self,
        minimum_confidence: float = 0.65,
        minimum_half_extent_m: float = 0.20,
        maximum_half_extent_m: float = 1.50,
        minimum_observations: int = 3,
        maximum_center_jump_m: float = 0.15,
        filter_alpha: float = 0.35,
        minimum_upward_normal_z: float = 0.75,
    ) -> None:
        self._minimum_confidence = float(minimum_confidence)
        self._minimum_half_extent = float(minimum_half_extent_m)
        self._maximum_half_extent = float(maximum_half_extent_m)
        self._minimum_observations = int(minimum_observations)
        self._maximum_center_jump = float(maximum_center_jump_m)
        self._alpha = float(filter_alpha)
        self._minimum_upward_normal_z = float(minimum_upward_normal_z)
        self._belief: Optional[TableBelief] = None

    @property
    def ready(self) -> bool:
        return self._belief is not None and self._belief.observation_count >= self._minimum_observations

    @property
    def belief(self) -> Optional[TableBelief]:
        return self._copy(self._belief)

    def update(self, surfaces: Sequence[object]) -> bool:
        """Update from the highest-confidence valid support surface."""
        candidates = []
        for surface in surfaces:
            measurement = self._measurement(surface)
            if measurement is not None:
                candidates.append((float(surface.confidence), measurement))
        if not candidates:
            return False

        _, measurement = max(candidates, key=lambda item: item[0])
        center, rotation, half_u, half_v, confidence = measurement
        previous = self._belief
        if previous is None:
            self._belief = TableBelief(center, rotation, half_u, half_v, confidence, 1)
            return True

        if float(np.linalg.norm(center - previous.center)) > self._maximum_center_jump:
            return False

        alpha = self._alpha
        filtered_center = (1.0 - alpha) * previous.center + alpha * center
        filtered_u = (1.0 - alpha) * previous.half_extent_u + alpha * half_u
        filtered_v = (1.0 - alpha) * previous.half_extent_v + alpha * half_v
        filtered_confidence = (1.0 - alpha) * previous.confidence + alpha * confidence

        # Align the new table axes with the previous axes before averaging. This
        # removes harmless 180-degree footprint-frame flips from plane fitting.
        aligned = rotation.copy()
        if float(np.dot(previous.rotation[:, 0], aligned[:, 0])) < 0.0:
            aligned[:, 0] *= -1.0
            aligned[:, 1] *= -1.0
        blended = (1.0 - alpha) * previous.rotation + alpha * aligned
        u, _, vh = np.linalg.svd(blended)
        filtered_rotation = u @ vh
        if np.linalg.det(filtered_rotation) < 0.0:
            u[:, -1] *= -1.0
            filtered_rotation = u @ vh

        self._belief = TableBelief(
            filtered_center,
            filtered_rotation,
            float(filtered_u),
            float(filtered_v),
            float(filtered_confidence),
            previous.observation_count + 1,
        )
        return True

    def lock(self) -> TableBelief:
        if not self.ready or self._belief is None:
            raise RuntimeError("Table belief is not stable enough to lock")
        return self._copy(self._belief)

    def surface_matches(self, surface: object, locked: TableBelief, maximum_center_error_m: float) -> bool:
        measurement = self._measurement(surface)
        if measurement is None:
            return False
        center = measurement[0]
        return float(np.linalg.norm(center - locked.center)) <= float(maximum_center_error_m)

    def _measurement(self, surface: object):
        center = np.asarray(
            [surface.centroid.x, surface.centroid.y, surface.surface_height_m], dtype=float
        )
        normal = np.asarray([surface.normal.x, surface.normal.y, surface.normal.z], dtype=float)
        quaternion = np.asarray(
            [
                surface.orientation.x,
                surface.orientation.y,
                surface.orientation.z,
                surface.orientation.w,
            ],
            dtype=float,
        )
        half_u = float(surface.half_extent_u)
        half_v = float(surface.half_extent_v)
        confidence = float(surface.confidence)
        values = np.concatenate((center, normal, quaternion, [half_u, half_v, confidence]))
        if not np.all(np.isfinite(values)):
            return None
        if confidence < self._minimum_confidence:
            return None
        if normal[2] < self._minimum_upward_normal_z:
            return None
        if not (self._minimum_half_extent <= half_u <= self._maximum_half_extent):
            return None
        if not (self._minimum_half_extent <= half_v <= self._maximum_half_extent):
            return None
        try:
            rotation = quaternion_xyzw_to_matrix(quaternion)
        except ValueError:
            return None
        return center, rotation, half_u, half_v, confidence

    @staticmethod
    def _copy(belief: Optional[TableBelief]) -> Optional[TableBelief]:
        if belief is None:
            return None
        return TableBelief(
            belief.center.copy(),
            belief.rotation.copy(),
            belief.half_extent_u,
            belief.half_extent_v,
            belief.confidence,
            belief.observation_count,
        )


class TableExplorerPlanner:
    """Generate the stationary and reference-style close-inspection views."""

    def __init__(
        self,
        close_inspect_elevation_deg: float = 35.0,
        close_inspect_min_standoff_m: float = 0.45,
        close_inspect_max_standoff_m: float = 0.70,
        close_inspect_overhang_margin_m: float = 0.05,
        close_inspect_fov_margin_fraction: float = 0.75,
    ) -> None:
        self._elevation = np.deg2rad(float(close_inspect_elevation_deg))
        self._minimum_distance = float(close_inspect_min_standoff_m)
        self._maximum_distance = float(close_inspect_max_standoff_m)
        self._overhang_margin = float(close_inspect_overhang_margin_m)
        self._fov_margin_fraction = float(close_inspect_fov_margin_fraction)
        if not 0.0 < self._elevation <= 0.5 * np.pi:
            raise ValueError("close_inspect_elevation_deg must be in (0, 90]")
        if not 0.0 < self._minimum_distance <= self._maximum_distance:
            raise ValueError("close-inspect standoff limits are invalid")
        if self._overhang_margin < 0.0:
            raise ValueError("close_inspect_overhang_margin_m must be non-negative")
        if not 0.0 < self._fov_margin_fraction <= 1.0:
            raise ValueError("close_inspect_fov_margin_fraction must be in (0, 1]")

    def fixed_current_view(self, current_world_optical: np.ndarray) -> np.ndarray:
        """Return the exact live camera transform as a no-motion dwell view.

        This remains useful as a no-motion diagnostic/fallback strategy.
        """

        current = np.asarray(current_world_optical, dtype=float)
        if current.shape != (4, 4) or not np.all(np.isfinite(current)):
            raise ValueError("current_world_optical must be a finite 4x4 transform")
        return current.copy()

    def close_inspect_view(
        self,
        object_centers: Sequence[Sequence[float]],
        table_normal: Sequence[float],
        camera_intrinsics: Optional[tuple[float, float, int, int]] = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Return the permanent elevated view used by ``main_head.py``.

        The selected object centres define one fixation centroid. Camera
        distance is chosen so their full spread (plus an overhang margin) fits inside a
        conservative fraction of both image axes.  Without intrinsics, the
        configured maximum standoff is used, matching the reference fallback.
        """

        centers = np.asarray(object_centers, dtype=float)
        normal = np.asarray(table_normal, dtype=float)
        if (
            centers.ndim != 2
            or centers.shape[0] < 1
            or centers.shape[1] != 3
            or not np.all(np.isfinite(centers))
        ):
            raise ValueError("close inspection requires one or more finite object centres")
        if normal.shape != (3,) or not np.all(np.isfinite(normal)):
            raise ValueError("table_normal must be a finite 3-vector")
        normal_norm = float(np.linalg.norm(normal))
        if normal_norm <= 1.0e-9:
            raise ValueError("table_normal must be non-zero")
        normal /= normal_norm

        focus = np.mean(centers, axis=0)
        half_extent = (
            float(np.max(np.linalg.norm(centers - focus, axis=1)))
            + self._overhang_margin
        )
        standoff = self._maximum_distance
        if camera_intrinsics is not None:
            fx, fy, width, height = camera_intrinsics
            if fx > 0.0 and fy > 0.0 and width > 0 and height > 0:
                required_x = (
                    2.0 * float(fx) * half_extent
                    / (self._fov_margin_fraction * int(width))
                )
                required_y = (
                    2.0 * float(fy) * half_extent
                    / (self._fov_margin_fraction * int(height))
                )
                standoff = float(
                    np.clip(
                        max(required_x, required_y),
                        self._minimum_distance,
                        self._maximum_distance,
                    )
                )

        # Generalized form of main_head's [-cos(elev), 0, sin(elev)]: move
        # from the object centroid horizontally toward base_footprint and up
        # along the observed table normal.
        robot_side = np.asarray([-focus[0], -focus[1], 0.0], dtype=float)
        if float(np.linalg.norm(robot_side)) <= 1.0e-9:
            robot_side = np.asarray([-1.0, 0.0, 0.0], dtype=float)
        robot_side /= float(np.linalg.norm(robot_side))
        camera_direction = (
            np.cos(self._elevation) * robot_side
            + np.sin(self._elevation) * normal
        )
        camera_direction /= float(np.linalg.norm(camera_direction))
        camera = focus + standoff * camera_direction
        pose = look_at_optical_pose(camera, focus, world_up=normal)
        return pose, focus, standoff
