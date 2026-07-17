"""Estimate a stable table belief and generate safe table-centric optical viewpoints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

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
    """Generate robot-side views around the perceived table footprint."""

    def __init__(
        self,
        view_angles_deg: Iterable[float],
        table_edge_clearance_m: float = 0.12,
        camera_standoff_m: float = 0.30,
        camera_height_above_table_m: float = 0.42,
        look_target_height_m: float = 0.08,
        minimum_camera_table_distance_m: float = 0.65,
        maximum_camera_table_distance_m: float = 1.10,
    ) -> None:
        angles = np.asarray(list(view_angles_deg), dtype=float)
        if angles.size == 0 or not np.all(np.isfinite(angles)):
            raise ValueError("table_view_angles_deg must contain finite values")
        self._angles = np.deg2rad(angles)
        self._edge_clearance = float(table_edge_clearance_m)
        self._standoff = float(camera_standoff_m)
        self._height = float(camera_height_above_table_m)
        self._look_height = float(look_target_height_m)
        self._minimum_distance = float(minimum_camera_table_distance_m)
        self._maximum_distance = float(maximum_camera_table_distance_m)

    @property
    def view_count(self) -> int:
        return int(self._angles.size)

    def plan(self, table: TableBelief) -> List[np.ndarray]:
        center = table.center
        normal = table.rotation[:, 2]
        normal = normal / float(np.linalg.norm(normal))

        # Robot base origin is the origin of the configured world frame. Start
        # from the horizontal direction from the table toward the robot.
        base_direction = np.asarray([-center[0], -center[1], 0.0], dtype=float)
        if float(np.linalg.norm(base_direction)) < 1.0e-6:
            base_direction = -table.rotation[:, 0].copy()
            base_direction[2] = 0.0
        base_direction /= float(np.linalg.norm(base_direction))

        table_u = table.rotation[:, 0].copy()
        table_v = table.rotation[:, 1].copy()
        table_u[2] = 0.0
        table_v[2] = 0.0
        if float(np.linalg.norm(table_u)) > 1.0e-6:
            table_u /= float(np.linalg.norm(table_u))
        if float(np.linalg.norm(table_v)) > 1.0e-6:
            table_v /= float(np.linalg.norm(table_v))

        target = center + self._look_height * normal
        viewpoints: List[np.ndarray] = []
        for angle in self._angles:
            cosine = float(np.cos(angle))
            sine = float(np.sin(angle))
            direction = np.asarray(
                [
                    cosine * base_direction[0] - sine * base_direction[1],
                    sine * base_direction[0] + cosine * base_direction[1],
                    0.0,
                ],
                dtype=float,
            )
            direction /= float(np.linalg.norm(direction))

            footprint_radius = (
                abs(float(np.dot(direction, table_u))) * table.half_extent_u
                + abs(float(np.dot(direction, table_v))) * table.half_extent_v
            )
            radial_distance = footprint_radius + self._edge_clearance + self._standoff
            radial_distance = float(
                np.clip(radial_distance, self._minimum_distance, self._maximum_distance)
            )
            camera = center + radial_distance * direction + self._height * normal
            viewpoints.append(look_at_optical_pose(camera, target, world_up=normal))
        return viewpoints
