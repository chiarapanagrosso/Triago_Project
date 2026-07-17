"""Primitive geometry contract shared by the handover coordinator.

The authoritative values originate in the active world SDF.  In simulation the
GraspModuleManager parses that SDF, stores shape-specific half extents in its
registry, and republishes them in ``GraspStateUpdate`` for the CBF.  The
handover coordinator consumes the same message instead of maintaining a second
set of object dimensions.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable


SHAPE_CYLINDER = 0
SHAPE_BOX = 1
SHAPE_SPHERE = 2


@dataclass(frozen=True)
class PrimitiveGeometry:
    """Validated primitive geometry using the GraspStateUpdate convention."""

    shape_type: int
    dimensions: tuple[float, float, float]

    @classmethod
    def from_values(
        cls,
        shape_type: int,
        dimensions: Iterable[float],
    ) -> "PrimitiveGeometry":
        values = tuple(float(value) for value in dimensions)
        if len(values) != 3:
            raise ValueError("shape_dimensions must contain exactly three values")
        if not all(math.isfinite(value) for value in values):
            raise ValueError("shape_dimensions must be finite")

        shape_type = int(shape_type)
        if shape_type == SHAPE_BOX:
            if any(value <= 0.0 for value in values):
                raise ValueError("box half extents must all be positive")
        elif shape_type == SHAPE_CYLINDER:
            if values[0] <= 0.0 or values[1] <= 0.0:
                raise ValueError("cylinder radius and half length must be positive")
        elif shape_type == SHAPE_SPHERE:
            if values[0] <= 0.0:
                raise ValueError("sphere radius must be positive")
        else:
            raise ValueError(f"unsupported primitive shape_type={shape_type}")

        return cls(shape_type=shape_type, dimensions=values)

    def full_box_dimensions(self) -> dict[str, float]:
        """Return full box side lengths for ``DiscreteBoxGraspSolver``."""
        if self.shape_type != SHAPE_BOX:
            raise ValueError(
                "DiscreteBoxGraspSolver requires SHAPE_BOX geometry; "
                f"got shape_type={self.shape_type}")
        half_x, half_y, half_z = self.dimensions
        return {
            "x": 2.0 * half_x,
            "y": 2.0 * half_y,
            "z": 2.0 * half_z,
        }
